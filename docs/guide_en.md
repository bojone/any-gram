[Home](../README_en.md) · **Guide** · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Tools](../tools/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](guide.md)

# User guide and API reference

[Setup](#1-installation-and-setup) · [Training and evaluation](#2-training-and-evaluation) · [Corpus input](#3-corpus-input) · [Sequence replacement and corpus editing](#4-sequence-replacement-and-corpus-editing) · [Prediction and generation](#5-prediction-and-generation) · [Saving and loading](#6-saving-and-loading) · [API reference](#7-api-reference)

any-gram predicts the next token from the part of the document it has seen so far. A tokenizer converts between the original text and sequences of integer token IDs. `AnyGram` takes these IDs grouped by document. Keep the mapping between IDs and tokens consistent throughout training, scoring, and corpus editing.

Start by fitting a model with `fit()`, then choose a method for your task. Each Python example runs independently.

| Task | API | Return value |
| :--- | :--- | :--- |
| Build the suffix index and calibrate the base model and document-prefix cache | `AnyGram(n_threads=1).fit(docs, vocab_size=None)` | The instance itself |
| Score supplied documents or the training corpus | `bits()`, `train_bits()` | Total bits; `bits()` can also return per-token costs |
| Normalize by original bytes or tokens | `bpb()`, `train_bpb()`, `ppl()` | Bits per byte (BPB) or perplexity (PPL) |
| Evaluate replacement rules independently | `delta_bits()`, `delta_bpb()` | Array of changes in total bits or BPB |
| Edit the training corpus | `replace(old, new)` | Number of non-overlapping matches |
| Predict the next token or generate a continuation | `ntp()`, `gen()` | Probability vector or list of new token IDs |
| Save, load, or release a model | `save(path)`, `AnyGram.load(path)`, `free()` | A new instance for `load()`, `None` for the other two |

## 1. Installation and setup

Requires Python 3.8+ and NumPy 1.20+. Prebuilt wheels cover Linux (x86-64 and ARM64), Windows (x64) and macOS (Intel and Apple Silicon). Standard CPython builds from 3.8 onward share a `cp38-abi3` wheel for each platform and architecture.

Install or upgrade from PyPI:

```bash
pip install -U any-gram
```

`pip` prefers a compatible wheel, which includes the native engine. To install from source, run `pip install .` in the project root containing `pyproject.toml`. Compilation requires a C++17 toolchain: GCC or Clang on Linux or macOS, or the Desktop development with C++ workload and Windows SDK from Visual Studio Build Tools on Windows.

The distribution name is `any-gram` and the import name is `any_gram`. Run the following command outside the source tree to check the installed version and fit a model:

```bash
python -c "import any_gram as ag; print(ag.__version__); print(ag.AnyGram().fit([[0], [1]]).total_tokens)"
```

The command should print the version, `0.2.0`, followed by `2`, the total number of tokens in the two training documents.

When running directly from a source checkout without a matching extension, the first model construction or load compiles the library and caches it by platform and source fingerprint. Set `CXX` to select a compiler. On Windows, run from an MSVC x64 Developer Command Prompt. When timing model fitting or loading, measure local compilation separately.

## 2. Training and evaluation

### 2.1 Model fitting and evaluation metrics

To score a test set, measure the cost of predicting each token in bits, then convert the total to BPB or PPL. To compare orders or cache settings, fit the model once and vary `order` and `cache` at query time.

The example vocabulary maps `春 → 0`, `风 → 1`, `雨 → 2`, `雪 → 3` (spring, wind, rain, snow). Setting `vocab_size=4` makes all four IDs available for queries even though 雪 never occurs in training. The test documents 春风 and 春雨风 contain 5 tokens and 15 UTF-8 bytes in total.

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
byte_lens = [len(s.encode('utf-8')) for s in ('春风', '春雨风')]

with AnyGram().fit(train, vocab_size=4) as lm:
    costs = lm.bits(test, token_wise=True)
    total = lm.bits(test)
    assert [len(row) for row in costs] == [2, 3]
    assert np.isclose(sum(row.sum() for row in costs), total)
    print(f'{total:.4f} bits, {lm.bpb(test, byte_lens):.4f} BPB, '
          f'{lm.ppl(test):.4f} PPL')
    orders = [1, 2, 6, 'inf']
    print(lm.bpb(test, byte_lens, order=orders).round(4))
```

```text
8.2964 bits, 0.5531 BPB, 3.1586 PPL
[0.5418 0.5537 0.5531 0.5531]
```

**First line: one total cost, two ways to normalize it.** `costs[d][t]` is the cost of token `t` in document `d`, with both indices starting at 0. For example, `costs[1][2]` is the cost of predicting 风 after 春雨. If the model assigns probability $`p`$ to the observed token, the cost is $`-\log_2 p`$ bits (see [Algorithm](algorithm_en.md) for how the model handles very small probabilities).

Here the per-token costs sum to $`L \approx 8.2964`$ bits. Let $`B`$ be the number of bytes in the original text and $`N`$ the number of tokens. For positive denominators,

$$
\mathrm{BPB}=\frac{L}{B}, \qquad \mathrm{PPL}=2^{L/N}.
$$

- **Use BPB to compare tokenizations.** Keep the original text, document boundaries, and byte count $`B`$ fixed. Passing either the total `15` or the per-document lengths `[6, 9]` as `byte_lens` gives 0.5531 BPB.
- **With a fixed tokenization, you can also use PPL.** Divide the total bits by 5 and raise 2 to that power to get 3.1586.

Lower is better for both metrics. Compute them from corpus totals; averaging individual document scores generally gives a different result.

**Second line: BPB for each entry in `orders`, in sequence.** The order includes the token being predicted. At finite order `n`, the base model uses at most the last `n-1` tokens as context. Order 1 uses only smoothed global token frequencies. Order 2 looks back at most one token. The default, unbounded order (`order='inf'`), considers every suffix of the prefix that has a successor in the training corpus.

To see why order 6 and unbounded order give the same BPB here, consider how the base model counts sequences. At finite order, only the layer with exactly `n-1` tokens of context uses raw frequencies. Shorter nonempty contexts and all nonempty contexts at unbounded order use **continuation counts**. Append the candidate token to the context and count the distinct left neighbors of the resulting sequence, treating the start of a document as one possible neighbor. Here the longest prefix has only two tokens, so order 6 never reaches its five-token context layer. Both queries use the same counts at every layer.

### 2.2 Document-level leave-one-out scoring

Which training documents should contribute to the counts? For an independent held-out set, you typically use the entire training corpus. For the training set itself, a common choice is **leave-one-document-out (LOO) scoring**: before scoring each document, subtract one copy of it from the training counts, then score the entire document.

| Task | Call | Training statistics |
| :--- | :--- | :--- |
| Independent held-out set | `lm.bits(test)` | Use all training documents |
| Training LOO loss | `lm.train_bits()` | Exclude one copy of the current document in turn |
| In-sample loss | `lm.train_bits(loo=-1)` | Use all training documents |
| Whole documents or excerpts | `lm.bits(docs, loo=1)` | Exclude one exact copy or a source covering the entire query |
| Partial overlap | `lm.bits(docs, loo=0.5)` | Exclude the best source if it covers at least half the query |
| Any positive coverage | `lm.bits(docs, loo=0)` | Exclude one document if there is an exact copy or a uniquely matching span |

`loo` is a numeric threshold. A negative value uses all training counts. A value in `[0, 1]` excludes at most one training document per query document.

- `bits()`, `bpb()`, and `ppl()` take external documents and default to `loo=-1`. With LOO enabled, the scorer first identifies the source of each query document.
- `train_bits()` and `train_bpb()` default to `loo=1`. The source is known, so every threshold in `[0, 1]` excludes the current document.
- `delta_bits()` and `delta_bpb()` always compare leave-one-document-out losses before and after each edit.

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
with AnyGram().fit(train, vocab_size=4) as lm:
    assert np.isclose(lm.train_bits(), lm.bits(train, loo=1))
    assert np.isclose(lm.train_bits(loo=-1), lm.bits(train))
    print(f'{lm.train_bits():.4f}  {lm.bits(train):.4f}')  # 17.8334  15.9560
```

Scoring the same training set costs 17.8334 bits when each document is excluded in turn and 15.9560 bits when it contributes to its own counts. The assertions check that `train_bits()` and `bits(train)` agree when their `loo` settings match.

**Calibration and scoring.** In the hierarchical gated model, gates control how much weight a prediction gives to different context lengths and to local counts. `fit()` builds the suffix index, then performs **one-pass stationary calibration**. Starting from the built-in initial values, it collects statistics in one leave-one-document-out pass and updates the gates once using the stationarity equations. The unbounded-order objective jointly calibrates 84 base gates and 313 higher-order cache gates. A separate unigram objective calibrates 11 cache gates.

LOO scoring adjusts the counts for each document while sharing the vocabulary and all 408 calibrated gates across documents. Calling `fit()` again in each fold would also recalibrate the gates and generally give a different total. To measure generalization, use an independent held-out set.

**Matching external documents.** For `loo` in `[0, 1]`, the scorer identifies a source for each query as follows:

1. **Check for an exact match.** If a training document matches the entire query, exclude one copy, even if the corpus contains several.
2. **Compute coverage.** If there is no exact match, find the contiguous query spans that occur exactly once in the entire training corpus. For each source document, count the query positions covered by those spans, counting overlaps only once. Divide by the number of query tokens to get the source’s coverage.
3. **Select a source.** Choose the document with the highest coverage, breaking ties by training order. Coverage must be positive and at least `loo`; otherwise, use all training documents.

```python
from any_gram import AnyGram

with AnyGram().fit([[0, 1, 2, 3], [4, 5]], vocab_size=7) as lm:
    query = [[1, 2, 6, 6]]
    assert lm.bits(query, loo=0.5) == lm.bits(query, loo=0)
    assert lm.bits(query, loo=0.5001) == lm.bits(query, loo=1) == lm.bits(query)
    assert lm.bits(query, loo=0.5) != lm.bits(query)
    assert lm.bits([[1, 2]], loo=1) > lm.bits([[1, 2]])
```

The first training document covers the first two positions of `[1, 2, 6, 6]`, or 50%. At `0` or `0.5`, the scorer excludes all of `[0, 1, 2, 3]` and scores all four query tokens. Raising the threshold to `0.5001` or `1` keeps both documents. For the excerpt `[1, 2]`, coverage is 100%, so even `loo=1` excludes the first document, increasing the cost in this example. Source matching always uses the entire query, regardless of `order`.

### 2.3 Document-prefix cache

With `cache=False` (the default), predictions come from the base model alone. With `cache=True`, the model adjusts each prediction using the part of the current document it has already read. **Predict first, then update:** the scorer computes the cost of each token before adding it to the cache and clears the cache at each document boundary. LOO scoring subtracts training counts while keeping the observed query prefix available.

For example, after reading `[0, 1, 0]`, the cache can supply two kinds of evidence:

- **Token frequencies.** The prefix contains two occurrences of `0` and one of `1`. Every order, including `order=1`, can use frequencies from the entire prefix.
- **Local sequences.** The prefix ends in `0`, and the previous `0` was followed by `1`. From order 2 onward, the cache also tracks what followed earlier occurrences of each matching suffix in this document. Finite order `n` limits the suffix length to `n-1` tokens. Unbounded order considers all matching suffixes with observed successors.

```python
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with AnyGram(n_threads=2).fit(train, vocab_size=4) as lm:
    for cache in (False, True):
        value = lm.bpb(test, 15, cache=cache)
        print(f'{cache=}: {value:.6f}')
```

```text
cache=False: 0.553093
cache=True: 0.556232
```

Neither test document contains a repeated token. BPB rises slightly because the cache shifts some probability to tokens already seen in the document, while the next token is always new to that document. At the start of a document the cache is empty. Both settings therefore give the same first-token distribution, including for `ntp([])` and `gen([], max_tokens=1)`. See [Benchmarks](benchmarks_en.md) for results across corpora and tokenizations.

## 3. Corpus input

Document boundaries determine the available history, where the cache resets, and the unit of LOO exclusion. Each document starts with an empty context and ends at no extra prediction cost. Explicit padding and end tokens count toward the statistics and the score just like any other token.

`fit()`, `bits()`, `bpb()`, and `ppl()` accept three forms of `docs`:

| Form | Document boundaries | Typical use |
| :--- | :--- | :--- |
| Nested sequences or an iterable of documents | Each element is a 1D integer sequence. Wrap one document as `[doc]`. | Small corpora or variable-length documents |
| 2D integer `ndarray` | Each row is one document | Equal-length documents |
| `(flat, lengths)` | Two 1D integer `ndarray` objects holding all token IDs and the token count of each document | Batch tokenizer output or memory-mapped arrays |

A tuple of two NumPy arrays always denotes `(flat, lengths)` and must satisfy `sum(lengths) == len(flat)`. If `a` and `b` are separate documents, pass `[a, b]` or, for equal lengths, `np.stack([a, b])`.

The test set in Section 2 illustrates how token offsets, document lengths, and original byte counts differ:

```text
docs       = [[0, 1], [0, 2, 1]]
flat       = [0, 1, 0, 2, 1]
offsets    = [0, 2, 5]
lengths    = [2, 3]
byte_lens  = [6, 9]
```

`offsets` marks the document boundaries in `flat`. Taking adjacent differences with `lengths = np.diff(offsets)` gives the number of tokens per document. The second document occupies `flat[2:5]`: 3 tokens representing 9 UTF-8 bytes. Use `lengths` to pack the corpus and `byte_lens` to compute BPB.

**Memory use.** The binding can reuse the data buffer of a 2D ID matrix or a packed `flat` or `lengths` array if it is aligned, C-contiguous, and either `uint32` or nonnegative `int32`. A 2D input needs a separate array of row lengths. Fitting also allocates memory for the internal corpus, suffix index, and temporary arrays.

The binding packs an iterable of documents in memory before processing it. It copies each document’s tokens before requesting the next document, so a generator can refill and `yield` the same array repeatedly.

### BytePiece and memory-mapped input

This example requires a version of [BytePiece](https://github.com/bojone/bytepiece) that provides `encode_batch_flat()`. `Tokenizer()` uses the default byte vocabulary. `encode_batch_flat()` returns a flat array of IDs and document offsets. `pack()` converts the offsets to lengths and checks their range before casting to `uint32`.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from any_gram import AnyGram
from bytepiece import Tokenizer

tok = Tokenizer()
train = ['春风雨', '雨春', '风雨', '春风春雨']
test = ['春风', '春雨风']

def pack(texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=2)
    lengths = np.diff(offsets)
    if np.any(lengths < 0) or np.any(lengths > np.iinfo(np.uint32).max):
        raise ValueError('invalid document length')
    return ids, lengths.astype(np.uint32)

with TemporaryDirectory() as folder:
    root = Path(folder)
    for name, data in zip(('ids', 'lengths'), pack(train)):
        np.save(root / name, data)
    flat = np.load(root / 'ids.npy', mmap_mode='r')
    lens = np.load(root / 'lengths.npy', mmap_mode='r')
    with AnyGram().fit((flat, lens), vocab_size=tok.vocab_size) as lm:
        n_bytes = sum(len(t.encode('utf-8')) for t in test)
        print(lm.bpb(pack(test), n_bytes))
    del flat, lens
```

The printed value is the overall BPB for the two test documents tokenized by BytePiece. The vocabulary and IDs differ from those in Section 2. The original text and document boundaries are the same, so the denominator is still 15 bytes.

The `.npy` files preserve array shape and data type. `np.load(..., mmap_mode='r')` opens a read-only mapping. To use the encoded arrays directly in memory, call `AnyGram().fit(pack(train), vocab_size=tok.vocab_size)`.

## 4. Sequence replacement and corpus editing

How many bits would you save by merging several tokens into one? A **replacement perturbation** measures the change in prediction cost across the entire training corpus. Even a local edit can change global counts and affect documents that contain no matches.

A `p → q` rule, written `(old, new)`, replaces `p` consecutive tokens with `q` tokens. Both sides are nonempty 1D sequences of token IDs. `old` uses the current vocabulary; `new` can introduce new IDs. A Grow rule merges a sequence into a new token. A Prune rule splits a token into existing ones. When comparing tokenizations, check that both sides decode to exactly the same bytes.

`delta_bits()` and `delta_bpb()` evaluate each rule independently against the same starting corpus and return the deltas in input order. `delta_bits()` measures the change in total bits. `delta_bpb()` divides that change by the original byte count of the training corpus. **Deltas are measured as after minus before, so negative values indicate savings.** To apply an edit to the corpus, call `replace()`.

### 4.1 Mixed batch: estimate, verify, and apply

The training texts `baaba`, `baaabab`, `ba`, and `babaa` total 19 bytes. The initial vocabulary uses IDs 0–3. The decoding table also lists the candidate token `aba` (ID 4). This example compares a split, a merge, a boundary shift, and a vocabulary expansion using unbounded-order leave-one-document-out loss. It computes a fast estimate (`fast`) and an exact check (`refit`) for each cache setting, then selects a rule using the refitted scores with caching enabled.

```python
import numpy as np
from any_gram import AnyGram

pieces = [b'a', b'b', b'ab', b'ba', b'aba']
train = [[1, 0, 2, 0], [3, 0, 2, 0, 1], [1, 0], [3, 3, 0]]
names = ['split', 'merge', 'shift', 'grow']
rules = [
    ([2], [0, 1]),     # ab -> a | b
    ([1, 0], [3]),     # b | a -> ba
    ([2, 0], [0, 3]),  # ab | a -> a | ba
    ([2, 0], [4]),     # ab | a -> aba
]

def decode(ids):
    return b''.join(pieces[i] for i in ids)

assert all(decode(x) == decode(y) for x, y in rules)
B = sum(len(decode(doc)) for doc in train)
with AnyGram().fit(train, vocab_size=4) as lm:
    refit = {}
    print('cache  rule      fast    refit')
    for cache in (False, True):
        fast = lm.delta_bpb(rules, B, cache=cache)
        refit[cache] = lm.delta_bpb(rules, B, cache=cache, exact=True)
        for name, a, b in zip(names, fast, refit[cache]):
            print(f'{cache!s:5}  {name:5}  {a:+.4f}  {b:+.4f}')

    best = int(refit[True].argmin())
    if refit[True][best] < 0:
        before = lm.train_bpb(B, loo=1, cache=True)
        hits = lm.replace(*rules[best])
        after = lm.train_bpb(B, loo=1, cache=True)
        assert np.isclose(after - before, refit[True][best])
        print(names[best], hits, lm.vocab_size, lm.total_tokens, f'{before:.4f} -> {after:.4f}')
```

```text
cache  rule      fast    refit
False  split  -0.0204  -0.0917
False  merge  -0.0757  +0.4125
False  shift  -0.1914  -0.1624
False  grow   -0.1314  -0.2052
True   split  -0.0847  -0.1172
True   merge  -0.0764  +0.4136
True   shift  -0.1881  -0.1471
True   grow   -0.1397  -0.2116
grow 2 5 12 1.3613 -> 1.1497
```

**Check the signs first, then compare the savings.** With either cache setting, the delta for `merge` changes from negative to positive after refitting. The largest saving comes from `shift` in the `fast` column and `grow` in the `refit` column. Both rules target the same two occurrences of `ab | a`. Applying either rule removes both matches for the other.

**The last line reports the actual edit.** `grow` replaces both occurrences of `ab | a` with ID 4. The vocabulary grows from 4 to 5 and the token count falls from 14 to 12 for the same 19 bytes. With caching enabled, BPB drops from 1.3613 to 1.1497, a delta of approximately `-0.2116`. The assertion compares the measured delta with the refitted delta before rounding.

### 4.2 Candidate screening and verification

Keep `order`, `cache`, and the original byte count fixed when comparing candidates. For each document, exclude the original version before the edit and the rewritten version afterward. Rules with no matches or identical sides have a delta of 0. To count effective rules, exclude these two cases and count duplicates only once.

1. **Screen candidates (`exact=False`, the default).** The engine keeps the original gates at every order, even when a rule introduces new IDs. From order two to unbounded order, eligible rules can share a scan of the corpus to estimate their deltas. Oversized rules receive individual recounts. See [Replacement perturbation §1.4](perturbation_en.md#14-evaluation-paths-for-rule-batches) for the conditions.
2. **Verify candidates (`exact=True`).** Recheck the leading candidates and those with deltas near zero. For each rule independently, the reference delta is the change in score after editing the corpus and refitting from the built-in initial values, up to floating-point rounding. At order one without caching, counts alone give the same result.
3. **Apply and reassess.** Apply the chosen rule with `replace()`, then reassess the remaining candidates on the edited corpus. Rules can interact, so measure the overall change by scoring before and after a sequence of edits. To assess generalization, retokenize an independent held-out set with the new scheme and measure BPB on it.

**How do I check a batch estimate?** At any finite order `n`, call `lm.delta_bits([rule], order=n, cache=cache, exact=False)[0]` for each rule to get a fixed-gate reference. At unbounded order even a single result can be an estimate. If every document before and after the edit is shorter than `2**31 - 1` tokens, check each rule at a finite order strictly greater than all those lengths. Neither side then reaches the raw-count layer, and both predict as at unbounded order.

**How does order one work?** The base model uses the smoothed empirical distribution, which is uniform for an empty training fold. With caching off, both `exact` settings give the same exact delta. With caching on, the engine fully rescores each edited corpus, updating within-document counts after each prediction. `exact=False` keeps the original 11 unigram cache gates, while `exact=True` recalibrates them.

### 4.3 `replace()` and index rebuilding

`replace(old, new)` selects non-overlapping matches from left to right within each document and returns the total hit count. For example, `[0, 0]` matches only once in `[0, 0, 0]`. Inserted tokens become eligible for matching on the next call. Each successive call operates on the corpus produced by the preceding call.

- **Immediate corpus updates.** With `hits` matches, `total_tokens` changes by `hits * (q - p)`. If there is a match, `vocab_size` becomes the larger of the previous vocabulary size and `max(new) + 1`. Unused IDs stay in the vocabulary. To remove entries or renumber IDs, update the tokenizer and refit the model.
- **On-demand index rebuilding.** After an edit, the engine defers rebuilding until the next operation that needs the index. If you make several edits before scoring, reading gate parameters, or saving, the engine rebuilds the index and recalibrates just once, on the final corpus.

## 5. Prediction and generation

Pass the current document prefix as a 1D sequence of token IDs. `ntp(prefix)` returns the next-token probability vector: `p[i]` is the probability of token ID `i`. `gen()` appends each new token to the prefix and returns only the newly generated IDs. When enabled, the cache draws solely on the prefix supplied to this call and any tokens generated during it.

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
prefix = [0]
with AnyGram().fit(train, vocab_size=4) as lm:
    p = lm.ntp(prefix, cache=True)
    assert np.isclose(p.sum(), 1.0)
    greedy = lm.gen(prefix, max_tokens=5, temperature=0, cache=True)
    assert greedy[0] == int(p.argmax())
    print(greedy)
    print(lm.gen(prefix, max_tokens=5, temperature=0.8, seed=42, cache=True))
```

Each line contains 5 new IDs following `[0]`. The first line shows greedy decoding: its first ID matches `p.argmax()`. The second shows a sample at temperature `0.8`. With `seed=42`, you can reproduce the sample in the same environment.

- **Initial distribution.** Omit the prefix or pass `prefix=()` to predict the first token from smoothed global unigram frequencies.
- **Greedy decoding.** At `temperature=0`, each step selects the most probable token, breaking ties by the smallest ID.
- **Temperature sampling.** At temperature $`T \gt 0`$, the sampler normalizes the weights $`p_i^{1/T}`$. `T=1` uses the original distribution. When very small probabilities risk underflow, `gen()` applies temperature in log space. `ntp()` floors the probabilities it returns at the smallest positive `float64`, so applying temperature directly to its output can give different weights.
- **Stopping conditions.** `max_tokens` caps the number of new tokens. To teach the model when to stop, append a dedicated end token to each training document and pass `eos_token=eos_id` at generation time. When `gen()` emits that ID, it includes it in the result and stops.

<details>
<summary>Example: top-k and nucleus (top-p) sampling with ntp()</summary>

At each step, keep the `k` most probable tokens in descending order and renormalize their probabilities. Take tokens from the top of this list until their cumulative probability reaches `p`. Draw one of the selected tokens according to their relative probabilities. Set `k=lm.vocab_size` for nucleus sampling alone. This example uses temperature 1.

```python
import numpy as np
from any_gram import AnyGram

def sample(lm, prefix, limit=8, k=3, p=0.9, seed=42):
    if k < 1 or not 0 < p <= 1:
        raise ValueError('expected k >= 1 and 0 < p <= 1')
    rng = np.random.default_rng(seed)
    ctx = list(prefix)
    start = len(ctx)
    for _ in range(limit):
        probs = lm.ntp(ctx)
        ids = np.argsort(-probs, kind='stable')[:k]
        weights = probs[ids]
        weights /= weights.sum()
        stop = np.searchsorted(weights.cumsum(), p) + 1
        weights = weights[:stop]
        ctx.append(int(rng.choice(ids[:stop], p=weights / weights.sum())))
    return ctx[start:]

with AnyGram().fit([[0, 1, 2], [1, 0, 2]]) as lm:
    print(sample(lm, [0]))
```

The output contains the 8 IDs sampled after `[0]`. Each step calls `ntp()` with the full prefix, including all previously sampled tokens.

</details>

## 6. Saving and loading

`save(path)` writes the training corpus, suffix index, and all 408 calibrated gates to a single `ANYGRAM2` file (`.agm`). Once loaded, the model supports both `cache=False` and `cache=True`. With caching enabled, it reuses the saved cache gates and starts fresh local counts for each document. Save the tokenizer and original byte counts separately.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with TemporaryDirectory() as folder:
    path = Path(folder) / 'model.agm'
    with AnyGram().fit(train, vocab_size=4) as lm:
        lm.save(path)
        expected = [lm.bits(test, cache=c) for c in (False, True)]
    with AnyGram.load(path, n_threads=2, verify=True) as restored:
        actual = [restored.bits(test, cache=c) for c in (False, True)]
        np.testing.assert_allclose(actual, expected)
```

The assertion compares the total bits from the original and reloaded instances. The first entry uses the base model alone; the second enables the document-prefix cache. Each score should agree with its original value within floating-point tolerance.

- **Writing and editing.** `save()` writes a temporary file in the destination directory, then atomically replaces the target. Calling `replace()` on a loaded model edits that instance’s own corpus. Call `save()` again to persist the changes. If the index needs rebuilding, the engine rebuilds it and recalibrates before saving.
- **Loading and verification.** `AnyGram.load()` opens a read-only `mmap` and checks the header, index structure, and parameter bounds by default. `verify=True` also scans the file, verifies an xxHash64-based checksum, and performs additional checks for storage or transfer damage. Establish the file’s provenance separately.
- **Migrating 0.1.3 models.** In 0.2.0, `load()` reads `ANYGRAM2` files. The [converter](../tools/README_en.md) recovers the training documents and vocabulary size from an `ANYGRAM1` file, refits with `fit()`, and saves the result as `ANYGRAM2`. Legacy unigram-only files contain only token frequencies, so refit those models from the original tokenized corpus. To convert a file, run the following command from the project root with an output path that does not yet exist:

  ```bash
  python tools/convert_v1.py old.agm new.agm
  ```

- **Instances and resources.** Leaving a `with` block calls `free()` to release the native handle and file mappings. Fit or load a model before scoring again. Each instance owns its handle exclusively. Both `copy.copy()` and `copy.deepcopy()` raise `TypeError`. To create independent instances, save once and load separately.
- **Concurrent access.** A lock serializes native calls on a single instance. In a multiprocess service, each worker can call `AnyGram.load()` separately so the operating system can share read-only file pages. Allocate `n_threads` per process according to the total number of available cores.

### Memory and storage requirements

**Disk space.** The parameter section occupies `408 × 8 = 3,264` bytes: 84 normalized base gates and 324 cache gates. The size of a large model file depends mainly on the training corpus and suffix index.

**Peak memory during fitting.** Budget for the input arrays, internal corpus, suffix index, and calibration workspace during `fit()`. Vocabulary size, repeated patterns, document lengths, and parallelism all affect memory use. See [Benchmarks](benchmarks_en.md) for measured peaks and file sizes, and [Implementation](implementation_en.md) for file layout and memory allocation.

## 7. API reference

```text
AnyGram(n_threads=1)
fit(docs, vocab_size=None) -> AnyGram
replace(old, new) -> int

bits(docs, order='inf', loo=-1, cache=False, token_wise=False)
train_bits(order='inf', loo=1, cache=False)
bpb(docs, byte_lens, order='inf', loo=-1, cache=False)
train_bpb(byte_lens, order='inf', loo=1, cache=False)
ppl(docs, order='inf', loo=-1, cache=False) -> float

delta_bits(rules, order='inf', cache=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', cache=False, exact=False)

ntp(prefix=(), order='inf', cache=False)
gen(prefix=(), max_tokens=64, order='inf', temperature=1.0,
    eos_token=None, seed=None, cache=False) -> list[int]

save(path) -> None
AnyGram.load(path, n_threads=1, *, verify=False) -> AnyGram
free() -> None
```

### Arguments and return values

| Argument | Values and conventions |
| :--- | :--- |
| `n_threads` | Accepts integers from `1` through `2**32 - 1`. Reading it returns the effective thread limit, capped at 256. After fitting or loading, use `lm.n_threads = 8` to set the limit for subsequent calls. |
| `vocab_size` | Positive integer up to `any_gram.MAX_VOCAB = 2**23 - 1`. Defaults to one plus the largest training ID. Supply it explicitly if the corpus has no tokens. Training and query token IDs must lie in `[0, vocab_size)`. |
| `docs` | Each [input document](#3-corpus-input) can have at most `2**32 - 1` tokens. This limit also applies to rewritten documents during replacement or delta evaluation. |
| `rules` | A [batch of rules](#4-sequence-replacement-and-corpus-editing) given as `(old, new)` pairs. Both sides of all rules in a batch can contain at most `2**32 - 1` IDs in total. |
| `order` | For finite order, use an integer from `1` through `2**31 - 1`. For unbounded order, use `'inf'`, `'infinity'` (both case-insensitive), positive floating-point infinity, or `None`. |
| `loo` | The [leave-one-document-out threshold](#22-document-level-leave-one-out-scoring) accepts finite integers and floating-point numbers up to `1`, including the corresponding NumPy scalars. Booleans are invalid. |
| `byte_lens` | Original byte count, either as a total or by document. Values and their sum must be finite and nonnegative, with a positive sum whenever tokens are present. BPB uses only the sum. |
| `cache`, `token_wise`, `exact`, `verify` | `bool` or `np.bool_`. Pass `verify` by keyword only. |
| `prefix`, `max_tokens` | `prefix` is a 1D sequence of token IDs. For `ntp()`, its length must be less than `2**32 - 1`. For `gen()`, `max_tokens` is a nonnegative integer. Zero returns `[]`; for positive values, the prefix length plus `max_tokens` must be less than `2**32 - 1`. |
| `temperature`, `eos_token`, `seed` | Temperature must be finite and nonnegative. `eos_token` is a valid vocabulary ID or `None` (no end token). `seed` is an integer or `None` (choose a seed at random). |

`fit()` returns the instance itself. Scoring, prediction, and generation methods return the following:

| Method | `order` | Return value |
| :--- | :--- | :--- |
| `bits()`, `bpb()`, `train_bits()`, `train_bpb()` | One order or a nonempty sequence of orders | A `float` for one order; a 1D `float64` array in input order for a sequence |
| `bits(..., token_wise=True)` | One order | A list of 1D `float64` arrays, one per document |
| `ppl()` | One order | A `float` |
| `delta_bits()`, `delta_bpb()` | One order | A 1D `float64` array with one value per rule |
| `ntp()` | One order | A 1D `float64` array of length `vocab_size` |
| `gen()` | One order | A list of newly generated token IDs, including the end token if emitted |

By convention, a test set with no tokens has 0 total bits, 0 BPB, and PPL 1.

### Read-only properties

| Property | Type or shape | Meaning |
| :--- | :--- | :--- |
| `vocab_size` | `int` or `None` | Current vocabulary size; `None` before fitting or after release |
| `total_tokens` | `int` | Token count of the current training corpus; 0 before fitting or after release |
| `base_params` | `float64[7, 4, 3]` | 84 absolute discounts, indexed by bins for layer order, total successor count for the context, and individual successor count |
| `cache_params` | `float64[324]` | 324 document-prefix cache gates: the first 313 for higher orders and the last 11 for order 1 |

Both array properties return copies. The last axis of `base_params` corresponds to counts of `1`, `2`, and `3` or more. Divide the columns by `1`, `2`, and `3`, respectively, to recover the normalized gates stored in the file, up to floating-point rounding. See [Algorithm §2.2](algorithm_en.md#22-unified-hierarchical-gating-and-base-parameterization).
