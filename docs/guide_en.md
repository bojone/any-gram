[Home](../README_en.md) · **Guide** · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](guide.md)

# User guide and API reference

[Setup](#1-installation-and-setup) · [Training and evaluation](#2-training-and-evaluation) · [Corpus input](#3-corpus-input) · [Sequence replacement and corpus editing](#4-sequence-replacement-and-corpus-editing) · [Prediction and generation](#5-prediction-and-generation) · [Saving and loading](#6-saving-and-loading) · [API reference](#7-api-reference)

`AnyGram` takes integer token IDs grouped by document. A tokenizer converts between text and IDs. Use the same mapping for training, scoring and editing. Each Python example runs independently.

| API | Operation | Return value |
| :--- | :--- | :--- |
| `AnyGram(n_threads=1).fit(docs, vocab_size=None)` | Build the suffix index and calibrate the base model and document-prefix cache | Model instance |
| `bits()`, `train_bits()` | Score input documents or the training corpus | Total negative log likelihood in bits; `bits()` also supports per-token output |
| `bpb()`, `train_bpb()`, `ppl()` | Normalize by original bytes or token count | Bits per byte or perplexity |
| `delta_bits()`, `delta_bpb()` | Evaluate each replacement independently | Array of changes in bits or BPB |
| `replace(old, new)` | Edit the training corpus | Number of non-overlapping matches |
| `ntp()`, `gen()` | Predict the next token or generate a continuation | Probability vector or list of new IDs |
| `save(path)`, `AnyGram.load()`, `free()` | Persist models and manage resources | `load()` returns a model instance |

## 1. Installation and setup

System requirements: Linux or macOS, Python 3.8+, NumPy 1.20+, and a C++17 compiler (`g++` or `clang++`).

Install or upgrade from PyPI:

```bash
pip install -U any-gram
```

To install from source, run `pip install .` in the project root containing `pyproject.toml`.

The distribution name is `any-gram` and the import name is `any_gram`. Run the following command outside the source tree to check the installed version and native build environment:

```bash
python -c "import any_gram as ag; print(ag.__version__); print(ag.AnyGram().fit([[0], [1]]).total_tokens)"
```

The expected output is `0.2.0` followed by `2`. On the first model construction or load, the library compiles the C++17 core if it cannot find a binary matching the platform and source fingerprint. Set `CXX` to choose the compiler. The loader prefers the package directory for the binary, then the user cache and a temporary directory. Measure initial compilation separately from fitting or loading.

## 2. Training and evaluation

### 2.1 Model fitting and evaluation metrics

`fit()` builds the suffix index, then calibrates all 408 base and cache gates in one leave-one-document-out pass. Set `order` and `cache` at query time to compare settings on the same model. See [Algorithm](algorithm_en.md).

`vocab_size` must cover every ID used in training and queries. The example vocabulary maps `春 → 0`, `风 → 1`, `雨 → 2`, `雪 → 3` (spring, wind, rain, snow). It requires `vocab_size=4` even though 雪 is absent from training. The test documents 春风 and 春雨风 contain five tokens and 15 UTF-8 bytes in total.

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

`costs[d][t]` is the prediction cost of token `t` in document `d`, counting from zero. Write $`L`$ for the total cost in bits, $`B`$ for the original byte count, and $`N`$ for the number of tokens. For nonempty text:

$$
\mathrm{BPB}=\frac{L}{B}, \qquad \mathrm{PPL}=2^{L/N}.
$$

- **BPB** supports comparisons across tokenizations of the same text with identical document boundaries and byte count $`B`$. The total `15` and the per-document lengths `[6, 9]` are equivalent inputs for `byte_lens`.
- **PPL** supports comparisons under a fixed tokenization. Both metrics use the total corpus loss. An unweighted mean of document-level scores generally differs from the corpus score.
- **Query order.** At finite order `n`, the base model uses at most the last `n-1` tokens as context. The default `order='inf'` uses all matching suffixes. When you pass multiple orders, the results follow the input order.

### 2.2 Document-level leave-one-out scoring

The numeric `loo` threshold controls document-level leave-one-out (LOO) scoring. It accepts finite integers and floating-point numbers up to `1`, including NumPy scalars, and rejects booleans. A negative value uses the full training corpus. A threshold in `[0, 1]` excludes at most one training document per query, keeping the vocabulary and calibrated gates fixed.

| Evaluation | Call | Training statistics |
| :--- | :--- | :--- |
| Held-out loss | `lm.bits(test)` | Full training corpus |
| Training LOO loss | `lm.train_bits()` | Exclude one copy of each document in turn |
| In-sample loss | `lm.train_bits(loo=-1)` | Full training corpus |
| Whole documents or excerpts | `lm.bits(docs, loo=1)` | Exclude one exact copy or a source covering the full query |
| Partial overlap | `lm.bits(docs, loo=0.5)` | Exclude the best match if it covers at least half the query |
| Any positive overlap | `lm.bits(docs, loo=0)` | Require at least one unique match unless the document matches exactly |

**Matching external documents**

1. Check for an exact whole-document match. If several copies exist, exclude one.
2. Otherwise find contiguous spans in the query that occur exactly once in the training corpus. Group them by source document and count the union of the query positions covered by each source.
3. Select the source covering the most positions. Break ties by training order. Coverage is the number of covered positions divided by the query length; it must be positive and at least `loo`. If no source qualifies, use the full corpus.

For example, train on `[[0, 1, 2, 3], [4, 5]]`. The query `[1, 2, 6, 6]` has two covered positions out of four. At `loo=0.5` the scorer excludes all of `[0, 1, 2, 3]` and scores the four query tokens. At `loo=1` it keeps both documents. For the excerpt `[1, 2]`, coverage is 100%, so `loo=1` excludes the first document. Matching uses the entire query regardless of `order`. The prefix cache uses only the preceding query tokens.

`bits()`, `bpb()`, and `ppl()` default to `loo=-1`. `train_bits()`, `train_bpb()`, `delta_bits()`, and `delta_bpb()` default to `loo=1`. These latter methods score the stored training documents, so all thresholds in `[0, 1]` exclude the current training document. `fit()` pools LOO attributions from all training documents to calibrate one set of gates. `train_bits()` reuses those gates in every fold, so the total generally differs from refitting with `fit()` on each fold. Use a separate held-out set for generalization measurements.

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
with AnyGram().fit(train, vocab_size=4) as lm:
    assert np.isclose(lm.train_bits(), lm.bits(train, loo=1))
    assert np.isclose(lm.train_bits(loo=-1), lm.bits(train))
    print(f'{lm.train_bits():.4f}  {lm.bits(train):.4f}')  # 17.8334  15.9560
```

```python
from any_gram import AnyGram

with AnyGram().fit([[0, 1, 2, 3], [4, 5]], vocab_size=7) as lm:
    query = [[1, 2, 6, 6]]
    assert lm.bits(query, loo=0.5) == lm.bits(query, loo=0)
    assert lm.bits(query, loo=0.5001) == lm.bits(query, loo=1) == lm.bits(query)
    assert lm.bits(query, loo=0.5) != lm.bits(query)
    assert lm.bits([[1, 2]], loo=1) > lm.bits([[1, 2]])
```

### 2.3 Document-prefix cache

With `cache=False`, the scorer uses the base distribution. With `cache=True`, it adjusts that distribution using document-local counts. It predicts each token before adding the observed token to the cache and clears the cache at document boundaries. Leave-one-out scoring removes training counts while retaining the observed query prefix.

Token frequencies cover the entire observed prefix, even at `order=1`. Higher orders also use the successors of matching suffixes in that prefix. At order `n` the longest such suffix has `n-1` tokens at most. At `'inf'` all matching suffixes with observed successors contribute. The prefix is empty at a document start, so both settings use the same distribution for `ntp([])` and `gen([], max_tokens=1)`.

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

On these two short test documents, enabling the prefix cache slightly increases BPB. See [Benchmarks](benchmarks_en.md) for comparisons across corpora and tokenizations.

## 3. Corpus input

Each document starts with an empty context. Splitting a document changes the available history, cache resets, and the unit of LOO exclusion. Every token supplied is scored, including explicit padding and end tokens. Document boundaries carry no additional prediction cost.

`fit()`, `bits()`, `bpb()`, and `ppl()` accept three input forms:

| Form | Document boundaries | Typical use |
| :--- | :--- | :--- |
| Nested sequences or an iterable of documents | Each element is a 1D integer sequence. Wrap a single document as `[doc]`. | Short corpora or variable-length documents |
| 2D integer `ndarray` | Each row is one document | Equal-length documents |
| `(flat, lengths)` | Two 1D integer `ndarray` objects holding all token IDs and the token count of each document | Batch tokenizer output or memory-mapped arrays |

A tuple of two NumPy arrays denotes packed input and requires `sum(lengths) == len(flat)`. Pass two separate documents as `[a, b]` or, for equal lengths, as `np.stack([a, b])`. The test set in Section 2 has the following representations:

```text
docs       = [[0, 1], [0, 2, 1]]
flat       = [0, 1, 0, 2, 1]
offsets    = [0, 2, 5]
lengths    = [2, 3]
byte_lens  = [6, 9]
```

Compute `lengths = np.diff(offsets)`. Python can reuse the data buffer of a 2D ID matrix or a packed `flat` or `lengths` array if it is aligned, C-contiguous, and either `uint32` or nonnegative `int32`. A 2D input needs a separate array of row lengths. The index, internal corpus, and temporary arrays require additional memory. A document iterator is first packed in memory. Each document’s tokens are copied into the packed buffer before requesting the next document, so a generator can refill and `yield` the same array repeatedly.

### BytePiece and memory-mapped input

This example requires [BytePiece](https://github.com/bojone/bytepiece) with `encode_batch_flat()`. `Tokenizer()` uses the default byte vocabulary. The `.npy` format preserves array shape and data type; `np.load(..., mmap_mode='r')` opens a read-only mapping.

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

BytePiece assigns the IDs here, so they differ from the four-token vocabulary in Section 2. If the encoded arrays are already in memory, call `lm.fit(pack(train), vocab_size=tok.vocab_size)` directly without writing them to disk.

## 4. Sequence replacement and corpus editing

A `p → q` rule `(old, new)` replaces `p` consecutive tokens with `q` tokens. Both sides are nonempty 1D sequences of IDs. `old` uses the current vocabulary; `new` can introduce IDs. Growing and pruning a vocabulary are opposite directions of the same operation: merge a sequence into a new token (Grow), or split a token into existing ones (Prune). To compare tokenizations, ensure both sides decode to identical bytes.

`delta_bits()` returns one change in training cost per rule in input order: bits after the edit minus bits before it. `delta_bpb()` divides these changes by the original byte count. **Negative values indicate savings.** Each rule is evaluated independently on the same corpus. Apply a chosen edit with `replace()`.

### 4.1 Mixed batch: estimate, verify, and apply

The training texts `baaba`, `baaabab`, `ba`, and `babaa` total 19 bytes. The initial vocabulary contains IDs 0–3. The decoding table also lists the candidate `aba` (ID 4). At unbounded order with `loo=1`, compare a split, a merge, a boundary shift, and a new token. Select one rule using the refitted scores with caching enabled.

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
        fast = lm.delta_bpb(rules, B, loo=1, cache=cache)
        refit[cache] = lm.delta_bpb(rules, B, loo=1, cache=cache, exact=True)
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

With either cache setting, `fast` ranks `shift` first, while `refit` ranks `grow` first. The delta for `merge` changes from negative to positive after refitting. The rules `shift` and `grow` compete for the same two occurrences of `ab | a`, so their deltas cannot be added. Applying `grow` replaces both with ID 4. The vocabulary grows from 4 to 5 and the token count drops from 14 to 12 for the same 19 bytes. With caching enabled, BPB drops by 0.2116.

### 4.2 Candidate screening and verification

Screen a large batch with the default `exact=False`, then check leading candidates and deltas near zero with `exact=True`. In the example, verification changes both the sign of `merge` and the ranking of the top two candidates.

Verification rebuilds the index and recalibrates the model separately for each rule. At order one without caching, counts and lengths suffice, so both modes use the exact count formula. See [Replacement perturbation §1.4](perturbation_en.md#14-evaluation-paths-for-rule-batches) for fast paths and fallbacks.

Reassess the remaining candidates on the new corpus after each edit. For a sequence of edits, measure the actual total change and evaluate BPB on an independent held-out set tokenized with the new scheme.

### 4.3 `replace()` and index rebuilding

`replace(old, new)` selects non-overlapping matches from left to right within each document and returns the hit count. Inserted tokens can match only on a subsequent call. For example, `[0, 0]` matches only once in `[0, 0, 0]`.

Consecutive edits take effect in call order. Each effective edit updates `total_tokens` and `vocab_size` immediately. The next query or save that needs the index rebuilds it once and recalibrates the model. The vocabulary can grow; unused IDs remain allocated. To remove entries or renumber IDs, update the tokenizer and refit on the corresponding corpus.

## 5. Prediction and generation

`ntp(prefix)` returns the next-token probability vector indexed by token ID. `gen()` generates tokens autoregressively and returns only the new IDs. `prefix` is a 1D sequence representing the current document prefix. The cache is local to the call and uses this prefix and any newly generated tokens.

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

- **Prefix.** An empty `prefix=()` starts from smoothed global unigram frequencies.
- **Greedy decoding.** With `temperature=0`, each step selects the most probable token, breaking ties by smallest ID.
- **Temperature sampling.** For $`T \gt 0`$, sampling uses normalized weights $`p_i^{1/T}`$. `T=1` uses the original distribution. An integer `seed` makes the experiment repeatable in the same environment. When probabilities risk underflow, `gen()` applies temperature in log space. `ntp()` floors very small values at the smallest positive `float64`, so applying temperature to its output can give different weights.
- To learn when to stop, append a dedicated end token to each training document and pass `eos_token=eos_id` at generation time. Generation stops after emitting that ID and includes it in the result. `max_tokens` caps the number of new tokens.

<details>
<summary>Example: top-k and nucleus (top-p) sampling with ntp()</summary>

At each step, keep the `k` most probable tokens, renormalize, and take the shortest prefix whose cumulative probability reaches `p`. Sample a token from this prefix. Set `k` to the vocabulary size for nucleus sampling alone. This example uses temperature 1.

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

</details>

## 6. Saving and loading

`save(path)` writes the training corpus, suffix index and all 408 calibrated gates to one `ANYGRAM2` file (`.agm`). Once loaded, the same model supports base queries (`cache=False`) and document-prefix caching (`cache=True`). Each document starts accumulating local statistics from an empty prefix. Store the tokenizer and original byte counts separately.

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

- `save()` writes a temporary file under the destination directory, then atomically replaces the target. `load()` uses a read-only `mmap` on `ANYGRAM2` files and checks the header, index structure and parameter bounds by default. `verify=True` additionally scans the file, verifies an xxHash64-based checksum, and performs extra checks for storage or transfer damage. Establish file provenance separately.
- **Migrating 0.1.3 models**: In 0.2.0, `load()` reads only `ANYGRAM2` files. The [converter](../tools/README_en.md) recovers the training documents and vocabulary size from an `ANYGRAM1` file, retrains with `fit()`, and saves the result as `ANYGRAM2`. Run the following command from the project root with a new output path. Legacy unigram-only files store only token frequencies and require retraining from the original tokenized corpus.

  ```bash
  python tools/convert_v1.py old.agm new.agm
  ```

- `replace()` on a loaded instance edits its own corpus. Use `save()` to persist the changes. Immediately after an effective edit, `save(path)` rebuilds the index and recalibrates the base and cache gates.
- Leaving a `with` block calls `free()` to release the model handle and mappings. Fit or load a model before scoring again. Each instance owns its native handle exclusively. Both `copy.copy()` and `copy.deepcopy()` raise `TypeError`. Use `save()` and `AnyGram.load()` for an independent instance. A lock serializes native calls on a single Python instance. In a multiprocess service each worker can `load()` the model separately so the OS can share read-only file pages. Allocate `n_threads` per process based on the total available cores.

### Memory and storage requirements

The parameter section occupies `408 × 8 = 3,264` bytes: 84 normalized base gates and 324 cache gates. The training corpus and index account for most of the storage in large models.

Peak memory during `fit()` includes the input arrays, internal corpus, suffix index, and calibration workspace. Vocabulary size, repeated patterns, document lengths, and parallelism all affect memory use. See [Benchmarks](benchmarks_en.md) for peak memory and file sizes across corpora and [Implementation](implementation_en.md) for the section layout and memory allocation.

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

delta_bits(rules, order='inf', loo=1, cache=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', loo=1, cache=False, exact=False)

ntp(prefix=(), order='inf', cache=False)
gen(prefix=(), max_tokens=64, order='inf', temperature=1.0,
    eos_token=None, seed=None, cache=False) -> list[int]

save(path) -> None
AnyGram.load(path, n_threads=1, *, verify=False) -> AnyGram
free() -> None
```

### Arguments and return values

- `n_threads` accepts integers from `1` through `2**32 - 1`. The native engine uses up to 256 workers. `fit()` returns the instance itself.
- `vocab_size` defaults to one plus the largest training ID. Supply it explicitly if the corpus has no tokens. Valid IDs are in `[0, vocab_size)`. The maximum vocabulary size is `any_gram.MAX_VOCAB = 2**23 - 1`. Document length (including the rewritten length during `replace()` or delta evaluation) and total IDs on both sides of all rules in one batch are each limited to `2**32 - 1`.
- For finite `order`, pass an integer from `1` through `2**31 - 1`. For unbounded order, pass `'inf'`, `'infinity'`, positive floating-point infinity, or `None`. `bits`, `bpb`, `train_bits`, and `train_bpb` return a `float` for a single order or a 1D `float64` array in the requested order for a nonempty sequence.
- `bits(..., token_wise=True)` accepts one order and returns a list of 1D `float64` arrays, one per document. `ppl`, `delta_*`, `ntp`, and `gen` also require a single order. `delta_*` returns a `float64` array with one value per rule. `ntp` returns a `float64` array of length `vocab_size`.
- `byte_lens` must contain finite nonnegative values with a positive sum whenever tokens are present. An empty test set has zero total bits and PPL 1 by convention.
- `loo` is a [numeric threshold](#22-document-level-leave-one-out-scoring). `cache`, `token_wise`, `exact`, and `verify` accept `bool` or `np.bool_`.

### Read-only properties

| Property | Type or shape | Meaning |
| :--- | :--- | :--- |
| `vocab_size` | `int` or `None` | Current vocabulary size, `None` before fitting |
| `total_tokens` | `int` | Token count of the current training corpus, 0 before fitting |
| `base_params` | `float64[7, 4, 3]` | 84 absolute discounts, indexed by order, row total and successor count |
| `cache_params` | `float64[324]` | 324 prefix-cache gates (313 higher-order gates and 11 `order=1` gates) |

Array properties return copies. The last axis of `base_params` corresponds to counts of `1`, `2` and `3` or more. Divide the columns by `1`, `2` and `3`, respectively, to recover the normalized gates stored in the file. See [Algorithm §2.2](algorithm_en.md#22-unified-hierarchical-gating-and-base-parameterization).
