[Home](../README_en.md) · **Guide** · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](guide.md)

# User guide and API reference

[Setup](#1-installation-and-setup) · [Training and evaluation](#2-training-and-evaluation) · [Corpus input](#3-corpus-input) · [Replacement and pruning](#4-replacement-and-pruning) · [Prediction and generation](#5-prediction-and-generation) · [Saving and loading](#6-saving-and-loading) · [API reference](#7-api-reference)

`AnyGram` accepts integer token IDs grouped by document. Training, queries, and edits use the same ID mapping. Tokenization and decoding are external to the model. Each Python example runs independently.

| API | Operation | Return value |
| :--- | :--- | :--- |
| `AnyGram(n_threads=1).fit(docs, vocab_size=None)` | Build the index and fit the base model | Model instance |
| `bits()`, `train_bits()` | Score input documents or the training corpus | Total negative log likelihood in bits; `bits()` also supports per-token output |
| `bpb()`, `train_bpb()`, `ppl()` | Normalize by original bytes or token count | Bits per byte or perplexity |
| `delta_bits()`, `delta_bpb()` | Evaluate each replacement independently | Array of changes in bits or BPB |
| `replace(old, new)` | Edit the training corpus | Number of non-overlapping matches |
| `ntp()`, `gen()` | Predict the next token or generate a continuation | Probability vector or list of new IDs |
| `save()`, `AnyGram.load()`, `free()` | Persist models and manage resources | `load()` returns a model instance |

## 1. Installation and setup

System requirements: Linux or macOS, Python 3.8+, NumPy 1.20+, and a C++17 compiler (`g++` or `clang++`).

- **Source:** run `python -m pip install .` in the directory containing `pyproject.toml`.
- **Package index:** if your index carries 0.2.0, run `python -m pip install 'any-gram==0.2.0'`.

The distribution name is `any-gram` and the import name is `any_gram`. Run the following command outside the source tree to check the installed version and native build environment:

```bash
python -c "import any_gram as ag; print(ag.__version__); print(ag.AnyGram().fit([[0], [1]]))"
```

The first call to `AnyGram()` or `AnyGram.load()` compiles `_core.cpp` if no suitable shared library is available. Set `CXX` to select the compiler. The binary is cached by platform and source fingerprint, preferably in the package directory. If that directory is read-only, the loader tries the user cache, then a temporary directory. Time this initial compilation separately.

## 2. Training and evaluation

### 2.1 Model fitting and evaluation metrics

`fit()` builds the index and estimates the base discounts. `vocab_size` must cover every ID used in training and queries. The example vocabulary maps `春 → 0`, `风 → 1`, `雨 → 2`, `雪 → 3` (spring, wind, rain, snow). It requires `vocab_size=4` even though 雪 is absent from training. The test documents 春风 and 春雨风 contain five tokens and 15 UTF-8 bytes in total.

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
8.5561 bits, 0.5704 BPB, 3.2744 PPL
[0.5418 0.6198 0.5704 0.5704]
```

`costs[d][t]` is the prediction cost of token `t` in document `d`, counting from zero. Write $`L`$ for the total cost in bits, $`B`$ for the original byte count, and $`N`$ for the number of tokens. For nonempty text:

$$
\mathrm{BPB}=\frac{L}{B}, \qquad \mathrm{PPL}=2^{L/N}.
$$

- **BPB** supports comparisons across tokenizations of the same text with identical document boundaries and byte count $`B`$. The total `15` and the per-document lengths `[6, 9]` are equivalent inputs for `byte_lens`.
- **PPL** supports comparisons under a fixed tokenization. Both metrics use the total corpus loss. An unweighted mean of document-level scores generally differs from the corpus score.
- **Query order** is set by `order`. A finite order `n` uses at most `n-1` preceding tokens. `'inf'` uses all matching suffixes. Order selection is based on held-out scores.

### 2.2 Document-level leave-one-out scoring

Document-level leave-one-out (LOO) scoring subtracts one copy of the current document from the training counts while holding parameters and class assignments fixed. `bits()` and `bpb()` use full counts by default. `train_bits()` and `train_bpb()` default to LOO.

| Evaluation | Call | Training statistics |
| :--- | :--- | :--- |
| Held-out loss | `lm.bits(test)` | Full training corpus |
| Training LOO loss | `lm.train_bits()` | Exclude one copy of each document in turn |
| In-sample loss | `lm.train_bits(loo=False)` | Full training corpus |
| LOO loss on supplied documents | `lm.bits(docs, loo=True)` | Exclude one exact whole-document match if present |

If the training corpus contains two copies of `[0, 1, 2]`, one remains available when scoring the other. Querying the excerpt `[0, 1]` triggers exclusion only if `[0, 1]` is itself a complete training document. Training uses the LOO loss to fit the parameters, so reserve a separate held-out set for reporting generalization.

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
with AnyGram().fit(train, vocab_size=4) as lm:
    assert np.isclose(lm.train_bits(), lm.bits(train, loo=True))
    assert np.isclose(lm.train_bits(loo=False), lm.bits(train))
    print(f'{lm.train_bits():.4f}  {lm.bits(train):.4f}')  # 17.0308  14.4648
```

### 2.3 Document-prefix cache and word-class modeling

`cache` and `cls` control two independently fitted extensions. Both use the fitted base and the stored corpus. They can be enabled separately or together. Report initial fitting time separately from subsequent query latency.

- **Document-prefix cache** (`cache=True`): use token frequencies and local patterns from the current document prefix. Predict each token before adding it to the cache. Reset at the next document. This causal information remains available during LOO scoring. Even at `order=1`, the cache can use document frequencies accumulated so far.
- **Word-class modeling** (`cls=True`): group left neighbors by their successor distributions. The model first forms up to 64 coarse classes, then subdivides them into up to 256 fine classes across the vocabulary. Prediction backs off from fine to coarse classes. Order-one prediction uses no left neighbor, so `order=1` skips class fitting.

If every document in a batch has zero or one token, scoring covers only document starts. Such a batch, `ntp([])`, and `gen([], max_tokens=1)` all skip fitting both extensions. The default `save(path)` includes only extensions already fitted. Use `save(path, cache=True, cls=True)` to fit and store both explicitly.

```python
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with AnyGram(n_threads=2).fit(train, vocab_size=4) as lm:
    for cache in (False, True):
        for cls in (False, True):
            value = lm.bpb(test, 15, cache=cache, cls=cls)
            print(f'{cache=}, {cls=}: {value:.6f}')
```

The example yields 0.570403 BPB for the base model and 0.570470 with the prefix cache. Enabling word classes gives the same scores in both cases. See [Benchmarks](benchmarks_en.md) for comparisons across corpora and tokenizations.

## 3. Corpus input

Each document starts with an empty context. Splitting a document changes the available history, cache resets, and the unit of LOO exclusion. Every token supplied is scored, including explicit padding and end tokens. Document boundaries carry no additional prediction cost.

`fit()`, `bits()`, `bpb()`, and `ppl()` accept three input forms:

| Form | Document boundaries | Typical use |
| :--- | :--- | :--- |
| Nested sequences or an iterable of documents | Each element is a 1D integer sequence. Wrap a single document as `[doc]`. | Short corpora or variable-length documents |
| 2D NumPy array | Each row is one document | Equal-length documents |
| `(flat, lengths)` | Two 1D NumPy arrays of all token IDs and the token count of each document | Batch tokenizer output or memory-mapped arrays |

Packed input requires `sum(lengths) == len(flat)`. A tuple of two NumPy arrays denotes packed input. Use `[a, b]` for two separate documents. The test set in Section 2 has the following representations:

```text
docs       = [[0, 1], [0, 2, 1]]
flat       = [0, 1, 0, 2, 1]
offsets    = [0, 2, 5]
lengths    = [2, 3]
byte_lens  = [6, 9]
```

Compute `lengths = np.diff(offsets)`. Python can pass C-contiguous `uint32` or nonnegative `int32` arrays for `flat` and `lengths` directly to C++. The index, internal corpus, and temporary arrays require additional memory. A document iterator is first packed in memory.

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

BytePiece assigns the IDs here, so they differ from the four-token vocabulary in Section 2. If the encoded arrays are already in memory, call `lm.fit(pack(train), vocab_size=tok.vocab_size)` directly to skip the file round trip.

## 4. Replacement and pruning

### 4.1 Replacement rules and loss deltas

`delta_bits()` evaluates each rule independently against the current training corpus, leaving the corpus intact. It returns changes in total bits in input order. For the vocabulary `a → 0`, `b → 1`, `ab → 2`, `ba → 3`, the rule `([2], [0, 1])` splits `ab` into `a` and `b`.

$$
\Delta L_r = L(\text{after rule } r) - L(\text{before}), \qquad
\Delta\mathrm{BPB}_r = \frac{\Delta L_r}{B}.
$$

**Negative values mean fewer bits.** The denominator for `delta_bpb()` is the original byte count of the entire training set. To compare tokenizations, ensure the two sides of a rule decode to the same text. This check belongs to the tokenizer because the model sees only IDs.

```python
import numpy as np
from any_gram import AnyGram

pieces = [b'a', b'b', b'ab', b'ba']
train = [[2, 1], [2, 3], [0, 1, 3], [0, 1, 0, 1]]
size = sum(len(pieces[w]) for doc in train for w in doc)
rules = [([2], [0, 1]), ([3], [1, 0])]

with AnyGram().fit(train) as lm:
    before = lm.train_bpb(size)
    estimate = lm.delta_bpb(rules, size)
    refit = lm.delta_bpb(rules, size, exact=True)
    print(estimate.round(4), refit.round(4))
    best = int(np.argmin(refit))
    if refit[best] < 0:
        hits = lm.replace(*rules[best])
        after = lm.train_bpb(size)
        print(best, hits, f'{before:.4f} -> {after:.4f}')
```

```text
[-0.1899  0.5868] [-0.5814 -0.6175]
1 2 1.6438 -> 1.0263
```

The second rule matches twice. Its estimated change is `+0.5868` BPB, compared with `−0.6175` BPB after refitting. Applying it increases the training set from 11 to 13 tokens for the same 15 bytes.

### 4.2 Fast estimates and refits

- `exact=False` uses a fast path when possible. A typical case is a batch of token splits at `order='inf', loo=True`. The fast path holds learned parameters fixed, including class assignments and the selection of class statistics when enabled. Reclustering can change the result substantially.
- `exact=True` normally edits a copy per rule, rebuilds the index, initializes the required modules with the current parameters, refits, and compares scores. The result measures that warm-start refit. With finite optimization steps, a fresh `fit()` can give different numbers. At order one with the prefix cache off, both modes use the [unigram count formula](perturbation_en.md#41-unigram-count-formula).
- **Pruning.** Rank the estimates and refit a shortlist. Limiting the shortlist to negative estimates would exclude the second rule in this example. Measure joint edits on the edited corpus and evaluate BPB on an independently retokenized held-out set.

**Batch eligibility.** The unbounded fast path requires a 32-bit index. Every effective rule must split one token into 2–256 in-vocabulary tokens. With the cache disabled, `loo=True` is required and the replacement must exclude the source ID. A single merge can trigger per-rule refits for the whole batch. Submit splits, merges, and rules introducing new IDs in separate batches. See [Replacement perturbation](perturbation_en.md).

### 4.3 `replace()` and index rebuilding

Use nonempty 1D sequences on both sides. IDs in `old` must belong to the current vocabulary; `new` may introduce IDs. `replace()` selects non-overlapping matches from left to right within each document. It scans the input for matches without rescanning inserted tokens. For example, `[0, 0]` matches only once in `[0, 0, 0]`.

```python
from any_gram import AnyGram

train = [[0, 0, 0], [0]]
with AnyGram().fit(train) as lm:
    assert lm.replace([0, 0], [1]) == 1
    assert lm.total_tokens == 3 and lm.vocab_size == 2
    assert lm.replace([1, 0], [2]) == 1
    assert lm.total_tokens == 2 and lm.vocab_size == 3
    print(lm.train_bits())
```

The two edits produce `[[1, 0], [0]]` and then `[[2], [0]]`. An effective edit immediately updates the token count and vocabulary size and invalidates fitted extensions. Consecutive edits take effect in order. The next operation requiring an index, such as scoring or saving, rebuilds it once. The vocabulary can grow; unused IDs remain allocated. To remove entries or renumber IDs, update the tokenizer and refit on the corresponding corpus.

## 5. Prediction and generation

`ntp(prefix)` returns the next-token probability vector indexed by token ID. `gen()` generates tokens autoregressively and returns only the new IDs. `prefix` is a 1D sequence representing the current document prefix. The cache is local to the call and uses this prefix and any newly generated tokens.

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
prefix = [0]
with AnyGram().fit(train, vocab_size=4) as lm:
    options = dict(cache=True, cls=True)
    p = lm.ntp(prefix, **options)
    assert np.isclose(p.sum(), 1.0)
    greedy = lm.gen(prefix, max_tokens=5, temperature=0, **options)
    assert greedy[0] == int(p.argmax())
    print(greedy)
    print(lm.gen(prefix, max_tokens=5, temperature=0.8, seed=42, **options))
```

- `prefix=()` starts from the smoothed global unigram frequency distribution. With `temperature=0`, each step picks the most probable token, breaking ties by smallest ID. At a positive temperature $`T`$, sample from normalized weights $`p_i^{1/T}`$. `T=1` uses the original distribution. An integer `seed` lets you repeat a sampling experiment in the same environment.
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

`save(path, cache=None, cls=None)` always stores the base model and its internal training corpus. The two optional arguments independently control the cache and class sections:

| Value | When to include the corresponding extension |
| :--- | :--- |
| `None` (default) | Only if already fitted |
| `True` | Always; fit it first if needed |
| `False` | Omit this section while keeping any fitted extension available in memory |

For deployment, `save(path, cache=True, cls=True)` fits and stores both extensions in advance. A base-only file contains the corpus needed to fit extensions after loading. Store the tokenizer and original byte counts separately.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with TemporaryDirectory() as folder:
    full = Path(folder) / 'full.agm'
    base = Path(folder) / 'base.agm'
    with AnyGram().fit(train, vocab_size=4) as lm:
        lm.save(full, cache=True, cls=True)
        lm.save(base, cache=False, cls=False)
        expected = lm.bits(test, cache=True, cls=True)
    with AnyGram.load(full, n_threads=2, verify=True) as restored:
        assert np.isclose(restored.bits(test, cache=True, cls=True), expected)
    with AnyGram.load(base) as restored:
        assert np.isclose(restored.bits(test, cache=True, cls=True), expected)
```

- `save()` writes a temporary file under the destination directory, then atomically replaces the target. `load()` uses a read-only `mmap` and checks the header and index structure by default. `verify=True` additionally scans the file, verifies an xxHash64-based checksum, and performs extra checks for storage or transfer damage. Establish file provenance separately.
- `replace()` on a loaded instance edits its own corpus. Use `save()` to persist the changes. Immediately after an effective edit, `save(path)` rebuilds the base; specify `True` for any extensions you want fitted and saved as well.
- Leaving a `with` block calls `free()` to release the model handle and mappings. Fit or load a model before scoring again. A lock serializes native calls on a single Python instance. In a multiprocess service each worker can `load()` the model separately so the OS can share read-only file pages. Allocate `n_threads` per process based on the total available cores.

### Memory and storage requirements

Measurements use 16 threads. Peak memory is the process high-water mark after the base fit, including input. The full file includes both extensions.

| Training set | Tokens | Peak at base fit | Base file | Full file |
| :--- | ---: | ---: | ---: | ---: |
| `300M` word | 54.17M | 1.17 GiB | 520.4 MiB | 585.6 MiB |
| `byte100M` byte | 100.00M | 1.87 GiB | 812.6 MiB | 812.8 MiB |
| `900M` word | 162.62M | 2.88 GiB | 1.53 GiB | 1.66 GiB |

The vocabulary, repeated patterns, document lengths, and parallelism also affect memory use. Fitting extensions, rebuilding the index, and scoring batches of rules each have their own memory requirements. See [Benchmarks](benchmarks_en.md).

## 7. API reference

```text
AnyGram(n_threads=1)
fit(docs, vocab_size=None) -> AnyGram
replace(old, new) -> int

bits(docs, order='inf', loo=False, cache=False, cls=False, token_wise=False)
train_bits(order='inf', loo=True, cache=False, cls=False)
bpb(docs, byte_lens, order='inf', loo=False, cache=False, cls=False)
train_bpb(byte_lens, order='inf', loo=True, cache=False, cls=False)
ppl(docs, order='inf', loo=False, cache=False, cls=False) -> float

delta_bits(rules, order='inf', loo=True, cache=False, cls=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', loo=True, cache=False, cls=False, exact=False)

ntp(prefix=(), order='inf', cache=False, cls=False)
gen(prefix=(), max_tokens=64, order='inf', temperature=1.0,
    eos_token=None, seed=None, cache=False, cls=False) -> list[int]

save(path, cache=None, cls=None) -> None
AnyGram.load(path, n_threads=1, *, verify=False) -> AnyGram
free() -> None
```

### Arguments and return values

- `n_threads` is a positive integer. The native engine uses up to 256 workers. `fit()` returns the instance itself.
- `vocab_size` defaults to one plus the largest training ID. Supply it explicitly if the corpus has no tokens. Valid IDs are in `[0, vocab_size)`. The maximum vocabulary size is `any_gram.MAX_VOCAB = 2**23 - 1`. Document length and total IDs on both sides of all rules in one batch are each limited to `2**32 - 1`.
- `order` accepts integers from `1` through `2**31 - 1`, `'inf'`, `'infinity'`, positive floating-point infinity, or `None`. The last four choices denote unbounded order. `bits`, `bpb`, `train_bits`, and `train_bpb` return a `float` for a single order or a 1D `float64` array in the requested order for a nonempty sequence.
- `bits(..., token_wise=True)` accepts one order and returns a list of 1D `float64` arrays, one per document. `ppl`, `delta_*`, `ntp`, and `gen` also require a single order. `delta_*` returns a `float64` array with one value per rule. `ntp` returns a `float64` array of length `vocab_size`.
- `byte_lens` must contain finite nonnegative values with a positive sum whenever tokens are present. An empty test set has zero total bits and PPL 1 by convention.
- Use `bool` or `np.bool_` for `loo`, `cache`, `cls`, `token_wise`, `exact`, and `verify`. The two switches on `save()` also accept `None`.

### Read-only properties

| Property | Type or shape | Meaning |
| :--- | :--- | :--- |
| `vocab_size` | `int` or `None` | Current vocabulary size, `None` before fitting |
| `total_tokens` | `int` | Token count of the current training corpus, 0 before fitting |
| `base_params` | `float64[7, 4, 3]` | Base discounts |
| `cache_params` | `float64[16]` | Prefix-cache parameters |
| `cls_params` | `float64[24]` | Word-class parameters |
| `cls_labels` | `uint8[vocab_size]` | Class label for each token ID |

Array properties return copies. Reading `cache_params` fits the prefix cache on demand. Reading `cls_params` or `cls_labels` fits the word-class model on demand. See [Algorithm](algorithm_en.md) for the meaning of each dimension.
