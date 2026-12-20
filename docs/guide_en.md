[Home](../README_en.md) · **Guide** · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](guide.md)

# User Guide & API Reference

Start with [fitting and scoring](#2-fit--score), or [load an existing model](#3-save--load).

### Installation

This guide covers 0.2.0 in development on `main`. It requires Python 3.10+ and NumPy. For word classes, document caching and `ANYGRAM2`, install from source with Git and a C++17 compiler:

```bash
python -m pip install --upgrade git+https://github.com/bojone/any-gram.git
```

Install the stable release with `python -m pip install any-gram`. When upgrading, move `order` to the query methods and [convert existing files](#3-save--load).

## 1. `AnyGram`

```python
from any_gram import AnyGram

lm = AnyGram(m_prior=1e5, eps=1e-4, n_threads=32, verbose=False)
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `m_prior` | `1e5` | Empirical-Bayes prior strength shrinking per-order Chen & Goodman discounts toward the corpus-wide pooled prior $`\bar{D}`$. |
| `eps` | `1e-4` | Additive smoothing mass for unseen tokens at the 1st-order base level. |
| `n_threads` | `32` | Number of C++ worker threads for fitting and scoring (results are bit-identical across thread counts). |
| `verbose` | `False` | Print per-stage fit timings to stderr. |

### API Quick Reference

| API | Purpose |
| :--- | :--- |
| `fit()` | Fit and return the model. `compact=False` builds a flat view. |
| `score()` | Total bits and token count. |
| `scores()` | Per-token $`-\log_2 P`$, one array per document. |
| `ppl()` | Per-token perplexity. |
| `bpb()` | Average bits per byte of the original text. |
| `score_delete_words()` | Estimate how each split changes the total loss. |
| `next_probs()` | Next-token distribution given a prefix. |
| `generate()` | Return only newly generated token IDs. |
| `save()` / `load()` | Save or load an `.agm` file. |
| `free()` | Release memory and mappings. Also supports `with`. |
| `vocab_size` / `global_discount` | Vocabulary size and global discounts. |

<details>
<summary>Method signatures and defaults</summary>

```text
fit(docs, vocab_size=None, compact=True)
score(docs, order='inf', loo=-1.0, cache=False, cls=False)
scores(docs, order='inf', loo=-1.0, cache=False, cls=False)
ppl(docs, order='inf', loo=-1.0, cache=False, cls=False)
bpb(docs, byte_lens, order='inf', loo=-1.0, cache=False, cls=False)
score_delete_words(docs, splits, order='inf', loo=1.0, cache=False, cls=False)
next_probs(prefix=(), order='inf', cache=False, cls=False)
generate(prefix=(), max_tokens=64, order='inf', temperature=1.0,
         eos_token=None, seed=None, cache=False, cls=False)
save(path)
AnyGram.load(path, n_threads=32, unpack=False)
free()
```

</details>

## 2. Fit & Score

Here each byte is a token. With your own tokenizer, set `vocab_size` to cover both training and test IDs. The default is the largest training ID plus one.

```python
from any_gram import AnyGram

train_docs = [list(b'abcabc'), list(b'abdc')]
test_docs = [list(b'abcab'), list(b'abd')]
train_byte_lens = [len(doc) for doc in train_docs]
test_byte_lens = [len(doc) for doc in test_docs]
lm = AnyGram().fit(train_docs, vocab_size=256)

for n in (1, 2, 3, 6, 'inf'):
    bpb = lm.bpb(test_docs, test_byte_lens, order=n)
    ppl = lm.ppl(test_docs, order=n)
    print(f'n={n}: BPB={bpb:.4f}, PPL={ppl:.2f}')

bits, n_tokens = lm.score(test_docs)
token_bits = lm.scores(test_docs)
```

`order` is a query parameter. Use a positive integer for a finite order, or `'inf'` (default), `math.inf` or `None` for unbounded context. Replace `AnyGram(order=6).fit(docs).score(test)` with `AnyGram().fit(docs).score(test, order=6)`. Pass constructor arguments by keyword.

`score()` returns the total bits $`\mathcal{L}`$ (`bits`) and the token count $`N_{\mathrm{eval}}`$ (`n_tokens`). The two metrics use different denominators:

- **BPB** is $`\mathcal{L} / N_{\mathrm{bytes}}`$, where `sum(test_byte_lens)` counts the UTF-8 bytes in the original test texts. Compare tokenizers on the same texts.
- **PPL** is $`2^{\mathcal{L} / N_{\mathrm{eval}}}`$. It depends on tokenization, so keep the tokenizer fixed when comparing models.

### Prediction and generation

```python
prefix = list(b'ab')
probs = lm.next_probs(prefix)
gen = lm.generate(prefix, max_tokens=32, temperature=0.8, seed=42)
```

`next_probs()` returns a `float64` array of length `vocab_size` whose probabilities sum to one.

`generate()` highlights:
- `prefix` may be empty `()` (sampling the first token from $`P_{\mathrm{emp}}`$); returns only newly generated token IDs (including `eos_token` if hit early).
- `temperature=1.0` samples from the exact model distribution, `temperature=0.0` is greedy decoding, and any positive value rescales by $`P^{1/T}`$; an integer `seed` guarantees reproducible output. Call `next_probs()` directly if you want custom `top_k` / `top_p` filtering.
- Both `next_probs()` and `generate()` let you switch `order`, `cls` and `cache` on the same model.

### Leave-One-Out (LOO) & Anti-Contamination Scoring

`score()`, `scores()`, `bpb()`, and `ppl()` all accept an optional `loo` argument with zero retraining and zero extra `.agm` storage:

```python
train_bpb = lm.bpb(train_docs, train_byte_lens, loo=1)
eval_bpb = lm.bpb(test_docs, test_byte_lens, loo=0.5)
```

| `loo` | Use case | Behavior |
| :--- | :--- | :--- |
| Negative (default `-1.0`) | Independent test set | Use the full training statistics. |
| `1` | Training-set cross-validation or exact copies | Exclude one document on an exact match or 100% coverage by unique spans. |
| $`0 \lt \tau \lt 1`$ (e.g. `0.5`) | Possible near duplicates | Exclude the best match if coverage reaches $`\tau`$. |
| `0` | Probe smaller overlaps | Exclude the best match whenever coverage is positive. |

With exclusion enabled, the model first looks for an exact document match. Otherwise it uses spans that occur just once in training. Coverage is the fraction of query positions in the union of matching spans from a given training document. At most one document is excluded, even when the training set contains multiple copies.

Exclusion updates frequencies, continuation counts and backoff weights while keeping full-corpus discounts fixed. With word classes enabled, labels and selected rows stay fixed and votes lost with the document are removed. See [Algorithm §5](algorithm_en.md#5-document-level-leave-one-out-scoring).

<details>
<summary>Throughput and contamination checks on 300 MB</summary>

On a 300 MB corpus (32 threads, flat view `compact=False`), `loo=1` reaches **218 MB/s** on training documents (1.38 s for a full 300 MB LOO pass; **407 MB/s** at 64 threads) and **580 MB/s** on clean held-out sets (matching non-LOO, with `+0.0000` shift on clean ZH/EN); `loo=0.5` reaches **498 MB/s** on clean eval, recovering held-out BPB across 90%–100% near-duplicates (`0.3631 → 1.6229` at 98% overlap) while shifting clean ZH/EN BPB by only `+0.002`–`+0.005`.

</details>

### Word class learning (`cls`)

`fit()` learns up to 64 classes from each token's set of followers. Set `cls=True` to share evidence among members of a class during backoff. The model stores the partition and the selected rows for all orders. Document starts and unigram queries have no predecessor to group, so toggling `cls` gives identical scores there.

Run all four settings on the same model. Each pair changes only `cls`, isolating its contribution at a fixed cache setting:

```python
for cache in (False, True):
    for cls in (False, True):
        bpb = lm.bpb(test_docs, test_byte_lens, order='inf', cache=cache, cls=cls)
        print(f'{cache=}, {cls=}: {bpb:.4f} BPB')
```

On tiny corpora, similar tokens may each get their own class, so some scores can coincide. See [class induction and backoff](algorithm_en.md#8-word-class-learning-cls) and results on [900 MB](benchmarks_en.md#word-class-learning-and-document-caching) and [10 GB](benchmarks_en.md#word-classes-and-cache).

### Online Document Cache (`cache`)

Names introduced in an article and variables defined in a program tend to recur. Set `cache=True` to use words and phrases already seen in the current document. **Predict first, then update. Reset at each document boundary.**

```python
base = lm.bpb(test_docs, test_byte_lens)
adapted = lm.bpb(test_docs, test_byte_lens, cache=True)
held_out = lm.bpb(train_docs, train_byte_lens, loo=1, cache=True)

prefix = list(b'abcab')
probs = lm.next_probs(prefix, cache=True)
gen = lm.generate(prefix, max_tokens=32, seed=42, cache=True)
```

- **Scoring:** `score()`, `scores()`, `bpb()`, and `ppl()` default to `cache=False`. Keep document boundaries and the cache setting fixed when comparing models.
- **Generation:** Each call starts from `prefix`. `generate()` adds newly generated tokens to the cache for that call only.
- **Leave-one-out:** `loo` subtracts a matched document from training counts. The cache still sees the prefix of the document being scored. Neither option modifies the model file.

Caching takes additional scoring time. See the [derivation](algorithm_en.md#7-online-document-cache-cache) and [measurements](benchmarks_en.md#online-document-cache).

### Deletion perturbation

How would the total loss change if you split a token into several pieces? `score_delete_words()` estimates this for multiple candidates at once. The toy substitutions `c` → `ab` and `d` → `abc` illustrate the ID format only.

```python
splits = [(99, (97, 98)), (100, (97, 98, 99))]
left, right, counts = lm.score_delete_words(train_docs, splits, cache=True)
delete_loss = -(left + right)
```

`splits` also accepts a two-dimensional array of ID triples. Smaller losses favor splitting. This method defaults to `loo=1.0`. With `cls=True`, the estimator corrects the base under fixed classes and keeps the word-level approximation for higher-order bridges.

Each candidate is evaluated independently. `left` and `right` are total gains in bits, and `counts` counts source occurrences. See [Deletion perturbations](perturbation_en.md) for a hand calculation and a check against refitting.

### Zero-copy input for large corpora

Besides nested lists and 2D NumPy arrays, `docs` accepts `(flat, lens)`. Use a contiguous 1D `uint32` or `int32` array for `flat`. The `uint32` array `lens` counts tokens per document, not bytes.

The function below takes a loaded BytePiece tokenizer `tok`. Use `compact=False` to skip compact encoding for repeated scoring. You can still save the model later.

```python
def encode_flat(tok, texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=32)
    return ids, (offsets[1:] - offsets[:-1]).astype('uint32')


def evaluate(tok, train_texts, test_texts):
    docs = encode_flat(tok, train_texts)
    sizes = [len(text.encode('utf-8')) for text in test_texts]
    with AnyGram().fit(docs, vocab_size=tok.vocab_size, compact=False) as model:
        return model.bpb(encode_flat(tok, test_texts), sizes)
```

## 3. Save & Load

```python
lm.save('model.agm')
with AnyGram.load('model.agm') as restored:
    assert restored.score(test_docs) == lm.score(test_docs)
```

`AnyGram.load()` accepts only complete `ANYGRAM2` files containing the word index, class statistics and lookup directory. It maps the file with `mmap` by default and validates class data in contiguous runs. `n_threads` controls parallel validation and unpacking.

**Migrating older files.** Run the [converter](../tools/convert_v1.py) from the repository root and choose a new output path:

```bash
python tools/convert_v1.py old.agm new.agm
```

The tool recovers the token stream, document boundaries, vocabulary size, `m_prior` and `eps` from `ANYGRAM1` and calls `fit()` once. Allow time and memory for a full training run. To reproduce old finite-order scores, specify the original order at query time, e.g. `lm.score(docs, order=6)`. Legacy unigram-only files contain only frequencies and require refitting from the original corpus.

Both loading modes give identical scores. The following speeds refer to the earlier word model:

| Loading mode | Best for | Chinese | English | Code |
| :--- | :--- | ---: | ---: | ---: |
| `load(path)` | On-demand mapping, less RAM | 151 | 132 | 145 |
| `load(path, unpack=True)` | Repeated scoring with ample RAM | 299 | 255 | 323 |

Values are scoring throughput on a 900 MB model (MB/s, 32 threads, `order='inf'`).

### Memory Footprint & Large Corpora

The `ANYGRAM1` word model below used **37–42 B/token** at peak and **12–17 B/token** on disk. When planning for `ANYGRAM2`, also allow for working memory during class induction and storage for the [class index](implementation_en.md#36-class-conditioned-columns-classindex).

| Corpus | Tokens | Peak RSS | Model Size | Time |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB (ZH/EN/code, 50k vocab) | 19.6M | 0.82 GB | 0.24 GB | 0.9 s |
| 300 MB (ZH/EN/code, 50k vocab) | 59.4M | 2.43 GB | 0.75 GB | 2.5 s |
| 900 MB (ZH/EN/code, 100k vocab) | 166.7M | 6.69 GB | 2.81 GB | 7.2 s |
| 10 GB (ZH/EN/code, 50k vocab) | 2.06B | 76.2 GB | 28.4 GB | 1.4 min (fit) |
| 30 GB (WuDao ZH, 20k vocab) | 6.94B | 267.3 GB | 109.8 GB | 5.3 min (fit) |

The 96–900 MB runs used 48 threads and include saving. The 10 GB and 30 GB rows report fit time on 64 threads; saving took another 28.6 s and 254.3 s respectively. Memory uses decimal GB. See [Benchmarks](benchmarks_en.md).

For multi-GB corpora, pass zero-copy `(flat, lens)` via `numpy.memmap` (`flat` as contiguous `uint32` or `int32`, `lens` as `uint32`) to avoid Python list overhead, and set `AnyGram(..., verbose=True)` to monitor stage progress. Saved `.agm` models are scored via zero-copy `mmap`, so the OS page cache handles models larger than available RAM.

## 4. Notes

- **Document boundaries & EOS**: Each document is modeled independently (`<s>` at start; `</s>` is not charged). If you want an explicit stopping EOS token (for a normalized distribution over $`\mathcal{V}^\ast`$ or natural stopping during `generate()`), append `<eos>` as an ordinary token ID from your tokenizer/data pipeline to every document and pass `eos_token=eos_id` to `generate()`.
- **Token IDs**: Non-negative integers `< vocab_size` (supports up to $`V \lt 2^{23}`$, ~8.38M tokens). When passing `(flat, lens)` zero-copy arrays, `lens.sum()` must equal `len(flat)`.
- **Thread safety**: A single model handle is **not thread-safe**—finite-order queries lazily rebuild its top-level backoff cache, so do not call methods concurrently on the same object from multiple threads (especially at different `order` values). Use one `load()` handle per process (physical pages are shared automatically under `mmap`), and batch scoring by `order` within a process.
