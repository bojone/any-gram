[Home](../README_en.md) · [Distinction](distinction_en.md) · **User Guide** · [Algorithm](algorithm_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Changelog](CHANGELOG_en.md) &nbsp;|&nbsp; [中文](guide.md) / **English**

# User Guide & API Reference

## 1. `AnyGram`

```python
AnyGram(order='inf', m_prior=1e5, eps=1e-4, n_threads=32, verbose=False)
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `order` | `'inf'` | N-gram order $`n \ge 1`$; `'inf'` (default; also accepts `math.inf` or `None`) fits the unbounded limit ($`n \to \infty`$). A fitted `'inf'` model can be scored at any finite order $`n`$. |
| `m_prior` | `1e5` | Empirical-Bayes prior strength shrinking per-order Chen & Goodman discounts toward the corpus-wide pooled prior $`\bar{D}`$. |
| `eps` | `1e-4` | Additive smoothing mass for unseen tokens at the 1st-order base level. |
| `n_threads` | `32` | Number of C++ worker threads for fitting and scoring (results are bit-identical across thread counts). |
| `verbose` | `False` | Print per-stage fit timings to stderr. |

### API Quick Reference

| Method / Property | Description |
| :--- | :--- |
| `fit(docs, vocab_size=None, compact=True)` | Fit the model and return `self`. `docs` accepts nested sequences, 2D NumPy arrays, or zero-copy `(flat, lens)` (`flat` as contiguous `uint32` or `int32`, `lens` as `uint32`); `compact=False` skips compact encoding and builds an in-memory flat view directly (still supports `save()`). |
| `score(docs, order=None, loo=-1.0, cache=-1.0)` | Return `(total_bits, total_tokens)` where bits = $`-\sum \log_2 P(w_i \mid w_{ \lt i })`$; `order=None` uses the fitted order; `loo < 0` disables LOO and `[0, 1]` sets the overlap threshold; `cache < 0` disables cache and `[0, 1]` sets the full-prefix geometric decay $`\beta`$. |
| `scores(docs, order=None, loo=-1.0, cache=-1.0)` | Return `list[np.ndarray]`, one `float64` array of per-token bits ($`-\log_2 P`$) per document (sums to `score()`'s total bits). |
| `ppl(docs, order=None, loo=-1.0, cache=-1.0)` | Return per-token perplexity $`2^{\text{total\_bits} / \text{total\_tokens}}`$. |
| `bpb(docs, byte_lens, order=None, loo=-1.0, cache=-1.0)` | Return bits per byte $`\text{total\_bits} / \sum \text{byte\_lens}`$. |
| `score_delete_words(docs, splits, order=None, loo=1.0, cache=-1.0)` | First-order perturbation of $`n`$-gram NLL when replacing each candidate $`w \to (a_0, \dots, a_{k-1})`$ ($`k \ge 2`$); `loo` and `cache` follow the same numeric convention as `score()` (negative disables, `[0, 1]` enables); returns `(left_gain, right_gain, counts)` (deletion loss is `-(left_gain + right_gain)`). |
| `next_probs(prefix=(), order=None, cache=-1.0)` | Return exact next-token probability distribution `float64[V]` for an optional `prefix` (normalized; sums to `1` up to ~$`10^{-16}`$ floating-point rounding); supports `cache` decay $`\beta \in [0, 1]`$. |
| `generate(prefix=(), max_tokens=64, order=None, temperature=1.0, eos_token=None, seed=None, cache=-1.0)` | Autoregressively sample up to `max_tokens` new token IDs (`temperature=0` is greedy; supports `cache`). |
| `save(path)` / `AnyGram.load(path, n_threads=32, unpack=False)` | Save or zero-copy `mmap`-load `.agm` (`ANYGRAM1`); `unpack=True` expands to an in-memory flat view for higher scoring throughput. |
| `free()` / `with AnyGram.load(...) as lm:` | Deterministically release C++ buffers and `mmap` handles (also supported via context manager). |
| `order` / `vocab_size` / `global_discount` | Read-only properties: fitted order (`'inf'` or int), vocabulary size, and pooled prior tuple $`(\bar{D}_1, \bar{D}_2, \bar{D}_3)`$. |

## 2. Fit & Score

```python
from any_gram import AnyGram

train_docs = [[10, 25, 300, 10, 25], [25, 300, 4000]]
test_docs = [[10, 25, 300, 4000], [10, 9999]]

# vocab_size must cover all train/test token IDs; defaults to max train ID + 1
lm = AnyGram(order='inf', n_threads=32).fit(train_docs, vocab_size=10000)

for n in (2, 3, 6, 12, 'inf'):
    print(f'n={n}: BPB={lm.bpb(test_docs, [24, 12], order=n):.4f}, PPL={lm.ppl(test_docs, order=n):.2f}')

bits, n_tokens = lm.score(test_docs, order=6)
token_bits = lm.scores(test_docs)  # list[np.ndarray], one float64 per-token-bits array per document

# Exact next-token probability distribution P(. | prefix) as float64[V] (sums to 1 within ~1e-16)
probs = lm.next_probs(prefix=[10, 25], order='inf')

# Autoregressive sampling from an optional (possibly empty) prefix
gen = lm.generate(prefix=[10, 25], max_tokens=32, order='inf',
                  temperature=0.8, eos_token=None, seed=42)
```

`generate()` highlights:
- `prefix` may be empty `()` (sampling the first token from $`P_{\mathrm{emp}}`$); returns only newly generated token IDs (including `eos_token` if hit early).
- `temperature=1.0` samples from the exact model distribution, `temperature=0.0` is greedy decoding, and any positive value rescales by $`P^{1/T}`$; an integer `seed` guarantees reproducible output. Call `next_probs()` directly if you want custom `top_k` / `top_p` filtering.
- Accepts any `order` on the same `'inf'` index (`order=2 / 3 / 6 / 'inf'`).

### Leave-One-Out (LOO) & Anti-Contamination Scoring

`score()`, `scores()`, `bpb()`, and `ppl()` all accept an optional `loo` argument with zero retraining and zero extra `.agm` storage (requires a model fitted with `order >= 2` or `'inf'`):

```python
# 1. 100%-match document-level LOO (loo=1: exact deduction under fixed global discounts; no-op on clean test sets)
train_loo_bpb = lm.bpb(train_docs, train_byte_lens, order='inf', loo=1)

# 2. Anti-contamination scoring (0 <= loo <= 1: e.g. 0.5 catches near-duplicates, 0 deducts closest)
eval_clean_bpb = lm.bpb(test_docs, test_byte_lens, order='inf', loo=0.5)
eval_closest_bpb = lm.bpb(test_docs, test_byte_lens, order='inf', loo=0)
```

| `loo` | Use case | Behavior |
| :--- | :--- | :--- |
| Negative (default `-1.0`) | Standard held-out evaluation | Native streaming scoring without deduction. |
| `1` / `1.0` | In-corpus LOO / exact-copy removal | Deducts a training document's exact counts, $`c^\ast`$, and backoff weights iff the input matches 100% (exact full-document membership `SEP · d · SEP`, including duplicated training docs, or 100% unique-span coverage); becomes a no-op when no 100% match exists. |
| $`0 \lt \tau \lt 1`$ (e.g. `0.5`) | Unknown test sets with possible near-duplicates | Computes each training document $`d'`$'s **unique-span union coverage** $`\mathrm{overlap}(d, d') \in [0, 1]`$; deducts the closest document $`d^\ast`$ iff $`\mathrm{overlap}(d, d^\ast) \ge \tau`$, scoring clean documents natively. |
| `0` / `0.0` | Strictest anti-contamination probe | **Always** deducts the closest matching training document $`d^\ast`$ whenever any unique match exists ($`\mathrm{overlap} \gt 0`$). |

On a 300 MB corpus (32 threads, flat view `compact=False`), `loo=1` reaches **218 MB/s** on training documents (1.38 s for a full 300 MB LOO pass; **407 MB/s** at 64 threads) and **580 MB/s** on clean held-out sets (matching non-LOO, with `+0.0000` shift on clean ZH/EN); `loo=0.5` reaches **498 MB/s** on clean eval, recovering held-out BPB across 90%–100% near-duplicates (`0.3631 → 1.6229` at 98% overlap) while shifting clean ZH/EN BPB by only `+0.002`–`+0.005`.

Two boundary notes: (1) all counts, $`c^\ast`$, and backoff weights are deducted exactly, while global discounts $`\hat{D}_k`$ stay fixed at their full-corpus estimates (differing from discount-refit LOO by the single-document token share $`O(L_d / N)`$); (2) anti-contamination mode deducts at most the single closest training document per input and locates overlap via corpus-unique matches (`occ == 1`)—see [Algorithm §5](algorithm_en.md#5-zero-retrain-document-level-loo--anti-contamination-scoring) for details.

### Full-Prefix Geometric Cache (`cache`)

`score()`, `scores()`, `bpb()`, `ppl()`, `next_probs()`, `generate()`, and `score_delete_words()` all accept an optional `cache` argument (default `-1.0`; negative disables cache, `[0, 1]` sets the geometric decay, symmetric with `loo`). It requires zero retraining and zero `.agm` format changes, works on any existing model at any order ($`1 \le n \le \infty`$), and composes cleanly with `loo` and deletion perturbation:

```python
# Recommended: full-prefix geometric decay cache=0.995 (half-life ~138 tokens, no window cutoff)
eval_bpb = lm.bpb(test_docs, test_byte_lens, order='inf', cache=0.995)

# Composable with LOO, exact next-token probabilities, generation, and deletion perturbation
loo_cache_bpb = lm.bpb(train_docs, train_byte_lens, order='inf', loo=1, cache=0.995)
probs = lm.next_probs(prefix=[10, 25, 300], order='inf', cache=0.995)
gen = lm.generate(prefix=[10, 25, 300], max_tokens=32, seed=42, cache=0.995)
lg, rg, cc = lm.score_delete_words(train_docs, [(300, (10, 25))], order='inf', loo=1, cache=0.995)
```

| `cache` | Behavior |
| :--- | :--- |
| Negative (default `-1.0`) | Disables the cache (native scoring/sampling path). |
| `0` / `0.0` | 1-step recency cache (under $`0^0 = 1`$, places weight $`1`$ solely on the immediately preceding token $`w_{t-1}`$). |
| $`0 \lt \beta \lt 1`$ (recommended `0.995`) | Enables full-prefix exponential decay where a token at distance $`g`$ receives weight $`\beta^{g-1}`$, combined via the Dirichlet–Witten-Bell posterior predictive with prior concentration $`S_t / b(h)`$ (no calibration parameters, strictly normalized). |
| `1` / `1.0` | Uniform full-prefix cache (undecayed in-document empirical token distribution). |

On a 900 MB mixed corpus (50k vocab, 24 MB held-out = 8 MB ZH + 8 MB EN + 8 MB code, 32 threads, flat view), `cache=0.995` reduces BPB substantially across every order at near-native throughput: $`n = 1`$ drops `2.7138 → 2.2649` (`-0.4489` / `-16.5%`, 2,011 MB/s), $`n = 6`$ drops `1.5801 → 1.4459` (`-0.1342` / `-8.5%`, 298 MB/s), and $`n = \infty`$ drops `1.5627 → 1.4261` (`-0.1366` / `-8.7%`, 283 MB/s; ZH `-0.1263`, EN `-0.0771`, code `-0.2063`)—see [Algorithm §7](algorithm_en.md#7-full-prefix-geometric-cache-cache) and [Benchmarks](benchmarks_en.md).

### Zero-copy Large Corpora

For multi-hundred-MB to multi-GB corpora, pass contiguous 1D `uint32` or `int32` token arrays (such as the direct output of BytePiece `encode_batch_flat`) paired with `uint32` document lengths—including `numpy.memmap` arrays—for zero-copy ingestion:

```python
from bytepiece import Tokenizer
from any_gram import AnyGram

tok = Tokenizer('bytepiece.bpk')
ids, offsets = tok.encode_batch_flat(train_texts, num_threads=32)
lens = (offsets[1:] - offsets[:-1]).astype('uint32')
lm = AnyGram(order='inf', n_threads=32).fit((ids, lens), vocab_size=tok.vocab_size)
```

```python
# Build in-memory flat view directly (skips compact encoding; still supports lm.save() later)
lm = AnyGram(order='inf', n_threads=32).fit(train_docs, vocab_size=10000, compact=False)

# General k >= 2 token-replacement LOO perturbation: accepts (M, 3) arrays or (w, (a_0, ..., a_{k-1}))
splits = [(300, (10, 25)), (4000, (10, 25, 300))]
left_gain, right_gain, counts = lm.score_delete_words(train_docs, splits, order='inf', loo=1.0)
deletion_loss = -(left_gain + right_gain)  # smaller (or negative) favors deleting the token
```

## 3. Save & Load

```python
lm.save('model.agm')
with AnyGram.load('model.agm', n_threads=32) as lm2:
    assert lm2.order == lm.order and lm2.vocab_size == lm.vocab_size
lm3 = AnyGram.load('model.agm', n_threads=32, unpack=True)  # flat arrays for max throughput
```

`.agm` is a single binary file (`ANYGRAM1`) using a lossless repeat-only succinct layout (repeated `occ >= 2` sub-automaton + raw token stream + closed-form backoff weights: ~15–20% of flat-array size, or 12–17 B/token, with bit-identical scores). By default, `load()` maps the compact arrays read-only via zero-copy `mmap` with no decompression step, so even multi-GB models load in milliseconds, multiple processes share physical pages, and models larger than RAM still run. When RAM is ample and the model will be scored repeatedly, pass `unpack=True` to expand flat arrays in parallel at load time for maximum throughput (900 MB model, 32 threads, `order='inf'`: `unpack=False` scores 151 / 132 / 145 MB/s on ZH/EN/code vs **299 / 255 / 323 MB/s** with `unpack=True`, a **2.0–2.4×** speedup). A model fitted with `order='inf'` can still be queried at any finite order via `score(docs, order=n)`.

### Memory Footprint & Large Corpora

For `order='inf'`, index memory scales nearly linearly with the token count $`N`$. Adaptive multi-tier indexing keeps peak build memory flat at **37–42 B/token** from 0 GB up to ~5 TB, while the lossless `ANYGRAM1` file is only **12.4–16.9 B/token**, supporting tens to hundreds of GB of text on a single high-memory node:

| Corpus | Tokens | Peak RSS | Model Size | Time |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB (ZH/EN/code, 50k vocab) | 19.6M | 0.82 GB | 0.24 GB | 0.9 s |
| 300 MB (ZH/EN/code, 50k vocab) | 59.4M | 2.43 GB | 0.75 GB | 2.5 s |
| 900 MB (ZH/EN/code, 100k vocab) | 166.7M | 6.69 GB | 2.81 GB | 7.2 s |
| 10 GB (ZH/EN/code, 50k vocab) | 2.06B | 76.2 GB | 28.4 GB | 1.4 min (fit) |
| 30 GB (WuDao ZH, 20k vocab) | 6.94B | 267.3 GB | 109.8 GB | 5.3 min (fit) |

(96M–900M fit-plus-save times were measured with `ANYGRAM1` and 48 threads; 10 GB and 30 GB are fresh end-to-end 64-thread pure fit measurements, with disk save taking 28.6 s and 254.3 s respectively—see [Benchmarks](benchmarks_en.md). Memory uses decimal GB.)

For multi-GB corpora, pass zero-copy `(flat, lens)` via `numpy.memmap` (`flat` as contiguous `uint32` or `int32`, `lens` as `uint32`) to avoid Python list overhead, and set `AnyGram(..., verbose=True)` to monitor stage progress. Saved `.agm` models are scored via zero-copy `mmap`, so the OS page cache handles models larger than available RAM.

## 4. Notes

- **Document boundaries & EOS**: Each document is modeled independently (`<s>` at start; `</s>` is not charged). If you want an explicit stopping EOS token (for a normalized distribution over $`\mathcal{V}^\ast`$ or natural stopping during `generate()`), append `<eos>` as an ordinary token ID from your tokenizer/data pipeline to every document and pass `eos_token=eos_id` to `generate()`.
- **Token IDs**: Non-negative integers `< vocab_size` (supports up to $`V \lt 2^{23}`$, ~8.38M tokens). When passing `(flat, lens)` zero-copy arrays, `lens.sum()` must equal `len(flat)`.
- **Thread safety**: A single model handle is **not thread-safe**—finite-order queries lazily rebuild its top-level backoff cache, so do not call methods concurrently on the same object from multiple threads (especially at different `order` values). Use one `load()` handle per process (physical pages are shared automatically under `mmap`), and batch scoring by `order` within a process.
