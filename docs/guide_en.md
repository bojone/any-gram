[[中文](guide.md)|English]

# User Guide & API Reference

## 1. `AnyGram`

```python
AnyGram(order='inf', m_prior=1e5, eps=1e-4, n_threads=32, verbose=False)
```

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `order` | `'inf'` | N-gram order $`n \ge 1`$; `'inf'` (default; also accepts `math.inf` or `None`) fits the unbounded limit ($`n \to \infty`$). A fitted `'inf'` model can be scored at any finite order $`n`$. |
| `m_prior` | `1e5` | Empirical-Bayes prior strength shrinking per-order Chen & Goodman discounts toward the corpus-wide pooled prior $`\bar{D}`$. |
| `eps` | `1e-4` | Additive smoothing mass for unseen tokens at the unigram base level. |
| `n_threads` | `32` | Number of C++ worker threads for fitting and scoring (results are bit-identical across thread counts). |
| `verbose` | `False` | Print per-stage fit timings to stderr. |

### API Quick Reference

| Method / Property | Description |
| :--- | :--- |
| `fit(docs, vocab_size=None)` | Fit the model and return `self`. `docs` accepts nested sequences, 2D NumPy arrays, or zero-copy `(flat_uint32, lens_uint32)`. |
| `score(docs, order=None)` | Return `(total_bits, total_tokens)` where bits = $`-\sum \log_2 P(w_i \mid w_{ < i })`$; `order=None` uses the fitted order. |
| `scores(docs, order=None)` | Return `list[np.ndarray]`, one `float64` array of per-token bits ($`-\log_2 P`$) per document (sums to `score()`'s total bits). |
| `ppl(docs, order=None)` | Return per-token perplexity $`2^{\text{total\_bits} / \text{total\_tokens}}`$. |
| `bpb(docs, byte_lens, order=None)` | Return bits per byte $`\text{total\_bits} / \sum \text{byte\_lens}`$. |
| `next_probs(prefix=(), order=None)` | Return exact next-token probability distribution `float64[V]` (sums to `1`) for an optional `prefix`. |
| `generate(prefix=(), max_tokens=64, order=None, temperature=1.0, eos_token=None, seed=None)` | Autoregressively sample up to `max_tokens` new token IDs (`temperature=0` is greedy). |
| `save(path)` / `AnyGram.load(path, n_threads=32, unpack=False)` | Save or zero-copy `mmap`-load `.agm` (`ANYGRAM1`); `unpack=True` expands to flat `FlatNode` arrays. |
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

# Exact next-token probability distribution P(. | prefix) as float64[V] (sums to 1)
probs = lm.next_probs(prefix=[10, 25], order='inf')

# Autoregressive sampling from an optional (possibly empty) prefix
gen = lm.generate(prefix=[10, 25], max_tokens=32, order='inf',
                  temperature=0.8, eos_token=None, seed=42)
```

`generate()` highlights:
- `prefix` may be empty `()` (sampling the first token from $`P_{\mathrm{emp}}`$); returns only newly generated token IDs (including `eos_token` if hit early).
- `temperature=1.0` samples from the exact model distribution, `temperature=0.0` is greedy decoding, and any positive value rescales by $`P^{1/T}`$; an integer `seed` guarantees reproducible output. Call `next_probs()` directly if you want custom `top_k` / `top_p` filtering.
- Accepts any `order` on the same `'inf'` index (`order=2 / 3 / 6 / 'inf'`).

### Zero-copy Large Corpora

Pass `(flat_uint32, lens_uint32)`—including `numpy.memmap` arrays—to avoid Python list overhead:

```python
from bytepiece import Tokenizer
from any_gram import AnyGram

tok = Tokenizer('bytepiece.bpk')
ids, offsets = tok.encode_batch_flat(train_texts, num_threads=32)
lens = (offsets[1:] - offsets[:-1]).astype('uint32')
lm = AnyGram(order='inf', n_threads=32).fit((ids, lens), vocab_size=tok.vocab_size)
```

## 3. Save & Load

```python
lm.save('model.agm')
with AnyGram.load('model.agm', n_threads=32) as lm2:
    assert lm2.order == lm.order and lm2.vocab_size == lm.vocab_size
lm3 = AnyGram.load('model.agm', n_threads=32, unpack=True)  # flat arrays for max throughput
```

`.agm` is a single binary file (`ANYGRAM1`) using a lossless repeat-only succinct layout (repeated `occ >= 2` sub-automaton + raw token stream + closed-form backoff weights: ~15–20% of flat-array size, or 12–17 B/token, with bit-identical scores). By default, `load()` maps the compact arrays read-only via zero-copy `mmap` with no decompression step, so even multi-GB models load in milliseconds, multiple processes share physical pages, and models larger than RAM still run. When RAM is ample and the model will be scored repeatedly, pass `unpack=True` to expand flat arrays in parallel at load time for maximum throughput. A model fitted with `order='inf'` can still be queried at any finite order via `score(docs, order=n)`.

### Memory Footprint & Large Corpora

For `order='inf'`, index size scales linearly with the token count $`N`$. With $`M = N + D + 1`$ denoting the stream length including $`D`$ document separators, the engine uses 32-bit indices when $`3M < 2^{32}`$ and switches automatically to 64-bit indices beyond: under the parallel suffix-array + parallel reversed suffix-tree + direct-climb virtual-tree Weiner-link builder, peak build RSS is only **~38–42 B/token (32-bit)** and **~56–57 B/token (64-bit)** on 10 GB / 30 GB corpora, while the lossless `ANYGRAM1` file is only **12.4–16.9 B/token**, supporting tens to hundreds of GB of text on a single high-memory node:

| Corpus | Tokens | Peak RSS | Model Size | Time |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB (ZH/EN/code, 50k vocab) | 19.6M | 0.82 GB | 0.24 GB | 0.9 s |
| 300 MB (ZH/EN/code, 50k vocab) | 59.4M | 2.43 GB | 0.75 GB | 2.5 s |
| 900 MB (ZH/EN/code, 100k vocab) | 166.7M | 6.69 GB | 2.81 GB | 7.2 s |
| 10 GB (ZH/EN/code, 50k vocab) | 2.06B | 118.5 GB | 28.4 GB | 2.1 min (fit) |
| 30 GB (WuDao ZH, 20k vocab) | 6.94B | 390.6 GB | 109.8 GB | 7.6 min (fit) |

(96M–900M fit-plus-save times were measured with `ANYGRAM1` and 48 threads; 10 GB and 30 GB are fresh end-to-end 64-thread pure fit measurements, with disk save taking 28.6 s and 254.3 s respectively—see [Benchmarks](benchmarks_en.md). Memory uses decimal GB.)

For multi-GB corpora, pass `(flat_uint32, lens_uint32)` via `numpy.memmap` to avoid Python list overhead, and set `AnyGram(..., verbose=True)` to monitor stage progress. Saved `.agm` models are scored via zero-copy `mmap`, so the OS page cache handles models larger than available RAM.

## 4. Notes

- **Document boundaries & EOS**: Each document is modeled independently (`<s>` at start; `</s>` is not charged). If you want an explicit stopping EOS token (for a normalized distribution over $`\mathcal{V}^\ast`$ or natural stopping during `generate()`), append `<eos>` as an ordinary token ID from your tokenizer/data pipeline to every document and pass `eos_token=eos_id` to `generate()`.
- **Token IDs**: Non-negative integers `< vocab_size` (supports up to $`V < 2^{23}`$, ~8.38M tokens). When passing `(flat, lens)` zero-copy arrays, `lens.sum()` must equal `len(flat)`.
- **Thread safety**: A single model handle is **not thread-safe**—finite-order queries lazily rebuild its `gamma_top` cache, so do not call methods concurrently on the same object from multiple threads (especially at different `order` values). Use one `load()` handle per process (physical pages are shared automatically under `mmap`), and batch scoring by `order` within a process.
