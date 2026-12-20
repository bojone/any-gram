[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · **Comparison** · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](distinction.md)

# Comparing language model engines

## 1. Choosing an engine

| Task | Tool | When to use it |
| :--- | :--- | :--- |
| Compare tokenizers, vocabularies, or context lengths | **any-gram** | Fit once and compare smoothed probabilities and BPB across orders. |
| Serve a fixed-order model | **KenLM** | Use `probing` for lookup latency or `trie-q8` to reduce storage. |
| Retrieve text, count matches, or check contamination | **infini-gram** | Search a large corpus for exact matches or interpolate with a neural model. |

KenLM (Heafield, 2011/2013) and any-gram both provide smoothed scores. Official infini-gram (Liu et al., 2024) uses unsmoothed counts. It assigned zero probability to 56–59% of positions in these held-out sets, so its standalone BPB is infinite.

## 2. Setup & Metrics

We use the three corpus sizes, hardware and BPB definition in [Benchmarks](benchmarks_en.md#1-setup--metrics). Each size uses two BytePiece 0.9.3 (L2R) vocabularies. Within each setting all engines receive identical token streams and score documents independently.

Sections 3 and 4 compare the `ANYGRAM1` word model with the other engines. For the effects of `cls` and `cache`, see the [four settings on a single model](benchmarks_en.md#word-classes-and-cache). Section 5 covers the current API.

- **Baselines**: **KenLM 0.3.0** (`lmplz` + `build_binary`, Modified Kneser-Ney with `--discount_fallback`, default `KENLM_MAX_ORDER=6`; both **probing** hash-table and **8-bit quantized array-trie** formats) and **official infini-gram** (unsmoothed suffix-array index).

## 3. Accuracy, Training Cost & Model Size

![Build Speed, Footprint and Scoring Throughput vs. KenLM and infini-gram](assets/engine_comparison.svg)

- **Low-order parity**: `any-gram` BPB-6 is within 0.01–0.11% of KenLM-6; the models differ in discount shrinkage and single-`<s>` boundary truncation vs KenLM padding.
- **Unbounded gain**: On the **same** index, $`n = \infty`$ lowers BPB below KenLM-6 by **0.25–1.31%** on mixed text and **0.8–4.4%** on code across all six settings.

Tables are grouped by corpus and vocabulary size. Build time includes binary conversion. The two any-gram rows share one index; the infini-gram entry covers indexing only.

### 900 MB · 100k

| Engine | Build (s) | Peak (GB) | File (MB) | Mix BPB | Code BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 172.8 | **3.90** | 2410 | 1.8044 | 1.4909 |
| KenLM-3 (trie-q8) | 222.6 | **3.90** | **451** | 1.8056 | 1.4921 |
| KenLM-6 (probing) | 596.2 | 11.69 | 11689 | 1.7237 | 1.3368 |
| KenLM-6 (trie-q8) | 846.4 | 8.60 | 2362 | 1.7244 | 1.3372 |
| any-gram · 6 | **7.2** | 6.69 | 2815 | 1.7238 | 1.3355 |
| any-gram · ∞ | **7.2** | 6.69 | 2815 | **1.7110** | **1.2995** |
| infini-gram | 212.9 | 6.68 | 2003 | ∞ | — |

<details>
<summary>900 MB · 16k</summary>

| Engine | Build (s) | Peak (GB) | File (MB) | Mix BPB | Code BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 108.3 | **3.31** | 1394 | 1.8713 | 1.6179 |
| KenLM-3 (trie-q8) | 137.6 | **3.31** | **225** | 1.8728 | 1.6192 |
| KenLM-6 (probing) | 533.0 | 11.72 | 11716 | 1.6600 | 1.2845 |
| KenLM-6 (trie-q8) | 826.4 | 8.60 | 2148 | 1.6601 | 1.2848 |
| any-gram · 6 | **13.9** | 9.13 | 3137 | 1.6612 | 1.2853 |
| any-gram · ∞ | **13.9** | 9.13 | 3137 | **1.6383** | **1.2285** |
| infini-gram | 302.9 | 9.57 | 2871 | ∞ | — |

</details>

<details>
<summary>300 MB · 50k</summary>

| Engine | Build (s) | Peak (GB) | File (MB) | Mix BPB | Code BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 58.4 | 2.66 | 834 | 1.9737 | 1.7147 |
| KenLM-3 (trie-q8) | 75.3 | 2.66 | **151** | 1.9747 | 1.7156 |
| KenLM-6 (probing) | 207.3 | 4.79 | 4099 | 1.9031 | 1.5959 |
| KenLM-6 (trie-q8) | 311.7 | 4.79 | 805 | 1.9037 | 1.5962 |
| any-gram · 6 | **2.5** | 2.43 | 747 | 1.9039 | 1.5956 |
| any-gram · ∞ | **2.5** | 2.43 | 747 | **1.8946** | **1.5701** |
| infini-gram | 77.3 | **2.39** | 715 | ∞ | — |

</details>

<details>
<summary>300 MB · 16k</summary>

| Engine | Build (s) | Peak (GB) | File (MB) | Mix BPB | Code BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 44.6 | **2.54** | 598 | 1.9954 | 1.7528 |
| KenLM-3 (trie-q8) | 57.5 | **2.54** | **98** | 1.9971 | 1.7538 |
| KenLM-6 (probing) | 204.9 | 5.07 | 4158 | 1.8525 | 1.5471 |
| KenLM-6 (trie-q8) | 305.1 | 5.07 | 765 | 1.8534 | 1.5474 |
| any-gram · 6 | **3.6** | 3.19 | 973 | 1.8541 | 1.5481 |
| any-gram · ∞ | **3.6** | 3.19 | 973 | **1.8407** | **1.5144** |
| infini-gram | 84.8 | 3.03 | 909 | ∞ | — |

</details>

<details>
<summary>96 MB · 50k</summary>

| Engine | Build (s) | Peak (GB) | File (MB) | Mix BPB | Code BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 23.9 | 2.27 | 368 | 1.9694 | 1.9141 |
| KenLM-3 (trie-q8) | 31.9 | 2.27 | **68** | 1.9692 | 1.9145 |
| KenLM-6 (probing) | 75.8 | 1.95 | 1539 | 1.9287 | 1.8530 |
| KenLM-6 (trie-q8) | 117.1 | 1.95 | 304 | 1.9285 | 1.8532 |
| any-gram · 6 | **0.9** | 0.82 | 243 | 1.9296 | 1.8529 |
| any-gram · ∞ | **0.9** | 0.82 | 243 | **1.9238** | **1.8384** |
| infini-gram | 18.7 | **0.79** | 236 | ∞ | — |

</details>

<details>
<summary>96 MB · 16k</summary>

| Engine | Build (s) | Peak (GB) | File (MB) | Mix BPB | Code BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 20.9 | 2.24 | 283 | 1.9483 | 1.9060 |
| KenLM-3 (trie-q8) | 28.1 | 2.24 | **47** | 1.9489 | 1.9070 |
| KenLM-6 (probing) | 84.9 | 2.06 | 1612 | 1.8503 | 1.7767 |
| KenLM-6 (trie-q8) | 127.0 | 2.06 | 298 | 1.8503 | 1.7770 |
| any-gram · 6 | **1.4** | 1.08 | 320 | 1.8523 | 1.7783 |
| any-gram · ∞ | **1.4** | 1.08 | 320 | **1.8443** | **1.7588** |
| infini-gram | 16.2 | **1.01** | 303 | ∞ | — |

</details>

- **Build time & all orders in one file**: `any-gram` fit + save is **38–88×** faster than building a single KenLM-6 `probing` model (**60–136×** faster than `trie-q8`), yet one `.agm` file serves **every order $`1..\infty`$** while each KenLM file stores only one order. (Note: KenLM `lmplz` uses bounded-RAM on-disk sorting, and official `infini-gram` uses an out-of-core Rust merger engineered for trillion-token corpora; their fixed disk I/O overhead is more visible at 96–900 MB than at trillion scale.)

## 4. Inference (Scoring) Throughput & Load Latency

Steady-state throughput on **mixed held-out document prefixes** (ZH + EN + Code; a shared document-count cap targeting at most 32 MB per domain, identical token streams for all engines), best of 2 (`1T`) or 3 (`32T`) timed runs after one warm-up pass (`any-gram` scored with `unpack=True` flat arrays). MB/s uses each full domain’s average bytes/token to estimate prefix bytes; M tok/s uses exact token counts. `1T` = single thread; `32T` = 32 threads. Load latency measures only opening and mapping the file in a fresh process, not faulting every model page into RAM.

Single-thread throughput at unbounded order was 81–113% of KenLM-6 `probing`. With 32 threads it was 2.0–6.6× that of `probing` and 2.3–4.5× that of `trie-q8` across all six settings.

### 900 MB · 100k

| Engine | Load (ms) | 1T (MB/s) | 32T (MB/s) | 32T (M tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 95.4 | **24.3** | 85.6 | 15.9 |
| KenLM-3 (trie-q8) | 16.5 | 13.7 | 95.7 | 17.8 |
| KenLM-6 (probing) | 369.3 | 14.9 | 41.1 | 7.6 |
| KenLM-6 (trie-q8) | 93.0 | 7.0 | 60.5 | 11.3 |
| any-gram · 3 | **3.6** | 19.7 | **317.3** | **59.1** |
| any-gram · 6 | 3.7 | 18.1 | 303.5 | 56.5 |
| any-gram · ∞ | 4.3 | 16.9 | 272.9 | 50.8 |

<details>
<summary>900 MB · 16k</summary>

| Engine | Load (ms) | 1T (MB/s) | 32T (MB/s) | 32T (M tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 72.4 | **18.7** | 78.6 | 20.3 |
| KenLM-3 (trie-q8) | 13.8 | 12.5 | 82.1 | 21.2 |
| KenLM-6 (probing) | 568.6 | 10.8 | 30.6 | 7.9 |
| KenLM-6 (trie-q8) | 99.1 | 4.2 | 42.4 | 11.0 |
| any-gram · 3 | 5.5 | 14.6 | **211.7** | **54.8** |
| any-gram · 6 | **4.0** | 11.3 | 188.9 | 48.9 |
| any-gram · ∞ | 4.1 | 10.2 | 154.0 | 39.8 |

</details>

<details>
<summary>300 MB · 50k</summary>

| Engine | Load (ms) | 1T (MB/s) | 32T (MB/s) | 32T (M tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 38.8 | **29.6** | 171.0 | 35.9 |
| KenLM-3 (trie-q8) | 7.4 | 17.5 | 185.4 | 39.0 |
| KenLM-6 (probing) | 217.3 | 21.3 | 75.9 | 15.9 |
| KenLM-6 (trie-q8) | 38.3 | 9.2 | 110.6 | 23.2 |
| any-gram · 3 | **3.4** | 19.5 | 359.6 | 75.6 |
| any-gram · 6 | 3.7 | 18.9 | **369.4** | **77.6** |
| any-gram · ∞ | **3.4** | 17.8 | 347.8 | 73.1 |

</details>

<details>
<summary>300 MB · 16k</summary>

| Engine | Load (ms) | 1T (MB/s) | 32T (MB/s) | 32T (M tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 22.0 | **28.9** | 174.6 | 45.7 |
| KenLM-3 (trie-q8) | 4.1 | 15.3 | 165.6 | 43.3 |
| KenLM-6 (probing) | 185.7 | 13.3 | 81.8 | 21.4 |
| KenLM-6 (trie-q8) | 38.0 | 6.0 | 82.4 | 21.6 |
| any-gram · 3 | 4.6 | 16.6 | **284.7** | **74.5** |
| any-gram · 6 | 5.3 | 13.4 | 233.5 | 61.1 |
| any-gram · ∞ | **3.5** | 13.0 | 197.9 | 51.8 |

</details>

<details>
<summary>96 MB · 50k</summary>

| Engine | Load (ms) | 1T (MB/s) | 32T (MB/s) | 32T (M tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 10.4 | **39.0** | 299.6 | 61.8 |
| KenLM-3 (trie-q8) | 4.0 | 23.9 | 260.7 | 53.7 |
| KenLM-6 (probing) | 51.5 | 29.6 | 190.0 | 39.2 |
| KenLM-6 (trie-q8) | 14.5 | 14.3 | 180.4 | 37.2 |
| any-gram · 3 | **3.2** | 26.9 | **451.0** | **93.0** |
| any-gram · 6 | 4.7 | 25.7 | 446.5 | 92.1 |
| any-gram · ∞ | 3.5 | 25.9 | 415.5 | 85.7 |

</details>

<details>
<summary>96 MB · 16k</summary>

| Engine | Load (ms) | 1T (MB/s) | 32T (MB/s) | 32T (M tok/s) |
| :--- | ---: | ---: | ---: | ---: |
| KenLM-3 (probing) | 12.8 | **37.2** | **302.9** | **78.8** |
| KenLM-3 (trie-q8) | 3.3 | 18.1 | 215.1 | 55.9 |
| KenLM-6 (probing) | 58.4 | 20.8 | 141.3 | 36.7 |
| KenLM-6 (trie-q8) | 17.3 | 8.4 | 123.2 | 32.0 |
| any-gram · 3 | 4.3 | 20.4 | 298.1 | 77.5 |
| any-gram · 6 | 8.2 | 17.3 | 281.9 | 73.3 |
| any-gram · ∞ | **3.2** | 16.9 | 284.9 | 74.1 |

</details>

- **Load latency**: Pure `mmap` open plus first unbounded-order query takes **3.2–4.3 ms** across all six `any-gram` models (up to 3.1 GB)—**15–139×** faster than KenLM-6 `probing` (52–569 ms, which populates its hash table into RAM). A first finite-order query adds ~1–4 ms to lazily build the top-level backoff cache (included in the finite-order load-latency rows above).

## 5. Usability & Engineering Integration

| Dimension | any-gram | KenLM 0.3.0 | Official infini-gram |
| :--- | :--- | :--- | :--- |
| Dependencies & install | [Installation](guide_en.md#installation) · NumPy at runtime, C++17 for source builds | CMake + Boost + Eigen + zlib/lzma | Rust (`cargo`) indexer + C++ engine + pybind11 |
| Training interface | One-line Python `AnyGram().fit(docs)` | CLI `lmplz` → text ARPA → `build_binary` (Python API is read-only) | Rust CLI indexer → C++ query engine |
| Data input | In-memory `int32` / `uint32` / NumPy / `memmap` (zero-copy) | Space-delimited text file on disk + large ARPA temp files | Raw binary token file + suffix array on disk |
| Multi-order support | **Fit once, query any $`1 \le n \le \infty`$** | Retrain per order; recompile to exceed order 6 | Unbounded raw counts only |
| Smoothed PPL / BPB | Built-in `ppl()` / `bpb()` (exact $`\log_2`$) | Returns $`\log_{10}`$ with `</s>` charged by default | Not provided ($`P=0`$ on 56–59% of tokens) |
| LOO & anti-contamination | Built-in `loo` parameter (zero-retrain document-level LOO under fixed global discounts + automatic near-duplicate deduction) | Requires $`D`$ separate refits; no built-in anti-contamination scoring | No smoothed scoring |
| Model loading | `AnyGram.load()` maps the file read-only by default and validates class data in parallel. | `kenlm.Model()` (default `POPULATE_OR_READ` into RAM; C++ supports `LAZY` `mmap`) | Memory-mapped suffix array |

## 6. Related tools

- **Fixed-order modeling:** SRILM, IRSTLM, MITLM, and OpenGrm NGram offer a range of training and smoothing tools.
- **Corpus search:** infini-gram mini uses an FM-index and Rusty-DAWG uses a compact suffix automaton. SoftMatcha 2 targets soft pattern matching; Cascade targets GPU-based external suffix-array construction.
- **Compression and teaching:** PPM and CTW are common in lossless compression over small alphabets. `nltk.lm` is useful for exploring smoothing methods in Python.
