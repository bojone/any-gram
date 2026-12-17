[Home](../README_en.md) · **Distinction** · [User Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Changelog](CHANGELOG_en.md) &nbsp;|&nbsp; [中文](distinction.md) / **English**

# How any-gram Differs from Existing Tools

## 1. Positioning: Not Reinventing the Wheel

`any-gram` started from a concrete evaluation question: **as context order $`n`$ grows from $`1`$ to $`\infty`$, how does language-model cross-entropy (BPB) change across tokenizers, vocab sizes, and domains?** Answering this requires an $`n`$-gram model that is *simultaneously* unbounded in order, strictly smoothed, and defined by one consistent formula across all orders. Existing tools each cover part of this space:

- **KenLM** (Heafield, 2011/2013) is the industry standard for large **fixed-order** MKN models, but: (1) it is capped at order 6 unless recompiled with a larger `KENLM_MAX_ORDER`; (2) every order requires a separate training + ARPA conversion pass; (3) naively extending per-order Good-Turing discounts to high orders degenerates ($`D_{k,1} \to 1`$ as almost all long $`k`$-grams become singletons, zeroing out their probability mass); and (4) its Python API is read-only—training goes through on-disk text and large ARPA intermediate files.
- **Official infini-gram** (Liu et al., COLM 2024) builds an unsmoothed suffix-array index for exact unbounded substring retrieval at trillion-token scale. Without neural interpolation, however, **56–59% of positions in a deduplicated held-out set receive zero probability**, so standalone perplexity / BPB is $`+\infty`$.

`any-gram` fills the remaining gap—a **strictly unified, smoothed any-order MKN model served by a single index**:

1. **One mathematical definition from $`n = 1`$ to $`n = \infty`$**: Shrinkage-MKN shrinks per-order Chen & Goodman discounts toward a corpus-wide prior by effective sample size, eliminating high-order Good-Turing degeneration while preserving classic MKN at low orders.
2. **Fit once, query every order**: The global prior, continuation discounts, and repeat-only suffix automaton depend only on the corpus, not on $`n`$. One `AnyGram(order='inf')` fit answers any $`1 \le n \le \infty`$ query—bit-identical to fitting order $`n`$ separately.
3. **Exact $`c^\ast`$ in linear space, parallel build & fast scoring**: Suffix-automaton / suffix-tree duality constructs the repeat-only SAM and exact $`c^\ast`$ directly in parallel via reversed suffix array + virtual-tree Weiner links in $`O(N)`$ space, and telescoping products skip entire non-maximal suffix intervals in $`O(1)`$.
4. **Zero-retrain LOO & anti-contamination evaluation**: With zero retraining and zero extra storage, a unified `loo` argument on `score / scores / bpb / ppl` (negative disables, `[0, 1]` sets overlap threshold) provides document-level LOO cross-validation on training sets and automatic near-duplicate deduction on unknown test sets.
5. **Minimal engineering surface**: Pure C++17 + `numpy`, one-line in-memory Python `fit()`, and single-file `.agm` with millisecond zero-copy `mmap` loading.

In short, the three tools are **complementary**: KenLM targets fixed low-order production LMs, infini-gram targets exact corpus-scale substring retrieval, and `any-gram` targets consistent any-order (up to $`\infty`$) smoothed modeling and tokenizer evaluation.

## 2. Setup & Metrics

The 96M / 300M / 900M experiments use **publicly available open corpora** (Chinese Wikipedia, English Wikipedia, and permissively licensed GitHub code), mixed 1:1:1 by bytes at **96 MB / 300 MB / 900 MB**. Heldout test sets have **zero document-level SHA256 overlap** with training and match the training size per domain (32 / 100 / 300 MB each).

- **Hardware**: Intel Xeon Platinum 8575C (192 vCPU), Python 3.12, Linux x86_64.
- **Model**: `any-gram` uses the Shrinkage-MKN model with the `ANYGRAM1` succinct index format. Memory is reported in decimal GB (kernel KiB converted using 1024 bytes per KiB).
- **Protocol**: Training runs in an isolated subprocess with kernel-tracked peak RSS. All engines consume the **exact same tokenized stream** (one document per line, `<s>` at start, `</s>` never charged during scoring).
- **BPB (bits per byte, lower is better)**: $`-\frac{1}{N_{\mathrm{bytes}}} \sum_i \log_2 P(w_i \mid w_{ \lt i })`$, where $`w_i`$ is the $`i`$-th test token, $`w_{ \lt i }`$ its within-document prefix, and $`N_{\mathrm{bytes}}`$ the total UTF-8 byte length of the test set.
- **Baselines**: **KenLM 0.3.0** (`lmplz` + `build_binary`, Modified Kneser-Ney with `--discount_fallback`, default `KENLM_MAX_ORDER=6`; both **probing** hash-table and **8-bit quantized array-trie** formats) and **official infini-gram** (unsmoothed suffix-array index).

## 3. Accuracy, Training Cost & Model Size

![Build Speed, Footprint and Scoring Throughput vs. KenLM and infini-gram](assets/engine_comparison.svg)

| Scale / Tokenizer (Vocab) | Engine & Order | Train + Convert (s) ↓ | Peak RSS (GB) ↓ | Model Size (MB) ↓ | Mixed BPB ↓ | Code BPB ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (probing) | 20.9 | 2.24 | 283 | 1.9483 | 1.9060 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (trie-q8) | 28.1 | 2.24 | 47 | 1.9489 | 1.9070 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (probing) | 84.9 | 2.06 | 1612 | 1.8503 | 1.7767 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (trie-q8) | 127.0 | 2.06 | 298 | 1.8503 | 1.7770 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 6`$) | **1.4** (single fit) | 1.08 | 320 | 1.8523 | 1.7783 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = \infty`$) | **1.4** (single fit) | 1.08 | 320 | **1.8443** | **1.7588** |
| 96M / BytePiece 0.9.3 (L2R, 16k) | infini-gram (index only) | 16.2 | 1.01 | 303 | $`+\infty`$ (unsmoothed) | — |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (probing) | 23.9 | 2.27 | 368 | 1.9694 | 1.9141 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (trie-q8) | 31.9 | 2.27 | 68 | 1.9692 | 1.9145 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (probing) | 75.8 | 1.95 | 1539 | 1.9287 | 1.8530 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (trie-q8) | 117.1 | 1.95 | 304 | 1.9285 | 1.8532 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = 6`$) | **0.9** (single fit) | 0.82 | 243 | 1.9296 | 1.8529 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = \infty`$) | **0.9** (single fit) | 0.82 | 243 | **1.9238** | **1.8384** |
| 96M / BytePiece 0.9.3 (L2R, 50k) | infini-gram (index only) | 18.7 | 0.79 | 236 | $`+\infty`$ (unsmoothed) | — |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (probing) | 58.4 | 2.66 | 834 | 1.9737 | 1.7147 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (trie-q8) | 75.3 | 2.66 | 151 | 1.9747 | 1.7156 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (probing) | 207.3 | 4.79 | 4099 | 1.9031 | 1.5959 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (trie-q8) | 311.7 | 4.79 | 805 | 1.9037 | 1.5962 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = 6`$) | **2.5** (single fit) | 2.43 | 747 | 1.9039 | 1.5956 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = \infty`$) | **2.5** (single fit) | 2.43 | 747 | **1.8946** | **1.5701** |
| 300M / BytePiece 0.9.3 (L2R, 50k) | infini-gram (index only) | 77.3 | 2.39 | 715 | $`+\infty`$ (unsmoothed) | — |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (probing) | 44.6 | 2.54 | 598 | 1.9954 | 1.7528 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (trie-q8) | 57.5 | 2.54 | 98 | 1.9971 | 1.7538 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (probing) | 204.9 | 5.07 | 4158 | 1.8525 | 1.5471 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (trie-q8) | 305.1 | 5.07 | 765 | 1.8534 | 1.5474 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 6`$) | **3.6** (single fit) | 3.19 | 973 | 1.8541 | 1.5481 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = \infty`$) | **3.6** (single fit) | 3.19 | 973 | **1.8407** | **1.5144** |
| 300M / BytePiece 0.9.3 (L2R, 16k) | infini-gram (index only) | 84.8 | 3.03 | 909 | $`+\infty`$ (unsmoothed) | — |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-3 (probing) | 172.8 | 3.90 | 2410 | 1.8044 | 1.4909 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-3 (trie-q8) | 222.6 | 3.90 | 451 | 1.8056 | 1.4921 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-6 (probing) | 596.2 | 11.69 | 11689 | 1.7237 | 1.3368 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-6 (trie-q8) | 846.4 | 8.60 | 2362 | 1.7244 | 1.3372 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | **any-gram** ($`n = 6`$) | **7.2** (single fit) | 6.69 | 2815 | 1.7238 | 1.3355 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | **any-gram** ($`n = \infty`$) | **7.2** (single fit) | 6.69 | 2815 | **1.7110** | **1.2995** |
| 900M / BytePiece 0.9.3 (L2R, 100k) | infini-gram (index only) | 212.9 | 6.68 | 2003 | $`+\infty`$ (unsmoothed) | — |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (probing) | 108.3 | 3.31 | 1394 | 1.8713 | 1.6179 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (trie-q8) | 137.6 | 3.31 | 225 | 1.8728 | 1.6192 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (probing) | 533.0 | 11.72 | 11716 | 1.6600 | 1.2845 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (trie-q8) | 826.4 | 8.60 | 2148 | 1.6601 | 1.2848 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 6`$) | **13.9** (single fit) | 9.13 | 3137 | 1.6612 | 1.2853 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = \infty`$) | **13.9** (single fit) | 9.13 | 3137 | **1.6383** | **1.2285** |
| 900M / BytePiece 0.9.3 (L2R, 16k) | infini-gram (index only) | 302.9 | 9.57 | 2871 | $`+\infty`$ (unsmoothed) | — |

- **Low-order parity**: `any-gram` BPB-6 is within 0.01–0.11% of KenLM-6; the models differ in discount shrinkage and single-`<s>` boundary truncation vs KenLM padding.
- **Unbounded gain**: On the **same** index, $`n = \infty`$ lowers BPB below KenLM-6 by **0.25–1.31%** on mixed text and **0.8–4.4%** on code across all six settings.
- **Build time & all orders in one file**: `any-gram` fit + save is **38–88×** faster than building a single KenLM-6 `probing` model (**60–136×** faster than `trie-q8`), yet one `.agm` file serves **every order $`1..\infty`$** while each KenLM file stores only one order. (Note: KenLM `lmplz` uses bounded-RAM on-disk sorting, and official `infini-gram` uses an out-of-core Rust merger engineered for trillion-token corpora; their fixed disk I/O overhead is more visible at 96–900 MB than at trillion scale.)

## 4. Inference (Scoring) Throughput & Load Latency

Steady-state throughput on **mixed held-out document prefixes** (ZH + EN + Code; a shared document-count cap targeting at most 32 MB per domain, identical token streams for all engines), best of 2 (`1T`) or 3 (`32T`) timed runs after one warm-up pass (`any-gram` scored with `unpack=True` flat arrays). MB/s uses each full domain’s average bytes/token to estimate prefix bytes; M tok/s uses exact token counts. `1T` = single thread; `32T` = 32 threads. Load latency measures only opening and mapping the file in a fresh process, not faulting every model page into RAM.

| Scale / Tokenizer | Engine & Order | Load (ms) ↓ | 1T (MB/s) ↑ | 32T (MB/s) ↑ | 32T (M tok/s) ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (probing) | 12.8 | 37.2 | **302.9** | 78.8 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (trie-q8) | 3.3 | 18.1 | 215.1 | 55.9 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (probing) | 58.4 | 20.8 | 141.3 | 36.7 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (trie-q8) | 17.3 | 8.4 | 123.2 | 32.0 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 3`$) | 4.3 | 20.4 | 298.1 | 77.5 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 6`$) | 8.2 | 17.3 | 281.9 | 73.3 |
| 96M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = \infty`$) | **3.2** | 16.9 | **284.9** | 74.1 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (probing) | 10.4 | 39.0 | 299.6 | 61.8 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (trie-q8) | 4.0 | 23.9 | 260.7 | 53.7 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (probing) | 51.5 | 29.6 | 190.0 | 39.2 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (trie-q8) | 14.5 | 14.3 | 180.4 | 37.2 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = 3`$) | 3.2 | 26.9 | **451.0** | 93.0 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = 6`$) | 4.7 | 25.7 | **446.5** | 92.1 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = \infty`$) | **3.5** | 25.9 | 415.5 | 85.7 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (probing) | 38.8 | 29.6 | 171.0 | 35.9 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-3 (trie-q8) | 7.4 | 17.5 | 185.4 | 39.0 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (probing) | 217.3 | 21.3 | 75.9 | 15.9 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | KenLM-6 (trie-q8) | 38.3 | 9.2 | 110.6 | 23.2 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = 3`$) | **3.4** | 19.5 | **359.6** | 75.6 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = 6`$) | 3.7 | 18.9 | **369.4** | 77.6 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | **any-gram** ($`n = \infty`$) | **3.4** | 17.8 | 347.8 | 73.1 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (probing) | 22.0 | 28.9 | 174.6 | 45.7 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (trie-q8) | 4.1 | 15.3 | 165.6 | 43.3 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (probing) | 185.7 | 13.3 | 81.8 | 21.4 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (trie-q8) | 38.0 | 6.0 | 82.4 | 21.6 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 3`$) | 4.6 | 16.6 | **284.7** | 74.5 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 6`$) | 5.3 | 13.4 | **233.5** | 61.1 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = \infty`$) | **3.5** | 13.0 | 197.9 | 51.8 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-3 (probing) | 95.4 | 24.3 | 85.6 | 15.9 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-3 (trie-q8) | 16.5 | 13.7 | 95.7 | 17.8 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-6 (probing) | 369.3 | 14.9 | 41.1 | 7.6 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | KenLM-6 (trie-q8) | 93.0 | 7.0 | 60.5 | 11.3 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | **any-gram** ($`n = 3`$) | 3.6 | 19.7 | **317.3** | 59.1 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | **any-gram** ($`n = 6`$) | 3.7 | 18.1 | **303.5** | 56.5 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | **any-gram** ($`n = \infty`$) | **4.3** | 16.9 | 272.9 | 50.8 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (probing) | 72.4 | 18.7 | 78.6 | 20.3 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-3 (trie-q8) | 13.8 | 12.5 | 82.1 | 21.2 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (probing) | 568.6 | 10.8 | 30.6 | 7.9 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | KenLM-6 (trie-q8) | 99.1 | 4.2 | 42.4 | 11.0 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 3`$) | 5.5 | 14.6 | **211.7** | 54.8 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = 6`$) | 4.0 | 11.3 | **188.9** | 48.9 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | **any-gram** ($`n = \infty`$) | **4.1** | 10.2 | 154.0 | 39.8 |

- **Single-thread**: KenLM `probing` is fastest (direct hash lookup per order); `any-gram` runs at ~81–113% of KenLM-6 `probing` and edges out KenLM-6 `trie-q8`.
- **Multi-thread (32T)**: `any-gram` at $`n = \infty`$ beats KenLM-6 across all six settings—**2.0–6.6×** faster than `probing` and **2.3–4.5×** faster than `trie-q8`. The gap widens with scale: at 900M, KenLM-6 `probing` drops to 31–41 MB/s as its hash table far exceeds LLC, while `any-gram` sustains 154–273 MB/s via compact transitions and $`O(1)`$ telescoping suffix jumps.
- **Load latency**: Pure `mmap` open plus first unbounded-order query takes **3.2–4.3 ms** across all six `any-gram` models (up to 3.1 GB)—**15–139×** faster than KenLM-6 `probing` (52–569 ms, which populates its hash table into RAM). A first finite-order query adds ~1–4 ms to lazily build the top-level backoff cache (included in the finite-order load-latency rows above).

## 5. Usability & Engineering Integration

| Dimension | any-gram | KenLM 0.3.0 | Official infini-gram |
| :--- | :--- | :--- | :--- |
| Dependencies & install | `pip install any-gram` (`numpy` + C++17 only) | CMake + Boost + Eigen + zlib/lzma | Rust (`cargo`) indexer + C++ engine + pybind11 |
| Training interface | One-line Python `AnyGram().fit(docs)` | CLI `lmplz` → text ARPA → `build_binary` (Python API is read-only) | Rust CLI indexer → C++ query engine |
| Data input | In-memory `uint32` / NumPy / `memmap` (zero-copy) | Space-delimited text file on disk + large ARPA temp files | Raw binary token file + suffix array on disk |
| Multi-order support | **Fit once, query any $`1 \le n \le \infty`$** | Retrain per order; recompile to exceed order 6 | Unbounded raw counts only |
| Smoothed PPL / BPB | Built-in `ppl()` / `bpb()` (exact $`\log_2`$) | Returns $`\log_{10}`$ with `</s>` charged by default | Not provided ($`P=0`$ on 56–59% of tokens) |
| LOO & anti-contamination | Built-in `loo` parameter (zero-retrain document-level LOO under fixed global discounts + automatic near-duplicate deduction) | Requires $`D`$ separate refits; no built-in anti-contamination scoring | No smoothed scoring |
| Model loading | `AnyGram.load()` (`mmap`, milliseconds) | `kenlm.Model()` (default `POPULATE_OR_READ` into RAM; C++ supports `LAZY` `mmap`) | Memory-mapped suffix array |

## 6. Other Related Libraries & Ecosystem Landscape

Beyond KenLM and official `infini-gram`, the broader statistical LM and corpus-indexing ecosystem includes several notable tools—none of which occupy the same "unbounded smoothed MKN" niche, so KenLM (fixed-order MKN ceiling) and `infini-gram` (unbounded SA benchmark) remain the two most directly relevant baselines:

- **Classic fixed-order $`n`$-gram toolkits**: **SRILM** (Stolcke, 2002) covers a wide array of smoothing methods but uses a non-open commercial-restricted license and in-memory hash tables that are much larger and slower than KenLM (KenLM `trie` uses ~21% of SRILM compact RAM). **IRSTLM**, **MITLM**, and **OpenGrm NGram** are older fixed-order ($`n \le 6`$) C++ toolkits with lower maintenance activity and slower pipelines than KenLM.
- **Recent unbounded corpus-search indices (2024–2026)**: **infini-gram mini** (Xu et al., 2025, `arXiv:2506.12229`) uses an **FM-index** to shrink internet-scale search indices to ~0.44× raw text size (scaling to 83 TB for exact match and benchmark contamination analysis). **Rusty-DAWG** (Merrill et al., 2024/2025) uses a compacted suffix automaton (DAWG) for corpus-size-independent $`n`$-gram novelty search. Newer systems such as **SoftMatcha 2** (2026) and **Cascade** (2026) target trillion-scale soft pattern search and GPU-accelerated out-of-core suffix-array construction. Like official `infini-gram`, all of these are **unsmoothed search/counting indices** rather than standalone smoothed language models.
- **Other families**: Variable-order compressors (**PPM / CTW**) target small-alphabet (byte-level) lossless compression rather than 16k–200k token MKN LMs; pure-Python implementations such as **`nltk.lm`** are educational and orders of magnitude slower.

## 7. Which Tool Should You Choose?

- **KenLM**: You need a fixed 3–6 order LM in a C++ serving stack with the lowest single-thread latency (`probing`) or smallest quantized footprint (`trie-q8`).
- **infini-gram / infini-gram mini / Rusty-DAWG**: You need trillion-token exact substring search, contamination checking, attribution, or neural-LM interpolation.
- **any-gram**: You want smoothed probabilities from a single model across **any order $`1 \le n \le \infty`$**—such as comparing tokenizers on full-order BPB curves—or a lightweight, self-contained Python workflow for unbounded MKN modeling.
