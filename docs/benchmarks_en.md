[Home](../README_en.md) · [Distinction](distinction_en.md) · [User Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Changelog](CHANGELOG_en.md) &nbsp;|&nbsp; [中文](benchmarks.md) / **English**

# Benchmarks & Reproducible Evaluation

## 1. Setup & Metrics

The 96M / 300M / 900M experiments use **publicly available open corpora** (Chinese Wikipedia, English Wikipedia, and permissively licensed GitHub code), mixed 1:1:1 by bytes at **96 MB / 300 MB / 900 MB**. Heldout test sets have **zero document-level SHA256 overlap** with training and match the training size per domain (32 / 100 / 300 MB each).

- **Hardware**: Intel Xeon Platinum 8575C (192 vCPU), Python 3.12, Linux x86_64.
- **Model**: `any-gram` uses the Shrinkage-MKN model with the `ANYGRAM1` succinct index format. Memory is reported in decimal GB (kernel KiB converted using 1024 bytes per KiB).
- **Protocol**: Training runs in an isolated subprocess with kernel-tracked peak RSS. All engines consume the **exact same tokenized stream** (one document per line, `<s>` at start, `</s>` never charged during scoring).
- **BPB (bits per byte, lower is better)**: $`-\frac{1}{N_{\mathrm{bytes}}} \sum_i \log_2 P(w_i \mid w_{ \lt i })`$, where $`w_i`$ is the $`i`$-th test token, $`w_{ \lt i }`$ its within-document prefix, and $`N_{\mathrm{bytes}}`$ the total UTF-8 byte length of the test set.

> For how `any-gram` differs from KenLM and official infini-gram (with head-to-head comparisons), see [Distinction](distinction_en.md).

## 2. Build Cost, Model Size & Scoring Throughput (single `order='inf'` fit per tokenizer)

| Scale / Tokenizer | Fit + Save (s) ↓ | Peak RSS (GB) ↓ | Model Size (MB) ↓ | Load (ms) ↓ | 1T (MB/s) ↑ | 32T $`n = 6`$ (MB/s) ↑ | 32T $`n = \infty`$ (MB/s) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96M / BytePiece 0.9.3 (L2R, 16k) | 1.4 | 1.08 | 320 | 3.2 | 16.9 | 281.9 | 284.9 |
| 96M / BytePiece 0.9.3 (L2R, 50k) | 0.9 | 0.82 | 243 | 3.5 | 25.9 | 446.5 | 415.5 |
| 300M / BytePiece 0.9.3 (L2R, 50k) | 2.5 | 2.43 | 747 | 3.4 | 17.8 | 369.4 | 347.8 |
| 300M / BytePiece 0.9.3 (L2R, 16k) | 3.6 | 3.19 | 973 | 3.5 | 13.0 | 233.5 | 197.9 |
| 900M / BytePiece 0.9.3 (L2R, 100k) | 7.2 | 6.69 | 2815 | 4.3 | 16.9 | 303.5 | 272.9 |
| 900M / BytePiece 0.9.3 (L2R, 16k) | 13.9 | 9.13 | 3137 | 4.1 | 10.2 | 188.9 | 154.0 |

## 3. Full-order BPB across Tokenizers (all orders from one index per tokenizer)

![Full-Order BPB-n Spectrum (900 MB) and Linear Scaling up to 30 GB](assets/bpb_order_curves.svg)

### 96M

| Tokenizer | Vocab | B/Tok ↑ | BPB-1 | BPB-2 | BPB-3 | BPB-4 | BPB-5 | BPB-6 | BPB-8 | BPB-12 | BPB-inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece 0.9.3 (L2R) | 50,000 | 4.720 | **2.7123** | **2.1306** | 1.9719 | 1.9366 | 1.9315 | 1.9296 | 1.9280 | 1.9264 | 1.9238 |
| BytePiece 0.9.3 (L2R) | 16,000 | 3.757 | 2.9898 | 2.2189 | 1.9507 | **1.8761** | **1.8571** | **1.8523** | **1.8498** | **1.8478** | **1.8443** |
| HF Tokenizers BPE | 50,000 | 3.923 | 3.0312 | 2.1587 | **1.9449** | 1.8960 | 1.8776 | 1.8732 | 1.8695 | 1.8668 | 1.8627 |
| tiktoken o200k_base | 200,019 | 3.846 | 3.1757 | 2.1791 | 1.9569 | 1.9050 | 1.8927 | 1.8834 | 1.8794 | 1.8763 | 1.8725 |

### 300M

| Tokenizer | Vocab | B/Tok ↑ | BPB-1 | BPB-2 | BPB-3 | BPB-4 | BPB-5 | BPB-6 | BPB-8 | BPB-12 | BPB-inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece 0.9.3 (L2R) | 50,000 | 4.509 | **2.8199** | **2.1791** | 1.9754 | 1.9190 | 1.9067 | 1.9039 | 1.9017 | 1.8993 | 1.8946 |
| BytePiece 0.9.3 (L2R) | 16,000 | 3.590 | 3.1309 | 2.3087 | 1.9972 | **1.8958** | **1.8633** | **1.8541** | **1.8496** | **1.8466** | **1.8407** |
| HF Tokenizers BPE | 50,000 | 3.781 | 3.1617 | 2.2262 | **1.9745** | 1.9072 | 1.8806 | 1.8718 | 1.8653 | 1.8616 | 1.8548 |
| tiktoken o200k_base | 200,019 | 3.742 | 3.2900 | 2.2595 | 1.9940 | 1.9256 | 1.9024 | 1.8931 | 1.8873 | 1.8840 | 1.8776 |

### 900M

| Tokenizer | Vocab | B/Tok ↑ | BPB-1 | BPB-2 | BPB-3 | BPB-4 | BPB-5 | BPB-6 | BPB-8 | BPB-12 | BPB-inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BytePiece 0.9.3 (L2R) | 100,000 | 5.065 | **2.6608** | **2.0211** | **1.8051** | 1.7405 | 1.7268 | 1.7238 | 1.7212 | 1.7181 | 1.7110 |
| BytePiece 0.9.3 (L2R) | 16,000 | 3.603 | 3.1117 | 2.2503 | 1.8724 | **1.7303** | **1.6778** | 1.6612 | 1.6527 | 1.6481 | 1.6383 |
| BytePiece 0.9.3 (L2R) | 8,000 | 3.102 | 3.3695 | 2.4076 | 1.9510 | 1.7655 | 1.6886 | **1.6600** | **1.6440** | **1.6375** | **1.6262** |
| HF Tokenizers BPE | 100,000 | 4.075 | 3.0062 | 2.0980 | 1.8190 | 1.7372 | 1.6985 | 1.6851 | 1.6747 | 1.6697 | 1.6585 |
| tiktoken o200k_base | 200,019 | 3.773 | 3.2654 | 2.1491 | 1.8269 | 1.7305 | 1.6946 | 1.6803 | 1.6708 | 1.6666 | 1.6565 |

## 4. Large-scale Corpora (`order='inf'`)

| Corpus / Tokenizer | Tokens | Fit (min) | Peak RSS (GB) | Model (GB) | BPB-1 | BPB-3 | BPB-6 | BPB-12 | BPB-inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ZH/EN/code 1:1:1 (9.92 GB) / BytePiece 0.8.2 (50k) | 2.06B | 1.4 | 76.2 | 28.4 | 2.8657 | 1.4084 | 1.1820 | 1.1675 | **1.1535** |
| WuDao (30.0 GB) / BytePiece 0.9.2 (L2R, 20k) | 6.94B | 5.3 | 267.3 | 109.8 | 2.6890 | 1.7245 | 1.3247 | 1.3016 | **1.2786** |

Both large-scale runs are end-to-end 64-thread measurements with `mmap` input (the table reports pure fit time; saving to disk takes 28.6 s for 10 GB and 254.3 s for 30 GB, with peak build memory holding flat at **37.0–38.5 B/token**). The 10 GB result uses the original 8 MB/domain slices immediately before training; nearby GitHub files share boilerplate and Wikipedia shards cluster topics. The 30 GB WuDao result uses 206 MB of disjoint held-out articles. WuDao is private and serves only as a scaling test, not an openly reproducible cross-engine benchmark.

On post-train 16 MB SHA256-disjoint slices, the 10 GB model has BPB-3/6/inf of **1.1762 / 0.8087 / 0.7506** on code and **1.6903 / 1.6008 / 1.5971** on English. Chinese retains the original held-out slice because the full Chinese Wikipedia pool was used.

### Evolution of the Discount Estimator

| Corpus / Vocab | Order-96 bucket (old) | Full-order shrinkage only | Full-order + prior cap (current) |
| :--- | ---: | ---: | ---: |
| 96M / 50k | 1.9245 | 1.9245 | 1.9238 |
| 300M / 50k | 1.8957 | 1.8957 | 1.8946 |
| 900M / 100k | 1.7137 | 1.7138 | 1.7110 |
| 900M / 16k | 1.6409 | 1.6409 | 1.6383 |
| 10GB / 50k | 1.1619 | 1.1623 | 1.1538 |
| 30GB / 20k | 1.2985 | 1.3051 | 1.2786 |

All rows report BPB-inf on identical ablation indices and held-out sets (the 10 GB and 30 GB rows reflect the pre-boundary-fix ablation indices and therefore differ by 0.0001–0.0003 from the freshly refitted Section 4 main table); only the current rightmost column is implemented. Shrinkage alone left a non-monotone discount hump on large corpora: Good-Turing kept pushing $`D_{k,1}`$ toward $`1`$ at orders where $`n_{k,2}`$ was still large (causing the initial 0.51% dip at 30 GB). Capping continuation discounts at the global prior via a suffix minimum removes that hump with zero extra hyperparameters, lowering BPB-inf by **0.04%–2.02%** over shrinkage-only across scales. Applying the same prior cap to finite-order top-level discounts further lowers 30 GB BPB-6 from 1.3292 to **1.3249** (BPB-12: 1.3056 → **1.3017** on the same ablation index).

### Engineering Optimizations & Explored Directions

- **Parallel SA + Parallel Reversed Suffix Tree + Direct-Climb Virtual-Tree Weiner Links (replacing serial bidirectional SAM)**: Exploiting Suffix-Automaton / Suffix-Tree duality ($`S_{\mathrm{rep}} \cong \mathrm{ST}(T^R)`$ internal nodes; forward transitions == Weiner links of $`\mathrm{ST}(T^R)`$) eliminates the serial SAM bottleneck and never materializes the ~77% unique-prefix states during training. `uint16_t` 5-token bucketed SA (for $`V \lt 65535`$) + lock-free batched prefix doubling + parallel Kasai LCP + zero-coupling `lcp == 0` parallel suffix tree + zero-memory 3-line direct-climb LCA (automatic HLD fallback above depth 512) + destination-free Pass-1 Weiner counting cut 900 MB (100k) fit + save from **85.5 s to 7.2 s (~11.8× faster; 82× faster than KenLM-6 probing, 117× faster than KenLM-6 trie-q8, and 29× faster than official infini-gram)**, 32-bit peak RSS from **16.04 GB to 6.69 GB (-58.3%, ~40 B/token)**, 900 MB (16k) from **120.7 s / 23.24 GB to 13.9 s / 9.13 GB**, and forced 64-bit 900 MB pure build to **6.4 s / 10.13 GB (-48.7%)**, with **0.000e+00** bit-exact parity across all orders.
- **Repeat-only SAM + closed-form `gamma` + AoS `FlatNode` scoring (`ANYGRAM1`)**: Separating the ~23% repeated states (`occ >= 2`) from the ~77% unique corpus prefixes (followed directly along the raw `uint16`/`uint32` token stream via a shadow repeat state), encoding repeated lengths with `SparseU8`, recovering ~84% of continuation backoff weights from closed-form $`D_1`$ / $`D(c)/c`$, fusing transition lookup into the single-pass scoring walk, and packing `unpack=True` states into 32/64-byte AoS `FlatNode` structs with suffix-link prefetching shrinks `.agm` size by **53–67%** vs the earlier full-state compact format (300 MB: 1.89 → **0.75 GB**, ~1.39× empirical Shannon entropy lower bound while remaining zero-copy `mmap`-able; 10 GB: 67.6 → **28.4 GB**; 30 GB: 332.1 → **109.8 GB**) with **0.000e+00** bit-exact parity and up to ~2× higher scoring throughput.
- **Finite-order scoring at scale**: with the prior cap, `D_cont` is constant above order 6 on 10 GB; trimming trailing prior rows keeps high-order lookups in L1 cache (+12.3% `mmap` BPB-inf throughput on 96 MB). Indexing finite-order top weights (`top_vals`) with a Poppy rank bitvector instead of a dense per-state array cut first-time 30 GB BPB-3 scoring from **420.8 s to 14.5 s (~29×)**.
- **Model variants tested and not adopted**: (1) jointly optimizing the prior with per-order discounts raises $`\bar D_1`$ and degrades BPB-inf across scales, and naive recursive probability-flow propagation conflicts with shared lower-order distributions; (2) variance-weighted empirical-Bayes shrinkage (DerSimonian–Laird over Poisson count-of-count variances) underestimates variance because thousands of high-order singletons come from the same passage, driving $`\tau_1^2 \to 0`$ and degrading BPB; (3) sweeping prior strength $`m`$ or scaling the tail prior has a corpus-dependent sweet spot ($`10^5`$ at 96 MB vs $`10^7`$ at 30 GB); (4) isotonic (PAVA) curves or fixed starting-order cutoffs (`from4`/`from5`) reintroduce arbitrary order boundaries for ~0.01% differences; (5) pooling the prior by singleton traffic $`n_{k,1}`$ pushes $`\bar D_1 \to 1`$ (10 GB BPB-inf 1.1538 → 1.1801); (6) degree-specific high-order escape rates for `deg == 1` intervals change BPB-inf by less than 0.01%; (7) **mathematical audit**: with the prior cap in place, sweeping $`m_{\mathrm{prior}}`$ across four orders of magnitude ($`10^2\dots10^5`$) changes 300M BPB-inf by only 0.00005 (0.00012 on 96M), confirming high robustness, and conditioning document-initial tokens on `SEP` was rejected because `SEP` inherits spurious cross-document left neighbors in the concatenated stream.
- **Theoretical limits & bottleneck audit**: See [Implementation §7](implementation_en.md#7-theoretical-limits--bottleneck-profile) for the full four-dimensional breakdown: `ANYGRAM1` disk size sits at **~1.39×** the empirical Shannon entropy floor (12.54 vs ~8.5–9.0 B/token on 300M), `unpack=True` scoring latency sits within **1.15–1.5×** of DRAM random-access latency, and 900M pure build now takes only **5.43 s** (41% SA/LCP, 9% parallel suffix tree, 37% Weiner links, 13% discounts & compaction) at **~40 B/token** peak RSS—already pushing into the practical hardware bandwidth floor.
- **Storage/layout prototypes and trade-offs**: (1) rank-coded primary-state lengths (`LenRank`) and 3-byte delta-coded degree-1 edges (`EdgeDelta`) are bit-identical and shrink model size by **13.9%** and **31.4%** combined (300 MB: 1.889 → 1.296 GB), but cost ~10% and ~25% `mmap` scoring speed respectively (`unpack` throughput is nearly unchanged), so they remain candidate compact-format options rather than defaults; (2) fusing `cstar` into `ContTable` and recomputing `gamma` from bucket counts was rejected because `cstar == 0` and `tot_cs == 0` differ on document-final states and recomputation slowed scoring by ~35%; (3) 64-bit bitfield build nodes slowed SAM construction by ~30% and were replaced by plain-integer 24/40-byte nodes; (4) suffix-tree DFS state renumbering leaves 0.0% of 256-state blocks with suffix-link span below 64k and reduces per-state edge locality (89.5% → 86.5%), confirming that the natural creation order is already near-optimal; (5) `MADV_RANDOM` on `mmap` showed no gain.

### Any-Order Online Document Cache (`cache=True`) Benchmarks

On the 900 MB mixed corpus (50k vocab, 24 MB held-out = 8 MB ZH + 8 MB EN + 8 MB code, 32 threads, flat view), comparing zero-hyperparameter `cache=True` across orders on the exact same model (zero retraining, zero extra `.agm` bytes):

| Order | `cache` | ZH BPB | EN BPB | Code BPB | Mix BPB ↓ | vs. Base | 32T Throughput ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `False` | 3.0107 | 2.7055 | 2.4245 | 2.7138 | — | 6681 MB/s |
| `1` | **`True`** | **2.5972** | **2.4264** | **1.8256** | **2.2832** | **-0.4305 (-15.9%)** | 3031 MB/s |
| `2` | `False` | 2.1388 | 1.9706 | 1.8020 | 1.9705 | — | 621 MB/s |
| `2` | **`True`** | **1.8176** | **1.7247** | **1.1983** | **1.5803** | **-0.3902 (-19.8%)** | 284 MB/s |
| `3` | `False` | 1.8758 | 1.7217 | 1.4386 | 1.6788 | — | 379 MB/s |
| `3` | **`True`** | **1.6161** | **1.5346** | **0.9639** | **1.3717** | **-0.3072 (-18.3%)** | 186 MB/s |
| `4` | `False` | 1.8266 | 1.6724 | 1.3044 | 1.6012 | — | 323 MB/s |
| `4` | **`True`** | **1.5807** | **1.4990** | **0.8810** | **1.3204** | **-0.2808 (-17.5%)** | 171 MB/s |
| `6` | `False` | 1.8134 | 1.6626 | 1.2640 | 1.5801 | — | 318 MB/s |
| `6` | **`True`** | **1.5711** | **1.4928** | **0.8560** | **1.3068** | **-0.2733 (-17.3%)** | 162 MB/s |
| `inf` | `False` | 1.8094 | 1.6610 | 1.2172 | 1.5627 | — | **349 MB/s** |
| `inf` | **`True`** | **1.5683** | **1.4919** | **0.8135** | **1.2914** | **-0.2713 (-17.4%)** | **151 MB/s** |

Combined with `loo=1.0` (`order='inf'`, 32 threads): the 24 MB held-out set drops from `1.5640` (`302 MB/s`) to **`1.2922`** (`216 MB/s`), and a 10k training-document slice drops from `1.5354` (`86.8 MB/s`) to **`1.2628`** (`60.7 MB/s`).

## 5. Reproduce

Registry keys used by the scripts: `bp_0.9.3_l2r` = BytePiece 0.9.3 L2R main tier (50k at 96M/300M, 100k at 900M); `bp_0.9.3_small_16k` and `bp_0.9.3_ladder_8k` = BytePiece 0.9.3 L2R at 16k and 8k vocab.

```bash
python3 benchmarks/run_bpb.py --suite 900m \
    --models bp_0.9.3_l2r bp_0.9.3_small_16k bp_0.9.3_ladder_8k hf_bpe tiktoken_o200k --threads 48
python3 benchmarks/run_lm_compare.py --suite 900m --model bp_0.9.3_l2r --kenlm-orders 3 6 --threads 48
python3 benchmarks/run_infer_bench.py --suite 900m --model bp_0.9.3_l2r
python3 benchmarks/build_compare_tables.py
```
