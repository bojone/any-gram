[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

- **Compare predictions:** [BPB by tokenizer and order](#3-tokenizers-and-orders) · [Classes and cache on 900 MB](#word-class-learning-and-document-caching) · [Cache versions](#online-document-cache) · [Classes and cache on 10 GB](#word-classes-and-cache)
- **Estimate resources:** [Building and scoring](#2-building-and-scoring) · [Large corpora](#4-large-corpora) · [Reproduction](#5-reproduction)

**Versions.** Build, storage and load measurements refer to the `ANYGRAM1` word model. `ANYGRAM2` also builds and stores a class index, even when queries use `cls=False`. Sections 3 and 4 compare classes and caching on models trained on 900 MB and 10 GB respectively.

## 1. Setup & Metrics

The experiments in Sections 2 and 3 use **publicly available open corpora** (Chinese Wikipedia, English Wikipedia, and permissively licensed GitHub code), mixed 1:1:1 by bytes at **96 MB / 300 MB / 900 MB**. Heldout test sets have **zero document-level SHA256 overlap** with training and match the training size per domain (32 / 100 / 300 MB each).

- **Hardware**: Intel Xeon Platinum 8575C (192 vCPU), Python 3.12, Linux x86_64.
- **Model and units**: `any-gram` uses Shrinkage-MKN. Memory is reported in decimal GB, converting kernel measurements at 1024 bytes per KiB.
- **Protocol**: Training runs in an isolated subprocess with kernel-tracked peak RSS. All engines consume the **exact same tokenized stream** (one document per line, `<s>` at start, `</s>` never charged during scoring).
- **BPB (bits per byte, lower is better)**: $`-\frac{1}{N_{\mathrm{bytes}}} \sum_i \log_2 P(w_i \mid w_{ \lt i })`$, where $`w_i`$ is the $`i`$-th test token, $`w_{ \lt i }`$ its within-document prefix, and $`N_{\mathrm{bytes}}`$ the total UTF-8 byte length of the test set.

> For how `any-gram` differs from KenLM and official infini-gram (with head-to-head comparisons), see [Distinction](distinction_en.md).

## 2. Building and scoring

Each BytePiece 0.9.3 (L2R) configuration uses one unbounded model fitted with 48 threads. Build time includes saving. Load time is in milliseconds. Scoring throughput is in MB/s on one thread (1T) or 32 threads (32T).

Throughput in this section uses the same subset of documents as the [engine comparison](distinction_en.md). Section 3 uses the full held-out sets for both BPB and [online document cache](#online-document-cache) throughput.

| Corpus | Vocab | Build (s) | Peak (GB) | File (MB) | Load (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 16k | 1.4 | 1.08 | 320 | 3.2 |
| 96 MB | 50k | 0.9 | 0.82 | 243 | 3.5 |
| 300 MB | 50k | 2.5 | 2.43 | 747 | 3.4 |
| 300 MB | 16k | 3.6 | 3.19 | 973 | 3.5 |
| 900 MB | 100k | 7.2 | 6.69 | 2815 | 4.3 |
| 900 MB | 16k | 13.9 | 9.13 | 3137 | 4.1 |

| Corpus | Vocab | 1T · order ∞ | 32T · order 6 | 32T · order ∞ |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB | 16k | 16.9 | 281.9 | 284.9 |
| 96 MB | 50k | 25.9 | 446.5 | 415.5 |
| 300 MB | 50k | 17.8 | 369.4 | 347.8 |
| 300 MB | 16k | 13.0 | 233.5 | 197.9 |
| 900 MB | 100k | 16.9 | 303.5 | 272.9 |
| 900 MB | 16k | 10.2 | 188.9 | 154.0 |

## 3. Tokenizers and orders

**Does a larger vocabulary always lower BPB?** On 900 MB, BytePiece 100k has the lowest BPB at order 1. The 16k vocabulary takes the lead at order 4, and 8k leads from order 6 onward. All orders for a given tokenizer share one index.

![BPB by order on 900 MB, with a closer look at orders 4 to infinity](assets/bpb_order_curves.svg)

Column headings give the tokenizer and vocabulary size. BytePiece uses 0.9.3 (L2R), HF is Hugging Face Tokenizers BPE, and tiktoken uses `o200k_base` (200,019 tokens). B/Tok is the mean number of bytes per token. Bold marks the lowest BPB at each order.

### 900 MB

| Metric | BytePiece<br>100,000 | BytePiece<br>16,000 | BytePiece<br>8,000 | HF BPE<br>100,000 | tiktoken<br>200,019 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| B/Tok ↑ | 5.065 | 3.603 | 3.102 | 4.075 | 3.773 |
| BPB-1 | **2.6608** | 3.1117 | 3.3695 | 3.0062 | 3.2654 |
| BPB-2 | **2.0211** | 2.2503 | 2.4076 | 2.0980 | 2.1491 |
| BPB-3 | **1.8051** | 1.8724 | 1.9510 | 1.8190 | 1.8269 |
| BPB-4 | 1.7405 | **1.7303** | 1.7655 | 1.7372 | 1.7305 |
| BPB-5 | 1.7268 | **1.6778** | 1.6886 | 1.6985 | 1.6946 |
| BPB-6 | 1.7238 | 1.6612 | **1.6600** | 1.6851 | 1.6803 |
| BPB-8 | 1.7212 | 1.6527 | **1.6440** | 1.6747 | 1.6708 |
| BPB-12 | 1.7181 | 1.6481 | **1.6375** | 1.6697 | 1.6666 |
| BPB-inf | 1.7110 | 1.6383 | **1.6262** | 1.6585 | 1.6565 |

<details>
<summary>300 MB · BPB by order</summary>

| Metric | BytePiece<br>50,000 | BytePiece<br>16,000 | HF BPE<br>50,000 | tiktoken<br>200,019 |
| :--- | ---: | ---: | ---: | ---: |
| B/Tok ↑ | 4.509 | 3.590 | 3.781 | 3.742 |
| BPB-1 | **2.8199** | 3.1309 | 3.1617 | 3.2900 |
| BPB-2 | **2.1791** | 2.3087 | 2.2262 | 2.2595 |
| BPB-3 | 1.9754 | 1.9972 | **1.9745** | 1.9940 |
| BPB-4 | 1.9190 | **1.8958** | 1.9072 | 1.9256 |
| BPB-5 | 1.9067 | **1.8633** | 1.8806 | 1.9024 |
| BPB-6 | 1.9039 | **1.8541** | 1.8718 | 1.8931 |
| BPB-8 | 1.9017 | **1.8496** | 1.8653 | 1.8873 |
| BPB-12 | 1.8993 | **1.8466** | 1.8616 | 1.8840 |
| BPB-inf | 1.8946 | **1.8407** | 1.8548 | 1.8776 |

</details>

<details>
<summary>96 MB · BPB by order</summary>

| Metric | BytePiece<br>50,000 | BytePiece<br>16,000 | HF BPE<br>50,000 | tiktoken<br>200,019 |
| :--- | ---: | ---: | ---: | ---: |
| B/Tok ↑ | 4.720 | 3.757 | 3.923 | 3.846 |
| BPB-1 | **2.7123** | 2.9898 | 3.0312 | 3.1757 |
| BPB-2 | **2.1306** | 2.2189 | 2.1587 | 2.1791 |
| BPB-3 | 1.9719 | 1.9507 | **1.9449** | 1.9569 |
| BPB-4 | 1.9366 | **1.8761** | 1.8960 | 1.9050 |
| BPB-5 | 1.9315 | **1.8571** | 1.8776 | 1.8927 |
| BPB-6 | 1.9296 | **1.8523** | 1.8732 | 1.8834 |
| BPB-8 | 1.9280 | **1.8498** | 1.8695 | 1.8794 |
| BPB-12 | 1.9264 | **1.8478** | 1.8668 | 1.8763 |
| BPB-inf | 1.9238 | **1.8443** | 1.8627 | 1.8725 |

</details>

### Word class learning and document caching

We used the same 900 MB training set, BytePiece 0.9.3 L2R 100k vocabulary and full held-out set (338,385 documents, 900,037,372 bytes). We fitted one model at `256b2e4`, loaded the resulting `ANYGRAM2` file and varied only `cls` and `cache` with `order='inf'` and `loo=-1`.

![Mixed unbounded BPB: word model 1.7110, classes only 1.6357, cache only 1.3519, both 1.3106](assets/class_cache.svg)

The four columns show unbounded BPB. The three bars show the reduction from the word model for classes alone, cache alone and both together. Mixed BPB is total bits divided by total bytes across domains. With caching already enabled, adding classes reduced BPB by a further **2.9% for Chinese, 3.4% for English and 2.7% for code**.

[Domain results (CSV)](../benchmarks/class_cache_900m.csv) · [Scoring example](guide_en.md#word-class-learning-cls) · [Comparison on 10 GB](#word-classes-and-cache)

### Online document cache

**Half-count cache:** On the same 900 MB training set and full independent holdout, `cache=True` reduced mixed BPB in all 27 comparisons with the previous cache. At unbounded order, 100k, 16k and 8k score **1.3519, 1.3037 and 1.3021**, respectively. The tables, figure and CSV below retain the previous cache measurements (`b95fbe2`) for comparison.

Each cell shows mixed BPB (cache off → on). Bold marks the lowest cached BPB in each row. Across all 27 combinations, caching reduced BPB by **15.4–21.4%**.

| Order | BytePiece 100k | BytePiece 16k | BytePiece 8k |
| :--- | ---: | ---: | ---: |
| 1 | 2.6608 → **2.2218** | 3.1117 → 2.6071 | 3.3695 → 2.8460 |
| 2 | 2.0211 → **1.5979** | 2.2503 → 1.7701 | 2.4076 → 1.8918 |
| 3 | 1.8051 → **1.4419** | 1.8724 → 1.4972 | 1.9510 → 1.5621 |
| 4 | 1.7405 → **1.4014** | 1.7303 → 1.4121 | 1.7655 → 1.4531 |
| 5 | 1.7268 → 1.3935 | 1.6778 → **1.3820** | 1.6886 → 1.4104 |
| 6 | 1.7238 → 1.3920 | 1.6612 → **1.3728** | 1.6600 → 1.3948 |
| 8 | 1.7212 → 1.3904 | 1.6527 → **1.3686** | 1.6440 → 1.3865 |
| 12 | 1.7181 → 1.3880 | 1.6481 → **1.3662** | 1.6375 → 1.3835 |
| ∞ | 1.7110 → 1.3803 | 1.6383 → **1.3585** | 1.6262 → 1.3758 |

![Unbounded BytePiece 100k BPB falls by 15.4% for Chinese, 10.8% for English and 37.1% for code](assets/document_cache.svg)

**Trade-offs at unbounded order.** Throughput in MB/s for the optimized version, with the cache off → on:

| Vocabulary | BPB reduction | 1T throughput | 32T throughput |
| :--- | ---: | ---: | ---: |
| 100k | 19.3% | 12.64 → 8.47 | 438.0 → 227.0 |
| 16k | 17.1% | 7.51 → 5.54 | 251.4 → 142.4 |
| 8k | 15.4% | 6.13 → 4.65 | 202.5 → 123.0 |

[Full results (CSV)](../benchmarks/cache_900m.csv) · BPB by domain and order, plus full-set throughput for both versions, cache settings and thread counts.

<details>
<summary>Protocol, version comparison and leave-one-out scoring</summary>

- **Data:** 900,019,660 training bytes and 900,037,372 held-out bytes in 338,385 test documents. Both versions trained once per vocabulary on 48 threads. The two index files for each vocabulary had identical SHA-256 hashes. Total bits per domain matched exactly across versions and thread counts.
- **Timing:** With `unpack=True`, we warmed up each configuration, scored each full domain once and alternated which version ran first across domains. We ran the 32T cases sequentially. The 1T cases ran concurrently on the other CPU socket, each pinned to a separate physical core.
- **Versions:** In the CSV, `baseline` refers to `ee7d1d3` and `optimized` to this revision. For each cache setting and thread count, we computed the throughput change relative to the baseline for each vocabulary and order, then took the median across all 27 pairs. With caching, the medians were **+9.1% / +18.7%** (1T / 32T). Without caching, they were **−0.8% / −1.8%**.
- **Leave-one-out:** At unbounded order with 100k and `loo=1.0`, BPB with the cache off → on was 1.7117 → **1.3807** on the full held-out set and 1.5275 → **1.2414** on the full training set.

</details>

## 4. Large corpora

| Corpus / tokenizer | Tokens | Fit (min) | Peak (GB) | File (GB) |
| :--- | ---: | ---: | ---: | ---: |
| ZH/EN/code 1:1:1 (9.92 GB) / BytePiece 0.8.2 (50k) | 2.06B | 1.4 | 76.2 | 28.4 |
| WuDao (30.0 GB) / BytePiece 0.9.2 (L2R, 20k) | 6.94B | 5.3 | 267.3 | 109.8 |

| Size | BPB-1 | BPB-3 | BPB-6 | BPB-12 | BPB-inf |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 9.92 GB | 2.8657 | 1.4084 | 1.1820 | 1.1675 | **1.1535** |
| 30 GB | 2.6890 | 1.7245 | 1.3247 | 1.3016 | **1.2786** |

Both large-scale runs are end-to-end 64-thread measurements with `mmap` input (the table reports pure fit time; saving to disk takes 28.6 s for 10 GB and 254.3 s for 30 GB, with peak build memory holding flat at **37.0–38.5 B/token**). The 10 GB result uses the original 8 MB/domain slices immediately before training; nearby GitHub files share boilerplate and Wikipedia shards cluster topics. The 30 GB WuDao result uses 206 MB of disjoint held-out articles. WuDao is private and serves only as a scaling test, not an openly reproducible cross-engine benchmark.

On post-train 16 MB SHA256-disjoint slices, the 10 GB model has BPB-3/6/inf of **1.1762 / 0.8087 / 0.7506** on code and **1.6903 / 1.6008 / 1.5971** on English. Chinese retains the original held-out slice because the full Chinese Wikipedia pool was used.

### Word classes and cache

We used the same 9.92 GB training corpus and BytePiece 50k vocabulary as above. We fitted the unified development model once (64 classes) and varied `cls` and `cache` with tokenization and document boundaries fixed. The main test set contains about 8 MB each of Chinese, English and code, totaling **24,014,456 bytes**. We divide total bits across domains by total bytes to obtain mixed BPB.

| Order | Word model | `cls` only | `cache` only | `cls` + `cache` |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 2.8657 | 2.8657 | 2.4135 | 2.4135 |
| 2 | 1.9092 | 1.8977 | 1.5640 | 1.5573 |
| 3 | 1.4084 | 1.3878 | 1.2046 | 1.1920 |
| 6 | 1.1820 | 1.1605 | 1.0287 | 1.0155 |
| 12 | 1.1675 | 1.1461 | 1.0162 | 1.0030 |
| Unbounded | 1.1535 | 1.1321 | 0.9939 | **0.9808** |

Compare the first two scores or the last two scores in each row to isolate the effect of word classes. At order one there is no predecessor to group, so the scores match. At unbounded order, classes reduce BPB with either cache setting.

The **additional test set** consists of English and code sampled after the training slice, totaling **32,015,047 bytes**. In the same column order, unbounded BPB was **1.1739, 1.1482, 0.9850 and 0.9700**. For both sets we checked that no document SHA256 hash occurred in training. See the [guide](guide_en.md#word-class-learning-cls) to run all four settings.

## 5. Reproduction

Registry keys used by the scripts: `bp_0.9.3_l2r` = BytePiece 0.9.3 L2R main tier (50k at 96M/300M, 100k at 900M); `bp_0.9.3_small_16k` and `bp_0.9.3_ladder_8k` = BytePiece 0.9.3 L2R at 16k and 8k vocab.

These commands illustrate the main 900 MB runs. Configure the local paths in the scripts and prepare the corpora, vocabularies, and comparison engines first. To reproduce the cache comparison, use all three domains returned by `tokenize_large_eval` in `run_bpb.py`. Call `score()` on each domain with `cache=False` and again with `cache=True`. For each setting, divide total bits by total bytes for mixed BPB, and total megabytes by the sum of the three scoring times for throughput.

```bash
python3 benchmarks/run_bpb.py --suite 900m \
    --models bp_0.9.3_l2r bp_0.9.3_small_16k bp_0.9.3_ladder_8k \
             hf_bpe tiktoken_o200k --threads 48
python3 benchmarks/run_lm_compare.py --suite 900m --model bp_0.9.3_l2r \
    --kenlm-orders 3 6 --threads 48
python3 benchmarks/run_infer_bench.py --suite 900m --model bp_0.9.3_l2r
```

`benchmarks/build_compare_tables.py` generates raw comparison tables from local results at all scales. Running it directly overwrites the benchmark and comparison pages in both languages.

## Appendix · Ablations and engineering trade-offs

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

<details>
<summary>Index construction, storage, and throughput</summary>

- **Parallel SA + Parallel Reversed Suffix Tree + Direct-Climb Virtual-Tree Weiner Links (replacing serial bidirectional SAM)**: Exploiting Suffix-Automaton / Suffix-Tree duality ($`S_{\mathrm{rep}} \cong \mathrm{ST}(T^R)`$ internal nodes; forward transitions == Weiner links of $`\mathrm{ST}(T^R)`$) eliminates the serial SAM bottleneck and never materializes the ~77% unique-prefix states during training. `uint16_t` 5-token bucketed SA (for $`V \lt 65535`$) + lock-free batched prefix doubling + parallel Kasai LCP + zero-coupling `lcp == 0` parallel suffix tree + zero-memory 3-line direct-climb LCA (automatic HLD fallback above depth 512) + destination-free Pass-1 Weiner counting cut 900 MB (100k) fit + save from **85.5 s to 7.2 s (~11.8× faster; 82× faster than KenLM-6 probing, 117× faster than KenLM-6 trie-q8, and 29× faster than official infini-gram)**, 32-bit peak RSS from **16.04 GB to 6.69 GB (-58.3%, ~40 B/token)**, 900 MB (16k) from **120.7 s / 23.24 GB to 13.9 s / 9.13 GB**, and forced 64-bit 900 MB pure build to **6.4 s / 10.13 GB (-48.7%)**, with **0.000e+00** bit-exact parity across all orders.
- **Repeat-only SAM + closed-form `gamma` + AoS `FlatNode` scoring (`ANYGRAM1`)**: Separating the ~23% repeated states (`occ >= 2`) from the ~77% unique corpus prefixes (followed directly along the raw `uint16`/`uint32` token stream via a shadow repeat state), encoding repeated lengths with `SparseU8`, recovering ~84% of continuation backoff weights from closed-form $`D_1`$ / $`D(c)/c`$, fusing transition lookup into the single-pass scoring walk, and packing `unpack=True` states into 32/64-byte AoS `FlatNode` structs with suffix-link prefetching shrinks `.agm` size by **53–67%** vs the earlier full-state compact format (300 MB: 1.89 → **0.75 GB**, ~1.39× empirical Shannon entropy lower bound while remaining zero-copy `mmap`-able; 10 GB: 67.6 → **28.4 GB**; 30 GB: 332.1 → **109.8 GB**) with **0.000e+00** bit-exact parity and up to ~2× higher scoring throughput.
- **Finite-order scoring at scale**: with the prior cap, `D_cont` is constant above order 6 on 10 GB; trimming trailing prior rows keeps high-order lookups in L1 cache (+12.3% `mmap` BPB-inf throughput on 96 MB). Indexing finite-order top weights (`top_vals`) with a Poppy rank bitvector instead of a dense per-state array cut first-time 30 GB BPB-3 scoring from **420.8 s to 14.5 s (~29×)**.
- **Theoretical limits & bottleneck audit**: See [Implementation §7](implementation_en.md#7-theoretical-limits--bottleneck-profile) for the full four-dimensional breakdown: `ANYGRAM1` disk size sits at **~1.39×** the empirical Shannon entropy floor (12.54 vs ~8.5–9.0 B/token on 300M), `unpack=True` scoring latency sits within **1.15–1.5×** of DRAM random-access latency, and 900M pure build now takes only **5.43 s** (41% SA/LCP, 9% parallel suffix tree, 37% Weiner links, 13% discounts & compaction) at **~40 B/token** peak RSS—already pushing into the practical hardware bandwidth floor.

</details>

<details>
<summary>Model and layout alternatives</summary>

- **Model variants tested and not adopted**: (1) jointly optimizing the prior with per-order discounts raises $`\bar D_1`$ and degrades BPB-inf across scales, and naive recursive probability-flow propagation conflicts with shared lower-order distributions; (2) variance-weighted empirical-Bayes shrinkage (DerSimonian–Laird over Poisson count-of-count variances) underestimates variance because thousands of high-order singletons come from the same passage, driving $`\tau_1^2 \to 0`$ and degrading BPB; (3) sweeping prior strength $`m`$ or scaling the tail prior has a corpus-dependent sweet spot ($`10^5`$ at 96 MB vs $`10^7`$ at 30 GB); (4) isotonic (PAVA) curves or fixed starting-order cutoffs (`from4`/`from5`) reintroduce arbitrary order boundaries for ~0.01% differences; (5) pooling the prior by singleton traffic $`n_{k,1}`$ pushes $`\bar D_1 \to 1`$ (10 GB BPB-inf 1.1538 → 1.1801); (6) degree-specific high-order escape rates for `deg == 1` intervals change BPB-inf by less than 0.01%; (7) **mathematical audit**: with the prior cap in place, sweeping $`m_{\mathrm{prior}}`$ across four orders of magnitude ($`10^2\dots10^5`$) changes 300M BPB-inf by only 0.00005 (0.00012 on 96M), confirming high robustness, and conditioning document-initial tokens on `SEP` was rejected because `SEP` inherits spurious cross-document left neighbors in the concatenated stream.
- **Storage/layout prototypes and trade-offs**: (1) rank-coded primary-state lengths (`LenRank`) and 3-byte delta-coded degree-1 edges (`EdgeDelta`) are bit-identical and shrink model size by **13.9%** and **31.4%** combined (300 MB: 1.889 → 1.296 GB), but cost ~10% and ~25% `mmap` scoring speed respectively (`unpack` throughput is nearly unchanged), so they remain candidate compact-format options rather than defaults; (2) fusing `cstar` into `ContTable` and recomputing `gamma` from bucket counts was rejected because `cstar == 0` and `tot_cs == 0` differ on document-final states and recomputation slowed scoring by ~35%; (3) 64-bit bitfield build nodes slowed SAM construction by ~30% and were replaced by plain-integer 24/40-byte nodes; (4) suffix-tree DFS state renumbering leaves 0.0% of 256-state blocks with suffix-link span below 64k and reduces per-state edge locality (89.5% → 86.5%), confirming that the natural creation order is already near-optimal; (5) `MADV_RANDOM` on `mmap` showed no gain.

</details>
