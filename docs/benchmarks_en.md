[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Comparison](distinction_en.md) · [Tools](../tools/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

With the tokenizer and the 24 MB held-out set fixed, increasing the training corpus from 96 MB to 900 MB reduced the unbounded base model’s bits per byte (BPB) from 1.848738 to 1.473325. On the 900 MB model, enabling the document-prefix cache reduced BPB to **1.165945** and increased the time to score the full set from 0.306 to 0.415 seconds.

| What varies? | What stays fixed? | Where to look |
| :--- | :--- | :--- |
| Training size, query order or cache | Vocabulary, document boundaries and held-out set | The 96M, 300M and 900M rows in [Fitting and storage](#21-fixed-tokenizer-and-byte-level-control) and [Held-out scoring](#3-held-out-scoring) |
| Byte-level or word-level input | Original training and held-out text | [96M and byte96M](#33-byte-level-comparison-and-timing-by-order) |
| Error in the estimated cost of a split | Original model, replacement rule and cache setting | [48 rules](#42-checking-48-individual-rules) with two references: fixed gates and per-rule refits |
| Pruning method | Text, training budget and evaluation settings | [BytePiece pruning](#5-bytepiece-vocabulary-pruning), comparing vocabularies down a column |
| Next-token prediction latency | The same observed prefix | The cross-timings in [Single-thread prediction and generation](#6-single-thread-prediction-and-generation) |

[1. Data and metrics](#1-data-and-metrics) · [2. Fitting and storage](#2-fitting-and-storage) · [3. Held-out scoring](#3-held-out-scoring) · [4. Perturbation](#4-batched-splits-speed-and-accuracy) · [5. Pruning](#5-bytepiece-vocabulary-pruning) · [6. Inference](#6-single-thread-prediction-and-generation) · [7. Measurement code](#7-measurement-code)

## 1. Data and metrics

### 1.1 Training and held-out sets

The main benchmark uses complete documents from three domains. Chinese and English come from the 20231101 snapshot of [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), and code from [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean). Each domain contributes about 32, 100 or 300 MB at the three training scales. Training duplicates are retained. Byte counts use UTF-8 after Unicode NFC normalization. Dataset names give the combined size in decimal MB. The stress tests in §2.2 specify their own corpora and tokenizers.

| Training set | Documents | NFC bytes | Tokens | Vocabulary |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 47,918 | 96,151,981 | 31,118,957 | 29,814 |
| 300M | 172,439 | 300,005,400 | 95,054,347 | 29,814 |
| 900M | 439,889 | 900,019,621 | 289,712,857 | 29,814 |
| byte96M | 47,918 | 96,151,981 | 96,151,981 | 256 |

**Fixed vocabulary.** The word-level experiments use one tokenizer trained on 900M with BytePiece 1.0.1. We encoded all documents with BytePiece 1.0.2 and checked that concatenating the bytes of the pieces reproduced each input. The tokenizer file has SHA-256 prefix `31dddff5caeeb5a2`. Each model uses the full vocabulary, including three reserved IDs. The byte-level control `byte96M` uses the same documents as 96M, with one token per byte.

**Fixed held-out set.** The three sizes share one held-out set. We compared whole documents by their UTF-8 bytes after NFC normalization against all training sets, then removed three duplicate English documents from the held-out set. The 11,496 documents below have no whole-document matches in the fitting corpora or in the [meta-training and development tasks for gate initialization](../tools/README_en.md#data-and-checks). The initialization tasks draw from the 900M training pool after excluding all 96M and 300M training documents. The [engine comparison](distinction_en.md#4-matched-corpus-results) uses separate held-out sets.

| Domain | Documents | NFC bytes | Word-level tokens |
| :--- | ---: | ---: | ---: |
| Chinese | 6,961 | 8,013,733 | 2,281,603 |
| English | 3,682 | 7,999,392 | 2,985,932 |
| Code | 853 | 8,000,113 | 2,597,938 |
| Total | 11,496 | 24,013,238 | 7,865,473 |

### 1.2 Prediction settings and timing

- **Base** uses the default `cache=False`. **Base + Cache** (**+ Cache** in tables) sets `cache=True`, updating local statistics from the prefix already read in the current document. Each document starts with an empty context. `∞` denotes `order='inf'`.
- **BPB** measures prediction bits per byte; lower is better. Held-out scoring uses `loo=-1`. With total prediction bits $`L_d`$ and original byte count $`B_d`$ for each domain, the combined score weights each domain by its bytes. Reductions use unrounded values relative to Base at the same training size and order.

$$
\mathrm{BPB}=\frac{\sum_d L_d}{\sum_d B_d}=\frac{\sum_d B_d\thinspace\mathrm{BPB}(d)}{\sum_d B_d},
\qquad R=1-\frac{\mathrm{BPB}(\mathrm{Base+Cache})}{\mathrm{BPB}(\mathrm{Base})}.
$$

**Environment.** These results were measured with [any-gram 0.2.0](https://github.com/bojone/any-gram/tree/v0.2.0). To reproduce the timings and per-rule deltas, use that tag or its published package. The benchmarks ran on Linux x86-64 with an Intel Xeon Platinum 8575C, GCC 11.4 (C++17, `-O3 -pthread`), Python 3.12.2 and NumPy 2.5.5. The main runs used 16 threads, the large-corpus stress tests used 64 and §6 used one. OpenBLAS, OpenMP and MKL each used one thread.

**Units.** `perf_counter()` measures wall-clock time on a shared machine. Corpus sizes use decimal MB and GB. File and memory sizes use MiB ($`2^{20}`$ bytes) or GiB ($`2^{30}`$ bytes). For example, the 900M file is 2,892.13 MB in the [overview](../README_en.md#performance) and 2,758.155 MiB in §2.1.

## 2. Fitting and storage

### 2.1 Fixed tokenizer and byte-level control

Each run starts in a fresh process with contiguous `uint32` arrays `(flat, lengths)`. Timing covers one `fit()` call, including index construction and calibration of all 408 gates. Tokenization, file reads and initial compilation take place before timing.

The three size columns answer different questions. **Peak resident memory** (`VmHWM`) includes the input arrays and workspace through the end of fitting. **Current resident memory** (`VmRSS`) is measured after releasing the input arrays. **File size** counts the bytes needed to store the model. For example, the 900M run peaked at 5,887 MiB, occupied 2,806 MiB after releasing the input and produced a 2,758.155 MiB file.

| Training set | `fit()` (s) | VmHWM (MiB) | VmRSS (MiB) | Model file (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 1.715 | 713 | 441 | 298.425 |
| 300M | 5.906 | 1,915 | 975 | 896.918 |
| 900M | 19.348 | 5,887 | 2,806 | 2,758.155 |
| byte96M | 8.761 | 2,140 | 829 | 781.511 |

File sizes include the training corpus, the index and all 408 gates. For all four `.agm` files, the measured length matched the byte count computed from the [section directory and alignment rules](implementation_en.md#72-file-size-accounting).

**Storage and model state.** Each freshly fitted model was saved to a shared filesystem. We then loaded and verified the file and saved the mapped model to local `tmpfs`. We timed each write once. Both files were byte-identical. Network traffic and other jobs can affect shared storage timings.

| Training set | Shared `save()` (s) | `save()` tmpfs (s) | `load()` (ms) | `load(verify=True)` (ms) |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 0.191 | 0.108 | 7.4 | 18.5 |
| 300M | 1.261 | 0.314 | 21.5 | 52.4 |
| 900M | 14.221 | 1.113 | 62.8 | 170.5 |
| byte96M | 3.792 | 0.285 | 41.1 | 60.1 |

In the same process we loaded each file from shared storage three times per setting and report the median time until `load()` returned. File pages may already be in the operating system cache. The default loader maps the file and checks the structure and parameter bounds. `verify=True` adds a full-file checksum and further index checks. Both modes reproduced every gate value and the unbounded held-out BPB with and without caching.

### 2.2 Large corpora and index widths

These stress tests check index width selection, persistence and inference on large corpora. Each run uses a fresh process, memory-mapped input arrays and 64 threads. The peak is process `VmHWM` at the end of `fit()`, including data preparation and held-out buffers. Sizes are in GiB ($`2^{30}`$ bytes). Other jobs shared the machine during these runs, so the timings are indicative.

| Training set | Tokens | Vocabulary | Index / edge | Fit (s) | Peak (GiB) | File (GiB) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Wikipedia and code · 9.92 GB | 2,064,022,931 | 49,895 | 32 bit / 6 B | 86.75 | 37.57 | 19.63 |
| WuDao Chinese · 30.00 GB | 6,935,053,091 | 20,000 | 64 bit / 7 B | 375.10 | 133.05 | 75.69 |

The 3,119,253 Wikipedia and code documents contain 2,067,142,185 symbols including separators and fit the [32-bit index](implementation_en.md#21-state-ids-and-addressing). The 8,739,404 WuDao documents contain 6,943,792,496 symbols including separators and require the 64-bit index. The two edge tables use `Pack16_32` and `Pack16_40`, respectively, a difference of one byte per stored edge.

The training texts contain 9,917,570,270 and 30,000,000,710 UTF-8 bytes, respectively, counted before tokenization. The corresponding BytePiece vocabulary files have SHA-256 prefixes `c20cd052b1e5a304` and `86a42b72b32b687c`. Re-encoding the texts with BytePiece 1.0.2 reproduced every token ID and document length.

The first held-out set uses the reserved documents from the three domains. The second starts with the first 60,000 WuDao evaluation documents. Excluding whole token sequences seen in training or earlier in evaluation left 11,496 documents (24,013,238 B) and 58,555 documents (199,442,502 B), respectively. The table reports held-out BPB. All four queries within a row use the same fitted model.

| Training set | Base 6 | 6 + Cache | Base ∞ | ∞ + Cache |
| :--- | ---: | ---: | ---: | ---: |
| Wikipedia and code · 9.92 GB | 1.175752 | 1.013771 | 1.148193 | 0.979978 |
| WuDao Chinese · 30.00 GB | 1.353472 | 1.215128 | 1.304131 | 1.161599 |

Both files passed `load(verify=True)`. After reloading we checked all gate values and every BPB in the table, verified that `ntp()` probabilities summed to one and checked the output length of `gen()`.

**Large-scale batched splits.** Following Section 4.1, we sorted the 49,636 and 19,741 candidates by source ID and drew 60 rules without replacement from each pool, initializing `np.random.default_rng(42)` separately for each draw. Both settings used the same rules for a given corpus. Each run loaded the model in a fresh process and called `delta_bits(rules, order='inf', cache=...)` on 64 threads. Timing covers only that call. Peak memory is the process `VmHWM` when it returned.

| Training set | Index | Base (s) | + Cache (s) | Base (GiB) | + Cache (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Wikipedia and code · 9.92 GB | 32 bit | 54.02 | 65.27 | 21.47 | 22.43 |
| WuDao Chinese · 30.00 GB | 64 bit | 264.04 | 288.92 | 79.88 | 80.07 |

All four batches returned finite deltas and used sparse accumulators. The corpus and vocabulary change along with index width, so the time ratio between rows does not isolate the effect of index width.

## 3. Held-out scoring

### 3.1 Unbounded order: overall and by domain

Each row reports median time over three `bpb()` calls on the entire held-out set. We also scored each domain separately and checked that the byte-weighted average matched the combined score.

| Training set | Setting | Overall BPB ↓ | Reduction | Chinese | English | Code | Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96M | Base | 1.848738 | — | 2.033278 | 1.806767 | 1.705850 | 0.159 |
| 96M | Base + Cache | 1.378904 | 25.41% | 1.670684 | 1.515031 | 0.950511 | 0.242 |
| 300M | Base | 1.664553 | — | 1.900999 | 1.668790 | 1.423469 | 0.207 |
| 300M | Base + Cache | 1.276641 | 23.30% | 1.581982 | 1.422059 | 0.825376 | 0.293 |
| 900M | Base | 1.473325 | — | 1.735326 | 1.557467 | 1.126745 | 0.306 |
| 900M | Base + Cache | 1.165945 | 20.86% | 1.474187 | 1.348827 | 0.674311 | 0.415 |
| byte96M | Base | 1.846123 | — | 2.040703 | 1.805405 | 1.691925 | 0.810 |
| byte96M | Base + Cache | 1.416990 | 23.25% | 1.728643 | 1.541673 | 0.980136 | 1.277 |

**Compare cache settings at a fixed training size.** On 900M, enabling the cache lowered overall BPB by 20.86%. Code showed the largest relative reduction of the three domains, from 1.126745 to 0.674311 (40.15%).

**Check the vocabulary when comparing projects.** The 1.165945 BPB in this table uses the fixed 29,814-entry vocabulary. In the [BytePiece pruning experiment](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md#21-higher-order-pruning), cached pruning on the same 900 MB of training documents produced a 30,204-entry vocabulary and a cached score of 1.166264 BPB. The two measurements have the same denominator but predict different token sequences.

### 3.2 Query order in the word-level models

The upper panels plot BPB by order. Starting at order four, the lower panels show the absolute gap from the unbounded-order score for the same model and cache setting, in bits per 1,000 bytes. The horizontal axis spaces the measured orders equally.

![BPB at nine query orders for Base and Base + Cache at three training sizes, with the gap to unbounded order from order four onward](assets/bpb_order_curves.svg)

| Order | 96M · Base | 96M · + Cache | 300M · Base | 300M · + Cache | 900M · Base | 900M · + Cache |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.272272 | 2.735896 | 3.271413 | 2.734522 | 3.268651 | 2.734181 |
| 2 | 2.315131 | 1.834215 | 2.271284 | 1.824288 | 2.240984 | 1.829159 |
| 3 | 2.004633 | 1.517283 | 1.902291 | 1.471061 | 1.816910 | 1.432865 |
| 4 | 1.909648 | 1.436498 | 1.773628 | 1.368882 | 1.649846 | 1.306003 |
| 5 | 1.874539 | 1.408906 | 1.719208 | 1.329128 | 1.570264 | 1.250413 |
| 6 | 1.862731 | 1.395799 | 1.696841 | 1.309219 | 1.534031 | 1.221781 |
| 8 | 1.854867 | 1.388426 | 1.680255 | 1.295506 | 1.503687 | 1.198695 |
| 16 | 1.850441 | 1.381854 | 1.669653 | 1.283379 | 1.482929 | 1.177501 |
| ∞ | 1.848738 | 1.378904 | 1.664553 | 1.276641 | 1.473325 | 1.165945 |

At order one, the cache still uses token frequencies in the current document prefix through 11 dedicated gates. On 900M, moving from order 16 to unbounded order reduces BPB by a further 0.009604 for Base and 0.011556 for Base + Cache.

### 3.3 Byte-level comparison and timing by order

`byte96M` uses exactly the same training and held-out bytes as 96M. The held-out token count rises from 7,865,473 to 24,013,238. The table below gives byte-level BPB.

| Order | Base | Base + Cache | Reduction |
| :--- | ---: | ---: | ---: |
| 1 | 6.066163 | 5.215863 | 14.02% |
| 2 | 4.147955 | 4.017517 | 3.14% |
| 3 | 3.216752 | 2.804567 | 12.81% |
| 4 | 2.646745 | 2.098034 | 20.73% |
| 5 | 2.290357 | 1.822489 | 20.43% |
| 6 | 2.113007 | 1.654765 | 21.69% |
| 8 | 1.964003 | 1.539593 | 21.61% |
| 16 | 1.862037 | 1.441462 | 22.59% |
| ∞ | 1.846123 | 1.416990 | 23.25% |

The next table gives scoring time for the full set in milliseconds, with **Base / Base + Cache** in each cell. Finite orders use a single call each; ∞ uses the same measurements as Section 3.1.

| Order | 96M | 300M | 900M | byte96M |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 10.0 / 16.8 | 10.1 / 16.3 | 9.0 / 14.9 | 20.4 / 36.3 |
| 2 | 60.9 / 88.5 | 72.1 / 88.8 | 89.2 / 101.5 | 100.2 / 166.7 |
| 3 | 98.1 / 142.6 | 125.3 / 160.7 | 179.6 / 202.5 | 157.0 / 276.7 |
| 4 | 125.4 / 186.6 | 172.3 / 217.4 | 227.1 / 291.3 | 244.0 / 413.0 |
| 5 | 140.1 / 213.3 | 181.0 / 245.9 | 260.4 / 344.4 | 317.7 / 555.1 |
| 6 | 150.7 / 227.2 | 194.8 / 265.8 | 291.9 / 350.6 | 404.0 / 699.8 |
| 8 | 163.2 / 236.5 | 194.3 / 282.9 | 312.6 / 373.5 | 565.2 / 903.1 |
| 16 | 161.5 / 239.6 | 207.9 / 289.7 | 319.8 / 412.1 | 832.7 / 1184.8 |
| ∞ | 158.5 / 242.3 | 207.3 / 293.2 | 305.9 / 414.5 | 810.4 / 1277.2 |

## 4. Batched splits: speed and accuracy

### 4.1 Batch timing

For each multi-byte token observed in training, we excluded the token itself and used dynamic programming to find the decomposition with the highest sum of BytePiece scores over the remaining vocabulary. Each source token has one rule that preserves its original bytes. `K` counts rules. For 300M we also drew 60 rules without replacement from the full list sorted by source ID, using `np.random.default_rng(42)`.

All rows use the same fixed vocabulary. Each order and cache setting starts in a fresh process that loads the corresponding model. We time one call to `delta_bits(rules, order=n, exact=False, cache=...)`. Memory columns report the process high-water mark `VmHWM` through the end of the call. Each rule applies independently to the original corpus.

| Training set | K | Order | Base (s) | + Cache (s) | Base (MiB) | + Cache (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96M | 28,297 | 6 | 6.94 | 11.79 | 845 | 969 |
| 96M | 28,297 | ∞ | 5.06 | 7.61 | 831 | 914 |
| 300M | 60 | 6 | 4.73 | 6.06 | 1,196 | 1,346 |
| 300M | 60 | ∞ | 4.06 | 5.22 | 1,143 | 1,285 |
| 300M | 28,977 | 6 | 27.04 | 41.13 | 2,262 | 2,335 |
| 300M | 28,977 | ∞ | 19.38 | 27.32 | 2,313 | 2,344 |
| 900M | 29,551 | 6 | 104.69 | 149.88 | 6,607 | 6,590 |
| 900M | 29,551 | ∞ | 71.89 | 97.99 | 6,777 | 6,762 |

On 300M, increasing the batch from 60 to 28,977 rules (about 483×) increased unbounded-order scoring time by 4.78× for Base and 5.23× for Base + Cache. Each batch shares one corpus scan across rules, but the two batches use different [accumulator layouts](implementation_en.md#44-accumulator-addressing-and-precision): sparse for 60 rules ($`24K \lt V`$) and dense for the full batch ($`24K \ge V`$). In a mixed batch, oversized rules receive separate recounts. The [eligible candidate set](perturbation_en.md#14-evaluation-paths-for-rule-batches) determines whether the remaining rules can share a scan.

**Why can order six take longer?** For the same 29,551 rules on 900M, order six took 1.46× the unbounded time for Base and 1.53× with caching. Unbounded scoring can propagate probabilities along the continuation chain. Order six also reconstructs raw successor frequencies for edited five-token contexts. Several original contexts can map to one row, requiring their counts to be merged before choosing discount bins. See [Replacement perturbation §4.2](perturbation_en.md#42-left-side-local-replay-of-a-matched-block).

![Unbounded-order batch time on 16 threads and error and agreement for 48 rules against fixed gates and per-rule refits](assets/perf_perturbation_overview.svg)

### 4.2 Checking 48 individual rules

The first 1,500 documents of 96M contain 898,518 tokens. We remapped the observed IDs in ascending order to 20,042 contiguous local IDs. Requiring at least three source occurrences and a target of 2 to 16 observed IDs left 12,935 splits. We sorted by source frequency and then ID, used `np.array_split` to form eight groups, and sampled six rules per group without replacement with `np.random.default_rng(42)`. Source frequencies ranged from 3 to 520, with a median of 10.5.

**Two references for one estimate.** For each rule, compute the leave-one-document-out cost over all 1,500 documents after the edit minus the cost before it. Compare the unbounded-order fast estimate (`exact=False`) with two references:

- **Fixed gates:** call `lm.delta_bits([rule], order=2**31-1, exact=False, **opts)[0]` separately for each rule to recount and rescore the entire corpus with the original gates. The order exceeds every document length before and after the edit, so both predictions agree with unbounded order. This comparison isolates the error of the fast estimate.
- **Per-rule refit:** `order='inf', exact=True` also recalibrates the gates. The difference from the estimate now includes the effect of recalibration. The two errors can reinforce or cancel each other. See [Perturbation §8](perturbation_en.md#8-fast-estimates-versus-per-rule-refits).

Divide the absolute error for rule $`r`$ by its source count $`m_r`$, then take the unweighted mean or median across rules to get MAE or MedAE in bits per occurrence. Pearson and Spearman measure linear and rank correlation between the two sets of **total bit deltas**.

$$
e_r=\frac{\lvert\widehat\Delta_r-\Delta_r\rvert}{m_r},\qquad
\mathrm{MAE}=\frac{1}{48}\sum_{r=1}^{48}e_r.
$$

| Setting | Reference | MAE | MedAE | Pearson | Spearman | Agree | False picks / misses |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | Fixed gates | 0.172 | 0.084 | 0.9890 | 0.9646 | 44 / 48 | 4 / 0 |
| Base | Refit | 0.214 | 0.135 | 0.9889 | 0.9642 | 44 / 48 | 4 / 0 |
| Base + Cache | Fixed gates | 0.271 | 0.207 | 0.9718 | 0.8679 | 42 / 48 | 5 / 1 |
| Base + Cache | Refit | 0.265 | 0.169 | 0.9735 | 0.8921 | 42 / 48 | 5 / 1 |

**From scores to decisions.** Select a split when $`\Delta\lt0`$. With caching enabled, the fast estimate selected 16 splits. Five saved no bits after refitting (false positives), and one rejected split did save bits (a false negative). That leaves 42 agreements out of 48, even though the Pearson correlation is 0.9735. The [per-rule CSV](assets/perturbation_48.csv) contains two rows per rule, with `cache` set to 0 or 1. See [§7.2](#72-recomputing-errors-from-the-csv) to reproduce the error statistics.

## 5. BytePiece vocabulary pruning

This experiment varies the scoring configuration **during pruning**. It trains BytePiece 1.0.2 tokenizers on the first 12,470 documents of 96M (24,002,278 bytes), with a vocabulary cap of 16,000. Both runs use `order='inf'` and the same unigram growth procedure. The base run sets `cache=False` for both pruning rounds; the cached run uses the default `cache=True` for both.

Both runs evaluate 27,745 rules in the first round. The second round evaluates 10,476 rules for the base model and 13,709 with caching. Training time includes growth and pruning. We recorded the rule counts in separate replays, which produced `.bpk` files identical byte for byte to those from the timed runs.

Each tokenizer re-encodes the training documents and the held-out set from §1. We fit one language model per training stream and measure unbounded-order BPB with and without the cache. **Rows specify pruning; the last two columns specify evaluation.** B/Tok is the held-out byte count divided by the held-out token count. Higher B/Tok means fewer tokens; lower BPB means lower prediction cost.

| Pruning | Training (s) | Vocabulary | Held-out tokens | B/Tok ↑ | Base BPB ↓ | + Cache BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 3.746 | 6,293 | 12,698,821 | 1.8910 | 2.039490 | 1.501554 |
| Base + Cache | 4.264 | 10,382 | 10,202,232 | 2.3537 | 2.047105 | 1.486598 |

On this corpus, Base pruning gave lower BPB under Base scoring, and cache-enabled pruning gave lower BPB under cache-enabled scoring. The latter retained 4,089 more vocabulary entries and reduced the held-out token count by 19.66%.

## 6. Single-thread prediction and generation

We loaded each model file with `n_threads=1` and passed the first 32 tokens of its first training document as a Python list. For each setting we warmed up `ntp()` and `gen()` once each and recorded medians over five rounds.

- `ntp()` returns probabilities for the entire vocabulary. Each round averages the latency of 200 calls (μs, lower is better).
- `gen()` reuses prefix state within a call. Each round uses 10 calls with `max_tokens=128, temperature=1.0` and seeds 0 through 9. Throughput divides 1,280 newly generated tokens by the elapsed seconds (tok/s, higher is better).

| Training set | Base · μs | + Cache · μs | Base · tok/s | + Cache · tok/s |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 70.86 | 73.01 | 11,788 | 13,513 |
| 300M | 687.49 | 719.61 | 8,564 | 8,835 |
| 900M | 75.38 | 77.46 | 4,227 | 4,053 |
| byte96M | 10.15 | 9.93 | 183,074 | 138,410 |

**Why does the 300M row stand out?** The first table changes both the model and the prefix. To separate the two, we timed all nine combinations under Base scoring with the same warm-up and timing protocol. Each row below fixes the model. Each column fixes a 32-token prefix taken from the training set named in its heading.

| Model | 96M (μs) | 300M (μs) | 900M (μs) |
| :--- | ---: | ---: | ---: |
| 96M | 70.41 | 482.67 | 71.23 |
| 300M | 73.38 | 706.82 | 72.37 |
| 900M | 71.68 | 978.17 | 71.27 |

All three models were slowest on the prefix from 300M. For the 300M model alone, latency ranged from 72.37 to 706.82 μs across prefixes. To compare models, read down one column or average over the same set of prefixes.

**Probability checks.** For both settings on all four models, we tested prefixes of length 0, 1, 2, 4, 8, 16 and 32 in the first document, for 56 checks. The maximum absolute deviation of the probability sum from one was `4.44e-16`. The negative base-2 log probability of the observed next token differed from `bits(..., token_wise=True)` by at most `1.42e-14` bits.

## 7. Measurement code

To benchmark your own corpus, pass the tokenized training and held-out splits and optional replacement rules to the [benchmark script](../benchmarks/README_en.md). It reports fitting, storage, scoring, perturbations and single-threaded inference in JSON. The calls below show how to measure each operation.

### 7.1 Core calls

This example uses NumPy and any-gram. IDs 0, 1, 2 and 3 represent `a`, `b`, `c` and `ab`. The test document `[3, 2, 3, 0]` represents `abcaba`, six bytes. Splitting `[3] → [0, 1]` preserves the original bytes.

```python
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from any_gram import AnyGram


def inference(lm, prefix, cache):
    lm.ntp(prefix, cache=cache)
    lm.gen(prefix, max_tokens=128, seed=42, cache=cache)
    latency, throughput = [], []
    for _ in range(5):
        t = perf_counter()
        for i in range(200):
            lm.ntp(prefix, cache=cache)
        latency.append((perf_counter() - t) * 1e6 / 200)
        t = perf_counter()
        count = sum(len(lm.gen(prefix, max_tokens=128, seed=i, cache=cache))
                    for i in range(10))
        throughput.append(count / (perf_counter() - t))
    return median(latency), median(throughput)


def bench(train, test, n_bytes, vocab, rules, prefix, threads=2):
    orders = [1, 2, 3, 4, 5, 6, 8, 16, 'inf']
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'model.agm'
        expected = {}
        with AnyGram(n_threads=threads) as lm:
            t = perf_counter()
            lm.fit(train, vocab_size=vocab)
            print('fit (s):', perf_counter() - t)
            t = perf_counter()
            lm.save(path)
            print(path.name, 'save (s), file (B):', perf_counter() - t, path.stat().st_size)
            for cache in (False, True):
                curve = lm.bpb(test, n_bytes, order=orders, cache=cache)
                expected[cache] = curve[-1]
                print(cache, 'BPB:', curve.round(6))

        for verify in (False, True):
            times = []
            for _ in range(3):
                t = perf_counter()
                with AnyGram.load(path, n_threads=threads, verify=verify) as lm:
                    times.append((perf_counter() - t) * 1000)
            print(path.name, 'verify:', verify, 'load (ms):', median(times))
        with AnyGram.load(path, n_threads=threads) as lm:
            for cache in (False, True):
                actual = lm.bpb(test, n_bytes, cache=cache)
                np.testing.assert_allclose(actual, expected[cache], rtol=1e-10)

        for cache in (False, True):
            for order in (6, 'inf'):
                with AnyGram.load(path, n_threads=threads) as lm:
                    t = perf_counter()
                    deltas = lm.delta_bits(rules, order=order, cache=cache)
                    print(order, cache, 'delta_bits (s), rules:', perf_counter() - t, len(deltas))

        with AnyGram.load(path, n_threads=1) as lm:
            for cache in (False, True):
                print(cache, 'ntp (us), gen (tok/s):', inference(lm, prefix, cache))


train = [[3, 2, 0, 1] * 8, [0, 1, 2, 3], [3, 2, 3]]
bench(train, [[3, 2, 3, 0]], 6, 4, [([3], [0, 1])], train[0])
```

This example demonstrates the calls in one process. Pass [document lists or pairs of contiguous `uint32` arrays](guide_en.md) as `train` and `test`. `n_bytes` counts the original held-out bytes. To reproduce the timings, compile the shared library first, use 16 threads for batch tasks, and time each call as specified in its section. In Section 4.1, load the model file in a fresh process for each batch and setting. Timing immediately after `fit()` may reuse the [in-memory position index](implementation_en.md#73-position-index-and-process-memory).

### 7.2 Recomputing errors from the CSV

Run from the project root. The output gives the cache flag, reference column, MAE, MedAE and agreement count.

```python
import csv
from statistics import mean, median

with open('docs/assets/perturbation_48.csv', encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))
for cache in (0, 1):
    for ref in ('fixed_bits', 'refit_bits'):
        pairs = [(float(r['fast_bits']), float(r[ref]), int(r['occurrences']))
                 for r in rows if int(r['cache']) == cache]
        errors = [abs(a - b) / n for a, b, n in pairs]
        agree = sum((a < 0) == (b < 0) for a, b, _ in pairs)
        print(cache, ref, f'{mean(errors):.3f}', f'{median(errors):.3f}', agree)
```
