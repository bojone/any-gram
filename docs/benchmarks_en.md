[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

With the tokenizer and held-out set fixed, increasing the training corpus from 96 MB to 900 MB reduced the unbounded base model’s bits per byte (BPB) from 1.848738 to 1.473325. On the 900M model, enabling the document-prefix cache reduced BPB to **1.165945** and increased the time to score the full set from 0.251 to 0.347 seconds.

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

The three word-level training sets in this section use the same BytePiece 1.0.1 tokenizer trained on 900M. Each model uses its full vocabulary, including three reserved IDs. The tokenizer file has SHA-256 prefix `31dddff5caeeb5a2`. For every document we checked that concatenating the bytes of its tokens reproduced the input. This comparison measures the effect of **language model training size with a fixed tokenizer**. `byte96M` uses the same documents as 96M, with one token per byte.

The initial gates were learned on documents drawn from the 900M training pool. The meta-learning tasks exclude the complete 96M and 300M training sets and all held-out documents. The three sizes share one held-out set. We checked whole documents for exact byte matches after normalization against the union of all training sets, then removed duplicates within the held-out set. Removing three duplicate English documents gave these totals:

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

- **Environment:** any-gram 0.2.0, Linux x86-64, Intel Xeon Platinum 8575C, GCC 11.4 (C++17, `-O3 -pthread`), Python 3.12.2, NumPy 2.5.5. The main benchmarks use 16 threads, the large-corpus stress tests use 64, and Section 6 uses one. OpenBLAS, OpenMP and MKL thread counts are set to one. Timings are wall-clock intervals measured with `perf_counter()`. File and memory sizes use MiB ($`2^{20}`$ bytes).

## 2. Fitting and storage

### 2.1 Fixed tokenizer and byte-level control

Each run starts in a fresh process with contiguous `uint32` arrays `(flat, lengths)`. The timer covers one `fit()` call, including index construction and calibration of all 408 gates. Tokenization, file reads and initial compilation take place before timing. `VmHWM` is the process high-water mark at the end of fitting, including input and workspace. We read `VmRSS` after releasing the input arrays.

| Training set | `fit()` (s) | VmHWM (MiB) | VmRSS (MiB) | Model file (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 1.684 | 712 | 440 | 298.425 |
| 300M | 5.836 | 1,886 | 946 | 896.918 |
| 900M | 18.377 | 5,886 | 2,806 | 2,758.155 |
| byte96M | 8.114 | 2,164 | 829 | 781.511 |

We saved each model once. File sizes include the training corpus, the index and all 408 gates. For all four `.agm` files, the measured length matched the byte count computed from the [section directory and alignment rules](implementation_en.md#72-file-size-accounting).

| Training set | `save()` (s) | `load()` (ms) | `load(verify=True)` (ms) |
| :--- | ---: | ---: | ---: |
| 96M | 0.149 | 6.2 | 17.3 |
| 300M | 0.416 | 18.1 | 48.7 |
| 900M | 1.232 | 56.5 | 151.5 |
| byte96M | 0.347 | 24.9 | 53.7 |

In the same process we loaded each file three times per setting and report the median time until `load()` returned. File pages may already be in the operating system cache. The default loader maps the file and checks the structure and parameter bounds. `verify=True` adds a full-file checksum and further index checks. Both modes reproduced every gate value and the unbounded held-out BPB with and without caching.

### 2.2 Large corpora and index widths

These stress tests check index width selection, persistence and inference on large corpora. Each run uses a fresh process, memory-mapped input arrays and 64 threads. The peak is process `VmHWM` at the end of `fit()`, including data preparation and held-out buffers. Sizes are in GiB ($`2^{30}`$ bytes). Other jobs shared the machine during these runs, so the timings are indicative.

| Training set | Tokens | Vocabulary | Index / edge | Fit (s) | Peak (GiB) | File (GiB) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| Wikipedia and code · 9.92 GB | 2,064,022,931 | 49,895 | 32 bit / 6 B | 79.62 | 37.53 | 19.63 |
| WuDao Chinese · 30.00 GB | 6,935,053,091 | 20,000 | 64 bit / 7 B | 336.74 | 133.04 | 75.69 |

The 3,119,253 Wikipedia and code documents contain 2,067,142,185 symbols including separators and fit the [32-bit index](implementation_en.md#21-state-ids-and-addressing). The 8,739,404 WuDao documents contain 6,943,792,496 symbols including separators and require the 64-bit index. The two edge tables use `Pack16_32` and `Pack16_40`, respectively, a difference of one byte per stored edge.

The training texts contain 9,917,570,270 and 30,000,000,710 UTF-8 bytes, respectively, counted before tokenization. The corresponding BytePiece vocabulary files have SHA-256 prefixes `c20cd052b1e5a304` and `86a42b72b32b687c`. Re-encoding the texts with BytePiece 1.0.1 reproduced every token ID and document length.

The first held-out set uses the reserved documents from the three domains. The second starts with the first 60,000 WuDao evaluation documents. Excluding whole token sequences seen in training or earlier in evaluation left 11,496 documents (24,013,238 B) and 58,555 documents (199,442,502 B), respectively. The table reports held-out BPB. All four queries within a row use the same fitted model.

| Training set | Base 6 | 6 + Cache | Base ∞ | ∞ + Cache |
| :--- | ---: | ---: | ---: | ---: |
| Wikipedia and code · 9.92 GB | 1.175752 | 1.013771 | 1.148193 | 0.979978 |
| WuDao Chinese · 30.00 GB | 1.353472 | 1.215128 | 1.304131 | 1.161599 |

Both files passed `load(verify=True)`. After reloading we checked all gate values and every BPB in the table, verified that `ntp()` probabilities summed to one and checked the output length of `gen()`.

## 3. Held-out scoring

### 3.1 Unbounded order: overall and by domain

Each row reports median time over three `bpb()` calls on the entire held-out set. We also scored each domain separately and checked that the byte-weighted average matched the combined score.

| Training set | Setting | Overall BPB ↓ | Reduction | Chinese | English | Code | Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96M | Base | 1.848738 | — | 2.033278 | 1.806767 | 1.705850 | 0.146 |
| 96M | Base + Cache | 1.378904 | 25.41% | 1.670684 | 1.515031 | 0.950511 | 0.237 |
| 300M | Base | 1.664553 | — | 1.900999 | 1.668790 | 1.423469 | 0.186 |
| 300M | Base + Cache | 1.276641 | 23.30% | 1.581982 | 1.422059 | 0.825376 | 0.277 |
| 900M | Base | 1.473325 | — | 1.735326 | 1.557467 | 1.126745 | 0.251 |
| 900M | Base + Cache | 1.165945 | 20.86% | 1.474187 | 1.348827 | 0.674311 | 0.347 |
| byte96M | Base | 1.846123 | — | 2.040703 | 1.805405 | 1.691925 | 0.768 |
| byte96M | Base + Cache | 1.416990 | 23.25% | 1.728643 | 1.541673 | 0.980136 | 1.199 |

Overall BPB on 900M fell by 20.86%. Code showed the largest relative reduction of the three domains, from 1.126745 to 0.674311 (40.15%).

### 3.2 Query order in the word-level models

The upper panels plot BPB by order. The lower panels show the **absolute gap** to unbounded order for the same model, multiplied by 1,000. The horizontal axis spaces the measured orders equally.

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
| 1 | 6.5 / 11.9 | 6.7 / 11.9 | 6.9 / 12.2 | 16.7 / 30.5 |
| 2 | 61.7 / 84.8 | 68.9 / 88.6 | 84.7 / 96.0 | 94.8 / 166.6 |
| 3 | 99.7 / 145.8 | 115.1 / 157.7 | 147.3 / 175.8 | 160.8 / 298.8 |
| 4 | 122.8 / 187.0 | 145.8 / 209.1 | 189.1 / 244.6 | 239.7 / 439.8 |
| 5 | 135.7 / 210.5 | 166.3 / 241.4 | 218.0 / 287.6 | 323.1 / 568.7 |
| 6 | 141.3 / 223.7 | 177.3 / 258.4 | 233.2 / 312.7 | 401.9 / 686.1 |
| 8 | 145.3 / 227.9 | 189.9 / 269.0 | 249.4 / 331.9 | 528.1 / 857.6 |
| 16 | 147.3 / 232.9 | 189.5 / 274.6 | 255.6 / 344.0 | 727.4 / 1121.3 |
| ∞ | 146.3 / 236.9 | 186.5 / 276.7 | 251.2 / 346.9 | 768.5 / 1199.4 |

## 4. Batched splits: speed and accuracy

### 4.1 Batch timing

For each multi-byte token observed in training, we excluded the token itself and used dynamic programming to find the decomposition with the highest sum of BytePiece scores over the remaining vocabulary. Each source token has one rule that preserves its original bytes. `K` counts rules. For 300M we also drew 60 rules without replacement from the full list sorted by source ID, using `np.random.default_rng(42)`.

Each batch and setting starts in a fresh process that loads the model file. Timing covers one call to `delta_bits(rules, order='inf', loo=1, exact=False, cache=...)`. Memory columns report the process high-water mark `VmHWM` through the end of the call. Each rule applies independently to the same original corpus.

| Training set | K | Base (s) | + Cache (s) | Base (MiB) | + Cache (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96M | 28,297 | 5.72 | 9.33 | 934 | 939 |
| 300M | 60 | 3.74 | 4.93 | 1,159 | 1,289 |
| 300M | 28,977 | 20.76 | 32.34 | 2,639 | 2,680 |
| 900M | 29,551 | 76.08 | 113.91 | 7,669 | 7,663 |

On 300M, increasing the batch from 60 to 28,977 rules (about 483×) increased scoring time by 5.55× for Base and 6.56× for Base + Cache. Each batch shares one corpus scan across rules, but the two batches use different [accumulator layouts](implementation_en.md#42-shared-computation-in-batch-perturbation-evaluation): sparse for 60 rules ($`24K \lt V`$) and dense for the full batch ($`24K \ge V`$). Mixing in other rule types can also change the [evaluation path for the whole batch](perturbation_en.md#14-evaluation-paths-for-rule-batches).

![Batch time on 16 threads and error and agreement for 48 rules against fixed gates and per-rule refits](assets/perf_perturbation_overview.svg)

### 4.2 Checking 48 individual rules

The first 1,500 documents of 96M contain 898,518 tokens. We remapped the observed IDs in ascending order to 20,042 contiguous local IDs. Requiring at least three source occurrences and a target of 2 to 16 observed IDs left 12,935 splits. We sorted by source frequency and then ID, used `np.array_split` to form eight groups, and sampled six rules per group without replacement with `np.random.default_rng(42)`. Source frequencies ranged from 3 to 520, with a median of 10.5.

For each rule, the leave-one-document-out bit delta is the loss after editing minus the loss before editing across all 1,500 documents. Fast estimates and per-rule refits use unbounded order with `exact=False` and `exact=True`, respectively. The fixed-gate reference rebuilds counts with `order=2**31-1, exact=False`. This order exceeds the longest document before and after editing, and all IDs remain in vocabulary. See [Perturbation, Section 8](perturbation_en.md#8-fast-estimates-versus-per-rule-refits).

Divide the absolute error for rule $`r`$ by its source count $`m_r`$, then take the unweighted mean or median across rules to get MAE or MedAE in bits per occurrence. Pearson and Spearman measure linear and rank correlation between the two sets of **total bit deltas**.

$$
e_r=\frac{\lvert\widehat\Delta_r-\Delta_r\rvert}{m_r},\qquad
\mathrm{MAE}=\frac{1}{48}\sum_{r=1}^{48}e_r.
$$

| Setting | Reference | MAE | MedAE | Pearson | Spearman | Agree | False picks / misses |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | Fixed gates | 0.172 | 0.084 | 0.9890 | 0.9646 | 44 / 48 | 4 / 0 |
| Base | Refit | 0.214 | 0.135 | 0.9889 | 0.9642 | 44 / 48 | 4 / 0 |
| Base + Cache | Fixed gates | 0.272 | 0.203 | 0.9713 | 0.8694 | 42 / 48 | 5 / 1 |
| Base + Cache | Refit | 0.265 | 0.169 | 0.9731 | 0.8936 | 42 / 48 | 5 / 1 |

A split is selected when $`\Delta\lt0`$. With caching enabled, the fast estimate selected 16 splits. Five of them saved no bits after refitting, and one rejected split saved bits after refitting. The [per-rule CSV](assets/perturbation_48.csv) contains two rows per rule, with `cache` set to 0 or 1. Section 7 shows how to recompute the errors.

## 5. BytePiece vocabulary pruning

This experiment varies the scoring configuration **during pruning**. It trains BytePiece 1.0.1 tokenizers on the first 12,470 documents of 96M (24,002,278 bytes), with a vocabulary cap of 16,000. Both runs use the same growth procedure. The two pruning rounds score splits by unbounded-order leave-one-out deltas via the C function `ag_score_delete_words_ex`, with `options=0` in one run and `options=1` in the other.

Both runs evaluate 27,745 rules in the first round. The second round evaluates 10,476 rules for the base model and 13,720 with caching. Training time includes growth and pruning.

We re-encoded this training set and the held-out set from Section 1 with each tokenizer, fitted a language model for each token stream, and measured unbounded-order BPB under both settings. `B/token` divides held-out bytes by token count. The two BPB columns identify the settings used at evaluation time.

| Pruning | Training (s) | Vocabulary | Test tokens | B/token | Base BPB | + Cache BPB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 3.921 | 6,292 | 12,698,851 | 1.8910 | 2.039488 | 1.501550 |
| Base + Cache | 4.723 | 10,430 | 10,146,997 | 2.3665 | 2.047520 | 1.486781 |

On this corpus, Base pruning gave lower BPB under Base scoring, and cache-enabled pruning gave lower BPB under cache-enabled scoring. The latter retained 4,138 more vocabulary entries and reduced the held-out token count by 20.10%.

## 6. Single-thread prediction and generation

We loaded each model file with `n_threads=1` and passed the first 32 tokens of its first training document as a Python list. For each setting we warmed up `ntp()` and `gen()` once each and recorded medians over five rounds.

- `ntp()` returns probabilities for the entire vocabulary. Each round averages the latency of 200 calls (μs, lower is better).
- `gen()` reuses prefix state within a call. Each round uses 10 calls with `max_tokens=128, temperature=1.0` and seeds 0 through 9. Throughput divides 1,280 newly generated tokens by the elapsed seconds (tok/s, higher is better).

| Training set | Base · μs | + Cache · μs | Base · tok/s | + Cache · tok/s |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 69.17 | 70.31 | 15,077 | 16,860 |
| 300M | 647.96 | 645.70 | 11,545 | 11,896 |
| 900M | 71.83 | 72.78 | 7,517 | 7,267 |
| byte96M | 9.17 | 9.78 | 203,487 | 151,009 |

**Prefix sensitivity.** The 300M model took longer to predict from its first document. To separate the effects of the prefix and the model, we timed all nine combinations under Base scoring with the same warm-up and timing protocol. Each row fixes the model and each column fixes a 32-token prefix. All three models were slowest on the 300M prefix. Use a fixed prefix or average over the same set of prefixes when comparing `ntp()` latency.

| Model | 96M (μs) | 300M (μs) | 900M (μs) |
| :--- | ---: | ---: | ---: |
| 96M | 69.44 | 448.09 | 69.38 |
| 300M | 69.00 | 647.15 | 68.68 |
| 900M | 71.37 | 924.54 | 71.77 |

**Probability checks.** For both settings on all four models, we tested prefixes of length 0, 1, 2, 4, 8, 16 and 32 in the first document, for 56 checks. The maximum absolute deviation of the probability sum from one was `4.44e-16`. The negative base-2 log probability of the observed next token differed from `bits(..., token_wise=True)` by at most `1.47e-14` bits.

## 7. Measurement code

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
            with AnyGram.load(path, n_threads=threads) as lm:
                t = perf_counter()
                deltas = lm.delta_bits(rules, loo=1, cache=cache)
                print(cache, 'delta_bits (s), rules:', perf_counter() - t, len(deltas))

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
