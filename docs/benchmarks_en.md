[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

With the tokenizer and held-out set fixed, increasing the word-level training corpus from 96 MB to 900 MB reduced unbounded-order Base BPB from 1.849307 to 1.473585. Enabling the document-prefix cache on the same 900M model reduced BPB further to **1.166028** and increased scoring time for the entire set from 0.256 to 0.346 seconds.

[1. Data and metrics](#1-data-and-metrics) · [2. Fitting and storage](#2-fitting-and-storage) · [3. Held-out scoring](#3-held-out-scoring) · [4. Perturbation](#4-batched-splits-speed-and-accuracy) · [5. Pruning](#5-bytepiece-vocabulary-pruning) · [6. Inference](#6-single-thread-prediction-and-generation) · [7. Measurement code](#7-measurement-code)

## 1. Data and metrics

### 1.1 Training and held-out sets

The Chinese and English texts come from the 20231101 snapshot of [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), and the code from [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean). Each domain contributes about 32, 100, or 300 MB at the three training scales. Samples keep whole documents and retain duplicates within the training set. Dataset names give the combined size in decimal MB. All byte counts use UTF-8 after Unicode NFC normalization.

| Training set | Documents | NFC bytes | Tokens | Vocabulary |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 47,918 | 96,151,981 | 31,118,957 | 29,814 |
| 300M | 172,439 | 300,005,400 | 95,054,347 | 29,814 |
| 900M | 439,889 | 900,019,621 | 289,712,857 | 29,814 |
| byte96M | 47,918 | 96,151,981 | 96,151,981 | 256 |

All word-level runs use the same BytePiece 1.0.1 tokenizer trained on 900M. Each model uses its full vocabulary, including three reserved IDs. The tokenizer file has SHA-256 prefix `31dddff5caeeb5a2`. For every document we checked that concatenating the bytes of its tokens reproduced the input. This comparison measures the effect of **language model training size with a fixed tokenizer**. `byte96M` uses the same documents as 96M, with one token per byte.

The three sizes share one held-out set. We checked whole documents for exact byte matches after normalization against the union of all training sets, then removed duplicates within the held-out set. Removing three duplicate English documents gave these totals:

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

- **Environment:** any-gram 0.2.0, Linux x86-64, Intel Xeon Platinum 8575C, GCC 11.4 (C++17, `-O3 -pthread`), Python 3.12.2, NumPy 2.5.5. Batch measurements use 16 threads and Section 6 uses one. OpenBLAS, OpenMP and MKL thread counts are set to one. Timings are wall-clock intervals measured with `perf_counter()`. File and memory sizes use MiB ($`2^{20}`$ bytes).

## 2. Fitting and storage

Each training set runs in a fresh process with pretokenized contiguous `uint32` arrays `(flat, lengths)`. After constructing the model, we time a single `fit()` call that builds the index and calibrates 84 base and 324 cache parameters in one leave-one-out pass. Both settings and all query orders share this fit. `VmHWM` is the process high-water mark at the end of fitting, including input and workspace. RSS is the resident process memory after releasing the input arrays. Timing for fitting and scoring uses 16 pinned CPUs. The memory and file measurements come from separate runs.

| Training set | `fit()` (s) | VmHWM (MiB) | RSS (MiB) | Base file (MiB) | Default file (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96M | 1.687 | 731 | 442 | 298.423 | 298.425 |
| 300M | 5.565 | 2,103 | 947 | 896.915 | 896.918 |
| 900M | 18.115 | 6,539 | 2,808 | 2,758.152 | 2,758.155 |
| byte96M | 7.931 | 2,132 | 831 | 781.508 | 781.511 |

`save(path, cache=False)` writes a base file. After fitting, `save(path)` also stores the cache gates by default. The size difference covers 324 `float64` values, section metadata and alignment. If you plan to use the cache, the default file avoids calibrating the cache gates on first use after loading a base file. See the [Guide](guide_en.md).

| Training set | Save option | `save()` (s) | `load()` (ms) | `load(verify=True)` (ms) |
| :--- | :--- | ---: | ---: | ---: |
| 96M | `cache=False` | 0.163 | 6.5 | 24.4 |
| 96M | Default | 0.164 | 8.0 | 22.9 |
| 300M | `cache=False` | 0.496 | 23.6 | 68.9 |
| 300M | Default | 0.472 | 23.5 | 57.5 |
| 900M | `cache=False` | 1.291 | 76.4 | 182.5 |
| 900M | Default | 1.282 | 73.3 | 175.7 |
| byte96M | `cache=False` | 0.412 | 33.5 | 72.2 |
| byte96M | Default | 0.613 | 31.8 | 62.2 |

We saved each file once and loaded it three times per verification setting in the same process. The table shows the median time until `load()` returned. File pages may already have been in the operating system cache. A default load maps the file and checks its structure; `verify=True` also scans the file to verify the checksum. We checked unbounded-order held-out BPB against the scores before saving, using Base on the base file and Base + Cache on the default file.

## 3. Held-out scoring

### 3.1 Unbounded order: overall and by domain

Each row reports median time over three `bpb()` calls on the entire held-out set. We also scored each domain separately and checked that the byte-weighted average matched the combined score.

| Training set | Setting | Overall BPB ↓ | Reduction | Chinese | English | Code | Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96M | Base | 1.849307 | — | 2.033689 | 1.806582 | 1.707331 | 0.148 |
| 96M | Base + Cache | 1.379126 | 25.42% | 1.670287 | 1.515566 | 0.951042 | 0.241 |
| 300M | Base | 1.664971 | — | 1.901695 | 1.668363 | 1.424452 | 0.191 |
| 300M | Base + Cache | 1.276821 | 23.31% | 1.581776 | 1.422269 | 0.825911 | 0.283 |
| 900M | Base | 1.473585 | — | 1.735857 | 1.556874 | 1.127586 | 0.256 |
| 900M | Base + Cache | 1.166028 | 20.87% | 1.474112 | 1.348716 | 0.674749 | 0.346 |
| byte96M | Base | 1.846270 | — | 2.040576 | 1.805112 | 1.692788 | 0.771 |
| byte96M | Base + Cache | 1.416534 | 23.28% | 1.728213 | 1.541013 | 0.979855 | 1.203 |

Overall BPB on 900M fell by 20.87%. Code showed the largest relative reduction of the three domains, from 1.127586 to 0.674749 (40.16%).

### 3.2 Query order in the word-level models

The upper panels plot BPB by order. The lower panels show the **absolute gap** to unbounded order for the same model, multiplied by 1,000. The horizontal axis spaces the measured orders equally.

![Nine-order BPB curves for Base and Base + Cache at three training sizes, with the gap to unbounded order from order four onward](assets/bpb_order_curves.svg)

| Order | 96M · Base | 96M · + Cache | 300M · Base | 300M · + Cache | 900M · Base | 900M · + Cache |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.272272 | 2.736202 | 3.271413 | 2.734825 | 3.268651 | 2.734449 |
| 2 | 2.315307 | 1.839337 | 2.271398 | 1.829789 | 2.241056 | 1.835304 |
| 3 | 2.006166 | 1.519246 | 1.903328 | 1.473086 | 1.817434 | 1.434889 |
| 4 | 1.910894 | 1.437045 | 1.774605 | 1.369463 | 1.650369 | 1.306532 |
| 5 | 1.875556 | 1.409434 | 1.720075 | 1.329612 | 1.570766 | 1.250721 |
| 6 | 1.863704 | 1.396127 | 1.697770 | 1.309522 | 1.534649 | 1.221863 |
| 8 | 1.855598 | 1.388753 | 1.681042 | 1.295862 | 1.504365 | 1.198951 |
| 16 | 1.851025 | 1.382132 | 1.670141 | 1.283634 | 1.483262 | 1.177661 |
| ∞ | 1.849307 | 1.379126 | 1.664971 | 1.276821 | 1.473585 | 1.166028 |

At order one, the cache still uses token frequencies in the current document prefix through 11 dedicated gates. On 900M, moving from order 16 to unbounded order reduces BPB by a further 0.009676 for Base and 0.011633 for Base + Cache.

### 3.3 Byte-level comparison and timing by order

`byte96M` uses exactly the same training and held-out bytes as 96M. The held-out token count rises from 7,865,473 to 24,013,238. The table below gives byte-level BPB.

| Order | Base | Base + Cache | Reduction |
| :--- | ---: | ---: | ---: |
| 1 | 6.066163 | 5.217080 | 14.00% |
| 2 | 4.147959 | 4.025311 | 2.96% |
| 3 | 3.216840 | 2.811758 | 12.59% |
| 4 | 2.647226 | 2.107052 | 20.41% |
| 5 | 2.291182 | 1.827587 | 20.23% |
| 6 | 2.114809 | 1.656782 | 21.66% |
| 8 | 1.964820 | 1.540594 | 21.59% |
| 16 | 1.862138 | 1.440915 | 22.62% |
| ∞ | 1.846270 | 1.416534 | 23.28% |

The next table gives scoring time for the full set in milliseconds, with **Base / Base + Cache** in each cell. Finite orders use a single call each; ∞ uses the same measurements as Section 3.1.

| Order | 96M | 300M | 900M | byte96M |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 6.3 / 11.2 | 6.6 / 11.4 | 6.6 / 11.4 | 18.2 / 29.3 |
| 2 | 60.1 / 88.3 | 66.4 / 88.2 | 75.0 / 94.2 | 94.5 / 165.5 |
| 3 | 97.7 / 145.3 | 111.1 / 154.7 | 138.5 / 174.0 | 160.5 / 303.2 |
| 4 | 121.4 / 189.2 | 145.3 / 209.2 | 190.3 / 244.7 | 242.3 / 447.6 |
| 5 | 137.9 / 210.8 | 170.2 / 239.7 | 214.3 / 288.1 | 330.6 / 580.1 |
| 6 | 142.7 / 219.9 | 177.6 / 256.9 | 233.2 / 313.5 | 410.8 / 700.4 |
| 8 | 146.8 / 227.7 | 188.1 / 279.2 | 247.4 / 331.4 | 549.5 / 879.3 |
| 16 | 148.0 / 233.3 | 199.8 / 285.4 | 259.9 / 343.6 | 737.1 / 1,133.4 |
| ∞ | 148.3 / 240.7 | 191.2 / 282.9 | 255.5 / 346.0 | 771.5 / 1,203.1 |

## 4. Batched splits: speed and accuracy

### 4.1 Batch timing

For each multi-byte token observed in training, we excluded the token itself and used dynamic programming to find the decomposition with the highest sum of BytePiece scores over the remaining vocabulary. Each source token has one rule that preserves its original bytes. `K` counts rules. For 300M we also drew 60 rules without replacement from the full list sorted by source ID, using `np.random.default_rng(42)`.

Each batch and setting starts in a fresh process that loads the default file. Timing covers one call to `delta_bits(rules, order='inf', loo=1, exact=False, cache=...)`. Memory columns report the process high-water mark `VmHWM` through the end of the call. Each rule applies independently to the same original corpus.

| Training set | K | Base (s) | + Cache (s) | Base (MiB) | + Cache (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96M | 28,297 | 7.72 | 12.61 | 965 | 955 |
| 300M | 60 | 5.13 | 6.40 | 1,223 | 1,361 |
| 300M | 28,977 | 27.72 | 35.57 | 2,735 | 2,749 |
| 900M | 29,551 | 75.11 | 119.73 | 7,946 | 7,931 |

On 300M, increasing the batch from 60 to 28,977 rules (about 483×) increased scoring time by 5.41× for Base and 5.56× for Base + Cache. Each batch shares one corpus scan across rules, but the two batches use different [accumulator layouts](implementation_en.md#42-shared-computation-in-batch-perturbation-evaluation): sparse for 60 rules ($`24K \lt V`$) and dense for the full batch ($`24K \ge V`$). Mixing in other rule types can also change the [evaluation path for the whole batch](perturbation_en.md#14-evaluation-paths-for-rule-batches).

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
| Base | Fixed gates | 0.184 | 0.086 | 0.9911 | 0.9624 | 43 / 48 | 4 / 1 |
| Base | Refit | 0.232 | 0.128 | 0.9860 | 0.9365 | 44 / 48 | 4 / 0 |
| Base + Cache | Fixed gates | 0.282 | 0.213 | 0.9701 | 0.8743 | 43 / 48 | 4 / 1 |
| Base + Cache | Refit | 0.277 | 0.202 | 0.9726 | 0.8934 | 43 / 48 | 4 / 1 |

A split is selected when $`\Delta\lt0`$. With caching enabled, the fast estimate selected 15 splits. Four of them saved no bits after refitting, and one rejected split saved bits after refitting. The [per-rule CSV](assets/perturbation_48.csv) contains two rows per rule, with `cache` set to 0 or 1. Section 7 shows how to recompute the errors.

## 5. BytePiece vocabulary pruning

This separate experiment trains tokenizers on the first 12,470 documents of 96M (24,002,278 bytes), with a vocabulary cap of 16,000 in BytePiece 1.0.1. Each run uses two rounds of unbounded-order leave-one-out perturbation via `ag_score_delete_words_ex` with `options=0` or `1`. Both runs score 27,745 candidates in round one. Timing covers one tokenizer training run, including vocabulary growth and pruning.

We re-encoded this training set and the held-out set from Section 1 with each tokenizer, fitted a language model for each token stream, and measured unbounded-order BPB under both settings. `B/token` divides held-out bytes by token count. The two BPB columns identify the settings used at evaluation time.

| Pruning | Training (s) | Vocabulary | Test tokens | B/token | Base BPB | + Cache BPB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 4.283 | 6,303 | 12,702,788 | 1.8904 | 2.040632 | 1.503028 |
| Base + Cache | 5.228 | 10,407 | 10,214,491 | 2.3509 | 2.046873 | 1.487070 |

Reading down each column, Base pruning scored lower under Base evaluation and cache-enabled pruning scored lower under cache-enabled evaluation. Cache-enabled pruning also shortened the held-out token stream by 19.59%. Tokenizer choice therefore depends on both the intended prediction setting and sequence length.

## 6. Single-thread prediction and generation

We loaded each default file with `n_threads=1` and passed the first 32 tokens of its first training document as a Python list. For each setting we warmed up `ntp()` and `gen()` once each and recorded medians over five rounds.

- `ntp()` returns probabilities for the entire vocabulary. Each round averages the latency of 200 calls (μs, lower is better).
- `gen()` reuses prefix state within a call. Each round uses 10 calls with `max_tokens=128, temperature=1.0` and seeds 0 through 9. Throughput divides 1,280 newly generated tokens by the elapsed seconds (tok/s, higher is better).

| Training set | Base · μs | + Cache · μs | Base · tok/s | + Cache · tok/s |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 70.18 | 71.04 | 14,026 | 15,248 |
| 300M | 604.27 | 607.50 | 8,527 | 9,855 |
| 900M | 72.12 | 72.37 | 6,315 | 7,364 |
| byte96M | 10.24 | 10.85 | 209,579 | 102,057 |

**Prefix sensitivity.** The 300M run stands out in the latency column. In a separate Base-only run, we passed each of the three word-level prefixes to every word-level model, using the same warm-up and five-round protocol. Each row fixes the model; each column identifies the source of the 32-token prefix. The 300M prefix gave the highest latency on all three models. Compare models with the same prefix when measuring `ntp()` latency.

| Model | 96M (μs) | 300M (μs) | 900M (μs) |
| :--- | ---: | ---: | ---: |
| 96M | 72.49 | 486.60 | 72.34 |
| 300M | 72.95 | 662.29 | 72.06 |
| 900M | 79.50 | 998.52 | 70.92 |

**Probability checks.** For both settings on all four models, we tested prefixes of length 0, 1, 2, 4, 8, 16 and 32 in the first document, for 56 checks. The maximum absolute deviation of the probability sum from one was `2.22e-16`. The negative base-2 log probability of the observed next token differed from `bits(..., token_wise=True)` by at most `1.33e-14` bits.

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
        base, full = Path(folder) / 'base.agm', Path(folder) / 'full.agm'
        expected = {}
        with AnyGram(n_threads=threads) as lm:
            t = perf_counter()
            lm.fit(train, vocab_size=vocab)
            print('fit (s):', perf_counter() - t)
            for path, mode in ((base, False), (full, None)):
                t = perf_counter()
                lm.save(path, cache=mode)
                print(path.name, 'save (s), file (B):', perf_counter() - t, path.stat().st_size)
            for cache in (False, True):
                curve = lm.bpb(test, n_bytes, order=orders, cache=cache)
                expected[cache] = curve[-1]
                print(cache, 'BPB:', curve.round(6))

        for path, cache in ((base, False), (full, True)):
            for verify in (False, True):
                times = []
                for _ in range(3):
                    t = perf_counter()
                    with AnyGram.load(path, n_threads=threads, verify=verify) as lm:
                        times.append((perf_counter() - t) * 1000)
                print(path.name, 'verify:', verify, 'load (ms):', median(times))
            with AnyGram.load(path, n_threads=threads) as lm:
                actual = lm.bpb(test, n_bytes, cache=cache)
                np.testing.assert_allclose(actual, expected[cache], rtol=1e-10)

        for cache in (False, True):
            with AnyGram.load(full, n_threads=threads) as lm:
                t = perf_counter()
                deltas = lm.delta_bits(rules, loo=1, cache=cache)
                print(cache, 'delta_bits (s), rules:', perf_counter() - t, len(deltas))

        with AnyGram.load(full, n_threads=1) as lm:
            for cache in (False, True):
                print(cache, 'ntp (us), gen (tok/s):', inference(lm, prefix, cache))


train = [[3, 2, 0, 1] * 8, [0, 1, 2, 3], [3, 2, 3]]
bench(train, [[3, 2, 3, 0]], 6, 4, [([3], [0, 1])], train[0])
```

This example demonstrates the calls in one process. Pass [document lists or pairs of contiguous `uint32` arrays](guide_en.md) as `train` and `test`. `n_bytes` counts the original held-out bytes. To reproduce the timings, compile the shared library first, use 16 threads for batch tasks, and time each call as specified in its section. In Section 4.1, load the default file in a fresh process for each batch and setting. Timing immediately after `fit()` may reuse the [in-memory position index](implementation_en.md#73-position-index-and-process-memory).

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
