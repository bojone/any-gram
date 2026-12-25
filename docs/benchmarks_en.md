[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

Two questions guide the choice of query order and extensions. How long does it take to build a model for a collection of documents? Once fitted, which settings save the most bits on new text? The tables separate **one-time fitting costs** from **per-call costs**. A vocabulary pruning experiment then compares two objectives: shorter token sequences and better predictions.

[1. Data and metrics](#1-data-and-measurement-protocol) · [2. Build and load](#2-fitting-saving-and-loading) · [3. Held-out scores](#3-query-orders-and-extensions) · [4. Perturbation](#4-batched-splits-speed-and-accuracy) · [5. Pruning](#5-bytepiece-vocabulary-pruning) · [6. Inference](#6-single-thread-prediction-and-generation) · [7. Code](#7-measuring-your-own-corpus) · [Engine comparison](distinction_en.md)

## 1. Data and measurement protocol

### 1.1 Which documents are used for fitting?

The source text combines the 20231101 Chinese and English editions of [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) with code from [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean). `300M`, `900M`, and `byte100M` refer to the approximate number of UTF-8 bytes, with splits at document boundaries. Word-level tokens are BytePiece units. In the byte model each token is one byte.

| Training set | Documents | UTF-8 bytes | Tokens | Vocabulary |
| :--- | ---: | ---: | ---: | ---: |
| `300M` | 146,629 | 299,813,032 | 54,173,806 | 97,541 |
| `900M` | 439,889 | 900,019,660 | 162,615,111 | 97,541 |
| `byte100M` | 49,426 | 100,000,576 | 100,000,576 | 256 |

- **Word evaluation: `ev10k`.** Start with the token stream before the first round of BytePiece pruning on the `900M` mixture. Fit the `300M` language model on the first 146,629 documents and evaluate on the next 10,000 (3,476,886 tokens, 19,155,153 bytes). The split holds out documents from the language model's counts and parameter fit. The candidate vocabulary was built on the full `900M` corpus. We use the `900M` model itself for resource and timing measurements.
- **Byte and pruning evaluations.** `byte100M` uses the first 49,426 training documents. This model and the tokenizers in Section 5 share a separate evaluation set: 6,961 Chinese documents (8,013,733 bytes), 3,685 English documents (8,000,610 bytes), and 853 code documents (8,000,113 bytes), totaling 24,014,456 bytes.
- **Perturbation accuracy.** Section 4.2 uses a separate set of 1,500 documents, 548,351 tokens, and a vocabulary of 57,188 to allow individual refits for 48 rules.

### 1.2 Reading the tables

- **BPB** is the total number of prediction bits divided by the original byte count. Lower is better. `BPB-inf` uses `order='inf'`. Held-out evaluation uses `loo=False` and starts each document with an empty prefix. Aggregate domains by **original byte count**:

$$
\mathrm{BPB}_{\mathrm{all}}=\frac{\sum_d \mathcal L_d}{\sum_d B_d}=\frac{\sum_d B_d\thinspace\mathrm{BPB}_d}{\sum_d B_d}.
$$

- **B/token** in the pruning table divides source bytes by token count. For the same text, higher means shorter sequences. File and memory sizes use MiB ($`2^{20}`$ bytes) or GiB ($`2^{30}`$ bytes). Peak memory is Linux `VmHWM`, the process high-water mark including input, temporary arrays, and earlier stages.
- **Settings** are written as `(cache, cls)` with `F` for `False` and `T` for `True`. `FF` is the base, `FT` enables word classes, `TF` enables the prefix cache, and `TT` enables both. The figures use `∞` for `'inf'`.
- **Timing** uses Linux x86-64, C++17, `-O3 -pthread`, and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. Builds and batch operations use 16 threads; inference uses one. Stages are timed separately in wall-clock time. Repetitions are specified below. Section 7 provides runnable measurement code; supply your own large corpora and token arrays.

## 2. Fitting, saving, and loading

### 2.1 How long does training take?

`fit()` builds the base. The first accesses to `cache_params` and `cls_params` fit the prefix cache and word classes, respectively. Columns marked `+` show **additional time**. If `bits()` is the first call that needs an extension, its time includes fitting that extension.

| Training set | `fit()` | + Cache | + Classes | Sum | Peak at base fit |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `300M` | 2.47 s | 1.78 s | 5.94 s | 10.18 s | 1,193 MiB |
| `byte100M` | 8.77 s | 7.89 s | 9.00 s | 25.67 s | 1,911 MiB |
| `900M` | 9.51 s | 6.91 s | 18.26 s | 34.68 s | 2,949 MiB |

Each corpus used a fresh process. Construct the model object before timing, then fit the base and each extension once, in table order. Totals use unrounded measurements. For `byte100M`, the base file was saved separately before fitting extensions, outside the fitting times. Sections 2 and 6 used an Intel Xeon Platinum 8575C.

The `900M` word model has about three times as many tokens as `300M`. Fitting cost also depends on the index and working space. For example, `300M` can retain its position tables within a 256 MiB budget after fitting, while `900M` exceeds this budget. See [Implementation, Section 2.4](implementation_en.md#24-corpus-encoding-and-the-position-index).

### 2.2 How much does verification cost on the same file?

The full file includes both extensions. Time one `save()` of the full model after fitting, then load that file three times with the defaults and three times with `verify=True` in the same process. Each column reports median elapsed time from calling `load()` to obtaining a usable model. Reads follow the write, so file pages may be in the system cache.

| Corpus | Base file | Full file | Save full | Default load | Verified load |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `300M` | 520.44 MiB | 585.62 MiB | 0.313 s | 113.7 ms | 140.3 ms |
| `byte100M` | 812.64 MiB | 812.81 MiB | 0.412 s | 25.8 ms | 63.3 ms |
| `900M` | 1,564.96 MiB | 1,698.52 MiB | 1.149 s | 281.6 ms | 374.4 ms |

`load()` maps large arrays, checks the file structure, and rebuilds derived tables. `verify=True` also scans the file to verify its checksum and additional index constraints. See [Implementation, Section 7](implementation_en.md#7-from-array-sizes-to-measured-bytes-per-token) for the relationship between file size and resident memory.

## 3. Query orders and extensions

For each training set, hold the base and fitted extensions fixed and switch settings on the same evaluation documents. Times cover one unbounded-order evaluation with the extensions prepared. Relative reduction is `1 - BPB / BPB_base`. The two models have different evaluation sets, so compare changes within each table.

![Held-out BPB and changes from the base within each of the word and byte evaluations](assets/quadrant_bpb.svg)

### 3.1 Word model: `300M` → `ev10k`

| Setting | BPB-inf ↓ | Reduction from base | Scoring time |
| :--- | ---: | ---: | ---: |
| Base `FF` | 1.781280 | — | 0.0638 s |
| Word classes `FT` | 1.662534 | 6.67% | 0.0802 s |
| Prefix cache `TF` | 1.390145 | 21.96% | 0.0861 s |
| Both `TT` | **1.322702** | 25.74% | 0.1114 s |

Adding word classes to the base saves about 0.119 BPB. Adding them to a model with the prefix cache takes BPB from 1.390145 to 1.322702, a further 4.85% reduction. The two extensions work together, with overlapping gains.

### 3.2 Byte model: `byte100M` → three evaluation domains

| Setting | Overall BPB-inf ↓ | Reduction from base | Chinese | English | Code | Scoring time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `FF` | 1.843796 | — | 2.051911 | 1.815870 | 1.663255 | 0.7994 s |
| Word classes `FT` | 1.843069 | 0.04% | 2.050934 | 1.815874 | 1.662048 | 1.0082 s |
| Prefix cache `TF` | 1.434029 | 22.22% | 1.738846 | 1.560813 | 1.001901 | 1.4289 s |
| Both `TT` | **1.432649** | 22.30% | 1.735693 | 1.560443 | 1.001286 | 1.7046 s |

The prefix cache helps most on code, taking BPB from 1.663255 to 1.001901, a 39.76% reduction. Word classes have a much smaller effect. Used alone, they lower overall BPB by about 0.00073 while English BPB rises slightly from 1.815870 to 1.815874. Consider both domain scores and fitting cost when choosing a setting.

### 3.3 Nine orders on the same model

Pass `order=[1, 2, 3, 4, 5, 6, 8, 12, 'inf']` to `bpb()` to obtain one column. Each distinct order gets its own scoring pass over the same fitted model. The horizontal axis spaces the selected orders equally; the right panel zooms in from order four.

![Nine query orders on the 300M word model and ev10k, with a closer view from order four](assets/bpb_order_curves.svg)

| Order | Base `FF` | Classes `FT` | Cache `TF` | Both `TT` | `TT` reduction from base |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1` | 2.551990 | 2.551990 | 2.141730 | 2.141730 | 16.08% |
| `2` | 1.976878 | 1.873716 | 1.567532 | 1.509743 | 23.63% |
| `3` | 1.826692 | 1.707692 | 1.435422 | 1.367611 | 25.13% |
| `4` | 1.796312 | 1.677491 | 1.409598 | 1.342082 | 25.29% |
| `5` | 1.788796 | 1.670022 | 1.401532 | 1.334089 | 25.42% |
| `6` | 1.785947 | 1.667187 | 1.397900 | 1.330479 | 25.50% |
| `8` | 1.783612 | 1.664860 | 1.394713 | 1.327297 | 25.58% |
| `12` | 1.782576 | 1.663827 | 1.392977 | 1.325566 | 25.64% |
| `inf` | 1.781280 | 1.662534 | 1.390145 | 1.322702 | 25.74% |

At order one, classes do not participate in prediction: `FF` matches `FT`, and `TF` matches `TT`. The prefix cache still tracks within-document frequencies. Moving from order six to unbounded order saves another 0.004667 BPB for the base and 0.007777 with both extensions. All four curves fall across the orders measured here. Run the same queries to check the trend on another corpus.

## 4. Batched splits: speed and accuracy

Use large corpora for timing and a smaller corpus where individual refits are feasible for accuracy. The left panel reports these two experiments separately. Section 6 covers the single-thread inference results on the right.

![300M split timings, two references for 48 rules, and 900M single-thread inference](assets/perf_perturbation_overview.svg)

### 4.1 How long does a batch of splits take?

Call `delta_bits(rules, order='inf', loo=True, exact=False, ...)`. Each candidate splits a token into multiple existing tokens, independently of the other rules. Timing covers one batch call with the requested extensions already fitted. `K` counts effective splits. Large batches include candidate tokens that occur in the corpus and have a split available.

| Corpus · `K` | Metric | Base `FF` | Classes `FT` | Cache `TF` | Both `TT` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `300M` · 60 | Time | 1.68 s | 3.24 s | 2.53 s | 4.28 s |
|  | Peak | 1,202 MiB | 1,201 MiB | 1,197 MiB | 1,197 MiB |
| `300M` · 94,993 | Time | 7.34 s | 13.86 s | 14.23 s | 20.87 s |
|  | Peak | 1,389 MiB | 1,861 MiB | 1,536 MiB | 2,018 MiB |
| `900M` · 96,890 | Time | 27.48 s | — | — | — |
|  | Peak | 4,479 MiB | — | — | — |

Both `300M` batches share a corpus scan across rules. Only the 60-rule batch satisfies the sparse-buffer condition of at least 4,096 explicit states and $`24K\lt V`$. With the base alone, about 1,583 times as many candidates took about 4.4 times as long. Each `VmHWM` includes earlier fitting in that run. Dashes denote missing measurements. Mixing in merges can change the path for the entire batch; see the [dispatch table](perturbation_en.md#14-how-is-the-algorithm-chosen-for-a-batch).

### 4.2 Fast estimates against two references

Score the same 48 split rules on 1,500 documents with `order='inf', loo=True`. Compare each fast estimate $`\widehat\Delta`$ with two rescored results. The fixed-parameter control also holds class labels and selected higher-order class rows fixed. The refit reference uses `exact=True`, refitting the active modules and rebuilding class structure when applicable.

**Error denominator.** For rule $`r`$ with $`m_r`$ occurrences, compute $`\vert\widehat\Delta_r-\Delta_r\vert/m_r`$ in bits per occurrence (bit/occ). MAE and MedAE are the arithmetic mean and median over the 48 rules. Pearson and Spearman measure linear and rank correlation of the **total bit deltas**. Agreement counts matching decisions when a split is selected for $`\Delta\lt0`$.

| Setting | Reference | MAE | MedAE | Pearson | Spearman | Agreement |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Base | Fixed | 0.388 | 0.145 | 0.9755 | 0.9363 | 43 / 48 |
| Base | Refit | 0.393 | 0.146 | 0.9740 | 0.9345 | 43 / 48 |
| Prefix cache | Fixed | 0.462 | 0.187 | 0.9772 | 0.9421 | 42 / 48 |
| Prefix cache | Refit | 0.540 | 0.224 | 0.9739 | 0.9295 | 42 / 48 |
| Word classes | Fixed | 1.099 | 0.642 | 0.9814 | 0.9313 | 46 / 48 |
| Word classes | Refit | 189.417 | 113.839 | 0.0873 | 0.2080 | 28 / 48 |
| Cache and classes | Fixed | 0.663 | 0.461 | 0.9938 | 0.9706 | 48 / 48 |
| Cache and classes | Refit | 107.832 | 68.137 | 0.0888 | 0.1824 | 23 / 48 |

For these rules with both extensions enabled, agreement is 100% against the fixed control and 47.9% against refits. The mean absolute difference between the two references themselves is 107.607 bit/occ. For vocabulary pruning, consider refit decisions alongside the final held-out score.

[Per-rule data (CSV)](assets/perturbation_48.csv) · [Rule selection, controls and calculation](perturbation_en.md#9-fast-estimates-versus-refits)

## 5. BytePiece vocabulary pruning

If the prefix cache helps prune a vocabulary, must it also be enabled at evaluation time? The **pruning setting** and the **evaluation setting** can be chosen independently. This experiment prunes four times on the same mixed corpus, then evaluates each result four ways.

1. **Prune.** Training text totals 24,002,736 bytes and the target vocabulary cap is 16,000. All four runs start with 28,202 entries and use two pruning rounds, choosing splits from perturbation estimates under the specified setting. Timing covers pruning, with evaluation measured separately.
2. **Evaluate.** Encode the training and evaluation text with each tokenizer, fit a language model on its training stream, and measure held-out BPB-inf for all four settings. The denominator is the same 24,014,456 bytes for each tokenizer.

![Rows fix the pruning setting, columns fix the evaluation setting, and green marks the lowest BPB per column](assets/pruning_quadrant_matrix.svg)

| Pruning setting | Time | Final vocab | B/token | Eval `FF` | Eval `FT` | Eval `TF` | Eval `TT` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `FF` | 4.995 s | 6,556 | 1.8852 | **2.0563** | 2.0358 | 1.5184 | 1.5106 |
| Word classes `FT` | 7.370 s | 15,985 | 3.4371 | 2.1435 | 2.0554 | 1.5635 | 1.5234 |
| Prefix cache `TF` | 7.900 s | 11,206 | 2.3546 | 2.0634 | **2.0315** | **1.5020** | **1.4895** |
| Both `TT` | 10.312 s | 15,979 | 3.2241 | 2.1165 | 2.0470 | 1.5358 | 1.5037 |

**Read down a column to choose a tokenizer.** For base-only deployment, the minimum in `FF` is 2.0563. With both extensions at evaluation time, the minimum in `TT` is 1.4895, from the tokenizer pruned with the prefix cache alone. That tokenizer has the lowest BPB in three of the four columns.

**Read across a row to weigh costs.** Compared with base-driven pruning, cache-driven pruning shortens the evaluation stream from 12,738,428 to 10,198,745 tokens, a reduction of about 19.9%. Class-driven pruning gives a shorter sequence still (6,986,735 tokens), with a BPB of 1.5234 in `TT`. Measure sequence length and prediction cost separately when both matter.

## 6. Single-thread prediction and generation

One `ntp()` call returns a full vocabulary distribution. `gen()` reuses prefix state as it generates successive tokens within a call. Load each full file with `n_threads=1` and pass the first 32 tokens of the first training document as a fixed Python list. For each setting, warm up both calls, then take the median of five rounds for each metric.

- `ntp()`: 200 calls per round, measuring mean microseconds (μs) per call.
- `gen()`: 10 calls per round with seeds 0 through 9, `max_tokens=128, temperature=1.0`. Divide the 1,280 new tokens in each round by that round's elapsed seconds.

| Model | Metric | Base `FF` | Classes `FT` | Cache `TF` | Both `TT` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `900M` | `ntp` (μs ↓) | 74.63 | 204.63 | 76.05 | 206.52 |
|  | `gen` (tok/s ↑) | 6,145 | 2,381 | 6,582 | 2,401 |
| `byte100M` | `ntp` (μs ↓) | 14.37 | 14.83 | 14.88 | 15.47 |
|  | `gen` (tok/s ↑) | 184,754 | 146,390 | 126,650 | 107,555 |

The same 32-token length covers different amounts of raw text under different tokenizations. Different settings can also generate different continuations. For an application benchmark, use representative prefix lengths, vocabulary, and generation lengths.

**How can we check predictions?** Take prefixes of length 0, 1, 2, 4, 8, 16, and 32 from each model's first document under all four settings. Sum each `ntp()` vector and compare the negative log probability of the actual next token with its entry in `bits(..., token_wise=True)`. Across 56 checks, the largest deviation of the sum from 1 was $`3.33\times10^{-16}`$ and the largest absolute cost difference was $`4.44\times10^{-15}`$ bits.

## 7. Measuring your own corpus

This example needs only NumPy and any-gram. Suppose IDs 0, 1, 2, and 3 represent `a`, `b`, `c`, and `ab`. The test document `[3, 2, 3, 0]` encodes `abcaba`: four tokens in six bytes. Splitting `[3] → [0, 1]` preserves the text. Expect four BPB curves of nine values each, timings for one rule and two loading modes, and four sets of inference measurements.

```python
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from any_gram import AnyGram


def peak_mib():
    status = Path('/proc/self/status')
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) / 1024
    return None


def inference(lm, prefix, cache, cls):
    options = dict(cache=cache, cls=cls)
    lm.ntp(prefix, **options)
    lm.gen(prefix, max_tokens=128, seed=42, **options)
    latency, throughput = [], []
    for _ in range(5):
        t = perf_counter()
        for i in range(200):
            lm.ntp(prefix, **options)
        latency.append(1e6 * (perf_counter() - t) / 200)
        t = perf_counter()
        count = sum(len(lm.gen(prefix, max_tokens=128, seed=i, **options))
                    for i in range(10))
        throughput.append(count / (perf_counter() - t))
    return median(latency), median(throughput)


def bench(train, test, n_bytes, vocab, rules, prefix, threads=2):
    orders = [1, 2, 3, 4, 5, 6, 8, 12, 'inf']
    modes = [(False, False), (False, True), (True, False), (True, True)]
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'model.agm'
        with AnyGram(n_threads=threads) as lm:
            t = perf_counter()
            lm.fit(train, vocab_size=vocab)
            print('fit (s), peak (MiB):', perf_counter() - t, peak_mib())
            for attr in ('cache_params', 'cls_params'):
                t = perf_counter()
                getattr(lm, attr)
                print(attr, '(s):', perf_counter() - t)
            t = perf_counter()
            lm.save(path, cache=True, cls=True)
            print('save (s), file (B):', perf_counter() - t, path.stat().st_size)
            for cache, cls in modes:
                curve = lm.bpb(test, n_bytes, order=orders, cache=cache, cls=cls)
                print(cache, cls, 'BPB:', curve.round(6))
            expected = lm.bits(test, cache=True, cls=True)
            t = perf_counter()
            deltas = lm.delta_bits(rules, loo=True, exact=False)
            print('delta_bits (s), rules:', perf_counter() - t, len(deltas))

        for verify in (False, True):
            times = []
            for _ in range(3):
                t = perf_counter()
                with AnyGram.load(path, n_threads=threads, verify=verify) as lm:
                    times.append(1000 * (perf_counter() - t))
            print('verify:', verify, 'load (ms):', median(times))
        with AnyGram.load(path, n_threads=1) as lm:
            actual = lm.bits(test, cache=True, cls=True)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-10)
            for cache, cls in modes:
                us, tps = inference(lm, prefix, cache, cls)
                print(cache, cls, 'ntp (us), gen (tok/s):', us, tps)


train = [[3, 2, 0, 1] * 8, [0, 1, 2, 3], [3, 2, 3]]
test = [[3, 2, 3, 0]]
bench(train, test, 6, 4, [([3], [0, 1])], train[0])
```

**Read the output.** On this tiny corpus the base scores about 1.288483 BPB at order one, rises to 1.495222 at order two, and falls to 1.258713 at order four. Compare this with Section 3.3 to see how the relationship between order and held-out BPB varies with the corpus.

For a full measurement:

1. Replace `train` and `test` with your own training and evaluation documents, either as document lists or as pairs of contiguous `uint32` arrays `(flat, lengths)`. Count `n_bytes` on the original evaluation text. Choose a representative token sequence for `prefix`. See the [Guide](guide_en.md) for input formats.
2. Set `threads` to the desired parallelism. Let the shared library compile before launching fresh processes for each `VmHWM` measurement. Timing in this example starts after model construction. `peak_mib()` returns `None` when `/proc/self/status` is unavailable.
3. The `delta_bits()` example measures the base. To compare other settings, pass the desired `cache` and `cls` flags, fit the required extensions first, and benchmark each batch in a fresh process. Use the [included per-rule data](assets/perturbation_48.csv) to recalculate Section 4.2.
