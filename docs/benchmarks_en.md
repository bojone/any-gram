[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · **Benchmarks** · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](benchmarks.md)

# Benchmarks

**any-gram 0.2.0** · All 15 models below were fitted from the tokenized training sets and saved as `ANYGRAM2`. Each vocabulary has one file shared by all orders, class settings and cache settings.

[Build costs](#2-building-and-scoring) · [Tokenizers and orders](#3-tokenizers-and-orders) · [Classes and cache](#word-class-learning-and-document-caching) · [Large corpora](#4-large-corpora) · [Reproduction](#5-reproduction)

## 1. Setup & Metrics

The public corpora mix Chinese Wikipedia, English Wikipedia and permissively licensed GitHub Python code in equal byte proportions. Each training scale has its own equally sized held-out set. SHA-256 hashes of the original UTF-8 documents show no whole-document overlap between training and evaluation.

| Scale | Train docs | Train bytes | Test docs | Test bytes |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB | 47,918 | 96,151,981 | 67,783 | 96,012,916 |
| 300 MB | 172,439 | 300,005,403 | 147,121 | 300,021,065 |
| 900 MB | 439,889 | 900,019,660 | 338,385 | 900,037,372 |

- **BPB** sums the token losses $`-\log_2 P(w_i \mid w_{\lt i})`$ and divides by the original UTF-8 byte count. Lower is better. For the mixture, sum the bits and bytes across domains before dividing.
- **B/Tok** divides original bytes by token count. Higher means a shorter sequence. For fixed segmentation, changing scoring options affects only BPB.
- **Settings**: `m_prior=1e5`, `eps=1e-4`, `loo=-1`. Each document starts with an empty prefix. The cache sees only previously scored tokens in that document. Tables use the word model (`cache=False, cls=False`) unless specified.

## 2. Building and scoring

Linux x86-64, Intel Xeon Platinum 8575C, Python 3.12. Each build ran in a fresh process with 48 threads. Timing starts at `fit` and ends when `save` returns. Peak RSS includes input arrays. GB and MB are decimal. Scoring uses `unpack=True` and 32 threads.

| Corpus | BytePiece | Train tokens | Fit (s) | Save (s) | Total (s) | Peak (GB) | File (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 50k | 19,592,818 | 1.25 | 0.27 | 1.52 | 0.81 | 254.0 |
| 96 MB | 16k | 25,195,207 | 1.14 | 0.22 | 1.36 | 1.08 | 326.3 |
| 300 MB | 50k | 59,438,271 | 3.05 | 0.48 | 3.54 | 2.32 | 771.1 |
| 300 MB | 16k | 75,622,521 | 3.15 | 0.64 | 3.80 | 2.92 | 988.7 |
| 900 MB | 100k | 166,655,405 | 8.76 | 1.76 | 10.52 | 5.80 | 2,887.0 |
| 900 MB | 16k | 238,989,596 | 9.90 | 1.89 | 11.79 | 9.22 | 3,174.3 |
| 900 MB | 8k | 279,739,372 | 10.51 | 2.14 | 12.65 | 10.91 | 3,712.8 |

On the same 900 MB corpus, switching from 100k to 8k increases the training stream from 167 million to 280 million tokens. Start with token count when estimating memory. `cls=False` disables class backoff at query time; every file in the table contains the class index.

[All builds and training stream fingerprints](../benchmarks/build.csv) · [Loading and scoring throughput](distinction_en.md)

## 3. Tokenizers and orders

We reuse fixed token streams to isolate the language model. Tokenizers are BytePiece 0.9.3 L2R, Hugging Face Tokenizers BPE and tiktoken `o200k_base`. Column headings show vocabulary sizes. Bold marks the lowest BPB in each row.

### 900 MB

For the word model, BytePiece 100k leads at orders 1–3, 16k at orders 4–5 and 8k from order 6 onward. The right panel magnifies the differences at longer contexts.

![BPB by order on 900 MB](assets/bpb_order_curves.svg)

| Metric | BytePiece<br>100,000 | BytePiece<br>16,000 | BytePiece<br>8,000 | HF BPE<br>100,000 | tiktoken<br>200,019 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| B/Tok | 5.065 | 3.603 | 3.102 | 4.075 | 3.773 |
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
| B/Tok | 4.509 | 3.590 | 3.781 | 3.742 |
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
| B/Tok | 4.720 | 3.757 | 3.923 | 3.846 |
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

Each row holds the tokenizer and document boundaries fixed and switches only `cls` and `cache` on one model. Values are BPB-inf on the full 900 MB held-out set. Bold marks the minimum in each column.

| BytePiece | Word | `cls` only | `cache` only | `cls` + `cache` |
| :--- | ---: | ---: | ---: | ---: |
| 100k | 1.7110 | 1.6357 | 1.3519 | 1.3106 |
| 16k | 1.6383 | 1.6134 | 1.3037 | **1.2914** |
| 8k | **1.6262** | **1.6108** | **1.3021** | 1.2946 |

**Vocabulary rankings depend on the prediction rule.** Among these three sizes, 8k wins with words alone, classes alone or caching alone. With both enabled, 16k scores 1.2914, slightly below 8k at 1.2946.

![Four BPB-inf settings by domain and overall on the 100k vocabulary](assets/class_cache.svg)

At 100k, classes alone reduce BPB by 4.4% relative to words alone, caching by 21.0%, and both by 23.4%. Adding classes to an already cached model reduces BPB by 2.9% for Chinese, 3.4% for English and 2.7% for code.

### Online document cache

With `cls=False`, each arrow shows `cache=False` → `cache=True`. All 27 combinations of three vocabulary sizes and nine orders improve, with BPB reductions of 15.8%–21.8%.

| Order | BytePiece 100k | BytePiece 16k | BytePiece 8k |
| :--- | ---: | ---: | ---: |
| 1 | 2.6608 → 2.2061 | 3.1117 → 2.5953 | 3.3695 → 2.8363 |
| 2 | 2.0211 → 1.5901 | 2.2503 → 1.7628 | 2.4076 → 1.8840 |
| 3 | 1.8051 → 1.4236 | 1.8724 → 1.4688 | 1.9510 → 1.5264 |
| 4 | 1.7405 → 1.3800 | 1.7303 → 1.3760 | 1.7655 → 1.4067 |
| 5 | 1.7268 → 1.3706 | 1.6778 → 1.3405 | 1.6886 → 1.3557 |
| 6 | 1.7238 → 1.3684 | 1.6612 → 1.3285 | 1.6600 → 1.3355 |
| 8 | 1.7212 → 1.3663 | 1.6527 → 1.3221 | 1.6440 → 1.3235 |
| 12 | 1.7181 → 1.3634 | 1.6481 → 1.3184 | 1.6375 → 1.3184 |
| inf | 1.7110 → 1.3519 | 1.6383 → 1.3037 | 1.6262 → 1.3021 |

The cache can help even at order 1. Class backoff needs a left neighbor, so switching `cls` has no effect at order 1. The [BPB data](../benchmarks/bpb.csv) include each domain, order and mode.

## 4. Large corpora

Both runs fit with 64 threads from memory-mapped token and document length arrays. Fitting includes class induction. Saving is timed separately.

| Training set | Vocab | Train tokens | Fit (s) | Save (s) | Peak (GB) | File (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9.92 GB mixed | 49,895 | 2,064,022,931 | 115.19 | 79.65 | 81.44 | 28.35 |
| 30 GB WuDao | 20,000 | 6,935,053,091 | 444.62 | 65.73 | 267.38 | 110.78 |

### Word classes and cache

Each training set has its own evaluation data. Tokenizers, domains and test distributions differ across corpora; compare options within a row.

| Training set | Order | Word | `cls` only | `cache` only | `cls` + `cache` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 9.92 GB mixed | 1 | 2.8657 | 2.8657 | 2.4135 | 2.4135 |
| 9.92 GB mixed | 3 | 1.4084 | 1.3878 | 1.2046 | 1.1920 |
| 9.92 GB mixed | 6 | 1.1820 | 1.1605 | 1.0287 | 1.0155 |
| 9.92 GB mixed | 12 | 1.1675 | 1.1461 | 1.0162 | 1.0030 |
| 9.92 GB mixed | inf | 1.1535 | 1.1321 | 0.9939 | 0.9808 |
| 30 GB WuDao | 1 | 2.6883 | 2.6883 | 2.4010 | 2.4010 |
| 30 GB WuDao | 3 | 1.7334 | 1.7291 | 1.5704 | 1.5671 |
| 30 GB WuDao | 6 | 1.3572 | 1.3520 | 1.2386 | 1.2346 |
| 30 GB WuDao | 12 | 1.3360 | 1.3308 | 1.2186 | 1.2146 |
| 30 GB WuDao | inf | 1.3165 | 1.3113 | 1.1974 | 1.1934 |

**The 9.92 GB mixture** uses the BytePiece 0.8.2 50k tokenizer. The main test takes about 8 MB per domain just before the training slices, totaling 24,014,456 bytes. Adjacent code and Wikipedia documents may share templates or topics. A supplementary set of English and code from after training totals 32,015,047 bytes. Its BPB-inf scores in column order are **1.1739, 1.1482, 0.9850 and 0.9700**. Neither test set has whole-document overlap with training.

**The 30 GB WuDao run** uses BytePiece 0.9.2 with a 20k vocabulary for a Chinese scaling test. Of the first 60,000 evaluation rows, 1,442 also occurred in training. We checked SHA-256 hashes of both raw and NFC text in file order, discarded training matches and repeated test documents, and retained the first 60,000 distinct documents (204,395,759 bytes). The same 0.2.0 word model scores 1.2786 BPB-inf on the original slice and **1.3165** on the cleaned set.

## 5. Reproduction

Use `any-gram 0.2.0` to reproduce the numbers on this page. Run the commands from the repository root. Put one tokenizer’s arrays under `DATA/SUITE/MODEL/`, for example `DATA/900m/bp_0.9.3_l2r/`:

- `train.npz` contains `vocab_size`, a one-dimensional token ID array `train_flat` and per-document token counts `train_lens`.
- `eval.npz` contains the same `vocab_size` and `eval_zh_flat`, `eval_zh_lens`, `eval_zh_bytes` for Chinese. Replace `zh` with `en` or `code` for the other domains. Each `bytes` field is the original byte count for that domain.
- An optional `extra.npz` evaluates additional documents on the same model. In the CSV, `extra` denotes the supplementary 10 GB evaluation or the original WuDao slice before cleaning.

```bash
pip install -U any-gram
python benchmarks/run_bpb.py --suite 900m --data-dir DATA --out-dir RESULTS \
    --models bp_0.9.3_l2r bp_0.9.3_small_16k bp_0.9.3_ladder_8k \
    --threads 48 --score-threads 32 --features
python benchmarks/build_compare_tables.py RESULTS --out-dir TABLES
```

`--features` measures all four scoring modes at each order. Omit it for words alone. Large training sets can use the `train.bin` and `train.json` layout in [the script](../benchmarks/run_bpb.py). The table builder validates package version, file format, document and byte totals per domain and mixed BPB before exporting [build.csv](../benchmarks/build.csv) and [bpb.csv](../benchmarks/bpb.csv).
