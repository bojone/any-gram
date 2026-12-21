[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · **Comparison** · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](distinction.md)

# Comparing language model engines

## 1. Choosing an engine

| Task | Tool | When to use it |
| :--- | :--- | :--- |
| Compare tokenizers, vocabularies, or context lengths | **any-gram** | Fit once and compare smoothed probabilities and BPB across orders. |
| Serve a fixed-order model | **KenLM** | Use `probing` for lookup latency or `trie-q8` to reduce storage. |
| Retrieve text, count matches, or check contamination | **infini-gram** | Search a large corpus for exact matches or interpolate with a neural model. |

Both any-gram and KenLM assign probability to unseen combinations. The raw counts in infini-gram support corpus search and match counting. A single zero-probability prediction makes the total negative log-likelihood infinite, so the quantitative comparison covers the two smoothed engines.

## 2. Evaluation protocol

We compare **any-gram 0.2.0** with **KenLM 0.3.0** on the [public mixtures](benchmarks_en.md#1-setup--metrics) with BytePiece 0.9.3 L2R tokenizers. For two vocabularies per scale, we checked the token IDs and document lengths in both training and evaluation. Each document starts a new context. Neither engine charges for an end-of-sentence token.

- **any-gram**: Fit and save one `ANYGRAM2` file per tokenizer. The default comparison uses `cls=False, cache=False, loo=-1`. All query orders and feature settings share that file.
- **KenLM**: Reuse models built with `lmplz --discount_fallback` on the same training streams. Orders 3 and 6 were trained separately, each exported by `build_binary` as a `probing` hash table and a `trie-q8` quantized trie. We re-scored the binaries and measured file sizes and throughput.

**BPB uses the full held-out sets; throughput uses fixed slices.** Take whole documents from the start of each domain until the original text reaches 8 MB. Across the three domains, the timed slices contain 24,062,370, 24,044,079 and 24,003,290 bytes for the 96 MB, 300 MB and 900 MB scales, respectively.

## 3. Prediction quality and file size

Lower mixed BPB is better. At order 6, KenLM `probing` has a small advantage in all six cases: any-gram scores 0.005%–0.111% higher. Switching the same any-gram index to unbounded context brings its BPB 0.26%–1.31% below KenLM-6 `probing`.

| Training · vocab | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 3 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.8051 | 1.7238 | **1.7110** |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.8724 | 1.6612 | **1.6383** |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.9754 | 1.9039 | **1.8946** |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.9972 | 1.8541 | **1.8407** |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9719 | 1.9296 | **1.9238** |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.9507 | 1.8523 | **1.8443** |

![900 MB, 100k: BPB, file size and throughput on 1 and 32 threads](assets/engine_comparison.svg)

At 900 MB with a 100k vocabulary, KenLM-6 stores 11.689 GB in probing format or 2.362 GB in trie-q8 format. The any-gram file is 2.887 GB. The last three rows of the chart enable classes, caching and both, each at unbounded order.

## 4. Loading and scoring throughput

Both engines score the same in-memory documents on the same set of 32 physical cores. After one warm-up pass, we take the median of three runs. Timing covers scoring and summation, excluding process startup, input reads, vocabulary ID mapping and model loading. MB/s counts actual UTF-8 bytes in the slice and M tok/s counts actual tokens.

The table compares 32-thread throughput in MB/s at order 6 and adds unbounded scoring on the same any-gram file. KenLM `probing` is fastest in five of the six cases.

| Training · vocab | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: |
| 900 MB · 100k | **361.7** | 151.9 | 298.5 | 322.9 |
| 900 MB · 16k | **255.3** | 90.2 | 202.3 | 177.5 |
| 300 MB · 50k | **450.7** | 191.0 | 355.6 | 283.7 |
| 300 MB · 16k | **302.1** | 96.8 | 258.1 | 239.8 |
| 96 MB · 50k | 388.7 | 243.3 | 389.8 | **510.6** |
| 96 MB · 16k | **454.3** | 190.4 | 286.8 | 309.9 |

### 900 MB · 100k: loading modes and query options

`flat` uses `AnyGram.load(path, unpack=True)` and `mmap` uses the default mapping. The load column measures a single open, including unpacking for `flat`. Several queries reuse this load. Filesystem page caching affects this measurement. A `+` indicates an option added to unbounded any-gram.

| Model | Load (ms) | 1T MB/s | 32T MB/s | 32T M tok/s | Full BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 · probing | 84.0 | 18.17 | 404.7 | 79.48 | 1.8044 |
| KenLM-3 · trie-q8 | 21.9 | 10.89 | 241.1 | 47.35 | 1.8056 |
| KenLM-6 · probing | 349.6 | 14.49 | 361.7 | 71.04 | 1.7237 |
| KenLM-6 · trie-q8 | 65.5 | 5.47 | 151.9 | 29.83 | 1.7244 |
| any-gram · 3 · flat | 1006.0 | 11.10 | 351.5 | 69.03 | 1.8051 |
| any-gram · 6 · flat | 1006.0 | 13.61 | 298.5 | 58.63 | 1.7238 |
| any-gram · ∞ · flat | 1006.0 | 13.31 | 322.9 | 63.41 | 1.7110 |
| ∞ + cls · flat | 1006.0 | 10.05 | 218.2 | 42.84 | 1.6357 |
| ∞ + cache · flat | 1006.0 | 9.77 | 172.5 | 33.88 | 1.3519 |
| ∞ + cls + cache · flat | 1006.0 | 7.61 | 143.7 | 28.23 | 1.3106 |
| ∞ · mmap | 25.9 | 5.27 | 175.8 | 34.52 | 1.7110 |

On this tokenizer, enabling both features lowers unbounded BPB from 1.7110 to 1.3106 and reduces 32-thread throughput from 322.9 to 143.7 MB/s. For repeated scoring, weigh the initial load against cumulative query time. [All 100 measurements](../benchmarks/comparison.csv) include slice sizes, file sizes and median times.

## 5. Reproduction

Start with the models and scores in `RESULTS` from [the benchmark instructions](benchmarks_en.md#5-reproduction). The example assumes Linux and a shared build of KenLM 0.3.0 with `KENLM_MAX_ORDER=6`. Set `KENLM` to its source root. `RAW` should contain `eval_zh.jsonl`, `eval_en.jsonl` and `eval_code.jsonl` in the same order as the token streams, each line with a `text` field.

```bash
export LD_LIBRARY_PATH="$KENLM/build/lib:${LD_LIBRARY_PATH:-}"
g++ -O3 -std=c++17 -DKENLM_MAX_ORDER=6 -I"$KENLM" benchmarks/kenlm_scorer.cpp \
    -L"$KENLM/build/lib" -lkenlm -pthread -o kenlm_scorer
python benchmarks/run_lm_compare.py --suite 900m --model bp_0.9.3_l2r \
    --data-dir DATA --out-dir RESULTS --kenlm-dir WORK --scorer "$PWD/kenlm_scorer" \
    --kenlm-bin "$KENLM/build/bin"
python benchmarks/run_infer_bench.py --suite 900m --model bp_0.9.3_l2r \
    --data-dir DATA --out-dir RESULTS --kenlm-dir WORK --scorer "$PWD/kenlm_scorer" \
    --raw-dir RAW --domain-mb 8 --threads 1 32 --repeats 3 --mapped --features
python benchmarks/build_compare_tables.py RESULTS --out-dir TABLES
```

Omit `--kenlm-bin` to reuse existing KenLM files with the same training data. Set `--domain-mb 0` to time the full held-out set. Omit both `--kenlm-dir` and `--scorer` in the throughput script to time any-gram alone.

## 6. Related tools

- **Fixed-order modeling:** SRILM, IRSTLM, MITLM, and OpenGrm NGram offer a range of training and smoothing tools.
- **Corpus search:** infini-gram mini uses an FM-index and Rusty-DAWG uses a compact suffix automaton. SoftMatcha 2 targets soft pattern matching; Cascade targets GPU-based external suffix-array construction.
- **Compression and teaching:** PPM and CTW are common in lossless compression over small alphabets. `nltk.lm` is useful for exploring smoothing methods in Python.
