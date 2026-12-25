[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · **Comparison** · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](distinction.md)

# Comparing language model engines

infini-gram, KenLM, and any-gram use corpus statistics but differ in retrieval capabilities, supported query orders, and smoothing. This page outlines their use cases and compares prediction loss, model size, scoring throughput, and load time for any-gram and KenLM using the same corpora, tokenization, and scoring units.

[1. Use cases](#1-engine-capabilities-and-use-cases) · [2. Protocol](#2-experimental-design) · [3. Scores and sizes](#3-prediction-loss-and-model-size) · [4. Speed and loading](#4-scoring-throughput-and-load-time) · [5. Data and example](#5-experimental-data-and-reproducible-examples) · [CSV](assets/engine_comparison.csv)

## 1. Engine capabilities and use cases

| Task | Representative engine | Relevant metrics and features |
| :--- | :--- | :--- |
| Counts and positions of text fragments | [infini-gram](https://infini-gram.io/) | Exact matches, document locations, and corpus size supported by the index. |
| Fixed-order language model scoring, including ranking decoder candidates | [KenLM](https://github.com/kpu/kenlm) | Query speed of the `probing` hash table and file size of the `trie-q8` quantized trie at a given order. |
| Evaluation of tokenizations, query orders, prefix caching, and word classes | [any-gram](guide_en.md) | Bits per byte (BPB) on the same source text. All orders share one base model per tokenization. Extensions are fitted on demand. `delta_bits()` screens candidate vocabulary changes. |

### Exact matches and smoothed probabilities

Suppose “every evening I read” is followed only by “books” in the training corpus, while “read” precedes both “books” and “newspapers”.

- **Retrieval.** The exact count of “every evening I read newspapers” is zero. This count is directly applicable to corpus overlap checks.
- **Prediction.** The relative frequency of “newspapers” after “every evening I read” is zero. A smoothed model can still assign positive probability to “newspapers” using counts for the shorter context “read”.

infini-gram can return an empirical distribution from the longest matching suffix and can be interpolated with another model. With an unsmoothed distribution alone, a single zero probability for an observed token makes theoretical log loss infinite. The BPB, file size, and timing experiments below compare two smoothed models: any-gram and KenLM.

## 2. Experimental design

### 2.1 Corpora and tokenization

Each training size uses two left-to-right (L2R) BytePiece 0.9.3 vocabularies on mixed Chinese, English, and code data. Here `k` means a thousand vocabulary entries. Each row is one experiment. Within a row both engines use the same tokenization and document boundaries. Changing the vocabulary requires encoding the training and evaluation documents again and fitting both models.

| Training · vocab | Train docs | Train tokens | Eval tokens | Unseen positions | Timed tokens |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 439,889 | 166,655,405 | 177,712,944 | 12 | 4,713,690 |
| 900 MB · 16k | 439,889 | 238,989,596 | 249,805,020 | 12 | 6,623,767 |
| 300 MB · 50k | 172,439 | 59,438,271 | 66,538,018 | 54 | 5,297,801 |
| 300 MB · 16k | 172,439 | 75,622,521 | 83,572,094 | 54 | 6,646,329 |
| 96 MB · 50k | 47,918 | 19,592,818 | 20,341,641 | 26 | 5,053,194 |
| 96 MB · 16k | 47,918 | 25,195,207 | 25,552,757 | 25 | 6,359,827 |

An **unseen position** contains an ID in the specified vocabulary that did not occur in the training stream. Counts refer to the full evaluation set. For example, `900 MB · 100k` has 99,947 of 100,000 entries represented in training. The remaining IDs account for 12 evaluation positions. any-gram smooths each ID individually; the KenLM scorer maps missing IDs to `<unk>`.

Both `900 MB · 100k` here and `900M` in [Benchmarks](benchmarks_en.md) use roughly 900 MB of training text. Their tokenizations differ: 166,655,405 tokens here versus 162,615,111 there. The experiments here also have their own evaluation sets.

### 2.2 Evaluation sets for prediction loss and throughput

**Prediction cost** uses all evaluation documents. Sum prediction bits for Chinese, English, and code, then divide by the combined UTF-8 byte count. **Throughput** uses a fixed subset: take documents in order from the beginning of each domain until the total first reaches 8,000,000 bytes, keeping the last document in full.

| Training size | Evaluation bytes | Timed bytes | Timed docs |
| :--- | ---: | ---: | ---: |
| 900 MB | 900,037,372 | 24,003,290 | 12,176 |
| 300 MB | 300,021,065 | 24,044,079 | 9,564 |
| 96 MB | 96,012,916 | 24,062,370 | 10,205 |

### 2.3 Scoring configurations by engine

- **any-gram 0.2.0**: Fit and save one base per row. Use `bits(..., loo=False)` at orders three, six, and infinity. For `900 MB · 100k`, also save a file containing both extensions to time the three extended configurations. Each document starts with an empty prefix.
- **KenLM 0.3.0**: Train a fixed-order model with `lmplz --discount_fallback`. Measure order six in every row and order three for `900 MB · 100k`. For each order export both `probing` and `trie-q8` binaries from one ARPA file. The latter uses 8-bit quantization for probabilities and backoff weights, plus an offset array for pointer compression (`-q 8 -b 8 -a 64`). Start each document in the `<s>` state.

Both scores cover only actual document tokens, without a charge for `</s>`. Multiply KenLM's base-10 log probability by $`-1/\log_{10}2`$ to obtain a cost in bits.

## 3. Prediction loss and model size

### 3.1 BPB on the complete evaluation sets

The order-six results use the same context length limit. For any-gram, the same index also supports unbounded-order evaluation (`∞`, `order='inf'`). Lower BPB is better.

| Training · vocab | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 3 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.8027 | 1.7166 | **1.7061** |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.8692 | 1.6560 | **1.6305** |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.9715 | 1.8988 | **1.8909** |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.9923 | 1.8490 | **1.8345** |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9685 | 1.9252 | **1.9206** |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.9458 | 1.8482 | **1.8388** |

Across the six mixed evaluations, any-gram scored 0.11% to 0.41% lower BPB than KenLM-6 `probing` at order six and 0.42% to 1.78% lower at unbounded order. The ranking can differ by domain. For `96 MB · 16k`, the order-six scores were 1.8482 and 1.8503 BPB on the mixed set, but 1.9050 and 1.9022 on Chinese.

Changing tokenization also matters. For `900 MB`, the unbounded any-gram base scores 1.6305 BPB with 16k entries and 1.7061 with 100k. The corresponding training streams contain about 239 million and 167 million tokens. To weigh the cost of longer sequences, compare the file sizes below and throughput in Section 4.

### 3.2 Model file sizes

A GB here is $`10^9`$ bytes. Each number covers one model file ready for scoring. The any-gram file stores the recoverable training stream, document boundaries, and an index shared across orders. Each KenLM file serves a fixed order-six model. The last two columns divide the base file size by the corresponding KenLM size.

| Training · vocab | KenLM-6 probing | KenLM-6 trie-q8 | any-gram (base `.agm`) | vs. trie-q8 | vs. probing |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 11.689 | 2.362 | **1.684** | 0.71× | 0.14× |
| 900 MB · 16k | 11.716 | **2.148** | 2.397 | 1.12× | 0.20× |
| 300 MB · 50k | 4.099 | 0.805 | **0.593** | 0.74× | 0.14× |
| 300 MB · 16k | 4.157 | 0.765 | **0.756** | 0.99× | 0.18× |
| 96 MB · 50k | 1.539 | 0.304 | **0.197** | 0.65× | 0.13× |
| 96 MB · 16k | 1.612 | 0.298 | **0.254** | 0.85× | 0.16× |

The any-gram base is smaller than `trie-q8` in five of six rows. The exception is `900 MB · 16k`: 2.397 GB for the base versus 2.148 GB for `trie-q8`. At the same text size, the 100k vocabulary gives a 1.684 GB base. Storage depends on the lengths of the token streams, repeated states, and edges; see [the byte accounting](implementation_en.md#7-measured-memory-use-and-file-sizes).

## 4. Scoring throughput and load time

### 4.1 Timing scope and aggregation

Both programs run on Linux x86-64 within the same set of 32 physical cores (`26-41,73-88`). Documents are in memory and the model is open. For each setting, warm up once, time three consecutive passes, and take the median. Divide timed UTF-8 bytes by elapsed seconds and one million to get `MB/s`; substitute actual token count for `M tok/s`.

- **any-gram** times one `bits((flat, lengths), ...)` call, including the Python call, input checks, and native scoring. The thread pool can be reused.
- **KenLM** maps decimal ID strings to internal vocabulary indices before timing. A C++ scorer calls `BaseFullScore` per token and sums costs by document. In multithreaded runs it creates and joins workers on each pass, dynamically assigning batches of eight documents.

These rates cover whole-document scoring through those interfaces. See [Benchmarks, Section 6](benchmarks_en.md#6-single-thread-prediction-and-generation) for next-token prediction and generation.

### 4.2 Scoring throughput on 32 threads (MB/s)

| Training · vocab | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: |
| 900 MB · 100k | **428.6** | 221.9 | 352.6 | 368.2 |
| 900 MB · 16k | 217.6 | 119.1 | **224.7** | 219.0 |
| 300 MB · 50k | **546.6** | 210.5 | 462.7 | 475.2 |
| 300 MB · 16k | 284.9 | 144.4 | 305.2 | **308.6** |
| 96 MB · 50k | **799.6** | 332.9 | 685.4 | 696.3 |
| 96 MB · 16k | **550.2** | 215.4 | 459.4 | 451.6 |

`probing` has the highest throughput for the three 50k and 100k rows. At 16k, `probing` leads on 96 MB and any-gram leads on 300 MB and 900 MB. For example, the three times for order-six `probing` on `900 MB · 100k` are 71.1, 56.0, and 44.7 ms. The middle value, 56.0 ms, gives 428.6 MB/s. Inspect [the three timings](assets/engine_comparison.csv) when interpreting close results.

### 4.3 Loading modes and initialization time

With 32 threads, any-gram opens the file once, then reports the median of three more opens. The default uses read-only `mmap` for large arrays, checks structure, and rebuilds derived tables. `verify=True` also scans the file for verification. Each KenLM column records one `LoadVirtual` call in the 32-thread scoring process. The default `POPULATE_OR_READ` requests that Linux populate page tables at mapping time where `MAP_POPULATE` is available.

The unit below is milliseconds. The work done on open and the repetition counts differ. For a short job, time from opening the file to completing the first batch, including the cost of touching mapped pages for the first time.

| Training · vocab | KenLM-6 probing | KenLM-6 trie-q8 | Base, default | Base, `verify=True` |
| :--- | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 331.1 | 61.7 | 13.8 | 76.7 |
| 900 MB · 16k | 329.3 | 58.8 | 21.7 | 122.6 |
| 300 MB · 50k | 126.0 | 21.0 | 5.6 | 32.6 |
| 300 MB · 16k | 133.1 | 23.4 | 7.9 | 41.6 |
| 96 MB · 50k | 47.7 | 8.7 | 2.1 | 8.2 |
| 96 MB · 16k | 53.5 | 10.6 | 3.0 | 11.5 |

### 4.4 Configuration comparison on 900 MB with a 100k vocabulary

This experiment also covers two order-three KenLM layouts and the any-gram extensions. Each column is scaled to its own maximum. The last three rows use the same full model file, with labels indicating the features enabled at query time.

![900 MB, 100k: BPB, file size, load latency, and 1-thread / 32-thread throughput](assets/engine_comparison.svg)

`1T` and `32T` denote scoring threads. The load column follows Section 4.3, with total time for `verify=True` in parentheses.

| Model | Size (GB) | Load (ms) | 1T MB/s | 32T MB/s | 32T M tok/s | Full BPB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 · probing | 2.410 | 78.0 | 27.17 | 692.5 | 136.00 | 1.8044 |
| KenLM-3 · trie-q8 | 0.451 | 19.3 | 12.50 | 343.4 | 67.44 | 1.8056 |
| KenLM-6 · probing | 11.689 | 331.1 | 19.52 | 428.6 | 84.17 | 1.7237 |
| KenLM-6 · trie-q8 | 2.362 | 61.7 | 7.45 | 221.9 | 43.57 | 1.7244 |
| any-gram · 3 | 1.684 | 13.8 (76.7) | 11.56 | 350.1 | 68.75 | 1.8027 |
| any-gram · 6 | 1.684 | 13.8 (76.7) | 10.60 | 352.6 | 69.25 | 1.7166 |
| any-gram · ∞ | 1.684 | 13.8 (76.7) | 10.28 | 368.2 | 72.30 | 1.7061 |
| ∞ + `cls` | 1.818 | 255.0 (313.6) | 7.67 | 252.2 | 49.53 | 1.6232 |
| ∞ + `cache` | 1.818 | 255.0 (313.6) | 8.18 | 265.1 | 52.06 | 1.3368 |
| ∞ + `cls` + `cache` | 1.818 | 255.0 (313.6) | 6.04 | 199.0 | 39.08 | **1.2901** |

The measurements illustrate the following trade-offs between file size, prediction loss, and throughput:

- **File budget.** With a 2 GB limit, KenLM-3 `trie-q8` at 0.451 GB and the any-gram base and full files at 1.684 and 1.818 GB all fit. Order-six `probing` uses 11.689 GB and scores at 428.6 MB/s on 32 threads.
- **Prediction cost.** Switching the same any-gram base from order six to unbounded order takes BPB from 1.7166 to 1.7061. Adding both extensions lowers it to 1.2901, a 24.38% reduction from the unbounded base. Throughput on 32 threads drops from 368.2 to 199.0 MB/s.
- **What to save.** The full file adds 134,472,512 bytes to the base, mostly for class tables. If only the prefix cache is needed, use `lm.save(path, cache=True, cls=False)`. Its parameters occupy 128 bytes, plus directory and alignment overhead in the file.

## 5. Experimental data and reproducible examples

### 5.1 Reproducing the throughput figures

The [CSV](assets/engine_comparison.csv) has 70 data rows. Each identifies a corpus, vocabulary, engine, layout, order, feature setting, and thread count. `bpb`, `bpb_zh`, `bpb_en`, and `bpb_code` cover the complete evaluation set. `timed_bpb`, `timed_bytes`, `timed_tokens`, and the three durations refer only to the timed documents. `open_ms` and `verified_ms` appear on 32-thread rows. Queries sharing a file repeat the same load measurement. Blanks indicate an unrecorded or inapplicable field.

Run this Python example from the project root to recalculate the first row in Section 4.2:

```python
import csv
from statistics import median

with open('docs/assets/engine_comparison.csv', encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        if (r['scale'], r['vocab_size'], r['threads']) != ('900m', '100000', '32'):
            continue
        if r['order'] not in ('6', 'inf') or r['layout'] == 'full':
            continue
        seconds = median(float(r[f'time{i}_s']) for i in (1, 2, 3))
        rate = int(r['timed_bytes']) / seconds / 1e6
        print(r['engine'], r['layout'], r['order'], f'{rate:.1f} MB/s')
```

The rates are `428.6`, `221.9`, `352.6`, and `368.2` MB/s, in that order. For any-gram at order six, `timed_bytes` is 24,003,290 and the median time is 0.068068 seconds. This row has a full evaluation BPB of 1.7166 and a timed-subset BPB of 1.6614.

### 5.2 Scoring examples with identical inputs

Both engines use bytes as tokens. KenLM treats the decimal representation of each byte ID as a word. The denominator for BPB is the length of the original test text, 27 bytes. The steps below run in sequence in the same empty directory.

**Step 1. Prepare the inputs and measure order-three BPB with any-gram.** Each line represents a document. Spaces in the original text also get an ID (32).

```python
from pathlib import Path
from any_gram import AnyGram

train = [b'read a book', b'read a paper', b'write a book',
         b'read the book', b'write the paper', b'read a book']
test = [b'write a paper', b'read the paper']

for name, docs in [('train', train), ('test', test)]:
    rows = [' '.join(map(str, doc)) for doc in docs]
    Path(name + '.txt').write_text('\n'.join(rows) + '\n', encoding='ascii')

with AnyGram().fit([list(d) for d in train], vocab_size=256) as lm:
    bpb = lm.bpb([list(d) for d in test], sum(map(len, test)), order=3)
    print(f'any-gram: {bpb:.6f} BPB')
```

**Step 2. Save this scorer as `score.cpp`.** It reads one document per line from standard input, resets the sentence state, and converts log probabilities to bits. Each ID represents one byte in this example, so each increments `bytes` by one.

```cpp
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include "lm/model.hh"
#include "lm/virtual_interface.hh"

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::unique_ptr<lm::base::Model> m(lm::ngram::LoadVirtual(argv[1]));
    double bits = 0.0;
    size_t bytes = 0;
    std::string line, word;
    while (std::getline(std::cin, line)) {
        std::istringstream row(line);
        lm::ngram::State state, next;
        m->BeginSentenceWrite(&state);
        while (row >> word) {
            auto id = m->BaseVocabulary().Index(word);
            bits -= m->BaseFullScore(&state, id, &next).prob / std::log10(2.0);
            state = next;
            ++bytes;
        }
    }
    if (!bytes) return 1;
    std::cout << std::fixed << std::setprecision(6) << bits / bytes << " BPB\n";
}
```

**Step 3. Build and score two KenLM binaries.** The commands assume Linux. Set `KENLM` to the absolute path of the [KenLM 0.3.0](https://pypi.org/project/kenlm/0.3.0/) source tree with shared libraries, `lmplz`, and `build_binary` already compiled under `build` with `KENLM_MAX_ORDER=6`.

```bash
set -eu
export LD_LIBRARY_PATH="$KENLM/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$KENLM/build/bin/lmplz" -o 3 -S 128M -T ./ --discount_fallback \
    --text train.txt --arpa model.arpa
"$KENLM/build/bin/build_binary" probing model.arpa probing.klm
"$KENLM/build/bin/build_binary" -q 8 -b 8 -a 64 trie model.arpa trie.klm
g++ -O3 -std=c++17 -DKENLM_MAX_ORDER=6 -I"$KENLM" score.cpp \
    -L"$KENLM/build/lib" -lkenlm -pthread -o score
./score probing.klm < test.txt
./score trie.klm < test.txt
```

On this input, Step 1 gives `0.720473 BPB`, and both layouts in Step 3 give `0.929400 BPB`. With so few examples in some count bins, `lmplz` reports fallback discounts. When using a tokenizer such as BytePiece, keep the **original byte count before tokenization** as the denominator. To benchmark scoring speed, move text parsing and ID mapping outside the timed interval as in Section 4.1.

## 6. References

- [KenLM](https://aclanthology.org/W11-2123/): data structures for fixed-order queries. SRILM, IRSTLM, MITLM, and OpenGrm NGram also support fixed-order modeling.
- [infini-gram](https://arxiv.org/abs/2401.17377): estimating next-token probabilities from matches in a large corpus and interpolating with neural language models.
- [NLTK language modeling tutorial](https://www.nltk.org/api/nltk.lm.html): explore counts, backoff, and smoothing in Python. For lossless compression on small alphabets, see also PPM and context tree weighting (CTW).
