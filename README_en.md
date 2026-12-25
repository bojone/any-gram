<div align="center">

<p>
  <img src="docs/assets/banner.svg" alt="any-gram — Statistical language models from order one to infinity" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/any-gram/"><img src="https://img.shields.io/badge/any--gram-0.2.0-6D28D9?style=flat-square&labelColor=334155" alt="any-gram 0.2.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="docs/guide_en.md">Guide</a> ·
  <a href="docs/algorithm_en.md">Algorithm</a> ·
  <a href="docs/perturbation_en.md">Perturbation</a> ·
  <a href="docs/implementation_en.md">Implementation</a> ·
  <a href="docs/benchmarks_en.md">Benchmarks</a> ·
  <a href="docs/distinction_en.md">Comparison</a> ·
  <a href="docs/CHANGELOG_en.md">Changelog</a> ·
  <a href="tests/README_en.md">Tests</a> &nbsp;|&nbsp;
  <a href="README.md">中文</a>
</p>

</div>

**any-gram** is a statistical language modeling library that combines interpolated Kneser–Ney backoff with document-level leave-one-out maximum likelihood estimation (LOO-MLE). A single model per tokenization supports evaluation at any order, with optional word-class modeling and document-prefix caching.

## Quickstart

Requirements: Linux or macOS, Python 3.8+, and NumPy 1.20+. If no prebuilt library is available, the first model construction or load invokes a C++17 compiler (`g++` or `clang++`). Install from the repository root:

```bash
python -m pip install .
```

Input consists of token ID sequences grouped by document. This example uses byte tokens and compares bits per byte (BPB, lower is better) across orders on the same test set.

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
byte_lens = [len(doc) for doc in test]
orders = [1, 2, 3, 6, 'inf']

with AnyGram().fit(train, vocab_size=256) as lm:
    scores = lm.bpb(test, byte_lens, order=orders)
    for n, bpb in zip(orders, scores):
        print(f'BPB-{n}: {bpb:.4f}')
```

```text
BPB-1: 1.9479
BPB-2: 1.2469
BPB-3: 1.0011
BPB-6: 0.9187
BPB-inf: 0.9187
```

`byte_lens` gives the original byte counts before tokenization. See the [user guide](docs/guide_en.md) for input formats, BytePiece integration, and API signatures.

## Core features

- **Any-order queries.** `order=n` uses at most `n-1` preceding tokens. The default `order='inf'` uses all matching suffixes. `bits()` and `bpb()` accept multiple orders in one call.
- **Document-level leave-one-out scoring.** `loo=True` subtracts one exact copy of the document from the training counts if present. `train_bits()` and `train_bpb()` enable this by default.
- **Word-class modeling.** `cls=True` shares statistics among tokens with similar successor distributions. The model supports up to 64 coarse classes and 256 fine classes, with backoff from fine to coarse.
- **Document-prefix cache.** `cache=True` uses token frequencies and local patterns in the observed prefix. The cache updates after each prediction, resets at document boundaries, and works with word classes and leave-one-out scoring.
- **Prediction and generation.** `ntp()` returns the full next-token distribution. `gen()` supports greedy decoding and temperature sampling. `bits(..., token_wise=True)` returns per-token negative log probabilities in bits.
- **Replacement perturbation.** `delta_bits()` and `delta_bpb()` report changes in total bits and BPB for each candidate rule. Negative values indicate savings. The API supports batch estimates, per-rule refits with `exact=True`, and corpus edits with `replace()`. See [Replacement perturbation](docs/perturbation_en.md).
- **Single-file storage.** `save()` stores the index, training corpus, and fitted extensions in an `.agm` file. `AnyGram.load()` opens it through a read-only memory map.

## Algorithm

The base model uses the counting scheme of interpolated Modified Kneser–Ney. The top layer of a finite-order query uses raw counts; backoff layers use distinct left-neighbor counts. The model shares `7 × 4 × 3 = 84` discounts across order groups, row-total bins, and successor count categories. Orders eight and above share discounts but retain separate match statistics.

The base model minimizes the unbounded-order document-level leave-one-out loss over the full corpus plus a quadratic penalty. On large corpora, initialization may use groups of documents selected by content fingerprint before full-corpus optimization. The prefix cache (16 parameters) and word-class model (24 parameters) are fitted independently on demand after the base fit.

The index exploits the duality between suffix trees and suffix automata. It represents substrings by explicit states, position pairs, or single positions according to frequency. Scoring combines consecutive backoff layers into a single affine transformation. See [Algorithm](docs/algorithm_en.md) and [Implementation](docs/implementation_en.md).

## Performance

### Training and storage

Measurements use 16 threads on Linux x86-64. `300M` and `900M` refer to approximate corpus sizes in bytes before tokenization. `fit()` covers the base model alone. The cache and class columns report additional fitting time. Peak memory is the process high-water mark after the base fit, including the input.

| Training corpus | Tokens | `fit()` | Peak | Add cache | Add classes | Base / full file |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `300M` word | 54.17M | 2.47 s | 1.17 GiB | 1.78 s | 5.94 s | 520.4 / 585.6 MiB |
| `byte100M` byte | 100.00M | 8.77 s | 1.87 GiB | 7.89 s | 9.00 s | 812.6 / 812.8 MiB |
| `900M` word | 162.62M | 9.51 s | 2.88 GiB | 6.91 s | 18.26 s | 1.53 / 1.66 GiB |

### Prediction accuracy and perturbation performance

The `300M` word-level model uses a vocabulary of 97,541 tokens. On 10,000 held-out documents, the base model scored 1.7859 BPB at order six and 1.7813 at unbounded order. With both extensions enabled, unbounded BPB fell to **1.3227**.

![Held-out BPB for four configurations at nine query orders on the 300M word-level model](docs/assets/bpb_order_curves.svg)

| Setting | Held-out BPB-inf ↓ | Reduction vs. base | Fast scoring of 94,993 training-corpus splits |
| :--- | ---: | ---: | ---: |
| Base | 1.7813 | — | 7.34 s |
| `cls=True` | 1.6625 | 6.67% | 13.86 s |
| `cache=True` | 1.3901 | 21.96% | 14.23 s |
| `cache=True, cls=True` | **1.3227** | **25.74%** | 20.87 s |

On the `byte100M` byte-level benchmark, word classes alone reduced held-out BPB from 1.8438 to 1.8431. See [Benchmarks](docs/benchmarks_en.md) and [Engine comparison](docs/distinction_en.md) for results by domain, experimental conditions, and comparisons on matched corpora.

## Citation

```bibtex
@misc{anygram2026,
  title={{any-gram}: Any-Order LOO-MLE Language Models up to Infinity},
  author={Jianlin Su},
  year={2026},
  howpublished={\url{https://github.com/bojone/any-gram}},
}
```

## License

[Apache License 2.0](LICENSE)
