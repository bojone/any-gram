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

**any-gram** is a statistical language modeling library for token ID sequences grouped by document. Call `fit()` once to compare unigram, finite-order and unbounded-order predictions on the same index. The library supports document-level leave-one-out scoring, a document-prefix cache, next-token prediction and autoregressive generation.

For tokenizer experiments, use `delta_bits()` to estimate the cost of splits, merges and boundary shifts in one batch. Apply an edit to the training corpus with `replace()`. See the [sequence replacement example](docs/guide_en.md#4-sequence-replacement-and-corpus-editing).

## Quickstart

Requirements: Linux or macOS, Python 3.8+, NumPy 1.20+, and a C++17 compiler (`g++` or `clang++`). The first model construction or load compiles the native code. Later calls reuse the shared library for the same platform and source fingerprint.

Install or upgrade from PyPI:

```bash
pip install -U any-gram
```

This example treats each byte as one token and compares orders on the same test set. Lower bits per byte (BPB) means a lower prediction cost.

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
byte_lens = [len(doc) for doc in test]
orders = [1, 2, 3, 6, 'inf']

with AnyGram().fit(train, vocab_size=256) as lm:
    base = lm.bpb(test, byte_lens, order=orders)
    cached = lm.bpb(test, byte_lens, order=orders, cache=True)
    print('order    base  +cache')
    for n, a, b in zip(orders, base, cached):
        print(f'{n!s:>5}  {a:.4f}  {b:.4f}')
```

```text
order    base  +cache
    1  1.9479  1.9381
    2  1.6540  1.3818
    3  1.4579  1.1775
    6  1.3799  1.1420
  inf  1.3799  1.1420
```

`byte_lens` counts bytes before tokenization. The test set here contains six bytes, so the `base` value on the `inf` row is the total prediction cost divided by six. Using the original byte count lets you compare different vocabularies on the same text. See the [user guide](docs/guide_en.md).

## Core features

- **Any-order queries.** With `order=n`, the base model uses at most `n-1` preceding tokens. The default `order='inf'` uses all matching suffixes. `bits()` and `bpb()` accept multiple orders in one call.
- **Document-level leave-one-out scoring.** `bits()` uses the full corpus by default (`loo=-1`). `train_bits()` and `delta_bits()` exclude one copy of the current document by default (`loo=1`). For external queries, a threshold in `[0, 1]` excludes at most one training document based on an exact match or coverage by unique spans. See the [matching rules](docs/guide_en.md#22-document-level-leave-one-out-scoring).
- **Document-prefix cache.** Set `cache=True` to use frequencies in the current document prefix. Orders two and above also use the successors of matching suffixes. The model updates the cache after each prediction and clears it at document boundaries.
- **Prediction and generation.** `ntp()` returns the full next-token distribution. `gen()` supports greedy decoding and temperature sampling. `bits(..., token_wise=True)` returns per-token negative log probabilities in bits.
- **Sequence replacement.** `delta_bits()` and `delta_bpb()` return the change in total bits and BPB, respectively. Each rule is evaluated independently. Negative deltas indicate savings. Use `exact=True` to verify candidates. See [replacement perturbation](docs/perturbation_en.md).
- **Single-file storage.** `save(path)` writes the training corpus, index and all 408 calibrated gates to one `.agm` file. `AnyGram.load()` opens a read-only memory map for both base and prefix-cache queries.

## Algorithm

The **hierarchical gated model** uses interpolated Modified Kneser–Ney counts. It first computes the base distribution. When the cache is enabled, it then adjusts this distribution using statistics from the current document.

- **Base discounts (84).** The top layer at a finite order uses raw counts. Backoff layers count distinct predecessors. The `7 × 4 × 3` bins group discounts by order, row total and successor count. Orders eight and above share discounts but retain their own counts.
- **Document-prefix cache (324).** Higher-order queries use 313 gates to combine within-document token frequencies and suffix matches. Another 11 gates adjust unigram predictions using within-document frequencies.

**One-pass stationary calibration** uses document-level leave-one-out log likelihood with centered Beta priors ($`\kappa=2`$). After building the index, `fit()` collects statistics for two objectives in a single corpus pass. Both objectives use the prefix cache. The unbounded-order objective jointly calibrates the 397 base and higher-order cache gates. The unigram objective calibrates the other 11 gates independently. Both groups take one projected fixed-point step from their prior modes, generally leaving a nonzero stationarity residual.

**Initial gates** are meta-learned across corpora to minimize held-out cost after one calibration step. The source stores 408 unsigned 16-bit values. See [Reproducing the built-in table](tools/README_en.md#reproducing-the-built-in-table) for the public dataset shards, recipe and verification, and [Learning a new table](tools/README_en.md#learning-a-new-table) for model extensions.

The suffix index groups substrings with the same set of end positions into a single state. Apart from the root, a state is represented by one or two positions, or by an explicit node for three or more occurrences. Scoring can combine consecutive backoff layers into a single affine map. See [Algorithm](docs/algorithm_en.md) and [Implementation](docs/implementation_en.md).

## Performance

All three runs use the same BytePiece vocabulary (29,814 IDs) and 24 MB held-out set. Fitting uses 16 threads. Both BPB columns use the same fitted model at `order='inf', loo=-1`. Model sizes are measured `.agm` file lengths in decimal MB.

| Training size | Training tokens | `fit()` | Model file | Base BPB | BPB with prefix cache |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 31,118,957 | 1.732 s | 312.92 MB | 1.848738 | 1.378904 |
| 300 MB | 95,054,347 | 5.513 s | 940.49 MB | 1.664553 | 1.276641 |
| 900 MB | 289,712,857 | 18.505 s | 2,892.13 MB | 1.473325 | 1.165945 |

[Benchmarks and methodology](docs/benchmarks_en.md) · [10 GB and 30 GB stress tests](docs/benchmarks_en.md#22-large-corpora-and-index-widths) · [Engine comparison](docs/distinction_en.md)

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
