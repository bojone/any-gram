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

**any-gram** is a statistical language modeling library. A single call to `fit()` builds a shared index for all orders, from unigrams to unbounded context. The numeric `loo` threshold controls document-level leave-one-out scoring. To compare tokenizations, you can evaluate splits, merges, boundary shifts, and new tokens in one batch. See the [sequence replacement example](docs/guide_en.md#4-sequence-replacement-and-corpus-editing).

## Quickstart

Requirements: Linux or macOS, Python 3.8+, and NumPy 1.20+. The first model construction or load compiles the native core with a C++17 compiler (`g++` or `clang++`). Later calls reuse the shared library cached for the same platform and source code.

Install or upgrade from PyPI:

```bash
pip install -U any-gram
```

Input consists of token ID sequences grouped by document. This example uses byte tokens and compares bits per byte (BPB, lower is better) across orders on the same test set.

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

`byte_lens` gives the original byte counts before tokenization. See the [user guide](docs/guide_en.md) for input formats, BytePiece integration, and API signatures.

## Core features

- **Any-order queries.** With `order=n`, the base model uses at most `n-1` preceding tokens. The default `order='inf'` uses all matching suffixes. `bits()` and `bpb()` accept multiple orders in one call.
- **Leave-one-out and overlap filtering.** External scoring defaults to `loo=-1`; negative values use the full training corpus. Training scores and replacement deltas default to `loo=1`, excluding one copy of each document in turn. For external queries a threshold in `[0, 1]` excludes at most one matching training document per query. Use `1` for whole documents and fully covered excerpts, or a lower threshold for partial overlap. See the [guide](docs/guide_en.md#22-document-level-leave-one-out-scoring).
- **Document-prefix cache.** `cache=True` uses token frequencies in the observed document prefix at every order. Higher-order queries also use matching suffixes within the document, up to `n-1` tokens at order `n` and at all matching depths for `'inf'`. The cache updates after each prediction, resets at document boundaries, and works with leave-one-out scoring.
- **Prediction and generation.** `ntp()` returns the full next-token distribution. `gen()` supports greedy decoding and temperature sampling. `bits(..., token_wise=True)` returns per-token negative log probabilities in bits.
- **General sequence replacement.** `delta_bits()` and `delta_bpb()` evaluate each `p → q` rule independently on the same training corpus. Negative values indicate savings. Growing and pruning a vocabulary follow the same steps: estimate a batch, check individual candidates with `exact=True`, and apply the selected rule with `replace()`. See [Replacement perturbation](docs/perturbation_en.md).
- **Single-file storage.** `save(path)` writes the training corpus, index, and available gate parameters to an `.agm` file. `AnyGram.load()` opens it via a read-only memory map. `save(path, cache=False)` omits the cache parameters, which the loaded model can rebuild from the stored corpus on demand.

## Algorithm

The **hierarchical gated model** uses interpolated Modified Kneser–Ney counts and two sets of parameters to weight the contributions of different statistics:

- **Base discounts (84).** Finite-order top layers use raw counts; backoff layers count distinct left neighbors. The `7 × 4 × 3` discount bins depend on order, row total, and successor count. Orders eight and above share discounts but retain separate match statistics.
- **Document-prefix cache (324).** Higher-order queries use 313 gates to combine within-document token frequencies and suffix matches. Another 11 gates adjust unigram predictions using within-document frequencies.

**One-pass stationary calibration** uses document-level leave-one-out log-likelihoods with centered Beta priors ($`\kappa=2`$). After building the suffix index, `fit()` gathers statistics for two objectives in a single corpus pass. The unbounded-order objective jointly calibrates 84 base and 313 higher-order cache gates. The unigram objective calibrates the other 11 gates independently. Starting at the prior modes, each group takes one projected fixed-point step derived from its stationarity equations. At query time, `order` selects the order and `cache` controls document-prefix caching.

**Initial gates** are meta-learned across corpora to minimize held-out cost after one calibration step. The source stores 408 unsigned 16-bit values. See [Reproducing the built-in table](tools/README_en.md#reproducing-the-built-in-table) for the public dataset shards, recipe and verification, and [Learning a new table](tools/README_en.md#learning-a-new-table) for model extensions.

The index exploits the duality between suffix trees and suffix automata, representing substrings by explicit states, position pairs, or single positions according to frequency, with compact fixed-width edge packing and field-range-based index widening. Scoring composes consecutive backoff layers into a single affine transformation. See [Algorithm](docs/algorithm_en.md) and [Implementation](docs/implementation_en.md).

## Performance

All three training sets use the same BytePiece vocabulary (29,814 tokens) and the same 24 MB held-out set. `fit()` builds the index and calibrates all 408 gates with 16 threads. The two BPB columns in each row come from the same model queried with `order='inf', loo=-1`. Full files include cache parameters. File sizes are in decimal MB.

| Training size | Training tokens | `fit()` | Full file | Base BPB | BPB with prefix cache |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 31,118,957 | 1.75 s | 312.92 MB | 1.84874 | 1.37890 |
| 300 MB | 95,054,347 | 5.98 s | 940.49 MB | 1.66455 | 1.27664 |
| 900 MB | 289,712,857 | 19.49 s | 2,892.13 MB | 1.47333 | 1.16594 |

[Evaluation and benchmarks](docs/benchmarks_en.md) · [Engine comparison](docs/distinction_en.md)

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
