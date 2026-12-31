<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/banner.svg" alt="any-gram — Statistical language models from order one to infinity" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/any-gram/"><img src="https://img.shields.io/badge/any--gram-0.2.0-6D28D9?style=flat-square&labelColor=334155" alt="any-gram 0.2.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="https://github.com/bojone/any-gram/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/any-gram/blob/main/docs/guide_en.md">Guide</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md">Algorithm</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/perturbation_en.md">Perturbation</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/implementation_en.md">Implementation</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md">Benchmarks</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md">Comparison</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/tools/README_en.md">Tools</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md">Changelog</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/tests/README_en.md">Tests</a> &nbsp;|&nbsp;
  <a href="https://github.com/bojone/any-gram/blob/main/README.md">中文</a>
</p>

</div>

**any-gram** is a statistical language modeling library that predicts the next token and measures prediction cost in bits. Supply token IDs grouped by document and call `fit()` once. The same index supports queries at any order, from unigram to unbounded.

After reading `abcab`, for example, is the next byte more likely to be `c` or `d`? The base model looks up suffixes such as `b`, `ab` and `cab` in the training corpus and counts the bytes that follow them. With the **document-prefix cache** enabled, the model also draws on the earlier `ab → c` in the current document.

## Quickstart

Requires Python 3.8+ and NumPy 1.20+. Prebuilt CPython wheels are available for Linux (x86-64 and ARM64), Windows (x64) and macOS (Intel and Apple Silicon). A matching wheel is ready to use after installation. Building from source requires a C++17 compiler.

Install or upgrade from PyPI:

```bash
pip install -U any-gram
```

**Upgrading from 0.1.3.** See the [API migration table](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md#upgrading-from-013) for changes to existing code. For higher-order models, the [migration tool](https://github.com/bojone/any-gram/blob/main/tools/README_en.md#command-line-usage) recovers the corpus from an `ANYGRAM1` file, refits the model and saves it as `ANYGRAM2`. Unigram-only files store just the counts, so refitting requires the original token sequences.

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

**One position.** Consider the last byte of `abcabc`. In the training corpus, `ab` is followed by `c` once and `d` once, and ends a document once. The unbounded base model assigns about 24.47% to each of `c` and `d`. With the earlier `ab → c` in the cache, the probabilities become 60.87% and 10.95%, respectively. To check the first value, evaluate `lm.ntp(list(b'abcab'), cache=True)[ord('c')]` inside the `with` block.

**The whole document.** If the model assigns probability *p* to the observed byte, the prediction costs −log₂ *p* bits. A probability of 1/2 costs one bit; 1/4 costs two. Sum these costs and divide by the six input bytes to get BPB. Even when tokens span several bytes, `byte_lens` counts bytes before tokenization. This gives different vocabularies a common denominator on the same text.

## Core features

| Question | Interface and conventions |
| :--- | :--- |
| How far back does the model look? | With `order=n`, the base model uses at most the last `n-1` tokens. The default, `order='inf'`, uses all matching suffixes. `bits()` and `bpb()` accept multiple orders in one call. |
| Which training documents count? | `bits()` uses all training documents by default (`loo=-1`). `train_bits()` uses leave-one-document-out scoring by default (`loo=1`). `delta_bits()` always uses it. External queries can exclude at most one document by [exact match or unique-span coverage](https://github.com/bojone/any-gram/blob/main/docs/guide_en.md#22-document-level-leave-one-out-scoring). |
| What can the current document tell us? | `cache=True` uses frequencies in the observed prefix. At orders two and above, it also uses the tokens that followed earlier matches of the current suffixes. The cache updates after each prediction and starts empty in each document. |
| How likely is the next token? | `ntp()` returns the full vocabulary distribution. `gen()` uses it for greedy decoding or temperature sampling. `bits(..., token_wise=True)` returns the cost of each observed token. |
| Would a different segmentation save bits? | `delta_bits()` scores splits, merges and boundary shifts independently. It returns the cost after each edit minus the cost before it. Negative values indicate savings. `delta_bpb()` divides by the original byte count. `exact=False` keeps the original gates at every order. From order two on, batch results may be estimates. Use `exact=True` to recalibrate and check candidates, then [edit the corpus](https://github.com/bojone/any-gram/blob/main/docs/guide_en.md#4-sequence-replacement-and-corpus-editing) with `replace()`. |
| How do I reuse a model? | `save(path)` writes the training corpus, index and all gates to one `.agm` file. `AnyGram.load()` opens a read-only memory map. You can switch the cache on or off at query time. |

## Algorithm

**Hierarchical gated model.** Longer contexts are more specific, while shorter contexts generally have more observations. The base model uses interpolated Modified Kneser–Ney counts. Each layer allocates part of the probability mass to observed successors and leaves the rest to the next shorter context. When enabled, the cache then adjusts the base prediction using the current document prefix.

| Gates | Count | Role |
| :--- | ---: | :--- |
| Base discounts | 84 | The `7 × 4 × 3` bins index order, row total and successor count. Orders eight and above share discounts but keep separate counts. |
| Higher-order cache | 313 | At orders two and above, adjust predictions using frequencies and suffix matches within the document. |
| Unigram cache | 11 | At order one, adjust the global frequency distribution using frequencies within the document. |

**One-pass stationary calibration.** After building the index, `fit()` predicts each document with its own counts removed from the global statistics. One pass collects statistics for two objectives, both with the cache enabled. The unbounded-order objective jointly calibrates the first two groups (84 + 313), while the unigram objective calibrates the third group (11) independently. Both combine leave-one-document-out log likelihood with centered Beta priors (κ = 2). Starting at the prior modes, one projected fixed-point update gives an approximate solution to the stationarity equations.

**Where do the initial values come from?** An offline meta-learning procedure searches across corpora for a shared starting point that minimizes held-out prediction cost after one calibration step. Each initial value also serves as the mode of its prior. The source stores these values as 16-bit integers for reuse on new corpora.

**How can one fit support every order?** The suffix index groups substrings that share the same set of end positions into a single state. The query order determines which counts to use along the suffix chain. At orders two and above, only a layer that reaches the requested finite order uses raw counts. All other context layers count distinct predecessors. Once the top layer lies beyond the longest useful match, increasing the order has no further effect. This is the [unbounded-order limit](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md#13-the-unbounded-order-limit).

[Derivation](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md) · [Index implementation](https://github.com/bojone/any-gram/blob/main/docs/implementation_en.md) · [Replacement perturbations](https://github.com/bojone/any-gram/blob/main/docs/perturbation_en.md) · [Reproducing all 408 initial gate values](https://github.com/bojone/any-gram/blob/main/tools/README_en.md#reproducing-the-built-in-table)

## Performance

**Vary the training size and keep the tokenizer fixed.** All three runs use the same BytePiece vocabulary (29,814 IDs) and 24 MB held-out set. `fit()` builds the index and calibrates the gates on 16 threads. File sizes are the measured lengths of the `.agm` files in decimal MB. The two BPB columns in each row use the same fitted model at `order='inf', loo=-1`, varying only `cache`.

| Training size | Training tokens | `fit()` | Model file | Base BPB ↓ | + Cache BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 31,118,957 | 1.715 s | 312.92 MB | 1.848738 | 1.378904 |
| 300 MB | 95,054,347 | 5.906 s | 940.49 MB | 1.664553 | 1.276641 |
| 900 MB | 289,712,857 | 19.348 s | 2,892.13 MB | 1.473325 | 1.165945 |

In the 900 MB row, enabling the cache reduces BPB from 1.473325 to 1.165945. To compare **different vocabularies**, see the [BytePiece pruning experiment](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks_en.md#21-higher-order-pruning). Each tokenizer encodes the training and held-out sets separately, with the source text and evaluation settings held fixed.

[Benchmarks and methodology](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md) · [Benchmark your corpus](https://github.com/bojone/any-gram/blob/main/benchmarks/README_en.md) · [10 GB and 30 GB stress tests](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md#22-large-corpora-and-index-widths) · [Engine comparison](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md)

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

[Apache License 2.0](https://github.com/bojone/any-gram/blob/main/LICENSE)
