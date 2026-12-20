<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/banner.svg" alt="any-gram — Any-Order Modified Kneser-Ney Language Models up to Infinity" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/any-gram/"><img src="https://img.shields.io/badge/PyPI-v0.1.3-6D28D9?style=flat-square&labelColor=334155" alt="PyPI v0.1.3"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.10+"/></a>
  <a href="https://github.com/bojone/any-gram/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/any-gram/blob/main/docs/guide_en.md">Guide</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md">Algorithm</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/perturbation_en.md">Perturbation</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/implementation_en.md">Code</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md">Benchmarks</a> &emsp; &emsp;
  <a href="https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md">Comparison</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md">Changelog</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/tests/README_en.md">Tests</a> |
  <a href="https://github.com/bojone/any-gram/blob/main/README.md">中文</a>
</p>

</div>

**any-gram** is a Modified Kneser–Ney (MKN) language model for orders from 1 to infinity. **Fit once per tokenizer** to compare context lengths, word classes and document caching on the same model.

## Quickstart

Install the stable release with `pip install any-gram`. This page covers **0.2.0 in development** on `main`, including `cls` and `cache`. To run all examples, use Python 3.10+, Git and a C++17 compiler:

```bash
python -m pip install --upgrade git+https://github.com/bojone/any-gram.git
```

Pass one sequence of token IDs per document. Here each UTF-8 byte is a token. We score the same text at several orders in bits per byte (BPB; lower is better).

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
sizes = [len(test[0])]
lm = AnyGram()
lm.fit(train, vocab_size=256)

for n in (1, 2, 6, 'inf'):
    bpb = lm.bpb(test, sizes, order=n)
    print(f'BPB-{n}: {bpb:.4f}')
```

With a tokenizer, `byte_lens` still counts bytes in the original text. See the [user guide](https://github.com/bojone/any-gram/blob/main/docs/guide_en.md) for zero-copy BytePiece input, generation, and model storage.

## Key features

- **Query any order.** `AnyGram().fit(docs)` builds one complete index. Select `order=1`, `order=6` or any other finite order at query time, or use the default `order='inf'`.
- **Word class learning.** The model learns up to 64 classes from the sets of tokens that follow each word. Set `cls=True` to share evidence among words in the same class during backoff.
- **Document-level leave-one-out.** `loo=1` subtracts a matching training document during scoring so that memorized text does not artificially lower BPB. Lower the threshold to catch near duplicates.
- **Online document cache.** `cache=True` uses words and phrases already seen in the current document to predict the next token. Counts reset at each document boundary and work alongside leave-one-out scoring.
- **Single-file storage.** `ANYGRAM2` stores the word index and class statistics in one `.agm` file. Load it on demand with `mmap` or use `unpack=True` for higher scoring throughput. See the [migration guide](https://github.com/bojone/any-gram/blob/main/docs/guide_en.md#3-save--load) for older files.

### What do word classes and the cache learn from?

Suppose the training data contains “Beijing's subway” and “Shanghai's subway”. What comes after “Shenzhen's”? If the model groups the three cities together, `cls=True` can draw on both examples when backing off to the possessive marker. `cache=True` draws on the current document, for example if “Shenzhen's subway” appeared earlier in the article.

```python
for cache in (False, True):
    for cls in (False, True):
        bpb = lm.bpb(test, sizes, cache=cache, cls=cls)
        print(f'{cache=}, {cls=}: {bpb:.4f} BPB')
```

The tiny byte example illustrates the API. The [four-way comparison](#word-class-learning-and-document-caching) below measures the two features separately and together. See how [word class learning](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md#8-word-class-learning-cls) and [document caching](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md#7-online-document-cache-cache) work.

## Algorithm

Long phrases often occur just once. With independent Good-Turing discounts at each order, the probability reserved for such phrases can approach zero. **Shrinkage-MKN** shrinks each discount toward a corpus-wide prior and caps it at that prior, so sparse matches remain useful as context grows.

Suffix-tree and suffix-automaton duality lets the model index only repeated states, using space linear in the token count. During scoring, a sequence of backoff steps can be evaluated in one operation. See the [derivation](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md) and [implementation](https://github.com/bojone/any-gram/blob/main/docs/implementation_en.md).

## Performance

### Building and scoring

These measurements use the earlier `ANYGRAM1` word model. On 900 MB of Chinese, English and code tokenized with BytePiece 100k, fitting and saving took **7.2 seconds** and peaked at **6.69 GB** of RAM. On the same index, BPB fell from 1.7238 at order 6 to **1.7110** at unbounded order.

![Build time, model size, and scoring throughput on 900 MB](https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/engine_comparison.svg)

The benchmark used 48 threads for building and 32 for scoring. The infini-gram entry measures index construction only, not a smoothed language model. See the [engine comparison](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md) for differences in memory and disk use.

### Word class learning and document caching

We fitted the new `AnyGram` model once on the same 900 MB training set with BytePiece 100k and evaluated all four settings on the full **900 MB held-out set**. The left panel shows unbounded BPB (lower is better). The bars show the reduction relative to the word model.

![Mixed BPB at unbounded order: 1.7110 for the word model, 1.6357 with classes, 1.3519 with caching and 1.3106 with both](https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/class_cache.svg)

Classes alone reduced mixed BPB by **4.4%**, caching alone by **21.0%**, and the two together by **23.4%**. With caching already enabled, adding classes reduced BPB by a further **3.1%**.

See [benchmarks](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md) for BPB by order and tokenizer, plus memory and timing results on 10 GB and 30 GB corpora.

## Citation

```bibtex
@misc{anygram2026,
  title={{any-gram}: Any-Order Modified Kneser-Ney Language Models up to Infinity},
  author={Jianlin Su},
  year={2026},
  howpublished={\url{https://github.com/bojone/any-gram}},
}
```

## License

[Apache License 2.0](https://github.com/bojone/any-gram/blob/main/LICENSE)
