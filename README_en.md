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

**any-gram** is a statistical language modeling library for any context order. Fit the base model once on documents represented by token IDs. A single index lets you compare unigrams, bigrams, 6-grams, and unbounded-order predictions, measure how many bits a text costs, or predict a distribution over the next token.

Consider predicting the next token after `abc`. A bigram model sees only `c`; a trigram model sees up to `bc`. **Unbounded order** uses all matching suffixes available in the training corpus. Shorter suffixes still contribute when a long match has little evidence. Choose `order` at query time; the default is `'inf'`.

## Quickstart

Requires Python 3.8+ and NumPy 1.20+. On Linux or macOS, the first model construction or load invokes a C++17 compiler (`g++` or `clang++`) if no prebuilt shared library is available.

Install from the source directory containing `pyproject.toml`:

```bash
python -m pip install .
```

See the [Guide](docs/guide_en.md#1-installation-and-setup) for installation from a package index and a quick environment check.

Train on two short documents and score a third. Each byte is one token, so the vocabulary has 256 entries. Run the three Python blocks in order.

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
byte_lens = [6]

lm = AnyGram().fit(train, vocab_size=256)
orders = [1, 2, 3, 6, 'inf']
for n, value in zip(orders, lm.bpb(test, byte_lens, order=orders)):
    print(f'{str(n):>3}  {value:.4f}')
```

```text
  1  1.9479
  2  1.2469
  3  1.0011
  6  0.9187
inf  0.9187
```

The second column is **bits per byte** (BPB): the total prediction cost of all tokens divided by the original byte count. Lower is better. Here order six and unbounded order agree because the longest training document has only five bytes. No five-byte context has a following token. With a tokenizer, still use the UTF-8 byte lengths of the original texts for `byte_lens`.

### What does one token cost?

`ntp()` returns a distribution over the vocabulary given a prefix. Look up the probability of `c` after `ab` to reproduce the cost of the third byte in the test document:

```python
from math import log2

p = lm.ntp(list(b'ab'))[ord('c')]
costs = lm.bits(test, token_wise=True)[0]
print(f'{p:.4f}  {-log2(p):.4f}  {costs[2]:.4f}')  # 0.2750  1.8624  1.8624
print(f'{costs.sum():.4f}  {lm.bits(test):.4f}')  # 5.5121  5.5121
```

The six positions cost about 5.5121 bits in total. Dividing by six gives the 0.9187 BPB above. To continue this document, call `lm.gen(test[0], max_tokens=64)` for the new tokens.

### What can the current document and similar words tell us?

Suppose the training corpus often mentions “Beijing subway” and “Shanghai subway”. What follows “Shenzhen”?

- **Word-class modeling** (`cls=True`): if these cities have similar successors and end up in the same class, the model can share evidence about what follows them.
- **Document-prefix cache** (`cache=True`): if “Shenzhen subway” occurred earlier in this document, the model can use that occurrence directly. The cache updates after each prediction and resets at document boundaries.

Each extension is fitted separately on demand. Reuse `lm` to compare all four settings:

```python
for cache in (False, True):
    for cls in (False, True):
        value = lm.bpb(test, byte_lens, cache=cache, cls=cls)
        print(f'{cache=}, {cls=}: {value:.4f} BPB')
lm.free()
```

Word classes give identical scores in this tiny example. The word-level experiment below illustrates what they can learn from a richer set of contexts.

## How training works

**How much probability should go to shorter contexts?** The base model uses Kneser–Ney-style interpolated backoff. It subtracts a discount from each observed successor count and assigns the released probability mass to a shorter-context distribution. The model shares `7 × 4 × 3 = 84` discounts across order groups, context frequency bins, and successor count categories. Orders eight and above share one group of discounts while retaining their own match statistics.

**What data determines the discounts?** Hold out the counts of one training document at a time and predict it using the remaining documents. Fitting uses this unbounded-order leave-one-out loss across the corpus, hence leave-one-out maximum likelihood (LOO-MLE). Summing over documents makes the objective independent of document order. On large corpora, the solver can initialize on documents selected by content fingerprint before optimizing on the full corpus. The prefix cache (16 parameters) and word-class model (24 parameters) are fitted separately on top of the fitted base. See [Algorithm](docs/algorithm_en.md) and [Implementation](docs/implementation_en.md).

**What if the tokenization changes?** `delta_bits()` and `delta_bpb()` estimate how each replacement rule changes the training cost in bits and BPB, respectively. Negative values mean savings. Screen candidates in the default mode and recheck the shortlist with `exact=True`. The fast path holds classes fixed; reclustering can reverse the sign of a change. Use `replace()` to apply an edit. See [Replacement perturbation](docs/perturbation_en.md).

## Performance

Measurements below used 16 threads on Linux x86-64. `300M` and `900M` refer to approximate byte counts before tokenization. `fit()` times the base alone; the cache and class columns show **additional** fitting time. Peak memory is the process high-water mark recorded after fitting the base, including the input.

| Training corpus | Tokens | `fit()` | Peak | Add cache | Add classes | Base / full file |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `300M` word | 54.17M | 2.47 s | 1.17 GiB | 1.78 s | 5.94 s | 520.4 / 585.6 MiB |
| `byte100M` byte | 100.00M | 8.77 s | 1.87 GiB | 7.89 s | 9.00 s | 812.6 / 812.8 MiB |
| `900M` word | 162.62M | 9.51 s | 2.88 GiB | 6.91 s | 18.26 s | 1.53 / 1.66 GiB |

On 10,000 held-out documents, increasing the order from six to infinity reduced BPB from 1.7859 to 1.7813 for the `300M` word-level base model (vocabulary size 97,541). Using evidence from earlier in each document gave a larger reduction.

![Held-out BPB for four configurations at nine query orders on the 300M word-level model](docs/assets/bpb_order_curves.svg)

| Setting | Held-out BPB-inf ↓ | Reduction vs. base | Fast scoring of 94,993 training-corpus splits |
| :--- | ---: | ---: | ---: |
| Base | 1.7813 | — | 7.34 s |
| `cls=True` | 1.6625 | 6.67% | 13.86 s |
| `cache=True` | 1.3901 | 21.96% | 14.23 s |
| `cache=True, cls=True` | **1.3227** | **25.74%** | 20.87 s |

On the byte-level `byte100M` benchmark, word classes alone reduced held-out BPB only from 1.8438 to 1.8431. Compare the four settings using your own tokenizer and document boundaries. See [Benchmarks](docs/benchmarks_en.md) and [Comparison with KenLM and infini-gram](docs/distinction_en.md).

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
