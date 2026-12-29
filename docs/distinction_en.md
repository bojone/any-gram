[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · **Comparison** · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](distinction.md)

# Comparing language model engines

This page compares how infini-gram, KenLM and any-gram use corpus statistics for different tasks. Sections 2 and 3 illustrate counting, backoff and within-document adaptation with a trigram absent from training. Section 4 compares held-out prediction costs and model sizes for KenLM and any-gram on six combinations of mixed Chinese, English and code data and vocabularies.

[1. Use cases](#1-choosing-an-engine) · [2. Counts](#2-three-ways-to-count-the-same-context) · [3. Worked example](#3-checking-per-token-costs) · [4. Results](#4-matched-corpus-results) · [Measurements CSV](assets/engine_comparison.csv)

## 1. Choosing an engine

| Task | Starting point | Trade-offs |
| :--- | :--- | :--- |
| Find the frequency, positions, and source documents of a passage | The [infini-gram](https://infini-gram.io/) suffix array index | Retain match positions and estimate empirical probabilities from the longest matching suffix. Check for zero probabilities when using this distribution alone for log loss. |
| Reuse a fixed-order model to score many candidate extensions in a decoder | [KenLM](https://github.com/kpu/kenlm) incremental scoring | Choose the maximum order at training time. Convert one ARPA model to a `probing` hash table or a compressed `trie` according to memory budget and measured latency. |
| Compare query orders, within-document adaptation, or tokenizations | [any-gram](guide_en.md) `bpb()`, `train_bpb()`, and `delta_bits()` | Fit once per tokenization. One index serves any query order, document-level leave-one-out scoring, and optional prefix caching. Screen replacement rules before refitting to validate candidate vocabularies. |

## 2. Three ways to count the same context

The five training documents are `ABX`, `ABX`, `ABX`, `CBY`, and `DBY`. Each letter is a token. Count duplicate documents separately and keep matches within document boundaries. In the test document `ABYABY`, the last two tokens before positions 3 and 6 are both `AB`.

The table shows counts before discounting and interpolation. Raw counts measure occurrences. Continuation counts measure distinct left neighbors, treating the start of a document as one possible neighbor. The document prefix contains only tokens read before prediction.

| Source | Context | X | Y | Basis for the counts |
| :--- | :---: | ---: | ---: | :--- |
| Raw training counts | `AB` | 3 | 0 | Three copies of `ABX` and no `ABY`. |
| Raw training counts | `B` | 3 | 2 | `BX` occurs three times and `BY` twice. |
| Distinct left neighbors in training | `B` | 1 | 2 | Only `A` precedes `BX`; both `C` and `D` precede `BY`. |
| Distinct left neighbors in training | `AB` | 1 | 0 | All three copies of `ABX` start a document and share one left neighbor. |
| Document prefix `AB` | `AB` | 0 | 0 | The first `Y` has yet to be read. |
| Document prefix `ABYAB` | `AB` | 0 | 1 | The first `ABY` is now complete. |

**Exact matches.** At both positions, `AB` is the longest matching suffix with a successor in training. The unsmoothed infini-gram relative frequency for `Y` is `0/3`. This answers the retrieval question of whether `ABY` occurred. For log loss, that single zero probability makes the total infinite. One option is to interpolate with a smoothed distribution.

**Fixed order three.** A trigram Modified Kneser–Ney model trained with KenLM's `lmplz` and an any-gram base query at `order=3` use raw counts for the top layer `AB` and distinct left-neighbor counts when backing off to `B`. Even though `ABY` never occurred, `BY` supplies positive probability. Discount estimation and handling of document starts differ between the engines, so the resulting probabilities can differ.

**Changing the order.** Query the same any-gram index at `order=2` and `B` becomes the top layer: its counts change from `(1, 2)` to `(3, 2)`. With `order='inf'`, `AB` also uses distinct left neighbors, changing its counts from `(3, 0)` to `(1, 0)`. When comparing orders, check which rows use raw counts. See [Algorithm](algorithm_en.md).

**Enabling the cache.** The trigram base sees `AB` at both positions. With `cache=True`, the model also uses token frequencies and suffix matches in the document prefix. The second prediction can use the first occurrence of `ABY`. Splitting `ABYABY` into two documents `ABY` starts each with an empty cache. The cache uses suffixes up to `order - 1` tokens long at finite orders and all matching suffixes with observed successors at unbounded order. Unigrams use only within-document token frequencies for caching.

## 3. Checking per-token costs

### 3.1 any-gram: compare predictions across document boundaries

Run the following examples in sequence in the same empty directory. Token IDs are ASCII byte values. `bits(..., token_wise=True)` returns per-token costs grouped by document. The code also prepares KenLM input with one document per line and spaces separating decimal IDs.

```python
from pathlib import Path
from math import isclose
from any_gram import AnyGram

train = [b'ABX'] * 3 + [b'CBY', b'DBY']
rows = [' '.join(map(str, d)) for d in train]
Path('train.txt').write_text('\n'.join(rows) + '\n', encoding='ascii')

doc = list(b'ABYABY')
with AnyGram().fit([list(d) for d in train], vocab_size=256) as lm:
    for cache in (False, True):
        opts = dict(order=3, cache=cache, token_wise=True)
        costs, = lm.bits([doc], **opts)
        first, second = lm.bits([doc[:3], doc[3:]], **opts)
        assert isclose(costs[2], first[2]) and isclose(first[2], second[2])
        if not cache:
            assert isclose(costs[2], costs[5])
        print('cache:', cache, 'Y bits:', costs[2], costs[5], 'BPB:', costs.sum() / len(doc))
    print(lm.bpb([doc], len(doc), order=[2, 3, 'inf']))
```

The two occurrences of `Y` are at indices `2` and `5`. The trigram base uses `AB` at both positions and assigns each `Y` a cost of `3.649678` bits. With caching, the first `Y` costs `3.655768` bits. By the second occurrence the prefix already contains `ABY`, and the cost falls to `1.069636` bits. BPB for the whole document falls from `2.319747` to `1.869367`. The last line reports base BPB at orders two, three and infinity.

### 3.2 KenLM: recover a backoff probability from the ARPA file

Use `lmplz` from [KenLM 0.3.0](https://pypi.org/project/kenlm/0.3.0/) to train an unpruned trigram model. Some count bins have too few examples in this small corpus, so `--discount_fallback` allows fallback discounts.

```bash
lmplz -o 3 -S 128M -T ./ --discount_fallback --text train.txt --arpa model.arpa
```

The IDs of `A`, `B`, and `Y` are `65`, `66`, and `89`. The trigram `65 66 89` is absent from the ARPA file. Multiply the backoff weight for `65 66` by the conditional probability for `66 89`. The file stores base-10 logarithms, so add the two values:

```python
from math import log10
from pathlib import Path

rows = [line.split('\t') for line in Path('model.arpa').read_text().splitlines()]
entries = {r[1]: r for r in rows if len(r) >= 2}
assert '65 66 89' not in entries
logp = float(entries['65 66'][2]) + float(entries['66 89'][0])
print(f'P(Y | AB) = {10**logp:.6f}, bits = {-logp / log10(2):.6f}')
```

Here the two values are `-0.30103` and `-0.40939963`, giving `P(Y | AB) = 0.194792` at a cost of `2.359996` bits for each `Y`. Compare this with the trigram base's `Y bits` above.

## 4. Matched-corpus results

Across the six mixed held-out sets, the order-six any-gram base scored **0.13% to 0.42%** lower BPB than KenLM-6 `probing`. Switching the same any-gram model from order six to unbounded order reduced base BPB by another 0.19% to 1.37%. Enabling the document-prefix cache at unbounded order reduced BPB by a further 21.61% to 27.72%.

### 4.1 Held-out BPB

Compare the five BPB values within each row: training and held-out sets, vocabulary and document boundaries are fixed. The first two scores come from KenLM-6 and the next three from any-gram 0.2.0. `k` denotes thousands of vocabulary entries and `∞` denotes `order='inf'`. The last column gives the relative reduction from enabling the cache at unbounded order, computed before rounding.

| Training · vocab | probing | trie-q8 | Base 6 | Base ∞ | ∞ + cache | Cache reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.7165 | 1.7083 | 1.3319 | 22.03% |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.6556 | 1.6329 | 1.2799 | 21.61% |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.8998 | 1.8934 | 1.3685 | 27.72% |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.8496 | 1.8371 | 1.3279 | 27.72% |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9256 | 1.9221 | 1.4517 | 24.47% |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.8478 | 1.8406 | 1.3929 | 24.32% |

Each training scale has its own held-out set. Hold scale fixed to compare vocabularies, and hold both scale and vocabulary fixed to compare engines. Rankings can differ by domain: on Chinese at `300 MB · 50k`, the sixth-order BPB is 2.3010 for KenLM `probing` and 2.3035 for the any-gram base model.

### 4.2 Domain scores and file sizes

![900 MB, 100k: Chinese, English and code BPB and single-file sizes for two KenLM-6 layouts, the any-gram base at order six and infinity, and the unbounded model with caching](assets/engine_comparison.svg)

- **Domain results.** On the `900 MB · 100k` model, caching reduced unbounded-order code BPB from 1.2938 to 0.7515, a 41.92% reduction. The reductions for Chinese and English were 17.23% and 12.97%, respectively.
- **Vocabulary affects storage.** At `900 MB · 100k`, the any-gram model file occupied 1.684 GB, less than the 2.362 GB KenLM `trie-q8` file. Switching to a 16k vocabulary lengthened the training stream from 167 million to 239 million tokens. The model file then occupied 2.397 GB, exceeding the 2.148 GB `trie-q8` file. One GB here is a billion bytes.
- **Persistence and queries.** `save(path)` stores the training corpus, suffix index and all 408 gates. The order-six base, unbounded base and unbounded prefix-cache queries share one file. Document-local statistics reset at each boundary.

### 4.3 Data and recalculation

[Chinese and English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean) contribute roughly equal bytes per domain. At each scale we skipped the first 8 MB reserved per domain, took whole training documents, then took roughly as many bytes from subsequent documents for evaluation and filtered duplicates. After left-to-right encoding with BytePiece 0.9.3, no complete token sequence appeared in both training and evaluation in any of the six runs.

**Comparison with [Benchmarks](benchmarks_en.md).** The CSV here sums the UTF-8 bytes of the original training text in `train_bytes`. Benchmarks applies NFC normalization first. Both counts are 96,151,981 B at 96 MB. At 300 MB and 900 MB the original text has 3 B and 39 B more, respectively. Each scale here has its own held-out set. Benchmarks uses one held-out set and one tokenizer across all three scales.

- **KenLM 0.3.0**: Write decimal IDs one document per line. Train with `lmplz -o 6 --discount_fallback` and export `probing` and quantized `trie` (`-q 8 -b 8 -a 64`) from the same ARPA file. Start each document at `<s>` and convert `BaseFullScore` base-10 log probabilities to bits.
- **any-gram 0.2.0**: Fit once per row and score from an empty prefix with `bits(..., loo=-1)`. Only the final score column uses `cache=True`.
- **Scoring scope**: Both engines charge only source tokens, with no extra prediction of `</s>`. Each experiment has 12 to 54 held-out positions with IDs absent from training (`unseen_positions`). KenLM maps them to `<unk>`; any-gram smooths individual IDs in the declared vocabulary.

The [per-domain CSV](assets/engine_comparison.csv) contains 30 rows. `layout` identifies the KenLM file layout or any-gram query mode. `file_bytes` gives the measured file size. Each group of three any-gram rows uses a single [model file](implementation_en.md#5-model-file-format). The `*_bits` columns give the prediction cost for each domain, and `*_bytes` gives the UTF-8 byte count before tokenization. Run the following code from the project root to recompute aggregate BPB:

```python
import csv
from math import isclose

with open('docs/assets/engine_comparison.csv', encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        domains = ('zh', 'en', 'code')
        bits = sum(float(r[d + '_bits']) for d in domains)
        size = sum(int(r[d + '_bytes']) for d in domains)
        assert size == int(r['eval_bytes'])
        assert isclose(bits / size, float(r['bpb']), rel_tol=1e-12)
        print(r['scale_mb'], r['vocab_size'], r['layout'], r['order'], f'{bits / size:.4f}')
```

[any-gram benchmarks](benchmarks_en.md) · [KenLM query structures](https://aclanthology.org/W11-2123/) · [infini-gram matching and interpolation](https://arxiv.org/abs/2401.17377)
