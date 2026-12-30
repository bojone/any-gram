[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · **Comparison** · [Tools](../tools/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](distinction.md)

# Comparing language model engines

In the training corpus, `AB` is always followed by `X`. What probability should a model assign to `Y` after `AB`? Should that probability change after `ABYAB`? Sections 2 and 3 work through both predictions using five short documents. Comparing engines involves four distinct questions:

- **Model definition: how do matches translate into probabilities?** The unsmoothed infini-gram estimate uses the relative frequencies of tokens that follow the longest matching suffix. Interpolated Modified Kneser–Ney (MKN) also draws on distributions for shorter contexts.
- **Counts: how much do three occurrences of the same string contribute?** The raw count is three. The continuation count is the number of distinct left neighbors, so it is one if all three occurrences have the same left neighbor. A document-prefix cache keeps separate counts for the part of the current document already read.
- **Training: how much is subtracted from each observed successor’s count?** KenLM’s `lmplz` estimates discounts from a histogram of n-gram counts at each order. In any-gram, `fit()` excludes each training document from the base model’s counts when predicting that document. It uses these leave-one-document-out predictions for one-pass stationary calibration. All query orders share the resulting tables of base model discounts and cache gates.
- **Implementation: which configurations are measured?** Section 4 compares held-out prediction costs and model file sizes for KenLM 0.3.0 and any-gram 0.2.0, examining file layout, query order, and caching separately.

[1. Use cases](#1-choosing-an-engine) · [2. Counts](#2-three-ways-to-count-the-same-context) · [3. Worked example](#3-checking-per-token-costs) · [4. Results](#4-matched-corpus-results) · [Measurements CSV](assets/engine_comparison.csv)

## 1. Choosing an engine

| Task | Starting point | What to consider |
| :--- | :--- | :--- |
| Find out how often a passage occurs and where | The [infini-gram](https://infini-gram.io/) suffix array index | Trace matches to their source documents. For scoring, bear in mind that the unsmoothed empirical distribution assigns zero probability to unseen successors. |
| Score multiple extensions of a common prefix in a decoder | [KenLM](https://github.com/kpu/kenlm) incremental scoring | Set the maximum order at training time and reuse the prefix state at query time. Convert the same ARPA model to a `probing` hash table or a compressed `trie` based on the memory budget and measured latency. |
| Compare query orders, within-document adaptation, or tokenizations | [any-gram](guide_en.md) `bpb()`, `train_bpb()`, and `delta_bits()` | Fit once per tokenization. Vary the order and toggle the document-prefix cache on one index for held-out or leave-one-document-out scoring. You can also screen replacement rules before refitting to validate candidate vocabularies. |

## 2. Three ways to count the same context

**Conventions.** The training documents are `ABX`, `ABX`, `ABX`, `CBY`, and `DBY`. Each letter is a token. Count duplicate documents separately and keep matches within document boundaries. In the test document `ABYABY`, the third and sixth tokens are both `Y`. Their prefixes, `AB` and `ABYAB`, end in the same two tokens.

The table shows counts before discounting and interpolation. To read a cell, append the candidate in the column heading to the context, then count the resulting string. For example, with context `B` and candidate `Y`, the continuation count is the number of distinct tokens that precede `BY`. All document starts count as one kind of left neighbor. Within the current document, count only occurrences that are complete before the prediction.

| Source | Context | X | Y | Basis for the counts |
| :--- | :---: | ---: | ---: | :--- |
| Raw training counts | `AB` | 3 | 0 | Three copies of `ABX` and no `ABY`. |
| Raw training counts | `B` | 3 | 2 | `BX` occurs three times and `BY` twice. |
| Training continuation counts | `B` | 1 | 2 | Only `A` precedes `BX`; both `C` and `D` precede `BY`. |
| Training continuation counts | `AB` | 1 | 0 | All three copies of `ABX` start a document and share one left neighbor. |
| Document prefix `AB` | `AB` | 0 | 0 | The first `Y` has yet to be read. |
| Document prefix `ABYAB` | `AB` | 0 | 1 | The first `ABY` is now complete. |

**Longest match: did `ABY` occur?** At both positions, `AB` is the longest matching suffix with a successor in training. All three occurrences are followed by `X`, so the unsmoothed infini-gram estimate for `Y` is $`0/3=0`$. This answers the retrieval question exactly. For scoring, a single zero probability makes the total log loss infinite. Interpolating with a smoothed distribution can reserve probability for unseen successors.

**Trigram interpolation: where does the probability of `Y` come from?** Both the trigram MKN model trained by `lmplz` and the any-gram trigram base model use the raw counts `(3, 0)` in the `AB` row. The only observed successor is `X`. Divide the discount on its count, $`D(3)`$, by the row total of 3 to get the backoff weight for the shorter context `B`. Let $`q_{\mathrm{B}}`$ be the interpolated distribution for that context. Since `Y` has a count of zero in the `AB` row, its entire probability comes from the backoff term:

$$
P(\mathrm{Y}\mid\mathrm{AB})=\gamma_{\mathrm{AB}}\thinspace q_{\mathrm{B}}(\mathrm{Y}),\qquad
\gamma_{\mathrm{AB}}=\frac{D(3)}{3}.
$$

The `B` row uses continuation counts `(1, 2)`. `BY` has one fewer occurrence than `BX` but one more distinct left neighbor. `Y` accounts for $`2/3`$ of the continuation counts in this row. To obtain $`q_{\mathrm{B}}(\mathrm{Y})`$, discount the counts in this row and interpolate with the unigram distribution. The two implementations agree on the counts in both rows, but differences in discount estimation and treatment of document starts can lead to different probabilities.

**Changing the order: which row uses raw counts?** At finite order $`n\ge 2`$, the any-gram base model uses at most the last $`n-1`$ tokens of the prefix. Among nonempty contexts, only the top row, with exactly $`n-1`$ tokens of context, uses raw counts. A trigram query (`order=3`) uses `(1, 2)` when it backs off to `B`. In a bigram query (`order=2`) on the same index, `B` becomes the top row and uses `(3, 2)`.

At unbounded order (`order='inf'`), every nonempty context uses continuation counts. The `AB` row changes from `(3, 0)` at order three to `(1, 0)`. The longest training match at either position is just two tokens long. At order four there is no match for a three-token context, so both `AB` and `B` use continuation counts. The base model thus reaches its [unbounded-order limit](algorithm_en.md#13-the-unbounded-order-limit) at order four for both predictions.

**Document-prefix cache: what changes the second time?** With `cache=True`, the model first adjusts the base prediction using token frequencies in the current document, then uses matching suffixes with observed successors in the prefix. At the first prediction, only `A` and `B` have been read. At the second, a complete `ABY` has already occurred, so both `B` and `AB` have been followed by `Y`. Split the text into two `ABY` documents and each starts with an empty cache. The two occurrences of `Y` should then cost the same.

At finite orders the cache matches suffixes up to `order - 1` tokens long. At order one it uses only within-document token frequencies. At unbounded order it uses all matching suffixes with observed successors in the prefix.

## 3. Checking per-token costs

A model that assigns probability $`p`$ to the observed token incurs a cost of $`-\log_2 p`$ bits. Divide the total cost by the number of bytes in the original text before tokenization to obtain bits per byte (BPB). Lower is better. Each token in this example occupies exactly one byte, so the denominator for `ABYABY` is 6.

### 3.1 any-gram: compare predictions across document boundaries

Start in an empty directory and run all the examples in Section 3 there in sequence. The code uses ASCII byte values as token IDs and writes `train.txt` for KenLM, with one document per line and spaces separating decimal IDs.

`bits(..., token_wise=True)` returns per-token costs grouped by document. The two occurrences of `Y` are at indices `2` and `5`. The first assertion checks that after the split, each `Y` costs as much as the first `Y` in the original document. The second checks that with caching off, both occurrences in the original document cost the same.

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

The table shows the results for the original document, rounded to six decimal places. The final `print` also reports BPB for the base model at orders two and three and at unbounded order.

| Trigram query | First `Y` (bits) | Second `Y` (bits) | Document BPB |
| :--- | ---: | ---: | ---: |
| Base model (`cache=False`) | `3.649678` | `3.649678` | `2.319747` |
| Base model + document-prefix cache (`cache=True`) | `3.655768` | `1.069636` | `1.869367` |

The cache slightly increases the cost of the first `Y`: the token frequency distribution in the prefix `AB` assigns probability only to `A` and `B`. By the second prediction, `Y` is the only successor observed so far in this document for both `B` and `AB`. Each suffix interpolation therefore raises the probability of `Y`. One prediction costs more and the other less, while BPB falls for the document as a whole.

### 3.2 KenLM: recover a backoff probability from the ARPA file

Use `lmplz` from [KenLM 0.3.0](https://pypi.org/project/kenlm/0.3.0/) to train an unpruned trigram model on the same `train.txt`. Five short documents provide too few observations to estimate discounts for every count bin. The `--discount_fallback` option allows `lmplz` to substitute preset discounts when estimation fails.

```bash
lmplz -o 3 -S 128M -T ./ --discount_fallback --text train.txt --arpa model.arpa
```

The IDs of `A`, `B`, and `Y` are `65`, `66`, and `89`. The trigram `65 66 89` is absent from the ARPA file. The formula in Section 2 calls for two entries: the backoff weight $`\gamma_{\mathrm{AB}}`$ for `65 66` and the conditional probability $`q_{\mathrm{B}}(\mathrm{Y})`$ for `66 89`. The file stores base-10 logarithms, so multiplication becomes addition:

```python
from math import log10
from pathlib import Path

rows = [line.split('\t') for line in Path('model.arpa').read_text().splitlines()]
entries = {r[1]: r for r in rows if len(r) >= 2}
assert '65 66 89' not in entries
logp = float(entries['65 66'][2]) + float(entries['66 89'][0])
print(f'P(Y | AB) = {10**logp:.6f}, bits = {-logp / log10(2):.6f}')
```

The two log values are `-0.30103` and `-0.40939963`, giving `P(Y | AB) = 0.194792`. Each `Y` costs `2.359996` bits, less than the `3.649678` bits assigned by the any-gram trigram base model in this example. This comparison covers one unseen trigram. The next section scores every position in the held-out set.

## 4. Matched-corpus results

**Scope.** Each of the three training set sizes has its own held-out set. At each size we encoded the same training and held-out documents with two vocabularies, giving six configurations in all. Compare engines within a row, where tokenization and document boundaries are fixed. Compare vocabularies across the two rows of the same size. Changing training size also changes the held-out set. For the effect of training size with a fixed tokenizer and held-out set, see the [main benchmark](benchmarks_en.md#11-training-and-held-out-sets).

**Sampling and deduplication.** The corpus draws roughly equal numbers of bytes from three domains: [Chinese and English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) and [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean). At each size, we skipped the first 8 MB reserved in each domain and took whole documents for training. We then used the next batch of documents, roughly equal in bytes to the training batch, for evaluation and removed duplicate documents. After left-to-right encoding with BytePiece 0.9.3, all six configurations had zero overlap between training and held-out sets at the level of complete token sequences.

**Held-out data and initialization.** Here, “held out” means excluded from the corpus used to fit the language models in that row. The built-in initial values in any-gram also undergo [offline training and selection](../tools/README_en.md#reproducing-the-built-in-table). We compared whole documents by their UTF-8 bytes after NFC normalization on both sides, counting the text shared by the two vocabularies at each size only once.

| Training size | Held-out documents | In meta-training tasks | In development tasks | Overlap |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB | 67,783 | 0 | 0 | 0% |
| 300 MB | 147,121 | 29,628 | 15,274 | 30.52% |
| 900 MB | 338,385 | 0 | 0 | 0% |

At 300 MB, **44,902 documents** contributed to learning or selecting the initialization. They account for 93,914,366 original bytes, or 31.30% of the held-out bytes at that size. The comparison cannot isolate how much this reuse affected the difference between engines. For evaluation on documents also held out from initialization, use the 96 MB and 900 MB rows or the separate 24 MB held-out set in the main benchmark.

**Byte counts.** The `train_bytes` column in this page’s CSV sums the UTF-8 bytes of the original training text. The main benchmark applies NFC normalization first. At 96 MB both counts are 96,151,981 B. At 300 MB and 900 MB the original text has 3 B and 39 B more, respectively.

### 4.1 Held-out BPB

Each row contains five BPB scores. `k` denotes thousands of vocabulary entries and `∞` denotes unbounded order (`order='inf'`).

- **KenLM 0.3.0 (first two scores).** Write decimal IDs to a text file, one document per line, and train with `lmplz -o 6 --discount_fallback`. Export `probing` and the quantized `trie-q8` (`-q 8 -b 8 -a 64`) from the same ARPA file. Quantization changes the precision of the probabilities and backoff weights, so the two scores can differ slightly. Start each document at `<s>` and convert the base-10 log probabilities returned by `BaseFullScore` to bits.
- **any-gram 0.2.0 (next three scores).** Fit once per row. Call `bits(..., loo=-1)` to use all training counts and start each document with an empty prefix. Score the base model at order six and at unbounded order, then enable the document-prefix cache at unbounded order. All three queries share the calibrated parameters. Only the last uses `cache=True`.
- **Scored events.** Both engines score only the source tokens, with no extra prediction of `</s>` at document end. Each configuration has 12 to 54 held-out positions with IDs absent from training (`unseen_positions`). At those positions, KenLM maps unseen IDs to a single `<unk>` category. The any-gram model smooths each ID in the declared vocabulary separately and scores the actual ID.

Consider one row of the table. For a given scoring method $`S`$ and domain $`d`$, let $`L_d(S)`$ denote the total prediction cost in bits and $`B_d`$ the number of UTF-8 bytes in that domain before tokenization. Aggregate BPB weights each domain by its byte count. The relative reduction from $`S`$ to $`T`$ uses unrounded scores:

$$
\mathrm{BPB}(S)=\frac{\sum_d L_d(S)}{\sum_d B_d},\qquad
R(S\to T)=1-\frac{\mathrm{BPB}(T)}{\mathrm{BPB}(S)}.
$$

The last column uses the unbounded-order base model in the same row as the reference. Only the cache setting changes.

| Training · vocab | probing | trie-q8 | Base 6 | Base ∞ | ∞ + cache | Cache reduction |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.7165 | 1.7083 | 1.3319 | 22.03% |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.6556 | 1.6329 | 1.2799 | 21.61% |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.8998 | 1.8934 | 1.3685 | 27.72% |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.8496 | 1.8371 | 1.3279 | 27.72% |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9256 | 1.9221 | 1.4517 | 24.47% |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.8478 | 1.8406 | 1.3929 | 24.32% |

The six rows support three comparisons:

1. **Compare engines at order six.** Aggregate BPB for the any-gram base model was **0.13% to 0.42%** lower than for KenLM-6 `probing`. The ranking can reverse within a domain: on the Chinese portion of the `300 MB · 50k` held-out set, KenLM `probing` scored 2.3010 and the any-gram base model scored 2.3035.
2. **Vary the order of the base model.** Switching the same any-gram model from order six to unbounded order reduced aggregate BPB by 0.19% to 1.37%.
3. **Toggle the cache at unbounded order.** Enabling the document-prefix cache on the same model reduced aggregate BPB by 21.61% to 27.72% relative to the base model at unbounded order.

### 4.2 Domain scores and file sizes

The figure breaks down the `900 MB · 100k` row by domain. The rightmost column gives the size of a single model file, in billions of bytes (GB). In any-gram, `save(path)` stores the training corpus, suffix index, and all 408 gates in one file shared by all three queries. The cache collects local statistics during prediction and resets at each document boundary.

![900 MB · 100k: Chinese, English, and code BPB and file sizes for two KenLM-6 layouts, the any-gram base model at order six and at unbounded order, and the unbounded-order model with caching](assets/engine_comparison.svg)

- **Caching by domain.** The last two rows of the figure differ only in the cache setting. Code BPB fell from 1.2938 to 0.7515, a reduction of 41.92%. The reductions for Chinese and English were 17.23% and 12.97%, respectively.
- **Vocabulary and storage.** With 900 MB of training text and a 100k vocabulary, the any-gram file occupied 1.684 GB, less than the 2.362 GB KenLM `trie-q8` file. With a 16k vocabulary, the same text yielded 239 million tokens instead of 167 million. The any-gram file then occupied 2.397 GB, more than the 2.148 GB `trie-q8` file.

### 4.3 Data and recalculation

The [per-domain CSV](assets/engine_comparison.csv) contains 30 rows, five for each of the six configurations in the table. `layout` identifies the file layout or query mode, and `order` gives the model order. `file_bytes` records the measured file size. The three any-gram rows in each group report the size of the same [model file](implementation_en.md#5-model-file-format).

The prefixes `zh`, `en`, and `code` denote Chinese, English, and code. For each domain, `*_bits` and `*_bytes` correspond to $`L_d(S)`$ and $`B_d`$ in the formula. Run the following code from the project root to check the denominator `eval_bytes` and recompute aggregate BPB:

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
