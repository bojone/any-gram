[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · **Changelog** · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](CHANGELOG.md)

# Changelog

## [0.2.0]

**Fit once per tokenization.** `fit()` builds the full-order word index and class statistics together. Select the order, word classes and document cache on the same model for scoring, prediction, generation and deletion estimates.

### Upgrading from 0.1.x

| Change | Migration |
| :--- | :--- |
| Order is a query parameter | Replace `AnyGram(order=6).fit(docs).score(test)` with `AnyGram().fit(docs).score(test, order=6)`. Omitting the order selects unbounded context. |
| Keyword-only constructor | For example, `AnyGram(n_threads=32, verbose=True)`. |
| Single-file `ANYGRAM2` format | `load()` requires a complete word index, class statistics and lookup directory. Run `python tools/convert_v1.py old.agm new.agm` to rebuild from the token stream in `ANYGRAM1`. Legacy unigram-only files contain just frequencies and require refitting from the original corpus. |
| C query options | The final argument of `ag_score_ex`, `ag_score_delete_words_ex` and `ag_sample_ex` is a bit mask: 1 for the document cache, 2 for classes and 3 for both. |

### Prediction and evaluation

- **Word class learning**: The model learns up to 64 classes from follower sets. `cls=True` lets similar words share evidence during backoff. Document exclusion keeps the partition and selected rows fixed and removes the votes lost with the document.
- **Online document cache**: `cache=True` predicts before updating within each document and uses a half-count discount. Both features default to off. Either or both can be combined with `loo`.
- **Deletion estimates**: `score_delete_words` supports all four prediction settings. Each candidate is evaluated independently. The estimated loss increment in bits is `-(left + right)`.
- **Validation**: On the 900 MB held-out corpus with fixed BytePiece 100k tokenization, BPB-inf falls from 1.7110 for words alone to 1.3106 with both options. The large-corpus runs recheck document boundaries and use 60,000 deduplicated documents for the main WuDao results.

[Usage and migration](guide_en.md) · [Deletion estimates](perturbation_en.md) · [Measurements](benchmarks_en.md) · [Test protocol](../tests/README_en.md)

## Earlier versions

| Version | Date | Highlights |
| :--- | :--- | :--- |
| 0.1.3 | 2026-12-16 | OS-backed large arrays and zero-copy input for contiguous `int32` token arrays. |
| 0.1.2 | 2026-12-15 | Flat-view fitting, multi-piece deletion estimates and per-field index widths. |
| 0.1.1 | 2026-12-13 | Document-level leave-one-out scoring and coverage-based matching of near duplicates. |
| 0.1.0 | 2026-12-12 | Initial release of any-order Shrinkage-MKN, generation and `ANYGRAM1` storage. |
