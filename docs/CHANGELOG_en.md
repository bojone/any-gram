[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Tools](../tools/README_en.md) · **Changelog** · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](CHANGELOG.md)

# Changelog

## [0.2.1] - In Development

The changes below are on `main` and have not been released yet. Published benchmark tables remain anchored to [0.2.0](https://github.com/bojone/any-gram/tree/v0.2.0).

### Perturbation correctness and numerical stability

- **Cache hit delta.** Rewrote `cache_hit_gain_corr` in an explicit nonnegative affine form to eliminate catastrophic cancellation on highly repetitive contexts.
- **Cross-document edge ownership.** Fixed source attribution when right-extension shrinks a multi-document context to a single document, preventing spurious new edges in leave-one-out folds; this fix changes unbounded-order fast perturbation values.
- **Unbounded-order outside-window cache suffix replay.** Enabled the same outside-window active-predecessor and initial-piece rename (`w → a_0`) cache suffix replay for unbounded-order ordinary splits as for finite orders, removing the finite-to-unbounded limit discrepancy and pairing with zero-division depth-1 peel-off; this fix changes unbounded-order cached fast perturbation values.
- **Linear composition of same-position zero-births.** Under the frozen backoff chain, newly positive zero-count transitions at the same target position across depths (including single-position unigram births in `BaseZeroAcc`) add linearly in probability; settlement now groups them by target position and takes a single logarithm $`-\log_2(1+\sum_k \Delta_k)`$, removing the multiplicative overcounting of per-event logs; this fix changes fast perturbation values.
- **Adjoint accumulation and bounds.** Unified precision margins across sparse and dense accumulators with conservative recounts near Cauchy equality, removing jumps across batch sizes or thread counts; promoted incoming explicit edges of structural half-vote states ($`3\le c^*(v)\lt\mathrm{occ}(v)`$) in descending 32-bucket octave order within the remaining double-precision edge-slot budget, sharply cutting multi-thread drift near `cfo + 0.5` boundaries. Fixed suffix-tree height counting on highly repetitive corpora and wide-count / signed-length edge cases.

### Index, inference, perturbation and editing performance

- **High-branching inference.** Added an in-memory derived cache reusing successor probability mass across prefixes for high-branching nodes, speeding up `ntp()` and `gen()` without changing the `ANYGRAM2` file format.
- **Fitting and finite-order perturbation.** Tightened suffix-index build buffers and prefix-cache LOO stepping, compacted `SparseEdgeMap` entries, and simplified finite-order top-layer and general-replacement paths, reducing fit time and peak memory and narrowing the gap between finite-order and unbounded-order perturbation.
- **Wide-bridge scaling, depth-1 cache peel-off and §6 convergence.** Scaled the shared `BridgeBank` with corpus and state counts to avoid early saturation on low-thread large corpora, added exact empty-boundary short-circuits and full-corpus pair-count reuse when no exclusion node is present, peeled depth-1 cache layers `(R_ge2, K_ge2)` without division so `replay_split` skips most outside-window path loops in $`O(1)`$, capped finite-order `ExclTable` raw-edge recording strictly by `parent_len < top`, and unified edge decoding, suffix-link walks and smoothing helpers across perturbation.
- **Lazy depth-1 cache state machine and split hot-loop optimizations.** Cached immutable hot fields inline in `CacheSplits::Target` with lazy monotone tracking of depth-1 follower queries (`seen_a0`, `seen_next`, `moved`), added 4-slot inline tail follower caching, per-token `UniFast` unigram-step caching, and active-head short-circuiting of `splits.multiplicity` in `replay_split`; reused `row_layer` transition destinations and `walk_j_interval` first-level transitions in `del_score_split` and added proven LOO-equals-full short-circuits in `exact_ov_at` (all bit-exact).
- **Full-pipeline speedups and structural core consolidation.** Consolidated core infrastructure across `_core.cpp` (buffer backing, `CompactSeq`/node codecs, exclusion builders, and `Session`/C ABI helpers) and integrated ten equivalence-preserving optimizations: rows-first LOO calibration with `near_act` jumps and fast E-step paths; packed SA prefix keys, single-array `u32` `PackedRep` mode-2 storage (aliased in place as `alpha_by_start` during scans), and test-before-set `P2BitSet`; 4-way interleaved online rep walking with adaptive bloom filters; tiered SoA-chunk and per-node hash-row `PatriciaTrie` followers, hoisted cache gate tables, a 65,536-entry reciprocal table, Cache length-3 fast-head eligibility, bin-exact `b_ref` saturation freeze, compact 24 B active targets, and rolling active-list prefetching; root-1 direct-hash overlays with tighter quantile buckets; width-adaptive LSD radix sorts and sort-free overlap building in settlement; an `order=1` underflow fix paired with index-free exact order-1 recounts (10×–22× faster); base-only E-step stats for `ag_bp_splits_v1(cache=0)`; and portable `-fno-math-errno -fno-trapping-math` flags on non-Windows builds.
- **Parallel corpus editing.** Parallelized `replace()` across documents (marking equal-length hits before committing in place, and counting/filling variable-length edits in two parallel passes), preventing partial edits on error.
- **Local allocation.** Removed process-wide `mallopt` tuning at import time in favor of local large-buffer allocation, avoiding side effects on unrelated allocations in the host process.

### Packaging, tests and documentation checks

- **Python 3.8 source builds.** Exported `PyInit__core` explicitly so source builds succeed on Python 3.8.
- **Tiered CI and automated checks.** Split workflows across pull requests, three-platform checks on `main`, full five-platform manual/tag matrices, and tag-only PyPI publishing with isolated permissions and updated Actions. Extended `tests/check_docs.py` to check bilingual benchmark tables, CSV recomputation, SVG numeric labels, and native exports, and added installed pairing tests with BytePiece.

## [0.2.0] - 2026-12-31

One model supports unigram, higher finite orders and unbounded order. `fit()` calibrates the base model and the document-prefix cache together. Choose the order and whether to use the cache at query time. For tokenizer experiments, express splits, merges and boundary shifts as sequence replacements.

### Upgrading from 0.1.3

**Installation.** Requires Python 3.8+ and NumPy 1.20+. Prebuilt wheels for Linux, Windows and macOS use the CPython stable ABI. Standard CPython versions share a `cp38-abi3` wheel for each platform and architecture. Running directly from a source checkout supports on-demand compilation. See [Installation and setup](guide_en.md#1-installation-and-setup).

**API changes.** In the table, `lm` is a fitted model, `docs` contains the documents to score and `n` is the desired order. If you previously set a default order in the constructor, pass it explicitly to the relevant queries.

| Task | 0.1.3 | 0.2.0 |
| :--- | :--- | :--- |
| Fit a model and choose an order | `AnyGram(order=n).fit(train)` | `AnyGram().fit(train)`, then pass `order=n` at query time |
| Set the thread count | Construction and loading default to `n_threads=32` | Both default to `n_threads=1`. Pass an explicit count to use more threads. |
| Choose a storage layout | `fit(..., compact=False)`, `load(..., unpack=True)` | `fit(...)`, `load(...)`. The engine chooses the internal layout. |
| Get total bits | `lm.score(docs)[0]` | `lm.bits(docs)` returns a `float` for one order |
| Get per-token costs | `lm.scores(docs)` | `lm.bits(docs, token_wise=True)` returns one array per document |
| Predict the next token | `lm.next_probs(prefix)` | `lm.ntp(prefix)` |
| Generate a continuation | `lm.generate(prefix)` | `lm.gen(prefix)` |
| Evaluate a split on the training corpus | `lm.score_delete_words(train, [(w, (u, v))])` | `lm.delta_bits([([w], [u, v])])` |

The old `score()` returned both total bits and the token count. `bits()` returns only the cost. Read `lm.total_tokens` for the training corpus or sum document lengths for external input. `bits()`, `bpb()`, `train_bits()` and `train_bpb()` accept multiple orders and return results in the requested order. The default is `order='inf'`. Passing `order=None` also selects unbounded order. See the [API reference](guide_en.md#7-api-reference).

**Leave-one-out settings.** `loo` accepts finite numbers up to 1 and rejects booleans. External scoring defaults to `loo=-1`, using all training counts. Values in `[0, 1]` exclude at most one training document by [exact match or unique-span coverage](guide_en.md#22-document-level-leave-one-out-scoring). Training scores default to `loo=1`. Replacement deltas always exclude one copy of each document in turn, both before and after the edit.

**Corpus input.** Each row of a 2D integer `ndarray` represents a document. A tuple of two 1D NumPy arrays denotes `(flat, lengths)`. The engine can reuse aligned, C-contiguous `uint32` or nonnegative `int32` input buffers. See [Corpus input](guide_en.md#3-corpus-input).

**Existing models.** The 0.2.0 loader reads `ANYGRAM2`. To migrate a higher-order `ANYGRAM1` file from 0.1.3, run `python tools/convert_v1.py old.agm new.agm` from the source root. The tool recovers the documents and vocabulary size, refits with the new `fit()` and saves the result. The destination must be a new path on a filesystem that supports hard links. Unigram-only files store only frequencies and require the original token sequences for refitting. See the [conversion tool](../tools/README_en.md#command-line-usage).

### Sequence replacement and corpus editing

- **Evaluate.** The old return values were `left_gain, right_gain, counts`, giving a deletion cost of `-(left_gain + right_gain)`. The new `delta_bits()` returns the cost after each edit minus the cost before it. Negative values indicate savings. `delta_bpb()` divides by the original byte count. Each rule acts independently on the same training corpus.
- **Screen and verify.** A batch can mix splits, merges, boundary shifts and rules introducing new IDs. `exact=False` keeps the original gates at every order. Order one gives the full delta for each rule. From order two to unbounded order, rules can share a scan to estimate deltas. Use `exact=True` to recalibrate and check each rule individually. See the [mixed batch example](guide_en.md#4-sequence-replacement-and-corpus-editing) and [error decomposition](perturbation_en.md#22-fixed-parameter-and-refitted-references).
- **Apply.** `replace()` edits non-overlapping matches from left to right within each document. Successive edits take effect in order. The next operation requiring the index triggers one rebuild and calibration. BytePiece 1.0.2 scores splits through native callbacks with the document-prefix cache enabled by default for higher-order pruning.

### Calibration and storage

- **Hierarchical gated model.** The base model uses 84 discount gates. Queries default to `cache=False`. With `cache=True`, all orders use within-document frequencies, and higher orders also use successors of matching suffixes. The cache updates after each prediction and resets at document boundaries.
- **One-pass stationary calibration.** After building the index, `fit()` collects statistics in one leave-one-document-out pass. The unbounded-order objective jointly calibrates the base and 313 higher-order cache gates. A separate unigram objective calibrates 11 cache gates. The constructor no longer takes `m_prior`, `eps` or `verbose`. See [Algorithm](algorithm_en.md#2-hierarchical-gated-model-and-one-pass-stationary-calibration).
- **Reproducing the initialization.** `tools/reproduce_init.py` follows the [published recipe](../tools/README_en.md#reproducing-the-built-in-table) to rebuild tasks and verify the built-in table. `tools/meta_init.py` learns initial values from custom tasks and exports a 16-bit integer table.
- **Saving and loading.** `save(path)` writes the training corpus, suffix index and 408 calibrated gates to a single `.agm` file and atomically replaces the target. `load()` uses a read-only `mmap` and checks the layout and parameter bounds. `verify=True` adds checksum and index integrity checks. See [Saving and loading](guide_en.md#6-saving-and-loading).

---

The following sections record interfaces, file formats and measurements at the time of each release. See [Benchmarks](benchmarks_en.md) for current measurements and conditions.

## [0.1.3] - 2026-12-16

Large arrays now use OS-backed allocation. Contiguous `int32` arrays can pass directly to the native engine without an input copy. This version kept the previous public API and `ANYGRAM1` format. Regression scores matched bit for bit.

| Measurement | Before | 0.1.3 | Reduction |
| :--- | ---: | ---: | ---: |
| 900 MB · peak RAM, flat fit | 6.82 GB | 5.83 GB | 14.5% |
| 900 MB · flat fit | 5.78 s | 5.35 s | 7.4% |
| 10 GB · fit and save | 122.6 s | 114.0 s | 7.0% |
| 10 GB · flat fit | 110.7 s | 94.9 s | 14.2% |

<details>
<summary>Implementation and tests</summary>

- `BigAlloc` and `BigVec` use system allocation for build-time arrays and persistent buffers of at least 1 MiB per block. Linux and macOS use `mmap` / `munmap`; Windows uses `VirtualAlloc` / `VirtualFree`. Linux also requests transparent huge pages via `madvise(MADV_HUGEPAGE)`.
- Contiguous 1D and 2D `int32` arrays share storage via `view(np.uint32)`. The `vocab_size` upper bound also rejects negative IDs after conversion. Regression tests cover buffer reuse and invalid IDs.
- The guide compared `mmap` with `unpack=True`. On 32 threads the expanded view scored about 2.0–2.4 times as fast as the mapped view.

</details>

## [0.1.2] - 2026-12-15

Added flat-view fitting and batched deletion scoring. Choosing index widths per field reduced peak memory on large corpora.

<details>
<summary>Interfaces and perturbation engine</summary>

- `fit(..., compact=False)` and `ag_fit_trainer` build `FlatNode` arrays with 32- or 64-byte alignment. Writing the flat view during the backoff pass avoids a round trip through compact storage. Fitting 300 MB took about 1.5 s on 32 threads or 1.3 s on 64 threads. `save()` still wrote `ANYGRAM1`.
- `score_delete_words(docs, splits, order=None, loo=1.0)` and `ag_score_delete_words` support replacing one token with $`k\ge2`$ tokens. One leave-one-out pass estimates changes in the $`k`$ predictions at the match and the $`k-1`$ additional backoff layers on the right. See the [original derivation](https://github.com/bojone/any-gram/blob/v0.1.3/docs/algorithm_en.md).
- Compact and flat views share a leave-one-out cursor and count logic. `tail_p` folds the backoff chain, `Up1Slot` reuses upper-layer results on the right, and `suf_dst`, `pair_dst` and `AncCache` cache candidate suffixes, first pairs and ancestor statistics. On 300 MB, deletion scoring reached 96–108 MB/s on 32 threads and 161–166 MB/s on 64 threads.

</details>

<details>
<summary>Index widths and build costs on large corpora</summary>

Position, length and frequency use `PosT`, repeated states use `StateT`, and edge offsets use `EdgeT`. Selected fields use the five-byte `U40` when they outgrow 32 bits. The builder releases `sa` and `leaf_parent` after estimating discounts. The table compares four layouts on **the same** 10 GB corpus (2.06 billion tokens, 64 threads). Widths depend on field ranges; the text sizes are rough estimates.

| Layout | Estimated text range at the time | Peak memory | Per token | Increase from previous tier |
| :--- | :--- | ---: | ---: | ---: |
| Tier 0 | 0–10 GB | 76.2 GB | 37.0 B | — |
| Tier 1 | 10–20 GB | 78.7 GB | 38.2 B | 3.2% |
| Tier 2 | 20–60 GB | 81.8 GB | 39.7 B | 4.0% |
| Tier 3 | 60 GB–5 TB | 85.7 GB | 41.6 B | 4.8% |

| Experiment | Before | 0.1.2 |
| :--- | ---: | ---: |
| 30 GB WuDao · 20k · 64 threads · build time | 458.7 s | 320.2 s |
| Same run · peak memory | 390.6 GB (56.3 B/token) | 267.3 GB (38.5 B/token) |
| 10 GB · 50k · higher-order tokenizer training | 483.6 s | 372.2 s |
| Same run · peak memory | 133.4 GB | 65.6 GB |

The WuDao run used Tier 2 for 6.94 billion tokens. The build was 1.43 times as fast and used 123.2 GB less peak memory. The maximum score difference across orders was `0.000e+00`. On 10 GB, end-to-end tokenizer training time fell by 23.0% and peak memory by 50.8%.

</details>

<details>
<summary>Leave-one-out counts and throughput</summary>

- **Index build.** Populate the forward and reversed streams in parallel. `parallel_sa_lcp` splits first-token buckets larger than $`\max(2^{18},M/P)`$ by the second token in parallel, where $`M`$ is the stream length and $`P`$ is the thread count.
- **Source identification.** `detect_own_corpus` uses first-token buckets and longest common prefixes of neighboring documents to compute `leaf_from`. Unbounded-order scoring of external documents collects unique matches in the same pass. If the coverage upper bound falls below a positive threshold, the full-count score suffices.
- **Exclusion.** `build_excl_table` updates a representative state per position, then merges counts bottom-up along suffix links with a Kahn queue. `FlatMap` clears only occupied slots, `ExclNode` stores the first outgoing edge inline, and `loo_root_cs` caches unigram continuation counts. Exclusion lookups per ancestor fell from five to two. The thread limit rose from 64 to 256.

These measurements come from successive stages on a 300 MB public corpus using 32 threads. The view and leave-one-out settings differ across rows.

| View | Setting | Training throughput | Held-out throughput |
| :--- | :--- | ---: | ---: |
| `unpack=True` | `loo=1` | 160–167 MB/s | 183–186 MB/s |
| `unpack=True` | `loo=0.5` | 162–163 MB/s | 174–176 MB/s |
| `compact=False` | `loo=1` | 218 MB/s | 580 MB/s |
| `compact=False` | `loo=0.5` | — | 498 MB/s |

- With `unpack=True`, `loo=1` training throughput rose from 85–106 MB/s to the range shown above, about 1.8 s per pass. The corresponding runs with 64 and 92 threads took 1.10 s (271.5 MB/s) and 0.95 s (315.9 MB/s). The maximum relative difference after refactoring was $`2.1\times10^{-16}`$.
- With `compact=False`, `loo=1` took 1.38 s on the training set with 32 threads and reached 406.9 MB/s with 64 threads. On held-out documents without overlap, `loo=1` and `loo=0.5` rose from 236 and 227 MB/s to 580 and 498 MB/s (2.46× and 2.19×), respectively. With exclusion disabled the rate was 544 MB/s.
- Added tests for same-length documents with different content, long repeated documents and empty documents. ASan and UBSan checks passed.

</details>

## [0.1.1] - 2026-12-13

Added leave-one-document-out scoring and near-duplicate detection. Fixed rounding for vocabularies of size one.

<details>
<summary>Exclusion settings, error and throughput</summary>

`score()`, `scores()`, `bpb()` and `ppl()` gained a `loo` argument for models fitted at finite orders of two or higher or at unbounded order. The default `-1.0` uses full training counts. Scoring subtracts one document's contributions while retaining global discounts, with no extra storage in the model file. See the [original algorithm](https://github.com/bojone/any-gram/blob/v0.1.3/docs/algorithm_en.md).

| Setting | When to exclude a document |
| :--- | :--- |
| `loo=1` | An exact match or full coverage by unique spans from one source. Exclude only one copy of a duplicate. |
| `0 < loo < 1` | An exact match or unique-span coverage from the best source reaching the threshold. |
| `loo=0` | An exact match or positive coverage from the best source. |

- **Checking counts.** For fixed discounts, the maximum per-token error was `3.6e-13` across 20,000 random corpora and about 740,000 document–order pairs. On the first 80 public mixed-corpus documents (21,784 tokens), unbounded-order BPB differed by `3.5e-5` from refitting discounts after each exclusion.
- **Near duplicates.** At 98% overlap, partial-match exclusion changed BPB from 0.3631 to 1.6229. On the Chinese and English held-out sets used then, the full-match threshold changed BPB by 0.0000 and the partial-match threshold increased it by 0.002–0.005.
- **Throughput.** On 300 MB with 32 threads and `unpack=True`, `loo=1` reached 85–106 MB/s on training documents and 141–171 MB/s on held-out documents. With `loo=0.5`, the corresponding rates were 82–95 and 121–151 MB/s.

</details>

<details>
<summary>Numerical behavior and tests</summary>

- With just one vocabulary entry, rounding could give a probability slightly above 1 and a per-token cost near `-3e-16` bits. A negative total could trigger a false out-of-range error. This release separated the error flag from the score and floored per-token costs at zero.
- Defined $`D(0)=0`$ explicitly and unified unigram and higher-order continuation counts in `cstar_ext<LOO>`. The C++17 core had 2,882 lines and compiled to about 707 KB.
- Tests covered leave-one-out counts, thresholds, excerpts, near duplicates, invalid input and one-entry vocabularies. ASan, UBSan and TSan checks passed.

</details>

## [0.1.0] - 2026-12-12

The first release introduced a shrinkage-based Modified Kneser–Ney (MKN) model with queries from unigram to unbounded order, single-file storage and autoregressive generation.

<details>
<summary>Model, index and API</summary>

- **Discounts.** Pool frequency histograms across orders, weighted by effective sample size, to estimate a shared discount prior. Shrink each order's Chen–Goodman discounts toward that prior, then take suffix minima capped at the prior. See the [original algorithm](https://github.com/bojone/any-gram/blob/v0.1.3/docs/algorithm_en.md).
- **Queries.** After fitting `AnyGram(order='inf')`, `score(docs, order=n)` could query finite orders. The non-longest-suffix lemma and interval products combine consecutive backoff layers. The top layer at each finite order caches weights on demand. The model provides a smoothed next-token distribution for PPL and BPB.
- **Construction.** Build a repeat-state index using a suffix array over the reversed training stream, longest common prefixes and Weiner links. Trees deeper than 512 use heavy-light decomposition. A stream of length $`M`$ requires $`O(M)`$ space.
- **Storage.** `ANYGRAM1` stores the token stream and states with at least two occurrences, choosing 32- or 64-bit indices by range. It supports read-only `mmap` and `unpack=True`. Files measured 12–17 B/token, and mapping took 3.2–4.3 ms.
- **API.** The Python interface accepts nested sequences, 2D NumPy arrays, packed input and memory maps. `next_probs()` returns the next-token distribution. `generate()` supports greedy and temperature sampling, end tokens and explicit seeds. The release included a context manager and prebuilt packages for Linux, macOS and Windows.

</details>

<details>
<summary>Historical benchmarks and verification</summary>

The 900 MB mixed-corpus benchmark used a 100k vocabulary. Fitting and saving took 7.2 s with 6.69 GB peak memory. The file occupied 2.81 GB, and scoring on 32 threads reached 273–303 MB/s. Across the six comparisons reported at the time, unbounded-order mixed BPB was 0.25%–1.31% below KenLM-6, and code BPB was 0.8%–4.4% lower. The gap at order six was 0.01%–0.11%. See the [historical benchmarks](https://github.com/bojone/any-gram/blob/v0.1.3/docs/benchmarks_en.md) for the configurations.

| Training set, 64 threads | Tokens | Build time | Peak memory | Model file | Order-6 BPB | Unbounded BPB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 GB Chinese, English and code | 2.06 billion | 2.1 min | 118.5 GB | 28.4 GB | 1.1820 | 1.1535 |
| 30 GB WuDao Chinese | 6.94 billion | 7.6 min | 390.6 GB | 109.8 GB | 1.3247 | 1.2786 |

Verification included an enumerative Python reference (error $`\lt 10^{-14}`$), both index widths, compact and flat views, parallel sorting of long documents, deep suffix trees and ASan, UBSan and TSan checks.

</details>
