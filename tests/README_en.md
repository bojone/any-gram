[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · [Changelog](../docs/CHANGELOG_en.md) · **Tests** &nbsp;|&nbsp; [中文](README.md)

# Test suite and validation methods

This page describes the tests and acceptance criteria for any-gram 0.2.0. Numerical tests check predictive distributions, token costs and aggregate scores. Replacement tests use both fixed-gate and per-rule refit references. Other tests cover persistence, migration, API contracts, concurrent access and native bindings.

[1. Run the tests](#1-run-the-tests) · [2. Scoring and generation](#2-scoring-and-generation) · [3. Perturbation](#3-perturbation) · [4. Model files](#4-model-files) · [5. Interfaces and concurrency](#5-interfaces-and-concurrency) · [6. Native checks](#6-native-checks)

## 1. Run the tests

From the project root containing `pyproject.toml`, run the following commands with Python 3.8+, NumPy, and a C++17 compiler. The binding test compiles a small shared library with `CXX` (default `c++`).

```bash
python3 -B -m unittest discover -s tests -v
python3 -B tests/check_docs.py
```

The [unit test suite](test_any_gram.py) contains 83 cases in eight classes. It uses locally generated corpora and the bundled initialization recipe. A complete pass ends with `Ran 83 tests` and `OK`. The script accepts a class name or `ClassName.method_name`, as in this example for the unigram perturbation case in §3.1:

```bash
python3 -B tests/test_any_gram.py TestPerturbation.test_order1_closed_form_analytical_exactness
```

The [documentation checker](check_docs.py) uses only the Python standard library. It checks math markup, relative links and anchors, bilingual documents and paired examples, source section references, version numbers, test counts and parameter dimensions. Run the examples to verify their output and inspect the rendered pages for figures and equations.

### Pre-release checks

1. Run the commands above from the source tree. Also run `ANY_GRAM_FORCE_64=1 python3 -B -m unittest discover -s tests -v` to exercise the wide index. See [Benchmarks §2.2](../docs/benchmarks_en.md#22-large-corpora-and-index-widths) for index selection on large corpora.
2. The release workflow checks the documentation, runs `python -m build` and installs the same wheel in each test environment. It extracts `tests/` and `tools/` from the source distribution. Outside the source tree, `python -I -B` checks the import path, fits a model, generates tokens and runs the suite.
3. The workflow covers Python 3.8–3.14 on Linux x86-64 and Python 3.12 on Linux ARM64, Intel macOS and Apple Silicon. Each environment builds the core with its local C++17 compiler on first use. See [Section 6](#6-native-checks) for native memory and thread checks.

### Test classes and coverage

| Coverage | Test class | Cases |
| :--- | :--- | ---: |
| Totals, per-token costs, BPB, perplexity, and document order | `TestScoring` | 11 |
| Next-token probabilities or sampling | `TestNtpGen` | 2 |
| Cost differences after replacement (including order-1 cache, general rules, and frequent-row parity) | `TestPerturbation` | 34 |
| Parameter section, parameter isolation, migration, and damaged files | `TestPersistence` | 8 |
| Argument checks, input format, or edits | `TestCoreAPI` | 10 |
| Sharing a model, threads, or child processes | `TestConcurrency` | 3 |
| Compilation cache or C interface | `TestBindingAndCABI` | 3 |
| Boundary and numerical LOO/cache regression checks | `TestNumericalStability` | 12 |

The **two modes** below are the base model (`cache=False`) and the model with a prefix cache (`cache=True`). Unless stated otherwise, tests compare full training counts (`loo=-1`) with leave-one-document-out counts (`loo=1`). For external queries, `loo=1` requires an exact match or full coverage by unique spans. See the [user guide](../docs/guide_en.md#22-document-level-leave-one-out-scoring).

Boundary checks cover the following invariants:

- **Leave-one-out statistics:** compare the whole-corpus fast path with ordinary scoring after appending an empty document. Cases cover pairs, repeated documents, dead suffix chains and spans longer than 64.
- **Tiny probabilities:** long miss chains still contribute gate credit; high-temperature sampling distinguishes very small probabilities in log space.
- **Replacement:** empty training folds use a uniform base, adjacent matches share one boundary, and the cost of a pure-prior position outside the replay window changes logarithmically with vocabulary size.
- **Interface and persistence:** document iterators may reuse a buffer, models reject copying, and concurrent native saves with different index widths leave a verifiable file.
- **Initial gate learning:** `test_meta_init_one_step_and_pullback` verifies the seed, vocabulary and output digests and task ranges in the [recipe](../tools/README_en.md#reproducing-the-built-in-table). On a synthetic task, it compares all 408 calibrated gates and three held-out losses with the public API (`loo=-1`, `valid_bytes` omitted, in bits per token) and checks directional derivatives for all three groups by central differences. Additional cases check one-sided derivatives on the selected branches at attribution sign changes, quantization and updates of boundary seeds, and validation of `valid_bytes`.

## 2. Scoring and generation

### 2.1 Consistency of next-token probabilities and token losses

`ntp(prefix)` returns the full next-token distribution. The check appends each candidate to the same prefix and compares the final loss from `bits(..., token_wise=True)` with the negative log probability of that candidate. Both paths use full model counts, with `loo=-1` for scoring.

```python
import numpy as np
from any_gram import AnyGram

docs = [[0, 1, 2], [0, 1, 3], [1, 2, 1, 2]]
prefix = [0, 1]
with AnyGram().fit(docs, vocab_size=5) as lm:
    opts = dict(order='inf', cache=True)
    p = lm.ntp(prefix, **opts)
    batch = [prefix + [w] for w in range(lm.vocab_size)]
    costs = lm.bits(batch, loo=-1, token_wise=True, **opts)
    last = np.array([a[-1] for a in costs])
    assert abs(p.sum() - 1) <= 1e-13
    np.testing.assert_allclose(-np.log2(np.maximum(p, 1e-300)), last,
                               atol=1e-12, rtol=0)
    print(len(p), round(float(p.sum()), 12))  # 5 1.0
```

**`test_ntp_exactness`**

The full test uses synthetic documents with repeated segments and shared prefixes. A vocabulary of 220 tokens, 15 prefixes, five orders (1, 2, 3, 5, and unbounded), and two modes yield 150 distributions. Each vector must be a length-220 `float64` array with finite, nonnegative entries. Its sum must be within $`10^{-13}`$ of 1, and the maximum absolute cost discrepancy must be at most $`10^{-12}`$ bits.

**`test_prefix_cache_deep_suffix_disambiguation`**

A suffix of length 64, 95, 128, or 256 has two observed successors. Extending the suffix one token to the left leaves only one. Apply the extra gate directly to compute the expected distribution and compare it to finite- and unbounded-order `ntp()` and per-token scoring. Check greedy generation against repeated next-token argmax queries.

**`test_probability_distribution_normalization`**

A separate check uses per-token scores alone. For a fixed 12-token prefix, enumerate all 24 candidates and convert each final cost $`b_w`$ back to probability. For each setting at orders 1, 2, 4, and infinity, the absolute difference between $`\sum_w 2^{-b_w}`$ and 1 must be below $`10^{-12}`$.

### 2.2 Token losses and aggregate scores

**`test_bits_train_bits_bpb_ppl_and_multi_order`**

Inputs include an empty document, a one-token document, and 120 repetitions of a single token. The test first checks the shapes and finiteness of `base_params` and `cache_params`, then runs two checks:

1. Combine both modes, orders 1, 2, 5, and infinity, and both `loo` values. The sum of per-token costs must differ from the `bits()` total by less than $`10^{-9}`$ bits.
2. Enable the prefix cache and query `[1, 2, 4, 'inf', 2]`. Check ordering and repeated orders against individual queries. For a batch whose longest document has five tokens, check that `[5, 6, 64, 'inf', 6]` takes only two native scoring calls. Compare `train_bits()` with `bits(docs, loo=1)`. Check both BPB methods by dividing total bits by total bytes, and unbounded `ppl()` by raising 2 to the mean cost per token.

If only BPB differs, check the original byte count in the denominator. For discrepancies confined to training scores, match `loo` explicitly: `bits()` defaults to `-1`, `train_bits()` to `1`.

**Overlap thresholds.** `test_numeric_loo_contract` checks seven methods, defaults, invalid values, and equivalent training thresholds. `test_overlap_coverage_and_ties` checks exact duplicates, excerpts, disjoint intervals, ties, and threshold boundaries against direct unigram counts. `test_excerpt_excludes_source_at_all_orders` compares per-token costs with an index rebuilt without the source document, using the original gates at orders 1, 2, 3, and infinity, with both cache settings and index widths.

`test_high_branching_and_shared_source_excerpts` scores 19-token excerpts starting at 18 consecutive positions in a single document with 80 distinct successors of token 0. It compares each token cost with an index rebuilt without the source, retaining the original gates.

**`test_unbounded_training_walk_and_refits`**

On a corpus with empty documents, duplicate documents, and a long repeated pattern, check unbounded training totals with the prefix cache against `bits(docs, loo=1, cache=True)` both after fitting and after reloading. For the base model, compare batched and individual `delta_bits(..., exact=True)` calls for one split and one merge.

**`test_finite_top_counts_across_orders_and_loo_bins`**

Every document has the form `[0, 1, y]`, so the contexts `[1]` and `[0, 1]` have identical successor counts. Query orders two, three, and two in turn and check the last token's cost against direct counts. Leaving out a document reduces the row totals from 5, 33, and 257 to 4, 32, and 256, covering all three bin boundaries.

**`test_document_order_invariance`**

Shuffle 60 training documents with seeds 101, 202, and 303 and refit with four threads. Maximum absolute differences from the original fit must be below $`10^{-13}`$ for the base parameters and $`10^{-12}`$ for the prefix-cache parameters. On ten evaluation documents, the unbounded total for each mode must differ by less than $`10^{-10}`$ bits. Shuffling preserves document boundaries and the tokens within each document.

### 2.3 Generation and sampling checks

**`test_gen_sampling_and_validation`**

For greedy generation, start from two prefixes and check each new token against `argmax(ntp(prefix))` before appending it. This covers 32 steps per sequence for both modes and the five orders in Section 2.1.

For sampling, fix a prefix and draw one token for each of 10,000 seeds per setting. Let $`\hat p_w`$ be the empirical frequency and $`p_w`$ the `ntp()` probability. At unbounded order with `temperature=1`, total variation distance must satisfy $`\frac{1}{2}\sum_w \vert\hat p_w-p_w\vert\lt0.03`$. The test also checks replay with a fixed seed, different sequences for two chosen seeds, inclusion of the first `eos_token`, `max_tokens=0`, and argument validation. Both `ntp()` and `gen()` must reject `str` and `bytes` prefixes, including empty strings and byte strings.

## 3. Perturbation

### 3.1 Numerical check of a unigram replacement

Let $`\Delta`$ be the total bits after rewriting minus the total before. Use `docs = [[0, 2], [0, 1]]` and `vocab_size=3`. Split `2` into `0, 1`. At order one with leave-one-out scoring, each document supplies the counts for predicting the other.

**`test_order1_closed_form_analytical_exactness`**

With smoothing fixed at $`10^{-4}`$, write the unigram probability as $`(10000c_w+1)/(10000N+3)`$, where $`N`$ counts tokens in the other document. Let $`a=1/20003`$, $`b=10001/20003`$, $`c=20001/30003`$, and $`d=1/3`$. Multiply the probabilities at all positions in each document:

| Document scored | Before | After | Ratio (after / before) |
| :--- | :--- | :--- | ---: |
| First: `[0, 2]` becomes `[0, 0, 1]` | $`ba`$ | $`b^3`$ | $`b^2/a`$ |
| Second: `[0, 1]` | $`ba`$ | $`cd`$ | $`cd/(ba)`$ |

$$
\Delta=-\log_2\left(\frac{b^2}{a}\cdot\frac{cd}{ba}\right)=-\log_2\frac{20001\cdot20003}{9}\approx-25.405788.
$$

The second document contains no `2`, yet the counts used to predict it have changed. Scoring just the first document would miss about 13.118 bits saved. Both `exact=False` and `exact=True`, as well as the difference in training totals before and after `replace()`, must match this calculation within $`10^{-12}`$ bits. See the [unigram count formula](../docs/perturbation_en.md#41-unigram-count-formula).

**`test_unigram_nonoverlapping_counts`**

Apply each rule to a separately loaded model and compare the change in `train_bits(order=1)` with the batched result. Test both `loo` and both `exact` settings, covering vocabulary expansion, duplicate rules, matches spanning document boundaries, and overlaps. For example, `[0, 0]` occurs four times in a run of five zeros, but `replace()` can make only two left-to-right replacements. Each delta must agree within $`10^{-12}`$ bits.

**`test_unigram_loo_across_batches`**

A batch of 1,025 distinct merges, one split and one duplicate crosses the 1,024-rule boundary for multi-token matches. The reference recomputes each leave-one-out probability directly from the rewritten documents. Both `exact` settings must agree within $`10^{-11}`$ bits.

### 3.2 Validation of recalibration and fast estimation

To check count updates, the reference rebuilds the index on the edited corpus and retains the original gates. To check `exact=True`, the reference also recalibrates. Correlation and sign agreement thresholds are regression criteria for the specific cases below. See [Benchmarks §4.2](../docs/benchmarks_en.md#42-checking-48-individual-rules) for errors on corpus data.

**`test_bigram_delta_matches_fixed_gate_rebuild`**

For order 2, apply each of four rules with `bytes.replace()` in each document. Rebuild the index, copy both gate arrays from the original model and rescore. Repeat on a single thread with an extra document containing all 256 bigrams over a 16-token vocabulary to exercise table growth and count restoration between documents and rules. Under both `loo` and `cache` settings the shared-count delta must match within $`10^{-10}`$ bits.

**`test_wide_cross_document_depth`**

A suffix state can represent several match depths. In a 64-bit index, construct a state spanning a document boundary and change only its maximum physical length in the overflow table to values near $`2^{32}`$. The within-document suffixes, followers and counts stay the same. Split and general replacement deltas must match bit for bit.

**`test_delta_bits_sign_and_refit_agreement`**

Apply `[20] → [1, 2]` to 80 synthetic documents. In each mode, use `replace()` on a separate model and subtract the original `train_bits()` from the new total. The difference must agree with `delta_bits(..., exact=True)` within $`10^{-8}`$ bits. Both paths use unbounded order, `loo=1`, and one thread.

Next use a batch of 20 splits:

- Both modes compare the default with explicit `exact=False`, check the `delta_bpb()` denominator, and compare one- and four-thread fast results with an absolute tolerance of $`10^{-3}`$ bits.
- Against fixed-gate scoring at order 364, Pearson correlation must exceed 0.95 and at least 85% of split decisions based on $`\Delta\lt0`$ must agree. Against recalibration with `exact=True`, correlation must exceed 0.85, with decision agreement of at least 85% for the base and 75% with caching.
- At order one, check the first four rules for both values of `loo` and `exact`. The default must match `cache=False` exactly. With caching, batch and individual results must differ by less than $`10^{-11}`$ bits.

**`test_perturb_single_batch_and_shuffle`**

Compare a batch against separate calls for each rule on one thread. The maximum absolute difference must be zero. Use eight rules (including two splits containing the source on the right), testing `loo=1` with caching off and both `loo` values with caching on, at orders one and infinity. Refitting on three document permutations must change deltas by less than $`10^{-12}`$ bits. A separate case uses two documents totaling 23 bytes to exercise two-occurrence states. Reversing the documents or inserting empty ones must preserve the fast estimates within the same tolerance in both modes.

**`test_frequent_row_thread_stability`**

Repeat a token every third position in 160 documents of 768 tokens each so a few rows receive many updates. Load the same model with one and four threads and compare the unbounded fast deltas for 512 splits. The absolute tolerance is $`10^{-3}`$ bits and the relative tolerance is $`3\times 10^{-5}`$.

**`test_private_predecessor_thread_stability`**

Merging `[2, 3]` into `[5]` removes a predecessor of `[1, 2]` found only in the document containing the match. On each of two corpora, compare the fast deltas from the same model with one and two threads to an absolute tolerance of $`10^{-4}`$ bits. The two-thread estimate and the fixed-gate rebuild must also agree on whether the merge saves bits.

**`test_nonoverlapping_window_coverage`**

Select disjoint occurrences of `[0, 3, 0]` from left to right in a periodic sequence. Move `[1, 2]` from just past the last valid window two positions further right. The difference between deltas for two rules that swap only these destination tokens must stay constant. Extending the window for a skipped match would omit the global contribution of `[1, 2]` at its first placement. Test both index widths with caching on and off.

**`test_document_start_coverage`**

Test a multi-token source covering all or some document starts. Equal-length renames isolate the numerator from changes in length, including a zero count after exclusion. For two identical documents with both starts covered, also test merges into an existing ID and a new ID. Compare both index widths and all three unbounded fast paths with independent rebuilds.

Also shorten `[1, 2, 1]` to `[1]` after the first token. Check the log ratio of the document-start denominators with an empty training fold, unequal lengths and unmatched documents.

**`test_general_internal_support`**

Use pairs of identical documents with repeated source tokens. When the entire document becomes 2 to 256 copies of a single token, the continuation base has two incoming edges and every nonempty higher-order row has only this follower. The initial empirical cost provides a lower bound. Adding the continuation base costs for all other positions gives an upper bound. Compare shared bigrams, permutations and newly introduced internal edges with fixed-gate rebuilds.

**`test_long_chain_adjoint_capture`**

Check fast perturbation attribution on long runs. On a 151-token run, combine a full layer-by-layer replay with the document-start cost changes computed independently from per-document counts and lengths, then compare sparse and dense batches on runs of 96 and 301 tokens across both index widths and all three fast scoring paths. The absolute tolerance is $`10^{-6}`$ bits.

**`test_rounded_unit_probability_keeps_row_credit`**

Five documents share a 1,024-token block, long enough for a final-token probability to round to 1. Replace one token midway through the block with each document's first token, leaving 512 shared tokens. With the same gates, check that the final-token cost rises from below $`10^{-15}`$ to above $`10^{-14}`$ bits while the fast delta for `[1] → [2, 3]` changes by at most $`10^{-8}`$ bits.

**`test_split_overlapping_row_feedback`**

Use a long single-token run, an interrupted three-token period, and a run padded with 100,000 unrelated tokens. Independently rebuild the edited corpus and install the original 408 gates to compute the full bit difference. In a mixed batch, the flagged split and its duplicate must match this reference, and the other rules must match separate evaluation. Both cache modes use an absolute tolerance of $`10^{-8}`$ bits. A separate case reverses the training documents with exclusion disabled and checks that the split delta agrees within $`10^{-10}`$ bits when the local row has no recorded overlap.

**`test_sparse_dense_frequent_row_parity`**

Insert periodic high-frequency tokens in 500 documents of 1,024 tokens each (`V=4,096`). Start with 12 splits for a sparse batch ($`12\times 24\lt V`$) and append 168 rules for a dense batch ($`180\times 24\ge V`$). Use one and four threads for three `(loo, cache)` settings: `(1, False)`, `(1, True)`, and `(-1, True)`. For the first 12 rules, compare sparse against dense and one thread against four, with relative tolerance $`10^{-6}`$ and absolute tolerance $`10^{-4}`$ bits.

**`test_rule_buffers_and_validation`**

A generator reuses the same pair of arrays for successive rules. Compare its results against ordinary lists, including strided slices, different byte orders, long sequences, duplicates, empty batches, and the sign of zero deltas. Check that empty sides, invalid token IDs, and offset overflow raise errors.

**`test_delta_bits_self_containing_dup_and_long_rules`**

Test the unbounded base. Splits whose right side contains the source stay on the fast path; values must be finite and correlate with `exact=True` above 0.90. A batch containing a 260-token right side falls back to recalibration, and the maximum absolute difference from `exact=True` must be below $`10^{-10}`$ bits. For splits into two identical tokens, correlation between fast estimates and recalibration must exceed 0.90. The batch with a 64-token right side is checked for finite values only. See the [dispatch table](../docs/perturbation_en.md#14-evaluation-paths-for-rule-batches).

**`test_order1_independent_cache_and_fast_perturb`**

On 80 bursty topic documents of length 90 (`V=96`), verify the independent unigram prefix cache and its fast perturbation path (`dispatch_unigram_cache_gains`):

- Check that `cache_params` has 324 finite gates in $`(0, 1)`$ and that its trailing 11 independent `order=1` gates differ from the higher-order unigram-level gates.
- Verify `ntp()` versus `bits(..., token_wise=True)` parity within $`10^{-12}`$ bits at `order=1, cache=True` as well as isolation at `order=2` and `'inf'`, and confirm `cache=True` lowers `order=1` LOO training bits on bursty documents.
- For 20 splits at `order=1, cache=True` under both `loo` values, the default and explicit `exact=False` deltas must differ by less than $`10^{-11}`$ bits. Pearson correlation between fast and `exact=True` deltas must exceed 0.99, and at least 95% of signs must agree.

Also expand each token of `[0, 0]` into 256 copies of `0` or 256 copies of `1`. The training fold is empty and each nonempty prefix has one type. Compute the cost of the 510 additional positions directly from the unigram gates to check the multiplicity limit for repeated pieces and self-containing splits.

**`test_general_prefix_and_source_support`**

Use sources with several distinct predecessors. In the first corpus, shorten a sequence to its proper prefix. In the second, insert a token before every occurrence of the source. With either index width and with caching on or off, the fast estimate, full fixed-gate score difference and refit delta must all be negative in the first case and positive in the second. Repeating the initial token of eight singleton documents also checks that local replay and the global numerator correction do not count the same change twice.

**`test_general_prefix_followers`, `test_general_right_count_coverage`**

Contract three or four consecutive `0` tokens to a proper prefix of at least two tokens. Check base-model follower counts for contexts crossing the new boundary at different offsets. Then batch expansions or merges with the same source, leaving the right-hand token with a positive or zero count after exclusion. Check that local replay and global correction account for each change once across all three unbounded fast paths. Both tests compare against order-8 fixed-gate rebuilds with an absolute tolerance of $`10^{-10}`$ bits.

**`test_general_full_target_right_context`, `test_general_adjacent_matches_have_one_boundary`**

For contractions to a proper prefix, test matching and nonmatching right neighbors and overlapping prefixes and suffixes. Each base estimate must be within 3 bits of fixed-gate rescoring. For matches separated by zero, one or two tokens, construct corpora where editing each block or the whole span gives equivalent base deltas, with absolute tolerance $`10^{-10}`$ bits.

**`test_split_cache_boundaries`**

Split a token into two or three pieces in a single document. Cover left and right neighbors, adjacent matches and repeated pieces. Also check that later pieces use the cache when every original document contains at most one token. Compare both index widths to fixed-gate rebuilds with an absolute tolerance of $`10^{-10}`$ bits.

**`test_cache_replay_changed_suffix_rows`**

Leaving out the only document gives a uniform global base. Four cases isolate cache replay: repetition within a shared prefix, contraction to a proper prefix, a single-token expansion containing the source, and an affected transition beyond the right window. Each cached estimate must be within 0.2 bits of fixed-gate rescoring. Two consecutive matches of `[0, 1, 1] → [0, 1, 0]` also test the transition from one to two distinct successors of a shared prefix, with an absolute tolerance of $`10^{-10}`$ bits.

**`test_general_replacement_perturbation`**

On 120 synthetic documents of length 150 (`V=80`), verify the unbounded unified general replacement perturbation path covering $`2\to 1`$ new-ID and in-vocab merges, $`3\to 1`$, $`2\to 2`$ equal-length edits, $`2\to 3`$ expansions, $`1\to 1`$ bijective renames and merges, $`1\to 2`$ new-ID splits, and self-overlapping rules `aa -> V`. Across both modes, assert finite outputs, batch-versus-single invariance within $`10^{-11}`$ bits, 1-thread versus 4-thread agreement within $`10^{-3}`$ bits, and Pearson correlation above 0.90 against `exact=True`.

**`test_mixed_split_and_general_batch_invariance`**

Mix 10 in-vocab split rules and 7 merge/general $`p\to q`$ rules in a single `delta_bits()` call across both modes. Verify that the mixed batch matches running the split and general batches separately within $`10^{-11}`$ bits on one thread. Interleave both rule types in a seeded permutation and check the output order. The absolute tolerance between one and four threads is $`10^{-3}`$ bits.

### 3.3 Boundary cases and corpus evaluation

With an empty training fold the base distribution is uniform, while the prefix cache can still use local counts. If the corpus contains just `[0, 1, 2]` and the vocabulary has four entries, each token costs 2 bits under leave-one-out base scoring. Merging `[0, 1]` into `[3]` saves 2 bits; replacing it with `[3, 2]` leaves the total unchanged. `test_general_empty_training_fold` uses an absolute tolerance of $`10^{-12}`$ bits.

Other general replacement cases cover shared boundaries between consecutive matches, the complete right context, distinct new successors, and priors after vocabulary growth. To evaluate pruning, compare BPB on the same source text with the same byte count and report original bytes per token separately. See [Perturbation](../docs/perturbation_en.md) and [Benchmarks](../docs/benchmarks_en.md).

## 4. Model files

### 4.1 Consistency across save and load

**`test_joint_training_and_save_after_replace`**

At document starts (empty or single-token documents, `ntp([])` and `gen([], max_tokens=1)`), both modes give identical results. After loading, check that `train_bits()` agrees with `bits(docs, loo=1)` to ten decimal places at orders 6 and 7 with `cache=True`. Saving to the same path must preserve the file byte for byte. For a corpus of empty and single-token documents, load the model, lengthen a document with `replace()`, save immediately and compare the result after loading to a fresh fit.

**`test_save_load_roundtrip`**

Save to a 250-byte filename, then load with `verify=False` and `verify=True`. A path containing a null byte must raise `ValueError` on both save and load and leave the original file intact. Using a directory as the target forces a failed replacement; the writer must clean up its temporary file.

Vocabulary size, training token count, and all 408 parameters must match after loading. For both modes, evaluation totals must differ by less than $`10^{-11}`$ bits and leave-one-out training totals by less than $`10^{-10}`$ bits.

Compare `ntp()` and seeded `gen()` results elementwise in both modes. Check `delta_bits()` at orders 1, 2 and infinity. The parallel unbounded fast estimate uses an absolute tolerance of $`10^{-5}`$ bits; the other comparisons, including unbounded refits, use $`10^{-10}`$ bits.

**`test_parameter_section_and_recalibration`**

Read the 84 normalized gates from the start of the parameter section, multiply by 1, 2, or 3 according to the count bin, and compare element by element with `base_params`. The remaining 324 doubles are cache gates. The first 313 cache gates together with the base make 397 for higher orders; the last 11 serve the independent unigram cache. Set each cache block to 0.25 in turn and verify that only the corresponding orders change their scores.

On a corpus with 220 vocabulary entries, compare `train_bits()`, `bits(docs, loo=1)`, and summed token costs in both modes. After reloading, check the parameters and scores for the first eight documents. Merge an observed bigram, then check that the cache parameters change on this corpus and that both modes give finite, positive totals.

### 4.2 File corruption and load-time validation

**`test_corrupted_agm_files_raise_value_error`**

Default loading must raise `ValueError` in nine cases: empty and very short files, wrong magic (other than `ANYGRAM2`), invalid format version (other than `2`), two truncations, a zero vocabulary size, a zero state count, and a zeroed schema tag.

**`test_verify_blocks_downgrade_and_section_table_tampering`**

Start with a valid model file and vary one field at a time to separate structural checks from checksum verification:

| Change | Expected behavior in the test |
| :--- | :--- |
| Clear the checksum flag | Default loading succeeds; `verify=True` rejects it |
| Change the format version to 0, 1, 3, or 5 and clear the checksum flag | Both modes reject it |
| Flip a bit in the middle of the file | `verify=True` rejects it |
| Set the unigram smoothing marker in the header to 0.5 | Both modes report that a refit is required |
| Introduce a suffix-link self-loop, tampered edge/layout flags, swapped offsets, overlapping sections, duplicate tags, misalignment, or an invalid section count | Default loading rejects it |
| Append an unknown section and adjust the directory | Default loading skips an optional section and rejects a required one |

**`test_convert_v1`**

The 0.2.0 loader rejects 0.1.3 `ANYGRAM1` files. The [converter](../tools/convert_v1.py) is tested with 2- and 4-byte token streams, 64-bit layouts, empty documents, protection against concurrent file creation and dangling symlinks, and damaged inputs. Compare the converted model against a direct `fit()` for both parameter arrays, evaluation and leave-one-out training totals, and next-token probabilities in both modes. The converter must reject unigram-only files that store just token frequencies.

**`test_schema_and_required_parameters`**

`ANYGRAM2` format version `2` has a 128-byte header and 24-byte directory entries. Header bytes `80..87` are written as zero. Default loading ignores their value and saving again restores zeros. Editing these bytes must trigger a checksum mismatch with `verify=True`.

Section `0x200` must contain 408 doubles. Corrupting the `F408` schema, reserved flag bits, header bytes `112..127`, parameter tag, width or count, or removing the entire section must raise `ValueError` under both `verify` settings. Test both inclusive endpoints for base and cache gates, reject nonfinite and out-of-range values, and detect in-range edits with `verify=True`. See the [file format](../docs/implementation_en.md).

## 5. Interfaces and concurrency

### 5.1 Model and input boundaries

`TestCoreAPI` checks the Python interface. If the same data scores differently in two representations, first check how many documents `_pack()` found and what lengths it assigned.

| Test | What it checks |
| :--- | :--- |
| `test_version_and_model_properties` | Version (`0.2.0`), public names, read-only `vocab_size` and `total_tokens`, and finite `base_params` of shape `(7, 4, 3)`. |
| `test_public_api_signatures` | Argument order on ten public methods. Scoring, prediction, generation, and perturbation default to `cache=False`; saving uses `save(path)`. |
| `test_constructor_validation_unfitted_and_freed_errors` | Constructor arguments and the range of `n_threads`; parameter access, scoring, prediction, edits, perturbation, and saving raise `RuntimeError` before fitting and after `free()`. |
| `test_single_vocab_empty_corpus_and_repeated_expanding_replace` | An empty corpus with explicit vocabulary yields a uniform distribution. A one-entry vocabulary costs zero bits. Successive edits grow the vocabulary from 4 to 5 to 8, with match and token counts checked. |
| `test_pack_edge_cases_int32_zero_copy_loo_and_bpb` | A tuple of lists denotes two documents; a pair of 1D NumPy arrays denotes `(flat, lengths)`. `np.shares_memory` checks buffer reuse for contiguous `uint32` and nonnegative `int32` arrays. Other cases cover negative IDs, `loo` types, and `byte_lens`. |
| `test_matrix_inputs_and_alignment` | Check matrix rows, strides, empty rows, byte order, alignment, and buffer reuse. |
| `test_validation_before_consuming_inputs` | Reject invalid options before advancing iterators. Check NumPy scalar types and mixed Boolean IDs. |

### 5.2 Threads and processes

**`test_concurrent_parameters_save_and_bits`**

Run two successive groups of threads against the same model, with three iterations per thread:

1. Eight Python threads divide the work of reading gate parameters, saving, scoring, and evaluating perturbations. A Python `RLock` guards native calls on the same instance.
2. After the first group finishes, six threads call `ag_cache_params`, `ag_save`, or `ag_bits` directly through the C interface. Each `join()` has a timeout of 60 seconds. Files produced by both groups are reopened with `verify=True` and scored.

**`test_fork_after_pool_warmup_does_not_deadlock`**

The parent fits and scores with four threads before using `fork`. The child fits its own model, scores documents, and evaluates a batch of splits. The parent waits up to 30 seconds. Python 3.12 may emit a `DeprecationWarning` for `fork` in a multithreaded process. For multiprocess applications, each worker can load the model independently; see [resource management](../docs/implementation_en.md#62-memory-sharing-and-concurrency-control).

### 5.3 Compilation and bindings

**`test_binding_readonly_fallback_flock_and_shlex_cxx`**

Make a temporary package directory read-only and verify that the compiler uses `$XDG_CACHE_HOME/any-gram`. Append `-O3` to the compiler command and check `20 + 22 = 42` in a subprocess so the shared library is released before cleanup. On platforms with `fcntl`, a separate test simulates `flock` returning `ENOLCK` and links the existing library to the new cache path.

The test requires a user subject to the read-only directory permissions and a temporary filesystem that permits loading shared libraries.

**`test_bytepiece_trainer_callbacks`**

Exercise the BytePiece 1.0.1 and 1.0.2 trainer callbacks using `ag_fit_trainer` to create a handle and `ag_free(void*)` to release it. At orders 1, 3, and infinity, combine `loo` values `-1`, `0`, `0.5`, and `1` with both modes:

- Compare the total and per-token costs from `ag_score_ex` with `train_bits()` and `bits(..., token_wise=True)`. The left and right gains from `ag_score_delete_words_ex` must sum to `-delta_bits()` and counts must equal training frequencies. Candidates include a duplicate and an unseen token.
- `options=0` selects the base and `options=1` enables the prefix cache. The direct callbacks `ag_score_loo` and `ag_score_delete_words` omit the final `options` argument. Their return values, token costs, left and right gains, and counts must match the corresponding extended calls with `0` exactly.
- The extended callbacks reject every other option, tested with `-1`, `2`, `3`, `4`, and `256`. Both interfaces must reject negative orders, nonfinite `loo` values or thresholds above one, and invalid split offsets.

**`test_c_abi_null_pointers_and_exports`**

Compare the exported `ag_*` declarations in the C++ source with all 18 bound symbols and check their arities. The two gate counts must be 84 and 324. Exercise null-pointer checks for all ten error-returning functions. Invalid IDs and missing document lengths must raise `ValueError` and preserve the training score.

## 6. Native checks

This optional check requires Linux and the corresponding GCC runtime libraries. Save the code as `smoke.cpp` in the project root. It includes the C++ engine directly. The program checks bucket sorting with empty shards in a nested parallel call. It then scores the same model on two threads, checks the perturbation value from §3.1 and releases the handle.

```cpp
#include <cassert>
#include "any_gram/_core.cpp"

int main() {
    ag::parallel_for(2, 2, [](size_t, size_t, int) {
        std::vector<uint32_t> order;
        ag::PerturbTurboBase<uint32_t>::parallel_bucket_sort_desc(
            16384, 2, 1, [](size_t i) { return i; }, order);
        assert(order.size() == 16383);
        for (size_t i = 0; i < order.size(); ++i) assert(order[i] == 16383 - i);
    });

    const uint32_t ids[] = {0, 2, 0, 1}, lengths[] = {2, 2};
    ag::Session* model = nullptr;
    assert(!ag_new(ids, lengths, 2, 3, 2, &model));

    auto score = [&] {
        double bits = 0;
        assert(!ag_bits(model, ids, lengths, 2, 0, -1.0, true, nullptr, &bits));
        assert(std::isfinite(bits));
    };
    std::thread worker(score);
    score();
    worker.join();

    const uint32_t rule[] = {2, 0, 1}, offsets[] = {0, 1, 3};
    double delta = 0;
    assert(!ag_delta_bits(model, rule, offsets, 1, 1, 1.0, false, true, &delta));
    assert(std::abs(delta + std::log2(20001.0 * 20003 / 9)) <= 1e-12);
    ag_free(model);
}
```

**Memory and undefined behavior.** Build with AddressSanitizer and UndefinedBehaviorSanitizer, enabling leak detection at runtime:

```bash
g++ -O0 -g1 -std=c++17 -pthread -fno-omit-frame-pointer -I. \
    -fsanitize=address,undefined smoke.cpp -o smoke-asan
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./smoke-asan
```

**Thread access.** Build a separate ThreadSanitizer executable to check accesses during the concurrent scoring run:

```bash
g++ -O0 -g1 -std=c++17 -pthread -fno-omit-frame-pointer -I. \
    -fsanitize=thread smoke.cpp -o smoke-tsan
TSAN_OPTIONS=halt_on_error=1 ./smoke-tsan
```

On success each executable exits with status 0 and no output. These checks cover the native calls exercised by `smoke.cpp`. Section 1 runs the suite that covers Python argument validation, file round trips, and child processes.
