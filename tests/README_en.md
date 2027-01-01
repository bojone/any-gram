[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · [Tools](../tools/README_en.md) · [Changelog](../docs/CHANGELOG_en.md) · **Tests** &nbsp;|&nbsp; [中文](README.md)

# Test suite and validation methods

Given a prefix, `ntp()` predicts the probability of a token and `bits()` measures the cost of appending it. How should the two results agree? If we split that token in two, which documents change their scores? The any-gram 0.2.0 tests start with a prediction at one position and work up to whole documents, batches of replacements and scores after reloading a model.

[Run the tests](#1-run-the-tests) · [Find a test](#test-classes-and-coverage) · [Per-token scoring](#21-consistency-of-next-token-probabilities-and-token-losses) · [Check a delta by hand](#31-numerical-check-of-a-unigram-replacement) · [Save and load](#4-model-files) · [Interfaces and concurrency](#5-interfaces-and-concurrency) · [Native checks](#6-native-checks)

## 1. Run the tests

Run these commands from the repository root containing `pyproject.toml`. The unit tests use Python 3.8+, NumPy, the standard library's `unittest` module and a C++17 compiler. They generate corpora locally and use the initialization recipe bundled with the source.

```bash
python3 -B -m unittest discover -s tests -v
python3 -B tests/check_docs.py
```

The [unit test suite](test_any_gram.py) has 9 classes and 91 cases. A complete pass ends with `Ran 91 tests` and `OK`. To run one class or case, pass a class name or `ClassName.method_name` after the script name. These commands run the scoring tests and the worked example in [Section 3.1](#31-numerical-check-of-a-unigram-replacement), respectively:

```bash
python3 -B tests/test_any_gram.py TestScoring
python3 -B tests/test_any_gram.py TestPerturbation.test_order1_closed_form_analytical_exactness
```

**What affects coverage?** The wheel includes the compiled engine. The suite also builds a binding fixture and a helper for learning initial values. Use `CXX` to select the compiler. On Windows, run from an MSVC x64 Developer Command Prompt. The temporary filesystem must allow shared libraries to load. Windows skips `fork` and simulates the dangling-link existence check when symlink privileges are unavailable. The file-lock failure simulation runs only where `fcntl` is available. Check the `unittest` skip count when reviewing coverage.

**Documentation only.** [`check_docs.py`](check_docs.py) uses only the Python standard library. It checks math markup, relative links and anchors, translation pairs, Python and C++ examples, source section references, versions and native function names. It also compares numbers cell by cell in the bilingual benchmark and engine tables, then checks mixed BPB, cache reductions, perturbation errors and agreement counts against the CSVs. It verifies the engine scores, split metrics and order curves in the corresponding figures. Two checks tie the documentation directly to the tests and API:

- Count the `test_` methods in `test_any_gram.py` and compare the count with the number in `Ran 91 tests` in each test manual. The table below breaks down the total by class.
- Check the parameter tables in both guides: `base_params` must be `float64[7, 4, 3]` and `cache_params` must be `float64[324]`. The checker also examines parameter array names and any stated dimensions throughout the documentation. [Section 4.1](#41-consistency-across-save-and-load) shows how to convert stored normalized gates to the discounts exposed by the API.

After moving C++ sections, run `python3 -B tests/check_docs.py --sync-links` to refresh the Section Map in `_core.cpp` and source line links in both implementation guides before checking the documentation.

Run the examples to verify numerical output and inspect the rendered pages to check figures and equation layout.

### Pre-release checks

1. Run the commands above from the source tree. Also run `ANY_GRAM_FORCE_64=1 python3 -B -m unittest discover -s tests -v` to exercise the wide index. See [Benchmarks §2.2](../docs/benchmarks_en.md#22-large-corpora-and-index-widths) for index selection on large corpora.
2. The [workflow](https://github.com/bojone/any-gram/blob/main/.github/workflows/build_wheels.yml) checks the documentation and native core, then validates the source distribution with `twine`. Pull requests install and test that archive on Linux. Pushes to `main` test wheels on Linux, Windows and macOS with CPython 3.12. Manual runs and `vX.Y.Z` tag pushes run the [full platform matrix](../docs/implementation_en.md) on CPython 3.9–3.14 and audit the stable ABI.
3. `python -IB tests/check_wheel.py --bytepiece` checks the import path, package version and loaded extension. It exercises fitting, generation, split scoring and higher-order BytePiece training, then runs the benchmark script and the full unit suite. On Windows it initializes the MSVC environment as needed. The full matrix also installs the `cp38-abi3` wheel on Python 3.8 on both Linux architectures and runs the checks without `--bytepiece`. Linux x86-64 additionally builds and imports the extension using the 3.8 headers. See [Section 6](#6-native-checks) for native memory and thread checks.

### Test classes and coverage

| Question | Test class | Cases |
| :--- | :--- | ---: |
| How are all 408 gates and token costs checked independently? | `TestReference` | 1 |
| How do token costs give [totals, BPB and perplexity](#22-token-losses-and-aggregate-scores)? What changes after exclusion or shuffling? | `TestScoring` | 12 |
| Do [next-token probabilities](#21-consistency-of-next-token-probabilities-and-token-losses) explain the final token's cost and [sampling frequencies](#23-generation-and-sampling-checks)? | `TestNtpGen` | 2 |
| How many bits does a split or merge save? [Which reference should I use](#32-validation-of-recalibration-and-fast-estimation) for fast estimates? | `TestPerturbation` | 38 |
| Do [parameters and scores survive reloading](#41-consistency-across-save-and-load)? How does the loader handle [damaged and legacy files](#42-file-corruption-and-load-time-validation)? | `TestPersistence` | 9 |
| What happens when the same documents arrive in [different input formats](#51-model-and-input-boundaries)? | `TestCoreAPI` | 10 |
| How do [shared models, concurrent saves and child processes](#52-threads-and-processes) behave? | `TestConcurrency` | 4 |
| How can I check the [compilation cache and C ABI](#53-compilation-and-bindings)? Do BytePiece split deltas match Python? | `TestBindingAndCABI` | 3 |
| How can I independently check [long suffixes, tiny probabilities and calibration gradients](#24-numerical-limits-and-initialization)? | `TestNumericalStability` | 12 |

**Match two settings first.** The two modes below are the base model (`cache=False`) and the base model with the document-prefix cache (`cache=True`). `loo=-1` uses full training counts. On the training corpus, `loo=1` excludes one copy of the current document from the base counts. The cache can still use the prefix already read in that document. For an external query, `loo=1` requires an exact match or full coverage by spans unique to the same source document. See [document-level leave-one-out scoring](../docs/guide_en.md#22-document-level-leave-one-out-scoring).

**Read the comparison rule.** Exact equality, absolute tolerances and statistical tests answer different questions. Given absolute tolerance $`a`$ and relative tolerance $`r`$, `assert_allclose` compares each measured value $`x`$ with its reference $`y`$ using $`\lvert x-y\rvert\le a+r\lvert y\rvert`$. The thresholds below apply to the inputs and computation paths in each test.

## 2. Scoring and generation

**`TestReference.test_random_folds`** uses [reference.py](reference.py) to rebuild counts for each fold on five small corpora. Starting from the prior in `_core.cpp`, it independently calibrates 408 gates and compares them with the normalized gates recovered from public parameters. Holding the public gates fixed, it recomputes token costs at orders 1, 2, 4, 8, 18 and infinity with cache on and off and `loo=-1` and `loo=1`. Maximum absolute errors must be below $`10^{-11}`$ for both gates and token costs, the latter in bits.

### 2.1 Consistency of next-token probabilities and token losses

`ntp(prefix)` returns probabilities for all candidates at once. Append each candidate $`w`$ to the same prefix and read the last cost from `bits(..., token_wise=True)`. If the two paths agree, that cost should be $`-\log_2 p_w`$ bits. Set `loo=-1` when scoring so both paths use full training counts.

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

**Document-prefix cache: branching and match depth.**

- `test_prefix_cache_wide_branch_split` gives `[1, 2]` 40 distinct successors. At orders 2 and 3 and at unbounded order, convert the final costs for all 44 candidates back to probabilities and compare each with `ntp()`. A second case alternates orders on a base row with a shared long suffix and 40 successors to check that row reuse distinguishes raw and continuation counts.
- `test_prefix_cache_deep_suffix_disambiguation` uses a suffix of length $`n`$ (64, 95, 128 or 256) with two successors, `4` and `5`. Looking one token further left leaves only `4`. If $`p`$ is the order-$`n+1`$ distribution and $`g`$ is the new layer's retention gate, the new distribution is $`gp+(1-g)e_4`$, where $`e_4`$ assigns all mass to `4`. Check `ntp()` and the costs of candidates `4`, `5` and `6` at order $`n+2`$ and at unbounded order. Then compare 3 steps of greedy generation with repeated next-token argmax queries.

**`test_probability_distribution_normalization`**

A separate check uses per-token scores alone. For a fixed 12-token prefix, enumerate all 24 candidates and convert each final cost $`b_w`$ back to probability. In both modes, the absolute difference between $`\sum_w 2^{-b_w}`$ and 1 must be below $`10^{-12}`$ at orders 1, 2 and 4 and at unbounded order.

### 2.2 Token losses and aggregate scores

**`test_bits_train_bits_bpb_ppl_and_multi_order`**

Let $`b_i`$ be the cost in bits of token $`i`$, $`T`$ the token count and $`B`$ the original byte count. For a nonempty corpus, the same token costs determine total bits $`L`$, bits per byte (BPB) and perplexity (PPL):

$$
L=\sum_{i=1}^{T} b_i,\qquad \mathrm{BPB}=\frac{L}{B},\qquad \mathrm{PPL}=2^{L/T}.
$$

Inputs include an empty document, a one-token document and 120 repetitions of a single token. Check the shapes and finiteness of `base_params` and `cache_params`, then make three comparisons:

1. **Token costs and totals.** At orders 1, 2 and 5 and at unbounded order, combine both modes with `loo=-1` and `loo=1`. In each case, the sum of token costs must differ from the `bits()` total by less than $`10^{-9}`$ bits.
2. **Multiple and individual orders.** Enable the cache and query `[1, 2, 4, 'inf', 2]`. Check each result against a separate query, preserving the requested order and duplicates. For a batch whose longest document has 5 tokens, `[5, 6, 64, 'inf', 6]` takes only two calls to `ag_bits`.
3. **Totals and derived metrics.** Check `train_bits()` against `bits(docs, loo=1)`. Use the formulas above to recompute `bpb()`, `train_bpb()` and `ppl()` at unbounded order. Both BPB methods use an absolute tolerance of $`10^{-12}`$. An empty batch has total cost 0 and perplexity 1.

If only BPB differs, check that `byte_lens` sums to the original byte count. For discrepancies confined to training scores, match `loo` explicitly: `bits()` defaults to `-1`, `train_bits()` to `1`.

**Overlap thresholds.** `test_numeric_loo_contract` checks defaults, invalid values and equivalent training thresholds for the five scoring methods, plus the signatures and argument order of both perturbation methods. `test_overlap_coverage_and_ties` uses direct unigram counts to check exact duplicates, excerpts, disjoint intervals and ties. For example, a single source covers 3 positions in `[0, 1, 2, 8]`. A threshold of 0.75 excludes the source document; `np.nextafter(0.75, 1)` retains it.

`test_excerpt_excludes_source_at_all_orders` rebuilds the index without the source and retains the original gates. Depending on the threshold, use the full model or the rebuilt model as the reference. Check token costs at orders 1, 2 and 3 and at unbounded order, with both index widths and both modes. The absolute tolerance is $`10^{-12}`$ bits.

`test_high_branching_and_shared_source_excerpts` scores 19-token excerpts starting at 18 consecutive positions in a single document with 80 distinct successors of token 0. It compares each token cost with an index rebuilt without the source, retaining the original gates.

**`test_unbounded_training_walk_and_refits`**

Enable the document-prefix cache on a corpus with empty documents, duplicates and a long repeated pattern. After fitting and again after reloading, check the training total at unbounded order against `bits(docs, cache=True)` with an absolute tolerance of $`10^{-8}`$ bits. For the base model, compare batch and individual `delta_bits(..., exact=True)` calls for one split and one merge. The absolute tolerance is $`10^{-7}`$ bits and the relative tolerance is $`10^{-10}`$.

**`test_finite_top_counts_across_orders_and_loo_bins`**

Every document has the form `[0, 1, y]`, so the contexts `[1]` and `[0, 1]` have identical successor counts. Query orders two, three, and two in turn and check the last token's cost against direct counts. Leaving out a document reduces the row totals from 5, 33, and 257 to 4, 32, and 256, covering all three bin boundaries.

**`test_document_order_invariance`**

Shuffle 60 training documents with seeds 101, 202, and 303 and refit with four threads. Maximum absolute differences from the original fit must be below $`10^{-13}`$ for the base parameters and $`10^{-12}`$ for the prefix-cache parameters. On ten evaluation documents, the unbounded total for each mode must differ by less than $`10^{-10}`$ bits. Shuffling preserves document boundaries and the tokens within each document.

**`test_long_skewed_suffixes`** gives two documents a shared 270,000-token block of roughly 85% zeros and distinct final tokens. Two more documents end in 5,000 zeros each. Models fitted with 1 and 6 threads score the last 1,024 tokens of each document and the first 512 tokens of the block at orders 1, 6 and infinity. Token costs must be finite and agree within absolute and relative tolerances of $`10^{-12}`$.

### 2.3 Generation and sampling checks

**`test_gen_sampling_and_validation`**

For greedy generation, start from two prefixes and check each new token against `argmax(ntp(prefix))` before appending it. This covers 32 steps per sequence for both modes and the five orders in Section 2.1.

For sampling, fix a prefix and draw one token for each of 10,000 seeds per setting. Let $`\hat p_w`$ be the empirical frequency and $`p_w`$ the `ntp()` probability. At unbounded order with `temperature=1`, total variation distance must satisfy $`\frac{1}{2}\sum_w \vert\hat p_w-p_w\vert\lt0.03`$. The test also checks replay with a fixed seed, different sequences for two chosen seeds, inclusion of the first `eos_token`, `max_tokens=0`, and argument validation. Both `ntp()` and `gen()` must reject `str` and `bytes` prefixes, including empty strings and byte strings.

### 2.4 Numerical limits and initialization

**How can I bypass the training-corpus shortcut?** Append an empty document to the scoring batch. The input now differs from the full training corpus, while the original positions and their leave-one-out references stay the same. Comparing token costs isolates the shortcut. `TestNumericalStability` also constructs references by shortening prefixes or swapping token IDs.

| Test | How to verify the result |
| :--- | :--- |
| `test_reconstruct_p2_sep_prefix_duplicate_doc_loo_parity`, `test_loo_dead_suffix_chain_and_node_index_reuse` | Append an empty document to check two-occurrence states, duplicate documents, shared prefixes across documents and long chains of suffixes that disappear after exclusion. The absolute tolerance is $`10^{-10}`$ bits per token. |
| `test_loo_repeated_pair_blocks_across_sep`, `test_detect_own_corpus_oob_token_equals_vocab_raises` | Compare scores for `[a, b, a, b]` with two copies of the scores for `[a, b]`. Separately, an input ID equal to the vocabulary size must raise `ValueError`. |
| `test_tiny_loo_miss_keeps_base_and_cache_credit`, `test_implicit_tail_full_length_and_geometric_credit` | Long chains of misses must still affect both base and cache gates. Recompute the last gate $`g`$ from a geometric sum, then check that the probabilities of the same missed token after prefixes of length 128 and 64 have ratio $`g^{64}`$. |
| `test_repetitive_corpus_and_long_prefix_sampling` | Extrapolate from a prefix of length 512 to 4,000 and check the probability floor. Scale the short prefix's sampling temperature by the ratio of log probabilities. Compare the draws for 32 seeds with those for the long prefix at temperature 1,000. |
| `test_loo_lightweight_rename`, `test_unigram_cache_loo_numerator_and_zero_owner_accuracy` | Renaming a token to an unused ID within the vocabulary should give zero delta at order 3 under leave-one-out scoring. For the unigram cache, compare split deltas at fixed and recalibrated gates and check the effect of thread count. |
| `test_cache_match_history_and_split_octaves`, `test_cache_bridge_self_containing_rule_finite_and_stable` | Swap two new tokens to cancel common costs, then recompute the remaining terms from match history and depth bins. For rules containing the source on the right, require finite deltas and agreement between batch and individual results. |

**How can I check the calibration gradient?** `test_meta_init_one_step_and_pullback` first verifies the seed, vocabulary and output digests and the task ranges in the [recipe](../tools/README_en.md#reproducing-the-built-in-table). It then runs two checks on a synthetic task:

1. **Forward pass.** Compare 408 calibrated normalized gates and 3 losses on the held-out set with the public API. Average over orders 2 through 7 and unbounded order for the base model and the cached model separately. The third loss evaluates the unigram cache alone. Here `loo=-1` and `valid_bytes` is omitted, so losses are in bits per token.
2. **Backward pass.** Choose one direction in each group of 84, 313 and 11 gates. Check the directional derivative of the sum of losses by central differences with step size $`10^{-5}`$ and absolute tolerance $`10^{-7}`$. At attribution sign changes, check the one-sided derivative on the selected branch. Other checks cover quantization and updates at the boundaries and validation of `valid_bytes`.

## 3. Perturbation

### 3.1 Numerical check of a unigram replacement

Let $`\Delta`$ be the total bits after rewriting minus the total before. A rule saves bits when $`\Delta\lt0`$. In a batch, `delta_bits()` evaluates each rule separately against the same original corpus. Use `docs = [[0, 2], [0, 1]]` and `vocab_size=3`. Split `2` into `0, 1`. Under document-level leave-one-out scoring with the unigram base model, each document supplies the counts for predicting the other.

**`test_order1_closed_form_analytical_exactness`**

With smoothing fixed at $`10^{-4}`$, if the other document has $`N`$ tokens and $`c_w`$ occurrences of $`w`$, the probability of $`w`$ is $`(10000c_w+1)/(10000N+3)`$. Let $`a=1/20003`$, $`b=10001/20003`$, $`c=20001/30003`$, and $`d=1/3`$. Multiply the probabilities at all positions in each document:

| Document scored | Before | After | Ratio (after / before) |
| :--- | :--- | :--- | ---: |
| First: `[0, 2]` becomes `[0, 0, 1]` | $`ba`$ | $`b^3`$ | $`b^2/a`$ |
| Second: `[0, 1]` | $`ba`$ | $`cd`$ | $`cd/(ba)`$ |

$$
\Delta=-\log_2\left(\frac{b^2}{a}\cdot\frac{cd}{ba}\right)=-\log_2\frac{20001\cdot20003}{9}\approx-25.405788.
$$

The second document contains no `2`, yet the counts used to predict it have changed. Scoring just the first document would miss about 13.118 bits saved. Both `exact=False` and `exact=True`, as well as the difference in training totals before and after `replace()`, must match this calculation within $`10^{-12}`$ bits. See the [unigram count formula](../docs/perturbation_en.md#41-unigram-count-formula).

**`test_unigram_nonoverlapping_counts`**

Reload the same saved model for each rule and compare the change in `train_bits(order=1)` after replacement with the batch result. Test both values of `exact` across vocabulary expansion, duplicate rules, document boundaries and overlaps. A merge cannot cross a document boundary. In a run of 5 copies of `0`, `[0, 0]` occurs 4 times but `replace()` can make only 2 left-to-right replacements. Each delta must agree within $`10^{-12}`$ bits. A separate check uses the number of disjoint matches to test for overflow in the rewritten document length.

**`test_unigram_loo_across_batches`**

One batch of 1,025 distinct merges, a split and a duplicate checks vocabulary growth and the placement of duplicate results. The reference recomputes each leave-one-out probability directly from the rewritten documents. Both `exact` settings must agree within $`10^{-11}`$ bits.

### 3.2 Validation of recalibration and fast estimation

**Which reference should I use?** Fix the original corpus, rule, order and `cache`. Apply the rule independently to each document and check the result in two stages:

| Effect to measure | Reference | How to obtain it |
| :--- | :--- | :--- |
| Changes in counts and contexts | Frozen-gate delta $`\Delta_{\mathrm{fix}}`$ | Rebuild the index on the edited corpus. `_fixed_gates` copies parameter section `0x200` from the original file, retaining all 408 gates. Rescore the entire corpus and subtract the original total. |
| The combined effect of editing and recalibration | Refit delta $`\Delta_{\mathrm{refit}}`$ | Apply `replace()` to a separate model and use the difference in `train_bits()` to check `exact=True`. The unigram base model admits the direct count formula in Section 3.1. |

For a fast estimate $`\widehat\Delta`$, the difference $`\Delta_{\mathrm{fix}}-\widehat\Delta`$ measures estimation error with the gates frozen. The difference $`\Delta_{\mathrm{refit}}-\Delta_{\mathrm{fix}}`$ measures the effect of recalibration. The correlation and decision thresholds below apply to these particular tests. See [Benchmarks §4.2](../docs/benchmarks_en.md#42-checking-48-individual-rules) for errors on corpus data.

**When should I score rules individually?** `exact=False` keeps the original gates even when the vocabulary grows. At finite orders, `_fixed_deltas` passes one rule per call to obtain the full frozen-gate delta. To check an unbounded estimate, choose a finite order strictly greater than every document length before and after the edit. Neither corpus then reaches the raw-count layer. A batch can still return estimates even at such a high order.

**How do I exercise the shared scan?** Discard rules with no matches or identical sides, then deduplicate by both token sequences. Let `K` count the remaining rules that pass length, count and work checks. The stream length `M` includes separators: add the token count, the document count and 1. At finite orders of two or more, `exact=False` attempts a shared scan when `M >= 4`, `K >= 2` and `K * M > 16384`. If any condition fails, the engine computes full deltas. In a shared batch, it still computes the full delta for each ineligible or flagged rule. See the [dispatch table](../docs/perturbation_en.md#14-evaluation-paths-for-rule-batches).

#### Finite orders: frozen gates and batch estimates

**`test_finite_single_vocab_growth_fixed_gates`**

Merging `[0, 1]` into `[7]` grows the vocabulary from 4 to 8. Pass the new size to `_fixed_gates` and check both gate arrays against the original model element by element. At orders 2 and 6, for both cache settings, the single-rule delta must match the rebuilt reference within $`10^{-10}`$ bits. Append an identity rule, an unmatched rule and a duplicate of the original rule, in that order. There is still only one effective rule. The batch must return the original delta, 0, 0 and the original delta.

**`test_finite_batch_implicit_suffixes`**

Repeat `[0, 1, 2, 3, 4, w]` twice per document and take 3 copies of each document. The 64 values of `w` are interchangeable, so one rebuild gives a reference for all 64 splits `[w] → [5, 6]`. At the second match, the order-6 query uses only the last 5 tokens of context but must retain the shorter continuation layers in the same compressed state. The leave-one-out base deltas must agree within $`10^{-6}`$ bits at both index widths.

A run of 40 zeros also checks that order 24 recomputes the left path when all 16 cache slots are full.

**`test_finite_implicit_top_and_long_rule_fallback`**

Three documents share a six-token sequence followed by `2`, `0` and `1`, respectively. The five-token top row at order 6 is implicit in the state for this sequence. With the first document held out, splitting `[0] → [2, 3]` gives the row an occurrence of follower `2` in the second document. Adding 8,192 empty documents keeps the token count at 24. With two effective rules, `K * M = 2 * 8220 = 16440`. With either cache setting, the estimate and rebuilt delta must both be negative and differ by at most 1 bit. On this input the difference stays nonzero when rounded to 6 decimal places, making a full-batch recount detectable.

Next, put a rule with 257 tokens on the right, including the new ID `16`, at the front of the batch. Duplicate this rule and one ordinary split. The rule exceeding the 256-token limit gets an individual recount. Both copies must agree with the expanded-vocabulary rebuild within $`10^{-10}`$ bits. The ordinary splits and the duplicate must match their original batch values exactly.

**`test_finite_batch_top_after_expansion`**

For each of 64 document-start markers, a split and a multi-token replacement produce the same edit. Each rule grows 5 documents from 6 to 9 tokens, so only the edited corpus reaches the raw-count layer at order 9. Test orders 2, 3, 6, 9 and `2**31 - 1` with both cache settings. All 128 deltas must agree with the frozen-gate reference within 0.05 bits. The reference for the highest order uses full unbounded scoring. At order 9, `exact=True` must also agree with an independent refit within $`10^{-9}`$ bits.

**`test_finite_batch_nonoverlapping_empty_fold`**

The only nonempty document contains 64 types in runs of 5. Holding it out gives a uniform base costing 7 bits per token for a vocabulary of 128. Merging two disjoint pairs in one run saves 14 bits. Expanding each occurrence of one type into itself followed by another token costs 35 extra bits. Merging into ID `255` makes all 318 remaining tokens cost 8 bits each, giving a delta of $`318\times8-320\times7=304`$ bits. Check all 192 rules at orders 2, 6, 12, `2**31 - 1` and unbounded order within $`10^{-10}`$ bits. Also check the values returned for duplicate, unmatched and identity rules.

#### Count updates and split decisions

**`test_bigram_delta_matches_fixed_gate_rebuild`**

Apply each of 4 rules with `bytes.replace()` to each document. Rebuild the index, copy both gate arrays from the original model and recompute the bigram score. Repeat on a single thread with an extra document containing all 256 bigrams over a 16-token vocabulary to cover a vocabulary in which all successor pairs occur. For both cache settings, the small-batch recount must match the independent reference within $`10^{-10}`$ bits.

**`test_wide_cross_document_depth`**

A suffix state can represent several match depths. In a 64-bit index, construct a state spanning a document boundary and change only its maximum physical length in the overflow table to values near $`2^{32}`$. The within-document suffixes, followers and counts stay the same. Split and general replacement deltas must match bit for bit.

**`test_delta_bits_sign_and_refit_agreement`**

Apply `[20] → [1, 2]` to 80 synthetic documents. In each mode, use `replace()` on a separate model and subtract the original `train_bits()` from the new total. The difference must agree with `delta_bits(..., exact=True)` within $`10^{-8}`$ bits. Both paths use unbounded order, leave-one-document-out scoring and one thread.

Next use 20 splits. Each document starts with 150 tokens. Splitting one type into two tokens per occurrence gives at most 300 tokens per document, so `_fixed_deltas` can compute the frozen-gate reference one rule at a time at order 364. Pearson correlation measures the linear relationship between the two sets of deltas. Decision agreement measures how often both results give the same answer to $`\Delta\lt0`$. Compare the fast estimates at unbounded order with each reference:

| Reference | Pearson correlation | Decision agreement, base | Decision agreement, cache enabled |
| :--- | ---: | ---: | ---: |
| Frozen gates at order 364 | $`\gt0.95`$ | ≥ 85% | ≥ 85% |
| Recalibration at unbounded order (`exact=True`) | $`\gt0.85`$ | ≥ 85% | ≥ 75% |

In both modes, compare the default with explicit `exact=False`, check that `delta_bpb()` divides by the original byte count, and compare fast estimates from 1 and 4 threads with an absolute tolerance of $`10^{-3}`$ bits. For the first 4 rules, switch to order 1 and test both values of `exact`. The default must match `cache=False` exactly. With caching, batch and individual results must differ by less than $`10^{-11}`$ bits.

#### Batches, document order and thread count

**`test_perturb_single_batch_and_shuffle`**

Take 8 rules, including 2 splits that keep the source on the right. At unigram and unbounded order, compare batch and individual calls on one thread under both cache settings. The maximum absolute difference must be 0.

Refit on 3 document permutations. Each unigram delta is the difference between two corpus totals, so compare the original total and the total after each rewrite separately. Each total may change by at most 1 ULP (the spacing between adjacent `float64` values at that magnitude). At unbounded order, compare deltas directly: the maximum absolute difference must be less than $`10^{-12}`$ bits.

A separate case uses two documents totaling 23 bytes to create a context with just two occurrences. After reversing the documents or inserting empty ones, the fast estimates in both modes must differ from the original by at most $`10^{-12}`$ bits.

**`test_frequent_row_thread_stability`**

Repeat a token every third position in 160 documents of 768 tokens each so a few rows receive many updates. Load the same model with one and four threads and compare the unbounded fast deltas for 512 splits. The absolute tolerance is $`10^{-3}`$ bits and the relative tolerance is $`3\times 10^{-5}`$.

**`test_private_predecessor_thread_stability`**

Merging `[2, 3]` into `[5]` removes a predecessor of `[1, 2]` found only in the document containing the match. On each of two corpora, compare the fast deltas from the same model with one and two threads to an absolute tolerance of $`10^{-4}`$ bits. The two-thread estimate and the frozen-gate rebuild must also agree on whether the merge saves bits.

#### Replacement windows and document boundaries

**`test_nonoverlapping_window_coverage`**

Select disjoint occurrences of `[0, 3, 0]` from left to right in a periodic sequence. Move `[1, 2]` from just past the last valid window two positions further right. Compare two rules that differ only by swapping these target tokens. Extending the window for a skipped match would omit the global contribution of `[1, 2]` at its first placement. The difference between the two deltas must stay constant within $`10^{-10}`$ bits for both index widths and modes.

**`test_document_start_coverage`**

Let a multi-token source cover all or some document starts. Equal-length renames isolate the numerator from changes in length, including a zero count after exclusion. When the source covers all starts, also test merges into an existing ID and a new ID. Separately, shorten `[1, 2, 1]` to `[1]` after the first token and check the log ratio of the document-start denominators with an empty training fold, unequal lengths and unmatched documents. Compare both index widths and both cache settings at unbounded order with the order-8 results to an absolute tolerance of $`10^{-10}`$ bits.

**`test_general_internal_support`**

Use two identical documents to check the set of successors inside the replacement block. Rewrite each document as 2, 3, 4, 16 or 256 copies of one token. The continuation base has two incoming edges and every nonempty higher-order row has only this follower. The sum of the two document-start costs gives a lower bound. Adding the continuation base costs for all other positions gives an upper bound. Compare shared bigrams, permutations and newly introduced internal edges with frozen-gate rebuilds.

#### Long suffixes, overlapping rows and sparse batches

**`test_long_chain_adjoint_capture`**

Check fast perturbation attribution on long runs. On a 151-token run, combine a full layer-by-layer replay with the document-start cost changes computed independently from per-document counts and lengths, then compare sparse and dense batches on runs of 96 and 301 tokens across both index widths and both cache settings. The absolute tolerance is $`10^{-6}`$ bits.

**`test_rounded_unit_probability_keeps_row_credit`**

Five documents share a 1,024-token block, long enough for a final-token probability to round to 1. Replace one token midway through the block with each document's first token, leaving 512 shared tokens. With the same gates, check that the final-token cost rises from below $`10^{-15}`$ to above $`10^{-14}`$ bits while the fast delta for `[1] → [2, 3]` changes by at most $`10^{-8}`$ bits.

**`test_split_overlapping_row_feedback`**

On a 58-token corpus that attains equality in Cauchy–Schwarz, check recounts for a single rule and a mixed batch with one and four threads. Also use a long single-token run, an interrupted three-token period, and a run padded with 100,000 unrelated tokens. Independently rebuild the edited corpus and install the original 408 gates to compute the full bit difference. In a mixed batch, the flagged split and its duplicate must match this reference, and the other rules must match separate evaluation. Both cache modes use an absolute tolerance of $`10^{-8}`$ bits. A separate case reverses the training documents with caching enabled and checks that the split delta agrees within $`10^{-10}`$ bits when the local row has no recorded overlap.

**Which splits need a recount on BF16 overflow?** The same test uses three documents at unbounded order with a shared sequence followed by `2`, `0` and `1`, respectively. The first document contains the sequence and its follower once for length 2,048 and twice for length 4,096. With that document held out, the probability of `2` is tiny. The coefficient measuring how a change in follower count affects the loss can exceed the largest finite value in the 16-bit BF16 format. Such coefficients use logarithmic encoding. A rule that has matches in only one document and uses such an extreme coefficient receives a frozen-gate recount.

`[0] → [2, 3]` adds `2` as a follower of the long sequence, while the control `[0] → [3, 2]` adds `3`. The first split and its duplicate must match the rebuilt reference within $`10^{-8}`$ bits. The other two rules must agree within the same tolerance with their results in a separate two-rule batch. The control must differ from its own rebuilt reference by more than $`10^{-6}`$ bits, confirming that it still uses the estimate. Both cache settings must meet these conditions.

Add a second document with successor `0`, so two documents supply the source token. Choose vocabulary sizes for which rounding $`32\log_2\alpha`$ gives consecutive integers. The estimated cost at finite and unbounded orders must fall by $`1/32`$ bit within $`10^{-6}`$ bit.

**`test_sparse_dense_frequent_row_parity`**

Insert periodic high-frequency tokens in 500 documents of 1,024 tokens each (`V=4,096`). Start with 12 splits for a sparse batch ($`12\times 24\lt V`$) and append 168 rules for a dense batch ($`180\times 24\ge V`$). Use one and four threads with each cache setting. For the first 12 rules, compare sparse against dense and one thread against four, with relative tolerance $`10^{-6}`$ and absolute tolerance $`10^{-4}`$ bits.

**`test_general_sparse_boundary_rows`**

Replace `[0, 1]` with each of 5 targets. Append 6 rules to turn a single-rule query into a dense batch. The original delta must agree with the individual result within $`10^{-5}`$ bits with both cache settings.

#### Rule inputs and the unigram cache

**`test_rule_buffers_and_validation`**

A generator reuses the same pair of arrays for successive rules. Compare its results against ordinary lists, including strided slices, different byte orders, long sequences, duplicates, empty batches, and the sign of zero deltas. Check that empty sides, invalid token IDs, and offset overflow raise errors.

**`test_delta_bits_self_containing_dup_and_long_rules`**

For the unbounded base model, test splits whose right side contains the source and splits into two identical tokens. Both sets must yield finite results and correlate above 0.90 with refit deltas. The batch with a 64-token right side is checked for finite values only.

Mix a 257-token replacement introducing a new ID with rules at or below the 256-token limit, duplicates and misses. On one thread, the eligible rules must match the same rules scored as a separate batch. Compare the long rule with an independent frozen-gate recount for `exact=False` and an independent refit for `exact=True`. The absolute tolerance is $`10^{-8}`$ bits throughout. Cover both cache settings at unbounded order and the order-three base model. See the [dispatch table](../docs/perturbation_en.md#14-evaluation-paths-for-rule-batches).

**`test_order1_independent_cache_and_fixed_perturb`**

Choose a set of topic tokens from a vocabulary of 96 for each document and make them frequent within that document. Use 80 documents of 90 tokens each to check the unigram cache, token scores and perturbation results:

- All 324 gates in `cache_params` must be finite and lie in $`(0, 1)`$. Compare the two groups of gates in the final 11 entries with the corresponding groups for within-document token frequencies at higher orders. Both groups must show differences.
- With the cache enabled, compare token costs from `ntp()` and `bits(..., token_wise=True)` at orders 1 and 2 and at unbounded order. The maximum absolute difference must be below $`10^{-12}`$ bits. On this corpus, enabling the cache must reduce leave-one-out training loss at order 1.
- For 20 splits at `order=1, cache=True`, the default and explicit `exact=False` deltas must differ by less than $`10^{-11}`$ bits. Pearson correlation between fixed-gate and `exact=True` deltas must exceed 0.99, and at least 95% of split decisions must agree.

Also expand each token of `[0, 0]` into 256 copies of `0` or 256 copies of `1`. The training fold is empty and each nonempty prefix has one type. Compute the cost of the 510 additional positions directly from the unigram gates to check the multiplicity limit for repeated pieces and self-containing splits. The absolute tolerance is $`10^{-10}`$ bits.

#### General replacements and cache replay

**`test_general_prefix_and_source_support`**

Use sources with several distinct predecessors. In the first corpus, shorten a sequence to its proper prefix. In the second, insert a token before every occurrence of the source. With either index width and with caching on or off, the fast estimate, full frozen-gate score difference and refit delta must all be negative in the first case and positive in the second. Repeating the initial token of eight singleton documents also checks that local replay and the global numerator correction do not count the same change twice.

**`test_general_prefix_followers`, `test_general_right_count_coverage`**

Contract three or four consecutive `0` tokens to a proper prefix of at least two tokens. Check base-model follower counts for contexts crossing the new boundary at different offsets. Then batch expansions or merges with the same source, leaving the right-hand token with a positive or zero count after exclusion. Check that local replay and global correction account for each change once with both cache settings at unbounded order. Both tests compare against order-8 frozen-gate rebuilds with an absolute tolerance of $`10^{-10}`$ bits.

**`test_general_full_target_right_context`, `test_general_adjacent_matches_have_one_boundary`**

- For contractions to a proper prefix, test matching and nonmatching right neighbors and overlapping prefixes and suffixes. Each base estimate must differ from the order-10 frozen-gate result by **at most 3 bits**. In a separate comparison of two targets, the one that predicts the following context better must have the smaller delta.
- For adjacent matches and matches separated by 1 or 2 tokens, construct corpora where editing each block or the whole span gives the same result. When the shared boundary is counted once, the base deltas should agree within an absolute tolerance of $`10^{-10}`$ bits.

**`test_split_cache_boundaries`**

Split a token into two or three pieces in a single document. Cover left and right neighbors, adjacent matches and repeated pieces. Also check that later pieces use the cache when every original document contains at most one token. Compare both index widths to frozen-gate rebuilds with an absolute tolerance of $`10^{-10}`$ bits.

At order two, compare several splits of the same source against individual recounts. Cover adjacent hits, new tail followers, an internal pair that only appears at the end of the original document, and the multiplicity and final index of a 256-piece split.

**`test_cache_replay_changed_suffix_rows`**

Leaving out the only document gives a uniform global base. Four cases isolate cache replay: repetition within a shared prefix, contraction to a proper prefix, a single-token expansion containing the source, and an affected transition beyond the right window. Each cached estimate must be within 0.2 bits of frozen-gate rescoring. Two consecutive matches of `[0, 1, 1] → [0, 1, 0]` also test the transition from one to two distinct successors of a shared prefix, with an absolute tolerance of $`10^{-10}`$ bits.

A sequence of 800 distinct tokens gives a tiny global probability. A merge removes the target's only previous occurrence. Check both an empty suffix path and a suffix match with a missing follower, then a split that preserves a follower hit. Compare with frozen-gate recounts at orders 2, 6, and infinity.

**`test_general_replacement_perturbation`**

Generate 120 documents of 150 tokens each from a vocabulary of 80. The 13 rules cover merges into existing or new IDs ($`2\to 1`$, $`3\to 1`$), equal-length edits ($`2\to 2`$), expansions ($`2\to 3`$), renaming or mapping to an existing token ($`1\to 1`$), splits that introduce a new ID ($`1\to 2`$) and the self-overlapping source in `aa → V`.

In both modes, fast estimates at unbounded order must be finite and their Pearson correlation with `exact=True` must exceed 0.90. The absolute tolerance is $`10^{-11}`$ bits for individual versus batch results and $`10^{-3}`$ bits for 1 versus 4 threads.

**`test_mixed_split_and_general_batch_invariance`**

Mix 10 in-vocabulary split rules and 7 merge/general $`p\to q`$ rules in a single `delta_bits()` call for both cache settings. Verify that the mixed batch matches running the split and general batches separately within $`10^{-11}`$ bits on one thread. Interleave both rule types in a seeded permutation and check the output order. The absolute tolerance between one and four threads is $`10^{-3}`$ bits.

### 3.3 Boundary cases and corpus evaluation

With an empty training fold the base distribution is uniform, while the prefix cache can still use local counts. If the corpus contains just `[0, 1, 2]` and the vocabulary has four entries, each token costs 2 bits under leave-one-out base scoring. Merging `[0, 1]` into `[3]` saves 2 bits; replacing it with `[3, 2]` leaves the total unchanged. `test_general_empty_training_fold` uses an absolute tolerance of $`10^{-12}`$ bits.

**How are new successors counted?** `test_general_distinct_new_successors` expands `[0]` to `[2, 9, 2, y]`. The `9` already determines the expanded vocabulary size. With `y=8` or `y=7`, `2` acquires two distinct successors and the deltas should agree. With `y=9`, it acquires only one and the delta should differ.

**Why can vocabulary growth affect untouched positions?** At a position where only the uniform prior contributes probability, growing the vocabulary from $`V`$ to $`V'`$ raises the cost by $`\log_2(V'/V)`$ bits. In `test_general_vocab_growth_continuation_prior`, applying `[2] → [119]` to `[[2], [0, 1]]` grows the vocabulary from 3 to 120. After subtracting the change in the denominators at both document starts, the remaining delta must agree with $`\log_2(120/3)`$ within $`10^{-10}`$ bits. `test_general_vocab_growth_sparse_dense_prior` separately compares sparse and dense batches as the vocabulary grows from 128 to 129.

**How should I compare the final vocabularies?** Perturbation estimates the effect of each rule on the training stream. To evaluate the exported vocabularies after pruning, re-encode the same training and held-out sets with each vocabulary and fit a separate language model for each. On the same held-out text, report both bits per byte (BPB) and original bytes per token (B/Tok). See [Replacement perturbation](../docs/perturbation_en.md) and [Benchmarks](../docs/benchmarks_en.md).

## 4. Model files

### 4.1 Consistency across save and load

**`test_joint_training_and_save_after_replace`**

At a document start the cache has no local history. Both modes should agree on empty and single-token documents, `ntp([])` and seeded `gen([], max_tokens=1)`. After loading, check that `train_bits()` agrees with `bits(docs, loo=1)` to 10 decimal places at orders 6 and 7 with `cache=True`. Saving to the same path must preserve the file byte for byte.

Which parameters reach disk if we save immediately after an edit? Load a model fitted on `[[], [1], [3]]`, replace `[3]` with `[1, 1]` using `replace()` and call `save()` immediately. After reloading, both parameter arrays and the training totals in both modes must exactly match a fresh fit on `[[], [1], [1, 1]]`.

**`test_save_load_roundtrip`**

Save to a filename containing Chinese characters and measuring 250 bytes in UTF-8, then load with `verify=False` and `verify=True`. A path containing a null byte must raise `ValueError` on both save and load and leave the original file intact. Using a directory as the target forces a failed replacement; the writer must clean up its temporary file.

Vocabulary size, training token count, and all 408 parameters must match after loading. For both modes, evaluation totals must differ by less than $`10^{-11}`$ bits and leave-one-out training totals by less than $`10^{-10}`$ bits.

Compare `ntp()` and seeded `gen()` results elementwise in both modes. Check `delta_bits()` at orders 1 and 2 and at unbounded order. The parallel fast estimate at unbounded order uses an absolute tolerance of $`10^{-5}`$ bits; the other comparisons, including refits at unbounded order, use $`10^{-10}`$ bits.

**`test_parameter_section_and_recalibration`**

**How can I recover public parameters from the file?** Locate section `0x200` in the directory and read it as little-endian doubles. The ranges below count elements from 0 and exclude the upper endpoint.

| Range in the file | Public array | Independent check |
| :--- | :--- | :--- |
| `[0, 84)` | `base_params`: `float64[7, 4, 3]` | Read the normalized gate $`x`$. For $`k=1,2,3`$ along the last axis, clip $`kx`$ to $`[10^{-4},k-10^{-4}]`$ and compare each result with the absolute discount exposed by the API. |
| `[84, 397)` | `cache_params[:313]` | The 313 higher-order cache gates and 84 base gates make 397 in total. Set those 313 entries to 0.25. Cached scores should change at order 2 and at unbounded order. |
| `[397, 408)` | `cache_params[313:]` | The final 11 gates serve the unigram cache alone. Setting only these 11 entries to 0.25 should change only the cached unigram score. |

The two cache blocks form `cache_params`: `float64[324]`. The values must match the file element by element. The test modifies one block at a time and compares scores with `cache=True` at orders 1 and 2 and at unbounded order. It counts a score as changed if the absolute difference exceeds $`10^{-8}`$ bits.

On a corpus with 220 vocabulary entries, compare `train_bits()`, `bits(docs, loo=1)` and summed token costs in both modes. After reloading, check the parameters and scores for the first 8 documents. Merge an observed bigram, then check that the cache parameters change on this corpus and that both modes give finite, positive totals.

**`test_pack17_external_and_inline_edges`**

Save a model trained on a corpus containing ID `65536`. Repack the token ID and destination state in each 6-byte edge from `20:28` to `17:31` bits, covering the external edge table and inline edges where the layout uses them. Load, save and reload with `verify=True`. Both `ntp([1, 2])` and the cached per-token leave-one-out costs must match the original model element by element.

**`test_mapped_resave_token_widths`** exercises the highest valid ID at vocabulary sizes 255, 256, 65,535, 65,536, 65,537 and 131,073, including every ID at size 256. Load the mapping with `verify=True`, save a copy, close the mapping and delete the source. Verify the copy on reload and require exact agreement with the original totals at orders 1, 3 and infinity. Close and delete the copy.

### 4.2 File corruption and load-time validation

**`test_corrupted_agm_files_raise_value_error`**

Default loading must raise `ValueError` in 9 cases: an empty file, a file of just 12 bytes, incorrect magic (expected `ANYGRAM2`), version `999` (expected `2`), truncation at the midpoint, loss of the final 7 bytes, a vocabulary size of 0, a state count of 0 and a zeroed schema tag.

**`test_verify_blocks_downgrade_and_section_table_tampering`**

Start with a valid model file and construct the variants below. Default loading (`verify=False`) checks the structure and field values. With `verify=True`, the file must also supply a matching checksum.

| Change | Expected behavior in the test |
| :--- | :--- |
| Clear the checksum flag | Default loading succeeds; `verify=True` rejects it |
| Change the format version to 0, 1, 3, or 5 and clear the checksum flag | Both `verify` settings reject it |
| Flip a bit in the middle of the file | `verify=True` rejects it |
| Set the unigram smoothing marker in the header to 0.5 | Both `verify` settings report that a refit is required |
| Introduce a suffix-link self-loop, tampered edge/layout flags, swapped offsets, overlapping sections, duplicate tags, misalignment, or an invalid section count | Default loading rejects it |
| Append an unknown section and adjust the directory | Default loading skips an optional section and rejects a required one |

**`test_convert_v1`**

The 0.2.0 loader rejects 0.1.3 `ANYGRAM1` files. The [converter](../tools/convert_v1.py) is tested with 2- and 4-byte token streams, 64-bit layouts, empty documents, protection against concurrent file creation and dangling symlinks, and damaged inputs. Compare the converted model against a direct `fit()` for both parameter arrays, evaluation and leave-one-out training totals, and next-token probabilities in both modes. The converter must reject unigram-only files that store just token frequencies.

**`test_schema_and_required_parameters`**

`ANYGRAM2` format version `2` has a 128-byte header and 24-byte directory entries. Header bytes `80..87` are written as zero. Default loading ignores their value and saving again restores zeros. Editing these bytes must trigger a checksum mismatch with `verify=True`.

Required section `0x200` contains 408 doubles. Both `verify` settings must raise `ValueError` for changes to the `F408` schema tag, reserved flag bits, the first or last byte of the reserved header range `112..127`, the parameter tag, element width or count, or removal of the entire section.

A valid gate lies in $`[\varepsilon,1-\varepsilon]`$. Base gates use $`\varepsilon=10^{-4}/k`$, with $`k`$ as in Section 4.1. Cache gates use $`\varepsilon=10^{-6}`$. The test samples entries at the ends and at group boundaries. Default loading accepts both endpoints and rejects nonfinite and out-of-range values. Moving a gate to a valid endpoint while keeping the old checksum still triggers a mismatch with `verify=True`. See the [file format](../docs/implementation_en.md).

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
| `test_validation_before_consuming_inputs` | Reject invalid options before advancing iterators. Check NumPy scalar types and ID sequences containing Booleans. |
| `test_pack_snapshots_reused_arrays` | A generator overwrites the same array to yield `[0, 1]`, `[1, 2]` and `[2, 3]`. Check that the packed result retains the values at each yield. |
| `test_iterators_can_resize_reused_buffers` | A generator can grow a buffer after yielding it. Check document lengths and rule targets, then compare deltas for generator and list inputs. |
| `test_model_rejects_copy` | A model owning a native handle must reject shallow and deep copies. |

### 5.2 Threads and processes

**`test_dynamic_threads`** changes `n_threads` before and after fitting, after replacement, after reload and after `free()`, checking scores and refitting. The setter caps `2**32 - 1` at 256 and accepts `np.uint32(3)`. Invalid values and a simulated `ag_set_threads` failure must preserve the previous setting.

**`test_atomic_cabi_save_same_path_across_index_widths`**

Two threads call `ag_save` concurrently on the same path, one for a model with a 32-bit index and the other for a 64-bit index. After each of 3 rounds, load with `verify=True` and check that `(vocab_size, total_tokens)` is either `(2, 3)` or `(4, 4)`. Only the target file should remain in the directory.

**`test_concurrent_parameters_save_and_bits`**

Run two successive groups of threads against the same model, with three iterations per thread:

1. Eight Python threads divide the work of reading gate parameters, saving, scoring, and evaluating perturbations. A Python `RLock` guards native calls on the same instance.
2. After the first group finishes, six threads call `ag_cache_params`, `ag_save`, or `ag_bits` directly through the C interface. Each `join()` has a timeout of 60 seconds. Files produced by both groups are reopened with `verify=True` and scored.

**`test_fork_after_pool_warmup_does_not_deadlock`**

The parent fits and scores with four threads before using `fork`. The child fits its own model, scores documents, and evaluates a batch of splits. The parent waits up to 30 seconds. Python 3.12 may emit a `DeprecationWarning` for `fork` in a multithreaded process. For multiprocess applications, each worker can load the model independently; see [resource management](../docs/implementation_en.md#62-memory-sharing-and-concurrency-control).

### 5.3 Compilation and bindings

**`test_binding_readonly_fallback_flock_and_shlex_cxx`**

Verify that a read-only package directory causes the binding to build and reuse a library in `$XDG_CACHE_HOME/any-gram`. Non-root users on Linux and macOS get the read-only condition from directory permissions; on Windows or under root (as in build containers), the test simulates a denied write probe. Append an optimization flag to the compiler command and check `20 + 22 = 42` in a subprocess so the shared library is released before cleanup. On platforms with `fcntl`, a separate test simulates `flock` returning `ENOLCK` and links the existing library to the new cache path.

**`test_bytepiece_trainer_callbacks`**

Check the `ctypes` argument and return types of both BytePiece callbacks. The C++ test also checks the native signatures with `static_assert`. Call both callbacks directly on the same 19 documents with vocabulary size 17 and one thread. Compare orders 3 and infinity (native order `0`) with the leave-one-document-out results from Python. Success returns a null pointer; failure returns an error message.

- `ag_bp_probe_v1`: the difference from `train_bits(cache=False)` must round to zero at eight decimal places. An undersized vocabulary must fail.
- `ag_bp_splits_v1`: for cache flags `0` and `1`, compare the four split deltas in bits directly with `delta_bits()` (absolute tolerance $`10^{-9}`$, relative tolerance $`10^{-7}`$). Include a duplicate rule and an unseen word. Reject flag `2` and splits shorter than two tokens. Both callbacks reject null output pointers.


**`test_c_abi_null_pointers_and_exports`**

Compare the exported `ag_*` declarations in the C++ source with all 16 bound symbols and check their arities. If a prebuilt extension is present, import `any_gram._core` and check that `ctypes` loads the same file. The two gate counts must be 84 and 324. Check null-pointer handling in 11 functions, including `ag_set_threads`. Invalid IDs and missing document lengths must raise `ValueError` and preserve the training score.

## 6. Native checks

Build [test_core.cpp](test_core.cpp) from the project root with assertions enabled. The regular build uses the same flags as CI:

```bash
g++ -std=c++17 -O2 -pthread tests/test_core.cpp -o test_core
./test_core
```

Static and dynamic scheduling must cover ranges up to $`2^{40}+123`$ without gaps or overlaps. The test also checks exception propagation from the caller and workers, thread pool reuse, tree height for decreasing LCPs, heavy-light decomposition of a 100,000-level chain with 32- and 64-bit indices, packed and separate sparse edge slots, discount product underflow, nested parallel bucket sorting, concurrent scoring on one model, matching thread limits on the session and model, and the perturbation value from §3.1.

On Linux with the corresponding GCC runtimes, check memory safety and undefined behavior together, then data races separately. All three programs exit silently with status 0 on success.

```bash
flags="-std=c++17 -O0 -g1 -pthread -fno-omit-frame-pointer"
g++ $flags -fsanitize=address,undefined tests/test_core.cpp -o test_core-asan
UBSAN_OPTIONS=halt_on_error=1 ./test_core-asan
g++ $flags -fsanitize=thread tests/test_core.cpp -o test_core-tsan
./test_core-tsan
```
