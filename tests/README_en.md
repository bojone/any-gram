[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · [Changelog](../docs/CHANGELOG_en.md) · **Tests** &nbsp;|&nbsp; [中文](README.md)

# Test suite and validation methods

The test suite covers scoring, prediction and generation, replacement perturbations, word-class modeling, persistence, input validation, and concurrency. Each section lists test cases, reference calculations, and acceptance criteria. Sections 1 and 6 cover documentation checks and native C++ checks, respectively.

[1. Run the tests](#1-run-the-tests) · [2. Scoring and generation](#2-scoring-and-generation) · [3. Perturbation](#3-perturbation) · [4. Files and classes](#4-files-and-classes) · [5. Interfaces and concurrency](#5-interfaces-and-concurrency) · [6. Native checks](#6-native-checks)

## 1. Run the tests

Work from the project root containing `pyproject.toml`. The unit tests use Python 3.8 or later, NumPy, and the standard library's `unittest`. Have a C++17-capable `g++` available: the binding test compiles a small shared library with `g++` even when the model engine is already built.

```bash
python3 -B -m unittest discover -s tests -v
python3 -B tests/check_docs.py
```

The [unit tests](test_any_gram.py) span eight classes. All test data are generated locally. A successful run ends with `OK`. The script accepts a class name or `ClassName.method_name`, as in this example for the unigram perturbation case in §3.1:

```bash
python3 -B tests/test_any_gram.py TestPerturbation.test_order1_closed_form_analytical_exactness
```

The [documentation checker](check_docs.py) uses just the Python standard library. It checks math markup, relative links, anchors, bilingual file pairs, versions, and internal codenames. It also checks section start lines in the `_core.cpp` header and section numbers cited in the implementation and perturbation chapters. Check example outputs and figure layout separately by running the examples and inspecting the rendered pages.

### Test classes and coverage

| Coverage | Test class | Cases |
| :--- | :--- | ---: |
| Totals, per-token costs, BPB, or document order | `TestScoring` | 5 |
| Next-token probabilities, greedy generation and sampling | `TestNtpGen` | 3 |
| Cost differences after replacement | `TestPerturbation` | 7 |
| On-demand fitting, saving, loading, or damaged files | `TestPersistence` | 4 |
| Word-class leave-one-out scores, persistence, or refitting | `TestCls` | 2 |
| Argument checks, input format, or edits | `TestCoreAPI` | 4 |
| Sharing a model, threads, or child processes | `TestConcurrency` | 2 |
| Compilation cache or C interface | `TestBindingAndCABI` | 2 |

The **four settings** below mean the base alone, prefix cache only, word classes only, and both extensions. `cache` and `cls` are booleans. Each tolerance belongs to the specific test described.

## 2. Scoring and generation

### 2.1 Consistency of next-token probabilities and token losses

`ntp(prefix)` returns the full next-token distribution. The check appends each candidate to the same prefix and compares the final loss from `bits(..., token_wise=True)` with the negative log probability of that candidate. Both paths use full model counts, with `loo=False` for scoring.

```python
import numpy as np
from any_gram import AnyGram

docs = [[0, 1, 2], [0, 1, 3], [1, 2, 1, 2]]
prefix = [0, 1]
with AnyGram().fit(docs, vocab_size=5) as lm:
    opts = dict(order='inf', cache=True, cls=True)
    p = lm.ntp(prefix, **opts)
    batch = [prefix + [w] for w in range(lm.vocab_size)]
    costs = lm.bits(batch, loo=False, token_wise=True, **opts)
    last = np.array([a[-1] for a in costs])
    assert abs(p.sum() - 1) <= 1e-13
    np.testing.assert_allclose(-np.log2(np.maximum(p, 1e-300)), last,
                               atol=1e-12, rtol=0)
    print(len(p), round(float(p.sum()), 12))  # 5 1.0
```

**`test_ntp_four_quadrants_exactness`**

The full test uses a 220-entry vocabulary and synthetic documents with related groups of tokens. It checks that there are more distinct fine labels than coarse labels obtained by shifting right two bits. It then combines 15 prefixes, five orders (1, 2, 3, 5, and unbounded), and four settings for 300 distributions. Each vector must be a length-220 `float64` array with finite, nonnegative entries. Its sum must be within $`10^{-13}`$ of 1, and the maximum absolute cost discrepancy must be at most $`10^{-12}`$ bits.

**`test_probability_distribution_normalization`**

A separate check uses per-token scores alone. For a fixed 12-token prefix, enumerate all 24 candidates and convert each final cost $`b_w`$ back to probability. For each setting at orders 1, 2, 4, and infinity, the absolute difference between $`\sum_w 2^{-b_w}`$ and 1 must be below $`10^{-12}`$.

### 2.2 Token losses and aggregate scores

**`test_bits_train_bits_bpb_ppl_and_multi_order`**

Inputs include an empty document, a one-token document, and 120 repetitions of a single token. There are two checks:

1. Combine the four settings, orders 1, 2, 5, and infinity, and both `loo` values. The sum of per-token costs must differ from the `bits()` total by less than $`10^{-9}`$ bits.
2. Enable both extensions and query `[1, 2, 4, 'inf', 2]`. Check ordering and repeated orders against individual queries. For a batch whose longest document has five tokens, check that `[5, 6, 64, 'inf', 6]` takes only two native scoring calls. Compare `train_bits()` with `bits(docs, loo=True)`. Check both BPB methods by dividing total bits by total bytes, and unbounded `ppl()` by raising 2 to the mean cost per token.

If only BPB differs, check the original byte count in the denominator. For discrepancies confined to training scores, match `loo` explicitly: `bits()` defaults to `False`, `train_bits()` to `True`.

**`test_unbounded_training_walk_and_refits`**

On a corpus with empty documents, duplicate documents, and a long repeated pattern, check unbounded training totals with the prefix cache against `bits(docs, loo=True, cache=True)` both after fitting and after reloading. For the base model, compare batched and individual `delta_bits(..., exact=True)` calls for one split and one merge.

**`test_finite_top_counts_across_orders_and_loo_bins`**

Every document has the form `[0, 1, y]`, so the contexts `[1]` and `[0, 1]` have identical successor counts. Query orders two, three, and two in turn and check the last token's cost against direct counts. Leaving out a document reduces the row totals from 5, 33, and 257 to 4, 32, and 256, covering all three bin boundaries.

**`test_order_invariance_base_cache_and_cls`**

Reorder 60 training documents with seeds 101, 202, and 303, then refit with four threads. Relative to the original ordering, maximum absolute differences must be below $`10^{-13}`$, $`10^{-12}`$, and $`10^{-11}`$ for base, cache, and class parameters respectively. Labels must match element by element. On ten evaluation documents the unbounded total for each setting must differ by less than $`10^{-10}`$ bits. Reordering preserves document boundaries and the tokens within each document.

### 2.3 Generation and sampling checks

**`test_greedy_sparse_successors`**

Compare each greedy step with the first maximum of `ntp()` while alternating between sparse and dense successor sets in a 1,024-token vocabulary. Check that ties favor the lowest ID and generation stops at the first `eos_token`.

**`test_gen_four_quadrants_and_validation`**

For greedy generation, start from two prefixes and check each new token against `argmax(ntp(prefix))` before appending it. This covers 32 steps per sequence for all four settings and the five orders in Section 2.1.

For sampling, fix a prefix and draw one token for each of 10,000 seeds per setting. Let $`\hat p_w`$ be the empirical frequency and $`p_w`$ the `ntp()` probability. At unbounded order with `temperature=1`, total variation distance must satisfy $`\frac{1}{2}\sum_w \vert\hat p_w-p_w\vert\lt0.03`$. The test also checks replay with a fixed seed, different sequences for two chosen seeds, inclusion of the first `eos_token`, `max_tokens=0`, and argument validation.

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

### 3.2 Validation of refitting and fast estimation

**`test_delta_bits_sign_contract_and_four_quadrants`**

On 80 synthetic documents, compare two ways to score `[20] → [1, 2]`. The first calls `delta_bits(..., exact=True)`. The second fits another model, calls `replace()`, and takes the difference between the new and old `train_bits()` totals. All four settings use unbounded order, `loo=True`, and one thread. The two deltas must differ by less than $`10^{-6}`$ bits for the base or 0.1 bits with extensions. The comparison is on total cost differences.

Next use a batch of 20 splits:

- All four settings compare the default with explicit `exact=False`, check the `delta_bpb()` denominator, and compare one- and four-thread fast results with an absolute tolerance of $`10^{-3}`$ bits.
- **With word classes off**, both the base and prefix cache compare fast estimates against refits. Pearson correlation must exceed 0.85 and at least 85% of the decisions to split on $`\Delta\lt0`$ must match.
- At order one, toggle `cls` for the first four rules. The deltas must match exactly without caching and differ by less than $`10^{-11}`$ bits with caching.

**`test_four_quadrant_perturb_invariants_single_batch_and_shuffle`**

Compare a batch against separate calls for each rule on one thread. The maximum absolute difference must be zero. With caching off, use six rules and `loo=True`. With caching on, add two splits containing the source on the right and test both `loo` values. Both groups toggle `cls` and test orders one and infinity. Refitting on three document permutations must change deltas by less than $`10^{-12}`$ bits.

**`test_frequent_row_thread_stability`**

Repeat a token every third position in 160 documents of 768 tokens each so a few rows receive many updates. Load the same model with one and four threads and compare the unbounded fast deltas for 512 splits. The absolute tolerance is $`10^{-3}`$ bits and the relative tolerance is $`3\times 10^{-5}`$.

**`test_rule_buffers_and_validation`**

A generator reuses the same pair of arrays for successive rules. Compare its results against ordinary lists, including strided slices, different byte orders, long sequences, duplicates, empty batches, and the sign of zero deltas. Check that empty sides, invalid token IDs, and offset overflow raise errors.

**`test_delta_bits_self_containing_dup_and_long_rules`**

Test the unbounded base. A source token on the right or a batch containing a 260-token right side makes the default call fall back to refitting. The maximum absolute difference from `exact=True` must be below $`10^{-10}`$ bits. For splits into two identical tokens, correlation between fast estimates and refits must exceed 0.90. The batch with a 64-token right side is checked for finite values only. See the [dispatch table](../docs/perturbation_en.md#14-evaluation-paths-for-rule-batches).

### 3.3 Corpus-level perturbation checks

Corpus-level validation of the perturbation algorithm comprises two independent experiments:

1. **One rule, two references.** Rescore with continuous parameters, class labels, and selected higher-order class rows fixed to assess approximation error. Then refit with `exact=True` to see how changes such as reclustering affect decisions. In the [48-rule experiment](../docs/perturbation_en.md#9-fast-estimates-versus-refits) with both extensions on, fast decisions matched these references in 48 and 23 cases respectively. The [per-rule data](../docs/assets/perturbation_48.csv) allow recalculation.
2. **One text, several tokenizers.** Prune under different settings and record time and vocabulary size. Encode the same evaluation text with each tokenizer and compare original bytes per token and BPB. See the [pruning comparison](../docs/benchmarks_en.md#5-bytepiece-vocabulary-pruning).

## 4. Files and classes

### 4.1 Consistency across save and load

**`test_query_fits_only_reachable_extensions`**

Inspect the header after a default `save()` to check when extensions are fitted. Order one skips classes, and predicting only document starts skips both extensions. Next, use the cache on nonempty histories and generate two tokens from an empty prefix to check that the required extensions are fitted. Reloading and editing also exercise query preparation with the current document lengths.

**`test_save_load_roundtrip_and_no_compact_kwarg`**

Read both sets of extension parameters, call `save(path)`, then load with `verify=False` and `verify=True`. Vocabulary size, training token count, and extension parameters must match. For all four settings, evaluation totals must differ by less than $`10^{-11}`$ bits and leave-one-out training totals by less than $`10^{-10}`$ bits.

Saving with `cache=False, cls=False` must clear bits 4 and 7 at byte offset 15. Load that file and save with `cache=True, cls=True`. Both flags must be set, and the extension parameters are compared again on reload. `TestNtpGen` also checks one prefix after a round trip, requiring a maximum absolute probability difference of at most $`10^{-15}`$ and matching 16-token generations with seed 77.

**`test_class_bottom_escape_boundary`**

Give a single successor 254, 255, or 256 distinct left neighbors in the same class. Check the stored bytes and overflow values in both coarse and fine bottom tables, then reload with `verify=True` and compare scores.

**`test_cls_loo_replace_saveload_and_class_section_tamper`**

Enable word classes on a corpus with a 220-entry vocabulary and toggle the prefix cache. Compare `train_bits()`, `bits(docs, loo=True)`, and summed token costs. Reloading must preserve labels and class parameters element by element and give the same scores for the first eight documents. After merging an observed pair, rescore and check that the fitted class parameters change on this input.

### 4.2 File corruption and load-time validation

**`test_corrupted_agm_files_raise_value_error`**

Default loading must raise `ValueError` in eight cases: empty and very short files, wrong magic, invalid version, two truncations, a zero vocabulary size, and a zero state count.

**`test_verify_blocks_downgrade_and_section_table_tampering`**

Start with a valid file and vary the input to separate structural checks from checksum verification:

| Change | Expected behavior in the test |
| :--- | :--- |
| Clear the checksum flag | Default loading succeeds; `verify=True` rejects it |
| Change the format version to 2 or 3 and clear the checksum flag | Both modes reject it |
| Flip a bit in the middle of the file | `verify=True` rejects it |
| Set the unigram smoothing marker in the header to 0.5 | Both modes report that a refit is required |
| Introduce a suffix-link self-loop, swapped offsets, overlapping sections, duplicate tags, misalignment, or an invalid section count | Default loading rejects it |
| Append an unknown section and adjust the directory | Default loading skips an optional section and rejects a required one |

`TestCls` also checks class flags, mode, nonfinite parameters, and the fine-class map with default loading. When the relevant arrays are nonempty, it exercises coarse state IDs, row positions, support exceeding the total, and incorrect escape counts. See the [file format](../docs/implementation_en.md#5-the-agmle1-v4-file-format) for offsets and tags.

## 5. Interfaces and concurrency

### 5.1 Model and input boundaries

`TestCoreAPI` checks the Python interface. If the same data scores differently in two representations, first check how many documents `_pack()` found and what lengths it assigned.

| Test | What it checks |
| :--- | :--- |
| `test_version_api_surface_and_diagnostics` | Version, public names, read-only `vocab_size` and `total_tokens`, and finite `base_params` of shape `(7, 4, 3)`. |
| `test_constructor_validation_unfitted_and_freed_errors` | Constructor arguments and the range of `n_threads`; parameter access, scoring, prediction, edits, perturbation, and saving raise `RuntimeError` before fitting and after `free()`. |
| `test_single_vocab_empty_corpus_and_repeated_expanding_replace` | An empty corpus with explicit vocabulary yields a uniform distribution. A one-entry vocabulary costs zero bits. Successive edits grow the vocabulary from 4 to 5 to 8, with match and token counts checked. |
| `test_pack_edge_cases_int32_zero_copy_loo_and_bpb` | A tuple of lists denotes two documents; a pair of 1D NumPy arrays denotes `(flat, lengths)`. `np.shares_memory` checks buffer reuse for contiguous `uint32` and nonnegative `int32` arrays. Other cases cover negative IDs, `loo` types, and `byte_lens`. |

### 5.2 Threads and processes

**`test_concurrent_fit_cache_cls_save_and_bits_thread_safety`**

Run two successive groups of threads against the same model, with three iterations per thread:

1. Eight Python threads divide the work of reading extension parameters, saving, scoring, and evaluating perturbations. A Python `RLock` guards native calls on the same instance.
2. After the first group finishes, six threads call `ag_cache_params`, `ag_save`, or `ag_bits` directly through the C interface. Each `join()` has a timeout of 60 seconds. Files produced by both groups are reopened with `verify=True` and scored.

**`test_fork_after_pool_warmup_does_not_deadlock`**

The parent fits and scores with four threads before using `fork`. The child fits its own model, scores documents, and evaluates a batch of splits. The parent waits up to 30 seconds. Python 3.12 may emit a `DeprecationWarning` for `fork` in a multithreaded process. For multiprocess applications, each worker can load the model independently; see [resource management](../docs/implementation_en.md#62-memory-sharing-and-concurrency-control).

### 5.3 Compilation and bindings

**`test_binding_readonly_fallback_flock_and_shlex_cxx`**

Make a temporary package directory read-only, check fallback to `$XDG_CACHE_HOME/any-gram`, and compile a small library with `CXX='g++ -O3'`. Load it and verify `20 + 22 = 42`. On platforms with `fcntl`, a separate check simulates `flock` returning `ENOLCK` and substitutes a copy of the existing library for compilation.

If directory selection fails, check whether your user can write to the read-only directory. If `TemporaryDirectory` cleanup fails with `Directory not empty`, check the filesystem under `TMPDIR`. Some FUSE mounts retain loaded shared libraries as hidden files. In that case, point `TMPDIR` to a writable local temporary directory that allows shared library loading, then run this test again.

**`test_c_abi_null_pointers_and_exports`**

The three parameter-count functions must return 84, 16, and 24. The test checks a list of symbols that should be absent and makes one null-pointer call to each of the 12 functions that return error messages, expecting `ValueError` from the Python binding. It also submits an out-of-range replacement ID and compares the training total before and after that failure.

## 6. Native checks

This optional check requires Linux and the corresponding GCC runtime libraries. Save the code as `smoke.cpp` in the project root. It includes the C++ engine directly. Two threads score the same model. After joining them, the program checks the perturbation value from §3.1 and releases the handle.

```cpp
#include <cassert>
#include "any_gram/_core.cpp"

int main() {
    const uint32_t ids[] = {0, 2, 0, 1}, lengths[] = {2, 2};
    ag::Session* model = nullptr;
    assert(!ag_new(ids, lengths, 2, 3, 2, &model));

    auto score = [&] {
        double bits = 0;
        assert(!ag_bits(model, ids, lengths, 2, 0, false, true, true, nullptr, &bits));
        assert(std::isfinite(bits));
    };
    std::thread worker(score);
    score();
    worker.join();

    const uint32_t rule[] = {2, 0, 1}, offsets[] = {0, 1, 3};
    double delta = 0;
    assert(!ag_delta_bits(model, rule, offsets, 1, 1, true, false, false, true, &delta));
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
