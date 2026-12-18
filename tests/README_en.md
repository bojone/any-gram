[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · [Changelog](../docs/CHANGELOG_en.md) · **Tests** &nbsp;|&nbsp; [中文](README.md)

# Test Suite

Python tests use only the standard library (`unittest`) and `numpy`; native tests require a C++17 compiler.

## Running the tests

Run from the repository root. The first two commands check the Python API and the bilingual docs. The remaining commands build and run the native tests.

```bash
python3 tests/test_any_gram.py
python3 tests/check_docs.py
mkdir -p build
g++ -O2 -std=c++17 -pthread tests/test_core.cpp -o build/test_core
./build/test_core
```

## Acceptance criteria for deletion perturbations

1. **Local recursion**: check row normalization and compare probability and backoff mass individually. Cover the finite top, unbounded order, LOO, duplicate and empty documents, recurrent sources across window boundaries and multi-piece splits. `local_left_step`, `local_right_step` and `cache_right_terms` in `test_any_gram.py` use explicit follower tables. For a new approximation, specify what stays fixed, what changes and an example distinguishing the formulas.
2. **Single split**: on small corpora, use `reference_deletion` to separate history, counts and discounts ([Perturbation §2](../docs/perturbation_en.md#2-position-aligned-refitting)). On real data, `eval_deletion.py` first scores a batch, then samples observed candidates and refits after each independent global substitution. Preserve vocabulary size, IDs, document boundaries and `loo=1`. Re-estimate global discounts at every refit.
3. **Training and held-out evaluation**: record actual segmentation and batch selection per round. Compare timings at equal thread counts, final vocabulary size, bytes/token and independent held-out BPB. Report uncached and cached scores separately.

Save one round's token stream, internal vocabulary size (including unused IDs) and candidates as `snapshot.json`, for example:

```json
{"docs":[[4,4,1],[],[0,1,0,1,1],[1,3,1,3]],"vocab_size":6,"splits":[[4,[0,1]],[1,[3,0]]]}
```

```bash
python3 tests/eval_deletion.py snapshot.json --order inf --sample 32 --seed 42 --details
python3 tests/eval_deletion.py snapshot.json --order inf --sample 32 --seed 42 --cache
```

`perturbation_seconds` times one perturbation call on all candidates. `rows` gives total gains in bits by input index, with `refit_left` and `refit_right` aligned to original positions. `mae_bits_per_occurrence` divides each absolute error by the source count before averaging uniformly over sampled candidates. `false_deletes` and `missed_deletes` use BytePiece's unconstrained test: total gain times $`10^6`$ must reach $`0.5`$. Keep input order and seed fixed for paired comparisons.

## Coverage

<details>
<summary>Probabilities, discounts, and generation</summary>

- **Brute-force parity**: `order = 1, 2, 3, 4, 6, 8, inf` checked token-by-token against an independent pure-Python dictionary-enumeration reference (max relative error `< 1e-14`).
- **$`n \to \infty`$ convergence & multi-order consistency**: `AnyGram(order='inf').score(docs, order=n)` is bit-identical to fitting `AnyGram(order=n)` separately, and converges exactly to `inf` once $`n - 1`$ exceeds the longest matched history suffix.
- **Full-order discounts and long matches**: independent enumeration beyond order 96; verifies that both continuation and finite-order top discounts are bounded above by the global prior, that continuation discounts are non-decreasing across orders, and that redundant constant-tail rows are trimmed; block boundaries, evidence-free tails, product underflow, and finite-history sufficiency. Old formats and invalid discount tables are rejected.
- **Sparse top cache & multi-order consistency**: checks bitvector-indexed top-level backoff weights (`top_vals`) against the independent reference across `order = 1..8, inf`, including repeated finite-order queries on the same unbounded handle across 32/64-bit paths and `unpack`.
- **Next-token probabilities & sampling**: verifies `next_probs()` sums to 1 and matches `scores()` token-by-token across `order = 1, 2, 3, 6, 'inf'`, empty/non-empty prefixes, and `mmap` / `unpack`; verifies `generate()` empirical sampling frequencies, deterministic `seed` parity, greedy & temperature decoding, `eos_token` stopping, and parameter validation.

</details>

<details>
<summary>Leave-one-out, deletion, and the online document cache</summary>

- **Zero-retrain LOO & anti-contamination scoring**: checks `loo=1` token-by-token under fixed global discounts against an independent leave-one-doc-out reference across `order = 1, 2, 3, 4, 6, inf` (compact, `mmap`, and `unpack=True`, max diff `< 1e-11`); verifies negative values match default scoring, `loo=1` becomes a no-op on clean docs, 100% verbatim excerpt detection, `loo=0` closest-doc deduction, and rejection of invalid parameters (booleans, out-of-range numbers) or `order=1` models, plus $`V = 1`$ single-token corpora where `p ≈ 1` rounding must never produce negative bits or false OOV errors, adversarial same-length non-training batches that must bypass the own-corpus fast path, and long duplicate/empty documents exercising Kahn suffix-link tree aggregation.
- **In-memory flat view & general $`k \ge 2`$ deletion perturbation**: verifies `fit(..., compact=False)` direct `FlatNode` construction and `save()/load()` roundtrips, plus `score_delete_words(docs, splits, order=..., loo=..., cache=...)` across `order = 1, 2, 3, 6, 'inf'`, bigram and multi-segment ($`k = 3, 4`$) replacements, compact/flat parity, numeric thresholds `loo = 1.0 / 0.5 / -1.0`, and validation of invalid `loo` (including booleans), invalid `splits`, and empty documents.
- **Online document cache (`cache`)**: checks token-by-token parity (`< 1e-11`) against an independent pure-Python reference across `order = 1, 2, 3, 4, 6, 'inf'` (including deep phrase repeats, empty corpora, and `compact=True/False` / `mmap` / `unpack=True`); verifies bit-exact `cache=False` parity, `next_probs()` normalization & `scores()` parity, `generate()` greedy & seed reproducibility, exact LOO + `cache=True` parity under fixed discounts (`< 1e-11`), cache-aware `score_delete_words(..., cache=True)` backend parity & brute-force refit correlation, and strict `bool` validation across all entry points.

</details>

<details>
<summary>Indexing, storage, and scheduling</summary>

- **Persistence & metrics**: `.agm` save/load roundtrips, `ppl` / `bpb` accounting, and metadata restoration.
- **Wide-array unpacking**: all four narrow/wide combinations of `link / root`, 6/8-byte edges and 2/4-byte corpus streams, mmap expansion, and save/reload roundtrips. Native tests also cover owned wide arrays retained after fitting, checking buffer reuse and bit-parity after repeated unpacking and re-compaction.
- **Large-scale indexing, 4-tier `U40` & succinct storage**: bit-parity across all four per-field width tiers (Tiers 0–3, covering 32-bit and 5-byte `U40`) × `{compact=True, compact=False}`, multi-thread consistency of parallel suffix-array construction (including 2nd-token splitting of skewed buckets `> 262,144`) and prefix doubling for documents $`\ge 2^{18}`$ tokens, and bit-exact roundtrips of the lossless repeat-only `ANYGRAM1` format across independent Python decoding, zero-copy `mmap`, `unpack=True` expansion, and re-saving (including 8-byte edges, 4-byte corpus streams, and high-degree heavy CSR blocks).
- **Large task counts & deep-tree fallback**: the native test verifies worker counts, partition boundaries, and total coverage beyond $`2^{31}`$, $`2^{32}`$, and $`2^{40}`$, checks idempotent repeated `compact()`, and runs a 5000-token repeated spine to exercise the `build_hld` LCA fallback (`depth > 512`).

</details>

<details>
<summary>Validation and edge cases</summary>

- **Edge cases & input validation**: empty documents, empty corpora, unseen tokens, zero-copy contiguous `int32` token input with negative-value rejection across all entry points, negative lengths, mismatched `(flat, lens)`, invalid hyperparameters (`m_prior`, `eps`, `n_threads`, `vocab_size >= 2^23`), and context-manager cleanup (`with AnyGram.load(...) as lm:`).

</details>

## Sanitizer Checks

### Memory errors and undefined behavior

```bash
# ASan + UBSan (full Python test suite)
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -shared -fPIC -pthread any_gram/_core.cpp -o /tmp/libag_asan.so

LD_PRELOAD=$(g++ -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 python3 -c "
import ctypes, sys, unittest
sys.path.insert(0, '.')
_orig = ctypes.CDLL
ctypes.CDLL = lambda path, *a, **kw: _orig('/tmp/libag_asan.so', *a, **kw)
sys.path.insert(0, 'tests')
import test_any_gram as t
res = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(t))
sys.exit(0 if res.wasSuccessful() else 1)
"
```

### Data races

```bash
g++ -O1 -g -std=c++17 -fsanitize=thread -pthread tests/test_core.cpp -o /tmp/test_core_tsan
/tmp/test_core_tsan
```
