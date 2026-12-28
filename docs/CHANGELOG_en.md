[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · **Changelog** · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](CHANGELOG.md)

# Changelog

## [0.2.0]

**One-pass leave-one-out calibration and document-prefix caching.** `fit()` builds a suffix index once and calibrates **408 gates** in one document-level leave-one-out pass. Set `order` at query time to compare prediction costs from unigram to unbounded order on one model. Queries use the base by default. Set `cache=True` to incorporate statistics from the part of the current document already read.

### Upgrading from 0.1.3

- **Scoring and generation.** Use `bits(docs)` for total bits and `bits(docs, token_wise=True)` for per-token costs grouped by document. `train_bits()` and `train_bpb()` score the stored training corpus directly. `ntp()` returns the next-token distribution and `gen()` generates a continuation. Methods that accept multiple orders evaluate each distinct order once and return results in input order. See the [API reference](guide_en.md#7-api-reference).
- **Leave-one-out scoring.** `loo` is a numeric overlap threshold. External scoring defaults to `-1` (full counts). Training scores and replacement perturbations default to `1` (exclude one copy of each training document). External queries can also exclude a training document by unique-span coverage at any order. See the [guide](guide_en.md#22-document-level-leave-one-out-scoring).
- **Model files.** `load()` reads `ANYGRAM2`. Run `python tools/convert_v1.py old.agm new.agm` to refit and save a model from the token stream in an `ANYGRAM1` file. Legacy unigram-only files store only frequencies and require refitting from the original corpus.

### Model and calibration

- **84 base gates** (`base_params`, `float64[7, 4, 3]`). Interpolated Modified Kneser–Ney uses raw counts at the finite-order top layer and distinct left-neighbor counts at backoff layers. Discounts depend on order, row total, and successor count. Orders eight and above share parameters while retaining their respective context lengths.
- **324 document-prefix cache gates** (`cache_params`, `float64[324]`). All orders can use within-document token frequencies. Higher orders also match suffixes of up to 64 tokens. The cache updates after each prediction and resets at document boundaries.
- **Two calibration objectives.** The unbounded-order objective jointly calibrates 397 gates (84 base + 313 higher-order cache). A separate unigram objective calibrates the remaining 11 cache gates. Each takes one projected fixed-point step from the modes of centered Beta priors. See [Algorithm](algorithm_en.md).

### Replacement perturbation and BytePiece integration

- `delta_bits()` and `delta_bpb()` evaluate each split, merge, or general sequence replacement independently. Negative values indicate savings. Rules can introduce new IDs. Batched splits use order-specific paths; `exact=True` checks each rule individually, rebuilding the index and recalibrating as needed. Both modes use a closed-form count formula for unigrams without caching.
- `replace()` applies non-overlapping matches from left to right within each document. Consecutive edits trigger a single rebuild on the next query or save.
- BytePiece 1.0.1 can call `ag_score_loo` and `ag_score_delete_words` directly. Both default to the base without caching. `ag_score_ex` and `ag_score_delete_words_ex` accept only `0` (base) or `1` (enable the document-prefix cache) for `options`. See [Replacement perturbation](perturbation_en.md).

### Storage and construction

- `ANYGRAM2` uses an 832-byte header and the `F408` parameter schema. `save(path, cache=None)` atomically writes a single `.agm` file containing the base index, base gates, training tokens, and document boundaries. By default it includes cache parameters already calibrated in memory. `cache=True` ensures their inclusion; `cache=False` omits the section. After loading, the model reconstructs missing cache parameters from the stored corpus on first use.
- `AnyGram.load()` maps large arrays with read-only `mmap`; `verify=True` adds a full-file xxHash64 checksum check and index validation. Index fields widen independently by value range. Edges use 5 to 8 bytes and position pairs use 8 to 10 bytes. The first local build compiles the C++17 core in parallel and caches the binary. See [Implementation](implementation_en.md).

[Benchmarks](benchmarks_en.md) · [Engine comparison](distinction_en.md) · [Test suite](../tests/README_en.md)

---

## [0.1.3] - 2026-12-16

**Build and input** · Large arrays use OS-backed allocation. Contiguous `int32` input no longer requires a copy. Public interfaces, file format, and scores are unchanged.

| Measurement | Before | 0.1.3 | Reduction |
| :--- | ---: | ---: | ---: |
| 900 MB · peak RAM, flat fit | 6.82 GB | 5.83 GB | 14.5% |
| 900 MB · flat fit | 5.78 s | 5.35 s | 7.4% |
| 10 GB · fit and save | 122.6 s | 114.0 s | 7.0% |
| 10 GB · flat fit | 110.7 s | 94.9 s | 14.2% |

<details>
<summary>Implementation and tests</summary>

- **OS-backed large allocator (`BigAlloc` / `BigVec`)**: Large build-time buffers and persistent `Vec<T>` storage ($`\ge 1`$ MiB per block) are allocated directly from the OS via `mmap` (Linux/macOS) or `VirtualAlloc` (Windows) and returned immediately to the kernel on deallocation instead of lingering in per-thread `malloc` arenas; on Linux, `madvise(MADV_HUGEPAGE)` enables Transparent Huge Pages (THP) to reduce TLB misses and page-fault overhead during large scans and suffix jumps;
- **Zero-copy contiguous `int32` token input**: Contiguous 1D/2D `int32` token arrays (such as the direct output of BytePiece `encode_batch_flat`) are viewed as `uint32` without copying, eliminating multi-GB copies on large corpora while `vocab_size` upper-bound checks strictly reject negative or out-of-range IDs;
- **Docs & tests**: Adds measured `mmap` (`unpack=False`) vs `unpack=True` scoring throughput numbers (**2.0–2.4×** at 32T) to `docs/guide*.md` and documents large-array allocation + zero-copy input in `docs/implementation*.md`; adds contiguous `int32` zero-copy and negative-input rejection regression tests in `tests/test_any_gram.py`.

</details>

## [0.1.2] - 2026-12-15

Added flat-view fitting and deletion perturbation. Per-field index widths reduce peak memory on large corpora.

<details>
<summary>Full release notes</summary>

### Added
- **In-memory flat view fit (`AnyGram.fit(..., compact=False)` / C API `ag_fit_trainer`)**: Fuses 32/64-byte cache-line-aligned `FlatNode` population directly into the backoff pass and immediately frees build-time arrays, skipping `tot_cs / gamma_cont` allocation and compact/`unpack()` roundtrips (~1.5 s at 32T / ~1.3 s at 64T on 300 MB); calling `save()` later still compacts in place to the standard `ANYGRAM1` format with zero format changes.
- **General $`k \ge 2`$ token-replacement LOO perturbation engine (`AnyGram.score_delete_words(docs, splits, order=None, loo=1.0)` / C API `ag_score_delete_words`; derivations in [Perturbation](https://github.com/bojone/any-gram/blob/v0.1.3/docs/algorithm_en.md))**:
  - Accepts arbitrary replacement sequences $`w \to (a_0, \dots, a_{k-1})`$ ($`k \ge 2`$) and evaluates the first-order document-level LOO $`n`$-gram NLL perturbation in a single pass—combining $`k`$-step left conditional prediction (exact finite-order raw-count top layers and overlap-conserving continuation counts) with $`(k - 1)`$-layer right backoff-bridge restoration across any query order ($`1 \le n \le \infty`$);
  - Works identically on compact and unpacked views and 32/64-bit indices; extracts shared `detect_own_corpus` (largest-first parallel first-token bucketing + neighbor-LCP `doc_leaf_from`), `Cursor::advance<Compact, LOO>`, exact bottom-up tail folding `tail_p` and shift-1 right-side upper-segment cache `Up1Slot` in `score_step` (covering `order='inf'` and `2..9`, sparsely populated via `up_lim` to eliminate repeated downstream upper walks), precomputed candidate suffix states `suf_dst`, in-place bridge cursor advance inside `del_bridge_layer` (eliminating duplicate `extend_exact` transitions), cross-step `AncCache` caching `cw / par_cs`, precomputed `pair_dst`, and bounded per-worker lazy `aux_sd` caching for high-degree ($`\ge 16`$) non-standard top nodes; reaches **96–108 MB/s (32T)** and **161–166 MB/s (64T)** on 300 MB deletion perturbation.

### Performance
- **Doubled 32-bit index ceiling, halved 10 GB peak RSS & many-core build/LOO tuning (bit-equivalent; zero public API or `ANYGRAM1` changes)**:
  - **Smooth 4-tier per-field index widths + 5-byte `U40` (eliminating the 32→64-bit RSS cliff)**: Decouples build arrays into position/length/count `PosT`, repeated-state `StateT` (using the full unsigned 32-bit range $`2^{32} - 1`$ in Tiers 1–2 up to ~60 GB), and edge offset `EdgeT`, using byte-aligned 5-byte 40-bit integers `U40` above 32 bits instead of monolithic 8-byte `uint64_t` (`compact_from` encodes `ANYGRAM1` directly with zero format changes), paired with immediate `sa` / `leaf_parent` release after `estimate_discounts()`. On **10 GB** (2.06B tokens, 64 threads), all four tiers progress smoothly from **76.2 GB (37.0 B/tok, Tier 0: 0–10 GB) → 78.7 GB (38.2 B/tok, Tier 1: 10–20 GB, +3.2%) → 81.8 GB (39.7 B/tok, Tier 2: 20–60 GB, +4.0%) → 85.7 GB (41.6 B/tok, Tier 3: 60 GB–5 TB, +4.8%)**; on **30 GB WuDao** (6.94B tokens, 20k, 64 threads, Tier 2), pure fit drops from **7.6 min (458.7 s) / 390.6 GB (56.3 B/tok) to 5.3 min (320.2 s) / 267.3 GB (38.5 B/tok, -123.2 GB RAM and 1.43× faster)** with **`0.000e+00`** bit-exact parity across all orders; end-to-end 10 GB / 50k high-order tokenizer training drops from **133.4 GB to 65.6 GB (-50.8% RAM)** and **483.6 s to 372.2 s (-23.0% time)**;
  - **Many-core build & LOO hot-path tuning**: Parallelizes reversed-stream `fill_rev` and raw-stream `fill_corpus`; splits oversized 1-gram buckets ($`\gt \max(2^{18}, M / P)`$) in parallel by their 2nd token inside `parallel_sa_lcp` to eliminate many-core sorting stragglers; adds suffix-link prefetching in `Cursor::advance` and merges duplicate `alive_dst` hash lookups in `ensure_cont_cache` and `build_excl_table` (300 MB / 64T in-corpus `loo=1` reaches **406.9 MB/s**).
- **Single-pass fused held-out LOO & engine-wide LOO acceleration (bit-equivalent; zero public API or `ANYGRAM1` changes)**:
  - **Fused anti-contamination pass & union-coverage upper bound**: For non-exact documents under `order='inf'` and `loo > 0`, standard scoring and unique-leaf capture fuse into one pass tracking the cross-document union-coverage upper bound $`U(d)`$; clean docs with $`U(d) \lt \tau`$ finish in a single pass with zero `SEP` scans or re-walks. Remaining candidates resolve matches via a reused `FlatMap` (zero `malloc`) and lazy parallel `doc_starts` binary search instead of linear `SEP` scans;
  - **`FlatMap` sparse clear + L1 shrink & `loo_root_cs` cache**: Tracks occupied slots for $`O(L_e)`$ clears, shrinks bloated maps back to L1 size after giant documents, iterates only active tokens in `build_excl_table`, and guards unigram LOO lookups with `ex->lost_c1` + cached `loo_root_cs`; `detect_own_corpus` buckets documents by first token for parallel sorting across millions of documents;
  - **Measured throughput** (300 MB open corpus, 32 threads, `compact=False`): clean held-out `loo=1` jumps from **236 MB/s to 580 MB/s (2.46×, matching non-LOO 544 MB/s)**, `loo=0.5` jumps from **227 MB/s to 498 MB/s (2.19×)**, and in-corpus training `loo=1` reaches **218 MB/s** (1.38 s for full 300 MB LOO).
- **Document-level LOO engine refactoring (bit-equivalent within $`2.1 \times 10^{-16}`$ max rel diff; zero public API, C ABI, or `ANYGRAM1` format changes)**:
  - **Kahn topological aggregation on the induced suffix-link tree**: `build_excl_table` records only each position's representative state $`r_i`$ and merges counts and outgoing edges bottom-up in $`O(\vert T\vert)`$ via a Kahn queue (replacing per-position full ancestor walks), then propagates `eff_e` and `d_cstar` directly along cached local `parent[vi]` indices;
  - **Unified open-addressing map & inlined first edge**: Replaces per-document `std::unordered_map` allocations with a compact `FlatMap<K>` template and inlines each `ExclNode`'s first outgoing edge (`tok0 / cnt0`);
  - **Training-stream fast path & neighbor LCPs**: Parallel slice verification detects when the queried batch matches the stored training stream, bypassing per-document searches and computing document-start uniqueness (`leaf_from`) once from lexicographically adjacent document LCPs;
  - **Shared `score_step` & many-core scaling**: Extracts `score_step<Compact, LOO>` and reduces per-ancestor exclusion lookups from 5 to 2 (with lazy backoff-cache updates); raises the internal thread cap from `64` to `256`;
  - **Measured throughput**: On the 300 MB open corpus (32 threads, `unpack=True`), `loo=1` rises from **85–106 MB/s to 160–167 MB/s** on training documents (~1.8 s for a full 300 MB LOO pass) and **183–186 MB/s** on eval, while `loo=0.5` reaches **162–163 MB/s** on training and **174–176 MB/s** on eval; scaling the same corpus to 64 / 92 threads cuts the full 300 MB training LOO pass to **1.10 s (271.5 MB/s)** and **0.95 s (315.9 MB/s)** respectively. Adds adversarial same-length non-training and long duplicate/empty document regression tests (ASan + UBSan clean).

</details>

## [0.1.1] - 2026-12-13

Added document-level leave-one-out scoring and near-duplicate detection. Fixed rounding for single-token vocabularies.

<details>
<summary>Full release notes</summary>

### Added
- **Zero-retrain document-level leave-one-out (LOO) & anti-contamination scoring (`loo` parameter on `score / scores / bpb / ppl`)**: Without changing the `.agm` index or adding a single byte of storage, a unified numeric `loo` argument (default `-1.0`; negative disables LOO, `[0, 1]` sets the overlap threshold; requires a model fitted with `order >= 2` or `'inf'`) serves both in-corpus cross-validation and contamination-aware evaluation of unknown test sets (derivations in [algorithm_en.md](https://github.com/bojone/any-gram/blob/v0.1.3/docs/algorithm_en.md)):
  - **Exact dynamic deduction engine**: Exploiting suffix-automaton `endpos` subset invariance and an exact three-way decomposition of left-continuation count $`c^\ast`$ deduction, a single $`O(L_e)`$ scan of excluded document $`e`$ dynamically deducts its raw counts, $`c^\ast`$, per-level backoff weights $`\gamma`$, and unique leaves at scoring time while preserving $`O(1)`$ telescoping interval jumps. Under fixed global discounts $`\hat{D}_k`$, per-token error versus brute-force leave-one-doc-out retraining is $`\lt 10^{-12}`$ (max `3.6e-13` across 20,000 randomized corpora / 744k document–order pairs); on the first 80 documents (21,784 tokens) of the open mixed corpus, BPB-inf differs from 80× brute-force retraining by only `3.5e-5`;
  - **Continuous threshold semantics**:
    - **`loo=1`**: Deducts iff the input matches a training document 100% (exact `SEP · d · SEP` membership, including duplicated training documents, or 100% unique-span union coverage such as verbatim excerpts)—implements exact document-level LOO **under fixed global discounts** on training sets (differing from discount-refit LOO only by $`O(L_e / N)`$, the single-document token share), and automatically becomes a no-op on clean test documents with no 100% match (`0.0000` BPB shift on clean ZH/EN);
    - **`0 < loo < 1` (e.g. `0.5`)**: Deducts the closest training document whenever unique-span union coverage satisfies $`\mathrm{overlap}(d, d') \ge \tau`$, recovering held-out BPB across 90%–100% near-duplicates (`0.3631 → 1.6229` at 98% overlap) while shifting clean ZH/EN BPB by only `+0.002`–`+0.005`;
    - **`loo=0`**: **Always** deducts the closest matching training document whenever any unique match exists;
  - **Performance**: Standard and LOO scoring share a single templated `score_doc<Compact, LOO>` loop, with `LOO=false` compiled down to a zero-overhead hot loop. On a 300 MB open corpus (32 threads, `unpack=True`), `loo=1` reaches **85–106 MB/s** on training documents (~3–3.5 s for a full 300 MB LOO pass) and **141–171 MB/s** on clean held-out sets, while `loo=0.5` reaches **82–95 MB/s** on training and **121–151 MB/s** on eval.

### Fixed & Hardened
- **Fix false out-of-vocabulary errors on single-token vocabularies ($`V = 1`$)**: 1-ulp floating-point overshoot (`p = 1 + ulp`) could produce per-token bits around `-3e-16`, whose negative per-document sum collided with the OOV error sentinel. OOV detection now uses an independent `std::atomic<int> bad_tok` flag, and per-token bits are floored at `0.0` (guaranteeing non-negative `scores()` and `ppl() >= 1`).
- **Mathematical & code unification**: Explicitly defines $`D(0) = 0`$ for the discount function and unifies root-level ($`k = 0`$) unigram and higher-order transition $`c^\ast`$ lookups into a single `cstar_ext<LOO>` template; the single-file C++17 core is **2,882 lines** (~**707 KB** compiled).
- **Tests & documentation**: Adds all-order machine-precision LOO parity checks, threshold monotonicity, 100% excerpt and near-duplicate contamination tests, invalid-input and $`V = 1`$ regressions (ASan + UBSan / TSan clean); bilingual docs updated with full derivations, API notes, and benchmarks.

</details>

## [0.1.0] - 2026-12-12

Initial release. One Shrinkage-MKN model supports orders from 1 to infinity, `.agm` storage, and autoregressive generation.

<details>
<summary>Full release notes</summary>

### Core Algorithm & Mathematical Model
- **Strictly unified any-order Shrinkage-MKN**: One mathematical definition and one index support every order $`1 \le n \le \infty`$ (derivations in [algorithm_en.md](https://github.com/bojone/any-gram/blob/v0.1.3/docs/algorithm_en.md)):
  - **Corpus-wide prior & empirical-Bayes shrinkage**: Pools per-order histograms weighted by effective sample size $`n_{k,2}`$ to estimate a shared global prior $`\bar{D} = (\bar{D}_1, \bar{D}_2, \bar{D}_3)`$, shrinks each order's Chen & Goodman discounts toward $`\bar{D}`$ by $`n_{k,r+1}`$, and takes the suffix minimum capped at $`\bar{D}`$, eliminating both high-order Good-Turing singleton degeneration ($`D_1 \to 1`$) and mid-to-high-order non-monotone humps without any fixed order cutoff or bucket;
  - **Fit once, query any order**: The global prior, continuation discounts, and repeat-only suffix automaton depend only on the corpus, never on $`n`$. Fitting `AnyGram(order='inf')` once answers any finite-order query via `score(docs, order=n)` bit-identically to fitting order $`n`$ separately, and converges strictly to $`\infty`$ once $`n - 1`$ exceeds the longest matched context;
  - **Strictly positive normalized distributions**: Produces valid positive probabilities at every order and context with built-in `ppl` and `bpb` (overcoming raw infini-gram's 56–59% zero-probability rate on deduplicated held-out sets).

### Indexing Engine, Scoring & Storage Format
- **Suffix-automaton / suffix-tree duality & parallel construction**: Exploiting Blumer's duality ($`S_{\mathrm{rep}} \cong \mathrm{ST}(T^R)`$ internal nodes; forward transitions == Weiner links of $`\mathrm{ST}(T^R)`$), combines a parallel reversed suffix array (5/3-token bucketing + lock-free batched prefix doubling + parallel Kasai LCP), zero-coupling `lcp == 0` parallel suffix-tree construction, and `ISA`-free order-preserving LF mapping with 3-line direct-climb virtual-tree Weiner links (automatic HLD fallback above depth 512) to build the repeat-only sub-automaton directly in $`O(M)`$ linear space—never materializing the ~77% unique-prefix states.
- **Non-longest-suffix lemma & $`O(1)`$ telescoping interval jumps**: Streaming scoring and sampling perform at most one transition lookup per suffix-link ancestor, skipping entire non-maximal and unique-suffix intervals exactly in $`O(1)`$ via block-local prefix products and high-precision log-prefix sums; finite-order queries lazily cache sparse top-level backoff weights (`top_vals`) over $`S_{\mathrm{rep}}`$ using a Poppy rank bitvector.
- **Lossless succinct `ANYGRAM1` format & automatic 32/64-bit indexing**: Stores only `occ >= 2` repeated states (`SparseU8` + `CompactCSR` + 6/8-byte adaptive packed edges + ~84% closed-form `gamma_cont` recovery) plus the raw token stream in **12–17 B/token** (~1.39× empirical Shannon entropy lower bound), with millisecond zero-copy `mmap` loading (3.2–4.3 ms) and cache-line-aligned 32/64-byte `FlatNode` expansion (`unpack=True`). Automatically switches to 64-bit indices beyond the 32-bit threshold (~5 GB text), paired with parallel POSIX `pwrite` + Linux writeback pipelining for tens to hundreds of GB on a single node.

### API, Benchmarks & Verification
- **Lightweight Python API & minimal dependencies**: Pure C++17 core with `numpy` as the sole runtime dependency; exposes `AnyGram.fit` (nested sequences, 2D NumPy arrays, or zero-copy `(flat_uint32, lens_uint32)` / `memmap`), `score / scores / bpb / ppl`, exact next-token distributions (`next_probs`), autoregressive sampling (`generate` with optional empty prefix, greedy/temperature decoding, `eos_token`, and deterministic `SplitMix64` seeding), and context-manager cleanup (`with AnyGram.load(...) as lm:`).
- **Open benchmarks & large-scale validation** (see [benchmarks_en.md](https://github.com/bojone/any-gram/blob/v0.1.3/docs/benchmarks_en.md)):
  - **96 MB / 300 MB / 900 MB open mixed corpora**: 900 MB (100k vocab) trains and saves in **7.2 s / 6.69 GB peak RSS** (**82× / 117×** faster than KenLM-6 probing / trie-q8 and **29×** faster than official infini-gram's SA indexer) with a **2.81 GB** model and **273–303 MB/s** 32-thread throughput; BPB-6 matches KenLM-6 within 0.01%–0.11%, while $`n = \infty`$ on the same index beats KenLM-6 across all six settings (**0.25%–1.31%** lower mixed BPB, **0.8%–4.4%** lower code BPB);
  - **10 GB / 30 GB scaling**: 10 GB mixed ZH/EN/code (2.06B tokens, 64 threads) builds in **2.1 min / 118.5 GB** with a **28.4 GB** model (`1.1820 / 1.1535` BPB-6 / BPB-inf); 30 GB WuDao Chinese (6.94B tokens, 64 threads) builds in **7.6 min / 390.6 GB** with a **109.8 GB** model (`1.3247 / 1.2786` BPB-6 / BPB-inf).
- **Test suite, bilingual docs & cross-platform wheels**: Independent pure-Python brute-force enumeration parity ($`\lt 10^{-14}`$), 32/64-bit and compact/`mmap`/`unpack` roundtrip checks, long-document parallel sorting, depth-over-512 HLD fallback, and ASan + UBSan / TSan verification; full bilingual documentation and `cibuildwheel` Linux / macOS / Windows wheels with automated PyPI publishing.

</details>
