[[中文](CHANGELOG.md)|English]

# Changelog

This file records any-gram releases starting from the initial release **`0.1.0`** (newest first). All future releases will be logged here.

---

## [0.1.2] - Unreleased

### Performance
- **Accelerated document-level LOO scoring engine (bit-equivalent within $`2.1 \times 10^{-16}`$ max rel diff; zero public API, C ABI, or `ANYGRAM1` format changes)**:
  - **Kahn topological aggregation on the induced suffix-link tree**: `build_excl_table` records only each position's representative state $`r_i`$ and merges counts and outgoing edges bottom-up in $`O(|T|)`$ via a Kahn queue (replacing per-position full ancestor walks), then propagates `eff_e` and `d_cstar` directly along cached local `parent[vi]` indices;
  - **Unified open-addressing map & inlined first edge**: Replaces per-document `std::unordered_map` allocations with a compact `FlatMap<K>` template and inlines each `ExclNode`'s first outgoing edge (`tok0 / cnt0`);
  - **Training-stream fast path & neighbor LCPs**: Parallel slice verification detects when the queried batch matches the stored training stream, bypassing per-document searches and computing document-start uniqueness (`leaf_from`) once from lexicographically adjacent document LCPs;
  - **Shared `score_step` & many-core scaling**: Extracts `score_step<Compact, LOO>` and reduces per-ancestor exclusion lookups from 5 to 2 (with lazy backoff-cache updates); raises the internal thread cap from `64` to `256`;
  - **Measured throughput**: On the 300 MB open corpus (32 threads, `unpack=True`), `loo=1` rises from **85–106 MB/s to 160–167 MB/s** on training documents (~1.8 s for a full 300 MB LOO pass) and **183–186 MB/s** on eval, while `loo=0.5` reaches **162–163 MB/s** on training and **174–176 MB/s** on eval; scaling the same corpus to 64 / 92 threads cuts the full 300 MB training LOO pass to **1.10 s (271.5 MB/s)** and **0.95 s (315.9 MB/s)** respectively. Adds adversarial same-length non-training and long duplicate/empty document regression tests (ASan + UBSan clean).

---

## [0.1.1] - 2026-12-13

### Added
- **Zero-retrain document-level leave-one-out (LOO) & anti-contamination scoring (`loo` parameter on `score / scores / bpb / ppl`)**: Without changing the `.agm` index or adding a single byte of storage, a unified numeric `loo` argument (default `-1.0`; negative disables LOO, `[0, 1]` sets the overlap threshold; requires a model fitted with `order >= 2` or `'inf'`) serves both in-corpus cross-validation and contamination-aware evaluation of unknown test sets (derivations in [algorithm_en.md](algorithm_en.md) Section 5):
  - **Exact dynamic deduction engine**: Exploiting suffix-automaton `endpos` subset invariance and an exact three-way decomposition of left-continuation count $`c^\ast`$ deduction, a single $`O(L_e)`$ scan of excluded document $`e`$ dynamically deducts its raw counts, $`c^\ast`$, per-level backoff weights $`\gamma`$, and unique leaves at scoring time while preserving $`O(1)`$ telescoping interval jumps. Under fixed global discounts $`\hat{D}_k`$, per-token error versus brute-force leave-one-doc-out retraining is $`< 10^{-12}`$ (max `3.6e-13` across 20,000 randomized corpora / 744k document–order pairs); on the first 80 documents (21,784 tokens) of the open mixed corpus, BPB-inf differs from 80× brute-force retraining by only `3.5e-5`;
  - **Continuous threshold semantics**:
    - **`loo=1`**: Deducts iff the input matches a training document 100% (exact `SEP · d · SEP` membership, including duplicated training documents, or 100% unique-span union coverage such as verbatim excerpts)—implements exact document-level LOO **under fixed global discounts** on training sets (differing from discount-refit LOO only by $`O(L_e / N)`$, the single-document token share), and automatically becomes a no-op on clean test documents with no 100% match (`0.0000` BPB shift on clean ZH/EN);
    - **`0 < loo < 1` (e.g. `0.5`)**: Deducts the closest training document whenever unique-span union coverage satisfies $`\mathrm{overlap}(d, d') \ge \tau`$, recovering held-out BPB across 90%–100% near-duplicates (`0.3631 → 1.6229` at 98% overlap) while shifting clean ZH/EN BPB by only `+0.002`–`+0.005`;
    - **`loo=0`**: **Always** deducts the closest matching training document whenever any unique match exists;
  - **Performance**: Standard and LOO scoring share a single templated `score_doc<Compact, LOO>` loop, with `LOO=false` compiled down to a zero-overhead hot loop. On a 300 MB open corpus (32 threads, `unpack=True`), `loo=1` reaches **85–106 MB/s** on training documents (~3–3.5 s for a full 300 MB LOO pass) and **141–171 MB/s** on clean held-out sets, while `loo=0.5` reaches **82–95 MB/s** on training and **121–151 MB/s** on eval.

### Fixed & Hardened
- **Fix false out-of-vocabulary errors on single-token vocabularies ($`V = 1`$)**: 1-ulp floating-point overshoot (`p = 1 + ulp`) could produce per-token bits around `-3e-16`, whose negative per-document sum collided with the OOV error sentinel. OOV detection now uses an independent `std::atomic<int> bad_tok` flag, and per-token bits are floored at `0.0` (guaranteeing non-negative `scores()` and `ppl() >= 1`).
- **Mathematical & code unification**: Explicitly defines $`D(0) = 0`$ for the discount function and unifies root-level ($`k = 0`$) unigram and higher-order transition $`c^\ast`$ lookups into a single `cstar_ext<LOO>` template; the single-file C++17 core is **2,882 lines** (~**707 KB** compiled).
- **Tests & documentation**: Adds all-order machine-precision LOO parity checks, threshold monotonicity, 100% excerpt and near-duplicate contamination tests, invalid-input and $`V = 1`$ regressions (ASan + UBSan / TSan clean); bilingual docs updated with full derivations, API notes, and benchmarks.

---

## [0.1.0] - 2026-12-12

### Core Algorithm & Mathematical Model
- **Strictly unified any-order Shrinkage-MKN**: One mathematical definition and one index support every order $`1 \le n \le \infty`$ (derivations in [algorithm_en.md](algorithm_en.md) Sections 1–2):
  - **Corpus-wide prior & empirical-Bayes shrinkage**: Pools per-order histograms weighted by effective sample size $`n_{k,2}`$ to estimate a shared global prior $`\bar{D} = (\bar{D}_1, \bar{D}_2, \bar{D}_3)`$, shrinks each order's Chen & Goodman discounts toward $`\bar{D}`$ by $`n_{k,r+1}`$, and takes the suffix minimum capped at $`\bar{D}`$, eliminating both high-order Good-Turing singleton degeneration ($`D_1 \to 1`$) and mid-to-high-order non-monotone humps without any fixed order cutoff or bucket;
  - **Fit once, query any order**: The global prior, continuation discounts, and repeat-only suffix automaton depend only on the corpus, never on $`n`$. Fitting `AnyGram(order='inf')` once answers any finite-order query via `score(docs, order=n)` bit-identically to fitting order $`n`$ separately, and converges strictly to $`\infty`$ once $`n - 1`$ exceeds the longest matched context;
  - **Strictly positive normalized distributions**: Produces valid positive probabilities at every order and context with built-in `ppl` and `bpb` (overcoming raw infini-gram's 56–59% zero-probability rate on deduplicated heldout sets).

### Indexing Engine, Scoring & Storage Format
- **Suffix-automaton / suffix-tree duality & parallel construction**: Exploiting Blumer's duality ($`S_{\mathrm{rep}} \cong \mathrm{ST}(T^R)`$ internal nodes; forward transitions == Weiner links of $`\mathrm{ST}(T^R)`$), combines a parallel reversed suffix array (5/3-token bucketing + lock-free batched prefix doubling + parallel Kasai LCP), zero-coupling `lcp == 0` parallel suffix-tree construction, and `ISA`-free order-preserving LF mapping with 3-line direct-climb virtual-tree Weiner links (automatic HLD fallback above depth 512) to build the repeat-only sub-automaton directly in $`O(M)`$ linear space—never materializing the ~77% unique-prefix states.
- **Non-longest-suffix lemma & $`O(1)`$ telescoping interval jumps**: Streaming scoring and sampling perform at most one transition lookup per suffix-link ancestor, skipping entire non-maximal and unique-suffix intervals exactly in $`O(1)`$ via block-local prefix products and high-precision log-prefix sums; finite-order queries lazily cache sparse top-level backoff weights (`top_vals`) over $`S_{\mathrm{rep}}`$ using a Poppy rank bitvector.
- **Lossless succinct `ANYGRAM1` format & automatic 32/64-bit indexing**: Stores only `occ >= 2` repeated states (`SparseU8` + `CompactCSR` + 6/8-byte adaptive packed edges + ~84% closed-form `gamma_cont` recovery) plus the raw token stream in **12–17 B/token** (~1.39× empirical Shannon entropy lower bound), with millisecond zero-copy `mmap` loading (3.2–4.3 ms) and cache-line-aligned 32/64-byte `FlatNode` expansion (`unpack=True`). Automatically switches to 64-bit indices beyond the 32-bit threshold (~5 GB text), paired with parallel POSIX `pwrite` + Linux writeback pipelining for tens to hundreds of GB on a single node.

### API, Benchmarks & Verification
- **Lightweight Python API & minimal dependencies**: Pure C++17 core with `numpy` as the sole runtime dependency; exposes `AnyGram.fit` (nested sequences, 2D NumPy arrays, or zero-copy `(flat_uint32, lens_uint32)` / `memmap`), `score / scores / bpb / ppl`, exact next-token distributions (`next_probs`), autoregressive sampling (`generate` with optional empty prefix, greedy/temperature decoding, `eos_token`, and deterministic `SplitMix64` seeding), and context-manager cleanup (`with AnyGram.load(...) as lm:`).
- **Open benchmarks & large-scale validation** (see [benchmarks_en.md](benchmarks_en.md) and [distinction_en.md](distinction_en.md)):
  - **96 MB / 300 MB / 900 MB open mixed corpora**: 900 MB (100k vocab) trains and saves in **7.2 s / 6.69 GB peak RSS** (**82× / 117×** faster than KenLM-6 probing / trie-q8 and **29×** faster than official infini-gram's SA indexer) with a **2.81 GB** model and **273–303 MB/s** 32-thread throughput; BPB-6 matches KenLM-6 within 0.01%–0.11%, while $`n = \infty`$ on the same index beats KenLM-6 across all six settings (**0.25%–1.31%** lower mixed BPB, **0.8%–4.4%** lower code BPB);
  - **10 GB / 30 GB scaling**: 10 GB mixed ZH/EN/code (2.06B tokens, 64 threads) builds in **2.1 min / 118.5 GB** with a **28.4 GB** model (`1.1820 / 1.1535` BPB-6 / BPB-inf); 30 GB WuDao Chinese (6.94B tokens, 64 threads) builds in **7.6 min / 390.6 GB** with a **109.8 GB** model (`1.3247 / 1.2786` BPB-6 / BPB-inf).
- **Test suite, bilingual docs & cross-platform wheels**: Independent pure-Python brute-force enumeration parity (`< 1e-14`), 32/64-bit and compact/`mmap`/`unpack` roundtrip checks, long-document parallel sorting, depth->512 HLD fallback, and ASan + UBSan / TSan verification; full bilingual documentation and `cibuildwheel` Linux / macOS / Windows wheels with automated PyPI publishing.
