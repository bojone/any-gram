[Home](../README_en.md) · [Distinction](distinction_en.md) · [User Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Changelog](CHANGELOG_en.md) &nbsp;|&nbsp; [中文](implementation.md) / **English**

# Implementation Walkthrough

This document maps each subsystem of `any-gram` directly to the source code (`any_gram/_core.cpp`, 4,402 lines; `any_gram/core.py`, 382 lines; `any_gram/_binding.py`, 143 lines), covering key engineering details and edge cases. For mathematical derivations, see [Algorithm & Mathematical Principles](algorithm_en.md).

---

## 1. Module Map & Core Primitives

`any-gram` has zero third-party C++ dependencies and depends only on `numpy` at runtime:

- `any_gram/_core.cpp`: Complete C++17 engine covering indexing, discount estimation, scoring, probability lookup, sampling, compaction, and binary I/O, exporting a pure C ABI via `AG_API` (`__declspec(dllexport)` on Windows, `visibility("default")` on POSIX).
- `any_gram/_binding.py`: Thin `ctypes` loader preferring the ABI-matched prebuilt `_core{EXT_SUFFIX}` extension via `sysconfig.get_config_var('EXT_SUFFIX')`, with automatic fallback compilation (`g++`/`clang++`/`cl`) to a writable directory or temp directory (cleaning up partial outputs on failure).
- `any_gram/core.py`: Thin Python front end (`AnyGram`) handling argument normalization, defensive validation, and resource lifetime.

Core reusable building blocks inside `_core.cpp`:

| Primitive | Purpose & Details |
| :--- | :--- |
| `Vec<T>` | Dual-mode array: owns `std::vector<T>` during build, or binds a read-only zero-copy `mmap` slice (`ptr + len`) after `load()`. `map()` validates counts and 8-byte padding; `own()` materializes owned memory during `unpack=True`. |
| `MMapFile` | Cross-platform read-only memory mapping (POSIX `open + fstat + mmap(PROT_READ, MAP_PRIVATE)`; Windows `CreateFileA + CreateFileMappingA + MapViewOfFile`), closed automatically by destructor. |
| `worker_count` / `parallel_for` / `parallel_dynamic` | `worker_count(size_t n, int req)` compares work size as `size_t` to prevent narrowing overflow above $`2^{31}-1`$ states; `clamp_threads` bounds `[1, 256]`; `parallel_dynamic` uses lock-free `atomic<size_t>` block stealing for skewed workloads. |
| `parallel_bucket_sort` | Parallel counting sort (`key_of(i) < 0` skips items), capping workers at 8 when bucket count exceeds $`262144`$ to bound per-thread histogram memory; shared by `parallel_sa_lcp` 1-gram sort and `fit_impl` BWT bucketing. |
| `RankBits` | Two-level Poppy rank bitvector: 1 bit/item in `bits` plus one 24-byte `RankBlock{uint64_t base; uint16_t sub[8];}` per 512 bits (~1.375 bits/item total) for $`O(1)`$ `contains(i)` and `rank(i)`. |
| `SparseU8<WideT>` | Byte array + sorted overflow table: values below $`255`$ (`OV = 255`) live inline in `main[i]`; rare values $`\ge 255`$ store `255` and binary-search `(ov_idx, ov_val)`. |
| `CompactCSR` | One exact 64-bit base `blk_off` per 256 states + `uint16_t` local offsets (~2.03 B/state); rare blocks spanning $`\ge 65536`$ edges set a bit in `heavy_blk` and store 257 exact 64-bit offsets in `heavy_off`. |
| `FlatNode<IdxT>` | Cache-line-aligned AoS state for `unpack=True`: `alignas(32/64)` packing `edge_begin / link / len / occ / tot_cs / cstar / gamma` (`static_assert` enforces 32 B for 32-bit, 64 B for 64-bit), collapsing 5–7 array misses per hop into 1 cache line. |

---

## 2. Index Representation (`SAM<IdxT>` & `AnyGramModel<IdxT>`)

- **Smooth 4-tier per-field index widths + 5-byte `U40`**: `fit_dispatch` decouples build arrays by actual value range into position/length/count `PosT` (`sa / isa / lcp / bwt_pos / st_len / st_occ / st_tot`), repeated-state ID `StateT` (`leaf_parent / st_link`), and edge offset `EdgeT` (`st_ehd`), replacing monolithic 8-byte `uint64_t` arrays above 32 bits with byte-aligned 5-byte unsigned 40-bit integers `struct U40` (`sizeof == 5, alignof == 1`, zero word-tearing races under parallel scatter writes, covering up to $`2^{40} \approx 1.1 \times 10^{12}`$):
  - Tier 0 ($`M \lt 2^{31} - 64`$, 0–10 GB): `IdxT=u32, PosT=u32, StateT=u32, EdgeT=u32` (**37.0 B/token** on 10 GB; auto-fallback on `E_rep` overflow);
  - Tier 1 ($`M \lt 2^{32} - 64`$, 10–20 GB): `IdxT=u64, PosT=u32, StateT=u32, EdgeT=U40` (**38.2 B/token** on 10 GB, only +3.2% across 10 GB);
  - Tier 2 ($`M \ge 2^{32} - 64`$ and $`S_{\mathrm{rep}} \lt 2^{32} - 1`$, 20–60 GB): `IdxT=u64, PosT=U40, StateT=u32, EdgeT=U40` (**38.5 B/token** on 30 GB; **39.7 B/token** on 10 GB);
  - Tier 3 ($`S_{\mathrm{rep}} \ge 2^{32} - 1`$, 60 GB–5 TB): `IdxT=u64, PosT=U40, StateT=U40, EdgeT=U40` (**40.3 B/token** on 30 GB; **41.6 B/token** on 10 GB, flat up to 5 TB).
  `compact_from` encodes `ANYGRAM1` directly from these narrow build arrays without materializing 8-byte intermediates, keeping the binary format 100% unchanged (header `flags` bit 0 records `IdxT` width).
- **Packed edges & vocab cap $`V \lt 2^{23}`$**: `SAM<IdxT>` packs each edge as `(uint64_t(w) << TOK_SHIFT) | uint64_t(dst)` with `TOK_SHIFT = 32` (32-bit) or `40` (64-bit, supporting up to $`2^{40}`$ states and leaving 24 high bits for token IDs + `SEP = V`, hence $`V \lt 2^{23}`$ ≈ 8.38M). Sorting `uint64_t` orders edges by token directly; lookups scan linearly for out-degree $`\le 8`$ and binary-search above.
- **Repeat-only sub-automaton (`S_rep`) + raw stream (`corpus`)**: ~77% of full SAM states are `occ == 1` unique prefixes. `AnyGramModel` **never materializes unique-prefix states**, keeping only root `0` and repeated states `1..S_rep-1` (~23% of states, ~53% of edges). Edges targeting a unique prefix at position `pos` encode target `S_rep + pos`, paired with the raw stream `corpus = SEP doc_0 SEP ... SEP` (`uint16_t` when $`V \lt 65535`$, `uint32_t` otherwise).
- **Per-state stats & closed-form backoff weights**: `len`, `occ`, `cstar`, and `tot_cs` live only on `S_rep` as `SparseU8`; `deg_non_sep(v)` and `eff_count(v) = occ(v) - occ_any(sep_dst(v))` are computed inline in $`O(1)`$ (since `SEP = V` is the largest ID, any `SEP` edge is always the last edge `ee - 1`). ~84% of `gamma_cont` values match the exact closed form `closed_gamma(tot, deg, D)` ($`D_{L+1,1}`$ when `tot == deg`, or $`D_{L+1}(\mathrm{tot})/\mathrm{tot}`$ when `deg == 1`); `compact()` checks bit-equality and stores only the ~16% exceptions via `RankBits gamma_idx` + `gamma_vals`.
- **Discount table & interval-product cache**: `D_glob[3]` and trimmed variable-length `D_cont` (index `k - 2` = order `k`, final row = `D_glob`; trailing rows equal to `D_glob` are popped so high-order lookups stay in L1 cache—e.g. only 5 rows on 10 GB). `prepare_products()` rebuilds 32-entry block-local `prefix_products` and `long double` `prefix_logs` on fit/load (not serialized), giving $`O(1)`$ underflow-safe `interval_product(a, b)`.
- **Lazy finite-order top cache**: `top_idx` (`RankBits`), `top_vals`, and `D_top[3]` are not serialized and are built on demand by `prepare_top(q_order)` over `S_rep` on first finite-order query.
- **OS-backed large allocations & zero-copy input**: Large build-time buffers and persistent `Vec<T>` storage (`BigVec`, blocks $`\ge 1`$ MiB) are allocated directly from the OS via `mmap` (Linux/macOS) or `VirtualAlloc` (Windows) and returned immediately to the kernel on deallocation instead of lingering in per-thread `malloc` arenas; on Linux, `madvise(MADV_HUGEPAGE)` enables Transparent Huge Pages (THP) to reduce TLB misses and page-fault overhead during large scans and suffix jumps. Contiguous `int32` token arrays (such as the direct output of BytePiece `encode_batch_flat`) are viewed as `uint32` without copying, while `vocab_size` upper-bound checks strictly reject negative or out-of-range IDs.
- **Compile-time `View<Compact>`**: `Compact = true` reads succinct `mmap` containers, `Compact = false` reads `FlatNode` arrays—one unified implementation across scoring, `next_probs`, and `generate` with zero runtime layout branches.

---

## 3. Build Pipeline (`ag_fit` → `fit_impl`)

![any-gram Parallel Suffix-Tree Duality and Any-Order Inference Architecture](assets/architecture_en.svg)

`fit_impl<IdxT>` validates all `tokens[i] < vocab_size` in parallel. For `order == 1` or empty corpora (`N + n_docs == 0`), `init_trivial()` creates a single-root placeholder and runs `compact()` so persistence stays uniform. Otherwise five stages run:

1. **Reversed stream & parallel SA + Kasai LCP (`parallel_sa_lcp`)**:
   - Build reversed stream $`T^R`$ in parallel across documents (values shifted by `+1`, padded with eight `0` sentinels; stored as `uint16_t` when $`V \lt 65535`$ to halve memory, else `uint32_t`).
   - Run `parallel_bucket_sort` for 1-gram buckets, split oversized 1-gram buckets ($`\gt \max(2^{18}, M / P)`$) in parallel by their 2nd token to eliminate many-core stragglers, then refine tasks largest-first via lock-free work stealing with **5-token** (`uint16_t`: 4 tokens packed into `uint64_t`) or **3-token** (`uint32_t`: 2 tokens) sorting, resolving ties $`\le 64`$ up to depth 32 via `cmp32`.
   - Split residual ties into `large` (`> 64`, single-block stealing) and `small` (`<= 64`, 512-batched stealing to eliminate atomic contention) for $`O(M \log M)`$ parallel prefix doubling: 2-item direct compare, stack insertion sort for $`\le 16`$, and `isa` updates only on split sub-blocks. Record `rank_of_last = isa[M - 1]`, compute `lcp` in parallel via Kasai in $`O(M / P)`$, and release `isa`.
2. **Zero-coupling parallel reversed suffix tree (`build_suffix_tree`)**:
   - Every 1-gram bucket boundary `b_off[b]` strictly has `lcp[b_off[b]] == 0`, decomposing $`\mathrm{ST}(T^R)`$ below root `0` into disjoint subtrees. Consecutive 1-gram buckets are greedily grouped into ~`2 * nt` balanced ranges; worker threads run independent monotonic stacks (reserving `(hi - lo) / 3 + 16`, tracking exact tree `max_depth`), release `lcp`, and copy results with global ID offsets into `st_link / st_len / st_occ / st_cstar` and `leaf_parent` while freeing local chunks.
3. **BWT bucketing & parallel virtual-tree Weiner links (`build_weiner_links`)**:
   - Run `parallel_bucket_sort` by right-extension token $`w = T^R[\mathrm{SA}_R[i] - 1] - 1`$ to build `bwt_off / bwt_pos`, then release $`T^R`$.
   - Natural corpora have average $`\mathrm{ST}(T^R)`$ depth ~3.5–4.5 (max ~150–220). Whenever `max_depth <= 512`, HLD is skipped in favor of a zero-memory 3-line direct-climb `lca(u, v)`; pathological deep trees (`max_depth > 512`) automatically invoke `build_hld` (`group_by_key` + BFS + heavy chains) for strict $`O(\log S_{\mathrm{rep}})`$ worst-case bounds.
   - Process non-empty token buckets largest-first in two lock-free passes: Pass 1 (`need_dst = false`) counts degrees skipping all `lf_of` and target `lca` calls; after prefix-summing `edge_head`, Pass 2 (`need_dst = true`) scatters packed edges via `ISA`-free LF mapping and releases `bwt_pos`. `parallel_dynamic` sorts per-state edges (`<= 32` insertion sort, else `std::sort`), and `b_off` populates `root_trans`.
4. **Full-order discounts, raw corpus, backoff weights & 1st-order base (`estimate_discounts`)**:
   - `estimate_discounts` accumulates full-order $`c^\ast`$ histograms in parallel over `S_rep` and `(sa, leaf_parent)`: orders `< hot` (`hot = 256`) use thread-local counters while longer orders use shared atomics; suffix differences recover singleton counts `n[0]`, followed by `D_glob`, shrinkage + suffix-minimum `D_cont`, interval-product caches, and **immediate release of `sa` and `leaf_parent`** (reclaiming peak memory before allocating `corpus` or `FlatNode`).
   - Write `corpus16` / `corpus32` in parallel across documents; build `p_emp` and `p1` from `root_trans`; then compute `tot_cs` and `gamma_cont` in one parallel pass over `S_rep` (when `compact=False`, fuse directly into `FlatNode` writes and immediately release `link/len/occ/edge_head/cstar`, eliminating `tot_cs / gamma_cont` allocation and the second copy pass).
5. **In-place compaction (`compact()`)**:
   - Build `gamma_idx / gamma_vals`, adaptive 32-bit `link32` / `root32` (`build_slim32`), four `SparseU8` tables, and `CompactCSR`. When $`V \lt 65535`$ and $`S_{\mathrm{rep}} + M \le 2^{32}`$, `pack_edges6` packs 6-byte edges forward in place within the 8-byte `edge_td` buffer (reclaiming tail pages via `madvise(MADV_DONTNEED)` on Linux), releasing all wide build arrays.

---

## 4. Streaming Scoring, Next-Token Probabilities & Sampling

- **Shared state machine `Cursor`**: Tracks `(v_rep, l_rep, in_leaf, leaf_pos, l)` with inline `leaf_next`, `apply_hits`, and `advance`, shared across `score_impl`, `fill_next_probs`, and `sample_impl`. On a unique leaf, advancing checks `corpus[leaf_pos + 1] == w`; mismatching falls straight back to `v_rep`.
- **Batch scoring (`ag_score` → `score_impl`)**: Documents are sorted longest-first, scored via `parallel_dynamic` (blocks of 8, or 4 under LOO), and reduced deterministically in document order. Walking `S_rep` ancestors calls **`trans(cur, w)` at most once per ancestor**—combining maximal `cstar`, non-maximal `interval_product`, and recording the first any-edge and repeat-edge hits into `Hit{dst, rep, len, rep_len}` while prefetching the next `FlatNode`—then advances via `st.apply_hits(...)` with zero duplicate edge lookups.
- **Lazy finite-order preparation (`prepare_top_impl`)**: `resolve_query_order` validates the query order and triggers `prepare_top(order)`. It scans `S_rep` only, recovers exact raw singletons via $`n_1^{\mathrm{raw}}(n) = (M - n + 1) - \sum \mathrm{occ}[v]`$ to compute `D_top`, and populates sparse `top_vals` indexed by `RankBits top_idx` for repeated states covering length `order - 1`.
- **Zero-retrain document-level LOO & anti-contamination scoring (`ag_score_loo` → `score_impl` → `score_doc<Compact, LOO>` / `score_step<Compact, LOO>`)**: Standard and LOO scoring share one templated per-token routine `score_step<Compact, LOO>` and `Cursor::apply_hits<Compact, LOO>`; `if constexpr` compiles `LOO=false` down to the zero-overhead native hot loop. On first LOO call, `loo_total_tokens` and `loo_tot_c1` are computed lazily once (zero `.agm` format change). Each worker thread reuses one `ExclTable` across documents (unified open-addressing `FlatMap<K>` replacing per-document `std::unordered_map` allocations, POD `ExclNode`s with an inlined first continuation edge `tok0 / cnt0`, and a flat `std::vector<ExclEdge>` overflow pool): when parallel slice verification confirms the query matches the stored training stream `SEP · d_0 · SEP · ... · SEP`, per-document lookups are skipped and prefix uniqueness (`leaf_from`) is derived once from lexicographically adjacent document LCPs; otherwise `find_exact_doc` tests exact `SEP · d · SEP` membership (recording `leaf_from`), falling back to `find_matched_doc` which maintains one `last_end` per candidate document to accumulate unique-span union coverage `[i - st.l + 1, i]` in $`O(1)`$/step and deducts the top document iff `best.cnt > 0 && best.cnt >= threshold * L`. `build_excl_table` records only each position's representative state `st.v_rep` and merges counts and outgoing edges bottom-up in $`O(|T|)`$ via Kahn topological order on the induced suffix-link tree (also propagating `eff_e` and `d_cstar` directly along cached local `parent[vi]` indices). The scoring loop probes the exclusion map once per ancestor, filters dead states via `alive_dst` / `cstar_at`, and lazily updates backoff weights via `ensure_cont_cache` / `top_gamma_loo` (with `disc_of(0) = 0`). On 300 MB (32 threads, `compact=False`), `loo=1` reaches **218 MB/s** on training documents (1.38 s for a full 300 MB LOO pass; **407 MB/s** at 64 threads) and **580 MB/s** on clean eval (matching non-LOO), while `loo=0.5` reaches **498 MB/s** on clean eval. Out-of-vocabulary tokens set an independent `std::atomic<int> bad_tok` flag (never overloading negative `doc_bits` sentinels), and per-token bits are floored at `0.0` so 1-ulp overshoot (`p = 1 + ulp` on $`V = 1`$ corpora) never yields negative bits.
- **Exact distribution & autoregressive sampling (`ag_next_probs` / `ag_generate` → `sample_impl`)**: Unified behind a single virtual `ModelBase::sample` and `sample_impl`. After advancing `prefix`, `out_probs != nullptr` calls `fill_next_probs` (accumulating non-`SEP` edges along the suffix chain onto `prod * p1[w]`) for a normalized `float64[V]` (summing to 1 within ~$`10^{-16}`$ floating-point rounding); otherwise it generates up to `max_tokens` supporting greedy (`temperature=0`), exact (`temperature=1`), or numerically stable `pow(p / pmax, 1/T)` sampling with a deterministic `SplitMix64` PRNG, stopping early on `eos_token`.
- **Full-prefix geometric cache (`PrefixCache`, C API `ag_score_cache` / `ag_next_probs_cache` / `ag_generate_cache` / `ag_score_delete_words_cache`)**: Each worker thread reuses one L1-resident `PrefixCache` across documents (`FlatMap<uint32_t, 1024>` + single 16-byte `Entry{val, last_t, cnt}` lazy timestamp recurrence + 64-entry power table `bp[64]`, maintaining decayed distinct count $`S_t`$ in $`O(1)`$). `score_step<Compact, LOO, RecordTail>` (with optional outputs packed into a compact `StepOut`) reuses the exact backoff mass `prod` via the Dirichlet–Witten-Bell posterior `(S * p + b * m) / (S + b * Z)` with a single `pc == nullptr` check and zero extra `Cache` template instantiations (keeping `.so` size and compile time lean); `fill_next_probs` passes the same `prod` via optional `out_prod` for `next_probs / generate`; `score_delete_words_impl<Compact, LOO>` reuses the same `PrefixCache` (forward + reverse adjoint `query_back / add_back`) and a per-document active-piece pool `active_head / active_pool` to compute cache-aware deletion perturbations for all candidates in $`O(L)`$. All existing C ABI symbols (`ag_score`, `ag_score_loo`, `ag_next_probs`, `ag_generate`, `ag_score_delete_words`, etc.) remain unchanged.

---

## 5. Single-File Binary Format (`ANYGRAM1`) & Zero-Copy `mmap`

An `.agm` file consists of a **64-byte fixed header** followed by **27 length-prefixed (`uint64_t count`), 8-byte-padded array blobs**.

### 5.1 64-Byte Header Layout (Little-Endian)

| Offset | Type | Field | Description |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `MAGIC` | Fixed magic `ANYGRAM1` |
| `8..11` | `uint32_t` | `V` | Vocabulary size ($`1 \le V \lt 2^{23}`$) |
| `12..15` | `int32_t` | `order` | Fitted order (`0` = `'inf'`, $`\ge 1`$ = finite order) |
| `16..23` | `double` | `m_prior` | Empirical-Bayes prior strength |
| `24..31` | `double` | `eps` | 1st-order additive smoothing floor |
| `32..55` | `double[3]` | `D_glob` | Corpus-wide pooled prior $`(\bar{D}_1, \bar{D}_2, \bar{D}_3)`$ |
| `56..59` | `uint32_t` | `flags` | Bit 0: `0` = 32-bit index (`uint32_t`), `1` = 64-bit index (`uint64_t`) |
| `60..63` | `uint32_t` | `reserved` | Reserved (must be `0`) |

### 5.2 Blob Sequence (27 Blobs, Each Preceded by `uint64_t count` and Zero-Padded to 8 Bytes)

| # | Blob | Element Width | Description |
| ---: | :--- | :--- | :--- |
| 0 | `layout` | `uint8_t[8]` | Adaptive widths `[link_w, root_w, edge_w, corpus_w, 0, 0, 0, 0]` (`4/8`, `4/8`, `6/8`, `2/4`) |
| 1 | `link` | `link_w` | `uint32_t(link[v] + 1)` if `link_w == 4`, else `LinkT` (length $`S_{\mathrm{rep}}`$) |
| 2–4 | `len_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(LinkT)` | `SparseU8` state lengths |
| 5 | `root_trans` | `root_w` | Root transition table (length $`V + 1`$) |
| 6–8 | `occ_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` raw occurrence counts |
| 9–12 | `csr.{blk_off, local, heavy_blk, heavy_off}` | `8 / 2 / 8 / 8` | `CompactCSR` edge offsets |
| 13 | `edge` | `6` (raw bytes) or `8` | 6-byte `(uint16_t tok, uint32_t dst)` or 8-byte packed `uint64_t` |
| 14–16 | `cstar_c.{main, ov_idx, ov_val}` | `1 / 8 / 4` | `SparseU8` left-continuation counts $`c^\ast`$ |
| 17–19 | `tot_cs_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` within-document $`\sum c^\ast`$ |
| 20–22 | `gamma_idx.{bits, rb}`, `gamma_vals` | `8 / 24 / 8` | `RankBits` + explicit `double`s for ~16% non-closed-form `gamma_cont` |
| 23 | `corpus` | `corpus_w` (`2` or `4`) | Raw stream `SEP doc_0 SEP ... SEP` (length $`M`$) |
| 24 | `p_emp` | `8` (`double`) | Empirical 1st-order distribution (length $`V`$) |
| 25 | `p1` | `8` (`double`) | KN continuation 1st-order distribution (length $`V`$) |
| 26 | `D_cont` | `24` (`double[3]`) | Trimmed variable-length continuation discounts; last row equals header `D_glob` |

### 5.3 Writeback Pipeline, Load Validation & `unpack`

- **Parallel I/O (`write_blobs_parallel`)**: On POSIX, pre-sizes via `ftruncate` and writes 32 MiB chunks across up to 16 `pwrite` threads; on Linux, pipelines 128 MiB writeback windows via `sync_file_range` + `posix_fadvise(POSIX_FADV_DONTNEED)` to bound dirty pages on 100 GB+ files.
- **Load validation (`load()`)**: Strictly verifies magic `ANYGRAM1`, header parameter bounds, exact blob lengths, exact EOF, valid per-row discount bounds in `D_cont`, and exact match between the tail row of `D_cont` and `D_glob`.
- **`unpack=True`, `fit(..., compact=False)` & re-save**: `unpack()` expands `S_rep` in parallel into cache-line-aligned `FlatNode` structs + 8-byte edges + owned `corpus / p_emp / p1 / D_cont`, releasing all compact containers and closing `mmap`; `fit(..., compact=False)` (C API `ag_fit_trainer`) fuses `FlatNode` population directly into the backoff pass and immediately frees build-time arrays, skipping `tot_cs / gamma_cont` and compact/unpack roundtrips. A subsequent `save()` compacts directly from `FlatNode` in place into the standard `ANYGRAM1` layout with zero full-table copy.
- **General $`k \ge 2`$ deletion perturbation (`score_delete_words_impl`)**: Reuses shared `detect_own_corpus` (parallel first-token bucketing + neighbor-LCP `doc_leaf_from`), compile-time-gated `score_step<Compact, LOO, RecordTail>` exact tail folding `tail_p` and shift-1 right-side upper-segment cache `Up1Slot` (zero instructions in standard scoring when `RecordTail=false`; covers `order='inf'` and `2..9`, sparsely populated via `up_lim` to eliminate repeated downstream upper walks), and precomputed candidate suffix states `suf_dst`. Left $`k`$-step conditional predictions (`del_score_step`, with cross-step `AncCache` caching `cw / par_cs`, precomputed `pair_dst`, `clamp_len`, exact finite-order raw-count top layers, and overlap estimation `est_cap`) run inline in the forward pass, followed by $`(k - 1)`$-layer right backoff-bridge restoration (`del_bridge_layer` advances bridge cursors in place from the same transition lookup, eliminating duplicate `extend_exact` calls); non-standard finite-order top nodes with degree $`\ge 16`$ cache raw discount sums lazily per worker (bounded) with exact LOO deduction.

---

## 6. Python Front End & Input Validation (`core.py`)

- `_normalize_order` accepts positive integers $`n \ge 1`$ and `'inf'` (case-insensitive; also accepts `'infinity'`, `math.inf`, `None`), rejecting booleans, non-integer floats, and invalid strings.
- `__init__` validates finite positive `m_prior` / `eps` and `n_threads >= 1`; `fit()` enforces $`1 \le V \lt 2^{23}`$ and token range bounds; `_pack_docs` accepts nested Python sequences, 2D NumPy arrays, or zero-copy `(flat, lens)` pairs while verifying non-negative lengths and `lens.sum() == len(flat)` before touching C++.
- `_resolve_query_order` forbids querying a higher order or `'inf'` on a finite-order model while letting `order=None` default to the fitted order; `_normalize_loo` and `_normalize_cache` share `_check_unit_bound`, requiring a finite number $`\le 1`$ (negative disables, `[0, 1]` sets overlap threshold or decay $`\beta`$) while rejecting booleans, non-numeric values, values `> 1`, and LOO on `order=1` models.
- Context-manager hooks (`__enter__ / __exit__`) support deterministic cleanup via `with AnyGram.load(...) as lm:`.

---

## 7. Theoretical Limits & Bottleneck Profile

To quantify how close the engine sits to information-theoretic and hardware ceilings, we audited all four resource dimensions on Xeon Platinum 8575C (48-thread fit / 32-thread scoring):

### 7.1 On-Disk Footprint vs. Empirical Shannon Entropy (300M / 50k, 59.4M tokens)

Component-wise empirical Shannon entropy of the 300M `ANYGRAM1` file (747.2 MB = **12.54 B/token**):

| Component | Measured | Empirical Entropy Floor | Overhead Source |
| :--- | ---: | ---: | :--- |
| `edge6` (6 B/edge, 66.6M edges) | 399.5 MB | ~328 MB | 16b `tok` (~12.5b entropy) + 32b `dst` (~27b) |
| `corpus16` (2 B/token) | 119.2 MB | ~94.8 MB | Fixed 16b vs ~12.7b 1st-order entropy |
| `link32` (4 B/state, 18.9M states) | 75.8 MB | ~57.3 MB | Fixed 32b vs 24.2b entropy |
| 4× `SparseU8` (`len/occ/cstar/tot_cs`) | 85.3 MB | ~26.4 MB | Byte alignment (8b) vs small integers 1–3 (2–3b) |
| `CompactCSR` (2.03 B/state) | 38.6 MB | ~5.7 MB | 16b block-local offset vs ~2.4b degree entropy |
| `gamma_vals + RankBits` | 27.8 MB | ~25 MB | Only ~16% non-closed-form `double`s stored |
| **Total** | **747.2 MB (12.54 B/tok)** | **~510–537 MB (8.5–9.0 B/tok)** | **~1.39× absolute entropy lower bound** |

Almost all of the remaining ~28% overhead pays for **byte-aligned zero-decompression `mmap` random access**. Bit-packed / Elias-Fano coding would reach ~10.0–10.5 B/token at the cost of slower `mmap` queries and heavier code; for cold archival, piping `.agm` through `zstd` directly recovers that entropy gap.

### 7.2 Peak Build RSS Breakdown (900M / 100k, 166.7M tokens)

- **Smooth tiered peak RSS**: **900M / 100k: 6.69 GB (40.1 B/token)** (900M / 16k: **9.13 GB = 38.2 B/token**); **10 GB / 50k (Tier 0): 76.2 GB (37.0 B/token)**; **30 GB / 20k (Tier 2): 267.3 GB (38.5 B/token)** (and full-`U40` Tier 3 is only 279.4 GB = 40.3 B/token).
- **Peak live working set** occurs during `build_weiner_links`: `sa` + `leaf_parent` + `bwt_pos` + `st_link/len/occ/cstar` + `edge_td` + `edge_head/deg_a` + input `tokens` (~32.9 B/token in 32-bit mode, plus allocator arena overhead ≈ 38–40 B/token).
- **Lower bounds**: An absolute in-memory 32-bit parallel floor is ~**16–20 B/token**; without slow Wavelet Trees, the practical floor is ~**24–28 B/token** (~1.4–1.6× below current). Scaling beyond ~150 GB single-node RAM to TB-scale corpora requires external-memory sharded construction (external-sort SA followed by streaming per-`lcp == 0`-bucket ST/Weiner builds).

### 7.3 Five-Stage Fit Profile (48 threads)

| Stage | 300M (50k) | 900M (100k) | 900M Share | Bottleneck & Headroom |
| :--- | ---: | ---: | ---: | :--- |
| 1. `Suffix array & LCP` | 0.7 s | 2.2 s | 41% | 5/3-token bucketing + batched prefix doubling + parallel Kasai; further gains require hundreds of lines of parallel SA-IS / DivSufSort |
| 2. `Suffix tree` | 0.2 s | 0.5 s | 9% | Zero-coupling `lcp == 0` parallel monotone stacks, near memory-bandwidth limit |
| 3. `Weiner links` | 0.6 s | 2.0 s | 37% | 3-line direct-climb LCA + destination-free Pass 1 + parallel Pass 2 scatter, near random-memory bandwidth limit |
| 4. `Discounts & backoff` | 0.1 s | 0.5 s | 9% | Fully parallel, near memory-bandwidth limit |
| 5. `Compact index` | 0.3 s | 0.2 s | 4% | Fully parallel, at memory-bandwidth limit |
| **Pure build total** | **1.96 s** | **5.43 s** | **100%** | **Within multi-core bandwidth territory**; plus disk I/O (~1.8 s to write 2.8 GB at 900M, 7.2 s total) |

### 7.4 Inference Latency vs. DRAM Physics

On 900M (100k, 2.8 GB model ≫ LLC), single-thread `unpack=True` reaches **16.9 MB/s (~3.15M tok/s ≈ 317 ns/tok)** (96M: **~180 ns/tok**). Each token traverses ~2.3–2.8 suffix links on average, touching one 32 B `FlatNode` cache line plus one `edge_td` lookup per hop (2–3 dependent L3 misses at GB scale). Against Xeon 8575C random DRAM latency (~80–100 ns/miss), exact lossless scoring has a physical floor of **~120–200 ns/tok**—putting current throughput within **1.15–1.5×** of hardware limits (and **273–447 MB/s** / 51–93M tok/s at 32 threads).

### 7.5 Before vs. After Architecture Replacement (Serial Bidirectional SAM → Parallel SA + ST + Direct-Climb Weiner)

| Scale / Tokenizer | Fit + Save ↓ | Peak RSS ↓ | Max Prob Diff (All Orders) |
| :--- | ---: | ---: | ---: |
| 96M / 16k | `12.8 s` → **1.4 s** (9.2×) | `2.49 GB` → **1.08 GB** (-57%) | `0.000e+00` |
| 96M / 50k | `9.5 s` → **0.9 s** (11.0×) | `1.95 GB` → **0.82 GB** (-58%) | `0.000e+00` |
| 300M / 50k | `28.3 s` → **2.5 s** (11.5×) | `5.76 GB` → **2.43 GB** (-58%) | `0.000e+00` |
| 300M / 16k | `40.0 s` → **3.6 s** (11.0×) | `8.05 GB` → **3.19 GB** (-60%) | `0.000e+00` |
| 900M / 100k (32-bit) | `85.5 s` → **7.2 s** (11.8×) | `16.04 GB` → **6.69 GB** (-58%) | `0.000e+00` |
| 900M / 16k (32-bit) | `120.7 s` → **13.9 s** (8.7×) | `23.24 GB` → **9.13 GB** (-61%) | `0.000e+00` |
| 900M / 100k (forced 64-bit fit) | `99.5 s` (w/ save) → **6.4 s** | `19.76 GB` → **10.13 GB** (-49%) | `0.000e+00` |
| 10 GB / 50k (Tier 0 fit, 64T) | `47.0 min` → **1.4 min** (33.7×) | `389.9 GB` → **76.2 GB** (-80%) | `0.000e+00` |
| 30 GB / 20k (Tier 2 fit, 64T) | `251.7 min` → **5.3 min** (47.2×) | `1,255.5 GB` → **267.3 GB** (-79%) | `0.000e+00` |

The single-file C++17 core totals **4,766 lines** (~3,734 lines for the core build/scoring/LOO/cache engine plus ~1,032 lines for the perturbation engine).
