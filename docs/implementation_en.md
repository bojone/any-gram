[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](implementation.md)

# Implementation Walkthrough

A call to `fit()` or `score()` passes through the Python API, the C bindings, and the C++ engine. The source files below follow that path. For the derivations, see [Algorithm](algorithm_en.md).

## 1. Module Map & Core Primitives

| Source | Entry point | Responsibility |
| :--- | :--- | :--- |
| [`core.py`](../any_gram/core.py) | `AnyGram` | Validate arguments, prepare inputs, and manage resources. |
| [`_binding.py`](../any_gram/_binding.py) | `ctypes` | Load the matching shared library or compile it from source. |
| [`_core.cpp`](../any_gram/_core.cpp) | `AG_API`, `fit_dispatch` | Implement the C++17 engine and expose its C interface. |

### Reading the single source file

Search `_core.cpp` for `// [N]` or `// [N.M]` to jump to a chapter or section. Here are three routes through the engine:

- **How does a row become a prediction?** Follow `CountRow → MknRow → Affine → Prediction` in `[3.2]` to `score_step` in `[7.2]`. Scoring and generation share `walk_rows`.
- **How does a class vote affect a prediction?** `partition` in `[5.7]` groups tokens. `ClassIndex` in `[5.8]` stores the votes. `ClassFold` in `[6.6]` adjusts them during exclusion, and `ClassRows` in `[7.2]` allocates probability. See the [class equations](algorithm_en.md#8-word-class-learning-cls).
- **How does a split change loss?** Start with the scan order in `DeletionScan::run` in `[8.7]`, then compare how `WordEdits` and `ClassEdits` adjust the base.

| Source chapter | Question | Entry points |
| :--- | :--- | :--- |
| `[1]` Foundations | How are arrays allocated, mapped and processed in parallel? | `Vec`, `FlatMap`, `parallel_for` |
| `[2]` Suffix index | How does the reversed corpus yield the forward automaton? | `parallel_sa_lcp`, `build_suffix_tree`, `build_weiner_links` |
| `[3]` Probability | How are discounts estimated and backoff layers composed? | `DiscountBuckets`, `CountRow`, `MknRow`, `Affine` |
| `[4]` Document cache | How does the prefix of the current document affect prediction? | `CacheMix`, `PairRow`, `PrefixCache` |
| `[5]` Model and training | How is the model fitted, stored and unpacked? | `fit_impl`, `SuffixTreeView`, `AnyGramModel`, `View` |
| `[6]` Statistics and exclusion | Which counts apply to this context and fold? | `Statistics`, `Cursor`, `ExclTable` |
| `[7]` Prediction | How do scoring and sampling share a backoff chain? | `WordRows`, `walk_rows`, `score_step`, `sample_impl` |
| `[8]` Deletion perturbation | How does a split affect loss at the source and later positions? | `WordEdits`, `del_score_step`, `del_score_restored`, `DeletionScan` |
| `[9]` Public API | How are index widths selected and engine functions called? | `fit_dispatch`, `ag_fit`, `ag_score_ex` |

### Shared components

| Primitive | Purpose & Details |
| :--- | :--- |
| `Vec<T>` | Dual-mode array: owns `std::vector<T>` during build, or binds a read-only zero-copy `mmap` slice (`ptr + len`) after `load()`. `map()` validates counts and 8-byte padding; `own()` materializes owned memory during `unpack=True`. |
| `MMapFile` | Cross-platform read-only memory mapping (POSIX `open + fstat + mmap(PROT_READ, MAP_PRIVATE)`; Windows `CreateFileA + CreateFileMappingA + MapViewOfFile`), closed automatically by destructor. |
| `worker_count` / `parallel_for` / `parallel_dynamic` | `worker_count(size_t n, int req)` compares work size as `size_t` to prevent narrowing overflow above $`2^{31}-1`$ states; `clamp_threads` bounds `[1, 256]`; `parallel_dynamic` uses lock-free `atomic<size_t>` block stealing for skewed workloads. |
| `parallel_bucket_sort` | Parallel counting sort (`key_of(i) < 0` skips items), capping workers at 8 when bucket count exceeds $`262144`$ to bound per-thread histogram memory; shared by `parallel_sa_lcp` 1-gram sort and `fit_impl` BWT bucketing. |
| `RankBits` | Two-level Poppy rank bitvector: 1 bit/item in `bits` plus one 24-byte `RankBlock{uint64_t base; uint16_t sub[8];}` per 512 bits (~1.375 bits/item total) for $`O(1)`$ `contains(i)` and `rank(i)`. |
| `SparseU8<WideT>` | Byte array + sorted overflow table: values below $`255`$ (`OV = 255`) live inline in `main[i]`; rare values $`\ge 255`$ store `255` and binary-search `(ov_idx, ov_val)`. |
| `CompactCSR` | One exact 64-bit base `blk_off` per 256 states + `uint16_t` local offsets (~2.03 B/state); rare blocks spanning $`\ge 65536`$ edges set a bit in `heavy_blk` and store 257 exact 64-bit offsets in `heavy_off`. |
| `FlatNode<IdxT>` | `fit(..., compact=False)` and `load(..., unpack=True)` store the edge offset, link, length, counts and backoff weight of a state together. A node occupies 32 bytes for a 32-bit index and 64 bytes for a 64-bit index. |

## 2. Index layout

### 2.1 Per-field widths

`fit_dispatch` selects separate widths for positions and counts (`PosT`), repeated-state IDs (`StateT`), and edge offsets (`EdgeT`). `U40` stores an unsigned integer in five bytes, so crossing a limit in one field does not force every array to 64 bits.

Let $`M=N+D+1`$, where $`N`$ counts training tokens and $`D`$ counts documents. `fit_dispatch` starts at the first matching tier below. Widths are in bits.

| Tier | Initial condition | `IdxT` | `PosT` | `StateT` | `EdgeT` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | $`M \lt 2^{31}-64`$ | 32 | 32 | 32 | 32 |
| 1 | $`M \lt 2^{32}-64`$ | 64 | 32 | 32 | 40 |
| 2 | $`M \lt 11\times10^9`$ | 64 | 40 | 32 | 40 |
| 3 | $`M \lt 2^{40}-64`$ | 64 | 40 | 40 | 40 |

If a build reports overflow at tier 0 or 2, the engine retries one tier higher. The low bit of `flags` records the final `IdxT` width. Block 0 specifies the widths of links, root transitions, edges and raw tokens on disk.

### 2.2 States and transitions

- **Packed edges & vocab cap $`V \lt 2^{23}`$**: `SAM<IdxT>` packs each edge as `(uint64_t(w) << TOK_SHIFT) | uint64_t(dst)` with `TOK_SHIFT = 32` (32-bit) or `40` (64-bit, supporting up to $`2^{40}`$ states and leaving 24 high bits for token IDs + `SEP = V`, hence $`V \lt 2^{23}`$ ≈ 8.38M). Sorting `uint64_t` orders edges by token directly; lookups scan linearly for out-degree $`\le 8`$ and binary-search above.
- **States and implicit positions**: The root and repeated states have explicit IDs. A unique prefix is identified by its end position `pos` in the original stream, with destination `S_rep + pos`. The `SEP`-delimited stream uses `uint16_t` below 65,535 vocabulary entries and `uint32_t` otherwise.
- **Backoff weights**: `compact_from` stores explicit `gamma_cont` values for only a subset of states. For a nonempty row with `tot == deg`, every continuation count is one. With `deg == 1`, there is a single follower. `closed_gamma` reconstructs the weight in both cases. The engine omits a value only when reconstruction matches the original; `gamma_idx` locates exceptions in `gamma_vals`.

### 2.3 Discounts, caches, and views

- **Discounts and interval products**: `D_cont[k - 2]` represents order `k`. Higher orders reuse the final row, the global prior `D_glob`. `prepare_products` restarts prefix products every 32 entries and also accumulates log prefixes. `interval_product` uses a ratio within a block and a log difference across blocks or near underflow. Loading rebuilds both prefix arrays.
- **Lazy finite-order top cache**: `top_idx` (`RankBits`), `top_vals`, and `D_top[3]` are not serialized and are built on demand by `prepare_top(q_order)` over `S_rep` on first finite-order query.
- **OS-backed large allocations & zero-copy input**: Large build-time buffers and persistent `Vec<T>` storage (`BigVec`, blocks $`\ge 1`$ MiB) are allocated directly from the OS via `mmap` (Linux/macOS) or `VirtualAlloc` (Windows) and returned immediately to the kernel on deallocation instead of lingering in per-thread `malloc` arenas; on Linux, `madvise(MADV_HUGEPAGE)` enables Transparent Huge Pages (THP) to reduce TLB misses and page-fault overhead during large scans and suffix jumps. Contiguous `int32` token arrays (such as the direct output of BytePiece `encode_batch_flat`) are viewed as `uint32` without copying, while `vocab_size` upper-bound checks strictly reject negative or out-of-range IDs.
- **Compile-time `View<Compact>`**: `Compact = true` reads succinct `mmap` containers, `Compact = false` reads `FlatNode` arrays—one unified implementation across scoring, `next_probs`, and `generate` with zero runtime layout branches.

## 3. Build Pipeline (`ag_fit` → `fit_impl`)

![Fit once, select order, exclusion, word classes and cache at query time](assets/architecture_en.svg)

Scoring threads share the trained index. With the [online document cache](#44-online-document-cache) enabled, each thread reuses its own `PrefixCache` and clears the counts at the start of each document.

`Documents` represents both training and query batches. `offsets[d]` is the start of a document in the input array. The training stream inserts `SEP` at the beginning and after every document, so `corpus_begin(d)` is `offsets[d] + d + 1`. `fit_impl` checks `tokens[i] < vocab_size` in parallel. For `N + n_docs == 0`, it builds a single-root model and calls `compact_from`. Otherwise the build has six stages:

### 3.1 Reversed stream & parallel SA + Kasai LCP (`parallel_sa_lcp`)

- Build reversed stream $`T^R`$ in parallel across documents (values shifted by `+1`, padded with eight `0` sentinels; stored as `uint16_t` when $`V \lt 65535`$ to halve memory, else `uint32_t`).
- Run `parallel_bucket_sort` for 1-gram buckets, split oversized 1-gram buckets ($`\gt \max(2^{18}, M / P)`$) in parallel by their 2nd token to eliminate many-core stragglers, then refine tasks largest-first via lock-free work stealing with **5-token** (`uint16_t`: 4 tokens packed into `uint64_t`) or **3-token** (`uint32_t`: 2 tokens) sorting, resolving ties $`\le 64`$ up to depth 32 via `cmp32`.
- Split residual ties into `large` (`> 64`, single-block stealing) and `small` (`<= 64`, 512-batched stealing to eliminate atomic contention) for $`O(M \log M)`$ parallel prefix doubling: 2-item direct compare, stack insertion sort for $`\le 16`$, and `isa` updates only on split sub-blocks. Record `rank_of_last = isa[M - 1]`, compute `lcp` in parallel via Kasai in $`O(M / P)`$, and release `isa`.

### 3.2 Building the reversed suffix tree by bucket (`build_suffix_tree`)

Every 1-gram bucket boundary `b_off[b]` strictly has `lcp[b_off[b]] == 0`, decomposing $`\mathrm{ST}(T^R)`$ below root `0` into disjoint subtrees. Consecutive 1-gram buckets are greedily grouped into ~`2 * nt` balanced ranges; worker threads run independent monotonic stacks (reserving `(hi - lo) / 3 + 16`, tracking exact tree `max_depth`), release `lcp`, and copy results with global ID offsets into `st_link / st_len / st_occ / st_cstar` and `leaf_parent` while freeing local chunks.

### 3.3 BWT bucketing & parallel virtual-tree Weiner links (`build_weiner_links`)

- Run `parallel_bucket_sort` by right-extension token $`w = T^R[\mathrm{SA}_R[i] - 1] - 1`$ to build `bwt_off / bwt_pos`, then release $`T^R`$.
- The lowest common ancestor query `lca(u, v)` depends on tree depth. When `max_depth <= 512`, follow parent links directly. On deeper trees `build_hld` builds a heavy-light decomposition for logarithmic worst-case query time.
- Process non-empty token buckets largest-first in two lock-free passes: Pass 1 (`need_dst = false`) counts degrees skipping all `lf_of` and target `lca` calls; after prefix-summing `edge_head`, Pass 2 (`need_dst = true`) scatters packed edges via `ISA`-free LF mapping and releases `bwt_pos`. `parallel_dynamic` sorts per-state edges (`<= 32` insertion sort, else `std::sort`), and `b_off` populates `root_trans`.

### 3.4 Full-order discounts, raw corpus, backoff weights & 1st-order base (`estimate_discounts`)

- `estimate_discounts` accumulates full-order $`c^\ast`$ histograms in parallel over `S_rep` and `(sa, leaf_parent)`: orders `< hot` (`hot = 256`) use thread-local counters while longer orders use shared atomics; suffix differences recover singleton counts `n[0]`, followed by `D_glob`, shrinkage and suffix minima for `D_cont`, and the interval-product caches.
- Before releasing `sa` and `leaf_parent`, `ClassEvidence::collect` extracts the positions needed for class induction from `SuffixTreeView`. A custom construction callback can borrow this view only at this stage. The builder then releases the two arrays to make room for the corpus and query structures.
- Write `corpus16` / `corpus32` in parallel across documents; build `p_emp` and `p1` from `root_trans`; then compute `tot_cs` and `gamma_cont` in one parallel pass over `S_rep` (when `compact=False`, fuse directly into `FlatNode` writes and immediately release `link/len/occ/edge_head/cstar`, eliminating `tot_cs / gamma_cont` allocation and the second copy pass).

### 3.5 Compact and flat layouts (`compact_from`)

The default path converts the build arrays directly to `CompactCSR`, four `SparseU8` tables and sparse backoff weights. `build_slim32` checks links and root transitions separately. When the vocabulary has fewer than 65,535 entries and the largest destination fits in 32 bits, `pack_edges6` reduces each edge to six bytes. `compact=False` produces `FlatNode` directly. Both paths proceed to class induction.

### 3.6 Class-conditioned columns (`ClassIndex`)

Before releasing the suffix array, `ClassEvidence` gathers unique suffix positions and one witness per suffix link, by bucket. Once the word index is ready, `partition` learns the labels. `collect_class_rows` pools votes by state, class and successor. `ClassWork::select` keeps a row when its leave-one-type-out gain exceeds $`\ln(32M)`$ nats, where $`M`$ includes separators. The coefficient 32 fixes the selection budget; the class mask has 64 bits. Workers merge results in a deterministic order.

## 4. Streaming Scoring, Next-Token Probabilities & Sampling

### 4.1 State transitions and batch scoring

- **Backoff order (`Cursor::pop`)**: `trim` caps the history at the query order. Repeatedly calling `pop` on a copy of the cursor visits the unique suffix first, then follows suffix links through repeated states. Each `Span` covers a range of depths. Its leading row may use raw counts (`Raw`) or continuation counts (`Continuation`); the remaining depths form a uniform interval. `Uniform` means the entire span is uniform. `walk_rows` selects the counts, discounts and backoff weight for each span. `score_step` looks up a single token; `fill_next_probs` divides the incoming weight by the row total once and distributes mass over all non-`SEP` edges. Both consume the same chain, each with a fixed floating-point evaluation order.
- **Batch scoring (`ag_score_ex` → `score_impl`)**: `Documents::schedule` sorts nonempty documents longest first. Each worker calls `consume` to claim blocks of 8 (4 for LOO) and reuses its workspace across blocks. Results are reduced in input order. `score_step` calls `trans` once per ancestor and records the longest hit and longest repeated hit in `Hit`. `apply_hits` uses those results to advance the cursor. Use `advance` when no score is needed.
- **Lazy finite-order preparation (`prepare_top_impl`)**: `resolve_query_order` validates the query order and triggers `prepare_top(order)`. It scans `S_rep` only, recovers exact raw singletons via $`n_1^{\mathrm{raw}}(n) = (M - n + 1) - \sum \mathrm{occ}[v]`$ to compute `D_top`, and populates sparse `top_vals` indexed by `RankBits top_idx` for repeated states covering length `order - 1`.

**Extending a probability row.** `WordRows` in `[7.2]` defines the default rule. For a fixed prefix, `direct` redistributes direct mass among the live edges of an explicit continuation row, with sum $`1-\gamma`$. `finish` completes the chain with a normalized base. Both use the word model's backoff weights, so the cache gate depends only on history. Unigrams and document starts use the empirical distribution. Optional `lookup` and `weights` methods can accelerate edge lookup and access to precomputed weights. Leave-one-out always takes the weights from the current fold.

### 4.2 Document-level leave-one-out

Ordinary and leave-one-out scoring share `score_step`. Both this function and the split predictor `del_score_step` return `Prediction{p, backoff}`: global probability and backoff mass. The caller optionally applies the document cache and then takes the logarithm with `token_bits`. Leave-one-out scoring builds a temporary exclusion table per document while keeping the shared index read-only.

1. **Locate the document.** Scoring and deletion share `select_fold`. If `detect_own_corpus` verifies the training stream, use the document index directly. Otherwise `find_exact_doc` tries a full match, then `find_matched_doc` selects by unique-span coverage, breaking ties by the earliest position in the training stream. `Coverage::add` processes matches in order of increasing right endpoint and counts only newly covered tokens, both for the overall upper bound and for each candidate.
2. **Aggregate counts.** When coverage identifies a matching document, scoring and deletion share `build_matched_excl`. It reads the full training document and finds the first position where the prefix starting with `SEP` occurs only once (`leaf_from`). Excluding that document removes `SEP` from the predecessor set of each such prefix. `build_excl_table` records each position’s representative state and propagates deductions up suffix links. Each thread reuses one `ExclTable`.
3. **Query statistics.** `Statistics<Compact, LOO>` binds the index view and the exclusion table. `Compact` selects the physical layout; `LOO` selects the full corpus or a fold. `occ` counts occurrences, `cstar` counts distinct predecessors, and `node_raw` and `node_cont` return row statistics. `FoldTotals` holds the token and continuation totals separately. During scoring, exclusion counts are read-only. `context` prepares derived statistics on demand, and each worker caches discount-bucket changes in its exclusion table.

For example, suppose `[0,1,2]` occurs once and `[3,1,2]` twice. Excluding the first document drops the raw count of `1,2` from 3 to 2 and its distinct predecessor count from 2 to 1. `check_statistics` checks both paths.

**Which class loses a vote?** For a suffix link $`xh\to h`$, if $`xh`$ ends at position $`i`$ in the excluded document, its left token $`x`$ is at $`i-\lvert h\rvert`$. `build_excl_table` records one end position per directly visited state. Parents added along suffix links inherit the child's position. The same scan records the predecessor and follower of each relevant unique type. `ClassFold` uses these records to remove a vote only when the last occurrence of a type disappears. Coverage matches use positions in the excluded training document. A finite order $`n`$ needs only rows with $`\lvert h\rvert\le n-2`$, so bigrams need only the class base.

### 4.3 Next-token probabilities and sampling

`next_probs` and `generate` call `sample_impl` through `ag_sample_ex`. The former uses `fill_next_probs` to accumulate direct mass over explicit followers, applies the remaining backoff mass to the base, and returns a `float64` array of length `V`. Generation chooses a token at each step: `temperature=0` takes the most probable token, while positive temperatures use `pow(p / pmax, 1/T)` and `SplitMix64` sampling. Generation stops at `max_tokens` or `eos_token`.

For finite order $`n`$, `sample_impl` validates the entire prefix but advances the global cursor over at most the last $`n - 1`$ tokens. Unbounded queries use the full prefix. At every order, the optional cache counts tokens from the entire prefix. For a custom row rule, `rows_at` binds the full prefix before every prediction, including any tokens just generated.

### 4.4 Online document cache

At each document boundary, `PrefixCache::reset()` clears counts and reuses the allocated storage. `uni_idx` stores token counts directly, so the number of occupied slots gives the number of distinct tokens. `trie_edge` maps `(parent << 24) | tok` to a context, and `foll` holds follower counts for each node.

| Operation | Entry point | Key step |
| :--- | :--- | :--- |
| Scoring | `mix_and_update` | Mix probabilities using `Prediction::backoff` from `score_step` and the pre-update counts. Read and increment the count in one pass over each matched node’s follower list. |
| Distribution and generation | `mix_probs` | Combine scale factors in reverse and add local counts to the vocabulary distribution. |
| Deletion perturbation | `query_only` / `update_only` | Separate queries from updates so candidates share the same prefix. |

`ag_score_ex`, `ag_sample_ex` and `ag_score_delete_words_ex` share the same query flags. Earlier entry points such as `ag_score_cache` wrap these functions for compatibility. See [Algorithm §7](algorithm_en.md#7-online-document-cache-cache) and the [perturbation implementation checklist](perturbation_en.md#7-implementing-a-perturbation-for-a-new-feature).

### 4.5 Deletion scans and local replay

- **Candidate index (`CandidateIndex`)**: Group splits by source. Within each split, `count_pieces` records total and previous occurrences of each piece. Both uncached unigrams and the document cache use `for_distinct` to visit pieces in first-occurrence order. At higher orders `prepare_contexts` precomputes adjacent pairs, proper suffixes and first-step bridge intersections in parallel across candidates. These lookups use the full corpus; each fold applies its own corrections at query time.
- **Deletion perturbation (`score_delete_words_impl`)**: Shares document-level LOO with scoring. For uncached unigrams, `UnigramDeletion` pools folds by excluded count. If tiny smoothing allows probabilities to reach the floor, it groups unseen types separately by excluded length. Sparse corrections apply only when the source occurs in the query or the excluded document. `DeletionScan::run` scans the other paths by target position. `PrefixReplay::score_prefix` reads the pre-update prefix, `score_right` consumes old windows, and `score_left` opens new windows and predicts each piece with `del_score_step`. Finally `commit` updates the document cache once with the original token.
- **Exact extension versus backoff**: A split fragment must match in full. `Statistics::walk` calls `next` for each token and stops at the first miss. `edge` returns the destination and continuation count in one lookup. Test them separately: an edge at the corpus boundary can have no left neighbor. A bridge starts with `Cursor::exact` and advances with `extend_exact`; ordinary `advance` can fall back to a shorter suffix.
- **Right-side workspace**: Passing `StepTrace` to `score_step` records the lower-segment probability and backoff mass at each cut in `StepOut` for the current target. Ordinary scoring and deletion steps with no pending windows omit the argument, so the compiler removes the recording path. `StepOut::horizon` bounds the cuts and `restore` joins the segments. Two-piece splits at orders 2 through 9 and infinity reuse the upper segment from `Up1Slot` and the transition lookup from `del_bridge_layer`. Other cases use `del_score_restored` for the upper and middle segments. `windows` stores candidate cursors in an eight-slot ring by source position. `pending` records offsets within slots so that several splits of the same source can grow the cursor array safely. With caching enabled, replay `PrefixCache::bridge` with the new backoff mass before `update_only`. Each worker keeps one `PrefixCut` per candidate, storing two gradient prefix sums at the last source and the current difference in distinct counts. At the next source or document end, `close_interval` scores the open interval. A piece first observed inside it reduces the distinct-count difference only after that prediction.

## 5. Single-File Binary Format (`ANYGRAM2`) & Zero-Copy `mmap`

Current `.agm` files have a **64-byte fixed header and 39 contiguous array blocks**. Each starts with a `uint64_t` element count and ends with zero padding to an 8-byte boundary. Blocks 0–26 store the word model, 27–35 the class statistics and 36–38 the class lookup directory.

### 5.1 64-Byte Header Layout (Little-Endian)

| Offset | Type | Field | Description |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `MAGIC` | Fixed magic `ANYGRAM2` |
| `8..11` | `uint32_t` | `V` | Vocabulary size ($`1 \le V \lt 2^{23}`$) |
| `12..15` | `uint32_t` | `groups` | Number of classes in use (1–64) |
| `16..23` | `double` | `m_prior` | Empirical-Bayes prior strength |
| `24..31` | `double` | `eps` | 1st-order additive smoothing floor |
| `32..55` | `double[3]` | `D_glob` | Corpus-wide pooled prior $`(\bar{D}_1, \bar{D}_2, \bar{D}_3)`$ |
| `56..59` | `uint32_t` | `flags` | Bit 0: `0` = 32-bit index (`uint32_t`), `1` = 64-bit index (`uint64_t`) |
| `60..63` | `uint32_t` | `reserved` | Reserved (must be `0`) |

### 5.2 Data blocks

| # | Blob | Element Width | Description |
| ---: | :--- | :--- | :--- |
| 0 | `layout` | `uint8_t[8]` | `[link_w, root_w, edge_w, corpus_w, 1, 0, 0, 0]`. The first four widths are `4/8`, `4/8`, `6/8`, `2/4`; the fifth byte must be `1` for the required lookup directory |
| 1 | `link` | `link_w` | `uint32_t(link[v] + 1)` if `link_w == 4`, else `LinkT` (length $`S_{\mathrm{rep}}`$) |
| 2–4 | `len_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(LinkT)` | `SparseU8` state lengths |
| 5 | `root_trans` | `root_w` | Root transition table (length $`V + 1`$) |
| 6–8 | `occ_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` raw occurrence counts |
| 9–12 | `csr.{blk_off, local, heavy_blk, heavy_off}` | `8 / 2 / 8 / 8` | `CompactCSR` edge offsets |
| 13 | `edge` | `1` or `8` | Six-byte edges use a byte array with count equal to six times the number of edges. Eight-byte edges use one `uint64_t` each. |
| 14–16 | `cstar_c.{main, ov_idx, ov_val}` | `1 / 8 / 4` | `SparseU8` left-continuation counts $`c^\ast`$ |
| 17–19 | `tot_cs_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` within-document $`\sum c^\ast`$ |
| 20–22 | `gamma_idx.{bits, rb}`, `gamma_vals` | `8 / 24 / 8` | Bitmap, rank directory and values for explicit backoff weights |
| 23 | `corpus` | `corpus_w` (`2` or `4`) | Raw stream `SEP doc_0 SEP ... SEP` (length $`M`$) |
| 24 | `p_emp` | `8` (`double`) | Empirical 1st-order distribution (length $`V`$) |
| 25 | `p1` | `8` (`double`) | KN continuation 1st-order distribution (length $`V`$) |
| 26 | `D_cont` | `24` (`double[3]`) | Trimmed variable-length continuation discounts; last row equals header `D_glob` |
| 27 | `labels` | `1` | Class ID per token |
| 28–29 | `bottom` | `1 / 4` | Base counts and overflow values |
| 30–32 | `ids, states, rows` | `W / (8+2W) / 2W` | Active states, masks and offsets, row totals and supports; `W = sizeof(IdxT)` |
| 33–35 | `slots, pool` | `1 / W / 4` | Word-edge codes, overflow values and multi-class count pool |
| 36 | `ranges` | `2W` | Half-open range of non-`SEP` word edges for each active state |
| 37 | `hints` | `2W + 8` | Class directory index, continuation total and backoff weight per token ID; empty for a degenerate partition |
| 38 | `members` | `4` | 64 counts of tokens with within-document followers, one per class |

### 5.3 Writeback Pipeline, Load Validation & `unpack`

- **Parallel I/O (`write_blobs_parallel`)**: On POSIX, pre-sizes via `ftruncate` and writes 32 MiB chunks across up to 16 `pwrite` threads; on Linux, pipelines 128 MiB writeback windows via `sync_file_range` + `posix_fadvise(POSIX_FADV_DONTNEED)` to bound dirty pages on 100 GB+ files.
- **Mapping and validation**: `ag_load_threads` uses the requested worker count; the original `ag_load` C entry point defaults to eight. Check the header, block lengths, final discount row, labels, masks and exact EOF. `valid_columns` validates contiguous runs of states in parallel, reads overflow values sequentially within each run, then checks that the runs cover the count pool without gaps or overlaps. A two-level bitmap groups states into pages of 256 and allocates second-level bits only for occupied pages. The directory keeps ranges and root hints together to avoid scattered reads across the word index.
- **Format boundary**: The loader requires all 39 `ANYGRAM2` blocks and rejects early 36-block files without a directory. The standalone [converter](../tools/convert_v1.py) maps `ANYGRAM1` read-only and recovers token IDs and document lengths from block 23. Two consecutive `SEP` markers encode an empty document. The tool calls `fit()` to rebuild both indexes using the vocabulary size, `m_prior` and `eps` from the header.
- **`unpack=True`, `fit(..., compact=False)` & re-save**: `unpack()` expands `S_rep` in parallel into cache-line-aligned `FlatNode` structs + 8-byte edges + owned `corpus / p_emp / p1 / D_cont / ClassIndex`, releasing all compact containers and closing `mmap`; `fit(..., compact=False)` (C API `ag_fit_trainer`) fuses `FlatNode` population directly into the backoff pass and immediately frees build-time arrays, skipping `tot_cs / gamma_cont` and compact/unpack roundtrips. A subsequent `save()` compacts directly from `FlatNode` in place into the standard `ANYGRAM2` layout with zero full-table copy.

## 6. Python Front End & Input Validation (`core.py`)

- `_normalize_order` accepts positive integers $`n \ge 1`$ and `'inf'` (case-insensitive; also accepts `'infinity'`, `math.inf`, `None`), rejecting booleans, non-integer floats, and invalid strings.
- `__init__` validates finite positive `m_prior` / `eps` and `n_threads >= 1`; `fit()` enforces $`1 \le V \lt 2^{23}`$ and token range bounds; `_pack_docs` accepts nested Python sequences, 2D NumPy arrays, or zero-copy `(flat, lens)` pairs while verifying non-negative lengths and `lens.sum() == len(flat)` before touching C++.
- `_query` passes the order and two boolean switches to the C interface. Bit 0 of `options` selects `cache` and bit 1 selects `cls`. `_normalize_loo` validates the threshold: negative disables exclusion, `[0, 1]` enables it.
- Context-manager hooks (`__enter__ / __exit__`) support deterministic cleanup via `with AnyGram.load(...) as lm:`.

## 7. Accounting for measured costs

### 7.1 Reading storage costs from the file

Each block occupies `8 + ceil(payload_bytes / 8) * 8` bytes. The first eight store the element count. Skip each payload using the widths in Section 5. The last block must end exactly at the end of the file. The [block sizes in bytes](../benchmarks/layout.csv) come from reading all 15 models measured with 0.2.0.

The 900 MB BytePiece 100k file contains 52,232,675 explicit states. Each group below includes its length fields and alignment padding. MB are decimal.

| Contents | Blocks | Bytes | MB |
| :--- | ---: | ---: | ---: |
| Header, layout and word states | 0–12 | 456,813,800 | 456.814 |
| Transitions | 13 | 1,497,132,704 | 1,497.133 |
| Continuation and backoff | 14–22 | 190,559,824 | 190.560 |
| Token stream | 23 | 668,381,192 | 668.381 |
| Bases and discounts | 24–26 | 1,663,192 | 1.663 |
| Class labels and base | 27–29 | 6,561,568 | 6.562 |
| Class rows and votes | 30–35 | 64,073,616 | 64.074 |
| Class directory | 36–38 | 1,791,296 | 1.791 |
| Total | 0–38 | 2,886,977,192 | 2,886.977 |

The twelve class blocks occupy 72.43 MB, or 2.51% of the file. Block 30 lists 23,877 active states and block 32 holds 68,746 rows. A state may hold several rows, one for each selected predecessor class. Cache counts are created per document and reset at the boundary.

### 7.2 Fit time and peak memory

A separate `AnyGram(n_threads=48, verbose=True).fit(...)` run on the same 900 MB, 100k input logged the following stages to 0.1 seconds. `Discounts & backoff` includes `ClassEvidence::collect`. `Class index` includes partitioning, row selection and directory construction.

| Logged stage | Seconds |
| :--- | ---: |
| `Suffix array & LCP` | 1.8 |
| `Suffix tree` | 0.5 |
| `Weiner links` | 2.2 |
| `Discounts & backoff` | 0.5 |
| `Compact index` | 0.2 |
| `Class index` | 3.5 |

Peak memory depends on which arrays coexist. The builder releases the suffix array and leaf parents before allocating the corpus. It frees wide temporary arrays before building class rows. In the main benchmark this model peaked at 5.80 GB, about 34.8 bytes per training token. See [build records](../benchmarks/build.csv) for the other corpora and tokenizers.

### 7.3 Loading cost and scoring speed

For the same 900 MB, 100k file with 32 threads, mapped loading took 25.9 ms and unbounded word scoring reached 175.8 MB/s. With `unpack=True`, loading including expansion took 1,006.0 ms and throughput reached 322.9 MB/s. Page caching affects load time. Both modes scored the same slice of complete documents; see the [timing protocol](distinction_en.md#4-loading-and-scoring-throughput).

The C++17 engine builds from `any_gram/_core.cpp` alone. Source distributions and wheels both ship this file. In a Git checkout `_binding.py` compares the source and library modification times to decide when to rebuild.
