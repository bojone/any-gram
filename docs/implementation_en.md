[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Tools](../tools/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](implementation.md)

# Implementation and storage format

How can one any-gram model answer both bigram and unbounded-order queries? Both read statistics from the same suffix index. The order determines how far to follow the suffix chain and where to switch to raw counts. Editing the corpus changes the counts themselves. `replace()` stages the new tokens so the next operation that needs the index can rebuild and recalibrate once for all pending edits.

[Algorithm](algorithm_en.md) derives the hierarchical gated model and one-pass stationary calibration. [Perturbation](perturbation_en.md) analyzes estimation errors in batches of rules. Here we follow a call through the implementation: [how state IDs locate data](#21-state-ids-and-addressing), [which statistics queries and perturbations share](#4-queries-and-batched-perturbation), and how to use the [`.agm` section directory](#5-model-file-format) to [account for model size](#7-measured-memory-use-and-calculated-file-sizes).

## 1. Model lifecycle and interface layers

![Fit or load a queryable model. An effective edit leaves a pending corpus until the next operation that needs the index.](assets/architecture_en.svg)

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from any_gram import AnyGram

docs = [[0, 1, 2], [2, 0], [0, 1, 2, 2], [1, 0]]
with TemporaryDirectory() as folder:
    path = Path(folder) / "example.agm"
    with AnyGram().fit(docs, vocab_size=4) as lm:
        print(lm.total_tokens)                      # 11
        _ = lm.bits([[0, 1]], cache=True)
        print(lm.replace([0, 1], [3]), lm.total_tokens)     # 2 9
        print(lm.replace([3], [4, 5]), lm.vocab_size)       # 2 6
        lm.save(path)
    with AnyGram.load(path, verify=True) as restored:
        print(restored.total_tokens, restored.vocab_size)  # 11 6
```

Python calls the C++17 core through a C ABI. Each fitted or loaded model has a handle to a `Session`. A `std::variant` holds one of two states: `FittedState` owns the corpus, index, and gates together; `PendingWords` holds just the edited tokens and document lengths. Here is how the example moves between them:

| Call | Tokens / vocabulary size | State after the call | What the core does |
| :--- | ---: | :--- | :--- |
| `fit()`, `bits()` | 11 / 4 | `FittedState` | `fit_joint` builds the index and runs one-pass stationary calibration. With `cache=True`, scoring also uses the observed prefix of the current document. |
| `replace([0, 1], [3])` | 9 / 4 | `PendingWords` | `Session::apply` merges two matches, releases the old index, and clears the training totals. |
| `replace([3], [4, 5])` | 11 / 6 | `PendingWords` | Splits both `3` tokens in the staged stream. The largest ID is now 5, so the vocabulary grows to 6. |
| `save(path)` | 11 / 6 | `FittedState` | `Session::fitted()` rebuilds the index once for both edits and recalibrates all 408 gates from the built-in initial values. The writer saves the result. |
| `load(path, verify=True)` | 11 / 6 | `FittedState` | A new session maps large arrays read-only with `mmap`, closes the file descriptor, checks the file and gates, and reconstructs derived tables from the counts and gates. |

**What triggers a rebuild?** Reading `total_tokens` or `vocab_size` and applying another replacement can use the staged state directly. Scoring, reading gates, and saving require an index consistent with the current corpus. On the staged stream, equal-length edits mark matches in parallel using one bit per token and write in place after all workers succeed. Length-changing edits reuse the initial edit's `Rule::rewrite` path: count matches and compute output lengths per document, then, if any matches exist, allocate the token buffer once and fill it in parallel. A miss returns 0; an identity rule only counts non-overlapping matches. Both preserve the current state.

### 1.1 Python interface and C bindings

| File | Entry point | Responsibility |
| :--- | :--- | :--- |
| [`__init__.py`](../any_gram/__init__.py) | `AnyGram`, `MAX_VOCAB`, `__version__` | Exports public names, including the vocabulary limit $`2^{23}-1`$. |
| [`core.py`](../any_gram/core.py) | `AnyGram` | Validates arguments, owns the native handle exclusively, and rejects `copy.copy()` and `copy.deepcopy()`. `_pack()` prepares contiguous token and length arrays. It copies each document from an iterator and can reuse prepacked `(flat, lens)` buffers. |
| [`_binding.py`](../any_gram/_binding.py) | `library()` | Compiles or loads the shared library on demand, binds C functions with `ctypes`, and translates errors. |
| [`_core.cpp`](../any_gram/_core.cpp) | `ag_new` and related functions | Manages the `Session` and implements indexing, calibration, scoring, and corpus edits. |

**How does `ag_bits` distinguish its two inputs?** `bits(docs)` passes a lengths pointer to score the supplied documents through `em_tree_eval_bits`. With leave-one-document-out scoring enabled, an exact match of the entire batch to the training corpus lets the engine use training document IDs directly. `train_bits()` passes a null pointer. `Session::training` looks up a training total and calls `em_tree_train_bits` on a miss. Python computes BPB by dividing the total bits by the original byte count.

**Which training queries share a result?** The key is `4 * key_order + 2 * use_cache + (loo >= 0)`. Let $`L_{\max}`$ be the longest training document length. For finite orders above $`L_{\max}`$, a prefix of at most $`L_{\max}-1`$ tokens cannot reach the raw-count layer. These orders share `key_order = max_doc_len + 1`. The unbounded-order leave-one-document-out traversal can sum floating-point values in a different order and gets its own `key_order = 0`. If $`L_{\max}\le 1`$, every prediction is at a document start and `use_cache` reduces to 0. After the first call, timing the same `train_bits()` query mostly measures lookup and interface overhead.

**Which document does an external query exclude?** `ag_bits` accepts a finite `double` threshold `loo <= 1`. Negative values use all training counts. Training scores use known document IDs, so all nonnegative thresholds are equivalent. `ag_delta_bits` always excludes the current document. For an external query, `find_exact_doc_t` checks both document boundaries first. An exact match excludes one copy. Otherwise the engine selects a source as in [Algorithm §5.4](algorithm_en.md#54-overlap-thresholds-for-external-documents):

1. `Overlap` uses an unbounded-order cursor to collect spans that occur just once in the training corpus. The fraction of the query covered by their union bounds the coverage of any one source from above.
2. If this bound is positive and meets the threshold, use `doc_starts` to group spans by source and compute each union separately. Pick the source with the greatest coverage, breaking ties by training order. Coverage must be positive and meet the threshold.
3. At unbounded order with a positive threshold, the scorer can compute the full-corpus score while collecting spans. It keeps that score if no source qualifies. Otherwise it builds `ExclTable` for the entire source and rescores the query with an empty document-prefix cache. For finite orders or a zero threshold, it selects the source first and scores once.

A worker can reuse the last `ExclTable` if the source span is nonempty, its endpoints agree, and the queries start with the same token. The first token matters because higher orders use empirical frequencies only at the document start. The table need only count that token in the source. Order 1 needs the full within-document frequency table.

### 1.2 Source code index

The Section Map at the top of [`_core.cpp`](../any_gram/_core.cpp) gives line ranges. Follow the links below or search for the bracketed numbers or symbols in an editor. The [documentation checker](../tests/check_docs.py) cross-checks the map, section headings, and citations.

| Section | Operation | Main symbols |
| :--- | :--- | :--- |
| [`[1]`](../any_gram/_core.cpp#L112) | Convert probabilities to bits, schedule work, lock, and allocate memory | `token_bits`, `BigAlloc`, `ZeroBuf`, `ag_trim_heap()` |
| [`[1b]`](../any_gram/_core.cpp#L483) | Lay out, check, and map files; manage containers | `kEdgeLayout`, `select_edge_mode`, `ModelHeader`, `XXH64`, `MMapFile`, `CompactArr`, `RankBits`, `Documents` |
| [`[2]`](../any_gram/_core.cpp#L1619) | Encode states and build the suffix index | `EdgeStore`, `FlatNode`, `ColdNode12`, `ColdNode16W`, `Pair2Store`, `PackedRep`, `PackedPos<5>`, `PackedPos<6>`; see §3.1 for build functions |
| [`[3]`](../any_gram/_core.cpp#L3390) | Look up base model discounts | `Discounts` |
| [`[4]`](../any_gram/_core.cpp#L3466) | Update the document-prefix cache online and support split and bridge operations | `PatriciaTrie`, `TrieCursor` |
| [`[4b]`](../any_gram/_core.cpp#L3767) | Evaluate gates, attribute contributions, and project updates | `kSchemaTag`, `kInitU16`, `eval_token`, `eval_ord1_cache`, `update` in `gated` |
| [`[5]`](../any_gram/_core.cpp#L4756) | Organize the model and access the index | `ModelBase`, `CompactModel<IdxT>`; [`[5.1]`](../any_gram/_core.cpp#L4811) layout, [`[5.2]`](../any_gram/_core.cpp#L4874) edge ranges, quantile buckets, and reverse bitmap for one-token contexts, [`[5.3]`](../any_gram/_core.cpp#L5099) node and edge accessors |
| [`[5.4]`](../any_gram/_core.cpp#L5348) | Exclude a document and advance the cursor | `ExclTable`, `Cursor`; [`[5.5]`](../any_gram/_core.cpp#L6268) leave-one-document-out traversal and `raw_buckets` |
| [`[5.6]`](../any_gram/_core.cpp#L6483) | Score and generate | Scoring helpers; [`[5.7]`](../any_gram/_core.cpp#L6506) sampling and prefix cursors, [`[5.8]`](../any_gram/_core.cpp#L6586) calibration and scoring, [`[5.9]`](../any_gram/_core.cpp#L7204) prediction and generation |
| [`[5.10]`](../any_gram/_core.cpp#L7651) | Edit, save, load, repack, and build | `rewrite_flat`, `save_model`, `load_from_mmap`, `repack_hot_nodes`; [`[5.11]`](../any_gram/_core.cpp#L8329) `build_model` |
| [`[6]`](../any_gram/_core.cpp#L8650) | Prepare batched perturbations | [`[6.1]`](../any_gram/_core.cpp#L8653) `Empirical`, row and edge accumulators, `FastWriteCache`; [`[6.2]`](../any_gram/_core.cpp#L9159) `PerturbTurboBase<IdxT>` |
| [`[6.3]`](../any_gram/_core.cpp#L9245) | Access states, organize candidates, and combine contributions | `StateRef`; [`[6.4]`](../any_gram/_core.cpp#L9773) `CandidateIndex` and `GenIndex`, [`[6.5]`](../any_gram/_core.cpp#L10704) backoff bridges, [`[6.6]`](../any_gram/_core.cpp#L10958) worker reduction, [`[6.7]`](../any_gram/_core.cpp#L12232) global settlement |
| [`[6.8]`](../any_gram/_core.cpp#L13884) | Record per-token contributions and share a scan | `PerturbTurboEngine<IdxT>`; [`[6.9]`](../any_gram/_core.cpp#L15947) `scan_corpus_impl`, `AG_PART` instantiation groups |
| [`[7]`](../any_gram/_core.cpp#L16602) | Enter a session through the C ABI | `build_index`, `load_model_dispatch`, `fit_joint`, `Session`, `extern "C"` |

## 2. Index structures and memory layout

The $`D`$ training documents contain $`N`$ tokens from a vocabulary of size $`V`$. For $`N\gt0`$, the index inserts `SEP = V` between documents and at both ends of the corpus, giving a stream of $`M=N+D+1`$ symbols. Positions start at zero. `doc_starts` records the positions of all $`D+1`$ separators.

For example, `[[0, 1], [2]]` becomes `SEP 0 1 SEP 2 SEP`, with `doc_starts = [0, 3, 5]`. Document `d` occupies the half-open interval `[doc_starts[d] + 1, doc_starts[d + 1])`. Adjacent separators delimit an empty document. The all-empty case $`N=0`$ has a separate representation: $`M=0`$, all entries of `doc_starts` are zero, and the root is the only state.

A lookup uses three kinds of numbers: a **token ID** selects an edge, a **state ID** locates a record, and a **corpus position** lets us read a neighboring token. Each has its own range and storage width.

### 2.1 State IDs and addressing

Strings with identical end-position sets share a state. Appending the same token filters and shifts both sets in the same way, so the strings can share a transition. At the root, read `root_trans[tok]` directly. At another explicit node, look up the label `tok` in its row. A returned `dst` of 0 means a miss; traversal starts at root 0 explicitly. How do other IDs give us counts and successors?

Write `S = n_states` for the number of explicit nodes including the root, `H = n_hot` for the hot nodes, and `P = n_pair2` for the pairs of end positions. Leaf IDs start at `L = leaf_base = S + P`. The exclusive upper bound on destination IDs is `B = L + M`. The symbol $`B`$ for `leaf_base` in [Algorithm §3.2](algorithm_en.md#32-end-position-sets-and-the-reversed-suffix-tree) corresponds to $`L`$ here.

| ID range | Record | Bytes per entry (32- / 64-bit index) | Addressing |
| :--- | :--- | ---: | :--- |
| `[0, H)` | Hot `FlatNode` | 24 / 32 | Use the node ID as the subscript. An extra sentinel bounds the last row of edges. |
| `[H, S)` | Cold `ColdNode12` / `ColdNode16W` | 12 / 16 | Use `dst - H`. |
| `[S, L)` | Two occurrences: `Pair2` | 8 / 8–10 | `pair2.get(dst - S)` returns both end positions. |
| `[L, B)` | Implicit leaf | 0 / 0 | `dst - L` gives the unique end position directly. |

**Reading counts from an edge.** In the [five-document example](algorithm_en.md#example-corpus), extending `reads` with `books` gives positions 6, 13, and 20. The destination is an explicit node with `occ = 3`. Extending `reads` with `newspapers` gives positions 27 and 32, a `Pair2`. Starting from `and reads` and appending `newspapers` leaves only position 27, so the destination is `L + 27`. Pairs and leaves give direct access to neighboring tokens in the corpus, saving a node and a row of edges.

The perturbation engine calls a non-root explicit node `Node3` because its strings occur at least three times. A temporary `StateRef` uses two `IdxT` fields (8 or 16 B total). For a pair, both fields hold positions. The three largest values of the second field denote an empty reference, a `Node3`, and a leaf, respectively. All three exceed the range of valid positions.

**How wide is a position pair?** `Pair2Store` need only cover positions in $`[0,M)`$. A new model chooses one width for the table based on $`M`$, with the first position in the low bits. The section directory records the bytes per pair in `elem_bytes`.

| Capacity condition | Bits/position | Bytes/pair |
| :--- | ---: | ---: |
| $`M\le 2^{32}`$ | 32 | 8 |
| $`2^{32}\lt M\le 2^{36}`$ | 36 | 9 |
| $`2^{36}\lt M\le 2^{40}`$ | 40 | 10 |

For $`M=7{,}000{,}000{,}000`$, two 36-bit positions take 9 B together. A 64-bit index can also load 16 B pairs of two `uint64_t` values and preserves that width on save.

**When does the entire index widen?** By default, for a nonempty stream no longer than `kNarrowLengthMax`, `build_index` first calls `build_model<uint32_t>`. If a field exceeds its range, the builder reports overflow and releases the partial index. `build_index` then retries with `build_model<uint64_t>`. Longer streams go straight to the wide index. The table gives the limits **at build time**.

| Build constraint | 32-bit index (`uint32_t`) | 64-bit index (`uint64_t`) |
| :--- | :--- | :--- |
| Delimited stream length $`M`$ | $`M \le \mathrm{kNarrowLengthMax} = 2^{31}-1`$ | $`M \lt 2^{40}`$ |
| Explicit nodes $`S`$ | $`S \lt 2^{30}`$ | $`S \lt 2^{40}`$ |
| Per-symbol (incl. `SEP`) and non-root node counts | Below `kNarrowOccLimit` ($`2^{30}`$) | 64-bit counts with 64-bit overflow table |
| Edge table entries and inline edges | At most `INT32_MAX` each | Each below $`2^{40}`$ |
| Exclusive destination bound $`B`$ | $`B\le 2^{32}-1`$ | $`B\lt 2^{40}`$ |

**Why three limits at 30, 31, and 32 bits?** The narrow count word reserves two bits for flags, and overflow keys reserve two for field IDs. A temporary edge cursor reserves one bit for an inline flag. Destination IDs can use an entire unsigned word. Thus $`M\ge 2^{30}`$ can still fit a narrow index. Conversely, even if the stream length fits, a single token or the $`D+1`$ occurrences of `SEP` can trigger widening. The wide index still uses 40-bit positions and destinations. All limits in a column apply together.

### 2.2 Encoding hot and cold nodes

An explicit node describes both a string and a row. `len` is the length of the longest string in the state, `occ` is its frequency, and `cstar` counts its distinct left neighbors. The **successor row of the longest string** has total continuation count `tot_cs` over in-vocabulary successors. `b1` and `b2` count successor types with continuation counts of 2 and at least 3, respectively. Subtract both from the in-vocabulary degree to obtain the singleton count `b0`. `SEP` can be a left neighbor but is excluded from predictions.

`repack_hot_nodes` partitions nodes according to whether their fields fit the compact cold format. Both formats carry the same statistical information. A regular hot row uses `edge_begin` in this node and the next to delimit its edges. A regular cold row stores its own edge count. An eligible single-edge row stores the edge inline.

**Hot nodes in a 32-bit index.** The 24-byte `FlatNode<uint32_t>` has 4-byte alignment:

| Offset | Fields | Interpretation |
| ---: | :--- | :--- |
| `0..7` | `edge_begin`, `link` | Edge start and suffix link, 4 B each |
| `8..11` | `occ_flags` | Bit 31: `has_sep`; bit 30: `is_inl`; low 30 bits: `occ` |
| `12..15` | `len16`, `cstar16` | 2 B each |
| `16..23` | `full` or `inl` | Regular: `tot_cs` (4 B), `b1_16` and `b2_16` (2 B each). Inline: edge (6 B) and `tot_cs16` (2 B). |

A `0xFFFF` in `len16`, `cstar16`, `b1_16`, or `b2_16` points into the sorted overflow table `OvTable`, keyed by `4 * v + field` where `v` is the node ID and `field` runs from 0 to 3 in the order just listed. The root count equals `corpus_len`. For $`M \ge 2^{30}`$, the builder clears the root's `occ_flags` and readers take the count directly from `corpus_len`.

**Hot nodes in a 64-bit index.** `FlatNode<uint64_t>` occupies 32 bytes with 8-byte alignment.

| Offset | Fields | Interpretation |
| ---: | :--- | :--- |
| `0..7` | `edge_begin` | Edge start, 8 B |
| `8..11` | `link_p1` | Low 32 bits of the suffix link plus one |
| `12..15` | `occ_flags` | Same flags as in a 32-bit index; all ones in the low 30 bits indicate overflow |
| `16..19` | `len16`, `cstar16` | 2 B each |
| `20..23` | `tot_cs32` | Sum of continuation counts; `0xFFFFFFFF` indicates overflow |
| `24..31` | `full` or `inline_td` | Regular: `b1_16` and `b2_16` (2 B each), 4 B padding. Inline: a single 8 B edge. |

In a 64-bit index, both hot and cold nodes encode the suffix link plus one. A zero value denotes no link. When `S > UINT32_MAX`, a separate `link_hi` array adds one high byte per explicit state. The encoded value for state `v` is then `link_p1 + (uint64_t(link_hi[v]) << 32)`.

A wide `OvTable` has 64-bit keys and values. The key is `8 * v + field`. Fields 0–3 match the narrow layout; 4 and 5 denote `occ` and `tot_cs`. Ordinary fields allow direct access. Only an overflow marker calls for a binary search in the sorted table.

**Cold nodes in a 32-bit index.** `repack_hot_nodes` considers lengths 2–128 with 3–15 occurrences and `1 <= cstar <= occ`. A regular row also requires at most 15 edges, `tot_cs <= 15`, and `b1, b2 <= 7`. An inline row needs `tot_cs == cstar` and no `SEP` edge. A qualifying node fits in three 32-bit words: `link`, `w0`, and `w1`. In a regular row `w0` holds the edge start. In an inline row `w0` and the low 16 bits of `w1` hold the edge together.

| `w1` bits | Width | Regular (`is_inl = 0`) | Inline single-edge (`is_inl = 1`) |
| :--- | ---: | :--- | :--- |
| `31` | 1 | `is_inl = 0` | `is_inl = 1` |
| `30..24` | 7 | `len - 1` | `len - 1` |
| `23..20` | 4 | `occ` | `occ` |
| `19..16` | 4 | `cstar` ($`1\dots 15`$) | `cstar`, also used as `tot_cs` |
| `15` | 1 | `has_sep` | Edge bit 47 |
| `14..11` | 4 | `edge_cnt` ($`0\dots 15`$) | Edge bits 46–43 |
| `10..7` | 4 | `tot_cs` ($`0\dots 15`$) | Edge bits 42–39 |
| `6..4` / `3..1` / `0` | 3 / 3 / 1 | `b1` and `b2` (each $`0\dots 7`$), reserved `0` | Edge bits 38–32 |

**Decoding a row.** In the five documents, `and reads` and `sits down and reads` share end positions 5, 12, 19, and 26. The longest string has length 4 and three distinct left neighbors. For `books` and `newspapers`, raw counts are `(3, 1)` and continuation counts are `(2, 1)`. This regular cold row has `w1 = 0x03431190`. The high bits give `len - 1 = 3`, `occ = 4`, `cstar = 3`; the low bits give `has_sep = 0`, `edge_cnt = 2`, `tot_cs = 3`, `b1 = 1`, `b2 = 0`. Follow `w0` to the two edges. If only `and reads` matches, both successors remain, but `down` is the only left neighbor for either extension. The continuation counts become `(1, 1)`. This is why a cursor also records the actual match length.

**Cold nodes in a 64-bit index.** A 16 B `ColdNode16W` accommodates lengths 2–256, 3–63 occurrences, and `1 <= cstar <= occ`. Its first two 32-bit words hold `link_p1` and `meta`. From high to low, `meta` stores `is_inl` and `has_sep` (1 bit each), `len - 1` (8 bits), `occ`, `cstar`, and the number of edges in the edge table (6 bits each), then 4 reserved bits. The last 8 B depend on the row type:

- A regular row stores `edge_off` (4 B), `tot_cs` (2 B), `b1` and `b2` (1 B each). Every 65,536 cold nodes share a 64-bit base. The edge start of cold node `i` is `cold_edge_base[i >> 16] + edge_off`.
- An inline row stores `inline_td`. It requires `tot_cs == cstar`, no `SEP` edge, and zero entries in the edge table.

### 2.3 Edge table formats and width selection

**Looking up an edge.** Each row of `EdgeStore` is sorted by increasing token ID, so a `SEP` edge always comes last. `find_impl` probes the midpoint and points on either side to narrow the interval, then checks the label. A row of degree $`d`$ takes $`O(\log(d+1))`$ comparisons. A single edge with an in-vocabulary label can go inline if the edge and counts fit. A narrow node has a 6 B slot for 5 or 6 B encodings. A wide node always uses 8 B for an inline edge.

**How are bits divided between the fields?** A packed edge stores `tok` in the high $`a`$ bits and `dst` in the low $`b`$ bits. The largest label is $`V`$ (including `SEP`), and the largest possible ID is $`B-1`$. The conditions are therefore $`V\lt 2^a`$ and $`B\le 2^b`$. `select_edge_mode(V, B)` takes the first layout that fits, in the order below. In `[1b]`, `kEdgeLayout` records `width`, `dst_bits`, `lsh`, `s_key`, `dmask`, and `vmask` by on-disk mode code. `EdgePack<IdxT>` interprets the fields of `Raw8`.

| `EdgeMode` | Code | Bytes/edge | Bits: `tok` / `dst` | Condition |
| :--- | ---: | ---: | :--- | :--- |
| `Pack10_30` | 3 | 5 | 10 / 30 | $`V \lt 1024`$ and $`B \le 2^{30}`$ |
| `Pack20_28` | 1 | 6 | 20 / 28 | $`V \lt 2^{20}`$ and $`B \le 2^{28}`$ |
| `Pack16_32` | 2 | 6 | 16 / 32 | $`V \lt 65536`$ and $`B \le 2^{32}`$ |
| `Pack17_31` | 8 | 6 | 17 / 31 | $`V \lt 2^{17}`$ and $`B \le 2^{31}`$ |
| `Pack15_33` | 4 | 6 | 15 / 33 | $`V \lt 2^{15}`$ and $`B \le 2^{33}`$ |
| `Pack10_38` | 7 | 6 | 10 / 38 | $`V \lt 2^{10}`$ and $`B \le 2^{38}`$ |
| `Pack16_40` | 5 | 7 | 16 / 40 | $`V \lt 2^{16}`$ and $`B \le 2^{40}`$ |
| `Pack20_36` | 6 | 7 | 20 / 36 | $`V \lt 2^{20}`$ and $`B \le 2^{36}`$ |
| `Raw8` | 0 | 8 | 32 / 32 or 24 / 40 | Otherwise, for 32- and 64-bit indices respectively |

With $`V=50{,}000`$ and $`B=2^{28}`$, `Pack20_28` takes precedence. Increasing the bound by one selects `Pack16_32`. Both use 6 B per edge. With this priority order, `Pack17_31` covers $`2^{16}\le V\lt 2^{17}`$ and $`2^{28}\lt B\le 2^{31}`$, keeping eligible single edges small enough to fit inline in narrow nodes.

**Why the extra bytes at the end?** Reading a packed edge takes an unaligned 8 B load at its starting address and a mask to retain the useful bits. For $`E\gt0`$ edges of $`w`$ bytes each, the array takes $`wE+(8-w)`$ bytes. `edge_pad_bytes` adds space only once, at the end of the array: 3, 2, or 1 B for 5, 6, or 7 B edges. An empty array takes 0 B. The file format applies 64 B section alignment separately (§5.5).

### 2.4 Corpus encoding and the position index

**From a position to a token.** `CompactSeq` encodes the training stream. The decoder must distinguish `SEP` from every token present. At $`V=256`$, token IDs span the entire byte range. A nonempty corpus can still use one byte per symbol if an unused byte value can stand for `SEP`. The per-symbol costs below exclude rounding up the final bitmap word.

| Mode | Backing arrays | Bytes/symbol | Range (incl. `SEP`) | `SEP` handling |
| ---: | :--- | ---: | :--- | :--- |
| `0` | `d8` (`uint8_t[M]`) | 1.00 B | $`V \le 255`$ (`SEP` $`\le 255`$) | Stored directly as `V` in `d8` |
| `5` | `d8` (`uint8_t[M]`) | **1.00 B** | $`V = 256`$ with an unused byte `sep_code` | Encodes `SEP = 256` as `sep_code`, decoded on read |
| `2` | `d16` (`uint16_t[M]`) | 2.00 B | $`256 \le V \le 65535`$ (without Mode 5) | Stored directly in `d16` |
| `3` | `d16` + `hi1` (`uint64_t[(M+63)/64]`) | **2.125 B** | $`65536 \le V \le 131071`$ | Low 16 bits in `d16`, bit 16 packed into bitmap `hi1` |
| `4` | `d16` + `hi8` (`uint8_t[M]`) | 3.00 B | $`131072 \le V \lt 2^{23}`$ | Low 16 bits in `d16`, high 8 bits in `hi8` (full 24-bit) |

An $`M`$-bit bitmap takes $`Q=8\lceil M/64\rceil`$ bytes. Mode 3 uses exactly $`2M+Q`$ bytes. For `V = 256` with all documents empty, the vocabulary selects Mode 2 with zero entries.

**From a position to a state.** Leave-one-document-out (LOO) scans need the states touched at each position. `CompactModel::Positions` groups two auxiliary tables: `PackedRep` maps an end position to a representative node, and `P2BitSet` flags positions where the scanner must reconstruct a pair. These tables speed up state lookup. The `cache=True` query option controls the document-prefix cache separately.

Once `count_suffix_states` gives $`S`$, `PackedRep::est_bytes(M, S)` estimates the space needed to decide whether to build the tables. Every layout stores the low 16 bits of each ID separately in `lo16`. The table includes the pair bitmap $`Q`$ and excludes allocator overhead. A wide index budgets 8 B per ID. Whenever the tables fit, $`S \le M \le 2^{32}-1`$, so a wide index can use the same three encodings by state count.

| Index and node count | Budget estimate | Array bytes | ID bits above `lo16` |
| :--- | ---: | ---: | :--- |
| 32-bit, $`S \le 2^{24}`$ | $`3M+Q`$ | $`3M+Q`$ | 8 bits in `hi8` |
| 32-bit, $`2^{24} \lt S \le 2^{25}`$ | $`3M+2Q`$ | $`3M+2Q`$ | `hi8` plus a `hi1` bitmap |
| 32-bit, $`S \gt 2^{25}`$ | $`4M+Q`$ | $`4M+Q`$ | 16 bits in `hi` |
| 64-bit | $`8M+Q`$ | As above, selected by $`S`$ | Same as above |

**How long do these tables live?** A full build requires `M <= UINT32_MAX` to create them. Subject to that condition, the combined estimate determines their lifetime:

| Budget | `fit()` | BytePiece callbacks `ag_bp_probe_v1` and `ag_bp_splits_v1` |
| :--- | :--- | :--- |
| Up to 256 MiB | Build and retain after calibration | Same |
| Above 256 MiB, up to 2,048 MiB | Build; `fit_joint` releases `transient_rep` after calibration | Keep the transient tables for pruning |
| Above 2,048 MiB | Omit both tables | Same |

Lightweight builds and model files omit both tables. Sparse LOO perturbation borrows existing tables. Dense LOO perturbation takes ownership and reuses a document's `lo16` slice for [low-frequency edge weights](#44-accumulator-addressing-and-precision) once it has read that document's representative nodes. When the tables are absent, the scanner reconstructs states in batches.

## 3. Index construction and one-pass stationary calibration

### 3.1 Low-peak build pipeline

**How can we find strings that share end positions?** A string ending at $`p`$ starts at $`M-1-p`$ after reversal. Sorting the suffixes of the reversed stream brings those with a common prefix together. `build_model` in `[5.11]` turns these contiguous intervals into nodes, then recovers the forward edges needed for prediction.

1. **Sort suffixes.** `parallel_sa_lcp_bwt` uses at most $`O(\log M)`$ rounds of prefix doubling. The work per round depends on the unresolved buckets. `sa` gives the start position at each rank, `lcp` the longest common prefix length between adjacent suffixes, and `bwt` the symbols for left extensions. Each consumed inverse rank becomes the prefix length at that position (PLCP). Narrow builds store the left extension in the high bits, release the reversed stream and gather both columns together. Since $`i+\mathrm{PLCP}[i]`$ never decreases, long prefixes need only a sparse list of changes to its high bits. The wide `SaElemT<uint64_t>` stores 40-bit positions in `PackedPos<5>`, saving 37.5% of the suffix array space compared with 8 B entries.
2. **Build the tree in two passes.** `scan_suffix_states<CountOnly>` scans rank intervals with a monotone stack. First, `count_suffix_states` counts states in parallel by first-symbol bucket to obtain the starting node IDs `chunk_base` and maximum tree depth `max_depth`. Depth counts retained levels. A decreasing sequence of prefix lengths can insert a parent above a subtree already popped from the stack, so the counting frame carries that subtree’s height. Next, `fill_suffix_tree` writes suffix links `st_link` and node attributes, reusing consumed `lcp` entries for `leaf_parent`. The temporary `CompactArr` buffers use `uint16_t` for `st_len` and `st_occ`. For `st_cstar` they use `uint8_t` when `V <= 512` and `uint16_t` otherwise. An `OvTable` holds overflows.
3. **Prepare lowest common ancestor (LCA) queries.** When `max_depth <= 512`, the engine follows parent pointers in time proportional to the distance climbed. For deeper trees, `build_hld` performs heavy-light decomposition, so each query crosses $`O(\log S)`$ chains. It first counts children in `hld_top` and computes subtree sizes and heavy children bottom up in `sz` and `heavy`. After releasing `sz`, it reuses `hld_top` for chain heads.
4. **Recover forward edges.** `build_weiner_links` first scans in rank order. For each successor, it walks from the leaf's parent up to the first ancestor containing the previous occurrence of that successor, adding an edge to each row below that ancestor. Strict local maxima of adjacent LCA depths for the same successor correspond to pair destinations. The write pass groups the end positions of a row by successor. A bucket with one or two entries gives a leaf or pair directly. For three or more entries the LCA of the first and last extended suffixes in rank order gives the explicit destination. The builder counts entries before allocating and writing them. Its temporary write cursor `EdgeHeadT<IdxT>` takes 4 B in a narrow index or a 6 B `PackedPos<6>` in a wide one. `kInlineBit` at bit 31 or 40, counting from zero, marks an inline edge. The low bits hold an offset into the edge table or temporary inline array.

**How does the position table save a temporary array?** For rank $`r`$, set $`p=M-1-\mathrm{sa}[r]`$ and copy `leaf_parent[r]` to `rep_at_pos[p]`. Extending left by one token in the reversed stream advances the original position from $`p`$ to $`p+1`$. With `PackedRep`, the builder can release `leaf_parent` before writing edges and look up parents by position. Otherwise it uses suffix ranks. When building the position table with $`S\le M/4`$ and $`S\le 2^{28}`$, the builder first compresses leaf parents into runs with 28 bits for the ID and 4 bits for the run length minus one. It frees the original array before allocating the table. See [Algorithm §3.3](algorithm_en.md#33-forward-transitions-via-weiner-links) for the rank mapping and boundary cases.

A full build also calls `repack_hot_nodes` to separate hot and cold nodes and apply the same permutation to their references. Both widths group old IDs into blocks of $`2^{14}`$. Each entry stores a 2-bit tier and a 14-bit rank within that tier in the block. Adding the block's tier offset gives the new ID. This costs 2 B per entry plus four node offsets and four edge offsets per block, each a `size_t`. Repacking releases consumed pages in batches with `madvise(MADV_DONTNEED)`. Lightweight builds skip repacking. The suffix structure takes $`O(M)`$ space. Including the vocabulary and document boundaries, the base model index takes $`O(M+V+D)`$. For $`N\gt0`$, the stream length already accounts for boundaries, reducing this to $`O(M+V)`$. Peak memory also includes the buffers live at the same stage of construction.

### 3.2 One-pass stationary calibration

**Why two ways to group 408 gates?** For storage and the public interface, `cfg_.p` holds 84 base model gates followed by 324 document-prefix cache gates. For calibration, the first 397 coordinates jointly determine predictions at unbounded order with caching. The last 11 apply only to `order=1, cache=True`. The table uses global indices. Add 84 to the zero-based local indices in the [cache parameter table](algorithm_en.md#324-parameter-layout-reference).

| Global indices | Count | Gate | Binning |
| :--- | ---: | :--- | :--- |
| `0..83` | 84 | Base model discount $`x`$ | 7 order bins × 4 row-total bins × 3 successor-count bins |
| `84..107` | 24 | Higher-order unigram backoff $`\pi_0`$ | 4 bins of $`b_{\mathrm{ref}}`$ × 6 values of `u0_bin` |
| `108..112` | 5 | Higher-order excess-count mixture $`\phi_0`$ | `u0_bin` in `1..5` |
| `113..392` | 280 | Suffix backoff $`\pi_{\mathrm{suf}}`$ | 5 depth bands × 7 bins of $`b_{\mathrm{ref}}`$ × 8 bins of $`(Z,U)`$ |
| `393..396` | 4 | Suffix recency $`\psi_{\mathrm{rec}}`$ | `min(ob, 3)` |
| `397..402` | 6 | Independent order-1 unigram backoff $`\pi_0^{(1)}`$ | `u0_bin` in `0..5` |
| `403..407` | 5 | Independent order-1 excess-count mixture $`\phi_0^{(1)}`$ | `u0_bin` in `1..5` |

**Starting point.** `kInitU16` stores 408 unsigned 16-bit integers in 816 B. `default_param(j)` decodes each as `clip_coord(j, (kInitU16[j] + 0.5) / 65536)`. The result $`c_j`$ is both the starting point for attribution and the mode `center[j]` of the centered Beta prior. See [Tools](../tools/README_en.md#reproducing-the-built-in-table) for how to train and reproduce the table.

**One document, two sets of attributions.** `em_tree_loo_estep` schedules documents of at least two tokens by decreasing length, breaking ties by increasing document ID. No gate is active at the empty prefix, so the first token only initializes subsequent predictions. For the remaining tokens, the same leave-one-document-out pass maintains three kinds of workspace:

- **Exclude the entire document from the base model.** `ExclTable` expands only the states touched by this document and propagates deductions along suffix links. After aggregation, `ExclNode` reuses the slots for the global count and pending child count to store the local ID of the nearest surviving node and the parent depth. For $`V\le 262144`$, `DocCounts` uses direct addressing and clears only entries touched by the document. Larger vocabularies use a hash table.
- **Read the observed prefix from the cache.** `cache_loo_step` tracks prefix counts, distinct successors and the latest successor using the document's `ExclTable` node IDs. Visiting longer suffixes first lets shorter suffixes read target counts from the updated rows. For pairs it checks the other position directly. Matching endpoint sets are nested, so adjacent rows with equal prefix counts can be combined before splitting by octave. General queries use `PatriciaTrie` and the [longest-match recurrence](algorithm_en.md#61-hierarchical-gated-cache-structure-324-parameters).
- **Record the path for the current token.** `walk_loo_rep_step` records compressed base layers in `LayerBuf`. Starting from the fold's continuation distribution, `gated::eval_token<true>` accumulates attributions for the 397 joint gates. Starting from the fold's frequency distribution, `gated::eval_ord1_cache` does the same for the 11 independent gates. A binary gate cancels the mass common to both branches, then credits `A` or `B` according to the sign of the difference.

**Cache selection.** Calibration and unbounded leave-one-out scoring estimate extra row visits at the start of each document. A row whose parent depth is zero or a power of two starts an octave. Count it once: every later visit corresponds to a distinct cache step. Count other rows by their occurrences in the document. Each insertion into the compressed trie adds at most one branch and one leaf, so the budget is twice the document length. As soon as the sum exceeds this budget, stop counting and use `PatriciaTrie` for the entire document, with a separate sparse table for the document frequencies needed by calibration. Otherwise `cache_loo_step` needs at most twice as many temporary rows as tokens. Both paths apply gates in the same order.

In a `PatriciaTrie` node, `token_or_row` changes meaning as the set of successors grows. With one successor it stores the token ID. With 2–15 it stores a 32-bit mask. The low five bits of the ID rule out definite misses; a short list resolves the full ID. At 16 successors (`kIndexAt`), the field becomes a stable row ID and `edge` indexes successors by hash. The high bit of the key distinguishes successor records from trie edges.

**Storage and arithmetic on long chains.** Both `LayerBuf` and the perturbation buffer `CaptureBuf` for affine maps and attribution frames use `gated::ScratchList`. Short chains fit on the stack. On overflow, records move to the heap, where capacity doubles as needed. Only the length resets between positions. Once statistics are collected, forward and reverse work is proportional to the number of compressed layers plus cache steps. Long copies can skip entire compressed edges. A short-period string with explicit nodes at every depth can still take quadratic time over the document.

- A uniform tail at orders eight and above shares a gate $`x_8`$. A tail of length $`m`$ uses $`x_8^m`$. The constant `k_tail_table = 64` limits only precomputation in `tail_pow` and `geom_minus_nxn`. For longer intervals, `pow` gives the power and `Cfg::accum_tail` uses `expm1` and `log1p` for geometric sums. Reference backoff mass, prediction plans, and shifted perturbation layers also use the full interval.
- If the probability falls below $`2^{-900}`$ in the reverse pass, `eval_token<true>` uses $`\log(gp)=\log g+\log p`$ to peel off pure backoff factors. Each cache backoff gate on a miss contributes 1 to `B`. An explicit row divides the credit in proportion to each bin's discount mass. A tail gate shared across $`m`$ successive layers contributes $`m`$. Even if the forward result underflows to zero, the engine can accumulate these contributions before taking a reciprocal in a safe range.

**Simultaneous update.** Each worker sums per-token contributions in `double` in `gated::Acc`. The reduction across workers uses `long double`. At the initial point $`c`$, denote the totals by $`\tilde A_j(c),\tilde B_j(c)`$. In `[4b]`, `gated::update` adds the prior and projects each coordinate:

$$
p_j^{\mathrm{new}} = \mathrm{clip}_j\left(\frac{\tilde B_j(c)+\kappa c_j}{\tilde A_j(c)+\tilde B_j(c)+\kappa}\right),\qquad \kappa=2.
$$

A bin with no attribution retains $`c_j`$. Both `fit()` and a rebuild after edits take just this step (`kCalibSteps = 1`). The [stationarity conditions](algorithm_en.md#gradient-induced-projected-fixed-point-map) characterize fixed points of this map. A full step can decrease the joint objective. Testing stationarity requires recomputing attributions at the new point and checking the projected residual. Floating-point reduction order can affect the last digits.

## 4. Queries and batched perturbation

### 4.1 Single-token scoring and full-vocabulary prediction

**Where does the cursor stop?** `Cursor` tracks both a matching state and the actual match length $`\ell`$ within the document. At document starts and at order 1, the base model uses the smoothed frequency distribution `p_emp`. Elsewhere it starts with the continuation distribution `p1` and adds contributions from rows on the suffix chain:

| Query order | Longest context retained | Which layer uses raw counts? |
| :--- | :--- | :--- |
| Finite order $`n\ge 2`$ | `Cursor::trim` caps the length at $`\min(\ell,n-1)`$ | If $`\ell\ge n-1`$, the top layer at depth $`n-1`$ uses raw counts. Other layers use continuation counts. |
| Unbounded order `order='inf'` (`0` in the C ABI) | $`\ell`$ | All nonempty contexts use continuation counts. |

Return to the cold row in §2.2. Suppose the prefix for predicting token four is `down and reads`. At depth 3, `order=4` uses raw counts `(3, 1)`, while `order=5` and `order='inf'` use continuation counts `(1, 1)`. At depth 2, all three queries use `(1, 1)`. A product of backoff factors can combine consecutive uniform layers.

**Known targets: `bits()`.** Given a cursor and row statistics, looking up a target edge at $`s`$ explicit nodes of maximum degree $`d`$ takes $`O(s\log(2+d))`$ operations. `token_bits` converts the target probability to bits using a probability floor of $`10^{-300}`$. A finite-order top layer can require an additional $`O(d)`$ scan to determine the raw count bins. Queries at different orders can reuse the result:

1. `prepare_em_tree_query` initializes `top_counts` for finite orders only when a prefix in this batch can reach $`n-1`$. If every target is at a document start, it uses `p_emp` directly. For `gen()` the prefix length is bounded by `prefix_len + max_tokens - 1`.
2. `raw_buckets` skips `SEP` and classifies destinations by ID into one, two, or at least three occurrences. If the total equals the in-vocabulary degree, every successor occurs once. With a single successor, the total determines its bin. Only other rows need a scan or lookup.
3. For rows with at least 16 in-vocabulary successors, the first edge offset $`e`$ selects slot $`\lfloor e/16\rfloor`$. Such rows are disjoint and start at least 16 edges apart, so the slot is unique. For $`E`$ edges, `ZeroBuf` reserves $`\lfloor E/16\rfloor`$ zeroed 8 B slots. The low and high 32 bits store $`b_0+1`$ and $`b_2`$, respectively. All zeros mean empty. Subtract the other two bins from the degree to recover $`b_1`$. Concurrent first visits atomically publish the same pair of integers.

The table stores full-corpus bins. Leave-one-document-out scoring adjusts affected bins for the remaining counts before selecting discounts. `ExclTable` uses a common row layout to store deductions from raw counts and switches to a hash index at 16 distinct successors. Ordinary scoring looks up each requested successor. Batched perturbations read the remaining frequency from the destination state, so the row needs entries only for edges that change bins. An edge observed at least three times changes bins only if fewer than three occurrences survive exclusion. For singleton and doubleton edges, the stored positions determine the surviving counts directly.

**All possible targets: `ntp()`.** Candidates with the same prefix share backoff and cache weights. `em_tree_next_probs` checks the prefix and prepares the cursor. At finite order, the base model cursor advances over at most the last $`n-1`$ tokens. The document-prefix cache, when enabled, reads the whole prefix. Higher-order prediction then takes two steps:

1. `build_em_base_plan` walks the chain, recording layer weights, leaf and pair contributions, and mass reaching the unigram distribution. It also fixes the base model gates at $`1/2`$ to compute the reference backoff mass $`b_{\mathrm{ref}}`$. `prepare_em_cache_plan` uses the reference mass to compute cache weights along `PatriciaTrie`.
2. `em_tree_predict_next_probs` uses `apply_em_base_plan` to write the scaled unigram distribution and add sparse contributions along outgoing edges. With caching, `apply_em_cache_sparse` adds within-document distributions. Once the cursor is ready, $`s`$ compressed steps enumerating $`E_h`$ edges in total take $`O(V+s+E_h)`$ time for the base model. Caching adds the cost of visiting the path and the supports of its distributions.

**What can be reused across prefixes?** A base node has a fixed list of successors in a fixed order. The discounted direct probability of each edge depends only on the node and the readout: a single continuation row, or a raw-count row indexed by the order band of its gates. For rows with at least 16 valid successors, `readout_row` stores these probabilities in edge order. Each query applies its own prefix weight. The model allocates the `double` arrays on demand with a combined budget of 8 MiB, favoring frequent nodes. These arrays derive from the index and fitted gates, are independent of the document-prefix cache, and are omitted from the model file.

Let $`a`$ be the total weight reaching the continuation distribution, including cache scaling. Every token receives at least $`a\cdot 10^{-4}/V`$. If this bound falls below the smallest normal `double`, `expand_em_plans` recomputes in log space using `LogMass`. Before returning, `ntp()` exponentiates and applies a floor of the smallest positive subnormal `double`.

**Successive predictions: `gen()`.** `em_tree_generate` reuses the cursor, history, and probability buffer within a call. At temperature $`\tau=0`$, it chooses the smallest ID attaining the maximum probability. For $`\tau\gt0`$, sampling weights are proportional to $`p_i^{1/\tau}`$. The ordinary path divides by the maximum probability first when $`\tau\ne1`$. The log-space path uses $`\exp((\log p_i-\max_j\log p_j)/\tau)`$ directly, preserving differences between tiny probabilities that can affect sampling at higher temperatures. The returned sequence includes `eos_token` if reached.

### 4.2 Shared computation in batch perturbation evaluation

`delta_bits()` packs both sides of each rule in input order into a contiguous token array with offsets. For example, `[([3], [1, 2]), ([4], [2, 1])]` gives `ids = [3, 1, 2, 4, 2, 1]` and `offsets = [0, 1, 3, 4, 6]`. The C++ `Rule` borrows these spans for the call. `Batch` deduplicates rules and records the output slots.

Each rule starts from the same original corpus. Within each document it selects non-overlapping matches from left to right. Tokens just written cannot match again in the same edit. Identity rules and misses return zero. Let $`K`$ count the distinct active rules and $`p,q`$ denote the lengths of their two sides. The engine computes a gain `before - after`, then negates it on output. Thus `delta_bits()` returns **edited minus original bits** in input order.

**What can a batch share?** With `exact=False`, `Session::delta_bits` first dispatches by order and cache setting. The table distinguishes exact counting, full rescoring with fixed gates, and estimation with fixed gates. See [Perturbation §1.4](perturbation_en.md#14-evaluation-paths-for-rule-batches).

| Query | Scope | Evaluation |
| :--- | :--- | :--- |
| `order=1` | Any rule | At depth zero, score each edit in full using the smoothed empirical distribution. With caching, update prefix counts token by token. |
| Finite $`n\ge2`$ | $`K_f\ge2`$ rules pass the length, count and work limits, and $`K_f M\gt2^{14}`$ | `PerturbTurboEngine<IdxT>` shares the original scoring pass, selecting continuation and raw rows by edited depth. Recount other candidates separately. |
| `order='inf'` | Rules passing the length and count checks, including a single rule | `PerturbTurboEngine<IdxT>` shares one scoring pass over the original corpus, replays local windows, and estimates effects outside them (§4.3). |
| Full recount at any order | Rules excluded from the shared scan or flagged for review | Apply each rule separately, rebuild a lightweight index with `build_index` and score in full with the original gates. |

**Why does a recount visit every document?** A rule edits only matching documents but may change successor counts used elsewhere. Each prediction also excludes the current document’s edited counts. Call `delta_bits([rule], ...)` separately for each rule to obtain a fixed-gate reference at finite order. If the corpus contains only one nonempty document, its training fold is empty under LOO. With caching off, every finite order then predicts uniformly, so it suffices to compare $`N\log_2 V`$ before and after each edit.

**How is scratch space bounded?** `EditBudget` estimates how many tokens and events each general replacement must retain around matches, including extra space for fold-specific votes. The target per block is $`2^{25}`$ units. If a block already has a positive cost and adding the next rule would exceed the target, that rule starts a new block. A single eligible rule stays intact even if its estimate exceeds the target. All blocks use the sparse or dense layout chosen for the full active batch. Ordinary splits query the original index directly and use none of this budget.

**Shared-scan limits.** The fast path requires $`N\gt0`$, $`M\ge4`$, and $`1\le p,q\le256`$ for every active rule. `can_run_turbo` also checks the number of documents, maximum document length, index ranges, candidate count, total target length, and local count capacity. Each token frequency must be below $`2^{30}`$ for a narrow index or $`2^{31}`$ for a wide one. The upper bound on destination tokens emitted by a rule must also fit in a signed 32-bit count delta. Using the number of rules entering the scan for $`K`$, batches with `n_states >= 4096` and $`24K\lt V`$ use [sparse accumulators](#44-accumulator-addressing-and-precision); the rest use dense accumulators.

**When are gates recalibrated?** With `exact=True`, a per-rule refit defines the reference. Uncached unigram probabilities depend only on within-fold counts and vocabulary size. In this case, when only one document is nonempty, the engine computes the exact delta directly from counts. With `exact=False`, all orders keep the original gates and use the new vocabulary size for smoothing when a rule adds IDs. Rebuilds use one level of parallelism. When few rules can run concurrently and the corpus is large, the pool works on one rebuild at a time. Otherwise workers take different rules.

### 4.3 Higher-order perturbations: sharing the original scoring pass

`prepare_candidates` indexes a rule $`u\to v`$ in one of two ways. Both kinds can share a batch. Preparation costs depend on rule shape and matches.

- **Ordinary splits.** For $`p=1`$ and $`q\ge 2`$, if the target uses only existing IDs and omits the source token, `CandidateIndex` links candidates by source token. The prefix, suffix, adjacent-pair, and first-step bridge tables are sized by the total target length of these rules. Rules with the same source and first piece share an index of predecessor overlaps. For $`r`$ distinct keys, the hash table allows $`O(\log(r+1))`$ probes. Keys that exhaust this budget or whose counts do not fit in a slot go into a sorted overflow array. Binary search there keeps the worst-case lookup cost logarithmic.
- **General replacements.** `GenIndex` handles merges, equal-length edits, multi-token rewrites, and splits that introduce IDs or retain the source token. It looks up a one-token source by ID. For a longer source it looks up the first two tokens and checks the remainder. For example, `a b a → x` selects only the first match in `a b a b a`. Rules with the same source and boundary handling share match boundaries and some statistics. Each target receives its own score.

**Finite-order readout.** `top` is the maximum context depth $`n-1`$; unbounded order uses `UINT32_MAX`. `StepTraceT` records shorter continuation layers. When a split adds $`s`$ tokens to a depth-$`j`$ context, only layers with $`j+s\lt n-1`$ remain continuation layers. Once the edited prefix is long enough, `raw_after` recovers the raw frequency row at depth $`n-1`$. At order two the maximum depth is one, so the raw frequency row takes the continuation unigram as its input. If several original contexts expand to the same context, combine their successor counts before selecting discount bins. For example, a successor seen once in each of two rows removes two entries from the singleton bin and adds one to the doubleton bin. For wide rows, these corrections reuse the successor intersections described below.

General replacements also require collecting non-overlapping matches by document. `GenEdits` indexes frequency changes near matches by suffix and subtracts the current document's changes. Where two affected regions overlap, the first block stops at the start of the next. Temporary tables are released after the scan. See [Perturbation §4.2](perturbation_en.md#42-left-side-local-replay-of-a-matched-block).

**Each block shares a single scoring pass over the original corpus.** If a source can overlap itself and occurs more than once, preparation also counts non-overlapping matches per document. `scan_corpus_impl` advances in the original order within each document. Candidates read the same original history; local replay affects only the current rule's score. The pseudocode omits scheduling and empty-row checks:

```text
Prepare candidate indices, bridge statistics, and accumulators; collect local count changes for finite-order general rules
For each nonempty document in parallel:
    Exclude the current document; reset its prefix cache
    For each original position i:
        Score the token and record the backoff chain; read the cache path before updating
        Accumulate sensitivities to the base distribution, rows, and edges in reverse
        Rescore matched blocks and right windows; record pending changes per rule
        If another prediction follows, update the prefix cache with the original token
Reduce worker contributions
For each candidate, merge count changes, settle costs outside the windows, and rescore if needed
```

**Why can predecessor rows be merged online?** When caching is enabled, an ordinary split $`S\to A\ldots L`$ routes the original rows for $`S`$ and $`L`$ to the last piece $`L`$. Let $`F_x`$ be the followers of $`x`$ in the document prefix. Before renaming, the merged support size is $`\lvert F_L\rvert+\lvert F_S\setminus F_L\rvert`$. Maintain just the second term: add one on the first $`S\to z`$ if $`z\notin F_L`$, and subtract one after scoring the first $`L\to z`$ if $`z\in F_S`$. Only an original predecessor $`L`$ queries this difference. Since $`S\ne L`$, the scanner can register the next follower of $`S`$ one step early, counting the just-read transition as already seen. Then rename follower $`S`$ to $`A`$ and add internal pairs. Repeated pairs add counts but contribute to support only once. Active entries initialize depth-1 follower checks (`a_0`, next piece, and moved predecessor count) lazily on first fire and update them monotonically during the scan, while each tail caches its first four followers inline to avoid repeated Patricia probes.

**What do the limits bound?** `del_score_split` scores an ordinary split piece by piece. `SplitMemo` can replay inner results that depend only on the rule and fold for repeated matches in a document. Its slot budget depends on document length; excess results are recomputed. The other limits apply to distinct operations:

| Limit | Operation bounded |
| :--- | :--- |
| 16 entries in `CurStepCache` | Records available for reuse on the left path |
| 6 original positions, or 8 with caching | Ordinary replay window to the right of a match, ending no later than the next match of this rule or the document end |
| $`\min(q-1,32)`$ | Length of proper target suffixes replayed by the base model on the right of a general replacement; the full target is handled separately |
| `kMaxRightDepth = 16` | Rightward search depth for count changes during global settlement of ordinary splits |

The window bounds the number of positions to replay; the order bounds the prediction depth at each position. At unbounded order the original context can extend to the document start.

**Backoff bridges and settlement.** `EdgeAccel` uses the cumulative continuation counts in `root_cs` to define quantile buckets for one-token contexts. These buckets and predecessor bitmaps narrow the search range. `FirstBridge` stores statistics of followers shared by the target suffix and source token. `BridgeBank` shares full-corpus intersections, and `BridgeMemo` reuses fold corrections within a worker. General replacements aggregate triples and quadruples inside blocks and across boundaries, with one vote per distinct predecessor for each context and successor. New IDs also change the smoothing mass through the new vocabulary size.

`finalize_gains` sorts each rule's events by context and successor. A unit increment or decrement usually fits in the event itself. Transfers and changes that need more fields refer to an `EdgeMod` in a separate array. The engine combines all changes to the same edge before updating the row total and discount buckets. If an estimate is nonfinite or `RowReach` detects possible overlap in row or bin-change contributions for an ordinary split, `Session::delta_bits` recounts that rule in full with the original gates. At finite order the same applies if a reverse search or an edit table exceeds its resource allowance. The figure shows the four sources of split events and the three settlement steps. See [Perturbation §4.4](perturbation_en.md#44-global-estimates-outside-the-local-window) for the derivation.

![A local scan emits four types of contributions for three stages of aggregation by shared statistic](assets/perturbation_emit_settle_en.svg)

### 4.4 Accumulator addressing and precision

**Which contributions need their own slots?** Sparse storage first identifies the rows and edges needed by the candidates. Active rows and edges to explicit nodes use double-precision slots directly. Leaf and pair edges receive 16-bit weight slots on demand. `SparseEdgeMap` selects a shard with the low four bits of the row ID and combines the remaining bits with the token ID to form the key. If the key, slot and two-bit edge type fit in 64 bits, one load retrieves all three. Otherwise a separate array holds the values. Dense storage uses three addressing schemes: node ID, edge rank, and occurrence start.

**Dense rows and edges to explicit nodes.** A node ID addresses its row. For each non-`SEP` edge to a `Node3` destination, `RankBits` sets a bit at physical edge index $`e`$. Counting the set bits before it, `rank(e)`, gives a consecutive slot index. For example, if only edges 2, 5, and 9 are marked, their slots are 0, 1, and 2. The row handles its own inline edge.

`RowGradF` and `EdgeSlot12` take 28 B and 12 B, respectively. Tagged slots redirect updates to `RowGradD` (56 B) or `EdgeSlotD` (24 B). Row frequency determines precision for rows (depth-one rows always use double precision). Explicit edges first promote by destination frequency, then fill any remaining double-precision slot budget in descending 32-bucket octave order ($`\lfloor\log_2\mathrm{occ}\rfloor`$) with whole-target incoming edges to states satisfying $`3\le c^*(v)\lt\mathrm{occ}(v)`$, suppressing multi-thread rounding flips near half-vote boundaries. Settlement reads the type and document ownership from the slot.

`FastWriteCache` combines row and explicit-edge updates in double precision within each worker before writing them in batches. Even a single worker groups updates to reduce the loss of small contributions during repeated single-precision addition. With multiple writers, the slot index selects a striped lock.

**Dense low-frequency edges.** Let $`h`$ be the longest context of an explicit row, $`k`$ its length, and $`y`$ the target token at position $`p`$ in the delimited stream. A leaf or pair destination implies full-corpus counts $`c(h)\ge 3`$ and $`c(hy)\lt 3`$. Fix the start $`s=p-k`$. As the string extends to the right, its occurrence count can only decrease or stay constant. It can cross this threshold at most once. Thus two low-frequency edge occurrences cannot share a start, even for the two occurrences of one pair edge.

`AdjointWriter` stores nonnegative weights in 16-bit slots at `alpha_by_start[s]`, normally using BF16. Above the largest finite BF16 value it sets the sign bit and stores the nearest integer to $`32\log_2\alpha`$ in the low 15 bits, bounding rounding error in the logarithm by $`1/64`$ bit. If all matches come from one document and a leave-one-out estimate uses such an extreme weight, the rule receives a full recount at fixed gates. Settlement recovers the end position from a leaf ID or `Pair2` and subtracts the row depth. Layers inactive in the fold and unscorable contexts containing `SEP` leave their slots at zero. On wide indices, depths beyond the scorable document length also yield zero.

The array takes $`2M`$ bytes. If the dense LOO scan has taken ownership of `PackedRep`, it first clears the separator positions. After building the exclusion table for a document, the worker clears that document's `lo16` slice and writes weights in place. Every write starts inside the current document, so workers use disjoint slices. Without a reusable position table, the engine allocates a separate zero-initialized array.

## 5. Model file format

An `.agm` file contains **a 128 B fixed header, a section directory, and data sections**, in that order. The header determines how to interpret the arrays. The directory gives the location, element width, and count for each array. The loader maps the training stream and index directly, copies 408 gates, and rebuilds unigram probabilities and derived gate tables. Each query accumulates within-document statistics from an empty prefix.

**The token stream and boundaries suffice to recover the training documents.** Apply the same sharing policy as for the training data. `ANYGRAM2` writes native structures and arrays, so reader and writer must have compatible byte order and structure layouts. The offsets and Python example below assume a standard little-endian platform.

### 5.1 Fixed header: `ModelHeader` (128 B)

| Byte offset | Type | Field | Description |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `magic` | Fixed magic `ANYGRAM2` |
| `8..9` | `uint16_t` | `version` | Format version, fixed to `2` |
| `10` | `uint8_t` | `format_mode` | Layout mode, `0` = `kFormatFlatMmap` |
| `11` | `uint8_t` | `idx_bytes` | Index width: `4` (`uint32_t`) or `8` (`uint64_t`) |
| `12` | `uint8_t` | `corpus_mode` | `CompactSeq` mode: `0 / 2 / 3 / 4 / 5` |
| `13` | `uint8_t` | `edge_w` | Bytes per edge: `5 / 6 / 7 / 8` (must match `edge_mode`) |
| `14` | `uint8_t` | `edge_mode` | `EdgeMode` code `0..8`; [§2.3](#23-edge-table-formats-and-width-selection) maps codes to field widths |
| `15` | `uint8_t` | `flags` | 8-bit feature bitmap (see §5.2) |
| `16..17` | `uint16_t` | `sep_code` | Unused byte replacing `SEP=256` in Mode 5 (`0` otherwise) |
| `18` | `uint8_t` | `flat_bytes` | `sizeof(FlatNode<IdxT>)`: `24` or `32` |
| `19` | `uint8_t` | `node_layout` | Node layout: `0` for a 32-bit index or `1` for a 64-bit index |
| `20..23` | `uint32_t` | `V` | Vocabulary size ($`1 \le V \le 2^{23}-1`$) |
| `24..31` | `double` | `eps` | Unigram smoothing marker. The loader requires `1e-4`; models fitted with a different value require refitting. |
| `32..39` | `uint64_t` | `total_tokens` | Total training tokens $`N`$ |
| `40..47` | `uint64_t` | `n_docs` | Number of training documents $`D`$ |
| `48..55` | `uint64_t` | `n_states` | Explicit node count $`S`$ (hot and cold, including the root and excluding the sentinel) |
| `56..63` | `uint64_t` | `n_pair2` | Number of `Pair2` records $`P`$ |
| `64..71` | `uint64_t` | `corpus_len` | `SEP`-delimited corpus length $`M`$ ($`M - N = D + 1`$ when non-empty) |
| `72..79` | `uint64_t` | `tot_c1` | Unigram continuation total $`\sum_w c^\ast(w)`$ |
| `80..87` | `uint64_t` | `reserved_inline` | Reserved; writers store `0`. Readers ignore the value. The checksum covers these 8 bytes |
| `88..95` | `uint64_t` | `checksum` | File checksum built from `xxHash64` blocks (see §5.4) |
| `96..103` | `uint64_t` | `n_sections` | Number of `SectionEntry` records (`1..256`) |
| `104..111` | `uint64_t` | `schema_tag` | Layout tag `kSchemaTag`: `0x4634303800000000 \| (84 << 16) \| 324`. The high 32 bits encode `F408`. The checksum covers this field. |
| `112..127` | `uint64_t[2]` | `reserved64` | Reserved tail (16 B, must be `0`) |

Before reading nodes, check `magic`, `version`, and `schema_tag`, then select the layout from `(idx_bytes, flat_bytes, node_layout)`: `(4, 24, 0)` for a narrow index or `(8, 32, 1)` for a wide one. Read `edge_w` separately. Two files with the same `idx_bytes` can use different edge encodings.

**Migrating a 0.1.3 file.** The [converter](../tools/convert_v1.py) recovers the `SEP`-delimited stream from block 23 of `ANYGRAM1`, refits the model, and writes a 0.2.0 `ANYGRAM2` file for `load()`.

### 5.2 `flags` 8-bit bitmap

| Bit | Constant | Mask | Meaning |
| ---: | :--- | :--- | :--- |
| `0` | `kFlagHasFlat24` | `0x01` | 32-bit index uses 24 B `FlatNode<uint32_t>` (cleared on 64-bit indices) |
| `1` | `kFlagHasChecksum` | `0x02` | Header `checksum` is present; required by `load(..., verify=True)` |
| `2` | `kFlagHasColdNodes` | `0x04` | Contains Group 1 cold-node section (`kSecColdNodes`) |
| `3..7` | Reserved | `0xF8` | Must be zero. The loader rejects the file if set. |

### 5.3 Directory entries (`SectionEntry`, 24 B) and section tags

Each entry holds `tag` and `elem_bytes` (two `uint32_t` fields), then `count` and `offset` (two `uint64_t` fields). A section begins at `offset` bytes from the start of the file and contains `elem_bytes * count` data bytes. Entries are packed consecutively in strictly increasing `tag` order. **Only the end of the directory is padded to a multiple of 64 B.**

The tag encoding is `tag = opt * 2**31 + grp * 256 + id`. The loader skips an unknown tag if the high bit `opt` is 1 and rejects the file if it is 0. All 15 known tags below have `opt = 0`. The data and layout determine which sections the writer includes.

| `(grp, id)` | Section tag | Element | Count or condition for inclusion |
| :--- | :--- | :--- | :--- |
| `(0,0)` | `kSecFlatNodes` | `FlatNode`, 24 / 32 B | `H + 1`, including the sentinel |
| `(0,1)` | `kSecEdges` | `u8` / `u64` | Packed: bytes including the trailing read padding. `Raw8`: `E` edges |
| `(0,2)`, `(0,3)` | `kSecOvIdx`, `kSecOvVal` | `IdxT`, 4 / 8 B | Paired key and value arrays of equal length when the overflow table is nonempty |
| `(0,4)` | `kSecPair2` | `Pair2Store`, 8 / 9 / 10 B | `P`; wide indices also accept 16 B on load |
| `(0,5)` | `kSecCorpusMain` | `u8` / `u16` | `M` |
| `(0,6)` | `kSecCorpusAux` | `u64` / `u8` | `ceil(M / 64)` in Mode 3; `M` in Mode 4 |
| `(0,7)` | `kSecRootTrans` | `IdxT` | `V + 1`, including `SEP` |
| `(0,8)`, `(0,9)` | `kSecRootCs`, `kSecRootOcc` | `u32`, `IdxT` | Unigram continuation counts and frequencies, `V` entries each |
| `(0,10)` | `kSecDocStarts` | `IdxT` | `D + 1` document boundaries |
| `(0,11)` | `kSecLinkHi` | `u8` | `S` high bytes of encoded links only when `S > UINT32_MAX` |
| `(1,0)` | `kSecColdNodes` | `ColdNode12` / `ColdNode16W`, 12 / 16 B | `S - H` cold nodes only when `H < S` |
| `(1,1)` | `kSecColdEdgeBase` | `u64` | Required for wide indices with cold nodes; `ceil((S - H) / 65536)` entries |
| `(2,0)` | `kSecParameters` | `double`, 8 B | Exactly one section; 408 gates in 3,264 B |

**From the parameter section to public attributes.** `kSecParameters` (`0x200`) stores `cfg_.p` in the order in §3.2. The first 84 normalized base model gates follow row-major `(7, 4, 3)` order. `base_params` multiplies entry `j` by `1 + j % 3` to recover the absolute discount. `cache_params` returns a copy of the last 324 entries: 313 higher-order gates and 11 independent order-1 gates.

### 5.4 Model serialization and validation on load

**Writing.** `save()` creates missing parent directories. Both `save()` and `load()` reject paths containing a null byte. `write_sections_parallel` creates a temporary file exclusively in the destination directory, retrying if its short, independent name already exists. It writes sections in chunks of up to 32 MiB before replacing the destination, and cleans up the temporary file on failure or exception.

- Linux and macOS encode paths with `os.fsencode` and create the file with `O_CREAT | O_EXCL` and mode `0644`, subject to `umask`. After `ftruncate` sets the length, up to 16 workers write chunks with `pwrite`. Linux schedules writeback in 128 MiB windows. A successful close precedes `rename`.
- Windows converts UTF-8 paths to absolute wide-character paths and writes sequentially with `CreateFileW` and `WriteFile`. It prefers `FileRenameInfoEx` for replacement, with `MoveFileExW` or `ReplaceFileW` as fallbacks. The loader opens the file with `FILE_SHARE_DELETE` and retains a read-only view of the original file via `MapViewOfFile`.

**Reading.** `load_model_dispatch` checks the header, dimensions, and encoding capacities, then dispatches to `load_from_mmap` by index width. The two loading modes differ in how much data they inspect:

| Object | Default checks | Additional checks with `verify=True` |
| :--- | :--- | :--- |
| File and directory | Section order, offsets, alignment, element widths and counts, file end | Require a checksum and recompute it over the whole file |
| Documents and transitions | Boundary endpoints, monotonicity, document lengths, root transitions, edge ranges, inline destinations, suffix links | Check strictly increasing labels, destination bounds, and the `SEP` flag in each row |
| Pairs and corpus | First and last pairs in a nonempty `Pair2` table | Check every pair and the range of every symbol in the training stream |

Both modes copy all gates to `cfg_.p` and check each entry. Entry `j` must lie in `[eps, 1 - eps]`. Here `eps = gated::coord_eps(j)` is `1e-4 / (1 + j % 3)` for the base model and `1e-6` for the cache. Every non-root explicit node must satisfy `len(link(v)) < len(v)`. Length decreases strictly along suffix links, ruling out cycles.

**Checksum.** `hash_model_parallel` divides the directory, data, and padding following the header into 1 MiB blocks. The `xxHash64` seed for each block is `0x9E3779B97F4A7C15` XOR the zero-based block number. A final hash uses the byte count after the header as its seed. It consumes the 128 B header with `checksum` zeroed, then the digests in block order. The result goes at offset 88. Use verification to detect file corruption and obtain model files from trusted sources.

### 5.5 File size calculation and verification example

Let $`A(x)=64\lceil x/64\rceil`$. For $`n`$ entries, let section $`i`$ have element width $`w_i`$ and count $`c_i`$. Each section is padded separately, including the last one. An empty section occupies 0 B and can share its offset with the next. Thus

$$
\mathrm{bytes}=128+A(24n)+\sum_{i=1}^{n} A(w_i c_i).
$$

Start at `128 + A(24n)`. For each directory entry, check its `offset` and add the aligned section size. The final offset must equal the file length. Reading just the fixed header and directory also lets the example check the size of parameter section `0x200` independently: `408 × 8 = 3,264` B.

```python
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from any_gram import AnyGram

def align64(n):
    return (n + 63) // 64 * 64

EXPECTED_SCHEMA_TAG = (0x46343038 << 32) | (84 << 16) | 324

with TemporaryDirectory() as folder:
    path = Path(folder) / "example.agm"
    with AnyGram().fit([[0, 1, 2], [2, 0]], vocab_size=4) as lm:
        lm.save(path)

    with path.open("rb") as f:
        header = f.read(128)
        magic, version = struct.unpack_from("<8sH", header)
        assert magic == b"ANYGRAM2" and version == 2
        vocab, = struct.unpack_from("<I", header, 20)
        tokens, docs = struct.unpack_from("<QQ", header, 32)
        n, schema_tag = struct.unpack_from("<QQ", header, 96)
        assert schema_tag == EXPECTED_SCHEMA_TAG
        directory = f.read(24 * n)

    pos = 128 + align64(24 * n)
    sizes = {}
    for tag, width, count, offset in struct.iter_unpack("<IIQQ", directory):
        assert offset == pos
        sizes[tag] = width * count
        pos += align64(sizes[tag])
    assert pos == path.stat().st_size
    assert sizes[0x200] == 408 * 8
    print(vocab, tokens, docs, sizes[0x200])  # 4 5 2 3264
```

## 6. Runtime and resource management

### 6.1 Distribution, local compilation, and shared library loading

**When is a compiler needed?** Each `cp38-abi3` wheel contains `any_gram/_core.cpp` and a prebuilt extension for its platform. Module initialization uses CPython's 3.8 limited API. Model calls go directly through `ctypes` to the C ABI. The first call to `AnyGram()` or `AnyGram.load()` proceeds as follows:

1. **Look up the library.** `_prebuilt_path()` looks for `_core` using the extension suffixes supported by the interpreter. In a Git checkout it skips extensions older than the source. If none match, it searches for a cached library (`.dll` on Windows, `.so` elsewhere) by platform and the first 12 hexadecimal digits of the source SHA-256. It checks the package directory, `$XDG_CACHE_HOME/any-gram` if set, `~/.cache/any-gram`, and a dedicated subdirectory of the system temporary directory, in that order.
2. **Compile on a miss.** Only after trying every location does the binding choose the first writable directory. Set `CXX` to select a compiler. The default is `cl` on Windows or the first available of `g++` and `clang++` on Linux and macOS. Where available, `flock` coordinates concurrent builds. The build runs in a temporary directory and replaces the target on success.
3. **Load and bind.** `library()` loads the shared library and binds the C functions. `_verified_library()` checks that `ag_num_base_params()` and `ag_num_cache_params()` return 84 and 324, respectively.

**Parallel compilation.** On-demand builds from a source checkout use a single MSVC translation unit on Windows. On Linux and macOS, `_compile_core()` in `_binding.py` uses `AG_PART` to split explicit template instantiations into four groups. `ThreadPoolExecutor` runs up to four compilation jobs concurrently. The linker combines the object files into one shared library:

| Translation unit | Explicit instantiations and exported code |
| :--- | :--- |
| `AG_PART=1` | `CompactModel<uint32_t>`, `build_model<uint32_t>` |
| `AG_PART=2` | `CompactModel<uint64_t>` and `build_model<uint64_t>` |
| `AG_PART=3` | `PerturbTurboBase<uint32_t>` and `PerturbTurboEngine<uint32_t>` |
| `AG_PART=4` | `PerturbTurboBase<uint64_t>`, `PerturbTurboEngine<uint64_t>`, `Session`, and the `extern "C"` interface |

The binding compiles a single translation unit if `os.cpu_count()` returns 1 or is unavailable, `ANY_GRAM_SINGLE_TU=1` is set, or `CXX` includes `-c`, `-S`, `-E`, or `-shared`.

**Release workflow.** The [build workflow](https://github.com/bojone/any-gram/blob/main/.github/workflows/build_wheels.yml) checks the documentation and native core, then builds and validates a single source distribution. All platforms build wheels from that archive and run the [installed package tests](../tests/README_en.md#pre-release-checks) in isolated environments. The full matrix covers Linux (manylinux and musllinux on both x86-64 and ARM64), Windows x64 and macOS (Intel and Apple Silicon). Each platform and architecture combination shares one `cp38-abi3` wheel across Python versions, for seven wheels in total. A `vX.Y.Z` tag push matching the package version publishes those wheels and the source distribution to PyPI once all checks pass.

**Two callers share a C ABI.** `_core.cpp` exports `extern "C"` functions with `AG_API`. Python releases handles with `ag_free`. BytePiece 1.0.2 obtains two callbacks through `get_lib()`. Each call creates and releases its own `Session`.

| Caller | Handles and operations | Document-prefix cache |
| :--- | :--- | :--- |
| Python | `ag_new` fits a model and `ag_load` loads one. `ag_bits` scores, `ag_next_probs` predicts, `ag_generate` generates, and `ag_delta_bits` evaluates rules. `ag_save` takes a handle and path. | Scoring, prediction, generation, and perturbation functions accept a Boolean `use_cache`. |
| Higher-order BytePiece training | Both callbacks leave out one document at a time. `ag_bp_probe_v1` (7 arguments) writes total bits for the growth probe. `ag_bp_splits_v1` (12 arguments) writes bits after each split minus bits before it, in candidate order, matching `delta_bits()`. BytePiece reuses source token counts from this round of encoding. | The probe uses only the base model. For pruning, `cache=1` enables the cache and `0` uses only the base model. |

`checked()` returns a null pointer on success and a thread-local error string when it catches `std::exception`. The Python binding converts errors to `ValueError` through `errcheck`. BytePiece reacquires the GIL on the calling thread and raises `RuntimeError` with the stage and original message.

### 6.2 Memory sharing and concurrency control

**Who owns the data?** Aligned, contiguous `uint32` and nonnegative `int32` arrays can reuse their input buffers. Lists, strided arrays, and type conversions may require copies. `MappedVec` owns model arrays during training and can reference read-only file mappings directly on load. Leaving a `with` block or calling `free()` releases the handle and its mappings. `weakref.finalize` provides cleanup on garbage collection.

**When can memory be returned?** `BigAlloc` and `ZeroBuf` allocate blocks smaller than 128 KiB on the ordinary heap. Larger blocks use anonymous `mmap` on Linux and macOS or `VirtualAlloc` on Windows, paired with `munmap` or `VirtualFree`, respectively. The threshold applies only to arrays using these allocators. On Linux, tree construction and repacking can also release consumed pages in batches. With glibc, `ag_trim_heap()` calls `malloc_trim(0)` to try to reclaim free heap pages after releasing `transient_rep` or completing a batch of fast perturbations.

**What can run concurrently?** An `RLock` serializes native calls on the same Python instance. Direct C ABI callers must exclude other access while changing the thread limit, editing, rebuilding, or freeing a handle. Within a session, `scores_mu` protects training totals, `gains_mu` serializes shared scans for higher-order perturbations, and `rep_mu` permits concurrent readers of the position tables but requires exclusive access to transfer ownership.

**How do I change the thread limit?** Assigning to `n_threads` validates an integer from 1 through `2**32-1` and caps it at 256. If a handle exists, `ag_set_threads` updates the session and any fitted model under the instance lock. A session awaiting a rebuild uses the new limit on its next fit.

The native thread count is clamped to 1–256. Linux and macOS reuse worker threads within the process. Windows submits work to the system thread pool. The engine runs one parallel job at a time. Nested calls run sequentially on the calling worker. Block partitioning can leave empty trailing shards. `parallel_bucket_sort_desc` prepares a zeroed histogram for every shard before dispatch, so the prefix sum can read all shards uniformly.

**How can processes share a model?** Have each worker `load()` the same file. The OS can share read-only file pages, while each process allocates its own derived arrays and query workspaces. Let active model calls finish before `fork`. The `pthread_atfork` callback registered by `PoolHolder` clears the pool pointer and `in_pool` flag in the child so it can build a fresh pool on demand.

## 7. Measured memory use and calculated file sizes

How large are the core arrays, how many bytes does the file occupy, and how much memory does the process use? We can check each quantity for three word-level models from [Benchmarks](benchmarks_en.md). The labels `96M`, `300M`, and `900M` refer to approximate source text sizes in bytes. All three models use a vocabulary of **29,814** tokens, narrow indices, and Mode 2 corpus encoding at 2 B per symbol including `SEP`.

### 7.1 Core arrays and model files

**Recovering array lengths from the file.** The fixed header gives `N`, `D`, `M`, `S`, and `P`. Subtract the sentinel to obtain the hot-node count `H = kSecFlatNodes.count - 1`. All three edge tables use 6 B packed edges, so `E = (kSecEdges.count - 2) / 6` after removing the 2 B of trailing read padding. Nodes already include their inline edges. Root transitions have a separate array.

| Count | `96M` | `300M` | `900M` |
| :--- | ---: | ---: | ---: |
| Tokens `N` | 31,118,957 | 95,054,347 | 289,712,857 |
| Documents `D` | 47,918 | 172,439 | 439,889 |
| Symbols including separators `M` | 31,166,876 | 95,226,787 | 290,152,747 |
| Explicit nodes `S` | 6,087,298 | 19,395,812 | 60,495,609 |
| Of which hot `H` | 858,817 | 3,005,892 | 10,507,550 |
| Two-occurrence states `P` | 2,644,049 | 7,607,922 | 22,713,760 |
| Edges in the edge array `E` | 24,254,759 | 69,882,903 | 212,659,991 |
| Inline edges | 2,383,382 | 8,464,914 | 27,516,767 |
| Exclusive destination bound `B = S + P + M` | 39,898,223 | 122,230,521 | 373,362,116 |
| Edge encoding | `Pack20_28` | `Pack20_28` | `Pack16_32` |

**The same vocabulary can use different edge layouts.** Under the [selection order in §2.3](#23-edge-table-formats-and-width-selection), `96M` and `300M` both fit $`B \le 2^{28}=268{,}435{,}456`$. They use `Pack20_28`: the high 20 bits store the token ID and the low 28 bits store the destination. For `900M`, $`B`$ exceeds that bound. The vocabulary and separator still fit in 16 bits, so `Pack16_32` leaves 32 bits for the destination. Both layouts take **6 B per edge**.

The table multiplies each array’s element count by its element width and sums bytes before rounding. All three overflow tables are empty. 1 MiB equals $`2^{20}`$ bytes.

| Base arrays | Bytes | `96M` (MiB) | `300M` (MiB) | `900M` (MiB) |
| :--- | :--- | ---: | ---: | ---: |
| Edge array | `6E + 2` | 138.79 | 399.87 | 1,216.85 |
| Corpus | `2M` | 59.45 | 181.63 | 553.42 |
| Hot and cold nodes including sentinel | `24(H + 1) + 12(S - H)` | 79.49 | 256.37 | 812.57 |
| Pairs of end positions | `8P` | 20.17 | 58.04 | 173.29 |
| Root transitions, boundaries, unigram counts and probabilities | `4(V + 1) + 4(D + 1) + 24V` | 0.98 | 1.45 | 2.47 |
| **Array total** | Sum in bytes | **298.88** | **897.37** | **2,758.61** |

![Core array shares, file size calculation, and section alignment for the 900M model](assets/storage_memory_layout_en.svg)

For `900M`, the edge table accounts for **44.1%** of the core arrays: `6 × 212,659,991 + 2 = 1,275,959,948` B. The `24V` term comprises two count arrays with 4 B entries (`root_occ`, `root_cs`) and two probability arrays with 8 B entries (`p_emp`, `p1`). The loader recovers probabilities from counts, saving `16V = 477,024` B on disk.

### 7.2 File size accounting

**From array bytes to file bytes.** Each model has 10 sections: eight core arrays in group 0, the cold nodes in group 1, and the gates in group 2. Under [§5.5](#55-file-size-calculation-and-verification-example), the 128 B header and 240 B directory padded to 256 B put the first section at offset 384. The last section holds 408 gates in exactly 51 blocks of 64 B.

For `900M`, section padding totals 350 B. Subtract the probability arrays from the core array total, then add the header, directory, section padding, and gates: `2,892,607,810 − 477,024 + 128 + 256 + 350 + 3,264 = 2,892,134,784` B. Each calculated size below matches the length written by `save()` byte for byte. The denominator in the last column is the training token count `N`.

| Corpus | Section padding (B) | File size (B) | Bytes per token |
| :--- | ---: | ---: | ---: |
| `96M` | 272 | 312,921,472 | 10.0557 |
| `300M` | 314 | 940,486,336 | 9.8942 |
| `900M` | 350 | 2,892,134,784 | 9.9828 |

### 7.3 Position index and process memory

**Why does peak fitting memory exceed the array total?** Construction and calibration also need input arrays, temporary workspace, and the [position index](#24-corpus-encoding-and-the-position-index). One bitmap takes $`Q=8\lceil M/64\rceil`$ bytes. The explicit node counts place the three models in three different encoding ranges. The table compares the position index budget with two process measurements: `VmHWM` is the resident high-water mark recorded at the end of fitting, and `VmRSS` is resident memory after releasing the input arrays. The last three columns are in MiB.

| Corpus | Position index (bytes) | Estimated index size | Peak fit `VmHWM` | Steady-state `VmRSS` |
| :--- | :--- | ---: | ---: | ---: |
| `96M` | `3M + Q` | 92.88 | 712.54 | 440.79 |
| `300M` | `3M + 2Q` | 295.15 | 1,915.44 | 974.70 |
| `900M` | `4M + Q` | 1,141.43 | 5,886.76 | 2,806.07 |

The `96M` position index takes 92.88 MiB, within the 256 MiB retention budget. `fit()` keeps it after calibration. The `300M` and `900M` estimates exceed 256 MiB but stay within 2,048 MiB, so fitting builds the tables and releases `transient_rep` after calibration. After `load()`, all three models reconstruct position states on demand. Resident memory then depends on the mapped pages accessed and the workspaces used by queries.
