[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](implementation.md)

# Implementation and storage format

The Python interface calls the C++17 core through a C ABI. Each model handle refers to a `Session` that manages the training corpus, suffix index, and gate parameters. `fit()` calibrates **408 gates** in one leave-one-document-out pass: 84 base discount gates and 324 document-prefix cache gates. When `replace()` changes the corpus, it stages the new token stream and document lengths in `PendingWords`. The next operation that needs the index triggers a rebuild and recalibration.

[Algorithm](algorithm_en.md) derives the probability model, hierarchical gating, and one-pass projected fixed-point calibration. [Replacement perturbations](perturbation_en.md) covers batch rule evaluation. [Section 5](#5-model-file-format) specifies the `.agm` header, section directory, and validation rules.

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

1. **Fit and query.** `fit()` builds the compact suffix index and runs one pass of projected fixed-point calibration over the corpus from the universal 16-bit prior. The resulting `FittedState` supports every query order. In the example, `cache=True` lets the scorer use the prefix already read in the current document.
2. **Edit the corpus.** The first replacement merges two occurrences of `0, 1` into `3`. `Session::apply` stages the rewritten stream and document lengths in `PendingWords`, releases the old index, and clears cached training scores. The next call splits `3` on that staged stream. Introducing IDs `4, 5` grows the vocabulary to 6. Equal-length edits on the staged stream run in place. Length-changing edits allocate output on the first match and copy untouched spans in bulk. A miss returns 0; identical sides only count non-overlapping matches.
3. **Rebuild and save.** In the example, `save()` is the first call that needs the new index. `Session::fitted()` rebuilds the index once for both edits and recalibrates all 408 gates from the same prior. At this point `save(path)` writes a complete `.agm` file including the cache parameters. `save(path, cache=False)` writes only the base model.
4. **Load.** `load()` maps large arrays read-only via `mmap` and closes the file descriptor immediately. It checks the file layout and rebuilds derived tables to restore `FittedState`. After loading a base-only file, scoring, prediction, and generation need to recover the cache gates only when `cache=True` and a prediction has a nonempty prefix. Reading `cache_params` or calling `save(path, cache=True)` also triggers recovery. The model runs a calibration pass over the stored corpus from the universal prior and takes only the 324 cache gates from the result.

### 1.1 Python interface and C bindings

| File | Entry point | Responsibility |
| :--- | :--- | :--- |
| [`__init__.py`](../any_gram/__init__.py) | `AnyGram`, `MAX_VOCAB`, `__version__` | Exports public names, including the vocabulary limit $`2^{23}-1`$. |
| [`core.py`](../any_gram/core.py) | `AnyGram` | `_pack()` prepares contiguous arrays of token IDs and document lengths (snapshotting each document from iterators and supporting zero-copy prepacked `(flat, lens)` views). `AnyGram` validates arguments, owns its native handle exclusively, and rejects `copy.copy()` and `copy.deepcopy()`. |
| [`_binding.py`](../any_gram/_binding.py) | `library()` | Compiles (4-way parallel when available) or loads the shared library, binds C functions with `ctypes`, and translates errors. |
| [`_core.cpp`](../any_gram/_core.cpp) | `ag_new` and related functions | Single-file C++17 engine. The handle points to a `Session` managing the corpus, index, calibrated gates, and training score cache. |

`bits(docs)` and `train_bits()` both call `ag_bits`. Passing a lengths pointer selects `em_tree_eval_bits` on the supplied documents. A null pointer selects `Session::training`, which looks up a cached training total keyed by order, `loo`, and `cache`, calling `em_tree_train_bits` on a miss.

The training-total key is `4 * key_order + 2 * use_cache + (loo >= 0)`. If $`L`$ is the longest document length, finite orders above $`L`$ share `key_order = L + 1`. Unbounded order has a separate key `0` for the order component because its traversal uses a different floating-point reduction order. When $`L \le 1`$, all prefixes are empty and `use_cache` is always 0. Repeatedly timing the same `train_bits()` call therefore measures only a cache lookup after the first call.

`ag_bits` and `ag_delta_bits` accept a finite `double` threshold `loo <= 1`. A negative value disables exclusion. Training scores and perturbations use only its sign because the training document is known. For external queries, `find_exact_doc_t` checks both document boundaries. If that fails, `Overlap` collects unique spans using the unbounded cursor, independently of the scoring order. See [Algorithm §5.4](algorithm_en.md#54-overlap-thresholds-for-external-documents).

For positive thresholds at unbounded order, the scorer collects spans while computing the full-corpus score. If their combined coverage falls below the threshold, it can return that score immediately. Otherwise the scorer uses `doc_starts` to group the spans and computes coverage per source. With a match, it builds `ExclTable` for the entire source and rescores the query from an empty prefix cache. Finite orders and threshold zero locate the source before scoring.

Each worker can reuse its previous exclusion table when the source interval is nonempty, its boundaries match, and the queries have the same first token. Higher orders need empirical token frequencies only at the start, so the worker counts just the first query token in the source. Unigrams retain a full frequency table. For finite-order top layers, a row in the exclusion table gains a hash index at 16 distinct successors to avoid repeated linked-list scans on insertions and lookups.

### 1.2 Source code index

The numbers below refer to the section map at the top of [`_core.cpp`](../any_gram/_core.cpp). The [documentation checker](../tests/check_docs.py) cross-checks the map, section headings, and citations in the documentation.

| Section | Responsibility and main symbols |
| :--- | :--- |
| `[1]` | Foundations, math, and concurrency primitives: `token_bits`, thread pool, locks, `BigAlloc`, `ZeroBuf`, `AgMallocTuner`, `ag_trim_heap()` |
| `[1b]` | Model-file SectionTable I/O and containers: `kEdgeLayout`, `select_edge_mode`, `ModelHeader`, `XXH64`, `MMapFile`, `CompactArr`, `RankBits`, `Documents` |
| `[2]` | Parallel repeat-only suffix index: `EdgeStore`, `FlatNode`, `ColdNode12`/`ColdNode16W`, `Pair2Store`, `PackedRep`, `PackedPos<5>`/`PackedPos<6>`, `parallel_sa_lcp_bwt`, `count_suffix_states`, `fill_suffix_tree`, `build_hld`, `build_weiner_links` |
| `[3]` | 84-parameter 4-bin discount layout and base layer helpers: `Discounts` |
| `[4]` | Online document-prefix cache: `PatriciaTrie`, `TrieCursor`, and Turbo perturbation split/bridge helpers |
| `[4b]` | `namespace gated`: 408-gate layout, `kSchemaTag`, universal 16-bit prior `kInitU16`, `eval_token`, `eval_ord1_cache`, and the projected fixed-point step `update` |
| `[5]` | `ModelBase` and `CompactModel<IdxT>`: `[5.1]` compact layout, `[5.2]` `EdgeAccel`, `[5.3]` node and edge accessors, `[5.4]` `ExclTable`/`Cursor`, `[5.5]` LOO batch walks and `raw_buckets`, `[5.6]` scoring helpers, `[5.7]` sampling and prefix cursors, `[5.8]` gate calibration and scoring, `[5.9]` prediction and generation, `[5.10]` corpus rewriting, persistence, and hot/cold repacking, `[5.11]` `build_model` |
| `[6]` | Batched perturbations: `[6.1]` `Unigram`, row and edge accumulators, `TaggedSink`, and `FastWriteCache`; `[6.2]` through `[6.7]` shared state, edge lookup, bridging, and global settlement in `PerturbTurboBase<IdxT>`; `[6.8]` per-token kernels and local scans in `PerturbTurboEngine<IdxT>`; `[6.9]` cache scans, `BigramDeltaEngine`, `dispatch_unigram_cache_gains`, and `AG_PART` explicit instantiation splits |
| `[7]` | `Session` state machine (`std::variant<FittedState, PendingWords>`), `build_index`, `load_model_dispatch`, fitting, and the `extern "C"` interface |

## 2. Index structures and memory layout

Let $`D`$ be the number of documents, $`N`$ the token count, and $`V`$ the vocabulary size. The index places `SEP = V` between documents and at both ends. A nonempty corpus occupies $`M=N+D+1`$ symbols. For example, `[[0, 1], [2]]` becomes `SEP 0 1 SEP 2 SEP`, with separator positions `0, 3, 5` in `doc_starts`. If every document is empty, a special case sets $`M=0`$ and all starts to zero.

### 2.1 State IDs and addressing

Strings with identical end-position sets share a state (see [Algorithm §3](algorithm_en.md#3-linear-space-index--telescoping-interval-jumps)). Let `S = n_states` (explicit nodes including the root), `H = n_hot`, `P = n_pair2`, and `L = leaf_base = S + P`. The range containing the destination ID `dst` determines the location of its record.

| ID range | Type | Bytes per entry (32- / 64-bit index) | Lookup |
| :--- | :--- | ---: | :--- |
| `[0, H)` | Hot `FlatNode` | 24 / 32 | Root 0 and repeated states outside the cold segment. An extra sentinel bounds the last edge range. |
| `[H, S)` | Cold `ColdNode12` / `ColdNode16W` | 12 / 16 | Read entry `dst - H`. |
| `[S, L)` | Two occurrences: `Pair2` | 8 / 8–10 | `pair2.get(dst - S)` holds two end positions. Read neighboring tokens as needed. |
| `[L, L + M)` | Implicit leaf | 0 / 0 | `dst - L` gives a corpus position directly. |

**Compact `Pair2Store`.** `Pair2Store` chooses a single packed width for the entire table from the corpus length $`M`$, avoiding 32-to-64-bit doubling of two-occurrence storage. Each end position lies in $`[0, M)`$:

- $`M \le 2^{32}`$: 32 bits per position, **8 bytes** per pair;
- $`2^{32} \lt M \le 2^{36}`$: 36 bits per position, **9 bytes** per pair;
- $`2^{36} \lt M \le 2^{40}`$: 40 bits per position, **10 bytes** per pair.

The first position occupies the low bits. The section directory records the width in `elem_bytes`. For example, a new model with $`M=7{,}000{,}000{,}000`$ uses 9 bytes per pair. A 64-bit index may also load pairs of two `uint64_t` values (16 bytes); saving such a model preserves its width.

**Field-range widening from 32-bit to 64-bit indices.** `build_index` selects index width from individual field bounds. For a nonempty corpus with `M <= kNarrowLengthMax` ($`2^{31}-1`$), it first attempts a 32-bit `build_model<uint32_t>`. If any field exceeds the limits below during construction, the builder signals overflow and `build_index` automatically retries with 64-bit `build_model<uint64_t>`.

| Build constraint | 32-bit index (`uint32_t`) | 64-bit index (`uint64_t`) |
| :--- | :--- | :--- |
| Delimited stream length $`M`$ | $`M \le \mathrm{kNarrowLengthMax} = 2^{31}-1`$ | $`M \lt 2^{40}`$ |
| Explicit nodes $`S`$ | $`S \lt 2^{30}`$ | $`S \lt 2^{40}`$ |
| Per-symbol (incl. `SEP`) and non-root node counts | Below `kNarrowOccLimit` ($`2^{30}`$) | 64-bit counts with 64-bit overflow table |
| Edge table entries and inline edges | At most `INT32_MAX` each | Each below $`2^{40}`$ |
| Exclusive upper bound on destination IDs | `L + M <= UINT32_MAX` | $`L + M \lt 2^{40}`$ |

The frequency of `SEP` is $`D+1`$. A stream of $`2^{30}`$ symbols or more can remain in a 32-bit index whenever each individual field fits within its narrow bound.

### 2.2 Encoding hot and cold nodes

`occ` counts occurrences, `len` is the length of the longest string in the state, and `cstar` counts its distinct left neighbors. `tot_cs` sums continuation counts over non-`SEP` successors. `b1` and `b2` count successors with counts of exactly 2 and at least 3, respectively. Subtracting both from the non-`SEP` degree gives the number of singletons.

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

The overflow table uses 64-bit keys and values. The key is `8 * v + field`. Fields 0–3 have the same meaning as in a 32-bit index; fields 4 and 5 denote `occ` and `tot_cs`.

**Cold nodes in a 32-bit index.** `repack_hot_nodes` considers lengths 2–128 with 3–15 occurrences and `1 <= cstar <= occ`. A regular row also requires at most 15 edges, `tot_cs <= 15`, and `b1, b2 <= 7`. An inline row needs `tot_cs == cstar` and no `SEP` edge. A qualifying node fits in three 32-bit words: `link`, `w0`, and `w1`. In a regular row `w0` holds the edge start. In an inline row `w0` and the low 16 bits of `w1` hold the edge together.

| `w1` bits | Width | Regular (`is_inl = 0`) | Inline single-edge (`is_inl = 1`) |
| :--- | ---: | :--- | :--- |
| `31` | 1 | `is_inl = 0` | `is_inl = 1` |
| `30..24` | 7 | `len - 1` | `len - 1` |
| `23..20` | 4 | `occ` | `occ` |
| `19..16` | 4 | `cstar` ($`1 \dots 15`$) | `cstar` (with `tot_cs == cstar`) |
| `15` | 1 | `has_sep` | `w1[15..0]` and `w0` form a 48-bit slot |
| `14..11` | 4 | `edge_cnt` (degree $`0 \dots 15`$, `w0` holds `edge_begin`) | Same as above |
| `10..7` | 4 | `tot_cs` ($`0 \dots 15`$) | Same as above |
| `6..4` / `3..1` / `0` | 3 / 3 / 1 | `b1` ($`0 \dots 7`$) / `b2` ($`0 \dots 7`$) / reserved `0` | Same as above |

**Cold nodes in a 64-bit index.** A 16-byte `ColdNode16W` represents lengths 2–256 with 3–63 occurrences and `1 <= cstar <= occ`. The first two 32-bit words hold `link_p1` and `meta`. From high to low, `meta` stores `is_inl` (1 bit), `has_sep` (1 bit), `len - 1` (8 bits), `occ`, `cstar`, the number of edges in the edge table (6 bits each), and 4 reserved bits. The last 8 bytes depend on the row type:

- A regular row stores `edge_off` (4 B), `tot_cs` (2 B), `b1` and `b2` (1 B each). Every 65,536 cold nodes share a 64-bit base. The edge start of cold node `i` is `cold_edge_base[i >> 16] + edge_off`.
- An inline row stores `inline_td`. It requires `tot_cs == cstar`, no `SEP` edge, and zero entries in the edge table.

### 2.3 Edge table formats and width selection

`EdgeStore` sorts each row by token ID. By default it scans rows of up to 12 edges linearly and uses binary search on longer rows. A single edge can live in the node itself if its label differs from `SEP` and the edge and counts fit. A 32-bit node has 6 B for an inline edge, supporting 5- and 6-byte layouts.

All 9 edge encodings are driven by a single descriptor table `kEdgeLayout` in `[1b]` (`width`, `dst_bits`, `lsh`, `s_key`, `dmask`, `vmask`). Write $`B=L+M`$ for the exclusive upper bound on destination IDs. `select_edge_mode(V, B)` selects the first matching format from the table below, with `tok` in the high bits and `dst` in the low bits.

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

For example, with $`V=50{,}000`$ and $`B=2^{28}`$, `Pack20_28` takes precedence. Raising the bound by one selects `Pack16_32`. Both use 6 B per edge. With this priority order, `Pack17_31` covers $`2^{16}\le V\lt 2^{17}`$ and $`2^{28}\lt B\le 2^{31}`$, allowing eligible single edges to fit inline even in 32-bit nodes. Packed reads perform an unaligned 8 B load and mask off unused bits. To make the final read safe, the **entire nonempty array** carries 3, 2, or 1 trailing pad bytes (`edge_pad_bytes`) for 5-, 6-, or 7-byte edges, respectively.

### 2.4 Corpus encoding and the position index

`CompactSeq` encodes both ordinary tokens and `SEP`. For $`V=256`$, a nonempty corpus can use one byte per symbol only if an unused byte value is available for the separator. The per-symbol costs below exclude rounding the final bitmap word up to its full width.

| Mode | Backing arrays | Bytes/symbol | Range (incl. `SEP`) | `SEP` handling |
| ---: | :--- | ---: | :--- | :--- |
| `0` | `d8` (`uint8_t[M]`) | 1.00 B | $`V \le 255`$ (`SEP` $`\le 255`$) | Stored directly as `V` in `d8` |
| `5` | `d8` (`uint8_t[M]`) | **1.00 B** | $`V = 256`$ with an unused byte `sep_code` | Encodes `SEP = 256` as `sep_code`, decoded on read |
| `2` | `d16` (`uint16_t[M]`) | 2.00 B | $`256 \le V \le 65535`$ (without Mode 5) | Stored directly in `d16` |
| `3` | `d16` + `hi1` (`uint64_t[(M+63)/64]`) | **2.125 B** | $`65536 \le V \le 131071`$ | Low 16 bits in `d16`, bit 16 packed into bitmap `hi1` |
| `4` | `d16` + `hi8` (`uint8_t[M]`) | 3.00 B | $`131072 \le V \lt 2^{23}`$ | Low 16 bits in `d16`, high 8 bits in `hi8` (full 24-bit) |

Let $`Q=8\lceil M/64\rceil`$ be the bytes in an $`M`$-bit bitmap. Mode 3 uses exactly $`2M+Q`$ bytes. For `V = 256` with all documents empty, the vocabulary selects Mode 2 with zero entries.

Two additional tables **look up states by position**: `PackedRep` stores representative states and `P2BitSet` marks positions associated with two-occurrence states, accelerating LOO scans. Once `count_suffix_states` yields the exact `S_rep = chunk_base.back()`, `build_model` uses `PackedRep::est_bytes(M, S_rep)` to estimate the combined footprint (including the P2 bitmap) before `fill_suffix_tree`:

| Condition | Bytes | Components |
| :--- | ---: | :--- |
| 32-bit and $`S \le 2^{24}`$ | $`3M+Q`$ | Low 16 and high 8 bits per entry, plus one bitmap |
| 32-bit and $`2^{24} \lt S \le 2^{25}`$ | $`3M+2Q`$ | A second bitmap holds bit 25 |
| Otherwise | `sizeof(IdxT) * M + Q` | Full-width IDs and one bitmap |

A full build uses the following budgets to decide whether to build the two tables. Lightweight builds for finite-order perturbations omit both. When the tables are omitted, `fill_suffix_tree` skips P2 bitmap allocation and atomic bit sets but still records the two-occurrence data needed to build the tree.

- **Permanent retention budget ($`\le 256`$ MiB).** When the combined estimate is at most 256 MiB, `build_weiner_links` scatters `rep_at_pos` directly and the model keeps both tables after calibration. On the unbounded fast LOO perturbation path, sparse batches keep existing position tables for reuse, whereas dense batches release them after the corpus scan to free headroom (see Section 4.2).
- **One-shot `transient_rep` ($`256\dots 2048`$ MiB).** During a full `fit()` (`!lightweight`), if the combined estimate exceeds 256 MiB but stays within 2048 MiB, `build_model` sets `m->transient_rep = true` and `build_weiner_links` scatters `rep_at_pos` once so calibration avoids recomputing matches. Immediately after calibration, the fitting routine calls `release_transient_rep()` (dropping `cached_rep` and `cached_has_p2` and invoking `ag_trim_heap()`) to return pages to the OS before handing the model to Python. Above 2048 MiB or when loaded from disk, traversals compute matches in batches.

This budget governs only position lookup tables; `cache=True` controls the **document-prefix cache**. Position tables are never written to `.agm` files.

## 3. Index construction and one-pass projected fixed-point calibration

### 3.1 Low-peak build pipeline

`build_model` in `[5.11]` constructs the index in four stages. Each stage reuses arrays from earlier stages where possible and releases them after their last use.

1. **Packed suffix sorting (`SaElemT` / `PackedPos<5>`).** Reverse the delimited stream so common suffixes become common prefixes. `parallel_sa_lcp_bwt` sorts this reversed stream into `sa`, `lcp`, and `bwt`. On 64-bit indices, suffix-array elements use 5-byte `PackedPos<5>` (`SaElemT<uint64_t>`, covering lengths $`\lt 2^{40}`$), saving 37.5% relative to 8-byte `uint64_t`.
2. **Two-pass tree construction.** Both passes use the monotone stack in `scan_suffix_states<CountOnly>`. First, `count_suffix_states` counts states in parallel by first-symbol bucket, computes the offsets `chunk_base`, and records `max_depth`. Then `fill_suffix_tree` writes `st_link` and state attributes into preallocated arrays and reuses the `lcp` buffer for `leaf_parent`. The temporary `CompactArr` buffers for `st_len` and `st_occ` use `uint16_t` primary arrays. For `st_cstar` the primary array uses `uint8_t` when `V <= 512` (as in `byte96M`) and `uint16_t` otherwise. Overflow entries go into a sorted `OvTable`.
3. **3-array in-place heavy-light decomposition (`build_hld`).** When `max_depth > 512`, `build_hld` builds heavy-light chains for LCA queries using only three arrays: child degrees are counted in place inside `hld_top`, bottom-up subtree sizes and heavy children use `sz` and `heavy`, and `sz` is freed before writing chain tops back into `hld_top`.
4. **Forward transition recovery and compact repacking (`PackedPos<6>` + `perm32`).** `build_weiner_links` tracks per-state edge cursors in `EdgeHeadT<IdxT>`: on 64-bit indices this is 6-byte `PackedPos<6>`, placing `kInlineBit` at bit 40 (`1ULL << 40`) to preserve the full $`\lt 2^{40}`$ destination address space in 6 bytes. Whenever permanent or transient `PackedRep` ($`\le 2048`$ MiB) is active, `rep_at_pos` is scattered in the same pass, after which `sa`, `lcp_as_lp`, and `b_off` are immediately freed. `repack_hot_nodes` then separates hot and cold states and remaps all references using a 4-byte `perm32` (`uint32_t`) permutation array whenever $`S \le 2^{32}-1`$ (the common case even on 64-bit indices), releasing consumed source pages incrementally with `madvise(MADV_DONTNEED)`.

### 3.2 One-pass projected fixed-point calibration

Once the index is ready, `fit()` accumulates attributions in the leave-one-document-out pass in `[5.8]`. `gated::update` in `[4b]` then updates all coordinates in one step.

**Parameter layout.** The array `cfg_.p` stores all 408 gate coordinates in the open interval $`(0, 1)`$. Storage groups them into **84 base gates and 324 cache gates**. Calibration groups them by objective: the first 397 belong to the cached unbounded-order model, and the last 11 to the independent unigram cache.

| Slice | Offsets | Count | Role and binning |
| :--- | ---: | ---: | :--- |
| Base discount gates | `0..83` | `84` | `7` orders ($`2\dots 7`$ and $`\ge 8`$) $`\times 4`$ continuation bins $`\times 3`$ frequency bins (`base_params` rescales via `x * (1 + j % 3)`) |
| Higher-order cache gates | `84..396` | `313` | `24` unigram mix gates $`\pi_0`$ (4 $`b_{\mathrm{ref}}`$ bins $`\times`$ 6 `u0` bins) + `5` unigram excess gates $`\phi_0`$ + `280` suffix cache gates $`\pi_{\mathrm{suf}}`$ (5 octave depth bands $`\times`$ 7 $`b_{\mathrm{ref}}`$ bins $`\times`$ 8 `(Z, U)` bins) + `4` recency gates $`\psi_{\mathrm{rec}}`$ |
| Decoupled order-1 cache gates | `397..407` | `11` | Dedicated to `order=1, cache=True`: `6` $`\pi_0^{(1)}`$ (`u0` bins `0..5`) + `5` $`\phi_0^{(1)}`$ (`u0` bins `1..5`), decoupled from higher orders |

The compile-time table `kInitU16` holds 408 unsigned 16-bit integers (816 bytes). It defines the universal prior via `default_param(j) = clip_coord(j, (kInitU16[j] + 0.5) / 65536)`. It serves as both the single evaluation point and the centered Beta prior anchor `center[j]`.

**Single full-corpus LOO pass.** `em_tree_loo_estep` sorts documents containing at least two tokens by `(length desc, doc_id asc)` and traverses them once in parallel. For document $`d`$, the base counts exclude all of $`d`$, while the cache sees only its prefix before the current token. The first token initializes the cache. From the second token onward, the two sets of attributions use different starting distributions in the same fold: continuation counts for unbounded order and token frequencies for order 1.

1. **Per-token attribution.** `walk_loo_rep_step` gathers LOO suffix-chain statistics while `doc_cache::State` advances the prefix trie. `gated::eval_token<true>` accumulates `A[j], B[j]` in reverse for the 397 joint unbounded-order gates. `gated::eval_ord1_cache<true>` accumulates attributions for the 11 independent unigram-cache gates in the same scan. Binary gates cancel the probability mass common to both branches and credit `A` or `B` according to the sign of the difference.
2. **Full implicit spans.** A uniform tail sharing gate $`x_8`$ at orders $`\ge 8`$ uses its actual length $`n`$ in $`x_8^n`$. `k_tail_table = 64` limits only precomputation in `tail_pow` and `geom_minus_nxn`. Longer spans use `pow` for the power and `expm1` and `log1p` in `Cfg::accum_tail` for the geometric sums. Reference backoff mass, prediction plans, and shifted perturbation layers also use the full span.
3. **Tiny probabilities.** When the current probability is below $`2^{-900}`$ during the reverse pass, `eval_token<true>` uses $`\log(gp)=\log g+\log p`$ to peel off pure backoff misses. Each cache miss contributes 1 to `B`, an explicit row splits the credit in proportion to each bucket’s discount mass, and a shared tail gate contributes $`n`$ for $`n`$ layers. The reciprocal is taken only once the probability is in a safe range, preserving attribution even if the forward result underflowed to zero.

**One projected fixed-point step.** Thread-local `gated::Acc` buffers are reduced in `long double`. In a single loop over all 408 coordinates, `gated::update` incorporates a centered Beta prior and projects each result onto its allowed interval:

$$
p_j^{\mathrm{new}} = \mathrm{clip}_j\left(\frac{B_j + \kappa c_j}{A_j + B_j + \kappa}\right), \qquad \kappa = 2.
$$

Buckets with no attribution retain the prior center $`c_j`$. Every `fit()` and post-`replace()` rebuild starts at $`c`$ and takes just this step (`kCalibSteps = 1`). Attributions are evaluated before the update. Updating all gates together guarantees neither monotonic improvement of the joint objective nor a stationary point at the new parameters. Floating-point reduction order can affect the last digits.

**Document-prefix cache.** `State::longest` stores the current longest match in the document. Before inserting a token, `walk_and_update_trie` reads its successor counts and applies the [longest-match recurrence](algorithm_en.md#61-hierarchical-gated-cache-structure-324-parameters) to obtain the next depth, capped at $`n-1`$ for finite order $`n`$. Each compressed edge of `PatriciaTrie` requires a lookup of its first token. The match ends at the smaller of the edge depth and `longest`. Per-worker buffers grow with the number of segments and gating steps and are reused. Long copied passages can skip entire compressed edges. A short-period string with explicit nodes at every depth can still take quadratic time over the document.

A single follower is stored inline and multiple followers use a linked list. When the distinct follower count reaches 16 (`kIndexAt`), the node indexes its followers in the same `edge` hash table used for trie edges. The high bit (bit 63) is set for followers and clear for trie edges. The remaining bits of a follower key encode a stable row ID and token ID.

`prepare_em_tree_query` sizes the workspace from the longest context reachable in the query. If every target is at the beginning of a document, the prefix is empty and the scorer uses the unigram frequency distribution directly. For a finite order $`n \ge 2`$, it reserves `raw_buckets` slots for top-layer raw counts only if a context can reach length $`n-1`$. For `gen()`, the context bound is the prefix length plus `max_tokens - 1`.

## 4. Queries and batched perturbation

### 4.1 Single-token scoring and full-vocabulary prediction

`bits()` knows the target at each position and needs only its probability; `ntp()` returns all $`V`$ probabilities. Both start at the state matched by `Cursor`, while `ntp()` precomputes backoff and cache gating coefficients shared across all candidates.

At the top layer of a finite-order query, `raw_buckets` reads the raw count bucket from each destination ID: a leaf occurs once, a position pair twice, and any other non-root explicit node at least three times, skipping the separator. For rows with at least 16 successors, the slot index is the first edge offset divided by 16, rounded down. These rows are disjoint, so their starts are at least 16 edges apart and the indices are unique. For an edge array of length $`E`$, `ZeroBuf` reserves $`\lfloor E/16\rfloor`$ zero-initialized slots. Each 8-byte slot holds two bucket counts; subtracting both from the degree gives the third. All finite orders share these integers; concurrent first visits atomically write the same pair of counts.

1. `em_tree_next_probs` validates the prefix and calls `prepare_em_tree_query`. At finite order $`n \ge 2`$, the base cursor advances over just the last $`n-1`$ tokens, while the prefix cache reads the whole document prefix.
2. `build_em_base_plan` walks the backoff chain, collecting layer weights, pair and leaf contributions, unigram base mass, and reference backoff mass $`b_{\mathrm{ref}}`$. When `cache=True`, `prepare_em_cache_plan` computes serial cache gate weights along `PatriciaTrie`.
3. `em_tree_predict_next_probs` writes the dense unigram base and overlays sparse successors via `apply_em_base_plan`, then mixes in sparse prefix-cache weights via `apply_em_cache_sparse`. Output writing alone takes $`O(V)`$ stores, plus prefix traversal, chain walking, and edge scanning. If the probability lower bound in a higher-order prediction may fall below the smallest normal `double`, `expand_em_plans` repeats the expansion in log space using `LogMass`. `ntp()` exponentiates the result and floors it at the smallest positive subnormal `double`.

`em_tree_generate` (`gen()`) reuses the cursor, history, and probability buffer within one native call. Greedy unigram generation without caching finds the maximum only once because the distribution is constant. Other cases compute the full distribution at each step. With `temperature=0` it selects the maximum probability, breaking ties by smallest ID. Positive temperatures sample proportionally to $`p^{1/T}`$, rescaling by the maximum first when $`T \neq 1`$ on the ordinary path. The log-space path uses weights $`\exp((\log p_i-\max_j\log p_j)/T)`$ directly, preserving differences between extremely small probabilities at high temperatures. On reaching `eos_token`, the returned sequence includes that token.

### 4.2 Shared computation in batch perturbation evaluation

`delta_bits()` packs the left and right sides of each rule in input order into a contiguous token buffer and an offset table. For example, `[([3], [1, 2]), ([4], [2, 1])]` gives `ids = [3, 1, 2, 4, 2, 1]` and `offsets = [0, 1, 3, 4, 6]`. The C++ `Rule` borrows these spans for the call. `Batch` deduplicates rules and records output slots; for eligible splits, `CandidateIndex` references the replacement spans directly.

With `exact=False`, `Session::delta_bits` selects a fast path by order, `loo`, `cache`, and rule shape. These paths reuse the original model’s calibrated gates. See the [dispatch table](perturbation_en.md#14-evaluation-paths-for-rule-batches) for the full conditions.

1. **Unbounded-order batches (`PerturbTurboEngine<IdxT>`).** At `order='inf'`, both 32-bit and 64-bit indices use the same template. With `loo >= 0`, the engine supports scoring with or without the prefix cache. With `loo < 0`, it requires an active prefix cache. Storage is sparse only when `n_states >= 4096` and $`24K \lt V`$, where $`K`$ counts distinct active candidates. All other cases use dense storage.
   - **Accumulator precision.** In dense storage, low-frequency rows and edges use compact slots (`RowGradF` 28 B, `EdgeSlot12` 12 B). `TaggedSink<LoT, HiT>` redirects tagged high-frequency rows and edges into double-precision tables: `hi_row_grad` holds `RowGradD` and `hi_n3_slot` holds `EdgeSlotD`. In sparse storage, all active entries go directly into double-precision tables.
2. **Shared bigram counts (`BigramDeltaEngine<IdxT>`).** At `order=2` with stream length $`M \le 2^{25}`$ including separators, in-vocabulary rules share the original unigram and bigram counts and skip suffix-array construction. For each rule, the engine rewrites only matching documents and accumulates count changes. It then rescores **all nonempty documents** with the updated counts and original gates. Unmatched documents keep their token sequences, but changes to global counts can affect their probabilities too.
3. **Lightweight finite-order index.** In-vocabulary rules at `order >= 3` and in-vocabulary bigram rules above the shared-table length limit use a lightweight index. For each rule, the engine rewrites the corpus, builds this index, and scores the result with the original gates.
4. **Independent 11-gate unigram-cache path (`dispatch_unigram_cache_gains`).** For `order == 1, cache=True` on in-vocabulary single-token splits of length 2–256, the engine fixes the 11 unigram-cache gates and uses a moment approximation for the delta. In LOO mode it applies fold-specific corrections to documents with matches and to unmatched documents containing at least $`1/32`$ of all tokens. Shorter unmatched documents use the global denominator. This fraction selects folds for correction; it does not bound the delta error. At `order == 1, cache=False`, both `exact=False` and `exact=True` use the exact count formulas `Unigram::dispatch_loo` and `Unigram::gain_no_loo`.

Except for the uncached unigram count formula, when `exact=True` or no fast path applies, each rule rewrites a corpus copy and refits the model from the universal 16-bit prior. The thread pool parallelizes one level at a time: if few rules can run concurrently and each rebuild is large, rules run sequentially with the full pool per rebuild; otherwise rules are distributed across threads.

For unbounded split batches, four structures amortize repeated lookups and writes:

| Accelerator | Section | Mechanism |
| :--- | :--- | :--- |
| `EdgeAccel` | `[5.2]` | Direct lookup for hot unigram transitions; bitmaps filter misses; buckets narrow binary searches in high-degree rows. |
| `FastTransCache` | `[6.1]` | 32,768 direct-mapped slots per thread reuse destination, length, and continuation count for `(v, tok)`; `batch_trans_ftc` prefetches batches. |
| `BridgeBank`, `BridgeMemo` | `[6.4]` | Threads share common backoff bridge results; a private memo table avoids repeated intersections. |
| `FastWriteCache` + `TaggedSink` | `[6.1]` | Coalesces updates in FP64 per thread (default 8,192 slots, 256-entry flush batches) and flushes under striped locks via `TaggedSink` into compact low-frequency slots or FP64 hot tables. |

Local rewrites and shared-statistic adjoints are settled in separate stages. The figure corresponds to `[6.7]` and `[6.8]`; see [Perturbation](perturbation_en.md) for the derivation of each term.

![A local scan emits four types of contributions for three stages of aggregation by shared statistic](assets/perturbation_emit_settle_en.svg)

## 5. Model file format

`save(path, cache=None)` always writes the base model and corpus. The `cache` argument controls whether the file also includes the 324 document-prefix cache gates. **The file contains the token stream and boundaries needed to recover the training documents.** Apply the same sharing policy as for the training data.

| `cache` | Save behavior |
| :--- | :--- |
| `None` (default) | Write the parameters available in memory. A freshly fitted model includes the cache. A model loaded from a base file stays base-only on disk until the cache parameters have been reconstructed. |
| `False` | Write only the base model for this save, retaining any cache parameters in memory. |
| `True` | Always write the cache section. If the parameters are missing, recover them in one calibration pass over the stored corpus from the universal 16-bit prior. |

In order, a file contains **an 832-byte fixed header, a section directory, and data sections**. The implementation writes native structures and arrays. The offsets and Python example below assume a standard little-endian layout; reader and writer require compatible byte order and structure layouts.

### 5.1 Fixed header: `ModelHeader` (832 B)

| Byte offset | Type | Field | Description |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `magic` | Fixed magic `ANYGRAM2` |
| `8..9` | `uint16_t` | `version` | Format version, fixed to `1` |
| `10` | `uint8_t` | `format_mode` | Layout mode, `0` = `kFormatFlatMmap` |
| `11` | `uint8_t` | `idx_bytes` | Index width: `4` (`uint32_t`) or `8` (`uint64_t`) |
| `12` | `uint8_t` | `corpus_mode` | `CompactSeq` mode: `0 / 2 / 3 / 4 / 5` |
| `13` | `uint8_t` | `edge_w` | Bytes per edge: `5 / 6 / 7 / 8` (must match `edge_mode`) |
| `14` | `uint8_t` | `edge_mode` | `EdgeMode`: `0=Raw8, 1=Pack20_28, 2=Pack16_32, 3=Pack10_30, 4=Pack15_33, 5=Pack16_40, 6=Pack20_36, 7=Pack10_38, 8=Pack17_31` |
| `15` | `uint8_t` | `flags` | 8-bit feature bitmap (see §5.2) |
| `16..17` | `uint16_t` | `sep_code` | Unused byte replacing `SEP=256` in Mode 5 (`0` otherwise) |
| `18` | `uint8_t` | `flat_bytes` | `sizeof(FlatNode<IdxT>)`: `24` or `32` |
| `19` | `uint8_t` | `node_layout` | Node layout: `0` for a 32-bit index or `1` for a 64-bit index |
| `20..23` | `uint32_t` | `V` | Vocabulary size ($`1 \le V \le 2^{23}-1`$) |
| `24..31` | `double` | `eps` | Unigram smoothing marker. The loader requires `1e-4`; models fitted with a different value require refitting. |
| `32..39` | `uint64_t` | `total_tokens` | Total training tokens $`N`$ |
| `40..47` | `uint64_t` | `n_docs` | Number of training documents $`D`$ |
| `48..55` | `uint64_t` | `n_states` | Total explicit repeated states (hot and cold nodes, including the root) |
| `56..63` | `uint64_t` | `n_pair2` | Number of two-occurrence `Pair2` states |
| `64..71` | `uint64_t` | `corpus_len` | `SEP`-delimited corpus length $`M`$ ($`M - N = D + 1`$ when non-empty) |
| `72..79` | `uint64_t` | `tot_c1` | Unigram continuation total $`\sum_w c^\ast(w)`$ |
| `80..87` | `uint64_t` | `n_inline` | Count of inline single-edge states |
| `88..95` | `double` | `loo_inf_bits` | Compatibility field for the unbounded LOO total. The current writer stores zero; the loader leaves `Session::scores` empty |
| `96..767` | `double[84]` | `discounts[84]` | Calibrated 84 normalized base gate coordinates (672 B; `base_params` returns `g[j] * (1 + j % 3)`) |
| `768..775` | `uint64_t` | `checksum` | File checksum built from `xxHash64` blocks (see §5.4) |
| `776..783` | `uint64_t` | `n_sections` | Number of `SectionEntry` records (`1..256`) |
| `784..791` | `uint64_t` | `reserved64[0]` | Layout tag `kSchemaTag`: `0x4634303880000002 \| (84 << 20) \| (324 << 8)`. The high 32 bits encode `F408`. The checksum covers this field. |
| `792..831` | `uint64_t[5]` | `reserved64[1..5]` | Reserved tail (40 B, zero-filled) |

The loader validates magic `ANYGRAM2`, `version == 1`, `reserved64[0] == kSchemaTag`, and the joint consistency of `idx_bytes`, `flat_bytes`, and `node_layout`. Valid layout triples are `(4, 24, 0)` and `(8, 32, 1)`.

**Migrating from 0.1.3 to 0.2.0.** For an `ANYGRAM1` file from 0.1.3, run the [converter](../tools/convert_v1.py) before calling `load()`. It reads the `SEP`-delimited token stream from block 23, refits the model, and writes an `ANYGRAM2` file.

### 5.2 `flags` 8-bit bitmap

| Bit | Constant | Mask | Meaning |
| ---: | :--- | :--- | :--- |
| `0` | `kFlagHasLooInf` | `0x01` | The current writer clears this bit. If set, the loader only checks that `loo_inf_bits` is finite and nonnegative |
| `1` | `kFlagHasDeg1Inline` | `0x02` | Layout supports inline edges; `n_inline` gives the actual count |
| `2` | `kFlagHasCompactSeq` | `0x04` | Corpus uses 5-mode `CompactSeq` encoding |
| `3` | `kFlagHasFlat24` | `0x08` | 32-bit index uses 24 B `FlatNode<uint32_t>` (cleared on 64-bit indices) |
| `4` | `kFlagHasDocCache` | `0x10` | Contains Group 2 document-prefix cache section (`kSecDocCache`, 324 doubles) |
| `5` | `kFlagHasChecksum` | `0x20` | Header `checksum` is present; required by `load(..., verify=True)` |
| `6` | `kFlagHasColdNodes` | `0x40` | Contains Group 1 cold-node section (`kSecColdNodes`) |
| `7` | Reserved | `0x80` | Must be zero. The loader rejects the file if set. |

### 5.3 Directory entries (`SectionEntry`, 24 B) and section tags

Each `SectionEntry` holds `tag` and `elem_bytes` (two `uint32_t` fields), then `count` and `offset` (two `uint64_t` fields). Offsets start at the beginning of the file. Tags increase strictly. **Entries are packed back to back; only the end of the directory is padded to a multiple of 64 B.**

`tag = opt * 2**31 + grp * 256 + id`. For an unknown tag, the top bit `opt` determines whether the loader can ignore it (1) or must reject the file (0). The table lists 15 possible tags; an individual file contains a subset.

| Group | `opt` | Section tags (`grp, id`) | Element type / width | Count & contents |
| :--- | :---: | :--- | :--- | :--- |
| Group 0 (Base, up to 12) | `0` | `kSecFlatNodes` `(0,0)`, `kSecEdges` `(0,1)` | `FlatNode` (24/32 B), `u8`/`u64` | Hot nodes (`n_hot + 1`), packed/raw edge store |
| | `0` | `kSecOvIdx` `(0,2)`, `kSecOvVal` `(0,3)` | `IdxT` (4/8 B) | Global `OvTable` keys & values (paired when non-empty) |
| | `0` | `kSecPair2` `(0,4)` | `Pair2Store` (8/9/10 B; also 16 B on load) | `n_pair2` two-occurrence position pairs |
| | `0` | `kSecCorpusMain` `(0,5)`, `kSecCorpusAux` `(0,6)` | `u8`/`u16`, `u64`/`u8` | `CompactSeq` primary array & high-bit aux (Mode 3/4) |
| | `0` | `kSecRootTrans` `(0,7)`, `kSecRootCs` `(0,8)`, `kSecRootOcc` `(0,9)`, `kSecDocStarts` `(0,10)` | `IdxT`/`u32`/`IdxT`/`IdxT` | Root transitions (`V+1`), unigram `cstar`/`occ` (`V`), document boundaries (`D+1`) |
| | `0` | `kSecLinkHi` `(0,11)` | `u8` (1 B) | `n_states` high bytes of the encoded suffix links; present iff `n_states > UINT32_MAX` |
| Group 1 (Cold, up to 2) | `0` | `kSecColdNodes` `(1,0)` | `ColdNode12` / `ColdNode16W` (12/16 B) | `n_states - n_hot` cold nodes, when nonempty |
| | `0` | `kSecColdEdgeBase` `(1,1)` | `u64` (8 B) | Required for a 64-bit index with cold nodes; `ceil((n_states - n_hot) / 65536)` entries |
| Group 2 (Cache, 1) | `1` | `kSecDocCache` `(2,0)` | `double` (8 B) | **`324` doubles (`2,592` bytes)**: 313 higher-order prefix-cache gates + 11 decoupled order-1 gates |

**Section presence.** Group 0 includes overflow, corpus high bits, and suffix-link high bits as needed. Group 1 is present only for cold nodes. The sole optional section, `kSecDocCache`, has tag `0x80000200`. Its presence in the directory must match bit 4 of `flags`. It stores only gate parameters. Each query accumulates token counts and suffix statistics from an empty prefix at the start of each document.

### 5.4 Model serialization and validation on load

1. **Write.** In C++, `write_sections_parallel` creates a temporary file alongside the supplied path, sets its length with `ftruncate`, and divides the data into 32 MiB chunks for up to 16 `pwrite` workers. On Linux it schedules writeback in 128 MiB windows. Only after writing and closing succeed does `rename` atomically replace the supplied path. Python’s `save()` calls `ag_save` in a temporary directory under the destination directory, then atomically replaces the final target with `Path.replace()`.
2. **Default load.** `load_model_dispatch` checks magic `ANYGRAM2`, `version == 1`, `reserved64[0] == kSchemaTag`, widths, layout flags, dimensions, and gate bounds. `load_from_mmap` checks section order, boundaries, array lengths, document separators, node edge ranges, inline destinations, and suffix links. For example, each non-root node must satisfy `len(link(v)) < len(v)`, ruling out suffix-link cycles.
3. **`verify=True`.** This additionally requires a matching checksum and checks edge ordering and values in each row, every `Pair2` coordinate, and the range of corpus symbols. `hash_model_parallel` divides everything after the header, including the directory and padding, into 1 MiB blocks. It computes `xxHash64` with the block index, then combines the block digests with the full 832 B header (including `reserved64[0]` = `kSchemaTag`) with `checksum` zeroed. The result goes at header offset 768. Use verification to detect corruption and obtain model files from trusted sources.

### 5.5 File size calculation and verification example

Let $`A(x)=64\lceil x/64\rceil`$. For $`n`$ entries, let section $`i`$ have element width $`w_i`$ and count $`c_i`$. Each section is padded separately, including the last one. An empty section occupies 0 B and can share its offset with the next. Thus

$$
\mathrm{bytes}=832+A(24n)+\sum_{i=1}^{n} A(w_i c_i).
$$

This example reads only the header and directory of a file it creates. Tag `0x80000200` (`kSecDocCache`) has the top bit set, group 2, and ID 0. The final output is therefore 2,592, the byte size of the 324 cache gates.

```python
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from any_gram import AnyGram

def align64(n):
    return (n + 63) // 64 * 64

EXPECTED_SCHEMA_TAG = (0x46343038 << 32) | 0x80000002 | (84 << 20) | (324 << 8)

with TemporaryDirectory() as folder:
    path = Path(folder) / "example.agm"
    with AnyGram().fit([[0, 1, 2], [2, 0]], vocab_size=4) as lm:
        lm.save(path, cache=True)

    with path.open("rb") as f:
        header = f.read(832)
        magic, version = struct.unpack_from("<8sH", header)
        assert magic == b"ANYGRAM2" and version == 1
        vocab, = struct.unpack_from("<I", header, 20)
        tokens, docs = struct.unpack_from("<QQ", header, 32)
        n, = struct.unpack_from("<Q", header, 776)
        schema_tag, = struct.unpack_from("<Q", header, 784)
        assert schema_tag == EXPECTED_SCHEMA_TAG
        directory = f.read(24 * n)

    pos = 832 + align64(24 * n)
    sizes = {}
    for tag, width, count, offset in struct.iter_unpack("<IIQQ", directory):
        assert offset == pos
        sizes[tag] = width * count
        pos += align64(sizes[tag])
    assert pos == path.stat().st_size
    print(vocab, tokens, docs, sizes[0x80000200])  # 4 5 2 2592
```

## 6. Runtime and resource management

### 6.1 Distribution, local compilation, and shared library loading

**Distribution.** Pushing a `v*` tag, publishing a GitHub release, or starting the workflow manually triggers GitHub Actions. It runs `python -m build` to produce one `py3-none-any` wheel and one source distribution (sdist), both containing `any_gram/_core.cpp`. Linux and macOS jobs install the same wheel and run tests outside the source tree. Once tests pass, the workflow publishes both packages to PyPI if the current ref is a `v*` tag.

**First use.** On Linux or macOS, the first call to `AnyGram()` or `AnyGram.load()` looks for a usable shared library. If none is available, the Python binding compiles the C++17 core locally and caches it. After loading the library, `_verified_library()` checks that `ag_num_base_params()` and `ag_num_cache_params()` return 84 and 324, respectively.

1. `_resolve_target` looks for `_core.<plat>.<h12>.so`, named by platform and the first 12 hexadecimal digits of the SHA-256 of `_core.cpp`. It checks the package directory, `$XDG_CACHE_HOME/any-gram` if set, `~/.cache/any-gram`, and `any-gram-<uid>` under the system temporary directory. Only after checking all candidates does it choose the first writable directory for compilation.
2. Set `CXX` to select the compiler. Otherwise the binding looks for `g++` and then `clang++`. Where available, `flock` coordinates concurrent builds. The completed library atomically replaces the target from a temporary directory.

**Parallel compilation.** In `_binding.py`, `_compile_core()` uses the `AG_PART` macro to divide explicit template instantiations in `_core.cpp` into four groups. `ThreadPoolExecutor` runs up to four compiler jobs at once, then the linker combines the four object files into one shared library:

| Translation unit | Explicit instantiations and exported code |
| :--- | :--- |
| `AG_PART=1` | `CompactModel<uint32_t>`, `build_model<uint32_t>`, `BigramDeltaEngine<uint32_t>`, `dispatch_unigram_cache_gains<uint32_t>` |
| `AG_PART=2` | `CompactModel<uint64_t>`, `build_model<uint64_t>`, `BigramDeltaEngine<uint64_t>`, `dispatch_unigram_cache_gains<uint64_t>` |
| `AG_PART=3` | `PerturbTurboEngine<uint32_t>` |
| `AG_PART=4` | `PerturbTurboEngine<uint64_t>`, `Session`, and the `extern "C"` interface |

When `n_cpu == 1`, `ANY_GRAM_SINGLE_TU=1` is set, or `CXX` includes `-c`, `-S`, `-E`, or `-shared`, `_compile_core()` automatically falls back to single-TU compilation.

**C ABI.** `_core.cpp` exports `extern "C"` functions with `AG_API` visibility and compiles other symbols with `-fvisibility=hidden`.

- **Python bindings.** `ag_new` and `ag_load` create handles; `ag_free` releases them. `ag_bits`, `ag_next_probs`, `ag_generate`, and `ag_delta_bits` take a Boolean `use_cache` argument to select the document-prefix cache. For `ag_save`, `save_cache` values `-1`, `0`, and `1` correspond to Python’s `None`, `False`, and `True`. Functions wrapped by `checked()` catch `std::exception` and return a thread-local error string that Python’s `errcheck` converts to `ValueError`.
- **Native BytePiece trainer.** The trainer obtains the library through `get_lib()`, fits with `ag_fit_trainer`, and releases the handle with `ag_free`. BytePiece 1.0.1 calls `ag_score_loo` to evaluate candidate vocabularies during growth and `ag_score_delete_words` to obtain split gains and occurrence counts during pruning. Both use the base model. Their extended counterparts, `ag_score_ex` and `ag_score_delete_words_ex`, take an additional argument: `options=0` (base) or `options=1` (base plus document-prefix cache). Split rules borrow the trainer’s arrays. Counts come from the root frequency table. The pruning gain is the cost before replacement minus the cost after it: `left + right = -delta_bits`.

### 6.2 Memory sharing and concurrency control

- **Input and model.** Contiguous `uint32` and nonnegative `int32` arrays can reuse their buffers. Lists, strided arrays, or type conversions may require additional storage. `MappedVec` owns arrays during training and refers directly to mapped sections on load. `BigAlloc` uses anonymous `mmap` for allocations of at least 1 MiB, and tree building and repacking release consumed pages incrementally. On Linux glibc, `AgMallocTuner` caps malloc arenas and tightens mmap/trim thresholds, and `ag_trim_heap()` (`malloc_trim(0)`) returns free heap pages after releasing `transient_rep` and completing finite-order perturbation batches.
- **One process.** An `RLock` serializes native calls on the same Python instance. Each call can use a thread pool internally. Exiting a `with` block or calling `free()` releases the handle and its mappings. `weakref.finalize` provides cleanup on garbage collection.
- **Multiple processes.** Have each worker `load()` the same file so the OS can share read-only file pages. Derived arrays and query workspaces still take space per process. The `pthread_atfork` child callback registered by `PoolHolder` clears the thread pool pointer and `in_pool` flag, allowing a fresh pool on demand. Let active model calls finish before forking.

## 7. Measured memory use and file sizes

In [Benchmarks](benchmarks_en.md), `96M`, `300M`, and `900M` denote approximate source text sizes in bytes. The three word-level models share a vocabulary of **29,814** tokens. All use 32-bit indices and Mode 2 corpus encoding, with 2 B per symbol including `SEP`.

### 7.1 Core arrays and base model files

The `.agm` header gives the corpus and state counts. The hot-node count `H` excludes the sentinel at the end of the hot-node section. The edge array ends with 2 B for unaligned reads, so subtract 2 from its byte length and divide by 6 to get the edge count `E`. Inline edges are part of the nodes. Root transitions occupy a separate array.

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

![Core array shares, base file size calculation, and section alignment for the 900M model](assets/storage_memory_layout_en.svg)

For `900M`, the edge array accounts for **44.1%** of the core arrays: `6 × 212,659,991 + 2 = 1,275,959,948` B. The loader reconstructs the two `double[V]` probability arrays `p_emp` and `p1` from unigram counts, saving `16V = 477,024` B on disk. The base file includes an 832 B fixed header and a directory occupying 256 B after alignment. The 9 data sections contain a total of 350 B of padding. Its size is `2,892,607,810 − 477,024 + 832 + 256 + 350 = 2,892,132,224` B.

### 7.2 Storage cost of the document-prefix cache

Let $`n`$ be the number of sections in the base file. By the [alignment rules in §5.5](#55-file-size-calculation-and-verification-example), `save(path, cache=True)` adds one directory entry and one cache section to the output of `save(path, cache=False)`. The increase is $`A(24(n+1))-A(24n)+A(2592)`$ bytes.

For each model the directory grows from 9 entries (216 B) to 10 (240 B). Both lengths align to 256 B, so the first section still starts at offset 1,088. `kSecDocCache` stores 324 doubles (2,592 B) followed by 32 B of padding. Each file therefore grows by **2,624 B**. The table gives measured file sizes. The last column divides the file size with cache by the training token count `N`.

| Corpus | Base file (B) | File with cache (B) | Increase (B) | Bytes/token with cache |
| :--- | ---: | ---: | ---: | ---: |
| `96M` | 312,918,912 | 312,921,536 | 2,624 | 10.0557 |
| `300M` | 940,483,776 | 940,486,400 | 2,624 | 9.8942 |
| `900M` | 2,892,132,224 | 2,892,134,848 | 2,624 | 9.9828 |

### 7.3 Position index and process memory

During fitting, the [position-to-state table and two-occurrence bitmap in §2.4](#24-corpus-encoding-and-the-position-index) take additional memory. Let $`Q=8\lceil M/64\rceil`$ be the size of one bitmap in bytes. The explicit node counts place the three models in different encoding ranges. The last three columns give the estimated position index size, the process high-water mark at the end of fitting, and resident memory after releasing the input arrays, all in MiB.

| Corpus | Position index (bytes) | Estimated index size | Peak fit `VmHWM` | Steady-state `VmRSS` |
| :--- | :--- | ---: | ---: | ---: |
| `96M` | `3M + Q` | 92.88 | 735.05 | 441.39 |
| `300M` | `3M + 2Q` | 295.15 | 2,134.33 | 975.47 |
| `900M` | `4M + Q` | 1,141.43 | 6,536.26 | 2,806.91 |

The `96M` position index fits within the 256 MiB budget and can remain resident after `fit()`. For `300M` and `900M`, estimates exceed 256 MiB but stay within 2,048 MiB, so `fit()` releases `transient_rep` after one-pass calibration. The position index is omitted from `.agm` files. Peak fitting memory also includes input and temporary workspaces. After loading, resident memory depends on the file pages accessed and query workspaces allocated.
