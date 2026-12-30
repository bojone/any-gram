[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](implementation.md)

# Implementation and storage format

The Python interface calls the C++17 core through a C ABI. Each model handle refers to a `Session` that manages the training corpus, suffix index and gates. `fit()` builds the index and calibrates the model. After `replace()` edits the corpus, `PendingWords` holds the updated tokens and document lengths. The next operation that needs an index rebuilds it from the current corpus and recalibrates the model.

[Algorithm](algorithm_en.md) derives the hierarchical gated model and one-pass stationary calibration. [Replacement perturbation](perturbation_en.md) describes batch rule evaluation. [Section 5](#5-model-file-format) specifies the `.agm` header, section directory and validation rules.

**Upgrading from 0.1.3.** Version 0.2.0 stores the corpus, index, and calibrated gates together in `ANYGRAM2`. For an existing `ANYGRAM1` file, use the [converter](../tools/convert_v1.py) to recover the training corpus and refit the model ([§5.1](#51-fixed-header-modelheader-128-b)). The lifecycle below distinguishes model data from workspace used only during a call.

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

1. **Fit and query.** `fit()` builds the compact suffix index and runs one-pass stationary calibration over the corpus from the built-in initial values. The resulting `FittedState` supports every query order. In the example, `cache=True` lets the scorer use the observed prefix of the current document.
2. **Edit the corpus.** The first replacement merges two occurrences of `0, 1` into `3`. `Session::apply` stages the rewritten stream and document lengths in `PendingWords`, releases the old index, and clears cached training scores. The next call splits `3` on that staged stream. Introducing IDs `4, 5` grows the vocabulary to 6. Equal-length edits on the staged stream run in place. Length-changing edits allocate output on the first match and copy untouched spans in bulk. A miss returns 0; identical sides only count non-overlapping matches.
3. **Rebuild and save.** In the example, `save(path)` is the first call that needs the new index. `Session::fitted()` rebuilds it once for both edits and recalibrates all 408 gates from the same prior. The writer then stores the corpus, index and gates in one `.agm` file.
4. **Load.** `load()` maps large arrays read-only via `mmap` and closes the file descriptor immediately. It checks the layout, reads and validates all 408 gates, and rebuilds derived tables to restore `FittedState`. Base and prefix-cache queries use the saved parameters directly.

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
| `[4b]` | `namespace gated`: 408-gate layout, `kSchemaTag`, 16-bit initialization table `kInitU16`, `eval_token`, `eval_ord1_cache`, and the projected fixed-point step `update` |
| `[5]` | `ModelBase` and `CompactModel<IdxT>`: `[5.1]` compact layout, `[5.2]` root-1 edge ranges, quantile buckets, and reverse bitmap, `[5.3]` node and edge accessors, `[5.4]` `ExclTable`/`Cursor`, `[5.5]` LOO batch walks and `raw_buckets`, `[5.6]` scoring helpers, `[5.7]` sampling and prefix cursors, `[5.8]` gate calibration and scoring, `[5.9]` prediction and generation, `[5.10]` corpus rewriting, persistence, and hot/cold repacking, `[5.11]` `build_model` |
| `[6]` | Batched perturbations: `[6.1]` `Unigram`, row and edge accumulators, and `FastWriteCache`; `[6.2]` through `[6.7]` `StateRef`, `CandidateIndex`, `GenIndex`, backoff bridges, and global settlement in `PerturbTurboBase<IdxT>`; `[6.8]` per-token scoring and reverse accumulation in `PerturbTurboEngine<IdxT>`; `[6.9]` unified scan (`scan_corpus_impl`), `BigramDeltaEngine`, `dispatch_unigram_cache_gains`, and `AG_PART` instantiation groups |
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

Non-root explicit nodes represent strings with at least three occurrences. The perturbation engine calls them `Node3`. An edge lookup returns `0` for a miss; traversal starts at the root explicitly. A temporary `StateRef` uses two `IdxT` values (8 or 16 B total). For a pair, both are end positions. The three largest values of the second field encode an empty reference, an explicit node, or a leaf, outside the range of valid positions.

**Compact `Pair2Store`.** A new model chooses one packed width for the entire table from the corpus length $`M`$. Each end position lies in $`[0, M)`$:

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

`EdgeStore` sorts each row by token ID. `find_impl` narrows the search interval using the midpoint and a probe on either side, then checks the candidate label. A row of degree $`d`$ takes $`O(\log(d+1))`$ comparisons. A single edge can live in the node itself if its label differs from `SEP` and the edge and counts fit. A 32-bit node has 6 B for an inline edge, supporting 5- and 6-byte layouts.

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

**Position tables for LOO scans.** `CompactModel::Positions` groups two in-memory tables. `PackedRep` maps each end position to a representative node. `P2BitSet` marks positions where the scanner needs to reconstruct a pair. The `cache=True` option separately controls the document-prefix cache.

Once `count_suffix_states` has computed the explicit node count $`S`$, `PackedRep::est_bytes(M, S)` gives the budget estimate. The table compares this estimate with the actual array sizes, including the pair bitmap $`Q`$ and excluding allocator overhead. Every layout stores the low 16 bits in a separate `lo16` array.

| Index and node count | Budget estimate | Array bytes | ID bits above `lo16` |
| :--- | ---: | ---: | :--- |
| 32-bit, $`S \le 2^{24}`$ | $`3M+Q`$ | $`3M+Q`$ | 8 bits in `hi8` |
| 32-bit, $`2^{24} \lt S \le 2^{25}`$ | $`3M+2Q`$ | $`3M+2Q`$ | `hi8` plus a `hi1` bitmap |
| 32-bit, $`S \gt 2^{25}`$ | $`4M+Q`$ | $`4M+Q`$ | 16 bits in `hi` |
| 64-bit | $`8M+Q`$ | $`6M+Q`$ | 32 bits in `hi`, giving 48 bits for IDs of up to 40 bits |

A full build creates the tables only if `M <= UINT32_MAX` and the budget estimate is at most 2,048 MiB. Lightweight builds and model files omit both tables. The scanner can reconstruct matches in batches when needed.

- At or below 256 MiB, ordinary `fit()` keeps the tables after calibration. Above 256 MiB, `fit_joint` releases the transient tables after calibration. The native `ag_fit_trainer` entry point keeps any transient tables it built for subsequent pruning.
- Sparse LOO perturbation borrows the tables. Dense LOO perturbation takes ownership. Once a document's representative nodes have been read, the scanner reuses its `lo16` slice for low-frequency edge weights ([§4.4](#44-accumulator-addressing-and-precision)). Later calls can reconstruct matches in batches.

## 3. Index construction and one-pass stationary calibration

### 3.1 Low-peak build pipeline

`build_model` in `[5.11]` constructs the index in four stages. Each stage reuses arrays from earlier stages where possible and releases them after their last use.

1. **Packed suffix sorting (`SaElemT` / `PackedPos<5>`).** Reverse the delimited stream so common suffixes become common prefixes. `parallel_sa_lcp_bwt` sorts this reversed stream into `sa`, `lcp`, and `bwt`. On 64-bit indices, suffix-array elements use 5-byte `PackedPos<5>` (`SaElemT<uint64_t>`, covering lengths $`\lt 2^{40}`$), saving 37.5% relative to 8-byte `uint64_t`.
2. **Two-pass tree construction.** Both passes use the monotone stack in `scan_suffix_states<CountOnly>`. First, `count_suffix_states` counts states in parallel by first-symbol bucket, computes the offsets `chunk_base` and records `max_depth`. Then `fill_suffix_tree` writes `st_link` and state attributes into preallocated arrays and reuses the `lcp` buffer for `leaf_parent`.

   The temporary `CompactArr` buffers store overflows in a sorted `OvTable`. The primary arrays for `st_len` and `st_occ` use `uint16_t`. For `st_cstar` the primary array uses `uint8_t` when `V <= 512` and `uint16_t` otherwise.

3. **Heavy-light decomposition.** When `max_depth > 512`, `build_hld` builds chains for lowest common ancestor queries. It counts children in `hld_top` and computes subtree sizes and heavy children bottom up in `sz` and `heavy`. It then frees `sz` and writes the chain heads back into `hld_top`.

4. **Recover forward transitions and repack.** `build_weiner_links` groups end positions by successor. One or two positions give a leaf or a pair; for three or more, a lowest common ancestor query identifies the explicit destination. The temporary `EdgeHeadT<IdxT>` array stores outgoing edge write cursors in 4 B for a 32-bit index or a 6 B `PackedPos<6>` for a 64-bit index. `kInlineBit` occupies bit 31 or 40, respectively, counting from zero. The lower bits encode an offset in the edge table or temporary inline array.

   With `PackedRep`, set $`p=M-1-\mathrm{sa}[r]`$ and store `leaf_parent[r]` in `rep_at_pos[p]`. Prepending a symbol in the reversed stream advances the original position from $`p`$ to $`p+1`$. The builder can release `leaf_parent` and look up parents by position when writing edges. Without the position table it uses suffix ranks.

   `repack_hot_nodes` separates hot and cold nodes and remaps all references. When the explicit node count satisfies $`S\le 2^{32}-1`$, the permutation table uses four-byte `perm32` entries even with a 64-bit corpus index. The builder releases consumed source pages in batches with `madvise(MADV_DONTNEED)`.

### 3.2 One-pass stationary calibration

Once the index is ready, `fit()` accumulates attributions in the leave-one-document-out pass in `[5.8]`. `gated::update` in `[4b]` then updates all coordinates in one step.

**Parameter layout.** The array `cfg_.p` stores all 408 gate coordinates in the open interval $`(0, 1)`$. Storage groups them into **84 base gates and 324 cache gates**. Calibration groups them by objective: the first 397 belong to the cached unbounded-order model, and the last 11 to the independent unigram cache.

| Slice | Offsets | Count | Role and binning |
| :--- | ---: | ---: | :--- |
| Base discount gates | `0..83` | `84` | 7 order bins × 4 row-total bins × 3 successor-count bins. `base_params` recovers absolute discounts as `x * (1 + j % 3)` |
| Higher-order cache gates | `84..396` | `313` | `24` unigram mix gates $`\pi_0`$ (4 $`b_{\mathrm{ref}}`$ bins $`\times`$ 6 `u0` bins) + `5` unigram excess gates $`\phi_0`$ + `280` suffix cache gates $`\pi_{\mathrm{suf}}`$ (5 octave depth bands $`\times`$ 7 $`b_{\mathrm{ref}}`$ bins $`\times`$ 8 `(Z, U)` bins) + `4` recency gates $`\psi_{\mathrm{rec}}`$ |
| Decoupled order-1 cache gates | `397..407` | `11` | Dedicated to `order=1, cache=True`: `6` $`\pi_0^{(1)}`$ (`u0` bins `0..5`) + `5` $`\phi_0^{(1)}`$ (`u0` bins `1..5`), decoupled from higher orders |

The built-in table `kInitU16` stores 408 unsigned 16-bit integers (816 bytes). `default_param(j)` decodes each entry as `clip_coord(j, (kInitU16[j] + 0.5) / 65536)`. The result is both the initial value for attribution and the mode `center[j]` of the centered Beta prior. See [Tools](../tools/README_en.md#reproducing-the-built-in-table) for training and reproducing the table.

**Single full-corpus LOO pass.** `em_tree_loo_estep` sorts documents containing at least two tokens by `(length desc, doc_id asc)` and traverses them once in parallel. For document $`d`$, the base counts exclude all of $`d`$, while the cache sees only its prefix before the current token. The first token initializes the cache. From the second token onward, the two sets of attributions use different starting distributions in the same fold: continuation counts for unbounded order and token frequencies for order 1.

1. **Per-token attribution.** `walk_loo_rep_step` gathers LOO suffix-chain statistics while `doc_cache::State` advances the prefix trie. `gated::eval_token<true>` accumulates `A[j], B[j]` in reverse for the 397 joint unbounded-order gates. `gated::eval_ord1_cache<true>` accumulates attributions for the 11 independent unigram-cache gates in the same scan. Binary gates cancel the probability mass common to both branches and credit `A` or `B` according to the sign of the difference.
2. **Full implicit spans.** A uniform tail sharing gate $`x_8`$ at orders $`\ge 8`$ uses its actual length $`n`$ in $`x_8^n`$. `k_tail_table = 64` limits only precomputation in `tail_pow` and `geom_minus_nxn`. Longer spans use `pow` for the power and `expm1` and `log1p` in `Cfg::accum_tail` for the geometric sums. Reference backoff mass, prediction plans, and shifted perturbation layers also use the full span.
3. **Tiny probabilities.** When the current probability is below $`2^{-900}`$ during the reverse pass, `eval_token<true>` uses $`\log(gp)=\log g+\log p`$ to peel off pure backoff misses. Each cache miss contributes 1 to `B`, an explicit row splits the credit in proportion to each bucket’s discount mass, and a shared tail gate contributes $`n`$ for $`n`$ layers. The reciprocal is taken only once the probability is in a safe range, preserving attribution even if the forward result underflowed to zero.

**Suffix-chain workspace.** Calibration and scoring record base layers in `LayerBuf`, while perturbation records affine transformations and attribution frames in `CaptureBuf`. Both use `gated::ScratchList` for sequences of unknown length. Short chains fit in a stack array. The first overflow copies the records to the heap, where capacity doubles as needed. Each worker resets only the length between positions and reuses the allocated space.

**One projected fixed-point step.** Thread-local `gated::Acc` buffers are reduced in `long double`. In a single loop over all 408 coordinates, `gated::update` incorporates a centered Beta prior and projects each result onto its allowed interval:

$$
p_j^{\mathrm{new}} = \mathrm{clip}_j\left(\frac{B_j + \kappa c_j}{A_j + B_j + \kappa}\right), \qquad \kappa = 2.
$$

Buckets with no attribution retain the prior center $`c_j`$. Every `fit()` and post-`replace()` rebuild starts at $`c`$ and takes just this step (`kCalibSteps = 1`). Attributions are evaluated before the update. Updating all gates together guarantees neither monotonic improvement of the joint objective nor a stationary point at the new parameters. Floating-point reduction order can affect the last digits.

**Document-prefix cache.** `State::longest` stores the current longest match in the document. Before inserting a token, `walk_and_update_trie` reads its successor counts and applies the [longest-match recurrence](algorithm_en.md#61-hierarchical-gated-cache-structure-324-parameters) to obtain the next depth, capped at $`n-1`$ for finite order $`n`$. Each compressed edge of `PatriciaTrie` requires a lookup of its first token. The match ends at the smaller of the edge depth and `longest`. Per-worker buffers grow with the number of segments and gating steps and are reused. Long copied passages can skip entire compressed edges. A short-period string with explicit nodes at every depth can still take quadratic time over the document.

A node uses `token_or_row` differently as its follower set grows. With one follower it stores the token ID. With 2–15 it holds a 32-bit presence mask: use the low five bits of the ID to rule out definite misses, then check the full ID in the short list. At 16 distinct followers (`kIndexAt`), it stores a stable row ID and indexes followers in the `edge` hash table. The high bit of the key distinguishes followers from trie edges.

The LOO workspace also reuses storage across phases. `ExclTable` expands only states touched by the document. After propagating deductions along suffix links, `ExclNode` reuses the slots for the global count and pending child count to store the local ID of the nearest surviving node and the parent depth. For $`V\le 262144`$, `DocCounts` uses direct addressing and clears only the entries touched by the document. Larger vocabularies use a hash table.

`prepare_em_tree_query` sizes the workspace from the longest context reachable in the query. If every target is at the beginning of a document, the prefix is empty and the scorer uses the unigram frequency distribution directly. For finite order $`n \ge 2`$, it initializes `top_counts` only if a context can reach length $`n-1`$. `raw_buckets` uses these slots to cache bucket counts for the raw top layer. For `gen()`, the context bound is the prefix length plus `max_tokens - 1`.

## 4. Queries and batched perturbation

### 4.1 Single-token scoring and full-vocabulary prediction

`bits()` knows the target at each position and needs only its probability. `ntp()` returns all $`V`$ probabilities and can precompute the backoff and cache weights shared by all candidates.

**Suffix length and choice of counts.** `Cursor` tracks both the matching state and the actual match length. A compressed state can represent several lengths, and a document boundary limits the usable suffix. Let $`\ell`$ be the longest match before the target:

- At finite order $`n\ge 2`$, `Cursor::trim` limits the suffix to $`n-1`$ tokens. Only when $`\ell\ge n-1`$ does the top layer at depth $`n-1`$ use raw occurrences. Shorter layers use continuation counts. If $`\ell\lt n-1`$, even the longest match uses continuation counts.
- At unbounded order (`order='inf'`, encoded as `0` in the C ABI), the cursor keeps the full matching suffix. All nonempty contexts use continuation distributions. A product of backoff factors combines uniform spans between explicit rows. Document starts and order-1 queries use the empirical frequency base.

For example, suppose the first three tokens match as a group when predicting token four. At depth 3, `order=4` uses raw counts, whereas both `order=5` and `order='inf'` use continuation counts at this position.

At the top layer of a finite-order query, `raw_buckets` reads the raw count bucket from each destination ID: a leaf occurs once, a position pair twice, and any other non-root explicit node at least three times, skipping the separator. For rows with at least 16 successors, the slot index is the first edge offset divided by 16, rounded down. These rows are disjoint, so their starts are at least 16 edges apart and the indices are unique. For an edge array of length $`E`$, `ZeroBuf` reserves $`\lfloor E/16\rfloor`$ zero-initialized slots. Each 8-byte slot holds two bucket counts; subtracting both from the degree gives the third. All finite orders share these integers; concurrent first visits atomically write the same pair of counts.

1. `em_tree_next_probs` validates the prefix and calls `prepare_em_tree_query`. At finite order $`n \ge 2`$, the base cursor advances over just the last $`n-1`$ tokens, while the prefix cache reads the whole document prefix.
2. `build_em_base_plan` walks the backoff chain, collecting layer weights, pair and leaf contributions, unigram base mass, and reference backoff mass $`b_{\mathrm{ref}}`$. When `cache=True`, `prepare_em_cache_plan` computes serial cache gate weights along `PatriciaTrie`.
3. `em_tree_predict_next_probs` writes the dense unigram base and overlays sparse successors via `apply_em_base_plan`, then mixes in sparse prefix-cache weights via `apply_em_cache_sparse`. Output writing alone takes $`O(V)`$ stores, plus prefix traversal, chain walking, and edge scanning. If the probability lower bound in a higher-order prediction may fall below the smallest normal `double`, `expand_em_plans` repeats the expansion in log space using `LogMass`. `ntp()` exponentiates the result and floors it at the smallest positive subnormal `double`.

`em_tree_generate` (`gen()`) reuses the cursor, history, and probability buffer within one native call. Greedy unigram generation without caching finds the maximum only once because the distribution is constant. Other cases compute the full distribution at each step. With `temperature=0` it selects the maximum probability, breaking ties by smallest ID. Positive temperatures sample proportionally to $`p^{1/T}`$, rescaling by the maximum first when $`T \neq 1`$ on the ordinary path. The log-space path uses weights $`\exp((\log p_i-\max_j\log p_j)/T)`$ directly, preserving differences between extremely small probabilities at high temperatures. On reaching `eos_token`, the returned sequence includes that token.

### 4.2 Shared computation in batch perturbation evaluation

`delta_bits()` packs both sides of each rule in input order into a contiguous token array with offsets. For example, `[([3], [1, 2]), ([4], [2, 1])]` gives `ids = [3, 1, 2, 4, 2, 1]` and `offsets = [0, 1, 3, 4, 6]`. The C++ `Rule` borrows these spans for the call. `Batch` deduplicates rules and records the output slots.

Each rule starts from the same original corpus. An identity rule or one with no matches gives zero. For every other rule, matches are selected left to right within each document, without overlap. Output tokens are never matched again in that edit. `delta_bits` returns the edited cost minus the original cost, in input order.

With `exact=False`, `Session::delta_bits` dispatches by order, `loo`, `cache`, and rule shape. See the [dispatch table](perturbation_en.md#14-evaluation-paths-for-rule-batches) for the full conditions.

1. **Unbounded-order batches (`PerturbTurboEngine<IdxT>`).** At `order='inf'`, either `loo >= 0` or `cache=True` enables fixed-gate estimation. Eligibility is checked for the entire batch: a nonempty corpus, at least four symbols including separators, 1–256 tokens on each side of every active rule, and valid ID and count ranges in `can_run_turbo`. Each token frequency must be below $`2^{30}`$ on a 32-bit index or $`2^{31}`$ on a 64-bit index.
2. **Shared bigram counts (`BigramDeltaEngine<IdxT>`).** At `order=2` with stream length $`M \le 2^{25}`$ including separators, in-vocabulary rules share the original unigram and bigram counts and skip suffix-array construction. Counting the separator as the predecessor of each document’s first token makes the sum of distinct predecessor counts, `tot_c1`, exactly the number of distinct bigrams. The engine uses this number to size the count table. For each rule, it rewrites only matching documents and accumulates count changes. It then rescores **all nonempty documents** with the updated counts and original gates. In LOO mode it subtracts each document’s counts before scoring that document and restores them afterward. Once the rule has been scored, it restores the original corpus counts.
3. **Lightweight finite-order index.** In-vocabulary rules at `order >= 3` and in-vocabulary bigram rules above the shared-table length limit use a lightweight index. For each rule, the engine rewrites the corpus, builds this index, and scores the result with the original gates.
4. **Independent 11-gate unigram-cache path (`dispatch_unigram_cache_gains`).** At `order=1, cache=True`, this path requires a nonempty corpus and every active rule to replace one token with 2–256 in-vocabulary tokens, possibly including the source token. It fixes the 11 unigram-cache gates and uses a moment approximation for the delta. In LOO mode it applies fold-specific corrections to documents with matches and to unmatched documents containing at least $`1/32`$ of all tokens. Shorter unmatched documents use the global denominator. This fraction selects folds for correction; it does not bound the delta error. At `order == 1, cache=False`, both `exact=False` and `exact=True` use the exact count formulas `Unigram::dispatch_loo` and `Unigram::gain_no_loo`.

Except for the uncached unigram count formula, `exact=True` and rules without an applicable fast path require individual refits. Each refit edits a copy of the corpus, rebuilds the index and recalibrates the gates from the built-in initial values.

The thread pool parallelizes one level at a time. With few rules and large rebuilds, it processes the rules sequentially and devotes the entire pool to each rebuild. Otherwise, different threads process different rules.

### 4.3 Unbounded order: one scan for many rules

Let $`p,q`$ be the lengths of the two sides of a rule $`A\to B`$. `prepare_candidates` distinguishes two kinds of rules that can share a batch.

- **Ordinary splits.** For $`p=1`$ and $`q\ge 2`$, if the target uses only existing IDs and omits the source token, `CandidateIndex` links candidates by source token. The prefix, suffix, adjacent-pair, and first-step bridge tables are sized by the total target length of these rules. Rules with the same source and first piece share an index of predecessor overlaps. For $`r`$ distinct keys, the hash table allows $`O(\log(r+1))`$ probes. Keys that exhaust this budget or whose counts do not fit in a slot go into a sorted overflow array. Binary search there keeps the worst-case lookup cost logarithmic.
- **General replacements.** `GenIndex` handles merges, equal-length edits, multi-token rewrites, and splits that introduce IDs or retain the source token. It looks up a one-token source by ID. For a longer source it looks up the first two tokens and checks the remainder. For example, `a b a → x` selects only the first match in `a b a b a`. Rules with the same source and boundary handling share match boundaries and some statistics. Each target receives its own score.

`scan_corpus_impl` scores each original document in order. All candidates see the same original history; a local replay affects only its own score. The pseudocode omits scheduling and empty-row checks:

```text
Prepare candidate indices, bridge statistics, and accumulators
For each nonempty document in parallel:
    Exclude the document for LOO; reset its prefix cache
    For each original position i:
        Score the token and record the backoff chain; read the cache path before updating
        Accumulate sensitivities to the base distribution, rows, and edges in reverse
        Rescore matched blocks and right windows; record pending changes per rule
        If another prediction follows, update the prefix cache with the original token
Reduce worker contributions
For each candidate, merge count changes, settle costs outside the windows, and rescore if needed
```

**Windows and suffix chains.** `del_score_split` scores a split piece by piece. Interior layers depend only on the rule and the current fold. `SplitMemo` can replay them on repeated matches in the document, recomputing them if they exceed its document-length budget. The 16 entries of `CurStepCache` limit only how much of the left path can be reused. Local replay to the right covers at most six original positions, or eight with caching. At each position the original suffix chain can still reach the document start. For a general replacement, the base model handles the full target separately and considers proper suffixes up to length $`\min(q-1,32)`$. Fixed rule buffers, local windows, and model order bound different quantities.

**Backoff bridges and settlement.** `EdgeAccel` uses the cumulative continuation counts in `root_cs` to define quantile buckets for one-token contexts. These buckets and predecessor bitmaps narrow the search range. `FirstBridge` stores statistics of followers shared by the target suffix and source token. `BridgeBank` shares full-corpus intersections, and `BridgeMemo` reuses fold corrections within a worker. General replacements aggregate triples and quadruples inside blocks and across boundaries, with one vote per distinct predecessor. New IDs also change the smoothing mass through the new vocabulary size.

`finalize_gains` sorts each rule's events by context and successor. A unit increment or decrement usually fits in the event itself. Transfers and changes that need more fields refer to an `EdgeMod` in a separate array. The engine combines all changes to the same edge before updating the row total and discount buckets. If an ordinary split yields a nonfinite estimate or `RowReach` detects possible overlap in row or bin-change contributions, `Session::delta_bits` rewrites the corpus and rescores it in full with the original gates. The figure shows the four sources of split events and the three settlement steps. See [Perturbation §4.4](perturbation_en.md#44-global-estimates-outside-the-local-window) for the derivation.

![A local scan emits four types of contributions for three stages of aggregation by shared statistic](assets/perturbation_emit_settle_en.svg)

### 4.4 Accumulator addressing and precision

Let $`K`$ count the distinct active rules. The engine uses sparse storage only when `n_states >= 4096` and $`24K \lt V`$. It first identifies the rows and edges needed by the candidates. Active rows and edges to explicit nodes use double-precision slots. Leaf and pair edges get 16-bit weight slots on demand. Other batches use dense storage.

**Dense rows and edges to explicit nodes.** A node ID addresses its row. `RankBits` sets bit $`e`$ for each non-`SEP` edge to a `Node3` destination at physical edge offset $`e`$. The number of set bits before that offset, `rank(e)`, is its compact slot index. The row itself handles inline edges. `RowGradF` and `EdgeSlot12` take 28 B and 12 B, respectively. Tagged slots redirect updates to `RowGradD` (56 B) or `EdgeSlotD` (24 B). Rows and edges use separate frequency cutoffs, based on the row frequency and destination frequency respectively. Depth-one rows always use double precision. Settlement reads the type and document ownership from the slot.

`FastWriteCache` combines row and explicit-edge updates in double precision within each worker, then writes them in batches. Even a single worker groups updates to reduce the loss of small contributions in a long sequence of single-precision additions. With multiple writers, the slot index selects a striped lock.

**Dense low-frequency edges.** Let $`h`$ be the longest context of an explicit row, $`k`$ its length, and $`p`$ the position of the target token $`y`$ in the delimited stream. A leaf or pair destination implies full-corpus counts $`C(h)\ge 3`$ and $`C(hy)\lt 3`$. Fix the start $`s=p-k`$. As the string extends to the right, its occurrence count can only decrease or stay constant. It can cross this threshold at most once. Thus two low-frequency edge occurrences cannot share a start, even for the two occurrences of one pair edge.

`AdjointWriter` stores each weight as BF16 at `alpha_by_start[s]`. Settlement recovers the end position from a leaf ID or `Pair2` and subtracts the row depth. Layers inactive in the fold and unscorable contexts containing `SEP` leave their slots at zero. On wide indices, depths beyond the scorable document length also yield zero.

The array takes $`2M`$ bytes. If the dense LOO scan has taken ownership of `PackedRep`, it first clears the separator positions. After building the exclusion table for a document, the worker clears that document's `lo16` slice and writes weights in place. Every write starts inside the current document, so workers use disjoint slices. Without a reusable position table, the engine allocates a separate zero-initialized array.

## 5. Model file format

`save(path)` writes the training corpus, suffix index and all 408 calibrated gates. **The file contains the token stream and boundaries needed to recover the training documents.** Apply the same sharing policy as for the training data.

In order, a file contains **a 128-byte fixed header, a section directory, and data sections**. The implementation writes native structures and arrays. The offsets and Python example below assume a standard little-endian layout; reader and writer require compatible byte order and structure layouts.

### 5.1 Fixed header: `ModelHeader` (128 B)

| Byte offset | Type | Field | Description |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `magic` | Fixed magic `ANYGRAM2` |
| `8..9` | `uint16_t` | `version` | Format version, fixed to `2` |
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
| `80..87` | `uint64_t` | `reserved_inline` | Reserved; writers store `0`. Readers ignore the value. The checksum covers these 8 bytes |
| `88..95` | `uint64_t` | `checksum` | File checksum built from `xxHash64` blocks (see §5.4) |
| `96..103` | `uint64_t` | `n_sections` | Number of `SectionEntry` records (`1..256`) |
| `104..111` | `uint64_t` | `schema_tag` | Layout tag `kSchemaTag`: `0x4634303800000000 \| (84 << 16) \| 324`. The high 32 bits encode `F408`. The checksum covers this field. |
| `112..127` | `uint64_t[2]` | `reserved64` | Reserved tail (16 B, must be zero) |

The loader validates magic `ANYGRAM2`, `version == 2`, `schema_tag == kSchemaTag`, and the joint consistency of `idx_bytes`, `flat_bytes`, and `node_layout`. Valid layout triples are `(4, 24, 0)` and `(8, 32, 1)`.

**Migrating from 0.1.3 to 0.2.0.** For an `ANYGRAM1` file from 0.1.3, run the [converter](../tools/convert_v1.py) before calling `load()`. It reads the `SEP`-delimited token stream from block 23, refits the model, and writes an `ANYGRAM2` file.

### 5.2 `flags` 8-bit bitmap

| Bit | Constant | Mask | Meaning |
| ---: | :--- | :--- | :--- |
| `0` | `kFlagHasFlat24` | `0x01` | 32-bit index uses 24 B `FlatNode<uint32_t>` (cleared on 64-bit indices) |
| `1` | `kFlagHasChecksum` | `0x02` | Header `checksum` is present; required by `load(..., verify=True)` |
| `2` | `kFlagHasColdNodes` | `0x04` | Contains Group 1 cold-node section (`kSecColdNodes`) |
| `3..7` | Reserved | `0xF8` | Must be zero. The loader rejects the file if set. |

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
| Group 2 (Parameters, 1) | `0` | `kSecParameters` `(2,0)` | `double` (8 B) | **408 gates (3,264 B)**: 84 normalized base gates + 313 higher-order prefix-cache gates + 11 independent unigram-cache gates |

**Section presence.** Group 0 includes overflow, corpus high bits and suffix-link high bits as needed. Group 1 is present only for cold nodes. Group 2 must contain exactly one `kSecParameters` (`0x200`), storing `cfg_.p` in order. The first 84 entries follow row-major `(7, 4, 3)` order. `base_params` multiplies entry `j` by `1 + j % 3` to recover the absolute discount. `cache_params` returns a copy of the last 324 entries. Each query accumulates document statistics from an empty prefix.

### 5.4 Model serialization and validation on load

Python’s `save()` and `load()` encode the path with `os.fsencode` and raise `ValueError` if it contains a null byte. `save()` then creates any missing parent directories and passes the destination path directly to `ag_save`.

1. **Write.** In C++, `write_sections_parallel` creates a temporary file in the destination directory using a short independent name and `O_CREAT | O_EXCL`, retrying on name collisions. The creation mode is `0644`, subject to the process `umask`. It sets the length with `ftruncate` and divides the data into 32 MiB chunks for up to 16 `pwrite` workers. On Linux it schedules writeback in 128 MiB windows. A single `rename` atomically replaces the destination only after writing and closing succeed. The writer cleans up the temporary file on failure or exception.
2. **Default load.** `load_model_dispatch` checks the header, schema, layout and dimensions. `load_from_mmap` checks section order, offsets, alignment, element widths and counts, and copies the parameter section into `cfg_.p`. Entry `j` must lie in `[eps, 1 - eps]` with `eps = gated::coord_eps(j)`: `1e-4 / (1 + j % 3)` for base gates and `1e-6` for cache gates. It also checks the endpoints and monotonicity of the document offset table, document lengths, node edge ranges, inline destinations and suffix links. For example, each non-root node must satisfy `len(link(v)) < len(v)`, ruling out suffix-link cycles.
3. **`verify=True`.** This additionally requires a matching checksum and checks edge ordering and values in each row, every `Pair2` coordinate, and the range of corpus symbols. `hash_model_parallel` divides everything after the header, including the directory and padding, into 1 MiB blocks. It computes `xxHash64` with the block index, then combines the block digests with the full 128 B header (including `schema_tag` = `kSchemaTag`) with `checksum` zeroed. The result goes at header offset 88. Use verification to detect corruption and obtain model files from trusted sources.

### 5.5 File size calculation and verification example

Let $`A(x)=64\lceil x/64\rceil`$. For $`n`$ entries, let section $`i`$ have element width $`w_i`$ and count $`c_i`$. Each section is padded separately, including the last one. An empty section occupies 0 B and can share its offset with the next. Thus

$$
\mathrm{bytes}=128+A(24n)+\sum_{i=1}^{n} A(w_i c_i).
$$

The example reads only the header and directory. The parameter section `0x200` (group 2, ID 0) must occupy `408 × 8 = 3,264` B.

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

**Distribution.** Pushing a `v*` tag, publishing a GitHub release, or starting the workflow manually triggers GitHub Actions. It runs `python -m build` to produce one `py3-none-any` wheel and one source distribution (sdist), both containing `any_gram/_core.cpp`. Linux and macOS jobs install the same wheel and run tests outside the source tree. Once tests pass, the workflow publishes both packages to PyPI if the current ref is a `v*` tag.

**First use.** On Linux or macOS, the first call to `AnyGram()` or `AnyGram.load()` looks for a usable shared library. If none is available, the Python binding compiles the C++17 core locally and caches it. After loading the library, `_verified_library()` checks that `ag_num_base_params()` and `ag_num_cache_params()` return 84 and 324, respectively.

1. `_resolve_target` looks for `_core.<plat>.<h12>.so`, named by platform and the first 12 hexadecimal digits of the SHA-256 of `_core.cpp`. It checks the package directory, `$XDG_CACHE_HOME/any-gram` if set, `~/.cache/any-gram`, and `any-gram-<uid>` under the system temporary directory. Only after checking all candidates does it choose the first writable directory for compilation.
2. Set `CXX` to select the compiler. Otherwise the binding looks for `g++` and then `clang++`. Where available, `flock` coordinates concurrent builds. The completed library atomically replaces the target from a temporary directory.

**Parallel compilation.** In `_binding.py`, `_compile_core()` uses the `AG_PART` macro to divide explicit template instantiations in `_core.cpp` into four groups. `ThreadPoolExecutor` runs up to four compiler jobs at once, then the linker combines the four object files into one shared library:

| Translation unit | Explicit instantiations and exported code |
| :--- | :--- |
| `AG_PART=1` | `CompactModel<uint32_t>`, `build_model<uint32_t>`, and both index widths of `BigramDeltaEngine` |
| `AG_PART=2` | `CompactModel<uint64_t>` and `build_model<uint64_t>` |
| `AG_PART=3` | `PerturbTurboBase<uint32_t>` and `PerturbTurboEngine<uint32_t>` |
| `AG_PART=4` | `PerturbTurboBase<uint64_t>`, `PerturbTurboEngine<uint64_t>`, `dispatch_unigram_cache_gains`, `Session`, and the `extern "C"` interface |

When `n_cpu == 1`, `ANY_GRAM_SINGLE_TU=1` is set, or `CXX` includes `-c`, `-S`, `-E`, or `-shared`, `_compile_core()` automatically falls back to single-TU compilation.

**C ABI.** `_core.cpp` exports `extern "C"` functions with `AG_API` visibility and compiles other symbols with `-fvisibility=hidden`.

- **Python bindings.** `ag_new` and `ag_load` create handles; `ag_free` releases them. `ag_bits`, `ag_next_probs`, `ag_generate`, and `ag_delta_bits` take a Boolean `use_cache` argument to select the document-prefix cache. `ag_save` takes a session handle and file path. Functions wrapped by `checked()` catch `std::exception` and return a thread-local error string that Python’s `errcheck` converts to `ValueError`.
- **Native BytePiece trainer.** `get_lib()` returns the library, `ag_fit_trainer` fits the model and retains available position tables, and `ag_free` releases the handle. `ag_score_ex` scores the supplied documents. `ag_score_delete_words_ex` evaluates splits on the session's stored corpus and returns occurrence counts from the root frequency table. Both accept `options=0` for the base model or `options=1` to include the document-prefix cache. `ag_score_loo` and `ag_score_delete_words` call their counterparts with `options=0`. Pruning gain subtracts the edited cost from the original cost, so `left + right = -delta_bits`. See the [vocabulary pruning experiment](benchmarks_en.md#5-bytepiece-vocabulary-pruning).

### 6.2 Memory sharing and concurrency control

- **Input and model.** Contiguous `uint32` and nonnegative `int32` arrays can reuse their buffers. Lists, strided arrays, or type conversions may require additional storage. `MappedVec` owns arrays during training and refers directly to mapped sections on load. `BigAlloc` uses anonymous `mmap` for allocations of at least 1 MiB, and tree building and repacking release consumed pages incrementally. On Linux glibc, `AgMallocTuner` caps malloc arenas and tightens mmap/trim thresholds, and `ag_trim_heap()` (`malloc_trim(0)`) returns free heap pages after releasing `transient_rep` and completing finite-order perturbation batches.
- **Handles and shared tables.** An `RLock` serializes native calls on the same Python instance. Direct C ABI callers must exclude other access when editing, rebuilding, or freeing a handle. `scores_mu` protects the training-score table, and `gains_mu` serializes fast unbounded perturbation batches in a session. `rep_mu` permits concurrent readers of the position tables and requires exclusive access to transfer ownership. Exiting a `with` block or calling `free()` releases the handle and its mappings. `weakref.finalize` provides cleanup on garbage collection.
- **Worker pool.** The native thread count is clamped to 1–256. The process-wide pool runs one parallel job at a time. Nested calls run sequentially on the calling worker. Block partitioning can leave empty trailing shards. `parallel_bucket_sort_desc` prepares a zeroed histogram for every shard before dispatch, so the prefix sum can read all shards uniformly.
- **Multiple processes.** Have each worker `load()` the same file so the OS can share read-only file pages. Derived arrays and query workspaces still take space per process. The `pthread_atfork` child callback registered by `PoolHolder` clears the thread pool pointer and `in_pool` flag, allowing a fresh pool on demand. Let active model calls finish before forking.

## 7. Measured memory use and calculated file sizes

In [Benchmarks](benchmarks_en.md), `96M`, `300M`, and `900M` denote approximate source text sizes in bytes. The three word-level models share a vocabulary of **29,814** tokens. All use 32-bit indices and Mode 2 corpus encoding, with 2 B per symbol including `SEP`.

### 7.1 Core arrays and model files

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

![Core array shares, file size calculation, and section alignment for the 900M model](assets/storage_memory_layout_en.svg)

For `900M`, the edge array accounts for **44.1%** of the core arrays: `6 × 212,659,991 + 2 = 1,275,959,948` B. The loader reconstructs the two `double[V]` probability arrays `p_emp` and `p1` from unigram counts, saving `16V = 477,024` B on disk.

### 7.2 File size accounting

Under the [alignment rules in §5.5](#55-file-size-calculation-and-verification-example), each model has a 128 B header and 10 directory entries (240 B padded to 256 B). The first section starts at offset 384. The tenth stores all 408 gates in exactly 51 blocks of 64 B. For `900M`, section padding totals 350 B, giving `2,892,607,810 − 477,024 + 128 + 256 + 350 + 3,264 = 2,892,134,784` B.

Each byte count computed from the section directory matches the size of the file written by `save()`. The last column divides the file size by the training token count `N`.

| Corpus | Section padding (B) | File size (B) | Bytes per token |
| :--- | ---: | ---: | ---: |
| `96M` | 272 | 312,921,472 | 10.0557 |
| `300M` | 314 | 940,486,336 | 9.8942 |
| `900M` | 350 | 2,892,134,784 | 9.9828 |

### 7.3 Position index and process memory

During fitting, the [position-to-state table and two-occurrence bitmap in §2.4](#24-corpus-encoding-and-the-position-index) take additional memory. Let $`Q=8\lceil M/64\rceil`$ be the size of one bitmap in bytes. The explicit node counts place the three models in different encoding ranges. The last three columns give the estimated position index size, the process high-water mark at the end of fitting, and resident memory after releasing the input arrays, all in MiB.

| Corpus | Position index (bytes) | Estimated index size | Peak fit `VmHWM` | Steady-state `VmRSS` |
| :--- | :--- | ---: | ---: | ---: |
| `96M` | `3M + Q` | 92.88 | 711.93 | 442.68 |
| `300M` | `3M + 2Q` | 295.15 | 1,913.42 | 974.70 |
| `900M` | `4M + Q` | 1,141.43 | 5,886.64 | 2,806.14 |

The `96M` position index fits within the 256 MiB budget and can remain resident after `fit()`. For `300M` and `900M`, estimates exceed 256 MiB but stay within 2,048 MiB, so `fit()` releases `transient_rep` after one-pass calibration. The position index is omitted from `.agm` files. Peak fitting memory also includes input and temporary workspaces. After loading, resident memory depends on the file pages accessed and query workspaces allocated.
