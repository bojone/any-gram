[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · [Perturbation](perturbation_en.md) · **Implementation** · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](implementation.md)

# Implementation and storage format

The Python interface calls the C++17 core through a C ABI. Each model handle refers to a `Session` that manages the training corpus, index, and fitted parameters. When `replace()` changes the corpus, it updates the token stream and document lengths immediately. The next operation that requires the index triggers a rebuild.

[Algorithm](algorithm_en.md) describes the probability model and index. [Replacement perturbations](perturbation_en.md) covers batch rule evaluation. [Section 5](#5-the-agmle1-v4-file-format) specifies the `.agm` header, section directory, and validation rules.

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

1. **Fit and query.** `fit()` creates a `FittedState` holding the index and 84 discounts. The first score with `cache=True` also fits the 16 prefix-cache parameters.
2. **Edit the corpus.** The first replacement merges two occurrences of `0, 1` into `3`. `Session::apply` stores the rewritten stream and document lengths in `PendingWords`, keeps the discounts as a warm start, releases the old index and extensions, and clears the training scores. The next call splits `3` in that new stream. Introducing IDs `4, 5` grows the vocabulary to 6. A miss returns 0; identical sides return the match count. Both preserve an existing index.
3. **Rebuilding and saving.** In this example `save()` is the first operation that requires the new index. `Session::fitted()` performs a single rebuild for both edits. At this point only the base model is fitted, so the default file contains only the base. `lm.save(path, cache=True)` also fits and saves the prefix cache parameters.
4. **Loading.** `load()` accesses large arrays through a read-only memory map (`mmap`) and reconstructs a few derived tables to restore `FittedState`. Other processes can load the same file using the same token encoding.

### 1.1 Python interface and C bindings

| File | Entry point | Responsibility |
| :--- | :--- | :--- |
| [`__init__.py`](../any_gram/__init__.py) | `AnyGram`, `MAX_VOCAB`, `__version__` | Exports public names, including the vocabulary limit $`2^{23}-1`$. |
| [`core.py`](../any_gram/core.py) | `AnyGram` | `_pack()` prepares contiguous arrays of token IDs and document lengths. The wrapper validates arguments and manages a native handle. |
| [`_binding.py`](../any_gram/_binding.py) | `library()` | Loads the shared library, binds its C functions with `ctypes`, and translates errors. |
| [`_core.cpp`](../any_gram/_core.cpp) | `ag_new` and related functions | C++17 engine. The handle points to a `Session` managing the corpus, index, and training scores. |

`bits(docs)` and `train_bits()` both call `ag_bits`. Passing a lengths pointer selects `eval_bits` on the supplied documents. A null pointer selects `Session::training`, which looks up a training total keyed by order, `loo`, `cache`, and `cls`, calling `train_bits` on a miss. If you time the same `train_bits()` call repeatedly, later calls may measure just a lookup.

For unbounded LOO scoring with the base alone or with the prefix cache, `training_pass` can reuse the `for_docs_loo_pb` traversal used during fitting. It reads matching states from the position table when available and computes them in batches otherwise. It evaluates each token at the final parameters and sums the costs by document.

### 1.2 Source code index

The section map at the top of `_core.cpp` lists the starting line of each section. The [documentation checker](../tests/check_docs.py) verifies section numbers and line numbers.

| Component | Source sections and main symbols |
| :--- | :--- |
| Session state | `[7]` `Session::apply`, `fitted`, `save`, and `ag_*` |
| Index construction | `[5.11]` `build_model_dispatch` → `[2]` suffix tree and Weiner links → `[5.10]` `repack_hot_nodes` |
| Document exclusion | `[5.4]` `ExclTable`, `Statistics`, `Cursor` → `[5.5]` batch evaluation → `[3]` `Discounts` and solvers |
| Fitting and scoring with extensions | `[4]` prefix cache, `[4b]` class formulas, `[5.1]` `ClsIndex`; fitted in `[5.8]` and `[5.9]`, combined in `[5.6]` |
| Next-token prediction and generation | `[5.3]` node and edge accessors → `[5.7]` `build_base_plan`, `predict_next_probs`, `generate` |
| Batch perturbations | `[7]` `Session::delta_bits` → `[6]` batched perturbation, with edge lookups in `[5.2]` |
| Persistence | `[5.10]` `save_model`, `load_from_mmap` → `[1b]` section directory and containers; see `[1]` for memory and threads |

## 2. Index structures and memory layout

Let $`D`$ be the number of documents, $`N`$ the token count, and $`V`$ the vocabulary size. The index places `SEP = V` between documents and at both ends. A nonempty corpus occupies $`M=N+D+1`$ symbols. For example, `[[0, 1], [2]]` becomes `SEP 0 1 SEP 2 SEP`, with separator positions `0, 3, 5` in `doc_starts`. If every document is empty, a special case sets $`M=0`$ and all starts to zero.

### 2.1 State IDs and addressing

Strings with identical end-position sets share a state (see [Algorithm §3](algorithm_en.md#3-linear-space-index--telescoping-interval-jumps)). Let `S = n_states` (explicit nodes including the root), `H = n_hot`, `P = n_pair2`, and `L = leaf_base = S + P`. The range containing the destination ID `dst` determines the location of its record.

| ID range | Type | Bytes per entry (32- / 64-bit index) | Lookup |
| :--- | :--- | ---: | :--- |
| `[0, H)` | Hot `FlatNode` | 24 / 64 | Root 0 and repeated states outside the cold segment. An extra sentinel bounds the last edge range. |
| `[H, S)` | Cold `ColdNode12` | 12 / — | Only for a 32-bit index; read entry `dst - H`. |
| `[S, L)` | Two occurrences: `Pair2` | 8 / 16 | `pair2[dst - S]` holds two end positions. Read neighboring tokens as needed. |
| `[L, L + M)` | Implicit leaf | 0 / 0 | `dst - L` gives a corpus position directly. |

`build_model_dispatch` first tries a 32-bit index when $`N+D+1\lt 2^{30}`$, retrying with 64 bits on a reported index overflow. The threshold for trying a build differs from the range of destination IDs. For example, the loader also checks that `L + M` is at most `UINT32_MAX` for a 32-bit index or $`2^{40}`$ for a 64-bit index.

### 2.2 Encoding hot and cold nodes

`occ` counts occurrences, `len` is the length of the longest string in the state, and `cstar` counts its distinct left neighbors. `tot_cs` sums continuation counts over non-`SEP` successors. `b1` and `b2` count successors with counts of exactly 2 and at least 3, respectively. Subtracting both from the non-`SEP` degree gives the number of singletons.

**Hot nodes.** The 24-byte `FlatNode<uint32_t>` has 4-byte alignment:

| Offset | Fields | Interpretation |
| ---: | :--- | :--- |
| `0..7` | `edge_begin`, `link` | Edge start and suffix link, 4 B each |
| `8..11` | `occ_flags` | Bit 31: `has_sep`; bit 30: `is_inl`; low 30 bits: `occ` |
| `12..15` | `len16`, `cstar16` | 2 B each |
| `16..23` | `full` or `inl` | Regular: `tot_cs` (4 B), `b1_16` and `b2_16` (2 B each). Inline: edge (6 B) and `tot_cs16` (2 B). |

A `0xFFFF` in `len16`, `cstar16`, `b1_16`, or `b2_16` points into the sorted overflow table `OvTable`, keyed by `4 * v + field` where `v` is the node ID and `field` runs from 0 to 3 in the order just listed. The 64-bit `FlatNode<uint64_t>` has size and alignment 64 B and uses the top two bits of `cstar` for the flags.

**Cold nodes.** `repack_hot_nodes` considers lengths 2–128 with 3–15 occurrences and `1 <= cstar <= occ`. A regular row also requires at most 15 edges, `tot_cs <= 15`, and `b1, b2 <= 7`. An inline row needs `tot_cs == cstar` and no `SEP` edge. A qualifying node fits in three 32-bit words: `link`, `w0`, and `w1`. In a regular row `w0` holds the edge start. In an inline row `w0` and the low 16 bits of `w1` hold the edge together.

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

### 2.3 Edge table formats and width selection

`EdgeStore` sorts each row by token ID. By default it scans rows of up to 12 edges linearly and uses binary search on longer rows. A single edge can live in the node itself if its label differs from `SEP` and the edge and counts fit. A 32-bit node has only 6 B for an inline edge, too little for `Raw8`.

Write $`B=L+M`$ for the exclusive upper bound on destination IDs. `select_edge_mode(V, B)` takes the first applicable row. The high bits hold `tok`, the low bits `dst`.

| `EdgeMode` | Code | Bytes/edge | Bits: `tok` / `dst` | Condition |
| :--- | ---: | ---: | :--- | :--- |
| `Pack10_30` | 3 | 5 | 10 / 30 | $`V\lt 1024`$ and $`B\le 2^{30}`$ |
| `Pack20_28` | 1 | 6 | 20 / 28 | $`V\lt 2^{20}`$ and $`B\le 2^{28}`$ |
| `Pack16_32` | 2 | 6 | 16 / 32 | $`V\lt 65536`$ and $`B\le 2^{32}`$ |
| `Raw8` | 0 | 8 | 32 / 32 or 24 / 40 | Otherwise, for 32- and 64-bit indices respectively |

For example, with $`V=50{,}000`$ and $`B=2^{28}`$, `Pack20_28` takes precedence. Raising the bound by one selects `Pack16_32`. Both use 6 B per edge. Reads load 8 B and mask off unused bits. To accommodate the last read, the **entire nonempty array** gets 3 trailing bytes for 5-byte edges or 2 for 6-byte edges.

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

Two additional tables **look up states by position**. `PackedRep` stores representative states; `P2BitSet` marks positions associated with two-occurrence states. They help with document exclusion and later fitting. Before building Weiner links, `keep_cached_rep_budget` estimates their combined size:

| Condition | Bytes | Components |
| :--- | ---: | :--- |
| 32-bit and $`S\le 2^{24}`$ | $`3M+Q`$ | Low 16 and high 8 bits per entry, plus one bitmap |
| 32-bit and $`2^{24}\lt S\le 2^{25}`$ | $`3M+2Q`$ | A second bitmap holds bit 25 |
| Otherwise | `sizeof(IdxT) * M + Q` | Full-width IDs and one bitmap |

If the estimate is at most 256 MiB, the model can retain these tables after fitting. On the unbounded fast LOO path, sparse batches keep existing position tables for reuse. Dense batches release them after the corpus scan to make room for subsequent calculations. See Section 4.2 for layout selection. This budget applies to position lookups; `cache=True` controls the **document-prefix cache**. Position tables stay out of the model file.

## 3. Index construction and parameter fitting

### 3.1 Base model construction

`build_model` in `[5.11]` constructs the base model in four stages: suffix sorting, shared row construction, forward transition recovery, and parameter fitting.

1. **Find repeated suffixes.** Reverse the stream including separators, turning common suffixes into common prefixes. `parallel_sa_lcp_bwt` sorts the suffixes of this reversed stream, producing the suffix array `sa`, longest common prefix lengths `lcp` for adjacent suffixes, and the symbol preceding each sorted suffix, `bwt`.
2. **Build shared rows.** `build_suffix_tree` scans `lcp` with a monotone stack to group common prefixes. Adjacent suffixes with different first symbols have `lcp = 0`, allowing parallel work by bucket. For deep trees `build_hld` provides heavy-light decomposition for lowest common ancestor queries.
3. **Recover forward transitions.** A predecessor in the reversed stream is a successor in the original corpus. `build_weiner_links` first counts degrees and identifies two-occurrence and inline cases, then fills the edge array. Construction arrays such as `sa` can now be freed. `repack_hot_nodes` reorders nodes and remaps references to them.
4. **Fit and materialize the compact corpus.** During fitting, `DocsCorpusView` reads symbols from the input stream and document boundaries. Only afterwards does `CompactSeq::fill_docs` materialize the model's copy, reducing overlap between construction buffers and the compressed corpus.

### 3.2 Base optimization and on-demand fitting of extensions

The base learns $`7\times4\times3=84`$ shared discounts by leaving out one document at a time (LOO). `fit()` produces the table; `order` selects how far to go at query time. There are two ways to compute the base fit:

- **Up to 2.5 million tokens**: `PartTape` records the row statistics needed for LOO. Changing discounts only requires replaying those records. `solve_part_tape` runs at most 30 iterations with a step tolerance of $`10^{-8}`$.
- **Longer corpora**: for a fresh fit, `select_hash_docs` selects whole groups of documents by 64-bit content fingerprint for initialization. An edited corpus can start from the previous discounts. The solver then streams the full corpus in batches to compute the objective and gradient, taking box-constrained Newton steps with only diagonal curvature for weak layers. Initialization by fingerprint is independent of document position. Finite iteration counts and floating-point reduction order still affect numerical results.

`prepare_query` uses the maximum possible context length to decide what to prepare. It skips both extensions for document starts alone and skips word classes at order one. At finite order $`n\ge 2`$, it reserves space for top-layer counts only if a context can reach length $`n-1`$. For `gen()` the longest possible context is the prefix length plus the maximum number of new tokens minus one.

Each extension fits separately on the existing base. Accessing the corresponding attribute or requesting the extension explicitly in `save()` moves this work ahead of the first query.

| Feature | Fitting trigger | Data retained after fitting |
| :--- | :--- | :--- |
| Document-prefix cache | `cache=True`, `cache_params` | The 16 parameters learned by `fit_cache`. Each document builds its own counts and compressed prefix tree (`PatriciaTrie`) as it is read. |
| Word-class modeling | `cls=True`, `cls_params`, `cls_labels` | `fit_cls` counts left neighbors, uses mutual information to form up to 64 coarse classes, then subdivides them into at most 256 fine classes in total. After selecting higher-order rows, it retains labels, count tables, and 24 parameters. |

`fit_cache` and `fit_cls` are internal C++ functions. Both can work from a loaded index and corpus. Both use `extension_plan` to schedule document passes and initialization. The box-constrained solver `solve_box_lm` adjusts damping by the ratio of actual to predicted decrease. When both are active, word classes modify the global distribution and backoff weights before mixing with the document-prefix distribution. See [Sections 6 and 7 of Algorithm](algorithm_en.md#6-document-prefix-cache-cache).

## 4. Queries and batched perturbation

### 4.1 Single-token scoring and full-vocabulary prediction

`bits()` knows the target at each position and needs only its probability. `ntp()` returns $`V`$ probabilities. Both start at the state matched by `Cursor`, but the latter can compute backoff coefficients once for all candidates.

At the top layer of a finite-order query, `raw_buckets` reads the raw count bucket from each destination ID: a leaf occurs once, a position pair twice, and any other non-root explicit node at least three times. It skips the separator. For rows with at least 16 successors, the slot index is the first edge offset divided by 16, rounded down. These rows are disjoint, so their starts are at least 16 edges apart and the indices are unique. For an edge array of length $`E`$, `ZeroBuf` reserves $`\lfloor E/16\rfloor`$ zero-initialized slots. Each 8-byte slot holds two bucket counts; subtracting both from the degree gives the third. All finite orders share these integers. If multiple threads first visit a row at the same time, each atomically writes the same pair of counts.

1. `next_probs` validates the prefix and prepares any required extensions. At finite order $`n\ge 2`$ the base cursor advances over just the last $`n-1`$ tokens. The prefix cache still reads the whole document prefix.
2. `build_base_plan` walks the backoff chain, collecting weights by layer, pair and leaf contributions, and the final mass left for the unigram base. Word-class modeling adds the relevant class rows.
3. `predict_next_probs` writes the dense base, adds sparse successor contributions, and mixes in `MixPlan` when requested. The output alone takes $`O(V)`$ writes, in addition to processing the prefix and visiting the chain and outgoing edges. Tiny probabilities may trigger an extra vocabulary sweep.

`gen()` reuses the cursor and probability buffer within one native call. At `temperature=0`, it chooses the most probable token and breaks ties by smallest ID. With the cache and word classes disabled, multi-step greedy generation can reuse the maximum of the unigram base. Only successors of the last token can gain extra probability from the context. For sparse rows, it suffices to compare these successors with the scaled base maximum. Dense rows still use the full distribution. Positive temperatures sample in proportion to $`p^{1/T}`$, rescaling by the maximum first for non-unit temperatures. The returned sequence includes `eos_token` if reached.

### 4.2 Shared computation in batch perturbation evaluation

`delta_bits()` packs the left and right sides of each rule in input order into a contiguous token buffer and a table of offsets. For example, `[([3], [1, 2]), ([4], [2, 1])]` gives `ids = [3, 1, 2, 4, 2, 1]` and `offsets = [0, 1, 3, 4, 6]`. The C++ `Rule` borrows these spans for the duration of the call. `Batch` deduplicates rules and records where to write each result. For eligible splits, `CandidateIndex` refers directly to the replacement spans.

`PerturbTurboEngine<IdxT, Ext>` specializes the base path and the path with extensions. `Ext=false` removes extension branches at compile time via `if constexpr`. `Ext=true` handles the prefix cache, word classes, or both. The unbounded fast path uses sparse storage when `n_states >= 4096` and $`24K\lt V`$, where $`K`$ counts distinct effective rules. Order-one scoring uses `Unigram::gain` without caching and `dispatch_unigram_cache_gains` for eligible splits with caching. See the [dispatch table](perturbation_en.md#14-evaluation-paths-for-rule-batches).

For refits, the thread pool parallelizes one level at a time. If few rules can run concurrently and each rebuild is large, the engine processes rules in sequence and gives each rebuild the whole pool. Other batches can distribute rules across threads. Every rule starts from the same original corpus.

Eligible splits often look up the same edge, follow the same backoff path, or update the same statistic. Four structures reduce this repeated work.

| Accelerator | Section | Mechanism |
| :--- | :--- | :--- |
| `EdgeAccel` | `[5.2]` | Direct lookup for hot unigram transitions; bitmaps filter some misses. Buckets narrow binary searches in high-degree rows. |
| `FastTransCache` | `[6.1]` | 32,768 direct-mapped slots per thread reuse destination, length, and continuation count for `(v, tok)`. `batch_trans_ftc` prefetches data for batches. |
| `BridgeBank`, `BridgeMemo` | `[6.4]` | Threads share common backoff bridge results; a private memo table reduces repeated intersections. |
| `FastWriteCache` | `[6.1]` | Coalesces updates within a thread and adds batches to global adjoint tables. The template defaults to 8,192 slots and 256 entries per batch. Striped locks reduce contention. |

Local edits and contributions to shared statistics are accounted for in separate stages. The figure corresponds to `[6.7]` and `[6.8]`; [Perturbation](perturbation_en.md) explains how each term enters the bit difference.

![A local scan emits four types of contributions for three stages of aggregation by shared statistic](assets/perturbation_emit_settle_en.svg)

## 5. The AGMLE1 v4 file format

`save(path, cache=None, cls=None)` treats each extension independently. `None` writes it if already fitted, `True` fits it first if needed, and `False` omits it for this save only. Missing extensions can be fitted after loading. **The file contains the token stream and boundaries needed to recover the training documents.** Apply the same sharing policy as for the training data.

In order, a file contains **an 832-byte fixed header, a section directory, and data sections**. The implementation writes native structures and arrays. The offsets and Python example below assume a common little-endian layout. The reader and writer need compatible byte order and structure layouts.

### 5.1 Fixed header: `AgmleHeader` (832 B)

| Byte offset | Type | Field | Description |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `magic` | Fixed magic `AGMLE1\0\0` |
| `8..9` | `uint16_t` | `version` | Format version, fixed to `4` |
| `10` | `uint8_t` | `format_mode` | Layout mode, `0` = `kFormatFlatMmap` |
| `11` | `uint8_t` | `idx_bytes` | Index width: `4` (`uint32_t`) or `8` (`uint64_t`) |
| `12` | `uint8_t` | `corpus_mode` | `CompactSeq` mode: `0 / 2 / 3 / 4 / 5` |
| `13` | `uint8_t` | `edge_w` | Bytes per edge: `5 / 6 / 8` (must match `edge_mode`) |
| `14` | `uint8_t` | `edge_mode` | `EdgeMode`: `0=Raw8, 1=Pack20_28, 2=Pack16_32, 3=Pack10_30` |
| `15` | `uint8_t` | `flags` | 8-bit feature bitmap (see §5.2) |
| `16..17` | `uint16_t` | `sep_code` | Unused byte replacing `SEP=256` in Mode 5 (`0` otherwise) |
| `18` | `uint8_t` | `flat_bytes` | `sizeof(FlatNode<IdxT>)`: `24` or `64` |
| `19` | `uint8_t` | `reserved8` | Alignment padding byte (`0`) |
| `20..23` | `uint32_t` | `V` | Vocabulary size ($`1 \le V \le 2^{23}-1`$) |
| `24..31` | `double` | `eps` | Unigram smoothing marker. The loader requires `1e-4`; models fitted with a different value require refitting. |
| `32..39` | `uint64_t` | `total_tokens` | Total training tokens $`N`$ |
| `40..47` | `uint64_t` | `n_docs` | Number of training documents $`D`$ |
| `48..55` | `uint64_t` | `n_states` | Total explicit repeated states (`FlatNode` including root, plus `ColdNode12`) |
| `56..63` | `uint64_t` | `n_pair2` | Number of two-occurrence `Pair2` states |
| `64..71` | `uint64_t` | `corpus_len` | `SEP`-delimited corpus length $`M`$ ($`M - N = D + 1`$ when non-empty) |
| `72..79` | `uint64_t` | `tot_c1` | Unigram continuation total $`\sum_w c^\ast(w)`$ |
| `80..87` | `uint64_t` | `n_inline` | Count of inline single-edge states |
| `88..95` | `double` | `loo_inf_bits` | Cached full-corpus unbounded LOO bits (valid iff `flags` bit 0 set) |
| `96..767` | `double[84]` | `discounts[84]` | Fitted 84-parameter LOO-MLE discounts (672 B) |
| `768..775` | `uint64_t` | `checksum` | File checksum built from `xxHash64` blocks (see §5.4) |
| `776..783` | `uint64_t` | `n_sections` | Number of `SectionEntry` records (`1..256`) |
| `784..831` | `uint64_t[6]` | `reserved64[6]` | Reserved tail (48 B, zero-filled) |

### 5.2 `flags` 8-bit bitmap

| Bit | Constant | Mask | Meaning |
| ---: | :--- | :--- | :--- |
| `0` | `kFlagHasLooInf` | `0x01` | `loo_inf_bits` is valid and populates `Session::scores[1]` on load |
| `1` | `kFlagHasDeg1Inline` | `0x02` | Layout supports inline edges; `n_inline` gives the actual count |
| `2` | `kFlagHasCompactSeq` | `0x04` | Corpus uses 5-mode `CompactSeq` encoding |
| `3` | `kFlagHasFlat24` | `0x08` | 32-bit index uses 24 B `FlatNode<uint32_t>` (cleared = 64 B) |
| `4` | `kFlagHasDocCache` | `0x10` | Contains Group 2 document-prefix cache section (`kSecDocCache`) |
| `5` | `kFlagHasChecksum` | `0x20` | Header `checksum` is present; required by `load(..., verify=True)` |
| `6` | `kFlagHasCold12` | `0x40` | Contains Group 1 cold-node section (`kSecColdNodes`) |
| `7` | `kFlagHasCls` | `0x80` | Includes Group 3 word-class data |

### 5.3 `SectionEntry` (24 B) & all 33 section tags

Each `SectionEntry` holds `tag` and `elem_bytes` (two `uint32_t` fields), then `count` and `offset` (two `uint64_t` fields). Offsets start at the beginning of the file. Tags increase strictly. **Entries are packed back to back; only the end of the directory is padded to a multiple of 64 B.**

`tag = opt * 2**31 + grp * 256 + id`. For an unknown tag, the top bit `opt` determines whether the loader can skip it (1) or must reject the file (0). The table lists 33 possible tags. An individual file uses a subset.

| Group | `opt` | Section tags (`grp, id`) | Element type / width | Count & contents |
| :--- | :---: | :--- | :--- | :--- |
| Group 0 (Base, up to 11) | `0` | `kSecFlatNodes` `(0,0)`, `kSecEdges` `(0,1)` | `FlatNode` (24/64 B), `u8`/`u64` | Hot nodes (`n_hot + 1`), packed/raw edge store |
| | `0` | `kSecOvIdx` `(0,2)`, `kSecOvVal` `(0,3)` | `IdxT` (4/8 B), `uint32_t` (4 B) | Global `OvTable` keys & values (paired when non-empty) |
| | `0` | `kSecPair2` `(0,4)` | `Pair2<IdxT>` (8/16 B) | `n_pair2` two-occurrence position pairs |
| | `0` | `kSecCorpusMain` `(0,5)`, `kSecCorpusAux` `(0,6)` | `u8`/`u16`, `u64`/`u8` | `CompactSeq` primary array & high-bit aux (Mode 3/4) |
| | `0` | `kSecRootTrans` `(0,7)`, `kSecRootCs` `(0,8)`, `kSecRootOcc` `(0,9)`, `kSecDocStarts` `(0,10)` | `IdxT`/`u32`/`IdxT`/`IdxT` | Root transitions (`V+1`), unigram `cstar`/`occ` (`V`), document boundaries (`D+1`) |
| Group 1 (Cold, 1) | `0` | `kSecColdNodes` `(1,0)` | `ColdNode12` (12 B) | `n_states - n_hot` cold repeated states (32-bit only when non-empty) |
| Group 2 (Cache, 1) | `1` | `kSecDocCache` `(2,0)` | `double` (8 B) | `16` document-prefix cache LOO-MLE parameters |
| Group 3 (Class, up to 20) | `1` | `kSecClsMeta` `(3,0)`, `kSecClsParams` `(3,1)`, `kSecClsLabels` `(3,2)`, `kSecClsFineMap` `(3,3)` | `u64[8]`, `double[24]`, `u8[V]`, `u8[256]` | Class metadata, 24 params, token labels, label-to-fine-row map |
| | `1` | `kSecClsBotCSmall` `(3,4)`, `kSecClsBotCLarge` `(3,5)` | `u8`, `u32` | 64-class bottom `ByteTable<uint32_t>` (`groups_c * V`) |
| | `1` | `kSecClsLv64{Ids,States,Rows,SlotsSmall,SlotsLarge,Pool}` `(3,6..11)` | `IdxT`/`State64`/`ClsTotals`/`u8`/`IdxT`/`u32` | 64-class active states, masks, row totals, slot codes & multi-class pool |
| | `1` | `kSecClsBotFSmall` `(3,12)`, `kSecClsBotFLarge` `(3,13)` | `u8`, `u32` | 256-class bottom `ByteTable<uint32_t>` (with a fine layer) |
| | `1` | `kSecClsLv256{Ids,States,Rows,SlotsSmall,SlotsLarge,Pool}` `(3,14..19)` | `IdxT`/`State256`/`ClsTotals`/`u8`/`IdxT`/`u32` | 256-class active states, 256-bit masks, row totals, slot codes & pool (with a fine layer) |

**Optional sections.** Group 0 includes overflow and high-bit arrays as needed. Group 1 appears only with cold nodes. Group 2 holds just $`16\times 8=128`$ B of weights. Document-specific prefix statistics are built at query time. Group 3 starts with `meta`: `mode, enabled, has_fine, coarse_shift, groups_c, groups_f`, followed by two reserved words. With `enabled` false only metadata and parameters are written; with coarse rows but no fine layer, IDs 12–19 are omitted. The public switch for word classes is the boolean `cls`.

`ByteTable` stores values below 255 directly in `small`. A value of `small[i] == 255` redirects the lookup to `large[escaped.rank(i)]`, where `rank(i)` counts markers before `i`. For example, `[8, 300, 255]` becomes `small = [8, 255, 255]` and `large = [300, 255]`. Loading rebuilds the rank index from `small`.

`build_cls_bottom` assigns work by coarse class. Each fine class belongs to one coarse class, so the same worker can update both levels while visiting successors. Once a count reaches 255, a temporary table records only the excess. The full counts then go into `large` in marker order. Both fitting and loading call `summarize_bottom` to sum the bytes and count nonzero entries in each row, then correct the markers using the corresponding range of `large`.

### 5.4 Model serialization and validation on load

1. **Write.** `write_sections_parallel` sets the file length with `ftruncate` and divides the data into 32 MiB chunks for up to 16 `pwrite` workers. On Linux it schedules writeback in 128 MiB windows. Python completes the write in a temporary directory under the destination directory, then atomically replaces the target with `Path.replace()`.
2. **Default load.** `load_model_dispatch` checks magic, version, widths, dimensions, and parameters. `load_from_mmap` checks section order, boundaries, array lengths, document separators, node edge ranges, inline destinations, suffix links, and class tables. For example, each non-root node must satisfy `len(link(v)) < len(v)`, ruling out suffix-link cycles.
3. **`verify=True`.** This additionally requires a matching checksum and checks edge ordering and values in each row, every `Pair2` coordinate, and the range of corpus symbols. `hash_agmle_parallel` divides everything after the header, including the directory and padding, into 1 MiB blocks. It computes `xxHash64` with the block index, then combines the block digests with the header whose `checksum` field is zeroed. The result goes at header offset 768. Use verification to detect corruption and obtain model files from trusted sources.

### 5.5 File size calculation and verification example

Let $`A(x)=64\lceil x/64\rceil`$. For $`n`$ entries, let section $`i`$ have element width $`w_i`$ and count $`c_i`$. Each section is padded separately, including the last one. An empty section occupies 0 B and can share its offset with the next. Thus

$$
\mathrm{bytes}=832+A(24n)+\sum_{i=1}^{n} A(w_i c_i).
$$

This example reads only the header and directory of a file it creates. Tag `0x80000200` has the top bit set, group 2, and ID 0. The final output should therefore be 128, the number of bytes in the cache weights.

```python
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from any_gram import AnyGram


def align64(n):
    return (n + 63) // 64 * 64


with TemporaryDirectory() as folder:
    path = Path(folder) / "example.agm"
    with AnyGram().fit([[0, 1, 2], [2, 0]], vocab_size=4) as lm:
        lm.save(path, cache=True, cls=False)

    with path.open("rb") as f:
        header = f.read(832)
        magic, version = struct.unpack_from("<8sH", header)
        assert magic == b"AGMLE1\0\0" and version == 4
        vocab, = struct.unpack_from("<I", header, 20)
        tokens, docs = struct.unpack_from("<QQ", header, 32)
        n, = struct.unpack_from("<Q", header, 776)
        directory = f.read(24 * n)

    pos = 832 + align64(24 * n)
    sizes = {}
    for tag, width, count, offset in struct.iter_unpack("<IIQQ", directory):
        assert offset == pos
        sizes[tag] = width * count
        pos += align64(sizes[tag])
    assert pos == path.stat().st_size
    print(vocab, tokens, docs, sizes[0x80000200])  # 4 5 2 128
```

## 6. Runtime and resource management

### 6.1 Compilation and shared library loading

On the first `AnyGram()` or `AnyGram.load()` call, `_verified_library()` requests the shared library and checks the base, prefix-cache, and word-class parameter counts `84 / 16 / 24`. For compiler or directory permission problems, follow this search order:

1. `_prebuilt_path` prefers a packaged library at least as recent as `_core.cpp`, checking the platform extension suffix, `_core.so`, then `_core.pyd`.
2. `_resolve_target` looks for `_core.<plat>.<h12>.so`, named by platform and the first 12 hexadecimal digits of the source SHA-256. It checks the package directory, `$XDG_CACHE_HOME/any-gram` if set, `~/.cache/any-gram`, and `any-gram-<uid>` under the system temporary directory. Only after checking all candidates does it choose the first writable directory for compilation.
3. The compiler comes from `CXX`, falling back to `g++` then `clang++` when unset. Where available, `flock` coordinates concurrent builds. A completed library replaces the target from a temporary directory.

`_binding.py` binds 16 `ag_*` functions. In 12 of them `checked()` catches `std::exception` and returns a message held in a thread-local string. Python's `errcheck` raises `ValueError`. The remaining four are `ag_free` and the three `ag_num_*_params` functions.

### 6.2 Memory sharing and concurrency control

- **Input and model.** Contiguous `uint32` and nonnegative `int32` arrays can reuse their buffers. Lists, strided arrays, or type conversions may need additional storage. `MappedVec` owns arrays during training and can refer directly to mapped sections on load. `BigAlloc` uses anonymous `mmap` for allocations of at least 1 MiB. Tree building and repacking can release consumed pages incrementally.
- **One process.** An `RLock` serializes native calls on the same Python instance. Each call can use a thread pool internally. Exiting a `with` block or calling `free()` releases the handle and its mappings. `weakref.finalize` provides cleanup on garbage collection.
- **Multiple processes.** Have each worker `load()` the same file so the OS can share read-only file pages. Derived arrays and query workspaces still take space per process. The `pthread_atfork` child callback registered by `PoolHolder` clears the thread pool pointer and `in_pool` flag, allowing a fresh pool on demand. Let active model calls finish before forking.

## 7. Measured memory use and file sizes

![Core arrays in the 900M word model, the file header, and alignment of sections](assets/storage_memory_layout_en.svg)

### 7.1 Core arrays and base model files

Consider the two word corpora in [Benchmarks](benchmarks_en.md). `300M` and `900M` refer to the amount of source text. Both have a vocabulary of 97,541 and use a 32-bit index, `Pack20_28` edges, and a Mode 3 corpus. Start with the counts:

| Count | `300M` | `900M` |
| :--- | ---: | ---: |
| Tokens `N` | 54,173,806 | 162,615,111 |
| Documents `D` | 146,629 | 439,889 |
| Symbols including separators `M` | 54,320,436 | 163,055,001 |
| Explicit nodes `S` | 7,773,911 | 25,161,249 |
| Of which hot `H` | 920,202 | 3,516,248 |
| Two-occurrence states `P` | 5,091,084 | 14,924,461 |
| Edges in the edge array `E` | 47,246,073 | 138,005,498 |
| Additional inline edges | 2,288,066 | 8,720,903 |

Nodes already include inline edges. Root transitions have a separate array. Multiply each array's entry count by its element width, using the bitmap size `Q` from Section 2.4 and $`2^{20}`$ bytes per MiB.

| Base arrays | Bytes | `300M` (MiB) | `900M` (MiB) |
| :--- | :--- | ---: | ---: |
| Edges | `6E + 2` | 270.34 | 789.67 |
| Corpus | `2M + Q` | 110.08 | 330.44 |
| Hot and cold nodes including sentinel | `24(H + 1) + 12(S - H)` | 99.50 | 328.19 |
| Pairs of end positions | `8P` | 38.84 | 113.86 |
| Root transitions, boundaries, unigram counts and probabilities | `4(V + 1) + 4(D + 1) + 24V` | 3.16 | 4.28 |
| Overflow | Empty in both cases | 0.00 | 0.00 |
| **Array total** | Sum before rounding | **521.93** | **1,566.45** |

For `900M`, edges account for 50.4%: `6E + 2` is exactly 828,032,990 B. The arrays total 1,642,541,260 B. Reconstructing `p_emp` and `p1`, two `double[V]` arrays, from unigram counts saves `16V = 1,560,656` B. Adding 1,412 B for the header, directory, and alignment yields a base file of **1,640,982,016 B**. For `300M` the corresponding calculation is `547,283,092 - 1,560,656 + 1,468 = 545,723,904` B.

The total covers only the arrays listed. For example, retaining the position tables in Section 2.4 after fitting `300M` takes another 161.89 MiB. During loading, extension fitting, and perturbation, resident memory also varies with pages touched and workspace allocations.

### 7.2 Storage overhead and peak memory during fitting

Parentheses give bytes divided by the training token count $`N`$. Full files use `save(path, cache=True, cls=True)`. Fitting peaks are process high-water marks (`VmHWM`) from the 16-thread benchmark, including input and temporary allocations.

| Corpus | Base file (B/token) | Full file (B/token) | Peak during fit (B/token) |
| :--- | ---: | ---: | ---: |
| `300M` words | 520.44 MiB (10.07) | 585.62 MiB (11.34) | 1,193 MiB (23.1) |
| `byte100M` bytes | 812.64 MiB (8.52) | 812.81 MiB (8.52) | 1,911 MiB (20.0) |
| `900M` words | 1,564.96 MiB (10.09) | 1,698.52 MiB (10.95) | 2,949 MiB (19.0) |

`byte100M` has 100,000,576 tokens, a vocabulary of 256, and a spare byte. It uses Mode 5 and `Pack10_30`. A corpus using all 256 byte values would switch the stream to Mode 2. When estimating the cost of another corpus, check its vocabulary, symbol coverage, and state count before choosing a rate.
