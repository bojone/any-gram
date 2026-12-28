[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · **实现** · [基准](benchmarks.md) · [对比](distinction.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](implementation_en.md)

# 代码实现与存储格式

any-gram 的 Python 接口通过 C ABI 调用 C++17 核心。每个模型句柄对应一个 `Session`，由它管理训练语料、后缀索引与门控参数。`fit()` 用一次文档级留一扫描校准 **408 个门控**：84 个基座折扣门控和 324 个文档前缀缓存门控。`replace()` 一旦改写语料，立即将新词流和文档长度存入 `PendingWords`，到下一次需要索引时再重建并校准。

概率模型、分层门控及单遍投影不动点校准推导见[算法原理](algorithm.md)，批量规则的微扰计算见[替换微扰](perturbation.md)。`.agm` 文件头、段目录及校验规则见[第 5 节](#5-模型文件格式)。

## 1. 模型生命周期与接口层

![fit 或 load 建立可查询的模型；有效替换暂存新语料，下次需要索引时重建](assets/architecture.svg)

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

1. **建模与查询。** `fit()` 构建紧凑后缀索引，以通用 16 位先验为起点，在全语料上做单遍投影不动点校准。所得 `FittedState` 支持所有查询阶数。示例中的 `cache=True` 让打分器利用当前文档中已读的前缀。
2. **编辑语料。** 第一次替换将两个 `0, 1` 各合并为 `3`。`Session::apply` 将改写后的词流和篇长存入 `PendingWords`，释放旧索引，清空训练分数缓存。第二次直接在新词流上拆分 `3`。引入新 ID `4, 5` 使词表扩至 6。暂存期间的等长替换可原地写入，变长替换在首次命中时才分配输出，并整段复制未改写的区间。未命中时返回 0；两侧相同时只统计非重叠匹配次数。
3. **重建与保存。** 示例中首次需要新索引的操作是 `save()`。`Session::fitted()` 对连续两次编辑只重建一次索引，从同一先验重新校准全部 408 个门控。此时 `save(path)` 会写出含缓存参数的完整 `.agm` 文件；`save(path, cache=False)` 只写基座。
4. **加载模型。** `load()` 以只读内存映射（`mmap`）访问大数组，映射成功后立即关闭文件描述符，检查文件布局并重建派生表，恢复 `FittedState`。若文件只含基座，打分、预测或生成时，只有启用 `cache=True` 且预测位置有非空前缀才需补齐缓存门控。读取 `cache_params` 或指定 `save(path, cache=True)` 也会触发补齐。模型从通用先验出发扫描文件内的训练语料，只取校准结果中的 324 个缓存门控。

### 1.1 Python 接口与 C 绑定

| 文件 | 入口 | 职责 |
| :--- | :--- | :--- |
| [`__init__.py`](../any_gram/__init__.py) | `AnyGram`, `MAX_VOCAB`, `__version__` | 定义包的公开名称，词表大小上限为 $`2^{23}-1`$。 |
| [`core.py`](../any_gram/core.py) | `AnyGram` | `_pack()` 将文档整理成连续的 token ID 和篇长数组（迭代器逐篇复制快照，预打包的 `(flat, lens)` 支持零拷贝视图）；`AnyGram` 校验参数，独占原生句柄，拒绝 `copy.copy()` 与 `copy.deepcopy()`。 |
| [`_binding.py`](../any_gram/_binding.py) | `library()` | 按需 4 路并行编译或载入共享库，用 `ctypes` 绑定 C 接口，转换错误信息。 |
| [`_core.cpp`](../any_gram/_core.cpp) | `ag_new` 等 | 单文件 C++17 引擎。句柄指向 `Session`，由它管理语料、索引、门控参数与训练分数缓存。 |

`bits(docs)` 与 `train_bits()` 共用 `ag_bits`。前者传入篇长指针，经 `em_tree_eval_bits` 打分；后者传空指针，进入 `Session::training`，按阶数、`loo`、`cache` 的组合查训练总分缓存，未命中时调用 `em_tree_train_bits`。

训练总分的缓存键为 `4 * key_order + 2 * use_cache + (loo >= 0)`。设最长文档长度为 $`L`$，超过 $`L`$ 的有限阶共享 `key_order = L + 1`，无穷阶单独使用 `0`，以区分两种遍历的浮点归约次序。若 $`L \le 1`$，所有文档的前缀都为空，`use_cache` 统一取 0。反复计时同一次 `train_bits()` 时，后续调用只测量查表开销。

`ag_bits` 和 `ag_delta_bits` 接受 `double` 类型的有限阈值 `loo <= 1`。负数关闭扣减。训练集打分与微扰已知训练文档，只需判断阈值的符号。对外部查询，`find_exact_doc_t` 先检查文首、文末边界。若未整篇命中，`Overlap` 用无穷阶游标收集唯一匹配区间，独立于打分阶数。见[算法原理 §5.4](algorithm.md#54-外部文档的重叠率阈值)。

无穷阶且阈值为正时，程序在计算完整训练集分数的同时收集区间。若所有区间的并集覆盖率低于阈值，直接返回该分数。否则用 `doc_starts` 定位各区间的来源，按篇计算覆盖率。命中时为整篇来源文档建立 `ExclTable`，从空前缀缓存重新给查询打分。有限阶或阈值为零时先定位来源，再打分。

每个工作线程可复用上一次扣减表，条件是来源区间非空、边界相同且查询首词相同。高阶模型仅在篇首使用经验词频，因此建表时只需统计查询首词在来源文档中的次数；一阶模型保留完整词频表。对于有限阶顶层，扣减表中的行达到 16 个不同后继时建立哈希索引，避免插入和查找时反复遍历长链表。

### 1.2 源码索引

下表的编号对应 [`_core.cpp`](../any_gram/_core.cpp) 文件头的 Section Map。[文档检查脚本](../tests/check_docs.py)核对区段目录、正文标题与文档引用。

| 区段 | 职责与主要符号 |
| :--- | :--- |
| `[1]` | 基础数学与并行原语：`token_bits`、线程池、锁、`BigAlloc`、`ZeroBuf`、`AgMallocTuner`、`ag_trim_heap()` |
| `[1b]` | 模型文件段表 I/O 与基础容器：`kEdgeLayout`、`select_edge_mode`、`ModelHeader`、`XXH64`、`MMapFile`、`CompactArr`、`RankBits`、`Documents` |
| `[2]` | 并行仅重复后缀索引：`EdgeStore`、`FlatNode`、`ColdNode12`/`ColdNode16W`、`Pair2Store`、`PackedRep`、`PackedPos<5>`/`PackedPos<6>`、`parallel_sa_lcp_bwt`、`count_suffix_states`、`fill_suffix_tree`、`build_hld`、`build_weiner_links` |
| `[3]` | 84 参数 4 分档折扣索引与基座辅助函数：`Discounts` |
| `[4]` | 在线文档前缀缓存：`PatriciaTrie`、`TrieCursor` 及 Turbo 微扰桥接辅助结构 |
| `[4b]` | `namespace gated`：408 个门控的参数布局、`kSchemaTag`、通用 16 位先验 `kInitU16`、`eval_token`、`eval_ord1_cache` 与投影不动点更新 `update` |
| `[5]` | `ModelBase` 与 `CompactModel<IdxT>`：`[5.1]` 紧凑布局、`[5.2]` `EdgeAccel`、`[5.3]` 节点与边访问器、`[5.4]` `ExclTable`/`Cursor`、`[5.5]` LOO 遍历与 `raw_buckets`、`[5.6]` 打分辅助函数、`[5.7]` 采样与前缀游标、`[5.8]` 门控校准与打分、`[5.9]` 预测与生成、`[5.10]` 语料改写、存取与热冷重排、`[5.11]` `build_model` |
| `[6]` | 批量微扰：`[6.1]` `Unigram`、行与边的累加槽、`TaggedSink`、`FastWriteCache`；`[6.2]` 至 `[6.7]` `PerturbTurboBase<IdxT>` 的共享状态、查边、桥接与全局结算；`[6.8]` `PerturbTurboEngine<IdxT>` 的逐词计算与局部扫描；`[6.9]` 缓存扫描、`BigramDeltaEngine`、`dispatch_unigram_cache_gains` 与 `AG_PART` 显式实例化切分 |
| `[7]` | `Session` 状态机（`std::variant<FittedState, PendingWords>`）、`build_index`、`load_model_dispatch`、拟合流程与 `extern "C"` 接口 |

## 2. 索引结构与内存布局

设有 $`D`$ 篇文档、$`N`$ 个 token，词表大小为 $`V`$。索引用 `SEP = V` 隔开文档，首尾也各放一个 `SEP`。非空语料的符号数为 $`M=N+D+1`$，例如 `[[0, 1], [2]]` 编成 `SEP 0 1 SEP 2 SEP`。`doc_starts` 存分隔符的位置 `0, 3, 5`。若所有文档都为空，专用分支令 $`M=0`$，各篇起点均为 0。

### 2.1 状态编号与寻址

结束位置集合相同的串共享一个状态（[算法原理 §3](algorithm.md#3-线性空间索引与区间望远镜跳跃)）。记 `S = n_states`（显式节点数，含根），`H = n_hot`，`P = n_pair2`，`L = leaf_base = S + P`。目标状态编号 `dst` 所属的区间决定其记录的存储位置。

| 编号区间 | 类型 | 每项字节（32 / 64 位索引） | 取值方式 |
| :--- | :--- | ---: | :--- |
| `[0, H)` | 热节点 `FlatNode` | 24 / 32 | 根为 0。其余为未压入冷段的重复状态。数组末尾另有一个哨兵，给最后一行出边定界。 |
| `[H, S)` | 冷节点 `ColdNode12` / `ColdNode16W` | 12 / 16 | 按 `dst - H` 取记录。 |
| `[S, L)` | 双现状态 `Pair2` | 8 / 8–10 | `pair2.get(dst - S)` 给出两个结束位置，按需查看其邻词。 |
| `[L, L + M)` | 隐式叶子 | 0 / 0 | `dst - L` 就是语料位置，无须另存节点。 |

**紧凑 `Pair2Store`。** `Pair2Store` 按语料长度 $`M`$ 为整张位置对表选择统一位宽，消除 32 位升至 64 位索引时双现表体积直接翻倍的开销。每个结束位置位于 $`[0, M)`$：

- 当 $`M \le 2^{32}`$ 时，每位置占 32 位，合编为 **8 字节**；
- 当 $`2^{32} \lt M \le 2^{36}`$ 时，每位置占 36 位，合编为 **9 字节**；
- 当 $`2^{36} \lt M \le 2^{40}`$ 时，每位置占 40 位，合编为 **10 字节**。

第一个位置放在低位，段目录的 `elem_bytes` 记录位宽。例如 $`M=7{,}000{,}000{,}000`$ 时，新建模型中每个位置对占 9 字节。64 位索引还可加载两个 `uint64_t` 构成的 16 字节位置对，重存时沿用原宽度。

**32 位与 64 位索引的自动升宽。** `build_index` 按各字段的实际值域选择索引宽度，而非仅按语料体积粗略切换。非空语料满足 `M <= kNarrowLengthMax`（即 $`2^{31}-1`$）时，优先尝试 32 位 `build_model<uint32_t>`；构建过程中若任意字段超出下表阈值，构造器置位溢出标记，`build_index` 自动释放并重试 64 位 `build_model<uint64_t>`。

| 构建条件 | 32 位索引（`uint32_t`） | 64 位索引（`uint64_t`） |
| :--- | :--- | :--- |
| 含分隔符语料长度 $`M`$ | $`M \le \mathrm{kNarrowLengthMax} = 2^{31}-1`$ | $`M \lt 2^{40}`$ |
| 显式节点数 $`S`$ | $`S \lt 2^{30}`$ | $`S \lt 2^{40}`$ |
| 单符号频次（含 `SEP`）与非根节点频次 | 小于 `kNarrowOccLimit`（$`2^{30}`$） | 64 位计数字段配合 64 位溢出表 |
| 边表条目数、内联边数 | 各至多 `INT32_MAX` | 各小于 $`2^{40}`$ |
| 目标编号区间上界（不含） | `L + M <= UINT32_MAX` | $`L + M \lt 2^{40}`$ |

其中 `SEP` 的频次为 $`D+1`$。总长 $`M`$ 可以达到或超过 $`2^{30}`$，只要各个字段分别满足 32 位索引的值域约束即可继续使用紧凑的 32 位表示。

### 2.2 热节点与冷节点编码

`occ` 是出现次数，`len` 是该状态代表的最长串长度，`cstar` 是该串不同左邻的数量。`tot_cs` 汇总非 `SEP` 后继的续接计数；其中计数等于 2 和至少为 3 的后继数分别记为 `b1`、`b2`。由非 `SEP` 出度减去两者，就得到计数为 1 的后继数。

**32 位索引的热节点。** `FlatNode<uint32_t>` 按 4 字节对齐。其 24 字节分配如下：

| 偏移 | 字段 | 解释 |
| ---: | :--- | :--- |
| `0..7` | `edge_begin`, `link` | 出边起点、后缀链接，各 4 B |
| `8..11` | `occ_flags` | 第 31 位 `has_sep`，第 30 位 `is_inl`，低 30 位 `occ` |
| `12..15` | `len16`, `cstar16` | 各 2 B |
| `16..23` | `full` 或 `inl` | 普通行：`tot_cs` 4 B，`b1_16`、`b2_16` 各 2 B。内联行：边占 6 B，`tot_cs16` 占 2 B。 |

`len16`、`cstar16`、`b1_16`、`b2_16` 遇到 `0xFFFF`，按键 `4 * v + field` 查有序溢出表 `OvTable`。其中 `v` 为节点号，`field` 按上述顺序取 0 至 3。根节点的频次为 `corpus_len`。当 $`M \ge 2^{30}`$ 时，根节点的 `occ_flags` 置零，读取频次时直接使用 `corpus_len`。

**64 位索引的热节点。** `FlatNode<uint64_t>` 占 32 字节，按 8 字节对齐。

| 偏移 | 字段 | 解释 |
| ---: | :--- | :--- |
| `0..7` | `edge_begin` | 出边起点，8 B |
| `8..11` | `link_p1` | 后缀链接加 1 后的低 32 位 |
| `12..15` | `occ_flags` | 标志位与 32 位索引相同，低 30 位全为 1 时查溢出表 |
| `16..19` | `len16`, `cstar16` | 各 2 B |
| `20..23` | `tot_cs32` | 续接计数之和，`0xFFFFFFFF` 表示溢出 |
| `24..31` | `full` 或 `inline_td` | 普通行：`b1_16`、`b2_16` 各 2 B，补齐 4 B。内联行：单条边占 8 B。 |

64 位索引中，热节点与冷节点均将后缀链接加 1 后存储，编码值为 0 表示无链接。当 `S > UINT32_MAX` 时，另用 `link_hi` 数组为每个显式节点存储高 8 位。此时节点 `v` 的完整编码值为 `link_p1 + (uint64_t(link_hi[v]) << 32)`。

溢出表的键和值均为 64 位。键为 `8 * v + field`，字段 0 至 3 与 32 位索引相同，字段 4、5 分别表示 `occ` 和 `tot_cs`。

**32 位索引的冷节点。** `repack_hot_nodes` 将长度为 2 至 128、出现 3 至 15 次且 `1 <= cstar <= occ` 的节点列为候选。普通行还要求边数和 `tot_cs` 各至多 15，`b1`、`b2` 各至多 7；内联行要求无 `SEP` 边且 `tot_cs == cstar`。满足条件时，只需三个 32 位字：`link`、`w0` 和 `w1`。普通行的 `w0` 存出边起点；内联行用 `w0` 和 `w1` 的低 16 位共同存一条边。

| `w1` 位段 | 位数 | 常规态（`is_inl = 0`） | 内联单边态（`is_inl = 1`） |
| :--- | ---: | :--- | :--- |
| `31` | 1 | `is_inl = 0` | `is_inl = 1` |
| `30..24` | 7 | `len - 1` | `len - 1` |
| `23..20` | 4 | `occ` | `occ` |
| `19..16` | 4 | `cstar`（$`1 \dots 15`$） | `cstar`（且 `tot_cs == cstar`） |
| `15` | 1 | `has_sep` | `w1[15..0]` 与 `w0` 拼成 48 位槽 |
| `14..11` | 4 | `edge_cnt`（出边数 $`0 \dots 15`$，`w0` 为 `edge_begin`） | 同上 |
| `10..7` | 4 | `tot_cs`（$`0 \dots 15`$） | 同上 |
| `6..4` / `3..1` / `0` | 3 / 3 / 1 | `b1`（$`0 \dots 7`$）/ `b2`（$`0 \dots 7`$）/ 保留 `0` | 同上 |

**64 位索引的冷节点。** `ColdNode16W` 占 16 字节，适用于长度为 2 至 256、出现 3 至 63 次且 `1 <= cstar <= occ` 的节点。前两个 32 位字分别存 `link_p1` 和 `meta`。`meta` 从高位到低位依次存 `is_inl`（1 位）、`has_sep`（1 位）、`len - 1`（8 位）、`occ`、`cstar`、边表中的出边数（各 6 位）和 4 个保留位。后 8 字节分两种情况：

- 普通行存 `edge_off`（4 B）、`tot_cs`（2 B）、`b1` 和 `b2`（各 1 B）。每 65,536 个冷节点共享一个 64 位基址。第 `i` 个冷节点的出边起点为 `cold_edge_base[i >> 16] + edge_off`。
- 内联行存 `inline_td`，要求 `tot_cs == cstar`，无 `SEP` 边，在边表中的出边数为 0。

### 2.3 边表格式与位宽选择

`EdgeStore` 将每个节点的出边按 token ID 排序。默认至多 12 条时顺序查找，更长的行用二分查找。若只有一条边、标签不是 `SEP`，且边与计数都放得下，就可以把它直接写入节点。32 位节点的内联槽只有 6 B，支持每边 5 或 6 字节的布局。

全部 9 种边表布局由 `[1b]` 的描述符表 `kEdgeLayout` 统一驱动（每项记录 `width`、`dst_bits`、`lsh`、`s_key`、`dmask`、`vmask`），读写与二分查边均通过该表完成位解包。令 $`B=L+M`$，所有目标编号都小于 $`B`$。`select_edge_mode(V, B)` 从上到下选第一个满足条件的编码，其中 `tok` 位于高位，`dst` 位于低位。

| `EdgeMode` | 编号 | 字节/边 | `tok` / `dst` 位宽 | 条件 |
| :--- | ---: | ---: | :--- | :--- |
| `Pack10_30` | 3 | 5 | 10 / 30 | $`V \lt 1024`$ 且 $`B \le 2^{30}`$ |
| `Pack20_28` | 1 | 6 | 20 / 28 | $`V \lt 2^{20}`$ 且 $`B \le 2^{28}`$ |
| `Pack16_32` | 2 | 6 | 16 / 32 | $`V \lt 65536`$ 且 $`B \le 2^{32}`$ |
| `Pack17_31` | 8 | 6 | 17 / 31 | $`V \lt 2^{17}`$ 且 $`B \le 2^{31}`$ |
| `Pack15_33` | 4 | 6 | 15 / 33 | $`V \lt 2^{15}`$ 且 $`B \le 2^{33}`$ |
| `Pack10_38` | 7 | 6 | 10 / 38 | $`V \lt 2^{10}`$ 且 $`B \le 2^{38}`$ |
| `Pack16_40` | 5 | 7 | 16 / 40 | $`V \lt 2^{16}`$ 且 $`B \le 2^{40}`$ |
| `Pack20_36` | 6 | 7 | 20 / 36 | $`V \lt 2^{20}`$ 且 $`B \le 2^{36}`$ |
| `Raw8` | 0 | 8 | 32 / 32 或 24 / 40 | 其余情况，分别对应 32 位、64 位索引 |

例如 $`V=50{,}000`$ 时，若 $`B=2^{28}`$，优先选 `Pack20_28`；若再多一个编号，就用 `Pack16_32`。两者仍是每边 6 B。按上述优先级，`Pack17_31` 实际覆盖 $`2^{16}\le V\lt 2^{17}`$ 且 $`2^{28}\lt B\le 2^{31}`$ 的区间，32 位节点也能内联符合条件的单边。压缩边表每次以非对齐方式读取 8 B 再用掩码取值，为了安全读取最后一条边，**整张非空表**按每边 5、6、7 字节分别在表尾补 3、2、1 B（`edge_pad_bytes`）。

### 2.4 语料编码与位置索引

`CompactSeq` 同时编码普通 token 和 `SEP`。当 $`V=256`$ 时，非空语料只有在存在未使用的字节值可表示分隔符时，才能将每个符号存为一个字节。表中每符号开销忽略位图末尾的整字对齐。

| Mode | 存储数组 | 单符号字节 | 适用范围（含 `SEP`） | `SEP` 处理方式 |
| ---: | :--- | ---: | :--- | :--- |
| `0` | `d8`（`uint8_t[M]`） | 1.00 B | $`V \le 255`$（含 `SEP` $`\le 255`$） | 直接以数值 `V` 存入 `d8` |
| `5` | `d8`（`uint8_t[M]`） | **1.00 B** | $`V = 256`$ 且存在未出现字节 `sep_code` | 将 `SEP = 256` 映射为未用字节 `sep_code`，读取时还原 |
| `2` | `d16`（`uint16_t[M]`） | 2.00 B | $`256 \le V \le 65535`$（无 Mode 5 条件） | 直接存入 `d16` |
| `3` | `d16` + `hi1`（`uint64_t[(M+63)/64]`） | **2.125 B** | $`65536 \le V \le 131071`$ | 低 16 位存 `d16`，第 17 位压缩在每 64 词 1 字的位图 `hi1` |
| `4` | `d16` + `hi8`（`uint8_t[M]`） | 3.00 B | $`131072 \le V \lt 2^{23}`$ | 低 16 位存 `d16`，高 8 位存 `hi8`（24-bit 完整覆盖） |

把一张长度为 $`M`$ 的位图所需字节记作 $`Q=8\lceil M/64\rceil`$。例如 Mode 3 的精确容量是 $`2M+Q`$ 字节。`V = 256` 且所有文档都为空时，按词表选 Mode 2，数组长度为 0。

另有两张**按位置查状态**的辅助表：`PackedRep` 记录每个语料位置的代表状态，`P2BitSet` 标记与双现状态相关的位置，用于加速留一扫描。第一遍 `count_suffix_states` 得到精确的 `S_rep = chunk_base.back()` 后，`build_model` 在 `fill_suffix_tree` 前用 `PackedRep::est_bytes(M, S_rep)` 估算两张表的总字节数（已含 P2 位图）：

| 条件 | 估算 | 构成 |
| :--- | ---: | :--- |
| 32 位且 $`S \le 2^{24}`$ | $`3M+Q`$ | 每项低 16 位和高 8 位，另加一张位图 |
| 32 位且 $`2^{24} \lt S \le 2^{25}`$ | $`3M+2Q`$ | 第 25 位再用一张位图 |
| 其余 | `sizeof(IdxT) * M + Q` | 全宽编号和一张位图 |

完整构建按以下预算决定是否建立这两张表，有限阶微扰的轻量构建则省略两张表。省略时 `fill_suffix_tree` 跳过 P2 位图分配及原子置位，构树所需的双现信息仍照常记录。

- **常驻预算（$`\le 256`$ MiB）**：两张表总估算不超过 256 MiB 时，`build_weiner_links` 直接写入 `rep_at_pos` 并在校准后常驻内存。无穷阶快速留一微扰采用稀疏布局时可继续复用常驻位置表，采用稠密布局时扫描完语料即释放以腾出内存（见 §4.2）。
- **一次性暂态表 `transient_rep`（$`256\dots 2048`$ MiB）**：在完整 `fit()`（非轻量构建）中，若总估算超过 256 MiB 且不超过 2048 MiB，`build_model` 设置 `m->transient_rep = true`，由 `build_weiner_links` 一次散射写入 `rep_at_pos`，使随后的单遍校准省去重复状态回放。校准完成后，拟合流程立即调用 `release_transient_rep()`（释放位置表与位图并调用 `ag_trim_heap()`）将内存归还操作系统。估算超过 2048 MiB 或从文件加载时，相关遍历按批动态计算匹配状态。

这项预算仅控制位置查找表，`cache=True` 控制的是**文档前缀缓存**；位置表本身绝不写入 `.agm` 文件。

## 3. 索引构建与单遍投影不动点校准

### 3.1 低峰值构建流程

`[5.11]` 中的 `build_model` 按以下四个阶段构建索引。每个阶段尽量复用前一阶段的数组，在数据用完后立即归还内存。

1. **紧缩后缀排序（`SaElemT` / `PackedPos<5>`）。** 反转含分隔符的词流，使原串的公共后缀变成公共前缀。`parallel_sa_lcp_bwt` 对反转流排序，得到 `sa`、`lcp` 和 `bwt`。在 64 位索引下，后缀数组元素使用 5 字节的 `PackedPos<5>`（`SaElemT<uint64_t>`，完整覆盖 $`\lt 2^{40}`$ 语料长度），相比 8 字节 `uint64_t` 节省 37.5% 内存。
2. **两遍建树。** `scan_suffix_states<CountOnly>` 用单调栈遍历后缀。第一遍 `count_suffix_states` 按首符号分桶，并行统计状态数，确定各桶偏移 `chunk_base` 和最大树深 `max_depth`。第二遍 `fill_suffix_tree` 将 `st_link` 与状态属性直接填入预分配的数组，复用 `lcp` 缓冲区存放 `leaf_parent`。临时 `CompactArr` 中，`st_len` 和 `st_occ` 的主数组用 `uint16_t`；`st_cstar` 在 `V <= 512` 时用 `uint8_t`（如 `byte96M`），否则用 `uint16_t`。超界项存入有序溢出表 `OvTable`。
3. **3 数组就地重链剖分（`build_hld`）。** 当 `max_depth > 512` 时，`build_hld` 仅为深树构建用于最近公共祖先查询的重链剖分。实现先在 `hld_top` 中就地统计子节点度数，配合 `sz` 与 `heavy` 共 3 个数组自底向上求子树规模与重儿子，随即释放 `sz` 再写入链顶编号。
4. **正向转移恢复与紧缩重排（`PackedPos<6>` + `perm32`）。** `build_weiner_links` 用 `EdgeHeadT<IdxT>` 记录每个显式状态的出边写游标：64 位索引下为 6 字节 `PackedPos<6>`，并将内联标志 `kInlineBit` 置在 bit 40（`1ULL << 40`），在 6 字节内保留完整的 $`\lt 2^{40}`$ 目标编号空间。若命中常驻或一次性 `transient_rep`（$`\le 2048`$ MiB）预算，该阶段顺带一次散射写入位置表；完成后立即释放 `sa`、`lcp_as_lp` 与 `b_off`。随后的 `repack_hot_nodes` 分离热节点与冷节点并重映射全部引用：只要显式节点数 $`S \le 2^{32}-1`$（即便在 64 位索引下也是常态），重排映射即采用 4 字节 `perm32`（`uint32_t`）而非 8 字节，并按页调用 `madvise(MADV_DONTNEED)` 逐段归还已消耗的旧数组页。

### 3.2 单遍投影不动点校准

索引建成后，`fit()` 通过 `[5.8]` 的文档级留一扫描累积归因量，再由 `[4b]` 的 `gated::update` 一次更新所有坐标。

**参数布局。** `cfg_.p` 统一保存 408 个门控坐标，取值均在开区间 $`(0, 1)`$。按存储分为 **84 个基座门控和 324 个缓存门控**；按校准目标，前 397 个用于带缓存的无穷阶模型，后 11 个用于独立的一阶缓存。

| 分段 | 偏移 | 数量 | 含义与分桶结构 |
| :--- | ---: | ---: | :--- |
| 基座折扣门控 | `0..83` | `84` | `7` 阶（$`2\dots 7`$ 及 $`\ge 8`$）$`\times 4`$ 续接分档 $`\times 3`$ 频次档（`base_params` 按 `x * (1 + j % 3)` 还原为折扣值） |
| 高阶前缀缓存门控 | `84..396` | `313` | `24` 个词频混合门控 $`\pi_0`$（4 $`b_{\text{ref}}`$ 档 $`\times`$ 6 `u0` 档）+ `5` 个词频超额门控 $`\phi_0`$ + `280` 个后缀缓存门控 $`\pi_{\text{suf}}`$（5 个倍频深度带 $`\times`$ 7 $`b_{\text{ref}}`$ 档 $`\times`$ 8 `(Z, U)` 档）+ `4` 个近因门控 $`\psi_{\text{rec}}`$ |
| 独立一阶缓存门控 | `397..407` | `11` | `order=1, cache=True` 专用：`6` 个 $`\pi_0^{(1)}`$（`u0` 档 `0..5`）+ `5` 个 $`\phi_0^{(1)}`$（`u0` 档 `1..5`），与高阶解耦 |

编译期内置的通用先验表 `kInitU16` 含 408 个 16 位整数，共 816 字节。各项经 `default_param(j) = clip_coord(j, (kInitU16[j] + 0.5) / 65536)` 解码，同时作为单遍投影不动点校准的求值起点与居中 Beta 先验中心 `center[j]`。

**单遍全语料 LOO 扫描。** `em_tree_loo_estep` 将至少含两个 token 的文档按 `(长度降序, 文档号升序)` 排序后并行遍历一次。处理文档 $`d`$ 时，基座统计扣除整篇 $`d`$，缓存只读取当前词之前的篇内前缀。文首词用于初始化缓存，从第二个词开始同时计算两套归因：无穷阶从留一续接分布出发，一阶从留一词频分布出发。

1. **逐词归因。** `walk_loo_rep_step` 收集留一后缀链统计，`doc_cache::State` 同步推进前缀树。`gated::eval_token<true>` 为 397 个无穷阶联合门控反向累加 `A[j], B[j]`，`gated::eval_ord1_cache<true>` 在同一次扫描中为 11 个独立的一阶缓存门控累加归因。二元门控先消去两支的公共概率质量，按差值的符号将净贡献计入 `A` 或 `B`。
2. **完整隐式区间。** 对 $`\ge 8`$ 阶共享门控 $`x_8`$ 的均匀尾段，按实际长度 $`n`$ 计算 $`x_8^n`$。`k_tail_table = 64` 只是 `tail_pow` 和 `geom_minus_nxn` 的预计算上限；长段用 `pow` 求幂，`Cfg::accum_tail` 用 `expm1` 和 `log1p` 求几何和。参考回退质量、预测计划和微扰的移位层也使用完整区间。
3. **极小概率。** `eval_token<true>` 反传时若当前概率低于 $`2^{-900}`$，先利用 $`\log(gp)=\log g+\log p`$ 逐层剥离纯未命中的回退因子。每个缓存未命中门控向 `B` 贡献 1，显式行按各档折扣质量占比分摊，连续 $`n`$ 层共享的尾部门控贡献 $`n`$。概率恢复到安全范围后再用倒数反传，即使前向结果已下溢为零也能保留归因。

**一次投影不动点更新。** 各线程的 `gated::Acc` 以 `long double` 汇总。`gated::update` 在同一个循环中对 408 个坐标加入居中 Beta 先验并投影到各自的取值区间：

$$
p_j^{\mathrm{new}} = \mathrm{clip}_j\left(\frac{B_j + \kappa c_j}{A_j + B_j + \kappa}\right), \qquad \kappa = 2.
$$

没有归因的桶取先验中心 $`c_j`$。每次 `fit()` 或 `replace()` 后的重建都从 $`c`$ 出发，只做这一步（`kCalibSteps = 1`）。归因在更新前计算，同时更新全部门控既不保证联合目标单调不降，也不保证新参数达到驻点。浮点归约次序可能影响末位。

**文档前缀缓存。** `State::longest` 保存当前篇内最长匹配深度。`walk_and_update_trie` 在写入新词前读取其后继计数，由[最长匹配递推](algorithm.md#61-分层门控缓存结构324-参数)确定下一位置的深度，有限阶 $`n`$ 时截至 $`n-1`$。遍历 `PatriciaTrie` 时，每条压缩边只需查找首个 token，直接取边界深度与 `longest` 的较小值作为命中终点。工作区按实际路径段数和门控步数增长，在线程内复用。长复制片段可跨过整条压缩边；若短周期串在每个深度都形成显式节点，整篇最坏仍需二次时间。

单个后继内联，多个后继用链表。不同后继数达到 16（`kIndexAt`）时，节点在树边共用的 `edge` 哈希表中建立后继索引：键的最高位（bit 63）置 1 表示后继，置 0 表示树边。后继键的其余部分由稳定的行号和 token ID 组成。

`prepare_em_tree_query` 根据本次查询可达的最长前文准备工作区。若所有目标都在文首，前缀为空，直接使用一阶词频分布。有限阶 $`n \ge 2`$ 仅在最长前文达到 $`n-1`$ 时为顶层原始计数分配 `raw_buckets` 槽位。`gen()` 以前缀长度加上 `max_tokens - 1` 作为前文长度上界。

## 4. 查询与批量微扰

### 4.1 单词打分与全词表预测

`bits()` 已知每个位置的目标词，只需查找它的概率；`ntp()` 则要返回全部 $`V`$ 个概率。两者都从 `Cursor` 所指的匹配状态出发，但后者可以把所有候选词共享的回退与缓存门控系数预先算好。

有限阶的顶层需要把后继按原始频次分成三档。`raw_buckets` 直接读目标编号：叶子出现一次，位置对出现两次，其余非根显式节点至少出现三次，统计时跳过分隔符。对至少有 16 个后继的行，用首边偏移除以 16 取整作为槽号：这样的行互不重叠，起点至少相距 16 条边，因此槽号唯一。若边表有 $`E`$ 项，`ZeroBuf` 为此预留 $`\lfloor E/16\rfloor`$ 个零初始化槽。每槽用 8 字节保存两个档的词数，第三档由出度相减得到。各有限阶共享这些整数；多个线程即使同时首次访问同一行，也会原子地写入相同的一对计数。

1. `em_tree_next_probs` 检查前缀并调用 `prepare_em_tree_query`。对 $`n \ge 2`$ 的有限阶，基座游标只需推进最后 $`n-1`$ 个词；前缀缓存仍需读完整篇前缀。
2. `build_em_base_plan` 沿回退链收集各层权重、双现与叶子贡献、最终留给一阶基底的质量以及参考回退质量 $`b_{\mathrm{ref}}`$。启用前缀缓存时，`prepare_em_cache_plan` 沿 `PatriciaTrie` 计算各级串行门控权重。
3. `em_tree_predict_next_probs` 通过 `apply_em_base_plan` 写出稠密一阶基底并叠加稀疏后继，再按需经 `apply_em_cache_sparse` 叠加前缀缓存分布。返回数组本身需要 $`O(V)`$ 次写入，另有前缀读取、回退链与出边遍历成本。若高阶预测的概率下界可能低于 `double` 的最小正规数，`expand_em_plans` 改用 `LogMass` 在对数域重新展开。`ntp()` 返回时再取指数，以最小正 `double` 次正规数为下限。

`em_tree_generate`（`gen()`）在一次原生调用中复用游标、历史和概率缓冲。无缓存的一阶贪心生成每步使用同一个词频分布，只查一次最大值；其余情况逐步计算完整分布。`temperature=0` 时取最大概率，平局选最小 ID。正温度按 $`p^{1/T}`$ 采样；常规路径在 $`T\ne 1`$ 时先用最大概率缩放。对数域路径直接以 $`\exp((\log p_i-\max_j\log p_j)/T)`$ 为权重，避免高温下丢失原本极小的概率差异。命中 `eos_token` 时，返回序列包含这个词。

### 4.2 批量微扰的共享计算

`delta_bits()` 按输入顺序依次写入每条规则的左、右两侧，得到连续的词 ID 数组和起止偏移表。例如 `[([3], [1, 2]), ([4], [2, 1])]` 对应 `ids = [3, 1, 2, 4, 2, 1]`、`offsets = [0, 1, 3, 4, 6]`。C++ 的 `Rule` 在本次调用期间直接借用这些区间。`Batch` 对规则去重并记录写回槽位；对可批量计算的拆分，`CandidateIndex` 直接引用右侧序列。

`exact=False` 时，`Session::delta_bits` 按阶数、`loo`、`cache` 和规则形状选择快速路径；这些路径复用原模型已校准的门控。完整条件见[替换微扰 §1.4](perturbation.md#14-批量规则的计算路径)。

1. **无穷阶批量微扰（`PerturbTurboEngine<IdxT>`）。** `order='inf'` 时，32 位和 64 位索引使用同一模板。`loo >= 0` 时支持基座和带缓存的查询；`loo < 0` 时要求前缀缓存生效。仅当 `n_states >= 4096` 且 $`24K \lt V`$（$`K`$ 为去重后的有效候选数）时采用稀疏布局，其余情况采用稠密布局。
   - **累加精度。** 稠密布局下，低频行与边采用紧凑槽（`RowGradF` 28 B、`EdgeSlot12` 12 B）。`TaggedSink<LoT, HiT>` 将带标记的高频行和边重定向到双精度热表：`hi_row_grad` 存 `RowGradD`，`hi_n3_slot` 存 `EdgeSlotD`。稀疏布局下，全部活跃项直接写入双精度热表。
2. **二阶共享计数（`BigramDeltaEngine<IdxT>`）。** `order=2` 且含分隔符的训练流长度 $`M \le 2^{25}`$ 时，词表内规则共享原语料的一阶和二阶计数，省去后缀数组重建。每条规则只改写命中篇并累加计数差，再用更新后的计数和原门控给**所有非空文档**重打分。未命中篇沿用原词流，其预测概率也可能随全局计数变化。
3. **有限阶轻量索引。** 对 `order >= 3` 的词表内规则，以及训练流超出二阶共享表长度上限的词表内二阶规则，逐条改写语料，构建轻量索引，使用原模型的门控计算改写后的分数。
4. **独立 11 门控一阶缓存路径（`dispatch_unigram_cache_gains`）。** 对 `order == 1, cache=True` 的词表内单 token 拆分（长度 2–256），固定 11 个一阶缓存门控，用矩近似估计增量。留一时对命中篇和篇长占总词数至少 $`1/32`$ 的未命中篇按实际留一折修正；较短的未命中篇沿用全局分母。该比例仅用于选择修正范围，不是增量误差界。`order == 1, cache=False` 则直接走 `Unigram::dispatch_loo` / `Unigram::gain_no_loo` 精确计数公式。

除关闭前缀缓存的一阶计数公式外，当 `exact=True` 或没有可用的快速路径时，引擎对每条规则改写语料副本、完整重建索引并从通用 16 位先验重校准。线程池只在一层分配工作：若并发规则数较少且单次重建语料足够大，则串行处理各条规则、把整个线程池交给每次重建；否则将不同规则分给不同线程并行处理。

对于无穷阶批量拆分，许多规则会查同一条边、经过相同的回退路径，或向同一统计量写入贡献。下面四个结构分别减少这些重复工作：

| 加速器 | 所在区段 | 作用机制 |
| :--- | :--- | :--- |
| `EdgeAccel` | `[5.2]` | 高频一阶转移可直接查表，位图可排除部分未命中；高出度行按桶缩小二分查找范围。 |
| `FastTransCache` | `[6.1]` | 每线程 32,768 个直映槽，按 `(v, tok)` 复用目标状态、长度和续接计数；`batch_trans_ftc` 为批量查找预取数据。 |
| `BridgeBank`、`BridgeMemo` | `[6.4]` | 多线程共享常用的回退桥接结果；线程私有的备忘表减少重复求交。 |
| `FastWriteCache` + `TaggedSink` | `[6.1]` | 先在线程内按双精度合并写入（默认 8,192 槽、每批 256 项），再分条带上锁经 `TaggedSink` 刷入低频紧缩槽或高频 FP64 热表。 |

局部改写与共享统计量的贡献在不同阶段结算。下图对应 `[6.7]` 和 `[6.8]`；各项如何计入比特差，见[替换微扰](perturbation.md)。

![局部扫描记录四类贡献，按共享统计量分三步结算](assets/perturbation_emit_settle.svg)

## 5. 模型文件格式

`save(path, cache=None)` 始终写入基座和语料，参数 `cache` 控制是否附带文档前缀缓存的 324 个门控。**文件含有可还原训练文档的 token 流和边界**，共享文件时应按训练数据管理。

| `cache` | 保存行为 |
| :--- | :--- |
| `None`（默认） | 写出内存中已有的参数。`fit()` 后包含缓存；若加载的是基座文件，缓存参数尚未重建时仍只写基座。 |
| `False` | 本次只写基座，保留内存中的缓存参数。 |
| `True` | 确保写出缓存段。若参数缺失，先用文件内的训练语料和通用 16 位先验做单遍校准，补齐缓存参数。 |

文件从头到尾依次为 **832 B 固定头、段目录、各数据段**。实现直接写出原生结构和数组。以下偏移与 Python 示例按常用小端平台的布局解释，读写两端需要兼容的字节序和结构布局。

### 5.1 固定头 `ModelHeader`（832 B）

| 字节偏移 | 类型 | 字段 | 说明 |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `magic` | 固定魔数 `ANYGRAM2` |
| `8..9` | `uint16_t` | `version` | 格式版本号，固定为 `1` |
| `10` | `uint8_t` | `format_mode` | 布局模式，`0` = `kFormatFlatMmap` |
| `11` | `uint8_t` | `idx_bytes` | 索引宽度：`4`（`uint32_t`）或 `8`（`uint64_t`） |
| `12` | `uint8_t` | `corpus_mode` | `CompactSeq` 编码档位：`0 / 2 / 3 / 4 / 5` |
| `13` | `uint8_t` | `edge_w` | 单条边宽度：`5 / 6 / 7 / 8`（须与 `edge_mode` 一致） |
| `14` | `uint8_t` | `edge_mode` | `EdgeMode`：`0=Raw8, 1=Pack20_28, 2=Pack16_32, 3=Pack10_30, 4=Pack15_33, 5=Pack16_40, 6=Pack20_36, 7=Pack10_38, 8=Pack17_31` |
| `15` | `uint8_t` | `flags` | 8 位特性位图（详见 §5.2） |
| `16..17` | `uint16_t` | `sep_code` | Mode 5 下替代 `SEP=256` 的未用字节码（其余模式为 `0`） |
| `18` | `uint8_t` | `flat_bytes` | `sizeof(FlatNode<IdxT>)`：`24` 或 `32` |
| `19` | `uint8_t` | `node_layout` | 节点布局：`0` 对应 32 位索引，`1` 对应 64 位索引 |
| `20..23` | `uint32_t` | `V` | 词表大小（$`1 \le V \le 2^{23}-1`$） |
| `24..31` | `double` | `eps` | 一阶平滑常量的兼容性标记。加载时须等于 `1e-4`，值不同的模型需重新拟合。 |
| `32..39` | `uint64_t` | `total_tokens` | 训练语料总 token 数 $`N`$ |
| `40..47` | `uint64_t` | `n_docs` | 训练文档数 $`D`$ |
| `48..55` | `uint64_t` | `n_states` | 显式重复状态总数（热节点和冷节点，含根） |
| `56..63` | `uint64_t` | `n_pair2` | 双现状态数（`Pair2` 条目数） |
| `64..71` | `uint64_t` | `corpus_len` | 含 `SEP` 语料总长 $`M`$（非空时恒有 $`M - N = D + 1`$） |
| `72..79` | `uint64_t` | `tot_c1` | 1 阶续接总数 $`\sum_w c^\ast(w)`$ |
| `80..87` | `uint64_t` | `n_inline` | 节点内联单出边状态数 |
| `88..95` | `double` | `loo_inf_bits` | 无穷阶留一总分兼容字段。当前写入器置零，加载时不用于填充 `Session::scores` |
| `96..767` | `double[84]` | `discounts[84]` | 校准后的 84 个归一化基座门控坐标（672 B；`base_params` 按 `g[j] * (1 + j % 3)` 还原折扣） |
| `768..775` | `uint64_t` | `checksum` | 用 `xxHash64` 分块计算的文件校验和（见 §5.4） |
| `776..783` | `uint64_t` | `n_sections` | `SectionEntry` 条目数（`1..256`） |
| `784..791` | `uint64_t` | `reserved64[0]` | 布局标签 `kSchemaTag`：`0x4634303880000001 \| (84 << 20) \| (324 << 8)`，高 32 位编码 `F408`；校验和覆盖此字段 |
| `792..831` | `uint64_t[5]` | `reserved64[1..5]` | 尾部保留区（40 B，全 `0`） |

加载器联合校验魔数 `ANYGRAM2`、`version == 1`、`reserved64[0] == kSchemaTag` 以及 `idx_bytes`、`flat_bytes`、`node_layout` 的一致性；有效的布局组合为 `(4, 24, 0)` 和 `(8, 32, 1)`。

**从 0.1.3 迁移到 0.2.0。** 对于 0.1.3 的 `ANYGRAM1` 文件，使用[转换工具](../tools/convert_v1.py)从第 23 号块读取 `SEP` 分隔的 token 流，重新拟合并保存为 `ANYGRAM2` 后再调用 `load()`。

### 5.2 `flags` 8 位图详解

| 位号 | 常量名 | 掩码 | 含义 |
| ---: | :--- | :--- | :--- |
| `0` | `kFlagHasLooInf` | `0x01` | 当前写入器清零。若置位，加载器仅检查 `loo_inf_bits` 为有限非负值 |
| `1` | `kFlagHasDeg1Inline` | `0x02` | 布局支持单边内联；实际数量见 `n_inline` |
| `2` | `kFlagHasCompactSeq` | `0x04` | 语料流采用 5 档 `CompactSeq` 编码 |
| `3` | `kFlagHasFlat24` | `0x08` | 32 位索引采用 24 B `FlatNode<uint32_t>`（64 位索引清零） |
| `4` | `kFlagHasDocCache` | `0x10` | 包含 Group 2 文档前缀缓存段（`kSecDocCache`，324 个 `double`） |
| `5` | `kFlagHasChecksum` | `0x20` | 头部 `checksum` 有效；`load(..., verify=True)` 强制要求置位 |
| `6` | `kFlagHasColdNodes` | `0x40` | 包含 Group 1 冷节点段（`kSecColdNodes`） |
| `7` | 保留 | `0x80` | 必须为零；置位时加载器拒绝该文件 |

### 5.3 段目录项 `SectionEntry`（24 B）与段标签

每项 `SectionEntry` 依次存 `tag`、`elem_bytes`（各 `uint32_t`）、`count`、`offset`（各 `uint64_t`）。`offset` 从文件起点算起。目录项按 `tag` 严格递增，**每项紧接前一项，整个目录末尾才补齐到 64 B 的倍数**。

`tag = opt * 2**31 + grp * 256 + id`。若读到未知标签，最高位 `opt` 决定加载器能否跳过它：1 可跳过，0 拒绝加载。表中列出 15 种标签，具体文件只包含其中一部分。

| 分组 | `opt` | 段标签（`grp, id`） | 元素类型 / 宽度 | 数量与说明 |
| :--- | :---: | :--- | :--- | :--- |
| Group 0（基座，至多 12 段） | `0` | `kSecFlatNodes` `(0,0)`、`kSecEdges` `(0,1)` | `FlatNode` (24/32 B)、`u8`/`u64` | 热节点（`n_hot + 1`）、压缩/原生边数组 |
| | `0` | `kSecOvIdx` `(0,2)`、`kSecOvVal` `(0,3)` | `IdxT` (4/8 B) | 全局溢出表键与值（非空时成对出现） |
| | `0` | `kSecPair2` `(0,4)` | `Pair2Store`（8/9/10 B，加载时也支持 16 B） | `n_pair2` 个双现状态位置对 |
| | `0` | `kSecCorpusMain` `(0,5)`、`kSecCorpusAux` `(0,6)` | `u8`/`u16`、`u64`/`u8` | `CompactSeq` 主数组与辅助高位（Mode 3/4 存在） |
| | `0` | `kSecRootTrans` `(0,7)`、`kSecRootCs` `(0,8)`、`kSecRootOcc` `(0,9)`、`kSecDocStarts` `(0,10)` | `IdxT`/`u32`/`IdxT`/`IdxT` | 根转移（`V+1`）、1 阶续接与词频（`V`）、文档分隔符位置（`D+1`） |
| | `0` | `kSecLinkHi` `(0,11)` | `u8` (1 B) | 后缀链接编码的高字节，共 `n_states` 项；当且仅当 `n_states > UINT32_MAX` 时存在 |
| Group 1（冷段，至多 2 段） | `0` | `kSecColdNodes` `(1,0)` | `ColdNode12` / `ColdNode16W` (12/16 B) | `n_states - n_hot` 个冷节点（非空时） |
| | `0` | `kSecColdEdgeBase` `(1,1)` | `u64` (8 B) | 64 位索引含冷节点时必需，`ceil((n_states - n_hot) / 65536)` 项 |
| Group 2（缓存，1 段） | `1` | `kSecDocCache` `(2,0)` | `double` (8 B) | **`324` 个 `double`（`2,592` 字节）**：313 个高阶前缀缓存门控 + 11 个独立一阶缓存门控 |

**段的出现条件。** 第 0 组按需写入溢出表、语料高位和后缀链接高位，第 1 组只在有冷节点时出现。唯一可选段 `kSecDocCache` 的标签为 `0x80000200`，目录中该项的存在性应与 `flags` 的 bit 4 一致。段内只存门控参数；每篇文档的词频与后缀统计在查询时从空前缀开始累积。

### 5.4 模型写入与加载校验

1. **写入。** C++ 的 `write_sections_parallel` 在传入路径的同一目录创建临时文件，用 `ftruncate` 设置长度，再将数据切成 32 MiB 的块，由至多 16 个线程调用 `pwrite`。Linux 上按 128 MiB 窗口安排回写。写入和关闭成功后才用 `rename` 原子替换传入路径。Python 的 `save()` 在目标目录下的临时目录中调用 `ag_save`，再用 `Path.replace()` 原子替换最终目标。
2. **默认加载。** `load_model_dispatch` 检查魔数 `ANYGRAM2`、`version == 1`、`reserved64[0] == kSchemaTag`、位宽、布局标志、维度与门控参数边界。`load_from_mmap` 检查段顺序、边界和数组长度，以及文档分隔位置、节点边区间、内联目标和后缀链接等。例如，非根节点必须满足 `len(link(v)) < len(v)`，从而排除后缀链接环。
3. **`verify=True`。** 除上述检查外，要求校验和存在且吻合，并检查各行出边的顺序和取值、所有 `Pair2` 坐标及语料符号范围。`hash_model_parallel` 将头部之后的目录、数据及填充按 1 MiB 分块，带块号计算 `xxHash64`，再将块摘要与 `checksum` 清零的整个 832 B 头部（含 `reserved64[0]` 的 `kSchemaTag`）组合。结果存入头部偏移 768。校验适合排查文件损坏；文件来源仍需可信。

### 5.5 文件大小计算与校验示例

设 $`A(x)=64\lceil x/64\rceil`$，目录中有 $`n`$ 项，第 $`i`$ 段的元素宽度为 $`w_i`$、数量为 $`c_i`$。每段独立补齐，包括末段；空段占 0 B，可与下一段共用起点。于是

$$
\mathrm{bytes}=832+A(24n)+\sum_{i=1}^{n} A(w_i c_i).
$$

下面只读取刚生成文件的头部和目录。以 `0x80000200`（`kSecDocCache`）为例，最高位为 1、组号为 2、组内编号为 0，因此最后一个输出应为 324 个缓存门控的 2,592 B。

```python
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from any_gram import AnyGram

def align64(n):
    return (n + 63) // 64 * 64

EXPECTED_SCHEMA_TAG = (0x46343038 << 32) | 0x80000001 | (84 << 20) | (324 << 8)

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

## 6. 运行环境与资源管理

### 6.1 发布包、本机编译与动态库加载

**发布。** 推送 `v*` 标签、发布 GitHub Release 或手动触发时，GitHub Actions 运行 `python -m build`，生成一份 `py3-none-any` wheel 和一份源码包（sdist），两者均含 `any_gram/_core.cpp`。Linux 和 macOS 测试任务安装同一份 wheel，在源码树外运行测试。测试通过且当前引用为 `v*` 标签时，工作流将两个包发布到 PyPI。

**首次使用。** Linux 或 macOS 上首次构造 `AnyGram()` 或调用 `AnyGram.load()` 时，Python 绑定查找可用的共享库。若未找到，就在本机用 C++17 编译并缓存。`_verified_library()` 加载后核对 `ag_num_base_params()` 和 `ag_num_cache_params()` 分别返回 84 和 324。

1. `_resolve_target` 按平台和 `_core.cpp` 的 SHA-256 前 12 位十六进制数查找 `_core.<plat>.<h12>.so`。依次查包目录、`$XDG_CACHE_HOME/any-gram`（若已设置）、`~/.cache/any-gram`、系统临时目录下的 `any-gram-<uid>`。全部未命中才选第一个可写目录编译。
2. 用 `CXX` 指定编译器，否则依次查找 `g++`、`clang++`。可用时以 `flock` 协调并发编译。编译在临时目录中完成，成功后原子替换目标库。

**并行编译。** `_binding.py` 的 `_compile_core()` 用宏 `AG_PART` 将 `_core.cpp` 的显式模板实例化分为四组。`ThreadPoolExecutor` 同时运行至多四个编译任务，再将四个目标文件链接为一个共享库：

| 编译单元 | 显式实例化与导出的主要代码 |
| :--- | :--- |
| `AG_PART=1` | `CompactModel<uint32_t>`、`build_model<uint32_t>`、`BigramDeltaEngine<uint32_t>`、`dispatch_unigram_cache_gains<uint32_t>` |
| `AG_PART=2` | `CompactModel<uint64_t>`、`build_model<uint64_t>`、`BigramDeltaEngine<uint64_t>`、`dispatch_unigram_cache_gains<uint64_t>` |
| `AG_PART=3` | `PerturbTurboEngine<uint32_t>` |
| `AG_PART=4` | `PerturbTurboEngine<uint64_t>`、`Session` 与 `extern "C"` 接口 |

当 CPU 核数为 1、设置环境变量 `ANY_GRAM_SINGLE_TU=1` 或 `CXX` 包含 `-c`/`-S`/`-E`/`-shared` 时，`_compile_core()` 自动回退为单翻译单元编译。

**C ABI。** `_core.cpp` 以 `AG_API` 导出 `extern "C"` 函数，其他符号通过 `-fvisibility=hidden` 隐藏。

- **Python 绑定。** `ag_new` 与 `ag_load` 创建句柄，`ag_free` 释放句柄。`ag_bits`、`ag_next_probs`、`ag_generate` 和 `ag_delta_bits` 用布尔参数 `use_cache` 选择是否启用文档前缀缓存。`ag_save` 的 `save_cache` 为 `-1`、`0`、`1`，分别对应 Python 的 `None`、`False`、`True`。经 `checked()` 包装的函数捕获 `std::exception`，返回线程局部错误串，由 Python 的 `errcheck` 转为 `ValueError`。
- **BytePiece 原生训练器。** 训练器通过 `get_lib()` 取得共享库，调用 `ag_fit_trainer` 拟合模型，用 `ag_free` 释放句柄。BytePiece 1.0.1 通过 `ag_score_loo` 评测增长阶段的候选词表，通过 `ag_score_delete_words` 取得剪枝阶段的拆分收益和出现次数。两者均使用基座。对应的扩展接口 `ag_score_ex` 和 `ag_score_delete_words_ex` 另接受参数 `options`，取值为 `0`（基座）或 `1`（基座加文档前缀缓存）。拆分规则直接引用训练器传入的数组，出现次数取自根节点的词频表。剪枝收益为替换前减替换后，即 `left + right = -delta_bits`。

### 6.2 内存共享与并发控制

- **输入与模型。** 连续的 `uint32` 及非负 `int32` 数组可以复用原缓冲区；列表、非连续数组或类型转换可能需要额外分配。`MappedVec` 在训练时拥有数组，在加载时可以直接引用文件映射。`BigAlloc` 对至少 1 MiB 的大块分配使用匿名 `mmap`；建树与重排时还可按页归还已读完的内存。在 Linux glibc 环境下，`AgMallocTuner` 配置较小的 arena 数量与更积极的 mmap/trim 阈值，并在释放 `transient_rep` 及有限阶微扰结束后调用 `ag_trim_heap()`（`malloc_trim(0)`）回收空闲堆页。
- **同一进程。** `RLock` 串行化同一个 Python 实例上的原生调用，单个调用内部可以用线程池并行。在 `with` 块结束时或调用 `free()` 时释放句柄和它持有的映射；`weakref.finalize` 在对象回收时兜底。
- **多个进程。** 建议各工作进程自行 `load()` 同一个文件，由操作系统共享只读文件页。每个进程的派生数组和查询工作区仍各占内存。`PoolHolder` 注册的 `pthread_atfork` 回调在子进程清空线程池指针和 `in_pool` 标记，供后续按需建池。若有线程正在操作模型，应先结束这些调用再创建子进程。

## 7. 内存占用与文件体积实测

[性能基准](benchmarks.md)中的 `96M`、`300M`、`900M` 按原文的近似字节数命名。三组词级模型共用大小为 **29,814** 的词表，均采用 32 位索引，语料以 Mode 2 编码，每个符号（含 `SEP`）占 2 B。

### 7.1 核心数组与基座文件

从 `.agm` 文件头读取语料和状态计数。热节点数 `H` 等于热节点段的元素数减去一个哨兵。边表段末尾有 2 B 供非对齐读取，因此边数 `E` 等于该段字节数减 2 后除以 6。内联边已计入节点，根转移另有数组。

| 计数 | `96M` | `300M` | `900M` |
| :--- | ---: | ---: | ---: |
| token 数 `N` | 31,118,957 | 95,054,347 | 289,712,857 |
| 文档数 `D` | 47,918 | 172,439 | 439,889 |
| 含分隔符的长度 `M` | 31,166,876 | 95,226,787 | 290,152,747 |
| 显式节点 `S` | 6,087,298 | 19,395,812 | 60,495,609 |
| 其中热节点 `H` | 858,817 | 3,005,892 | 10,507,550 |
| 双现状态 `P` | 2,644,049 | 7,607,922 | 22,713,760 |
| 边表中的边 `E` | 24,254,759 | 69,882,903 | 212,659,991 |
| 内联边 | 2,383,382 | 8,464,914 | 27,516,767 |
| 目标编号上界 `B = S + P + M`（不含） | 39,898,223 | 122,230,521 | 373,362,116 |
| 边编码 | `Pack20_28` | `Pack20_28` | `Pack16_32` |

**同一词表，边的位宽分配不同。** 按[第 2.3 节](#23-边表格式与位宽选择)的选择顺序，`96M` 和 `300M` 的 $`B`$ 均不超过 $`2^{28}=268{,}435{,}456`$，采用 `Pack20_28`，高 20 位存 token ID，低 28 位存目标编号。`900M` 的 $`B`$ 超过这一阈值，而词表和分隔符仍能用 16 位表示，因此改用 `Pack16_32`，将 32 位留给目标编号。两种编码都恰好占 **6 B/边**。

下表按各数组的元素数和位宽计算，合计使用未取整的字节数。三组模型的溢出表均为空。1 MiB 为 $`2^{20}`$ 字节。

| 基座数组 | 字节数 | `96M`（MiB） | `300M`（MiB） | `900M`（MiB） |
| :--- | :--- | ---: | ---: | ---: |
| 出边表 | `6E + 2` | 138.79 | 399.87 | 1,216.85 |
| 语料 | `2M` | 59.45 | 181.63 | 553.42 |
| 热、冷节点（含哨兵） | `24(H + 1) + 12(S - H)` | 79.49 | 256.37 | 812.57 |
| 双现位置对 | `8P` | 20.17 | 58.04 | 173.29 |
| 根转移、篇界、一阶计数和概率 | `4(V + 1) + 4(D + 1) + 24V` | 0.98 | 1.45 | 2.47 |
| **数组合计** | 按字节求和 | **298.88** | **897.37** | **2,758.61** |

![900M 模型的核心数组占比、基座文件字节核算与段对齐](assets/storage_memory_layout.svg)

以 `900M` 为例，出边表占核心数组的 **44.1%**，即 `6 × 212,659,991 + 2 = 1,275,959,948` B。加载时从一阶计数重建 `p_emp`、`p1` 两张 `double[V]` 概率表，因此存盘时可从数组合计中扣除 `16V = 477,024` B。基座文件含 832 B 固定头、对齐后 256 B 的目录，9 个数据段另有 350 B 对齐填充。基座文件大小为 `2,892,607,810 − 477,024 + 832 + 256 + 350 = 2,892,132,224` B。

### 7.2 文档前缀缓存的存储开销

设基座文件有 $`n`$ 个段。按[第 5.5 节](#55-文件大小计算与校验示例)的对齐规则，`save(path, cache=True)` 比 `save(path, cache=False)` 多写一个目录项和一个缓存段，文件增量为 $`A(24(n+1))-A(24n)+A(2592)`$ 字节。

三组模型的目录均从 9 项（216 B）增至 10 项（240 B），对齐后均为 256 B，首段仍从偏移 1,088 开始。`kSecDocCache` 存放 324 个 `double`，共 2,592 B，末尾再补 32 B。因此每个文件都增加 **2,624 B**。下表列出实测文件大小，最后一列以训练 token 数 `N` 为分母。

| 语料 | 基座文件（B） | 含缓存文件（B） | 增量（B） | 含缓存时每 token 字节数 |
| :--- | ---: | ---: | ---: | ---: |
| `96M` | 312,918,912 | 312,921,536 | 2,624 | 10.0557 |
| `300M` | 940,483,776 | 940,486,400 | 2,624 | 9.8942 |
| `900M` | 2,892,132,224 | 2,892,134,848 | 2,624 | 9.9828 |

### 7.3 位置索引与进程内存

拟合时，[第 2.4 节](#24-语料编码与位置索引)的位置代表表与双现位图占用额外内存。令 $`Q=8\lceil M/64\rceil`$ 为单张位图的字节数。三组模型的显式节点数分别落入三个编码区间。下表后三列依次为位置索引的预算估算、拟合结束时的进程内存峰值和释放输入数组后的驻留内存，单位均为 MiB。

| 语料 | 位置索引字节数 | 位置索引估算 | 拟合峰值 `VmHWM` | 稳态 `VmRSS` |
| :--- | :--- | ---: | ---: | ---: |
| `96M` | `3M + Q` | 92.88 | 730.80 | 442.07 |
| `300M` | `3M + 2Q` | 295.15 | 2,103.48 | 946.93 |
| `900M` | `4M + Q` | 1,141.43 | 6,538.88 | 2,807.63 |

`96M` 的位置索引在 256 MiB 预算内，`fit()` 后可常驻内存。`300M` 和 `900M` 的估算值均超过 256 MiB 且不超过 2,048 MiB，`fit()` 在单遍校准结束后释放 `transient_rep`。位置索引不写入 `.agm`。拟合峰值还包括输入和临时工作区，加载后实际驻留内存取决于访问的文件页与查询工作区。
