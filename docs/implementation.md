[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · **实现** · [基准](benchmarks.md) · [对比](distinction.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](implementation_en.md)

# 代码实现解析

从一次 `fit()` 到一次 `score()`，数据依次经过 Python 接口、C 绑定和 C++ 引擎。下表按调用顺序列出源码入口。公式与证明见[算法原理](algorithm.md)。

## 1. 模块地图与核心基础设施

| 源码 | 入口 | 职责 |
| :--- | :--- | :--- |
| [`core.py`](../any_gram/core.py) | `AnyGram` | 校验参数，整理输入，管理资源。 |
| [`_binding.py`](../any_gram/_binding.py) | `ctypes` | 加载匹配当前 Python 环境的动态库，必要时从源码编译。 |
| [`_core.cpp`](../any_gram/_core.cpp) | `AG_API`、`fit_dispatch` | 实现 C++17 引擎，封装为 C 接口。 |

### 单文件阅读路线

在 `_core.cpp` 中搜索 `// [章号]` 或 `// [章号.节号]`，可以沿三条路线阅读：

- **一行概率怎样变成一次预测？** 从 `[3.2]` 的 `CountRow → MknRow → Affine → Prediction` 读到 `[7.2]` 的 `score_step`。打分与生成共用 `walk_rows`。
- **一张类别票怎样参与预测？** `[5.7]` 的 `partition` 给词分组，`[5.8]` 的 `ClassIndex` 保存票数。留一时 `[6.6]` 的 `ClassFold` 扣票，预测时 `[7.2]` 的 `ClassRows` 分配概率。可对照[词类公式](algorithm.md#8-词类学习cls)。
- **拆词怎样改变损失？** 从 `[8.7]` 的 `DeletionScan::run` 看扫描顺序，再比较 `WordEdits` 和 `ClassEdits` 如何修正基底。

| 源码章节 | 主要问题 | 入口 |
| :--- | :--- | :--- |
| `[1]` 基础设施 | 如何分配、映射和并行处理数据？ | `Vec`、`FlatMap`、`parallel_for` |
| `[2]` 后缀索引 | 如何从反向语料构建正向自动机？ | `parallel_sa_lcp`、`build_suffix_tree`、`build_weiner_links` |
| `[3]` 概率 | 如何估计折扣并逐层回退？ | `DiscountBuckets`、`CountRow`、`MknRow`、`Affine` |
| `[4]` 文档缓存 | 怎样利用当前文档已读到的部分？ | `CacheMix`、`PairRow`、`PrefixCache` |
| `[5]` 模型与训练 | 如何拟合、存取和切换物理布局？ | `fit_impl`、`SuffixTreeView`、`AnyGramModel`、`View` |
| `[6]` 统计与留一 | 当前上下文和当前折的计数是多少？ | `Statistics`、`Cursor`、`ExclTable` |
| `[7]` 预测 | 打分和采样如何共用一条回退链？ | `WordRows`、`walk_rows`、`score_step`、`sample_impl` |
| `[8]` 删词微扰 | 拆词如何改变源位置和后文的损失？ | `WordEdits`、`del_score_step`、`del_score_restored`、`DeletionScan` |
| `[9]` 对外接口 | 如何选择位宽并调用引擎？ | `fit_dispatch`、`ag_fit`、`ag_score_ex` |

### 通用组件

| 组件 | 职责与实现要点 |
| :--- | :--- |
| `Vec<T>` | 构建期持有 `std::vector<T>`，加载期零拷贝绑定 `mmap` 只读指针 `ptr + len`；`map()` 严格校验长度与 8 字节对齐防越界；`own()` 用于 `unpack=True` 时拷贝脱离 `mmap`。 |
| `MMapFile` | 跨平台只读内存映射封装（POSIX `open + fstat + mmap(PROT_READ, MAP_PRIVATE)`；Windows `CreateFileA + CreateFileMappingA + MapViewOfFile`），析构自动释放。 |
| `worker_count` / `parallel_for` / `parallel_dynamic` | `worker_count(size_t n, int req)` 全程以 `size_t` 比较任务量，避免状态数超过 $`2^{31}-1`$ 时窄化退化为单线程；`clamp_threads` 限幅 `[1, 256]`；`parallel_dynamic` 用无锁 `atomic<size_t>` 块窃取消除长文档或大状态拖尾。 |
| `parallel_bucket_sort` | 通用多线程计数桶排（`key_of(i) < 0` 自动跳过），当桶数超过 $`262144`$ 时自动将线程数上限收至 8 以防每线程直方图过大；被 `parallel_sa_lcp` 1-gram 分桶与 `fit_impl` BWT 分桶共用。 |
| `RankBits` | Poppy 两级秩位图：1 bit/元素存 `bits` + 每 8 个 64-bit 字（512 位）存一个 24 字节 `RankBlock{uint64_t base; uint16_t sub[8];}`，实现 $`O(1)`$ `contains(i)` 与 `rank(i)`，空间仅约 1.375 bit/元素。 |
| `SparseU8<WideT>` | 窄主表 + 有序溢出表：值小于 $`255`$（`OV = 255`）直接存 1 字节 `main[i]`；极少数 $`\ge 255`$ 的项标为 `255` 并按下标升序存入 `(ov_idx, ov_val)`，查询时二分查找。 |
| `CompactCSR` | 每 256 个状态存 1 个 64 位基址 `blk_off`，块内每状态存 `uint16_t` 偏移 `local[v]`（约 2.03 B/状态）；极少数跨度 $`\ge 65536`$ 条边的重块在位图 `heavy_blk` 中标 1，其 257 个精确 64 位偏移存入 `heavy_off`。 |
| `FlatNode<IdxT>` | `fit(..., compact=False)` 和 `load(..., unpack=True)` 将同一状态的边起点、后缀链接、长度、次数、续接统计和回退权重放在一起。32 位索引用 32 字节，64 位索引用 64 字节。 |

## 2. 索引结构与内存布局

### 2.1 按字段选择位宽

`fit_dispatch` 分别选择位置与计数（`PosT`）、重复状态编号（`StateT`）和边偏移（`EdgeT`）的位宽。`U40` 用 5 个字节存储一个无符号整数，避免单个字段溢出时把所有数组都升到 64 位。

设 $`M=N+D+1`$，其中 $`N`$ 是训练 token 数，$`D`$ 是文档数。`fit_dispatch` 从上到下取第一个满足条件的初始档位。下表数字为位数。

| 档位 | 初选条件 | `IdxT` | `PosT` | `StateT` | `EdgeT` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | $`M \lt 2^{31}-64`$ | 32 | 32 | 32 | 32 |
| 1 | $`M \lt 2^{32}-64`$ | 64 | 32 | 32 | 40 |
| 2 | $`M \lt 11\times10^9`$ | 64 | 40 | 32 | 40 |
| 3 | $`M \lt 2^{40}-64`$ | 64 | 40 | 40 | 40 |

若第 0 或第 2 档构建时报告溢出，会提升一档重试。最终文件头 `flags` 的最低位记录 `IdxT` 位宽；链接、根转移、边和原始 token 的存盘宽度由第 0 块单独给出。

### 2.2 状态与转移

- **打包转移边与词表上限 $`V \lt 2^{23}`$**：`SAM<IdxT>` 将每条出边打包为单个 `uint64_t`：`pack_edge(w, dst) = (uint64_t(w) << TOK_SHIFT) | uint64_t(dst)`，其中 `TOK_SHIFT` 在 32 位模式下为 32、64 位模式下为 40（支持最高 $`2^{40}`$ 个状态，留给 token ID 高 24 位；扣除分隔符 `SEP = V` 与安全余量后，词表上限为 $`V \lt 2^{23}`$ ≈ 838 万）。因为 `tok` 在高位，直接按 `uint64_t` 升序排序即按 token 排序；边表内查询在出度 $`\le 8`$ 时线性扫描，更大出度二分查找。
- **显式状态与隐式位置**：根和重复状态使用显式编号。只出现一次的前缀由原始流中的结束位置 `pos` 标识，转移目标编码为 `S_rep + pos`。原始流以 `SEP` 分隔文档，词表大小低于 65,535 时使用 `uint16_t`，否则使用 `uint32_t`。
- **回退权重**：`compact_from` 只需为一部分状态保存显式的 `gamma_cont`。若有后继且 `tot == deg`，各后继的续接计数均为 1；若 `deg == 1`，整行只有一个后继。两种情形均可由 `closed_gamma` 重建。仅当重建值等于原值时才省去存储，例外由 `gamma_idx` 定位到 `gamma_vals`。

### 2.3 折扣、缓存与访问视图

- **折扣表与区间乘积**：`D_cont[k - 2]` 对应第 `k` 阶，末行是全局先验 `D_glob`，更高阶复用末行。`prepare_products` 每 32 项重启前缀积，同时保存对数前缀和。`interval_product` 在同一块内用商，跨块或可能下溢时使用对数差。这两组前缀量在加载时重建。
- **懒加载有限阶顶层缓存**：`top_idx`（`RankBits`）、`top_vals` 与 `D_top[3]` 不序列化，仅当首次以有限阶 `q_order >= 2` 查询时由 `prepare_top(q_order)` 在 `S_rep` 上按需构建。
- **大数组操作系统直管分配与零拷贝输入**：单块 $`\ge 1`$ MiB 的构建期临时数组与持久化容器 `Vec<T>`（`BigVec`）通过 `mmap`（Linux/macOS）或 `VirtualAlloc`（Windows）直接向操作系统申请，释放时立即 `munmap` / `VirtualFree` 归还内核，避免滞留在多线程 `malloc` arena 中推高进程峰值 RSS；Linux 下通过 `madvise(MADV_HUGEPAGE)` 自动启用透明大页（THP），降低大数组扫描与随机后缀跳转的 TLB 缺失与缺页开销。Python 输入层对连续的 `int32` token 数组（如 BytePiece `encode_batch_flat` 的直接输出）通过 `view(np.uint32)` 零拷贝复用，负值与越界均由 `vocab_size` 上界校验严格拦截。
- **统一编译期访问视图 `View<Compact>`**：`Compact = true` 读取 `mmap` 紧凑容器，`Compact = false` 读取 `FlatNode` 平铺数组；所有查询/打分/采样代码写一套模板，零运行时分支开销。

## 3. 构建流程（`ag_fit` → `fit_impl`）

![一次训练，按查询选择阶数、留一、词类和缓存](assets/architecture.svg)

打分时，各线程共享训练好的索引。开启[在线文档缓存](#44-在线文档缓存)后，各线程独立复用自己的 `PrefixCache`，在每篇文档开始时清空计数。

`Documents` 统一表示训练和查询批次。`offsets[d]` 是文档在输入数组中的起点；训练流在开头和每篇文末插入 `SEP`，对应的 `corpus_begin(d)` 为 `offsets[d] + d + 1`。`fit_impl` 并行校验全部 `tokens[i] < vocab_size`。若 `N + n_docs == 0`，直接建立单根模型并调用 `compact_from`。一般情形分六步：

### 3.1 反转流与并行后缀数组 + Kasai LCP（`parallel_sa_lcp`）

- 多线程并行将文档倒序写入反转流 $`T^R`$（所有值偏移 `+1`，末尾补 8 个 `0` 哨兵；词表 $`V \lt 65535`$ 用 `uint16_t` 省一半内存，否则用 `uint32_t`）。
- 先用 `parallel_bucket_sort` 并行完成 1-gram 桶排；对超均值的巨型 1-gram 桶（长度 $`\gt \max(2^{18}, M / P)`$）按第 2 个 token 并行二次分桶切块，消除多核单桶拖尾；随后按任务大小降序以无锁任务窃取并行执行 **5-token**（`uint16_t` 打包 4 词入 64 位键）或 **3-token**（`uint32_t` 打包 2 词）精排；对大小 $`\le 64`$ 的等价小块直接用 `cmp32` 比较到深度 32。
- 残余等价块拆为 `large`（`> 64`，按大到小单块领取）与 `small`（`<= 64`，512 块批量领取彻底消除原子争用），执行严格 $`O(M \log M)`$ 并行前缀倍增：2-元素块直比、`<= 16` 块栈上插入排序，且仅对分裂子块写回 `isa`。结束后记录 `rank_of_last = isa[M - 1]`，以并行 Kasai 算法在 $`O(M / P)`$ 内算出 `lcp` 后立即释放 `isa`。

### 3.2 按桶并行构建反转后缀树（`build_suffix_tree`）

每个 1-gram 桶边界 `b_off[b]` 恒有 `lcp[b_off[b]] == 0`，整棵 $`\mathrm{ST}(T^R)`$ 在根 `0` 下天然分裂为互不相交的子树。将连续 1-gram 桶贪心合为约 `2 * nt` 个均衡区间，各线程独立运行相同的单调栈（按 `(hi - lo) / 3 + 16` 预分配，同步统计全树最大拓扑深度 `max_depth`），释放 `lcp` 后并行带全局偏移拷入 `st_link / st_len / st_occ / st_cstar` 并修正 `leaf_parent`，同时逐块释放局部缓冲。

### 3.3 BWT 分桶与并行虚树 Weiner 链接（`build_weiner_links`）

- 调用 `parallel_bucket_sort` 按右扩展词 $`w = T^R[\mathrm{SA}_R[i] - 1] - 1`$ 分桶得到 `bwt_off / bwt_pos`，随后立即释放反转流 $`T^R`$。
- 最近公共祖先查询 `lca(u, v)` 根据树深度选择算法。`max_depth <= 512` 时直接沿父指针上爬；更深的树由 `build_hld` 建立重链剖分，将一次查询的最坏时间限制为对数级。
- 按桶大小降序动态调度所有非空词桶，在 `build_weiner_links` 内跑两遍无锁并行虚树：Pass 1（`need_dst = false`）计度时完全跳过 `lf_of` 与目标 `lca`；前缀和得到 `edge_head` 后，Pass 2（`need_dst = true`）利用免 `ISA` 的保序 LF 映射将打包边散射至 `edge_td`，释放 `bwt_pos`；随后 `parallel_dynamic` 逐状态排序出边（`<= 32` 插入排序，更大 `std::sort`），并由 `b_off` 直接填充 `root_trans`。

### 3.4 全阶折扣、原始流、回退权重与 1 阶分布（`estimate_discounts`）

- `estimate_discounts` 在 `S_rep` 与 `(sa, leaf_parent)` 上并行累加全阶 $`c^\ast`$ 直方图：为避免高并发原子争用，前 `hot = 256` 阶使用线程私有累加数组，更高长尾阶使用共享原子数组；再做后缀差分恢复单例计数 `n[0]`，池化估计 `D_glob`，收缩并取后缀最小值裁剪冗余尾部得到 `D_cont`，最后重建区间乘积缓存。
- 释放后缀数组 `sa` 和 `leaf_parent` 前，`ClassEvidence::collect` 从 `SuffixTreeView` 收集后续学习词类所需的位置。自定义构建回调也只能在这一阶段借用视图。随后释放两张大表，为原始流和查询结构腾出空间。
- 多线程并行写出紧凑原始流 `corpus16` / `corpus32`；由 `root_trans` 一次扫出经验 1 阶分布 `p_emp` 与 KN 续接 1 阶分布 `p1`；随后在 `S_rep` 上单趟并行计算 `tot_cs` 与 `gamma_cont`（`compact=False` 训练视图模式直接融合写入 `FlatNode` 并立即释放 `link/len/occ/edge_head/cstar`，省去 `tot_cs / gamma_cont` 分配与二次拷贝）。

### 3.5 紧凑布局与平铺布局（`compact_from`）

默认路径从构建数组直接生成 `CompactCSR`、四张 `SparseU8` 表和稀疏回退权重。`build_slim32` 分别检查后缀链接和根转移是否可以缩至 32 位。若词表大小低于 65,535 且最大目标编号可用 32 位表示，`pack_edges6` 将一条边压为 6 字节。`compact=False` 则直接生成 `FlatNode`，跳过这一步。两条路径都要构建词类索引。

### 3.6 词类与续接列（`ClassIndex`）

后缀数组释放前，`ClassEvidence` 按桶收集唯一后缀的位置和后缀链接的代表位置。词索引建好后，`partition` 学习词类。`collect_class_rows` 在每个有效状态按类别和后继词归并不同左邻的票，`ClassWork::select` 计算逐类型留一收益。只在收益超过 $`\ln(32M)`$ 纳特时保留该行，$`M`$ 为含分隔符的训练流长度。此处的 32 是筛选预算的固定系数；类别掩码使用 64 位。各线程按固定次序合并结果。

## 4. 流式打分、下一词分布与自回归采样

### 4.1 状态推进与批量打分

- **回退顺序 `Cursor::pop`**：`trim` 先按查询阶数截断历史。对游标的副本反复调用 `pop`，先访问唯一后缀，再沿后缀链接访问重复状态。每个 `Span` 描述一段深度：最高一层可能用原始计数（`Raw`）或续接计数（`Continuation`），其余层合成一个均匀区间。`Uniform` 表示整段均匀。`walk_rows` 统一选取每段的计数来源、折扣和回退权重。`score_step` 在这一行点查目标词，`fill_next_probs` 则把上层权重先除以行总量，再遍历非 `SEP` 出边分配概率。两者使用同一条回退链，浮点乘除顺序各自固定。
- **批量打分（`ag_score_ex` → `score_impl`）**：`Documents::schedule` 将非空文档按长度降序排列。每个线程通过 `consume` 每次领取 8 篇（LOO 为 4 篇），跨批次复用工作区，最终按输入顺序归约。`score_step` 每个祖先只查一次 `trans`，用 `Hit` 记下最长命中和最长重复命中。`apply_hits` 据此推进游标；只需推进而无需打分时用 `advance`。
- **有限阶按需准备（`prepare_top_impl`）**：`resolve_query_order` 统一检查查询阶合法性并触发 `prepare_top(order)`。该函数仅扫 `S_rep` 统计覆盖长度 `order` 的频次直方图，用精确恒等式 $`n_1^{\mathrm{raw}}(n) = (M - n + 1) - \sum \mathrm{occ}[v]`$ 恢复单例数得到 `D_top`，再用 `RankBits top_idx` 稀疏构建覆盖长度 `order - 1` 的状态顶层回退权重 `top_vals`。

**扩展一行的概率。** `[7.2]` 的 `WordRows` 给出默认规则。对一个固定前缀，`direct` 在显式续接行的有效出边间重新分配直接质量，各项之和须为 $`1-\gamma`$；`finish` 用归一化的基底算完回退链。两者共用词模型的回退系数，因此 Cache 门控只依赖历史。一阶和文首直接使用经验分布。可选的 `lookup` 和 `weights` 用于加速查边和读取预计算权重；文档留一始终从当前折的统计量取得权重。

### 4.2 文档级留一法

普通打分和留一打分共用 `score_step`。它和拆词预测的 `del_score_step` 都返回 `Prediction{p, backoff}`，分别为全局概率和回退质量。调用方按需混合文档缓存，最后用 `token_bits` 取对数。留一打分为每篇文档建立临时排除表，共享索引只读。

1. **定位文档**。打分与删词共用 `select_fold`。若 `detect_own_corpus` 确认输入就是训练流，直接按文档编号定位；否则 `find_exact_doc` 先找完整匹配，未命中时 `find_matched_doc` 再按唯一片段的覆盖率选择，平局取训练流中最早的一篇。`Coverage::add` 按右端点递增的顺序只累加新覆盖的长度，既用于全部命中的覆盖上界，也用于每篇候选的实际覆盖。
2. **汇总计数**。外部查询按覆盖率命中时，打分和删词微扰共用 `build_matched_excl`。它读取命中的完整训练文档，找出从哪个位置起，以 `SEP` 开头的前缀只出现一次（`leaf_from`）。扣掉这篇文档后，相应前缀会失去 `SEP` 这个左邻。`build_excl_table` 记录各位置的代表状态，再沿后缀链接自底向上汇总排除量。每个线程复用一份 `ExclTable`。
3. **查询统计量**。`Statistics<Compact, LOO>` 绑定索引视图与排除表。`Compact` 选择存储布局，`LOO` 选择全语料或扣除一篇文档后的统计量。`occ` 查询原始次数，`cstar` 查询不同左邻数，`node_raw` 和 `node_cont` 查询整行。`FoldTotals` 分别保存词频总数与续接总数。打分期间排除计数只读，`context` 按需准备派生统计，折扣桶变化缓存在当前线程的排除表中。

例如，`[0,1,2]` 出现一次，`[3,1,2]` 出现两次。扣掉第一篇后，`1,2` 的原始次数从 3 降到 2，不同左邻数从 2 降到 1。`check_statistics` 同时检查了这两条路径。

**怎样知道该撤回哪个类别的票？** 对后缀链接 $`xh\to h`$，若 $`xh`$ 在被排除文档中结束于位置 $`i`$，则左邻 $`x`$ 就在 $`i-\lvert h\rvert`$。`build_excl_table` 为直接命中的状态记下一个结束位置，沿链接补入父状态时沿用子状态的结束位置。唯一类型则在同一次扫描中记录左邻与后继。`ClassFold` 从排除表读出这些信息，仅当搭配的最后一次出现消失时才撤票。覆盖率匹配时，位置以被扣除的训练文档为准。有限阶 $`n`$ 只需要 $`\lvert h\rvert\le n-2`$ 的类别行，因此二阶只扣类别基底。

### 4.3 下一词分布与采样

`next_probs` 和 `generate` 都经 `ag_sample_ex` 调用 `sample_impl`。前者用 `fill_next_probs` 枚举显式后继，逐层累积直接质量，再以剩余回退质量混合基底，输出长度为 `V` 的 `float64` 数组。后者每步从这个分布选词：`temperature=0` 取最大概率，正温度用 `pow(p / pmax, 1/T)` 缩放后由 `SplitMix64` 采样。生成至 `max_tokens` 或命中 `eos_token` 时停止。

查询 $`n`$ 阶模型时，`sample_impl` 校验完整前缀，只用末尾至多 $`n - 1`$ 个词推进全局游标。无穷阶使用完整前缀。开启缓存后，各阶都用完整前缀建立文档计数。使用自定义行规则时，每次预测都通过 `rows_at` 绑定当前完整前缀，包括刚生成的词。

### 4.4 在线文档缓存

`PrefixCache` 在每篇文档开始时调用 `reset()` 清空计数，复用已分配的空间。`uni_idx` 直接存储词频，已用槽位数就是不同词的个数。`trie_edge` 用 `(parent << 24) | tok` 定位上下文，`foll` 保存各节点的后继计数。

| 操作 | 入口 | 关键步骤 |
| :--- | :--- | :--- |
| 打分 | `mix_and_update` | 结合 `score_step` 给出的回退质量 `Prediction::backoff` 和更新前的计数计算概率。每个命中节点的后继链表只遍历一次，查频和更新同时完成。 |
| 分布与生成 | `mix_probs` | 逆向合并各层缩放系数，将局部计数加到全词表分布上。 |
| 删词微扰 | `query_only` / `update_only` | 分开查询与更新，让各候选词共享同一份前文。 |

`ag_score_ex`、`ag_sample_ex` 和 `ag_score_delete_words_ex` 共用查询标志；早期的 `ag_score_cache` 等入口作为兼容包装。参见[算法原理 §7](algorithm.md#7-在线文档缓存cache)和[微扰实现清单](perturbation.md#7-给新特性实现微扰)。

### 4.5 删词扫描与局部重放

- **候选索引（`CandidateIndex`）**：按源词组织拆分，`count_pieces` 在每个拆分内分别统计子词总重数和此前重数，`for_distinct` 按首次出现的顺序枚举，供普通一阶与文档缓存共用。高阶的 `prepare_contexts` 按候选并行预查相邻词对、真后缀和首步桥接交集。这里使用全语料计数，各折在读取时修正。
- **删词微扰（`score_delete_words_impl`）**：和打分共用文档级 LOO。普通一阶的 `UnigramDeletion` 按扣除次数汇总各折。平滑量极小、概率可能触及下限时，折内未见词另按扣除长度分组。只对查询文档或排除文档中出现源词的折做稀疏修正。其余路径由 `DeletionScan::run` 按目标位置扫描。`PrefixReplay::score_prefix` 读取更新前的前缀，`score_right` 结算旧窗口，`score_left` 登记新窗口并用 `del_score_step` 逐子词预测，最后 `commit` 用原词更新一次文档缓存。
- **精确续接与回退**：拆词后的片段必须完整命中。`Statistics::walk` 从给定状态逐词调用 `next`，一旦失配立即停止；`edge` 在同一次查找中给出目标状态和续接计数。两者要分开判断：语料边界上有边也可能没有左邻。桥游标从 `Cursor::exact` 起步，按 `extend_exact` 续接；普通预测的 `advance` 则允许失配后退到短后缀。
- **右端工作区**：调用 `score_step` 时传入 `StepTrace`，即可将当前目标各截点以下的概率与回退质量记录到 `StepOut`。普通打分和没有待结算窗口的微扰步骤省略该参数，由编译器消去记录逻辑。`StepOut::horizon` 限定可用截点，`restore` 将上段接回下段。二段拆分在 2 至 9 阶和无穷阶复用 `Up1Slot` 的上段及 `del_bridge_layer` 的查边结果。其余情况用 `del_score_restored` 计算上段和中段。`windows` 按源位置循环存放最近 8 步的候选游标；`pending` 记录槽内偏移，允许同源候选的游标数组扩容。开启缓存时在 `update_only` 前以新回退质量重放 `PrefixCache::bridge`。每个线程为每个候选保留一个 `PrefixCut`，记录上次源词处的两个梯度前缀和与当前种类差。遇到下一次源词或文末时，用 `close_interval` 结算开区间；两次源词之间的首次子词命中在预测后才使种类差减一。

## 5. 二进制单文件格式（`ANYGRAM2`）与零拷贝 `mmap`

当前 `.agm` 文件由 **64 字节固定头部和 39 个连续数组块**组成。每块以 `uint64_t` 元素计数开头，末尾用零填充到 8 字节边界。块 0～26 存词模型，27～35 存类别统计，36～38 是类别查询目录。

### 5.1 64 字节头部布局（小端序）

| 字节偏移 | 类型 | 字段 | 说明 |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `MAGIC` | 固定魔数 `ANYGRAM2` |
| `8..11` | `uint32_t` | `V` | 词表大小（$`1 \le V \lt 2^{23}`$） |
| `12..15` | `uint32_t` | `groups` | 实际类别数，范围 1～64 |
| `16..23` | `double` | `m_prior` | 经验贝叶斯先验强度 |
| `24..31` | `double` | `eps` | 1 阶基分布平滑系数 |
| `32..55` | `double[3]` | `D_glob` | 全局共享先验折扣 $`(\bar{D}_1, \bar{D}_2, \bar{D}_3)`$ |
| `56..59` | `uint32_t` | `flags` | 位 0：`0` = 32 位索引（`uint32_t`），`1` = 64 位索引（`uint64_t`） |
| `60..63` | `uint32_t` | `reserved` | 保留字段（固定为 `0`） |

### 5.2 数据块顺序

| 序号 | 块名 | 元素宽度 | 说明 |
| ---: | :--- | :--- | :--- |
| 0 | `layout` | `uint8_t[8]` | `[link_w, root_w, edge_w, corpus_w, 1, 0, 0, 0]`。前四项取值为 `4/8`, `4/8`, `6/8`, `2/4`，第五项固定为 `1`，表示包含查询目录 |
| 1 | `link` | `link_w` | `link_w == 4` 时存 `uint32_t(link[v] + 1)`，否则存 `LinkT`（长度 $`S_{\mathrm{rep}}`$） |
| 2～4 | `len_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(LinkT)` | `SparseU8` 编码的状态长度 |
| 5 | `root_trans` | `root_w` | 根转移表（长度 $`V + 1`$） |
| 6～8 | `occ_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` 编码的原始出现次数 |
| 9～12 | `csr.{blk_off, local, heavy_blk, heavy_off}` | `8 / 2 / 8 / 8` | `CompactCSR` 出边偏移表 |
| 13 | `edge` | `1` 或 `8` | 6 字节边按字节存，块长为边数的 6 倍；8 字节边按 `uint64_t` 存，块长为边数 |
| 14～16 | `cstar_c.{main, ov_idx, ov_val}` | `1 / 8 / 4` | `SparseU8` 编码的左扩展种类数 $`c^\ast`$ |
| 17～19 | `tot_cs_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` 编码的文档内续接总和 $`\sum c^\ast`$ |
| 20～22 | `gamma_idx.{bits, rb}`, `gamma_vals` | `8 / 24 / 8` | 显式回退权重的索引位图、秩目录和值 |
| 23 | `corpus` | `corpus_w` (`2` 或 `4`) | 原始拼接流 `SEP doc_0 SEP ... SEP`（长度 $`M`$） |
| 24 | `p_emp` | `8` (`double`) | 经验 1 阶分布（长度 $`V`$） |
| 25 | `p1` | `8` (`double`) | KN 续接 1 阶分布（长度 $`V`$） |
| 26 | `D_cont` | `24` (`double[3]`) | 裁剪后的变长连续折扣表，末行必须等于头部 `D_glob` |
| 27 | `labels` | `1` | 按 token ID 排列的类别编号 |
| 28～29 | `bottom` | `1 / 4` | 类别基底计数及溢出值 |
| 30～32 | `ids, states, rows` | `W / (8+2W) / 2W` | 有效状态、类别掩码与偏移、每行票数与后继种数；`W = sizeof(IdxT)` |
| 33～35 | `slots, pool` | `1 / W / 4` | 复用词索引的出边位置；边码、溢出值与多类别计数池 |
| 36 | `ranges` | `2W` | 每个有效状态在词索引中不含 `SEP` 的出边区间，左闭右开 |
| 37 | `hints` | `2W + 8` | 按词 ID 保存的类别行目录下标、续接总数与回退权重；类别不参与预测时此块为空 |
| 38 | `members` | `4` | 64 个计数，每类有文档内后继的词数 |

### 5.3 落盘流水线、加载校验与 `unpack`

- **写盘（`write_blobs_parallel`）**：POSIX 下先 `ftruncate` 预置文件大小，将全部块切为 32 MiB 分片，最多 16 线程并行 `pwrite`；Linux 下每 128 MiB 双窗口流水线调用 `sync_file_range` + `posix_fadvise(POSIX_FADV_DONTNEED)` 及时异步刷盘并回收脏页，防止百 GB 写盘触发内核脏页比例卡顿。
- **映射与校验**：`ag_load_threads` 使用调用方指定的线程数；旧 C 入口 `ag_load` 默认使用 8 线程。加载时核对文件头、块长、折扣表末行、类别标签、行掩码及文件末尾。`valid_columns` 按连续状态分段校验边码，在各段内部顺序读取溢出值，最后核对各段占用的计数池区间恰好首尾相接。有效状态按每 256 个状态一页建立两级位图，只为非空页分配第二级。查询目录将边界与词根信息集中存放，避免校验时随机读取整个词索引。
- **格式边界**：加载器只接受完整的 39 块 `ANYGRAM2`，缺少查询目录的早期 36 块文件会被拒绝。独立的[转换工具](../tools/convert_v1.py) 只读映射 `ANYGRAM1`，从第 23 号块按 `SEP` 恢复 token ID 和文档长度。相邻两个 `SEP` 表示一篇空文档。工具沿用文件头中的词表大小、`m_prior` 和 `eps`，调用 `fit()` 重建全部索引。
- **`unpack=True`、`fit(..., compact=False)` 与再保存**：`unpack()` 并行把紧凑结构展开为缓存行对齐的 `FlatNode` 数组 + 8 字节边表 + 拥有内存的 `corpus / p_emp / p1 / D_cont / ClassIndex`，随即释放全部紧凑数组并关闭 `mmap`；`fit(..., compact=False)`（C API `ag_fit_trainer`）则在回退权重计算同一趟内直接融合写入 `FlatNode` 并立即释放构建期宽数组，省去 `tot_cs / gamma_cont` 中间数组与紧凑/解包往返。若对平铺句柄调用 `save()`，`save()` 自动从 `FlatNode` 原地重新 `compact()` 后写出标准 `ANYGRAM2`，零多余整表拷贝。

## 6. Python 前端与输入校验（`core.py`）

- `_normalize_order` 接受正整数 `n >= 1` 及 `'inf'`（不区分大小写，亦兼容 `'infinity'`、`math.inf`、`None`），拒绝 `bool`、非整浮点与非法字符串。
- `__init__` 立即校验 `m_prior` / `eps`（正有限数）与 `n_threads >= 1`；`fit()` 校验 `1 <= vocab_size < 2^23` 及所有 token ID 越界；`_pack_docs` 支持 Python 嵌套列表、二维 NumPy 数组及零拷贝 `(flat, lens)` 对，并对 `(flat, lens)` 严格校验非负且 `lens.sum() == len(flat)`，杜绝向 C++ 传入越界切片。
- `_query` 将查询阶数和两个布尔开关统一传入 C 接口。`options` 位 0 表示 `cache`，位 1 表示 `cls`。`_normalize_loo` 校验留一阈值；负数关闭，`[0, 1]` 启用。
- 支持上下文管理器 `__enter__ / __exit__`，配合 `with AnyGram.load(...) as lm:` 确定性释放 `mmap` 句柄。

## 7. 用实测模型核算开销

### 7.1 从文件还原存储成本

每个数组块占用 `8 + ceil(payload_bytes / 8) * 8` 字节，前 8 字节存元素个数。按第 5 节的宽度逐块跳过，最后一个块的末尾应当正好落在文件末尾。对 0.2.0 的 15 个实测文件分别核对后，得到[逐块字节数](../benchmarks/layout.csv)。

以 900 MB、BytePiece 100k 为例。文件中存了 52,232,675 个显式状态。下表把每块的长度字段和对齐填充计入所属分组，MB 按十进制计算。

| 内容 | 块号 | 字节 | MB |
| :--- | ---: | ---: | ---: |
| 文件头、布局与词状态 | 0–12 | 456,813,800 | 456.814 |
| 转移边 | 13 | 1,497,132,704 | 1,497.133 |
| 续接统计与回退权重 | 14–22 | 190,559,824 | 190.560 |
| 原始流 | 23 | 668,381,192 | 668.381 |
| 基底与折扣表 | 24–26 | 1,663,192 | 1.663 |
| 类别标签与基底 | 27–29 | 6,561,568 | 6.562 |
| 类别行与票数 | 30–35 | 64,073,616 | 64.074 |
| 类别查询目录 | 36–38 | 1,791,296 | 1.791 |
| 合计 | 0–38 | 2,886,977,192 | 2,886.977 |

词类相关的 12 块共 72.43 MB，占文件的 2.51%。其中块 30 记录 23,877 个有效状态，块 32 记录 68,746 行。一个状态可有多行，每行对应一种左邻类别。开启 `cache` 所需的计数随文档生成，换篇清空。

### 7.2 构建时间与峰值内存

对相同的 900 MB、100k 输入，另开进程执行一次 `AnyGram(n_threads=48, verbose=True).fit(...)`，得到以下分阶段日志。每项取到 0.1 秒。`Discounts & backoff` 包括 `ClassEvidence::collect`，`Class index` 包括分组、选行和建立查询目录。

| 日志阶段 | 秒 |
| :--- | ---: |
| `Suffix array & LCP` | 1.8 |
| `Suffix tree` | 0.5 |
| `Weiner links` | 2.2 |
| `Discounts & backoff` | 0.5 |
| `Compact index` | 0.2 |
| `Class index` | 3.5 |

内存峰值取决于哪些数组同时存活。释放后缀数组和叶父表后再分配原始流；完成词索引后释放临时宽数组，再构建类别行。主基准中这套模型的峰值 RSS 为 5.80 GB，每个训练 token 约 34.8 字节。其他语料和词表见[构建记录](../benchmarks/build.csv)。

### 7.3 加载成本与打分速度

同一个 900 MB、100k 文件在 32 线程下，默认映射加载耗时 25.9 ms，无穷阶纯词打分吞吐为 175.8 MB/s。`unpack=True` 包含展开数组的时间，加载耗时 1,006.0 ms，吞吐为 322.9 MB/s。加载受文件系统页缓存影响；吞吐来自相同的完整文档切片，计时口径见[引擎对比](distinction.md#4-加载与打分吞吐)。

C++17 核心只需编译 `any_gram/_core.cpp`。源码包与 wheel 都携带这个文件。在 Git 工作区直接运行时，`_binding.py` 会比较源文件与动态库的修改时间，按需重编译。
