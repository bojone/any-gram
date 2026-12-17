[首页](../README.md) · [与主流区别](distinction.md) · [使用指南](guide.md) · [算法原理](algorithm.md) · **代码实现** · [性能基准](benchmarks.md) · [更新日志](CHANGELOG.md) &nbsp;|&nbsp; **中文** / [English](implementation_en.md)

# 代码实现解析

本文对照源码（`any_gram/_core.cpp` 4,402 行、`any_gram/core.py` 382 行、`any_gram/_binding.py` 143 行）逐模块拆解 `any-gram` 的工程实现与关键边界细节。数学推导请参阅[算法与数学原理](algorithm.md)。

---

## 1. 模块地图与核心基础设施

`any-gram` 零第三方 C++ 依赖，运行时仅依赖 `numpy`：

- `any_gram/_core.cpp`：全部索引构建、折扣估计、流式打分、分布查询、采样、压缩与序列化引擎；通过 `AG_API` 宏（Windows `__declspec(dllexport)` / POSIX `visibility("default")`）导出纯 C ABI。
- `any_gram/_binding.py`：`ctypes` 绑定层；优先按 `sysconfig.get_config_var('EXT_SUFFIX')` 精准加载与当前 Python ABI 匹配的预编译 `_core*.so`/`.pyd`，找不到或源码更新时自动回退调用 `g++`/`clang++`/`cl` 现编到可写目录或临时目录（异常时自动清理半成品）。
- `any_gram/core.py`：薄 Python 封装 `AnyGram`，负责输入规范化、防御性边界校验与资源生命周期管理。

`_core.cpp` 底层提供了一组高度复用的通用原语：

| 组件 | 职责与实现要点 |
| :--- | :--- |
| `Vec<T>` | 构建期持有 `std::vector<T>`，加载期零拷贝绑定 `mmap` 只读指针 `ptr + len`；`map()` 严格校验长度与 8 字节对齐防越界；`own()` 用于 `unpack=True` 时拷贝脱离 `mmap`。 |
| `MMapFile` | 跨平台只读内存映射封装（POSIX `open + fstat + mmap(PROT_READ, MAP_PRIVATE)`；Windows `CreateFileA + CreateFileMappingA + MapViewOfFile`），析构自动释放。 |
| `worker_count` / `parallel_for` / `parallel_dynamic` | `worker_count(size_t n, int req)` 全程以 `size_t` 比较任务量，避免状态数超过 $`2^{31}-1`$ 时窄化退化为单线程；`clamp_threads` 限幅 `[1, 256]`；`parallel_dynamic` 用无锁 `atomic<size_t>` 块窃取消除长文档或大状态拖尾。 |
| `parallel_bucket_sort` | 通用多线程计数桶排（`key_of(i) < 0` 自动跳过），当桶数超过 $`262144`$ 时自动将线程数上限收至 8 以防每线程直方图过大；被 `parallel_sa_lcp` 1-gram 分桶与 `fit_impl` BWT 分桶共用。 |
| `RankBits` | Poppy 两级秩位图：1 bit/元素存 `bits` + 每 8 个 64-bit 字（512 位）存一个 24 字节 `RankBlock{uint64_t base; uint16_t sub[8];}`，实现 $`O(1)`$ `contains(i)` 与 `rank(i)`，空间仅约 1.375 bit/元素。 |
| `SparseU8<WideT>` | 窄主表 + 有序溢出表：值小于 $`255`$（`OV = 255`）直接存 1 字节 `main[i]`；极少数 $`\ge 255`$ 的项标为 `255` 并按下标升序存入 `(ov_idx, ov_val)`，查询时二分查找。 |
| `CompactCSR` | 每 256 个状态存 1 个 64 位基址 `blk_off`，块内每状态存 `uint16_t` 偏移 `local[v]`（约 2.03 B/状态）；极少数跨度 $`\ge 65536`$ 条边的重块在位图 `heavy_blk` 中标 1，其 257 个精确 64 位偏移存入 `heavy_off`。 |
| `FlatNode<IdxT>` | `unpack=True` 专用缓存行对齐 AoS 结构体：`alignas(32/64)`，打包 `edge_begin / link / len / occ / tot_cs / cstar / gamma`，`static_assert` 锁死 32 位索引恰好 32 B、64 位恰好 64 B，将后缀跳转由 5～7 次随机数组访存压成 1 次缓存行命中。 |

---

## 2. 索引结构与内存布局（`SAM<IdxT>` 与 `AnyGramModel<IdxT>`）

- **分字段独立位宽 + 5 字节 `U40` 四档平滑升宽**：`fit_dispatch` 将构建期数组按值域解耦为位置/长度/频次 `PosT`（`sa / isa / lcp / bwt_pos / st_len / st_occ / st_tot`）、重复状态 ID `StateT`（`leaf_parent / st_link`）与边偏移 `EdgeT`（`st_ehd`），并在超过 32 位后采用字节对齐的 5 字节无符号 40 位整数 `struct U40`（`sizeof == 5, alignof == 1`，并发写相邻元素零数据竞争，覆盖至 $`2^{40} \approx 1.1 \times 10^{12}`$）替代一刀切 8 字节 `uint64_t`：
  - Tier 0（$`M \lt 2^{31} - 64`$，0～10 GB）：`IdxT=u32, PosT=u32, StateT=u32, EdgeT=u32`（10 GB 实测 **37.0 B/token**，`E_rep` 溢出自动回退）；
  - Tier 1（$`M \lt 2^{32} - 64`$，10～20 GB）：`IdxT=u64, PosT=u32, StateT=u32, EdgeT=U40`（10 GB 实测 **38.2 B/token**，跨 10 GB 仅 +3.2%）；
  - Tier 2（$`M \ge 2^{32} - 64`$ 且 $`S_{\mathrm{rep}} \lt 2^{32} - 1`$，20～60 GB）：`IdxT=u64, PosT=U40, StateT=u32, EdgeT=U40`（30 GB 实测 **38.5 B/token**，10 GB 同口径 **39.7 B/token**）；
  - Tier 3（$`S_{\mathrm{rep}} \ge 2^{32} - 1`$，60 GB～5 TB）：`IdxT=u64, PosT=U40, StateT=U40, EdgeT=U40`（30 GB 实测 **40.3 B/token**，10 GB 同口径 **41.6 B/token**，此后平坦至 5 TB）。
  压缩器 `compact_from` 直接从这些窄构建数组生成 `ANYGRAM1`（不物化 8 字节中间数组），存盘文件格式零变更，文件头 `flags` 第 0 位记录模型 `IdxT` 位宽。
- **打包转移边与词表上限 $`V \lt 2^{23}`$**：`SAM<IdxT>` 将每条出边打包为单个 `uint64_t`：`pack_edge(w, dst) = (uint64_t(w) << TOK_SHIFT) | uint64_t(dst)`，其中 `TOK_SHIFT` 在 32 位模式下为 32、64 位模式下为 40（支持最高 $`2^{40}`$ 个状态，留给 token ID 高 24 位；扣除分隔符 `SEP = V` 与安全余量后，词表上限为 $`V \lt 2^{23}`$ ≈ 838 万）。因为 `tok` 在高位，直接按 `uint64_t` 升序排序即按 token 排序；边表内查询在出度 $`\le 8`$ 时线性扫描，更大出度二分查找。
- **重复状态子自动机（`S_rep`）+ 原始语料流（`corpus`）**：完整正向 SAM 中约 77% 的状态是 `occ == 1` 的唯一语料前缀。`AnyGramModel` 从构建起就**从未物化过任何唯一前缀状态**，仅保存根 `0` 与全部重复状态 `1..S_rep-1`（约 23% 状态、53% 出边）。指向唯一前缀（原流下标 `pos`）的边直接编码为 `S_rep + pos`，并附带原始流 `corpus = SEP doc_0 SEP ... SEP`（词表 $`V \lt 65535`$ 用 `uint16_t`，否则 `uint32_t`）。
- **每状态统计与闭式回退权重**：`len`、`occ`、`cstar`、`tot_cs` 全部只在 `S_rep` 上维护，压缩后均为 `SparseU8`；`deg_non_sep(v)` 与有效文档内频次 `eff_count(v) = occ(v) - occ_any(sep_dst(v))` 均内联现算（`SEP = V` 为最大 ID，若存在必在边表最末位 `ee - 1`，`sep_dst` 为 $`O(1)`$）。约 84% 重复状态的 `gamma_cont` 精确等于闭式 `closed_gamma(tot, deg, D)`（`tot == deg` 时为 $`D_{L+1,1}`$，`deg == 1` 时为 $`D_{L+1}(\mathrm{tot})/\mathrm{tot}`$）；`compact()` 逐比特核对，仅将剩余约 16% 例外通过 `RankBits gamma_idx` 存入 `gamma_vals`。
- **折扣表与区间乘积缓存**：`D_glob[3]` 与变长 `D_cont`（下标 `k - 2` 对应阶数 `k`，末行恒为全局先验 `D_glob`）。取后缀最小值后，末尾与先验完全相等的冗余行会被裁掉（10 GB 模型仅保留 2～6 阶共 5 行），常驻 L1 缓存。`prepare_products()` 在构建与加载时重建 32 项分块前缀积 `prefix_products` 与 `long double` 对数前缀和 `prefix_logs`（不入盘），`interval_product(a, b)` 同块用商、跨块或下溢风险时用 `exp(A(b) - A(a-1))` 精确 $`O(1)`$ 返回。
- **懒加载有限阶顶层缓存**：`top_idx`（`RankBits`）、`top_vals` 与 `D_top[3]` 不序列化，仅当首次以有限阶 `q_order >= 2` 查询时由 `prepare_top(q_order)` 在 `S_rep` 上按需构建。
- **大数组操作系统直管分配与零拷贝输入**：单块 $`\ge 1`$ MiB 的构建期临时数组与持久化容器 `Vec<T>`（`BigVec`）通过 `mmap`（Linux/macOS）或 `VirtualAlloc`（Windows）直接向操作系统申请，释放时立即 `munmap` / `VirtualFree` 归还内核，避免滞留在多线程 `malloc` arena 中推高进程峰值 RSS；Linux 下通过 `madvise(MADV_HUGEPAGE)` 自动启用透明大页（THP），降低大数组扫描与随机后缀跳转的 TLB 缺失与缺页开销。Python 输入层对连续的 `int32` token 数组（如 BytePiece `encode_batch_flat` 的直接输出）通过 `view(np.uint32)` 零拷贝复用，负值与越界均由 `vocab_size` 上界校验严格拦截。
- **统一编译期访问视图 `View<Compact>`**：`Compact = true` 读取 `mmap` 紧凑容器，`Compact = false` 读取 `FlatNode` 平铺数组；所有查询/打分/采样代码写一套模板，零运行时分支开销。

---

## 3. 构建流程（`ag_fit` → `fit_impl`）

![any-gram 全并行后缀树对偶构建与任意阶推理架构](assets/architecture.svg)

`fit_impl<IdxT>` 先并行校验全部 `tokens[i] < vocab_size`；若 `order == 1` 或语料为空（`N + n_docs == 0`），直接走 `init_trivial()` 建立单根占位模型后 `compact()` 返回，保证后续存取路径完全一致。一般情形下执行五个清晰阶段：

1. **反转流与并行后缀数组 + Kasai LCP（`parallel_sa_lcp`）**：
   - 多线程并行将文档倒序写入反转流 $`T^R`$（所有值偏移 `+1`，末尾补 8 个 `0` 哨兵；词表 $`V \lt 65535`$ 用 `uint16_t` 省一半内存，否则用 `uint32_t`）。
   - 先用 `parallel_bucket_sort` 并行完成 1-gram 桶排；对超均值的巨型 1-gram 桶（长度 $`\gt \max(2^{18}, M / P)`$）按第 2 个 token 并行二次分桶切块，消除多核单桶拖尾；随后按任务大小降序以无锁任务窃取并行执行 **5-token**（`uint16_t` 打包 4 词入 64 位键）或 **3-token**（`uint32_t` 打包 2 词）精排；对大小 $`\le 64`$ 的等价小块直接用 `cmp32` 比较到深度 32。
   - 残余等价块拆为 `large`（`> 64`，按大到小单块领取）与 `small`（`<= 64`，512 块批量领取彻底消除原子争用），执行严格 $`O(M \log M)`$ 并行前缀倍增：2-元素块直比、`<= 16` 块栈上插入排序，且仅对分裂子块写回 `isa`（省去 ~40% 更新）。结束后记录 `rank_of_last = isa[M - 1]`，以并行 Kasai 算法在 $`O(M / P)`$ 内算出 `lcp` 后立即释放 `isa`。
2. **零耦合全并行反转后缀树（`build_suffix_tree`）**：
   - 每个 1-gram 桶边界 `b_off[b]` 恒有 `lcp[b_off[b]] == 0`，整棵 $`\mathrm{ST}(T^R)`$ 在根 `0` 下天然分裂为互不相交的子树。将连续 1-gram 桶贪心合为约 `2 * nt` 个均衡区间，各线程独立运行相同的单调栈（按 `(hi - lo) / 3 + 16` 预分配，同步统计全树最大拓扑深度 `max_depth`），释放 `lcp` 后并行带全局偏移拷入 `st_link / st_len / st_occ / st_cstar` 并修正 `leaf_parent`，同时逐块释放局部缓冲。
3. **BWT 分桶与并行虚树 Weiner 链接（`build_weiner_links`）**：
   - 调用 `parallel_bucket_sort` 按右扩展词 $`w = T^R[\mathrm{SA}_R[i] - 1] - 1`$ 分桶得到 `bwt_off / bwt_pos`，随后立即释放反转流 $`T^R`$。
   - 真实语料上 $`\mathrm{ST}(T^R)`$ 平均深度仅 ~3.5～4.5、最大仅 ~150～220。当 `max_depth <= 512` 时直接跳过 HLD，采用零内存的 3 行直爬 `lca(u, v)`；仅当 `max_depth > 512`（极端病态重复串）时自动调用 `build_hld`（基于 `group_by_key` + BFS + 重儿子链）保证 $`O(\log S_{\mathrm{rep}})`$ 最坏界。
   - 按桶大小降序动态调度所有非空词桶，在 `build_weiner_links` 内跑两遍无锁并行虚树：Pass 1（`need_dst = false`）计度时完全跳过 `lf_of` 与目标 `lca`；前缀和得到 `edge_head` 后，Pass 2（`need_dst = true`）利用免 `ISA` 的保序 LF 映射将打包边散射至 `edge_td`，释放 `bwt_pos`；随后 `parallel_dynamic` 逐状态排序出边（`<= 32` 插入排序，更大 `std::sort`），并由 `b_off` 直接填充 `root_trans`。
4. **全阶折扣、原始流、回退权重与 1 阶分布（`estimate_discounts`）**：
   - `estimate_discounts` 在 `S_rep` 与 `(sa, leaf_parent)` 上并行累加全阶 $`c^\ast`$ 直方图：为避免高并发原子争用，前 `hot = 256` 阶使用线程私有累加数组，更高长尾阶使用共享原子数组；再做后缀差分恢复单例计数 `n[0]`，池化估计 `D_glob`，收缩并取后缀最小值裁剪冗余尾部得到 `D_cont`，重建区间乘积缓存后**立即释放 `sa` 与 `leaf_parent`**（在写 `corpus` 与 `FlatNode` 之前释放峰值内存）。
   - 多线程并行写出紧凑原始流 `corpus16` / `corpus32`；由 `root_trans` 一次扫出经验 1 阶分布 `p_emp` 与 KN 续接 1 阶分布 `p1`；随后在 `S_rep` 上单趟并行计算 `tot_cs` 与 `gamma_cont`（`compact=False` 训练视图模式直接融合写入 `FlatNode` 并立即释放 `link/len/occ/edge_head/cstar`，省去 `tot_cs / gamma_cont` 分配与二次拷贝）。
5. **原地紧凑化（`compact()`）**：
   - 并行构建 `gamma_idx / gamma_vals`、`link32` / `root32`（`build_slim32` 检查最大值是否落入 32 位）、4 张 `SparseU8`、`CompactCSR`；若满足 $`V \lt 65535`$ 且 $`S_{\mathrm{rep}} + M \le 2^{32}`$，`pack_edges6` 在原 8 字节 `edge_td` 缓冲区内顺序前向压成 6 字节边（Linux 下对尾部空闲页调用 `madvise(MADV_DONTNEED)` 及时归还物理页），最后释放全部构建期宽数组。

---

## 4. 流式打分、下一词分布与自回归采样

- **共用状态机 `Cursor`**：维护 `(v_rep, l_rep, in_leaf, leaf_pos, l)`，提供 `leaf_next`、`apply_hits` 与 `advance`，被 `score_impl`、`fill_next_probs` 与 `sample_impl` 三者共用。处于唯一后缀时，匹配下一个词只需比对 `corpus[leaf_pos + 1] == w` 并递增游标；失配则直接回退到影子状态 `v_rep`。
- **批量打分（`ag_score` → `score_impl`）**：文档按长度降序，由 `parallel_dynamic`（普通模式每块 8 篇、LOO 每块 4 篇）并行打分后按文档顺序归约（跨线程数逐比特一致）。在 `S_rep` 上沿后缀链下行时，**每个祖先状态全程仅调用一次 `trans(cur, w)`**（同时完成最长串层 `cstar` 计算、非最长区间 `interval_product`、以及将首次命中的任意边与重复边记录到 `Hit{dst, rep, len, rep_len}`），并预取下一祖先的 `FlatNode`；打分循环结束直接调用 `st.apply_hits(...)` 推进状态，零重复查边。
- **有限阶按需准备（`prepare_top_impl`）**：`resolve_query_order` 统一检查查询阶合法性并触发 `prepare_top(order)`。该函数仅扫 `S_rep` 统计覆盖长度 `order` 的频次直方图，用精确恒等式 $`n_1^{\mathrm{raw}}(n) = (M - n + 1) - \sum \mathrm{occ}[v]`$ 恢复单例数得到 `D_top`，再用 `RankBits top_idx` 稀疏构建覆盖长度 `order - 1` 的状态顶层回退权重 `top_vals`。
- **单模型零重训文档级 LOO 与防污染打分（`ag_score_loo` → `score_impl` → `score_doc<Compact, LOO>` / `score_step<Compact, LOO>`）**：普通打分与 LOO 共用同一单步模板 `score_step<Compact, LOO>` 与 `Cursor::apply_hits<Compact, LOO>`，`LOO=false` 经 `if constexpr` 编译期裁剪为零额外分支的原生热循环。首次启用 LOO 时惰性一次统计 `loo_total_tokens` 与 `loo_tot_c1`（不改 `.agm` 格式）。每个工作线程跨文档复用 `ExclTable`（统一开放寻址表 `FlatMap<K>` 替代每文档 `std::unordered_map` 堆分配，POD `ExclNode` 内联首条后继边 `tok0 / cnt0` 并配扁平边池 `std::vector<ExclEdge>`）：若待评集合经并行切片校验完全匹配训练流 `SEP · d_0 · SEP · ... · SEP`，则跳过逐文档匹配并由全部文档字典序邻居 LCP 一次给出句首唯一位置 `leaf_from`；否则先调 `find_exact_doc` 检查 `SEP · d · SEP`（顺带记录 `leaf_from`），未命中再调 `find_matched_doc` 维护每候选文档 `last_end` 在 $`O(1)`$/步内累加唯一匹配区间 `[i - st.l + 1, i]` 的并集覆盖长度，当 `best.cnt > 0 && best.cnt >= threshold * L` 时定位对应训练文档。随后 `build_excl_table` 仅在每个位置记录代表状态 `st.v_rep`，再在诱导后缀链接树上按 Kahn 拓扑队列自底向上 $`O(|T|)`$ 聚合得到全部祖先状态的 `occ_e / eff_e / next_e / d_cstar`（同时直接沿缓存的局部 `parent[vi]` 传播 `eff_e` 与 `d_cstar`）。打分主循环对每个祖先状态仅查一次排除表，通过 `alive_dst` / `cstar_at` 过滤失效态并由 `ensure_cont_cache` / `top_gamma_loo` 惰性差分更新回退权重（`disc_of(0) = 0`）。300 MB 语料 32 线程 `compact=False` 实测吞吐：`loo=1` 训练集 **218 MB/s**（1.38 s 完成全量留一；64 线程 **407 MB/s**）、干净测试集 **580 MB/s**（追平关闭 LOO），`loo=0.5` 干净测试集 **498 MB/s**。越界 token 通过独立的 `std::atomic<int> bad_tok` 上报（不复用 `doc_bits` 负值哨兵），逐 token 比特数钳制下界 `0.0`，避免 $`V = 1`$ 等退化词表下 `p = 1 + 1 ulp` 产生负比特。
- **精确分布与自回归采样（`ag_next_probs` / `ag_generate` → `sample_impl`）**：合并为单一虚接口 `ModelBase::sample` 与单一 `sample_impl`：推进 `prefix` 后，若 `out_probs != nullptr` 则调用 `fill_next_probs`（沿后缀链稀疏累加全部非 `SEP` 出边并叠加 `prod * p1[w]`）输出归一化的 `float64[V]`（浮点求和与 1 的误差约 $`10^{-16}`$）；否则循环 `max_tokens` 步，支持贪心（`temperature=0`）、原分布（`temperature=1`）或按 `pow(p / pmax, 1/T)` 数值稳定温度缩放后以 `SplitMix64` PRNG 确定性采样，命中 `eos_token` 提前返回。
- **全前文几何衰减缓存（`PrefixCache`，C API `ag_score_cache` / `ag_next_probs_cache` / `ag_generate_cache` / `ag_score_delete_words_cache`）**：每个工作线程跨文档复用一个 L1 常驻 `PrefixCache`（基于 `FlatMap<uint32_t, 1024>` + 单数组 16 字节 `Entry{val, last_t, cnt}` 惰性时间戳递推 + 64 项预计算幂表 `bp[64]`，同步 $`O(1)`$ 维护衰减去重词数 $`S_t`$）。`score_step<Compact, LOO, RecordTail>`（可选输出统一收拢为轻量 `StepOut`）复用同一单步算出的精确回退质量 `prod`，通过 Dirichlet–Witten-Bell 混合 `(S * p + b * m) / (S + b * Z)` 原地融合（关闭缓存时以单次 `pc == nullptr` 判断零额外模板实例，控制 `.so` 体积与编译耗时）；`fill_next_probs` 通过可选 `out_prod` 透传同一 `prod` 供 `next_probs / generate` 使用；`score_delete_words_impl<Compact, LOO>` 复用同一 `PrefixCache`（前向 + 逆向伴随 `query_back / add_back`）与活跃子词倒排池 `active_head / active_pool` 在 $`O(L)`$ 内单遍计算全部候选词的缓存感知微扰。既有 C ABI 符号（`ag_score` / `ag_score_loo` / `ag_next_probs` / `ag_generate` / `ag_score_delete_words` 等）保持完全不变。

---

## 5. 二进制单文件格式（`ANYGRAM1`）与零拷贝 `mmap`

`.agm` 文件由 **64 字节固定头部** + **27 个带 `uint64_t` 元素计数前缀且按 8 字节零填充对齐的连续数组块**组成。

### 5.1 64 字节头部布局（小端序）

| 字节偏移 | 类型 | 字段 | 说明 |
| ---: | :--- | :--- | :--- |
| `0..7` | `char[8]` | `MAGIC` | 固定魔数 `ANYGRAM1` |
| `8..11` | `uint32_t` | `V` | 词表大小（$`1 \le V \lt 2^{23}`$） |
| `12..15` | `int32_t` | `order` | 训练阶数（`0` 表示 `'inf'`，$`\ge 1`$ 表示有限阶） |
| `16..23` | `double` | `m_prior` | 经验贝叶斯先验强度 |
| `24..31` | `double` | `eps` | 1 阶基分布平滑系数 |
| `32..55` | `double[3]` | `D_glob` | 全局共享先验折扣 $`(\bar{D}_1, \bar{D}_2, \bar{D}_3)`$ |
| `56..59` | `uint32_t` | `flags` | 位 0：`0` = 32 位索引（`uint32_t`），`1` = 64 位索引（`uint64_t`） |
| `60..63` | `uint32_t` | `reserved` | 保留字段（固定为 `0`） |

### 5.2 27 个数据块顺序（每块前 8 字节为 `uint64_t count`，数据后补齐至 8 字节边界）

| 序号 | 块名 | 元素宽度 | 说明 |
| ---: | :--- | :--- | :--- |
| 0 | `layout` | `uint8_t[8]` | 4 个自适应宽度字节：`[link_w, root_w, edge_w, corpus_w, 0, 0, 0, 0]`（取值为 `4/8`, `4/8`, `6/8`, `2/4`） |
| 1 | `link` | `link_w` | `link_w == 4` 时存 `uint32_t(link[v] + 1)`，否则存 `LinkT`（长度 $`S_{\mathrm{rep}}`$） |
| 2～4 | `len_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(LinkT)` | `SparseU8` 编码的状态长度 |
| 5 | `root_trans` | `root_w` | 根转移表（长度 $`V + 1`$） |
| 6～8 | `occ_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` 编码的原始出现次数 |
| 9～12 | `csr.{blk_off, local, heavy_blk, heavy_off}` | `8 / 2 / 8 / 8` | `CompactCSR` 出边偏移表 |
| 13 | `edge` | `6`（按字节）或 `8` | 6 字节 `(uint16_t tok, uint32_t dst)` 或 8 字节打包 `uint64_t` |
| 14～16 | `cstar_c.{main, ov_idx, ov_val}` | `1 / 8 / 4` | `SparseU8` 编码的左扩展种类数 $`c^\ast`$ |
| 17～19 | `tot_cs_c.{main, ov_idx, ov_val}` | `1 / 8 / sizeof(IdxT)` | `SparseU8` 编码的文档内续接总和 $`\sum c^\ast`$ |
| 20～22 | `gamma_idx.{bits, rb}`, `gamma_vals` | `8 / 24 / 8` | 约 16% 非闭式 `gamma_cont` 的 `RankBits` + 显式 `double` |
| 23 | `corpus` | `corpus_w` (`2` 或 `4`) | 原始拼接流 `SEP doc_0 SEP ... SEP`（长度 $`M`$） |
| 24 | `p_emp` | `8` (`double`) | 经验 1 阶分布（长度 $`V`$） |
| 25 | `p1` | `8` (`double`) | KN 续接 1 阶分布（长度 $`V`$） |
| 26 | `D_cont` | `24` (`double[3]`) | 裁剪后的变长连续折扣表，末行必须等于头部 `D_glob` |

### 5.3 落盘流水线、加载校验与 `unpack`

- **写盘（`write_blobs_parallel`）**：POSIX 下先 `ftruncate` 预置文件大小，将全部块切为 32 MiB 分片，最多 16 线程并行 `pwrite`；Linux 下每 128 MiB 双窗口流水线调用 `sync_file_range` + `posix_fadvise(POSIX_FADV_DONTNEED)` 及时异步刷盘并回收脏页，防止百 GB 写盘触发内核脏页比例卡顿。
- **加载校验（`load()`）**：严格检查魔数 `ANYGRAM1`、参数范围、每块长度一致性、文件末尾无多余字节、每一行 `D_cont` 处于合法区间且末行精确等于 `D_glob`，任何损坏或非本格式文件立即拒绝返回。
- **`unpack=True`、`fit(..., compact=False)` 与再保存**：`unpack()` 并行把紧凑结构展开为缓存行对齐的 `FlatNode` 数组 + 8 字节边表 + 拥有内存的 `corpus / p_emp / p1 / D_cont`，随即释放全部紧凑数组并关闭 `mmap`；`fit(..., compact=False)`（C API `ag_fit_trainer`）则在回退权重计算同一趟内直接融合写入 `FlatNode` 并立即释放构建期宽数组，省去 `tot_cs / gamma_cont` 中间数组与紧凑/解包往返。若对平铺句柄调用 `save()`，`save()` 自动从 `FlatNode` 原地重新 `compact()` 后写出标准 `ANYGRAM1`，零多余整表拷贝。
- **任意 $`k \ge 2`$ 删除微扰（`score_delete_words_impl`）**：复用 `detect_own_corpus`（首词分桶并行排序与邻居 LCP 推导 `doc_leaf_from`）、`score_step<Compact, LOO, RecordTail>` 零开销模板化精确尾部折叠 `tail_p` 与位移 1 右端上段缓存 `Up1Slot`（`RecordTail=false` 时对常规打分零指令开销；覆及 `order='inf'` 与 `2..9`，按 `up_lim` 稀疏写入免除下游每词重复重走上段）及预计算候选后缀状态 `suf_dst`，在基线扫描同一趟内紧接计算左端 $`k`$ 步替换预测（`del_score_step`，含 `AncCache` 跨段祖先缓存 `cw / par_cs`、预计算 `pair_dst`、`clamp_len` 对齐、有限阶原始频次顶层与超几何交集估计 `est_cap`），再完成右端 $`k - 1`$ 层回退桥恢复（`del_bridge_layer` 原地复用当步查边推进桥游标，消除重复 `extend_exact`）；有限阶非标准顶层高出度节点（出度 $`\ge 16`$）按线程有界惰性缓存原始折扣和并做 LOO 增量扣减。

---

## 6. Python 前端与输入校验（`core.py`）

- `_normalize_order` 接受正整数 `n >= 1` 及 `'inf'`（不区分大小写，亦兼容 `'infinity'`、`math.inf`、`None`），拒绝 `bool`、非整浮点与非法字符串。
- `__init__` 立即校验 `m_prior` / `eps`（正有限数）与 `n_threads >= 1`；`fit()` 校验 `1 <= vocab_size < 2^23` 及所有 token ID 越界；`_pack_docs` 支持 Python 嵌套列表、二维 NumPy 数组及零拷贝 `(flat, lens)` 对，并对 `(flat, lens)` 严格校验非负且 `lens.sum() == len(flat)`，杜绝向 C++ 传入越界切片。
- `_resolve_query_order` 拦截对有限阶模型显式查询更高阶或 `'inf'` 的调用，而 `order=None` 默认沿用模型训练阶数；`_normalize_loo` 与 `_normalize_cache` 共用 `_check_unit_bound` 校验有限实数且 $`\le 1`$（负数关闭、`[0, 1]` 开启并分别设定重叠率阈值或衰减率 $`\beta`$），拒绝 `bool`、非数值、`> 1`、非有限数以及在 `order=1` 模型上开启 LOO。
- 支持上下文管理器 `__enter__ / __exit__`，配合 `with AnyGram.load(...) as lm:` 确定性释放 `mmap` 句柄。

---

## 7. 四维理论极限核算与瓶颈剖析

为了量化当前实现距离物理与信息论天花板还有多远，我们在 Xeon Platinum 8575C（48 线程构建 / 32 线程打分）上对四个维度做了逐项拆解：

### 7.1 存盘体积：经验香农熵下界核算（300M / 50k，59.4M tokens）

对 300M 模型的 `ANYGRAM1`（747.2 MB = **12.54 B/token**）各组件逐项计算经验香农熵下界：

| 组件 | 当前大小 | 经验香农熵下界 | 冗余来源 |
| :--- | ---: | ---: | :--- |
| `edge6`（6 B/边，66.6M 边） | 399.5 MB | ~328 MB | 16b `tok`（实需 ~12.5b）+ 32b `dst`（实需 ~27b） |
| `corpus16`（2 B/token） | 119.2 MB | ~94.8 MB | 16b 固定宽 vs 1 阶熵 ~12.7b/token |
| `link32`（4 B/状态，18.9M 状态） | 75.8 MB | ~57.3 MB | 32b 固定宽 vs 24.2b 信息量 |
| 4 张 `SparseU8`（`len/occ/cstar/tot_cs`） | 85.3 MB | ~26.4 MB | 按字节对齐（8b）vs 小整数 1～3 分布（2～3b） |
| `CompactCSR`（2.03 B/状态） | 38.6 MB | ~5.7 MB | 16b 块内偏移 vs 出度分布熵 ~2.4b/状态 |
| `gamma_vals + RankBits` | 27.8 MB | ~25 MB | 仅存 ~16% 非闭式 `double`，几乎无冗余 |
| **合计** | **747.2 MB (12.54 B/tok)** | **~510～537 MB (8.5～9.0 B/tok)** | **已达绝对熵下界的 ~1.39×** |

剩余约 28% 空间几乎全来自**字节对齐以换取零解压 `mmap` 随机访问**。若改用 bit-packed 位流或 Elias-Fano 编码，工程极限约 10.0～10.5 B/token，但会拖慢 `mmap` 查询并大幅增加代码复杂度；冷归档直接叠加 `zstd` 即可吸收这部分冗余。

### 7.2 训练峰值内存拆解（900M / 100k，166.7M tokens）

- **分档平滑峰值**：**900M / 100k 为 6.69 GB（40.1 B/token）**（900M / 16k 为 **9.13 GB = 38.2 B/token**）；**10 GB / 50k（Tier 0）为 76.2 GB（37.0 B/token）**；**30 GB / 20k（Tier 2）实测为 267.3 GB（38.5 B/token）**（Tier 3 全 `U40` 亦仅 279.4 GB = 40.3 B/token）。
- **峰值瞬时工作集**出现在 `build_weiner_links` 阶段：同时驻留 `sa` + `leaf_parent` + `bwt_pos` + `st_link/len/occ/cstar` + `edge_td` + `edge_head/deg_a` + 输入流 `tokens`（32 位合计 ~32.9 B/token，叠加多线程分配器缓存约 38～40 B/token）。
- **理论与工程下界**：全内存并行构建的绝对下界约 **16～20 B/token**（32 位）；在不引入慢速 Wavelet Tree 的前提下，工程实用下界约 **24～28 B/token**（距当前约 1.4～1.6×）。要突破单机内存走向 TB 级语料，需转向外存分片构建（如外排后缀数组后按 `lcp == 0` 桶流式构建）。

### 7.3 构建耗时五阶段实测（48 线程）

| 构建阶段 | 300M (50k) | 900M (100k) | 900M 占比 | 瓶颈性质与剩余空间 |
| :--- | ---: | ---: | ---: | :--- |
| 1. `Suffix array & LCP` | 0.7 s | 2.2 s | 41% | 5/3-token 分桶 + 分批无争用前缀倍增 + 并行 Kasai；继续压榨需换数百行并行 SA-IS / DivSufSort |
| 2. `Suffix tree` | 0.2 s | 0.5 s | 9% | `lcp == 0` 边界零耦合全并行单调栈，已近内存带宽极限 |
| 3. `Weiner links` | 0.6 s | 2.0 s | 37% | 3 行直爬 LCA + Pass 1 免算 `dst` + Pass 2 并行散射，已近随机访存带宽极限 |
| 4. `Discounts & backoff` | 0.1 s | 0.5 s | 9% | 全核并行，已近内存带宽极限 |
| 5. `Compact index` | 0.3 s | 0.2 s | 4% | 全核并行，已达内存带宽极限 |
| **纯构建合计** | **1.96 s** | **5.43 s** | **100%** | **已进入多核带宽下界**；另加落盘 I/O（900M 写 2.8 GB 约 1.8 s，总计 7.2 s） |

### 7.4 推理延迟的硬件物理下界

900M（100k，模型 2.8 GB 远超 L3 缓存）下 `unpack=True` 单核吞吐 **16.9 MB/s（~3.15M tok/s ≈ 317 ns/tok）**，96M 下为 **~180 ns/tok**。每个 token 平均沿后缀链回退约 2.3～2.8 步，每步至少触发 1 次 `FlatNode`（32 B 单缓存行）与 1 次 `edge_td` 访存，在 GB 级工作集下约产生 2～3 次串行依赖的 L3 cache miss。对照 Xeon 8575C 单核随机 DRAM 延迟（~80～100 ns/miss），无损查表的物理下界约 **120～200 ns/tok**——当前推理速度已处于物理下界的 **1.15～1.5×** 以内，32 线程吞吐达 **273～447 MB/s**（51～93M tok/s）。

### 7.5 架构重构前后实测对照（串行双向 SAM → 全并行 SA + ST + 直爬 Weiner）

| 规模 / 分词器 | 构建+保存耗时 ↓ | 峰值内存 ↓ | 全阶概率最大误差 |
| :--- | ---: | ---: | ---: |
| 96M / 16k | `12.8 s` → **1.4 s**（9.2×） | `2.49 GB` → **1.08 GB**（-57%） | `0.000e+00` |
| 96M / 50k | `9.5 s` → **0.9 s**（11.0×） | `1.95 GB` → **0.82 GB**（-58%） | `0.000e+00` |
| 300M / 50k | `28.3 s` → **2.5 s**（11.5×） | `5.76 GB` → **2.43 GB**（-58%） | `0.000e+00` |
| 300M / 16k | `40.0 s` → **3.6 s**（11.0×） | `8.05 GB` → **3.19 GB**（-60%） | `0.000e+00` |
| 900M / 100k（32 位） | `85.5 s` → **7.2 s**（11.8×） | `16.04 GB` → **6.69 GB**（-58%） | `0.000e+00` |
| 900M / 16k（32 位） | `120.7 s` → **13.9 s**（8.7×） | `23.24 GB` → **9.13 GB**（-61%） | `0.000e+00` |
| 900M / 100k（强制 64 位纯构建） | `99.5 s`（含保存）→ **6.4 s** | `19.76 GB` → **10.13 GB**（-49%） | `0.000e+00` |
| 10 GB / 50k（Tier 0 纯构建，64 线程） | `47.0 min` → **1.4 min**（33.7×） | `389.9 GB` → **76.2 GB**（-80%） | `0.000e+00` |
| 30 GB / 20k（Tier 2 纯构建，64 线程） | `251.7 min` → **5.3 min**（47.2×） | `1,255.5 GB` → **267.3 GB**（-79%） | `0.000e+00` |

整个 C++17 单文件核心共 **4,766 行**（其中核心构建/打分/LOO/缓存引擎约 3,734 行，微扰引擎约 1,032 行）。
