[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [微扰](../docs/perturbation.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · [对比](../docs/distinction.md) · [日志](../docs/CHANGELOG.md) · **测试** &nbsp;|&nbsp; [English](README_en.md)

# 测试套件与验证方法

本页列出 any-gram 0.2.0 的测试步骤与判据。数值测试分别核对预测分布、逐词代价和总分。替换微扰同时使用固定门控和逐条重拟合两种参照。其余测试覆盖模型存取与迁移、接口约束、并发访问和原生绑定。

[1. 运行测试](#1-运行测试) · [2. 打分与生成](#2-打分与生成) · [3. 替换微扰](#3-替换微扰) · [4. 模型文件](#4-模型文件) · [5. 接口与并发](#5-接口与并发) · [6. 原生代码检查](#6-原生代码检查)

## 1. 运行测试

在含 `pyproject.toml` 的项目根目录执行。单元测试使用 Python 3.8+、NumPy 和标准库 `unittest`。绑定测试会用 `CXX`（默认 `c++`）编译一个小型共享库，需准备支持 C++17 的编译器。

```bash
python3 -B -m unittest discover -s tests -v
python3 -B tests/check_docs.py
```

[单元测试](test_any_gram.py)分为 8 个测试类、83 个用例。测试使用本地生成的语料和随附的初值配方。全部通过时输出 `Ran 83 tests` 和 `OK`。脚本接受类名或 `类名.方法名`，例如单独运行 §3.1 的一阶微扰用例：

```bash
python3 -B tests/test_any_gram.py TestPerturbation.test_order1_closed_form_analytical_exactness
```

[文档检查](check_docs.py)只依赖 Python 标准库。它核对公式标记、相对链接与锚点、中英文文档与代码示例的配对、源码章节引用、版本号、测试数量和参数维度等。示例的数值输出须运行代码核对，图形和公式排版须检查渲染结果。

### 发布前验证

1. 在源码目录运行上述命令。另用 `ANY_GRAM_FORCE_64=1 python3 -B -m unittest discover -s tests -v` 检查宽索引路径。大规模语料上的位宽选择见[性能基准 §2.2](../docs/benchmarks.md#22-大规模语料与索引位宽)。
2. 发布工作流先检查文档并执行 `python -m build`，再将同一个 wheel 安装到各测试环境。测试从源码包提取 `tests/` 和 `tools/`，在源码树外用 `python -I -B` 核对导入路径，执行拟合、生成与单元测试。
3. 工作流覆盖 Linux x86-64 的 Python 3.8–3.14，以及 Linux ARM64、macOS Intel 和 Apple Silicon 的 Python 3.12。各环境在首次调用时用本机 C++17 编译器构建内核。原生内存与线程检查见[第 6 节](#6-原生代码检查)。

### 测试类与覆盖范围

| 验证项目 | 测试类 | 用例数 |
| :--- | :--- | ---: |
| 总分、逐词分数、BPB、困惑度、文档重排 | `TestScoring` | 11 |
| 下一词概率或采样 | `TestNtpGen` | 2 |
| 替换前后的代价差（含一阶缓存、通用替换与高频行一致性） | `TestPerturbation` | 34 |
| 参数区段、参数隔离、格式迁移与文件损坏 | `TestPersistence` | 8 |
| 参数校验、输入格式与编辑 | `TestCoreAPI` | 10 |
| 共享模型、线程或子进程 | `TestConcurrency` | 3 |
| 编译缓存和 C 接口 | `TestBindingAndCABI` | 3 |
| 数值边界与留一/缓存回归检查 | `TestNumericalStability` | 12 |

下文的**两种模式**指基座（`cache=False`）和启用前缀缓存（`cache=True`）。如无特别说明，使用 `loo=-1` 和 `loo=1` 比较完整训练统计与文档级留一统计。对外部查询，`loo=1` 要求整篇匹配或唯一片段覆盖全部位置，见[使用指南](../docs/guide.md#22-文档级留一评测)。

边界用例分别检验以下不变量：

- **留一统计**：将完整语料的逐词快路径与追加空文档后的普通路径对照，覆盖双现状态、跨篇重复、连续失活的长后缀和长度超过 64 的区间。
- **极小概率**：长串未命中仍给回退门控贡献归因；高温采样在对数域区分极小概率。
- **替换**：空训练折使用均匀基底；相邻匹配的公共边只计一次；扩词表后，窗口外纯先验位置的代价随词表大小按对数变化。
- **接口与存盘**：迭代器可重复使用同一数组，原生句柄拒绝浅拷贝和深拷贝；两种位宽同时保存到同一路径后可校验加载。
- **初值学习**：`test_meta_init_one_step_and_pullback` 核对[复现配方](../tools/README.md#复现内置初值)中的起始表、词表、输出表摘要和任务区间。随后用一个合成任务对照公开接口的 408 个校准后门控及三项留出损失（`loo=-1`，省略 `valid_bytes`，单位为比特/token），分别用中心差分核对三组参数的方向导数。另在归因换号点按实际分支核对单侧导数，并检查边界起点的量化、更新与 `valid_bytes` 校验。

## 2. 打分与生成

### 2.1 下一词概率与逐词损失的一致性

`ntp(prefix)` 返回下一词的完整概率向量。验证时将各候选词分别追加至同一前缀，比较 `bits(..., token_wise=True)` 返回的末词损失与对应概率的负对数。两条路径使用完整模型计数，打分时设 `loo=-1`。

```python
import numpy as np
from any_gram import AnyGram

docs = [[0, 1, 2], [0, 1, 3], [1, 2, 1, 2]]
prefix = [0, 1]
with AnyGram().fit(docs, vocab_size=5) as lm:
    opts = dict(order='inf', cache=True)
    p = lm.ntp(prefix, **opts)
    batch = [prefix + [w] for w in range(lm.vocab_size)]
    costs = lm.bits(batch, loo=-1, token_wise=True, **opts)
    last = np.array([a[-1] for a in costs])
    assert abs(p.sum() - 1) <= 1e-13
    np.testing.assert_allclose(-np.log2(np.maximum(p, 1e-300)), last,
                               atol=1e-12, rtol=0)
    print(len(p), round(float(p.sum()), 12))  # 5 1.0
```

**`test_ntp_exactness`**

正式用例使用含重复片段和共享前缀的合成文档。词表大小为 220；15 个前缀、5 个阶数（1、2、3、5、无穷阶）和两种模式共得到 150 个分布。每个向量必须是长度为 220 的 `float64` 数组，元素有限且非负。概率和偏离 1 至多 $`10^{-13}`$，代价最大绝对差至多 $`10^{-12}`$ 比特。

**`test_prefix_cache_deep_suffix_disambiguation`**

令长度为 64、95、128、256 的后缀各有两个不同后继，再向左延长一个词时只剩一个后继。按该层的门控直接计算期望分布，与有限阶及无穷阶的 `ntp()` 和逐词打分核对；另将逐步取最大概率的结果与贪心生成对照。

**`test_probability_distribution_normalization`**

另一项检查只用逐词分数。对固定的 12 词前缀，枚举 24 个候选词，将末词代价 $`b_w`$ 换回概率。两种模式下分别测 1、2、4 和无穷阶，要求 $`\sum_w 2^{-b_w}`$ 与 1 的绝对差小于 $`10^{-12}`$。

### 2.2 逐词损失与总分的关系

**`test_bits_train_bits_bpb_ppl_and_multi_order`**

语料中包含空文档、单词文档和 120 个相同 token 组成的文档。测试先检查 `base_params` 和 `cache_params` 的形状与有限性，再分两步验证：

1. 组合两种模式、1、2、5 和无穷阶、两种 `loo` 取值。每组逐词代价之和与 `bits()` 总分的绝对差须小于 $`10^{-9}`$ 比特。
2. 启用前缀缓存，按 `[1, 2, 4, 'inf', 2]` 查询，核对顺序、重复阶数和逐阶查询的结果。对最长 5 个词的文档批次，检查 `[5, 6, 64, 'inf', 6]` 只调用两次原生打分。用 `bits(docs, loo=1)` 核对 `train_bits()`；用总比特数除以总字节数核对两种 BPB，用每个 token 的平均比特数取 2 的幂核对无穷阶 `ppl()`。

若只有 BPB 不同，先核对分母是否为原文的总字节数。若只有训练集打分不同，先显式对齐 `loo`：`bits()` 默认关闭，`train_bits()` 默认开启。

**重叠率阈值。** `test_numeric_loo_contract` 核对七个方法的默认值、非法输入与不同训练阈值的等价性。`test_overlap_coverage_and_ties` 按一阶词频直接复算重复副本、摘录、不连续匹配、并列与阈值边界。`test_excerpt_excludes_source_at_all_orders` 删除来源文档后重建索引并沿用原门控，对照两种索引位宽、两种缓存设置下的一阶、二阶、三阶和无穷阶逐词代价。

`test_high_branching_and_shared_source_excerpts` 从同一篇文档的 18 个连续起点各取 19 个词。词 0 有 80 个不同后继。测试以删去来源文档、沿用原门控的重建模型为参照，逐词核对打分。

**`test_unbounded_training_walk_and_refits`**

在包含空篇、重复篇和长重复片段的语料上，开启前缀缓存，用 `bits(docs, loo=1, cache=True)` 核对拟合后及重载后的无穷阶训练总分。另对基座分别做一次拆分和一次合并，比较批量和逐条调用 `delta_bits(..., exact=True)` 的结果。

**`test_finite_top_counts_across_orders_and_loo_bins`**

每篇都形如 `[0, 1, y]`，上文 `[1]` 与 `[0, 1]` 的后继频次相同。交替查询二阶、三阶和二阶，用直接计数核对末词的代价。留一时行总数分别从 5、33、257 降到 4、32、256，覆盖全部三个分箱边界。

**`test_document_order_invariance`**

将 60 篇训练文档按种子 101、202、303 分别重排，用 4 个线程重新拟合。与原排列相比，基座和前缀缓存的参数最大绝对差须分别小于 $`10^{-13}`$ 和 $`10^{-12}`$。另用 10 篇文档核对两种模式的无穷阶总分，绝对差须小于 $`10^{-10}`$ 比特。重排保留每篇内部的 token 顺序和文档边界。

### 2.3 生成与采样验证

**`test_gen_sampling_and_validation`**

贪心生成时，从两个前缀分别出发，每次追加一个词，并检查它是否等于 `argmax(ntp(prefix))`。每条序列检验 32 步，覆盖两种模式和 §2.1 的五个阶数。

随机生成时，固定前缀，对每种模式用 10,000 个种子各生成一个词，设经验频率为 $`\hat p_w`$，`ntp()` 给出的概率为 $`p_w`$。在无穷阶、`temperature=1` 下，测试要求总变差距离 $`\frac{1}{2}\sum_w \vert\hat p_w-p_w\vert\lt0.03`$。此外还检查固定种子的重复调用、选定的两个种子产生不同序列、首次命中 `eos_token` 时保留该词、`max_tokens=0` 和参数校验。`ntp()` 和 `gen()` 均须拒绝 `str` 和 `bytes` 前缀，包括空串。

## 3. 替换微扰

### 3.1 一阶替换的数值验证

定义 $`\Delta`$ 为改写后的总比特数减去改写前的总比特数。取 `docs = [[0, 2], [0, 1]]`、`vocab_size=3`，将 `2` 拆为 `0, 1`。一阶留一打分时，每篇的预测概率由另一篇提供。

**`test_order1_closed_form_analytical_exactness`**

平滑常量为 $`10^{-4}`$。用 $`N`$ 表示另一篇的 token 数，把一阶概率写成 $`(10000c_w+1)/(10000N+3)`$。记 $`a=1/20003`$、$`b=10001/20003`$、$`c=20001/30003`$、$`d=1/3`$。把每篇所有位置的概率相乘：

| 评分对象 | 改写前 | 改写后 | 概率比（后 / 前） |
| :--- | :--- | :--- | ---: |
| 第一篇：`[0, 2]` 变为 `[0, 0, 1]` | $`ba`$ | $`b^3`$ | $`b^2/a`$ |
| 第二篇：`[0, 1]` | $`ba`$ | $`cd`$ | $`cd/(ba)`$ |

$$
\Delta=-\log_2\left(\frac{b^2}{a}\cdot\frac{cd}{ba}\right)=-\log_2\frac{20001\cdot20003}{9}\approx-25.405788.
$$

第二篇没有 `2`，但预测它所用的词频也变了。只计算第一篇会漏掉约 13.118 比特的节省。测试要求 `exact=False`、`exact=True` 和实际调用 `replace()` 前后的训练总分差均与手算值相差至多 $`10^{-12}`$ 比特。推导见[一阶计数公式](../docs/perturbation.md#41-一阶计数公式)。

**`test_unigram_nonoverlapping_counts`**

用独立加载的模型分别实施每条规则，再以 `train_bits(order=1)` 的前后差核对批量微扰。测试组合两种 `loo` 和两种 `exact` 取值，覆盖扩充词表、重复规则、篇界两侧不能合并的词和可能重叠的匹配。例如 `[0, 0]` 在连续五个 `0` 中出现四次，`replace()` 从左到右只能替换两次。要求每条规则的绝对误差不超过 $`10^{-12}`$ 比特。

**`test_unigram_loo_across_batches`**

将 1,025 条不同的合并规则、一条拆分规则和一条重复规则放入同一请求，覆盖多词匹配按 1,024 条规则分批处理的边界。参考值由改写后的文档直接逐词计算留一概率得到。两种 `exact` 取值下的绝对误差均须在 $`10^{-11}`$ 比特以内。

### 3.2 重校准与快速估计的验证

检验计数更新时，参照模型在改写后的语料上重建索引并沿用原门控。检验 `exact=True` 时，参照模型还要重新校准。快速路径的相关系数与符号一致率是针对下列固定用例的回归判据；实际语料的误差分布见[性能基准 §4.2](../docs/benchmarks.md#42-逐条核对-48-条规则)。

**`test_bigram_delta_matches_fixed_gate_rebuild`**

对四条规则分别用 `bytes.replace()` 逐篇改写，重建索引后移植原模型的两组门控，再计算二阶总分。另加入一篇包含全部 256 种二元组的文档，在单线程下依次应用各条规则，检查计数表扩容和逐篇、逐规则的计数恢复。对比留一与完整计数、缓存开与关的四种组合，要求共享计数路径的微扰与重建结果相差不超过 $`10^{-10}`$ 比特。

**`test_wide_cross_document_depth`**

同一后缀状态代表多个匹配深度。测试在 64 位索引中构造跨越文档边界的状态，仅将其溢出表中的最大物理长度改到 $`2^{32}`$ 附近。篇内可用的后缀、后继和计数均相同，要求拆分及通用替换的比特差逐位一致。

**`test_delta_bits_sign_and_refit_agreement`**

对 80 篇合成文档应用 `[20] → [1, 2]`。在两种模式下，用另一份模型执行 `replace()`，求改写后与改写前的 `train_bits()` 之差。这个差值与 `delta_bits(..., exact=True)` 的绝对误差须在 $`10^{-8}`$ 比特以内。两条路径均使用无穷阶、`loo=1` 和单线程。

随后换用一批 20 条拆分规则：

- 两种模式都检查默认模式与显式 `exact=False` 一致，检查 `delta_bpb()` 的分母，并以 $`10^{-3}`$ 比特的绝对容差比较单线程与 4 线程的快速结果。
- 与 364 阶固定门控的结果相比，快速估计的 Pearson 相关系数须大于 0.95，按 $`\Delta\lt0`$ 决定是否拆分的一致率须至少为 85%。与 `exact=True` 重校准结果相比，相关系数须大于 0.85，基座和前缀缓存的一致率须分别至少为 85% 和 75%。
- 对前 4 条规则，组合一阶、两种 `loo` 和两种 `exact` 取值。默认调用须与 `cache=False` 逐项相等；开启缓存时，批量与逐条调用的最大绝对差须小于 $`10^{-11}`$ 比特。

**`test_perturb_single_batch_and_shuffle`**

单线程分别计算一批规则和其中的每一条，要求最大绝对差为 0。使用 8 条规则（含 2 条右侧含源词的拆分），关闭缓存时测 `loo=1`，开启缓存时测两种 `loo` 取值，分别查一阶和无穷阶。用 3 种排列重训后，增量最大绝对差须小于 $`10^{-12}`$ 比特。另以两篇合计 23 字节的文档检验双现状态：交换两篇文档或插入空文档，两种模式下的快速估计均须在同一容差内保持一致。

**`test_frequent_row_thread_stability`**

在 160 篇各含 768 个词的文档中，每隔三个位置放入同一个词，让少数行累积大量更新。用 1 个和 4 个线程分别加载同一份模型，比较 512 条拆分的无穷阶快速增量。绝对容差为 $`10^{-3}`$ 比特，相对容差为 $`3\times 10^{-5}`$。

**`test_private_predecessor_thread_stability`**

将 `[2, 3]` 合并为 `[5]`，使 `[1, 2]` 失去一个仅在命中文档中出现的前驱。两组语料都在同一份模型上比较单线程与双线程的快速增量，绝对容差为 $`10^{-4}`$ 比特。双线程结果还须与固定门控重建对是否节省比特给出相同判断。

**`test_nonoverlapping_window_coverage`**

在周期串中从左向右选取不重叠的 `[0, 3, 0]`。把 `[1, 2]` 从最后一个有效窗口之后再向右移动两个位置，比较仅交换这两个目标词的两条规则。两者的增量之差应保持一致。若被跳过的匹配也会延长窗口，第一次放置的 `[1, 2]` 将漏计全局项。覆盖两种索引位宽和缓存开关。

**`test_document_start_coverage`**

检验多词源串覆盖全部或部分文首的情况。用等长重命名将分子项与篇长变化隔离，涵盖留一后计数为零的文首。对全部文首命中的两篇相同文档，再检查合并到已有 ID 和新 ID 的增量。两种索引位宽、三种无穷阶快速路径都与逐条重建对照。

另将文中出现的 `[1, 2, 1]` 缩为 `[1]`，覆盖空训练折、不同篇长和未命中文档，核对文首分母的对数差。

**`test_general_internal_support`**

用两篇相同文档和重复源词检验块内支持集。将整篇改写为 2 至 256 个相同的词，续接基底只有两种入边，所有更高阶的非空行都只有这个后继。以经验文首代价为下界，再加上其余位置的续接基底代价作为上界。另对两侧共有二元组、词序互换和内部新增边，与固定门控重建逐项对照。

**`test_long_chain_adjoint_capture`**

用长重复串检查快速微扰的归因记录。在 151 词重复段上，将完整逐层回放的参照值与按各篇词频和篇长独立计算的文首代价变化相加，再用 96 和 301 词重复段比较稀疏与稠密批次，覆盖两种索引位宽和三种快速打分路径。绝对容差为 $`10^{-6}`$ 比特。

**`test_rounded_unit_probability_keeps_row_credit`**

五篇文档共享 1,024 个词，末词预测概率可舍入为 1。在共享段中间换入各篇的文首词，使共享后缀缩短为 512 个词。沿用相同门控，核对末词代价从低于 $`10^{-15}`$ 升到高于 $`10^{-14}`$ 比特，拆分 `[1] → [2, 3]` 的快速增量之差须在 $`10^{-8}`$ 比特以内。

**`test_split_overlapping_row_feedback`**

比较单符号长串、中间打断的三词周期串和混入 10 万个无关词的长串。对改写后的语料另建索引，装入原模型的 408 个门控，独立计算完整比特差。混批中触发重叠检查的拆分及其重复项须与该参照相符，其他规则须与分开评估的结果相符，两种缓存模式的绝对容差均为 $`10^{-8}`$ 比特。另在未扣除训练文档时反转文档顺序，核对局部行缺少重合记录时的拆分增量，绝对容差为 $`10^{-10}`$ 比特。

**`test_sparse_dense_frequent_row_parity`**

在词表大小为 4,096 的 500 篇 1,024 词文档中周期性植入高频词。取 12 条拆分规则作为稀疏批次（$`12\times 24\lt V`$），再追加 168 条规则形成稠密批次（$`180\times 24\ge V`$）。分别用 1 个和 4 个线程运行 `(loo, cache)` 为 `(1, False)`、`(1, True)` 和 `(-1, True)` 的三组测试。比较前 12 条规则的稀疏与稠密结果、单线程与多线程结果，相对容差为 $`10^{-6}`$，绝对容差为 $`10^{-4}`$ 比特。

**`test_rule_buffers_and_validation`**

用重复写入同一对数组的生成器逐条提供规则，和普通列表逐项比较。检查非连续切片、不同字节序、长序列、重复规则、空批次和零增量的符号。对空侧、非法词 ID 和偏移溢出检查异常。

**`test_delta_bits_self_containing_dup_and_long_rules`**

检查无穷阶基座。右侧包含源词的拆分仍走快速路径，要求数值有限且与 `exact=True` 的相关系数大于 0.90。一批中有一条规则的右侧长达 260 个 token 时，默认调用会转入重校准，要求与 `exact=True` 的最大绝对差小于 $`10^{-10}`$ 比特。拆成两个相同 token 时，要求快速估计与重校准的相关系数大于 0.90。右侧长 64 个 token 的批次只检查数值有限。具体条件见[路径选择表](../docs/perturbation.md#14-批量规则的计算路径)。

**`test_order1_independent_cache_and_fast_perturb`**

在词表大小为 96、80 篇各长 90 词的局部主题突发语料上验证一阶前缀缓存及其专用快速微扰路径（`dispatch_unigram_cache_gains`）：

- 检查 `cache_params` 共 324 个有限门控且均落在 $`(0, 1)`$ 内，末尾 11 个独立 `order=1` 门控与高阶一阶层门控不同。
- 核对 `order=1, cache=True` 以及 `order=2`、`'inf'` 下 `ntp()` 与 `bits(..., token_wise=True)` 的逐词一致性（最大绝对差小于 $`10^{-12}`$ 比特），并确认突发语料上 `order=1` 开启前缀缓存可降低训练留一损失。
- 对 20 条拆分规则在两种 `loo` 取值下测试 `order=1, cache=True` 快速微扰：默认结果与显式 `exact=False` 的最大绝对差须小于 $`10^{-11}`$ 比特；与 `exact=True` 的 Pearson 相关系数须大于 0.99，符号一致率须至少为 95%。

另将 `[0, 0]` 中每个词分别展开为 256 个 `0` 或 256 个 `1`。留一后训练折为空，篇内始终只有一个词种，可直接用词频门控逐项计算增加的 510 个位置的比特数。用此结果核对重复词和自包含拆分的重数上限。

**`test_general_prefix_and_source_support`**

用具有多个不同左邻的源串，分别检查缩短为真前缀和在源词前插入一词两种规则。两种索引位宽和缓存开关下，快速估计、固定门控完整打分与逐条重拟合的增量均须在前一例为负、后一例为正。另在 8 篇单词文档中重复文首词，检查局部重算和全局分子修正不会重复计数。

**`test_general_prefix_followers`、`test_general_right_count_coverage`**

把连续的 3 或 4 个 `0` 缩为至少含两个词的真前缀，核对基座在多个偏移处跨过新边界的后继计数。另将同源展开或合并规则成批打分，让右侧词在留一后保留计数或降为零，检查局部重算与全局修正只计一次。后一项覆盖三种无穷阶快速路径。两项都与八阶固定门控重建比较，绝对容差为 $`10^{-10}`$ 比特。

**`test_general_full_target_right_context`、`test_general_adjacent_matches_have_one_boundary`**

缩短为真前缀时，覆盖右邻匹配、右邻不匹配和前后缀重合，三组基座快速估计与固定门控打分相差须小于 3 比特。对连续命中及间隔一、两个词的命中，构造逐块替换与整段替换等价的语料，比较两种写法的基座增量，绝对容差为 $`10^{-10}`$ 比特。

**`test_split_cache_boundaries`**

将单篇文档中的词拆分为两到三个子词，覆盖左邻、右邻、相邻命中和重复子词。另检查原文档至多含一个词时，拆分后从第二个子词起可使用缓存。以固定门控重建为参照，两种索引位宽的绝对容差均为 $`10^{-10}`$ 比特。

**`test_cache_replay_changed_suffix_rows`**

仅有一篇文档时，留一后的全局基座均匀。用共享前缀内的重复、缩短为真前缀、单词自包含展开和窗口外的受影响转移四个例子检验缓存重放。开启缓存的快速增量与固定门控完整打分的绝对差至多为 0.2 比特。另用 `[0, 1, 1] → [0, 1, 0]` 连续两次命中，核对共享前缀的后继从一种增至两种时，快速结果与固定门控重算相差不超过 $`10^{-10}`$ 比特。

**`test_general_replacement_perturbation`**

在词表大小为 80、120 篇各长 150 词的合成语料上验证无穷阶通用替换快速微扰路径（涵盖 $`2\to 1`$ 新词与词表内合并、$`3\to 1`$、$`2\to 2`$ 等长替换、$`2\to 3`$ 扩张、$`1\to 1`$ 双射重命名与合并、$`1\to 2`$ 新词拆分及自重叠规则 `aa -> V`）：在两种模式下检查数值有限性、单条与批量一致（绝对容差 $`10^{-11}`$ 比特）、1 线程与 4 线程一致（绝对容差 $`10^{-3}`$ 比特）以及与 `exact=True` 的 Pearson 相关系数大于 0.90。

**`test_mixed_split_and_general_batch_invariance`**

将 10 条词表内拆分规则与 7 条合并/通用 $`p\to q`$ 规则混合在单次 `delta_bits()` 调用中，验证两种模式下混合批次输出与分别执行拆分批次和通用批次的结果在单线程下一致（绝对容差 $`10^{-11}`$ 比特）。随机交错两类规则后再按规则顺序核对。4 线程与单线程的绝对容差为 $`10^{-3}`$ 比特。

### 3.3 边界条件与语料评测

训练折为空时，基座使用均匀分布，前缀缓存仍可利用篇内统计。例如，语料仅有 `[0, 1, 2]`、词表大小为 4 时，基座留一代价为每词 2 比特。将 `[0, 1]` 合并为 `[3]` 时，代价减少 2 比特；替换为 `[3, 2]` 时，代价差为零。`test_general_empty_training_fold` 的绝对容差为 $`10^{-12}`$ 比特。

其余通用替换用例覆盖连续匹配的共享边界、完整右上下文、新后继去重，以及扩词表后的先验概率。评估剪枝效果时，按相同原文和字节数比较不同词表的 BPB，并另行报告每个 token 对应的原文字节数。参见[替换微扰](../docs/perturbation.md)和[基准测试](../docs/benchmarks.md)。

## 4. 模型文件

### 4.1 保存与加载的一致性

**`test_joint_training_and_save_after_replace`**

对空篇、单词文档、`ntp([])` 和 `gen([], max_tokens=1)`，启用缓存与基座结果相同。重载后用 `cache=True` 查询 6、7 阶，要求 `train_bits()` 与 `bits(docs, loo=1)` 的差值四舍五入到小数点后 10 位为零。原路径再次保存，逐字节核对文件。对空篇和单词文档组成的语料，加载后用 `replace()` 增加篇长并直接保存，比较重载结果与重新拟合的模型。

**`test_save_load_roundtrip`**

用 250 字节的文件名保存，分别按 `verify=False` 和 `verify=True` 加载。路径中含空字节时，保存和加载均须抛出 `ValueError`，并保留原文件。以目录为目标触发替换失败时，须清理临时文件。

重载后要求词表大小和训练 token 数相同，408 个参数逐项相等，两种模式的评测总分差小于 $`10^{-11}`$ 比特，训练留一总分差小于 $`10^{-10}`$ 比特。

两种模式下逐项比较 `ntp()` 和固定种子的 `gen()`。`delta_bits()` 覆盖一阶、二阶和无穷阶；无穷阶并行快速估算的绝对容差为 $`10^{-5}`$ 比特，其他比较（包括无穷阶逐条重训）为 $`10^{-10}`$ 比特。

**`test_parameter_section_and_recalibration`**

直接读取参数区段开头的 84 个归一化门控，按计数档乘以 1、2、3 后与 `base_params` 逐项比较。其余 324 个双精度数是缓存门控：前 313 个与基座合计 397 个，服务高阶模型；末尾 11 个供独立的一阶缓存使用。分别将两组缓存参数置为 0.25，验证只有对应阶数的打分发生变化。

在词表大小为 220 的语料上，比较两种模式的 `train_bits()`、`bits(docs, loo=1)` 与逐词代价之和。重载后核对参数及前 8 篇文档的总分。合并一个实际出现的二元组后，检查缓存参数已重新校准、两种模式的总分有限且为正。

### 4.2 文件异常与加载校验

**`test_corrupted_agm_files_raise_value_error`**

用空文件、短文件、错误魔数（非 `ANYGRAM2`）、异常版本号（非 `2`）、两种截断、词表大小为 0、状态数为 0 以及模式标签清零等 9 个样例，检查默认加载是否抛出 `ValueError`。

**`test_verify_blocks_downgrade_and_section_table_tampering`**

从有效模型文件出发，每次改动一处，区分结构检查和校验和检查：

| 改动 | 测试中的预期结果 |
| :--- | :--- |
| 清除校验和标志 | 默认加载成功，`verify=True` 拒绝 |
| 改为格式版本 0、1、3 或 5 并清除校验和标志 | 两种加载方式均拒绝 |
| 在文件中部翻转一位 | `verify=True` 拒绝 |
| 将头部的一阶平滑标记改成 0.5 | 两种加载方式均提示重新拟合 |
| 构造后缀链接自环、篡改边表/布局标志、交换段偏移、段重叠、标签重复、未对齐或段数异常 | 默认加载拒绝 |
| 追加未知数据段并调整目录 | 默认加载跳过可选段，拒绝必选段 |

**`test_convert_v1`**

0.2.0 的加载器拒绝直接打开 0.1.3 的 `ANYGRAM1` 文件。测试验证[转换工具](../tools/convert_v1.py)对 2/4 字节 token 流、64 位布局、空文档、并发创建与悬空符号链接的覆盖保护和损坏文件的处理。对转换结果与直接 `fit()` 的模型，逐项比较基座和缓存参数、两种模式的评测分数、训练留一分数与下一词分布。一阶专用旧文件仅含词频，转换工具应拒绝转换。

**`test_schema_and_required_parameters`**

`ANYGRAM2` 文件的格式版本为 `2`，128 字节头部后是每项 24 字节的目录。头部 `80..87` 字节写零，默认加载忽略其值，重存恢复为零；改动这些字节后，`verify=True` 须检出校验和不符。

必选参数段 `0x200` 含 408 个 `double`。篡改模式标记 `F408`、标志保留位、头部 `112..127` 字节、参数段标签、元素宽度或数量、删除整个参数段，均须在两种 `verify` 设置下触发 `ValueError`。检查基座和缓存门控的闭区间端点，拒绝非有限值及越界值；区间内的改动由 `verify=True` 检出。参见[模型文件格式](../docs/implementation.md)。

## 5. 接口与并发

### 5.1 模型和输入的边界条件

`TestCoreAPI` 直接检查 Python 接口。遇到同一批数据在不同输入格式下得分不同的情况，先查看 `_pack()` 识别出的篇数和篇长。

| 测试方法 | 检查内容 |
| :--- | :--- |
| `test_version_and_model_properties` | 版本号（`0.2.0`）、公开名称、只读的 `vocab_size` 与 `total_tokens`，以及 `base_params` 的形状 `(7, 4, 3)` 和有限性。 |
| `test_public_api_signatures` | 核对 10 个公开方法的参数顺序。打分、预测、生成和微扰默认 `cache=False`；保存签名为 `save(path)`。 |
| `test_constructor_validation_unfitted_and_freed_errors` | 构造参数与 `n_threads` 的取值范围；未拟合及 `free()` 后，访问参数、打分、预测、编辑、微扰和保存等操作应抛出 `RuntimeError`。 |
| `test_single_vocab_empty_corpus_and_repeated_expanding_replace` | 空训练集显式指定词表时返回均匀分布；单词项词表的预测代价为零；连续替换使词表大小从 4 变为 5 再到 8，并核对命中数和 token 数。 |
| `test_pack_edge_cases_int32_zero_copy_loo_and_bpb` | 两个列表组成的元组按两篇文档读取；两个一维 NumPy 数组组成的元组表示 `(flat, lengths)`。用 `np.shares_memory` 检查连续 `uint32` 和非负 `int32` 数组的复用，并检查负 ID、`loo` 类型和 `byte_lens`。 |
| `test_matrix_inputs_and_alignment` | 检查二维输入的篇长、步幅、空行、字节序、对齐和缓冲区复用。 |
| `test_validation_before_consuming_inputs` | 核对选项校验先于迭代器消费，检查 NumPy 标量类型和混入布尔值的 ID 序列。 |

### 5.2 线程与进程

**`test_concurrent_parameters_save_and_bits`**

在同一个模型上先后运行两组线程，每个线程执行三轮：

1. 8 个 Python 线程分组读取门控参数、保存、打分或计算微扰。同一实例的原生调用受 Python 层的 `RLock` 保护。
2. 等第一组结束，再由 6 个线程直接调用 C 接口 `ag_cache_params`、`ag_save` 或 `ag_bits`。每次 `join()` 等待上限为 60 秒。两组保存的文件都用 `verify=True` 重新打开并打分。

**`test_fork_after_pool_warmup_does_not_deadlock`**

父进程先用 4 个线程拟合并打分，随后通过 `fork` 创建子进程。子进程自行拟合另一个模型、打分并计算一批拆分，父进程最多等待 30 秒。Python 3.12 在多线程进程中调用 `fork` 时可能报告 `DeprecationWarning`。多进程应用可让各个工作进程自行加载模型，见[资源管理](../docs/implementation.md#62-内存共享与并发控制)。

### 5.3 编译与绑定

**`test_binding_readonly_fallback_flock_and_shlex_cxx`**

将模拟包目录设为只读，验证程序能在 `$XDG_CACHE_HOME/any-gram` 编译并复用动态库。编译命令附带 `-O3`，在子进程中调用加法函数核对 `20 + 22 = 42`，子进程退出后再清理文件。在有 `fcntl` 的平台上，另模拟 `flock` 返回 `ENOLCK`，通过指向已有动态库的符号链接验证回退流程。

运行该用例的用户应受目录只读权限约束，临时目录应允许加载动态库。

**`test_bytepiece_trainer_callbacks`**

模拟 BytePiece 1.0.1 和 1.0.2 的训练器回调，通过 `ag_fit_trainer` 创建句柄，用 `ag_free(void*)` 释放。对一阶、三阶和无穷阶，组合 `loo` 的四个取值（`-1`、`0`、`0.5`、`1`）和两种模式，检查以下约定：

- `ag_score_ex` 的总分、逐词代价分别与 `train_bits()`、`bits(..., token_wise=True)` 对齐；`ag_score_delete_words_ex` 返回的左右收益之和等于 `-delta_bits()`，计数等于训练词频。候选中包含重复项和未出现的词。
- `options=0` 使用基座，`options=1` 开启前缀缓存。直连接口 `ag_score_loo` 和 `ag_score_delete_words` 省去最后的 `options` 参数；返回值、逐词代价、左右收益和计数与相应扩展接口传入 `0` 时逐项相等。
- 扩展接口拒绝 `0` 和 `1` 之外的选项，测试取 `-1`、`2`、`3`、`4` 和 `256`。两组接口都要拒绝负阶数、非有限或大于 1 的 `loo` 和非法拆分偏移。

**`test_c_abi_null_pointers_and_exports`**

将 C++ 源码中 `ag_*` 导出声明与 18 个绑定符号对照，核对参数个数。门控个数须分别为 84 和 324。对 10 个返回错误消息的接口逐一检查空指针。非法 ID 和缺失的篇长数组须触发 `ValueError`，并保持原训练总分。

## 6. 原生代码检查

以下可选检查适用于已安装相应 GCC 运行库的 Linux 环境。将代码保存为项目根目录下的 `smoke.cpp`，编译时直接包含 C++ 引擎。程序在嵌套并行调用中验证空分片的桶排序，再用两个线程对同一模型打分，核对 §3.1 的微扰值并释放句柄。

```cpp
#include <cassert>
#include "any_gram/_core.cpp"

int main() {
    ag::parallel_for(2, 2, [](size_t, size_t, int) {
        std::vector<uint32_t> order;
        ag::PerturbTurboBase<uint32_t>::parallel_bucket_sort_desc(
            16384, 2, 1, [](size_t i) { return i; }, order);
        assert(order.size() == 16383);
        for (size_t i = 0; i < order.size(); ++i) assert(order[i] == 16383 - i);
    });

    const uint32_t ids[] = {0, 2, 0, 1}, lengths[] = {2, 2};
    ag::Session* model = nullptr;
    assert(!ag_new(ids, lengths, 2, 3, 2, &model));

    auto score = [&] {
        double bits = 0;
        assert(!ag_bits(model, ids, lengths, 2, 0, -1.0, true, nullptr, &bits));
        assert(std::isfinite(bits));
    };
    std::thread worker(score);
    score();
    worker.join();

    const uint32_t rule[] = {2, 0, 1}, offsets[] = {0, 1, 3};
    double delta = 0;
    assert(!ag_delta_bits(model, rule, offsets, 1, 1, 1.0, false, true, &delta));
    assert(std::abs(delta + std::log2(20001.0 * 20003 / 9)) <= 1e-12);
    ag_free(model);
}
```

**内存与未定义行为。** 用 AddressSanitizer 和 UndefinedBehaviorSanitizer 构建，运行时开启泄漏检测：

```bash
g++ -O0 -g1 -std=c++17 -pthread -fno-omit-frame-pointer -I. \
    -fsanitize=address,undefined smoke.cpp -o smoke-asan
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./smoke-asan
```

**线程访问。** 另行编译 ThreadSanitizer 版本，检查本次并发打分中实际发生的访问：

```bash
g++ -O0 -g1 -std=c++17 -pthread -fno-omit-frame-pointer -I. \
    -fsanitize=thread smoke.cpp -o smoke-tsan
TSAN_OPTIONS=halt_on_error=1 ./smoke-tsan
```

两个程序正常运行时均以状态码 0 退出，无需输出。这里的检查范围是 `smoke.cpp` 触发的原生调用；涉及 Python 参数校验、文件存读和子进程的测试见第 1 节。
