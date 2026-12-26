[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [微扰](../docs/perturbation.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · [对比](../docs/distinction.md) · [日志](../docs/CHANGELOG.md) · **测试** &nbsp;|&nbsp; [English](README_en.md)

# 测试套件与验证方法

测试套件覆盖打分、预测与生成、替换微扰、词类建模、模型持久化、接口校验及并发调用。各节列出测试用例、参照值的计算方法及通过条件。文档检查和 C++ 原生检查分别见第 1、6 节。

[1. 运行测试](#1-运行测试) · [2. 打分与生成](#2-打分与生成) · [3. 替换微扰](#3-替换微扰) · [4. 文件与词类](#4-文件与词类) · [5. 接口与并发](#5-接口与并发) · [6. 原生代码检查](#6-原生代码检查)

## 1. 运行测试

在含 `pyproject.toml` 的项目根目录执行。单元测试使用 Python 3.8 及以上版本、NumPy 和标准库 `unittest`。请准备支持 C++17 的 `g++`：即使已经有编译好的模型引擎，绑定测试也会单独调用 `g++` 编译一个小型共享库。

```bash
python3 -B -m unittest discover -s tests -v
python3 -B tests/check_docs.py
```

[单元测试](test_any_gram.py)包含 8 个测试类，数据均在本地生成。全部通过时最后一行输出 `OK`。脚本接受类名或 `类名.方法名`，例如单独运行 §3.1 的一阶微扰用例：

```bash
python3 -B tests/test_any_gram.py TestPerturbation.test_order1_closed_form_analytical_exactness
```

[文档检查](check_docs.py)只使用 Python 标准库，检查数学标记、相对链接、锚点、双语文件配对、版本号和内部代号。它还检查 `_core.cpp` 文件头的区段起始行，以及实现篇和微扰篇引用的区段编号。示例输出和图形排版需分别通过运行示例和查看渲染结果确认。

### 测试类与覆盖范围

| 验证项目 | 测试类 | 用例数 |
| :--- | :--- | ---: |
| 总分、逐词分数、BPB、文档重排 | `TestScoring` | 5 |
| 下一词概率、贪心生成与采样 | `TestNtpGen` | 3 |
| 替换前后的代价差 | `TestPerturbation` | 7 |
| 按需拟合、保存、加载、文件损坏 | `TestPersistence` | 4 |
| 词类留一打分、存读与重新拟合 | `TestCls` | 2 |
| 参数校验、输入格式与编辑 | `TestCoreAPI` | 4 |
| 共享模型、线程或子进程 | `TestConcurrency` | 2 |
| 编译缓存和 C 接口 | `TestBindingAndCABI` | 2 |

下文的**四种配置**指基座、仅前缀缓存、仅词类、同时启用两者。`cache` 和 `cls` 都取布尔值。容差是相应用例的断言条件。

## 2. 打分与生成

### 2.1 下一词概率与逐词损失的一致性

`ntp(prefix)` 返回下一词的完整概率向量。验证时将各候选词分别追加至同一前缀，比较 `bits(..., token_wise=True)` 返回的末词损失与对应概率的负对数。两条路径使用完整模型计数，打分时设 `loo=False`。

```python
import numpy as np
from any_gram import AnyGram

docs = [[0, 1, 2], [0, 1, 3], [1, 2, 1, 2]]
prefix = [0, 1]
with AnyGram().fit(docs, vocab_size=5) as lm:
    opts = dict(order='inf', cache=True, cls=True)
    p = lm.ntp(prefix, **opts)
    batch = [prefix + [w] for w in range(lm.vocab_size)]
    costs = lm.bits(batch, loo=False, token_wise=True, **opts)
    last = np.array([a[-1] for a in costs])
    assert abs(p.sum() - 1) <= 1e-13
    np.testing.assert_allclose(-np.log2(np.maximum(p, 1e-300)), last,
                               atol=1e-12, rtol=0)
    print(len(p), round(float(p.sum()), 12))  # 5 1.0
```

**`test_ntp_four_quadrants_exactness`**

正式用例把词表扩到 220 项，使用含相关词群的合成文档。它检查细类标签的种数多于右移两位所得的粗类数，再组合 15 个前缀、5 个阶数（1、2、3、5、无穷阶）和四种配置，共检查 300 个分布。每个向量必须是长度为 220 的 `float64` 数组，元素有限且非负。概率和偏离 1 至多 $`10^{-13}`$，代价最大绝对差至多 $`10^{-12}`$ 比特。

**`test_probability_distribution_normalization`**

另一项检查只用逐词分数。对固定的 12 词前缀，枚举 24 个候选词，将末词代价 $`b_w`$ 换回概率。四种配置下分别测 1、2、4 和无穷阶，要求 $`\sum_w 2^{-b_w}`$ 与 1 的绝对差小于 $`10^{-12}`$。

### 2.2 逐词损失与总分的关系

**`test_bits_train_bits_bpb_ppl_and_multi_order`**

语料中包含空文档、单词文档和 120 个相同 token 组成的文档。测试分两步：

1. 组合四种配置、1、2、5 和无穷阶、两种 `loo` 取值。每组逐词代价之和与 `bits()` 总分的绝对差须小于 $`10^{-9}`$ 比特。
2. 同时启用两种扩展，按 `[1, 2, 4, 'inf', 2]` 查询，核对顺序、重复阶数和逐阶查询的结果。对最长 5 个词的文档批次，检查 `[5, 6, 64, 'inf', 6]` 只调用两次原生打分。用 `bits(docs, loo=True)` 核对 `train_bits()`；用总比特数除以总字节数核对两种 BPB，用每个 token 的平均比特数取 2 的幂核对无穷阶 `ppl()`。

若只有 BPB 不同，先核对分母是否为原文的总字节数。若只有训练集打分不同，先显式对齐 `loo`：`bits()` 默认关闭，`train_bits()` 默认开启。

**`test_unbounded_training_walk_and_refits`**

在包含空篇、重复篇和长重复片段的语料上，开启前缀缓存，用 `bits(docs, loo=True, cache=True)` 核对拟合后及重载后的无穷阶训练总分。另对基座分别做一次拆分和一次合并，比较批量和逐条调用 `delta_bits(..., exact=True)` 的结果。

**`test_finite_top_counts_across_orders_and_loo_bins`**

每篇都形如 `[0, 1, y]`，上文 `[1]` 与 `[0, 1]` 的后继频次相同。交替查询二阶、三阶和二阶，用直接计数核对末词的代价。留一时行总数分别从 5、33、257 降到 4、32、256，覆盖全部三个分箱边界。

**`test_order_invariance_base_cache_and_cls`**

将 60 篇训练文档按种子 101、202、303 分别重排，用 4 个线程重新拟合。与原排列相比，基座、前缀缓存和词类参数的最大绝对差须依次小于 $`10^{-13}`$、$`10^{-12}`$ 和 $`10^{-11}`$；词类标签逐项相等。另用 10 篇文档检查四种配置的无穷阶总分，绝对差须小于 $`10^{-10}`$ 比特。重排保留每篇内部的 token 顺序和文档边界。

### 2.3 生成与采样验证

**`test_greedy_sparse_successors`**

在 1,024 词的词表中交替访问稀疏和稠密的后继集合，逐步对照 `ntp()` 的最大概率词。另检查概率相同时选取最小 ID，以及命中 `eos_token` 时立即停止。

**`test_gen_four_quadrants_and_validation`**

贪心生成时，从两个前缀分别出发，每次追加一个词，并检查它是否等于 `argmax(ntp(prefix))`。每条序列检验 32 步，覆盖四种配置和 §2.1 的五个阶数。

随机生成时，固定前缀，对每种配置用 10,000 个种子各生成一个词，设经验频率为 $`\hat p_w`$，`ntp()` 给出的概率为 $`p_w`$。在无穷阶、`temperature=1` 下，测试要求总变差距离 $`\frac{1}{2}\sum_w \vert\hat p_w-p_w\vert\lt0.03`$。此外还检查固定种子的重复调用、选定的两个种子产生不同序列、首次命中 `eos_token` 时保留该词、`max_tokens=0` 和参数校验。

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

### 3.2 重拟合与快速估计的验证

**`test_delta_bits_sign_contract_and_four_quadrants`**

先取 80 篇合成文档，对 `[20] → [1, 2]` 比较两种求差方式。第一种调用 `delta_bits(..., exact=True)`。第二种另建一个模型，调用 `replace()`，再求新旧 `train_bits()` 之差。四种配置都用无穷阶、`loo=True` 和单线程。两种结果的绝对差须小于基座的 $`10^{-6}`$ 比特或启用扩展时的 0.1 比特。这里比较的是总分差。

随后换用一批 20 条拆分规则：

- 四种配置都检查默认模式与显式 `exact=False` 一致，检查 `delta_bpb()` 的分母，并以 $`10^{-3}`$ 比特的绝对容差比较单线程与 4 线程的快速结果。
- **关闭词类时**，分别对基座和前缀缓存检查快速估计与重拟合结果：Pearson 相关系数须大于 0.85，以 $`\Delta\lt0`$ 判断是否拆分时，一致率须至少为 85%。
- 前 4 条规则另测一阶，切换 `cls` 后，关闭缓存时增量完全相等，开启缓存时最大绝对差小于 $`10^{-11}`$ 比特。

**`test_four_quadrant_perturb_invariants_single_batch_and_shuffle`**

单线程分别计算一批规则和其中的每一条，要求最大绝对差为 0。关闭缓存时用 6 条规则和 `loo=True`；开启缓存时再加 2 条右侧含源词的规则，并测试两种 `loo` 取值。两组都切换 `cls`，分别查一阶和无穷阶。用 3 种排列重训后，增量最大绝对差须小于 $`10^{-12}`$ 比特。

**`test_frequent_row_thread_stability`**

在 160 篇各含 768 个词的文档中，每隔三个位置放入同一个词，让少数行累积大量更新。用 1 个和 4 个线程分别加载同一份模型，比较 512 条拆分的无穷阶快速增量。绝对容差为 $`10^{-3}`$ 比特，相对容差为 $`3\times 10^{-5}`$。

**`test_rule_buffers_and_validation`**

用重复写入同一对数组的生成器逐条提供规则，和普通列表逐项比较。检查非连续切片、不同字节序、长序列、重复规则、空批次和零增量的符号。对空侧、非法词 ID 和偏移溢出检查异常。

**`test_delta_bits_self_containing_dup_and_long_rules`**

检查无穷阶基座。右侧包含源词，或一批中有一条规则的右侧长达 260 个 token 时，默认调用会转入重拟合。测试要求与 `exact=True` 的最大绝对差小于 $`10^{-10}`$ 比特。拆成两个相同 token 时，要求快速估计与重拟合的相关系数大于 0.90。右侧长 64 个 token 的批次只检查数值有限。具体条件见[路径选择表](../docs/perturbation.md#14-批量规则的计算路径)。

### 3.3 语料级微扰验证

微扰算法的语料级验证包括两项独立实验：

1. **同一条规则，比较两个参照。** 固定连续参数、词类标签与高阶类行重新计分，衡量近似计算的误差；再用 `exact=True` 重新拟合，观察重新聚类等变化对选择的影响。[48 条规则的实验](../docs/perturbation.md#9-快速估计与重新拟合的实测差异)中，两种扩展同时启用时，快速判断与这两种参照的一致数分别为 48 和 23。可以用[逐规则数据](../docs/assets/perturbation_48.csv)复算。
2. **同一份原文，比较最终分词器。** 按不同配置分别剪枝，记录时间和词表大小，再用每个分词器重新编码同一份留出集，比较每个 token 的原文字节数和 BPB。见[剪枝交叉评测](../docs/benchmarks.md#5-bytepiece-词表剪枝)。

## 4. 文件与词类

### 4.1 保存与加载的一致性

**`test_query_fits_only_reachable_extensions`**

用默认 `save()` 的文件头检查拟合时机。一阶查询跳过词类；只预测文首时跳过两个扩展。随后对非空前缀启用缓存、从空前缀连续生成两个词，检查需要的扩展已拟合。另测重载和改写语料后，模型能否根据当前篇长准备查询。

**`test_save_load_roundtrip_and_no_compact_kwarg`**

读取两个扩展的参数后调用 `save(path)`，分别按 `verify=False` 和 `verify=True` 加载。要求词表大小和训练 token 数相同，扩展参数逐项相等，四种配置的评测总分差小于 $`10^{-11}`$ 比特，训练留一总分差小于 $`10^{-10}`$ 比特。

另存 `cache=False, cls=False` 的文件时，头部第 15 字节的第 4、7 位应当清零。加载该文件后用 `cache=True, cls=True` 保存，两个标志位应当置位，重载后再比较扩展参数。`TestNtpGen` 还选取一个前缀检查存读后概率向量的最大绝对差不超过 $`10^{-15}`$，并核对种子 77 生成的 16 个词。

**`test_class_bottom_escape_boundary`**

让同一个后继词在同一类中分别有 254、255 和 256 种左邻，直接核对粗、细两级底表的字节计数和溢出值，再用 `verify=True` 重载并比较打分。

**`test_cls_loo_replace_saveload_and_class_section_tamper`**

在词表大小为 220 的语料上启用词类，分别开关前缀缓存。比较 `train_bits()`、`bits(docs, loo=True)` 和逐词代价之和。重载后，标签和词类参数逐项相等，前 8 篇文档的打分相等。合并一个实际出现的二元组后，再次打分并确认这组数据的词类参数发生变化。

### 4.2 文件异常与加载校验

**`test_corrupted_agm_files_raise_value_error`**

用空文件、短文件、错误魔数、异常版本、两种截断、词表大小为 0 和状态数为 0 等八个样例，检查默认加载是否抛出 `ValueError`。

**`test_verify_blocks_downgrade_and_section_table_tampering`**

从有效文件出发，每次改动一处，区分结构检查和校验和检查：

| 改动 | 测试中的预期结果 |
| :--- | :--- |
| 清除校验和标志 | 默认加载成功，`verify=True` 拒绝 |
| 改为格式版本 2 或 3 并清除校验和标志 | 两种加载方式均拒绝 |
| 在文件中部翻转一位 | `verify=True` 拒绝 |
| 将头部的一阶平滑标记改成 0.5 | 两种加载方式均提示重新拟合 |
| 构造后缀链接自环、交换段偏移、段重叠、标签重复、未对齐或段数异常 | 默认加载拒绝 |
| 追加未知数据段并调整目录 | 默认加载跳过可选段，拒绝必选段 |

`TestCls` 还用默认加载检查词类标志、模式、非有限参数和细类映射。相应数组非空时，还检查粗类状态编号、行位置、支持数超过总数、逃逸标记数量异常等情况。文件偏移和段标签见[文件格式](../docs/implementation.md#5-agmle1-v4-文件格式)。

## 5. 接口与并发

### 5.1 模型和输入的边界条件

`TestCoreAPI` 直接检查 Python 接口。遇到同一批数据在不同输入格式下得分不同的情况，先查看 `_pack()` 识别出的篇数和篇长。

| 测试方法 | 检查内容 |
| :--- | :--- |
| `test_version_api_surface_and_diagnostics` | 版本号、公开名称、只读的 `vocab_size` 与 `total_tokens`，以及 `base_params` 的形状 `(7, 4, 3)` 和有限性。 |
| `test_constructor_validation_unfitted_and_freed_errors` | 构造参数与 `n_threads` 的取值范围；未拟合及 `free()` 后，访问参数、打分、预测、编辑、微扰和保存等操作应抛出 `RuntimeError`。 |
| `test_single_vocab_empty_corpus_and_repeated_expanding_replace` | 空训练集显式指定词表时返回均匀分布；单词项词表的预测代价为零；连续替换使词表大小从 4 变为 5 再到 8，并核对命中数和 token 数。 |
| `test_pack_edge_cases_int32_zero_copy_loo_and_bpb` | 两个列表组成的元组按两篇文档读取；两个一维 NumPy 数组组成的元组表示 `(flat, lengths)`。用 `np.shares_memory` 检查连续 `uint32` 和非负 `int32` 数组的复用，并检查负 ID、`loo` 类型和 `byte_lens`。 |

### 5.2 线程与进程

**`test_concurrent_fit_cache_cls_save_and_bits_thread_safety`**

在同一个模型上先后运行两组线程，每个线程执行三轮：

1. 8 个 Python 线程分组读取扩展参数、保存、打分或计算微扰。同一实例的原生调用受 Python 层的 `RLock` 保护。
2. 等第一组结束，再由 6 个线程直接调用 C 接口 `ag_cache_params`、`ag_save` 或 `ag_bits`。每次 `join()` 等待上限为 60 秒。两组保存的文件都用 `verify=True` 重新打开并打分。

**`test_fork_after_pool_warmup_does_not_deadlock`**

父进程先用 4 个线程拟合并打分，随后通过 `fork` 创建子进程。子进程自行拟合另一个模型、打分并计算一批拆分，父进程最多等待 30 秒。Python 3.12 在多线程进程中调用 `fork` 时可能报告 `DeprecationWarning`。多进程应用可让各个工作进程自行加载模型，见[资源管理](../docs/implementation.md#62-内存共享与并发控制)。

### 5.3 编译与绑定

**`test_binding_readonly_fallback_flock_and_shlex_cxx`**

在临时目录中将模拟包目录设为只读，检查是否回退到 `$XDG_CACHE_HOME/any-gram`，并用 `CXX='g++ -O3'` 编译小型共享库。加载后调用加法函数，检查 `20 + 22 = 42`。在有 `fcntl` 的平台上，另一路测试模拟 `flock` 返回 `ENOLCK`，用复制已有共享库的方式检查回退流程。

如果失败在目录选择，检查当前用户能否写入只读目录。如果失败在 `TemporaryDirectory` 的清理阶段并提示 `Directory not empty`，检查 `TMPDIR` 所在的文件系统。部分 FUSE 挂载盘会把仍被加载的共享库暂存为隐藏文件。这种情况下将 `TMPDIR` 指向本机可写、可加载共享库的临时目录，再运行该用例。

**`test_c_abi_null_pointers_and_exports`**

检查三个参数个数查询分别返回 84、16、24，核对一组不应导出的符号，并为 12 个返回错误消息的接口各构造一次空指针调用，要求 Python 绑定抛出 `ValueError`。另用超过合法范围的替换 ID 触发错误，再比较失败前后的训练总分。

## 6. 原生代码检查

以下可选检查适用于已安装相应 GCC 运行库的 Linux 环境。将代码保存为项目根目录下的 `smoke.cpp`，编译时直接包含 C++ 引擎。程序使用两个线程对同一模型打分，线程结束后核对 §3.1 的微扰值并释放句柄。

```cpp
#include <cassert>
#include "any_gram/_core.cpp"

int main() {
    const uint32_t ids[] = {0, 2, 0, 1}, lengths[] = {2, 2};
    ag::Session* model = nullptr;
    assert(!ag_new(ids, lengths, 2, 3, 2, &model));

    auto score = [&] {
        double bits = 0;
        assert(!ag_bits(model, ids, lengths, 2, 0, false, true, true, nullptr, &bits));
        assert(std::isfinite(bits));
    };
    std::thread worker(score);
    score();
    worker.join();

    const uint32_t rule[] = {2, 0, 1}, offsets[] = {0, 1, 3};
    double delta = 0;
    assert(!ag_delta_bits(model, rule, offsets, 1, 1, true, false, false, true, &delta));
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
