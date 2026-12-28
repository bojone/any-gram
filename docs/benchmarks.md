[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · **基准** · [对比](distinction.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](benchmarks_en.md)

# 性能基准

在相同分词器和留出集上，词级训练集从 96 MB 增至 900 MB，无穷阶基座的 BPB 从 1.848738 降到 1.473325。对同一个 900M 模型开启文档前缀缓存后，BPB 进一步降到 **1.165945**，整批打分时间从 0.286 秒增至 0.391 秒。

[1. 语料与指标](#1-语料与指标) · [2. 拟合与存取](#2-拟合与存取) · [3. 留出集打分](#3-留出集打分) · [4. 微扰](#4-批量拆分的速度与精度) · [5. 剪枝](#5-bytepiece-词表剪枝) · [6. 推理](#6-单线程预测与生成) · [7. 测量代码](#7-测量代码)

## 1. 语料与指标

### 1.1 训练集与留出集

中文和英文来自 [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) 的 20231101 快照，代码来自 [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean)。每个领域分别取约 32、100、300 MB，保留完整文档和训练集内的重复项。训练集按三个领域合计的十进制 MB 命名。所有文本先做 Unicode NFC 规范化，再按 UTF-8 编码计数。

| 训练集 | 文档 | NFC 字节 | Tokens | 词表大小 |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 47,918 | 96,151,981 | 31,118,957 | 29,814 |
| 300M | 172,439 | 300,005,400 | 95,054,347 | 29,814 |
| 900M | 439,889 | 900,019,621 | 289,712,857 | 29,814 |
| byte96M | 47,918 | 96,151,981 | 96,151,981 | 256 |

词级实验统一使用在 900M 训练集上训练的 BytePiece 1.0.1 分词器。词表含 3 个保留 ID，各规模都按完整词表拟合。分词器文件的 SHA-256 前 16 位为 `31dddff5caeeb5a2`。已逐篇核验 token 对应的字节串拼接后与输入相同。三组结果衡量**固定分词器下语言模型训练量**的影响。`byte96M` 取 96M 的同一批原文，每个字节为一个 token。

门控初值的离线学习使用 900M 训练池中的文档，排除了 96M 和 300M 的全部训练文档及所有留出文档。三种规模共用一份留出集。按规范化后的整篇字节串与全部训练集比对，再对留出集去重。去掉 3 篇重复的英文文档后，评测集如下：

| 领域 | 文档 | NFC 字节 | 词级 token |
| :--- | ---: | ---: | ---: |
| 中文 | 6,961 | 8,013,733 | 2,281,603 |
| 英文 | 3,682 | 7,999,392 | 2,985,932 |
| 代码 | 853 | 8,000,113 | 2,597,938 |
| 合计 | 11,496 | 24,013,238 | 7,865,473 |

### 1.2 预测设置与计时方法

- **Base** 是默认查询 `cache=False`。**Base + Cache**（表中简写为 **+ Cache**）指定 `cache=True`，只使用当前文档中已经读过的前缀更新篇内统计。每篇从空前文开始。`∞` 表示 `order='inf'`。
- **BPB** 是每字节的预测比特数，越低越好。留出集使用 `loo=-1`。记各领域的总预测比特数为 $`L_d`$、原文字节数为 $`B_d`$，合并时按字节数加权。降幅以同一训练集、同一阶数的基座为参照，用舍入前的值计算。

$$
\mathrm{BPB}=\frac{\sum_d L_d}{\sum_d B_d}=\frac{\sum_d B_d\thinspace\mathrm{BPB}(d)}{\sum_d B_d},
\qquad R=1-\frac{\mathrm{BPB}(\mathrm{Base+Cache})}{\mathrm{BPB}(\mathrm{Base})}.
$$

- **运行环境**：any-gram 0.2.0，Linux x86-64，Intel Xeon Platinum 8575C，GCC 11.4（C++17，`-O3 -pthread`），Python 3.12.2，NumPy 2.5.5。批量任务 16 线程，第 6 节单线程；OpenBLAS、OpenMP 和 MKL 的线程数设为 1。时间为 `perf_counter()` 测得的墙钟时间。文件和内存用 MiB（$`2^{20}`$ 字节）。

## 2. 拟合与存取

每个训练集用一个新进程，输入为预先分词的连续 `uint32` 数组 `(flat, lengths)`。构造模型后只计一次 `fit()`：构建索引，在一次留一扫描中校准 84 个基座参数和 324 个缓存参数。两种预测设置、全部阶数共用这次拟合。`VmHWM` 是拟合结束时的进程峰值，包含输入和工作区；RSS 是随后释放输入数组时读取的进程驻留内存。拟合与打分计时固定使用 16 个 CPU。

| 训练集 | `fit()` (s) | VmHWM (MiB) | RSS (MiB) | 基座文件 (MiB) | 默认文件 (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96M | 1.753 | 735 | 441 | 298.423 | 298.425 |
| 300M | 5.979 | 2,134 | 975 | 896.915 | 896.918 |
| 900M | 19.492 | 6,536 | 2,807 | 2,758.152 | 2,758.155 |
| byte96M | 10.199 | 2,157 | 830 | 781.508 | 781.511 |

`save(path, cache=False)` 仅写基座，`save(path)` 在拟合后默认连同缓存门控一起保存。文件体积差来自 324 个 `float64`、区段表与对齐。若需要缓存，建议使用默认文件，省去加载基座文件后首次启用缓存时的校准。见[使用指南](guide.md)。

| 训练集 | 保存方式 | `save()` (s) | `load()` (ms) | `load(verify=True)` (ms) |
| :--- | :--- | ---: | ---: | ---: |
| 96M | `cache=False` | 0.190 | 8.5 | 18.7 |
| 96M | 默认 | 0.211 | 6.2 | 20.2 |
| 300M | `cache=False` | 0.491 | 19.0 | 55.4 |
| 300M | 默认 | 0.482 | 23.6 | 52.7 |
| 900M | `cache=False` | 1.419 | 61.3 | 163.5 |
| 900M | 默认 | 1.406 | 61.5 | 170.2 |
| byte96M | `cache=False` | 0.942 | 27.8 | 68.4 |
| byte96M | 默认 | 0.478 | 33.5 | 75.5 |

每种文件各保存一次，在同一进程中分别按默认方式和 `verify=True` 加载三次，取中位数。计时到 `load()` 返回，文件页可能已在操作系统缓存中。默认加载会映射文件并检查结构；校验加载还会扫描文件核对校验和。重载后分别用基座文件测 Base、默认文件测 Base + Cache，核对无穷阶留出集 BPB 与存盘前一致。

## 3. 留出集打分

### 3.1 无穷阶总分与分域结果

每行在整份留出集上调用三次 `bpb()`，报告耗时中位数。各领域单独打分，按字节加权后与整批结果核对。

| 训练集 | 配置 | 总 BPB ↓ | 降幅 | 中文 | 英文 | 代码 | 耗时 (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96M | Base | 1.848738 | — | 2.033278 | 1.806767 | 1.705850 | 0.163 |
| 96M | Base + Cache | 1.378904 | 25.41% | 1.670684 | 1.515031 | 0.950511 | 0.255 |
| 300M | Base | 1.664553 | — | 1.900999 | 1.668790 | 1.423469 | 0.221 |
| 300M | Base + Cache | 1.276641 | 23.30% | 1.581982 | 1.422059 | 0.825376 | 0.307 |
| 900M | Base | 1.473325 | — | 1.735326 | 1.557467 | 1.126745 | 0.286 |
| 900M | Base + Cache | 1.165945 | 20.86% | 1.474187 | 1.348827 | 0.674311 | 0.391 |
| byte96M | Base | 1.846123 | — | 2.040703 | 1.805405 | 1.691925 | 0.934 |
| byte96M | Base + Cache | 1.416990 | 23.25% | 1.728643 | 1.541673 | 0.980136 | 1.470 |

900M 的总 BPB 下降 20.86%。三个领域中，代码的相对降幅最大，从 1.126745 降到 0.674311，下降 40.15%。

### 3.2 词级模型的查询阶数

上图比较各阶 BPB；下图将相对同一模型无穷阶结果的**绝对差值**放大 1,000 倍。横轴按所测阶数等距排列。

![三种训练规模在基座和文档前缀缓存下的九阶 BPB，以及四阶起各自与无穷阶的差值](assets/bpb_order_curves.svg)

| 阶数 | 96M · Base | 96M · + Cache | 300M · Base | 300M · + Cache | 900M · Base | 900M · + Cache |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.272272 | 2.735896 | 3.271413 | 2.734522 | 3.268651 | 2.734181 |
| 2 | 2.315131 | 1.834215 | 2.271284 | 1.824288 | 2.240984 | 1.829159 |
| 3 | 2.004633 | 1.517283 | 1.902291 | 1.471061 | 1.816910 | 1.432865 |
| 4 | 1.909648 | 1.436498 | 1.773628 | 1.368882 | 1.649846 | 1.306003 |
| 5 | 1.874539 | 1.408906 | 1.719208 | 1.329128 | 1.570264 | 1.250413 |
| 6 | 1.862731 | 1.395799 | 1.696841 | 1.309219 | 1.534031 | 1.221781 |
| 8 | 1.854867 | 1.388426 | 1.680255 | 1.295506 | 1.503687 | 1.198695 |
| 16 | 1.850441 | 1.381854 | 1.669653 | 1.283379 | 1.482929 | 1.177501 |
| ∞ | 1.848738 | 1.378904 | 1.664553 | 1.276641 | 1.473325 | 1.165945 |

一阶时，缓存仍可通过 11 个独立门控利用当前文档的前缀词频。在 900M 上，查询从十六阶扩展到无穷阶，基座和开启缓存后的 BPB 分别再降低 0.009604 和 0.011556。

### 3.3 字节级对照与各阶耗时

`byte96M` 与 96M 的训练和评测字节完全相同，留出集要打分的 token 数从 7,865,473 增至 24,013,238。以下为字节级 BPB。

| 阶数 | Base | Base + Cache | 降幅 |
| :--- | ---: | ---: | ---: |
| 1 | 6.066163 | 5.215863 | 14.02% |
| 2 | 4.147955 | 4.017517 | 3.14% |
| 3 | 3.216752 | 2.804567 | 12.81% |
| 4 | 2.646745 | 2.098034 | 20.73% |
| 5 | 2.290357 | 1.822489 | 20.43% |
| 6 | 2.113007 | 1.654765 | 21.69% |
| 8 | 1.964003 | 1.539593 | 21.61% |
| 16 | 1.862037 | 1.441462 | 22.59% |
| ∞ | 1.846123 | 1.416990 | 23.25% |

下表为整批打分时间，单位毫秒，每格按 **Base / Base + Cache** 排列。有限阶各测一次，∞ 与 §3.1 取自同一组读数。

| 阶数 | 96M | 300M | 900M | byte96M |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 6.8 / 11.6 | 7.0 / 11.9 | 7.0 / 11.8 | 20.2 / 35.9 |
| 2 | 62.2 / 87.1 | 70.7 / 93.6 | 80.8 / 100.4 | 123.2 / 189.8 |
| 3 | 106.4 / 158.0 | 125.3 / 172.4 | 160.0 / 199.2 | 192.6 / 404.5 |
| 4 | 135.6 / 202.3 | 169.6 / 232.3 | 213.4 / 274.0 | 265.9 / 539.9 |
| 5 | 151.5 / 229.7 | 188.5 / 268.1 | 242.2 / 318.7 | 424.1 / 761.5 |
| 6 | 158.8 / 241.1 | 200.8 / 283.3 | 264.0 / 341.6 | 593.5 / 993.4 |
| 8 | 168.6 / 250.1 | 209.5 / 290.6 | 273.5 / 360.7 | 850.2 / 1,057.5 |
| 16 | 168.4 / 254.3 | 212.6 / 308.0 | 290.8 / 377.5 | 1,034.0 / 1,312.4 |
| ∞ | 163.2 / 254.7 | 221.4 / 306.9 | 285.5 / 390.8 | 933.7 / 1,469.7 |

## 4. 批量拆分的速度与精度

### 4.1 批量拆分耗时

对训练集中出现过的每个多字节 token，排除该 token 本身，在其余词表中用动态规划寻找 BytePiece 分数之和最高的分解。每种源词取一条保持原文字节不变的规则。`K` 为规则数，300M 另从按源 ID 排列的全量规则中用 `np.random.default_rng(42)` 无放回抽取 60 条。

每个批次、每种设置在新进程中加载默认文件。只计一次 `delta_bits(rules, order='inf', loo=1, exact=False, cache=...)` 的时间；内存列是截至调用结束的进程峰值 `VmHWM`。各条规则分别作用于同一份原语料。

| 训练集 | K | Base (s) | + Cache (s) | Base (MiB) | + Cache (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96M | 28,297 | 7.72 | 12.61 | 965 | 955 |
| 300M | 60 | 5.13 | 6.40 | 1,223 | 1,361 |
| 300M | 28,977 | 27.72 | 35.57 | 2,735 | 2,749 |
| 900M | 29,551 | 75.11 | 119.73 | 7,946 | 7,931 |

300M 的候选数从 60 增至 28,977（约 483 倍），基座和开启缓存后的耗时分别增至 5.41 倍和 5.56 倍。每批规则共用一次语料扫描，但两批跨过了[累加表布局](implementation.md#42-批量微扰的共享计算)的切换阈值：60 条时 $`24K \lt V`$，用稀疏表；全量时 $`24K \ge V`$，用稠密表。混入其他类型的规则还可能改变[整批的计算路径](perturbation.md#14-批量规则的计算路径)。

![16 线程批量拆分时间，以及 48 条规则相对固定门控和重拟合参照的平均绝对误差与判断一致数](assets/perf_perturbation_overview.svg)

### 4.2 逐条核对 48 条规则

取 96M 的前 1,500 篇，共 898,518 个 token。将出现过的 ID 按升序映射到 20,042 个连续的局部 ID。保留源词至少出现 3 次、右侧为 2 至 16 个已出现 ID 的拆分，共 12,935 条。按源词频次、源 ID 排序，`np.array_split` 分成八组，用 `np.random.default_rng(42)` 从每组无放回抽六条。源词频次范围为 3 至 520，中位数为 10.5。

每条规则都在完整的 1,500 篇上计算文档留一比特增量，即改写后减去改写前。快速估计和逐条重拟合分别使用无穷阶 `exact=False`、`exact=True`。固定门控参照用 `order=2**31-1, exact=False` 重建计数；该阶数超过改写前后的最长文档，且规则只使用词表内 ID。参照构造见[微扰第 8 节](perturbation.md#8-快速估计与逐条重拟合的对照)。

将规则 $`r`$ 的绝对误差除以源词出现次数 $`m_r`$，再对规则等权取平均或中位数，得到 MAE、MedAE，单位为 bit/occ。Pearson 和 Spearman 分别计算两组**总比特增量**的线性相关与秩相关。

$$
e_r=\frac{\lvert\widehat\Delta_r-\Delta_r\rvert}{m_r},\qquad
\mathrm{MAE}=\frac{1}{48}\sum_{r=1}^{48}e_r.
$$

| 配置 | 参照 | MAE | MedAE | Pearson | Spearman | 一致 | 误选 / 漏选 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 固定门控 | 0.172 | 0.084 | 0.9890 | 0.9652 | 44 / 48 | 4 / 0 |
| Base | 重拟合 | 0.214 | 0.135 | 0.9889 | 0.9645 | 44 / 48 | 4 / 0 |
| Base + Cache | 固定门控 | 0.276 | 0.218 | 0.9725 | 0.8691 | 42 / 48 | 5 / 1 |
| Base + Cache | 重拟合 | 0.269 | 0.197 | 0.9743 | 0.8932 | 42 / 48 | 5 / 1 |

按 $`\Delta\lt0`$ 选择拆分。开启缓存时，快速估计选出 16 条，其中 5 条重拟合后不再节省比特，另有 1 条重拟合后节省比特却未入选。完整数据见[逐规则 CSV](assets/perturbation_48.csv)，每条规则对应两行，`cache` 为 0 或 1。第 7 节给出复算代码。

## 5. BytePiece 词表剪枝

这项实验单独训练分词器。取 96M 前 12,470 篇（24,002,278 字节），BytePiece 1.0.1 的词表上限设为 16,000。通过 C 接口 `ag_score_delete_words_ex` 分别传入 `options=0` 和 `1`，使用无穷阶留一微扰进行两轮剪枝。第一轮两组各评估 27,745 条候选规则。耗时覆盖一次分词器训练，包括词表增长与剪枝。

用每个分词器重新编码上述训练集与 §1 的同一份留出集，分别拟合语言模型，再用两种配置测无穷阶 BPB。`B/token` 为留出集字节数除以 token 数。两列 BPB 的列名表示评测时的配置。

| 剪枝配置 | 训练 (s) | 词表大小 | 留出 token 数 | B/token | Base BPB | + Cache BPB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 4.283 | 6,303 | 12,702,788 | 1.8904 | 2.040632 | 1.503028 |
| Base + Cache | 5.228 | 10,407 | 10,214,491 | 2.3509 | 2.046873 | 1.487070 |

按列比较，基座评测时基座剪枝的 BPB 较低；开启缓存评测时，缓存剪枝的 BPB 较低。缓存剪枝还使留出集 token 数减少 19.59%。选择分词器时，应同时考虑部署时的预测设置和序列长度。

## 6. 单线程预测与生成

用 `n_threads=1` 加载默认文件，取各自训练集第一篇的前 32 个 token 作为 Python 列表。两种设置各预热一次 `ntp()` 和 `gen()`，再分别测五轮，报告中位数。

- `ntp()` 每次返回完整词表的概率。每轮调用 200 次，取平均每次调用耗时（μs，越低越好）。
- `gen()` 在一次调用内复用前缀状态。每轮调用 10 次，`max_tokens=128, temperature=1.0`，种子 0 至 9。每轮新生成 1,280 个 token，除以该轮耗时得到吞吐量（tok/s，越高越好）。

| 训练集 | Base · μs | + Cache · μs | Base · tok/s | + Cache · tok/s |
| :--- | ---: | ---: | ---: | ---: |
| 96M | 70.18 | 71.04 | 14,026 | 15,248 |
| 300M | 604.27 | 607.50 | 8,527 | 9,855 |
| 900M | 72.12 | 72.37 | 6,315 | 7,364 |
| byte96M | 10.24 | 10.85 | 209,579 | 102,057 |

**前缀对延迟的影响。** 300M 的单次预测耗时明显较长。为区分模型和前缀的影响，另用三种词级模型交叉测量三个前缀，均使用基座，预热和五轮计时方法同上。每行固定一个模型，每列标明 32 个 token 的前缀来源。三个模型都在 300M 的前缀上耗时最长。比较模型的 `ntp()` 延迟时，宜固定前缀。

| 模型 | 96M (μs) | 300M (μs) | 900M (μs) |
| :--- | ---: | ---: | ---: |
| 96M | 72.49 | 486.60 | 72.34 |
| 300M | 72.95 | 662.29 | 72.06 |
| 900M | 79.50 | 998.52 | 70.92 |

**概率核对。** 对每个模型和两种设置，检查首篇长度为 0、1、2、4、8、16、32 的前缀，共 56 组。概率和偏离 1 的最大值为 `2.22e-16`，实际下一词的负对数概率（以 2 为底）与 `bits(..., token_wise=True)` 的最大绝对差为 `1.33e-14` 比特。

## 7. 测量代码

### 7.1 基本调用

以下示例依赖 NumPy 和 any-gram。ID 0、1、2、3 分别表示 `a`、`b`、`c`、`ab`，测试文档 `[3, 2, 3, 0]` 对应 `abcaba`，共 6 字节。拆分 `[3] → [0, 1]` 保持原文不变。

```python
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from any_gram import AnyGram


def inference(lm, prefix, cache):
    lm.ntp(prefix, cache=cache)
    lm.gen(prefix, max_tokens=128, seed=42, cache=cache)
    latency, throughput = [], []
    for _ in range(5):
        t = perf_counter()
        for i in range(200):
            lm.ntp(prefix, cache=cache)
        latency.append((perf_counter() - t) * 1e6 / 200)
        t = perf_counter()
        count = sum(len(lm.gen(prefix, max_tokens=128, seed=i, cache=cache))
                    for i in range(10))
        throughput.append(count / (perf_counter() - t))
    return median(latency), median(throughput)


def bench(train, test, n_bytes, vocab, rules, prefix, threads=2):
    orders = [1, 2, 3, 4, 5, 6, 8, 16, 'inf']
    with TemporaryDirectory() as folder:
        base, full = Path(folder) / 'base.agm', Path(folder) / 'full.agm'
        expected = {}
        with AnyGram(n_threads=threads) as lm:
            t = perf_counter()
            lm.fit(train, vocab_size=vocab)
            print('fit (s):', perf_counter() - t)
            for path, mode in ((base, False), (full, None)):
                t = perf_counter()
                lm.save(path, cache=mode)
                print(path.name, 'save (s), file (B):', perf_counter() - t, path.stat().st_size)
            for cache in (False, True):
                curve = lm.bpb(test, n_bytes, order=orders, cache=cache)
                expected[cache] = curve[-1]
                print(cache, 'BPB:', curve.round(6))

        for path, cache in ((base, False), (full, True)):
            for verify in (False, True):
                times = []
                for _ in range(3):
                    t = perf_counter()
                    with AnyGram.load(path, n_threads=threads, verify=verify) as lm:
                        times.append((perf_counter() - t) * 1000)
                print(path.name, 'verify:', verify, 'load (ms):', median(times))
            with AnyGram.load(path, n_threads=threads) as lm:
                actual = lm.bpb(test, n_bytes, cache=cache)
                np.testing.assert_allclose(actual, expected[cache], rtol=1e-10)

        for cache in (False, True):
            with AnyGram.load(full, n_threads=threads) as lm:
                t = perf_counter()
                deltas = lm.delta_bits(rules, loo=1, cache=cache)
                print(cache, 'delta_bits (s), rules:', perf_counter() - t, len(deltas))

        with AnyGram.load(full, n_threads=1) as lm:
            for cache in (False, True):
                print(cache, 'ntp (us), gen (tok/s):', inference(lm, prefix, cache))


train = [[3, 2, 0, 1] * 8, [0, 1, 2, 3], [3, 2, 3]]
bench(train, [[3, 2, 3, 0]], 6, 4, [([3], [0, 1])], train[0])
```

示例在同一进程中演示各项调用。`train` 和 `test` 可传[文档列表或连续的 `uint32` 数组对](guide.md)，`n_bytes` 为留出原文的字节数。复测表中耗时时，先编译共享库，批量任务用 16 线程，按各节规定的次数单独计时。§4.1 每个批次和设置都用新进程加载默认文件；直接在 `fit()` 后测量可能复用[只在内存中保留的位置索引](implementation.md#73-位置索引与进程内存)。

### 7.2 从 CSV 复算误差

在项目根目录执行，依次输出缓存开关、参照列名、MAE、MedAE 和判断一致数。

```python
import csv
from statistics import mean, median

with open('docs/assets/perturbation_48.csv', encoding='utf-8', newline='') as f:
    rows = list(csv.DictReader(f))
for cache in (0, 1):
    for ref in ('fixed_bits', 'refit_bits'):
        pairs = [(float(r['fast_bits']), float(r[ref]), int(r['occurrences']))
                 for r in rows if int(r['cache']) == cache]
        errors = [abs(a - b) / n for a, b, n in pairs]
        agree = sum((a < 0) == (b < 0) for a, b, _ in pairs)
        print(cache, ref, f'{mean(errors):.3f}', f'{median(errors):.3f}', agree)
```
