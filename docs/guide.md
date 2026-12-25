[首页](../README.md) · **指南** · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · [对比](distinction.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](guide_en.md)

# 使用指南与 API 参考

[安装](#1-安装与环境检查) · [训练与评测](#2-训练与评测) · [语料输入](#3-语料输入) · [替换与剪枝](#4-替换与剪枝) · [预测与生成](#5-预测与生成) · [保存与加载](#6-保存与加载) · [接口速查](#7-接口速查)

`AnyGram` 接收按文档分组的整数 token ID。训练、查询和语料编辑使用同一套 ID 映射，分词与解码由外部分词器负责。各节 Python 示例可独立运行。

| 接口 | 功能 | 返回值 |
| :--- | :--- | :--- |
| `AnyGram(n_threads=1).fit(docs, vocab_size=None)` | 构建索引并拟合基座 | 模型实例 |
| `bits()`、`train_bits()` | 计算指定文档或训练集的负对数似然 | 总比特数；`bits()` 也支持逐词输出 |
| `bpb()`、`train_bpb()`、`ppl()` | 按原文字节数或 token 数归一化 | 每字节比特数或困惑度 |
| `delta_bits()`、`delta_bpb()` | 独立评估每条替换规则 | 总比特数或 BPB 的增量数组 |
| `replace(old, new)` | 改写训练语料 | 非重叠匹配次数 |
| `ntp()`、`gen()` | 下一词预测与自回归生成 | 概率向量或新增 ID 列表 |
| `save()`、`AnyGram.load()`、`free()` | 模型持久化与资源管理 | `load()` 返回模型实例 |

## 1. 安装与环境检查

系统要求：Linux 或 macOS，Python 3.8+，NumPy 1.20+，支持 C++17 的 `g++` 或 `clang++`。

- **源码**：进入含 `pyproject.toml` 的目录，执行 `python -m pip install .`。
- **包索引**：若使用的索引已提供 0.2.0，执行 `python -m pip install 'any-gram==0.2.0'`。

安装包名为 `any-gram`，Python 模块名为 `any_gram`。在源码目录外执行以下命令可检查已安装的版本及本地编译环境：

```bash
python -c "import any_gram as ag; print(ag.__version__); print(ag.AnyGram().fit([[0], [1]]))"
```

首次创建 `AnyGram` 实例或调用 `AnyGram.load()` 时，若没有可用的动态库，程序会编译 `_core.cpp`。可用环境变量 `CXX` 指定编译器。编译结果按平台和源码指纹缓存，优先写入包目录；若该目录只读，则依次尝试用户缓存目录和临时目录。计时时应将首次编译单独列出。

## 2. 训练与评测

### 2.1 模型拟合与评测指标

`fit()` 构建索引并拟合基座折扣。`vocab_size` 需覆盖训练和查询时的全部 ID。示例词表为 `春 → 0`、`风 → 1`、`雨 → 2`、`雪 → 3`；即使训练集未出现「雪」，仍指定 `vocab_size=4`。测试集「春风」和「春雨风」共 5 个 token、15 个 UTF-8 字节。

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
byte_lens = [len(s.encode('utf-8')) for s in ('春风', '春雨风')]

with AnyGram().fit(train, vocab_size=4) as lm:
    costs = lm.bits(test, token_wise=True)
    total = lm.bits(test)
    assert [len(row) for row in costs] == [2, 3]
    assert np.isclose(sum(row.sum() for row in costs), total)
    print(f'{total:.4f} bits, {lm.bpb(test, byte_lens):.4f} BPB, '
          f'{lm.ppl(test):.4f} PPL')
    orders = [1, 2, 6, 'inf']
    print(lm.bpb(test, byte_lens, order=orders).round(4))
```

```text
8.5561 bits, 0.5704 BPB, 3.2744 PPL
[0.5418 0.6198 0.5704 0.5704]
```

`costs[d][t]` 是第 `d` 篇文档第 `t` 个 token 的预测代价，两个下标均从 0 开始。设所有位置的代价之和为 $`L`$ 比特，原文共 $`B`$ 字节，分词后共 $`N`$ 个 token。对非空文本：

$$
\mathrm{BPB}=\frac{L}{B}, \qquad \mathrm{PPL}=2^{L/N}.
$$

- **BPB** 适用于比较不同分词方案。评测须固定原文、文档边界和字节总数 $`B`$。`byte_lens` 可传入总数 `15` 或逐篇字节数 `[6, 9]`，两者等价。
- **PPL** 适用于固定分词方案下的模型比较。BPB 和 PPL 均以全语料的总损失计算，直接平均逐篇指标通常会引入偏差。
- **查询阶数**由 `order` 指定。有限阶 `n` 至多使用前 `n-1` 个 token，`'inf'` 使用全部可匹配的后缀。可在独立留出集上比较各阶指标。

### 2.2 文档级留一评测

文档级留一法（leave-one-out，LOO）在预测一篇文档时，从训练计数中扣除该文档的一份副本。模型参数和词类划分保持固定。`bits()` 和 `bpb()` 默认使用完整训练统计，`train_bits()` 和 `train_bpb()` 默认启用留一评测。

| 评测任务 | 调用方式 | 训练统计 |
| :--- | :--- | :--- |
| 独立留出集 | `lm.bits(test)` | 完整训练集 |
| 训练集留一损失 | `lm.train_bits()` | 逐篇扣除一份当前文档 |
| 训练集拟合损失 | `lm.train_bits(loo=False)` | 完整训练集 |
| 指定文档留一损失 | `lm.bits(docs, loo=True)` | 整篇 token 序列匹配时扣除一份，否则使用完整训练集 |

例如训练集含两份 `[0, 1, 2]`，对其中一份留一打分时，另一份仍能提供证据。只查询摘录 `[0, 1]` 时，只有它本身也是一篇完整训练文档才会扣减。拟合已经用到训练集的留一损失；要报告泛化性能，另准备独立的留出集。

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
with AnyGram().fit(train, vocab_size=4) as lm:
    assert np.isclose(lm.train_bits(), lm.bits(train, loo=True))
    assert np.isclose(lm.train_bits(loo=False), lm.bits(train))
    print(f'{lm.train_bits():.4f}  {lm.bits(train):.4f}')  # 17.0308  14.4648
```

### 2.3 文档前缀缓存与词类建模

`cache` 和 `cls` 分别控制两个按需拟合的扩展。两者共用已拟合的基座和训练语料，可独立启用或组合使用。首次拟合时间与后续查询时间应分别统计。

- **文档前缀缓存**（`cache=True`）利用本篇已读部分的词频和局部搭配。每个位置先预测，再把真实 token 计入缓存，换篇清空。留一评测时仍可使用这一因果信息。即使 `order=1`，缓存也能利用本篇词频。
- **词类建模**（`cls=True`）按后继分布对左邻词聚类。先形成至多 64 个粗类，再在类内细分，全词表至多 256 个细类。预测时由细类向粗类回退。一阶预测用不到左邻，`order=1` 会跳过词类拟合。

如果整批文档都只有零个或一个 token，打分只涉及文首位置。此时以及调用 `ntp([])` 或 `gen([], max_tokens=1)` 时，两个扩展都无需拟合。默认的 `save(path)` 只保存实际已拟合的扩展；要预先拟合并保存两者，请用 `save(path, cache=True, cls=True)`。

```python
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with AnyGram(n_threads=2).fit(train, vocab_size=4) as lm:
    for cache in (False, True):
        for cls in (False, True):
            value = lm.bpb(test, 15, cache=cache, cls=cls)
            print(f'{cache=}, {cls=}: {value:.6f}')
```

示例中，基座 BPB 为 0.570403，启用前缀缓存后为 0.570470。两种设置下，启用词类建模均未改变得分。不同语料和分词方案的实测结果见[性能基准](benchmarks.md)。

## 3. 语料输入

每篇文档从空上文开始。切分长文档会改变可用上文、缓存重置位置和留一时扣除的单位。输入中的每个 token 都会参与打分，包括显式填充符和结束符。模型不额外收取文末代价。

`fit()`、`bits()`、`bpb()` 和 `ppl()` 接受三种形式：

| 形式 | 文档边界 | 适用场景 |
| :--- | :--- | :--- |
| 嵌套序列或文档迭代器 | 每个元素是一维整数序列，单篇写作 `[doc]` | 短语料或变长文档 |
| 二维 NumPy 数组 | 每一行是一篇文档 | 等长文档 |
| `(flat, lengths)` | 两个一维 NumPy 数组，分别保存全部 ID 和每篇的 token 数 | 分词器批量输出或内存映射数组 |

打包输入须满足 `sum(lengths) == len(flat)`。两个 NumPy 数组组成的二元组按打包形式解析；两篇独立文档应写作 `[a, b]`。第 2 节测试集的各项数据如下：

```text
docs       = [[0, 1], [0, 2, 1]]
flat       = [0, 1, 0, 2, 1]
offsets    = [0, 2, 5]
lengths    = [2, 3]
byte_lens  = [6, 9]
```

`lengths = np.diff(offsets)`。当 `flat` 和 `lengths` 是 C 连续的 `uint32` 或非负 `int32` 数组时，Python 可把这两个缓冲区直接传给 C++。建模时仍需要内存存放索引、内部语料和临时数组。文档迭代器会先在内存中打包。

### BytePiece 与内存映射输入

示例依赖提供 `encode_batch_flat()` 方法的 [BytePiece](https://github.com/bojone/bytepiece)。`Tokenizer()` 使用默认字节词表。`.npy` 文件保存数组形状和数据类型，`np.load(..., mmap_mode='r')` 以只读方式映射文件。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from any_gram import AnyGram
from bytepiece import Tokenizer

tok = Tokenizer()
train = ['春风雨', '雨春', '风雨', '春风春雨']
test = ['春风', '春雨风']


def pack(texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=2)
    lengths = np.diff(offsets)
    if np.any(lengths < 0) or np.any(lengths > np.iinfo(np.uint32).max):
        raise ValueError('invalid document length')
    return ids, lengths.astype(np.uint32)


with TemporaryDirectory() as folder:
    root = Path(folder)
    for name, data in zip(('ids', 'lengths'), pack(train)):
        np.save(root / name, data)
    flat = np.load(root / 'ids.npy', mmap_mode='r')
    lens = np.load(root / 'lengths.npy', mmap_mode='r')
    with AnyGram().fit((flat, lens), vocab_size=tok.vocab_size) as lm:
        n_bytes = sum(len(t.encode('utf-8')) for t in test)
        print(lm.bpb(pack(test), n_bytes))
    del flat, lens
```

这里的 ID 由 BytePiece 分配，与第 2 节的四词词表不同。若分词结果已经是连续数组，可直接使用 `lm.fit(pack(train), vocab_size=tok.vocab_size)`，省去写文件的步骤。

## 4. 替换与剪枝

### 4.1 替换规则与损失增量

`delta_bits()` 对每条规则独立计算训练集总比特数的变化，按输入顺序返回结果。计算期间训练语料保持不变。例如，词表为 `a → 0`、`b → 1`、`ab → 2`、`ba → 3` 时，拆分 `ab` 的规则为 `([2], [0, 1])`。

$$
\Delta L_r = L(\text{after rule } r) - L(\text{before}), \qquad
\Delta\mathrm{BPB}_r = \frac{\Delta L_r}{B}.
$$

**负数表示节省比特。** `delta_bpb()` 的分母是整份训练集的原文字节数。用它比较分词方案时，规则两侧应能解码成相同的原文。模型只接收 ID，这一条件由分词器保证。

```python
import numpy as np
from any_gram import AnyGram

pieces = [b'a', b'b', b'ab', b'ba']
train = [[2, 1], [2, 3], [0, 1, 3], [0, 1, 0, 1]]
size = sum(len(pieces[w]) for doc in train for w in doc)
rules = [([2], [0, 1]), ([3], [1, 0])]

with AnyGram().fit(train) as lm:
    before = lm.train_bpb(size)
    estimate = lm.delta_bpb(rules, size)
    refit = lm.delta_bpb(rules, size, exact=True)
    print(estimate.round(4), refit.round(4))
    best = int(np.argmin(refit))
    if refit[best] < 0:
        hits = lm.replace(*rules[best])
        after = lm.train_bpb(size)
        print(best, hits, f'{before:.4f} -> {after:.4f}')
```

```text
[-0.1899  0.5868] [-0.5814 -0.6175]
1 2 1.6438 -> 1.0263
```

第二条规则匹配两次，快速估计为 `+0.5868` BPB，重拟合结果为 `−0.6175` BPB。应用该规则后，训练集从 11 个 token 增至 13 个，原文长度仍为 15 字节。

### 4.2 快速估计与重拟合

- `exact=False` 优先使用快速路径。典型场景是 `order='inf', loo=True` 下批量拆词。快速路径冻结已学参数，启用词类时还固定分组和选用的统计行。重新聚类可能让结果有较大变化。
- `exact=True` 通常逐条改写副本、重建索引，用原参数作为初值重新拟合所需模块，再计算前后分数。它评估的是这次热启动重拟合的结果。有限步优化可能与从头 `fit()` 有数值差异。一阶且关闭前缀缓存时，两种模式都用[一阶计数公式](perturbation.md#41-一阶计数公式)。
- **剪枝策略**：先按估计值排序，再对候选集进行重拟合。仅复核负增量会漏掉上例中的第二条规则。多条规则联合应用后，需重新测量实际增量，并在重新分词的独立留出集上评测 BPB。

**批量计算条件。** 无穷阶快速路径要求 32 位索引，且每条有效规则均将一个 token 拆分为词表内的 2 至 256 个 token。关闭前缀缓存时还要求 `loo=True`，且右侧不含源词 ID。混入合并规则可能使整批转为逐条重拟合。建议将拆分、合并和引入新 ID 的规则分批提交。详见[替换微扰](perturbation.md)。

### 4.3 `replace()` 与索引重建

两侧都用非空的一维序列。`old` 中的 ID 必须在当前词表内，`new` 可引入新 ID。`replace()` 在每篇文档中从左到右选取互不重叠的匹配，本次写入的 token 留到下一次调用时再参与匹配。例如 `[0, 0, 0]` 中的 `[0, 0]` 只匹配一次。

```python
from any_gram import AnyGram

train = [[0, 0, 0], [0]]
with AnyGram().fit(train) as lm:
    assert lm.replace([0, 0], [1]) == 1
    assert lm.total_tokens == 3 and lm.vocab_size == 2
    assert lm.replace([1, 0], [2]) == 1
    assert lm.total_tokens == 2 and lm.vocab_size == 3
    print(lm.train_bits())
```

两次改写后的语料依次为 `[[1, 0], [0]]`、`[[2], [0]]`。命中并实际改写后，训练集的 token 数和词表大小立即更新，已有扩展失效。连续改写按调用顺序生效，所需索引在下一次查询或保存时集中重建。词表可扩展，已空出的 ID 保留。若还要删掉词表项或重新编号，需同步更新分词器并据此重新训练。

## 5. 预测与生成

`ntp(prefix)` 返回按 token ID 索引的下一词概率向量。`gen()` 执行自回归生成，仅返回新增的 token ID。`prefix` 为当前文档的一维前缀序列。前缀缓存的统计范围限于本次调用提供的前缀和随后生成的序列。

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
prefix = [0]
with AnyGram().fit(train, vocab_size=4) as lm:
    options = dict(cache=True, cls=True)
    p = lm.ntp(prefix, **options)
    assert np.isclose(p.sum(), 1.0)
    greedy = lm.gen(prefix, max_tokens=5, temperature=0, **options)
    assert greedy[0] == int(p.argmax())
    print(greedy)
    print(lm.gen(prefix, max_tokens=5, temperature=0.8, seed=42, **options))
```

- `prefix=()` 从平滑后的全局一阶词频分布开始。`temperature=0` 每步选取最大概率项，并列时选最小 ID。正温度 $`T`$ 按 $`p_i^{1/T}`$ 归一化后采样；`T=1` 使用原分布。可用整数 `seed` 在相同环境中重复采样实验。
- 若要学习停机位置，在训练文档末尾追加专用结束 token，生成时传 `eos_token=结束符ID`。当它被生成时，结果包含该 ID 并立即结束。`max_tokens` 限制新增 token 数。

<details>
<summary>基于 ntp() 的 top-k 与核采样（top-p）示例</summary>

每步保留概率最高的 `k` 项，归一化后取累计概率首次达到 `p` 的最短前缀，从中抽取一个 token。设置 `k=lm.vocab_size` 时仅执行核采样。示例使用温度 1。

```python
import numpy as np
from any_gram import AnyGram


def sample(lm, prefix, limit=8, k=3, p=0.9, seed=42):
    if k < 1 or not 0 < p <= 1:
        raise ValueError('expected k >= 1 and 0 < p <= 1')
    rng = np.random.default_rng(seed)
    ctx = list(prefix)
    start = len(ctx)
    for _ in range(limit):
        probs = lm.ntp(ctx)
        ids = np.argsort(-probs, kind='stable')[:k]
        weights = probs[ids]
        weights /= weights.sum()
        stop = np.searchsorted(weights.cumsum(), p) + 1
        weights = weights[:stop]
        ctx.append(int(rng.choice(ids[:stop], p=weights / weights.sum())))
    return ctx[start:]


with AnyGram().fit([[0, 1, 2], [1, 0, 2]]) as lm:
    print(sample(lm, [0]))
```

</details>

## 6. 保存与加载

`save(path, cache=None, cls=None)` 总会保存基座和内部训练语料。两个可选参数分别控制前缀缓存和词类建模，取值独立：

| 取值 | 写入相应扩展的条件 |
| :--- | :--- |
| `None`（默认） | 仅保存当前已拟合的扩展 |
| `True` | 若尚未拟合，先拟合再写入 |
| `False` | 省略该段，内存中已有的扩展仍可使用 |

部署时可用 `save(path, cache=True, cls=True)` 预先拟合并保存两种扩展。仅含基座的文件也可在加载后利用内置语料拟合扩展。分词器及原文字节数需另行保存。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with TemporaryDirectory() as folder:
    full = Path(folder) / 'full.agm'
    base = Path(folder) / 'base.agm'
    with AnyGram().fit(train, vocab_size=4) as lm:
        lm.save(full, cache=True, cls=True)
        lm.save(base, cache=False, cls=False)
        expected = lm.bits(test, cache=True, cls=True)
    with AnyGram.load(full, n_threads=2, verify=True) as restored:
        assert np.isclose(restored.bits(test, cache=True, cls=True), expected)
    with AnyGram.load(base) as restored:
        assert np.isclose(restored.bits(test, cache=True, cls=True), expected)
```

- `save()` 在目标目录中写入临时文件后原子替换目标。`load()` 以只读 `mmap` 映射文件，默认检查文件头和索引结构。`verify=True` 还会扫描文件，核对基于 xxHash64 的校验和并执行额外检查，适合排查传输和存储损坏。文件来源需另行确认。
- 对加载后的模型执行 `replace()`，改写的是该实例的语料；要保留编辑结果，请再调用 `save()`。实际改写后直接 `save(path)` 会重建基座，需要同时保存扩展时显式指定 `True`。
- 退出 `with` 会调用 `free()`，释放模型句柄和文件映射。再次打分前需重新 `fit()` 或 `load()`。同一实例的原生调用受锁保护。多进程服务可让各工作进程分别 `load()`，由操作系统共享只读文件页；按总核数分配每个进程的 `n_threads`。

### 内存与存储需求

以下为 16 线程实测值。峰值指基座拟合结束时的进程历史峰值常驻内存，包含输入。完整文件包含两个扩展。

| 训练集 | token 数 | 基座拟合峰值 | 基座文件 | 完整文件 |
| :--- | ---: | ---: | ---: | ---: |
| `300M` 词级 | 54.17M | 1.17 GiB | 520.4 MiB | 585.6 MiB |
| `byte100M` 字节级 | 100.00M | 1.87 GiB | 812.6 MiB | 812.8 MiB |
| `900M` 词级 | 162.62M | 2.88 GiB | 1.53 GiB | 1.66 GiB |

实际规模还受词表、重复结构、文档长度和并行度影响。拟合扩展、重建索引和批量微扰有各自的内存需求，详见[性能基准](benchmarks.md)。

## 7. 接口速查

```text
AnyGram(n_threads=1)
fit(docs, vocab_size=None) -> AnyGram
replace(old, new) -> int

bits(docs, order='inf', loo=False, cache=False, cls=False, token_wise=False)
train_bits(order='inf', loo=True, cache=False, cls=False)
bpb(docs, byte_lens, order='inf', loo=False, cache=False, cls=False)
train_bpb(byte_lens, order='inf', loo=True, cache=False, cls=False)
ppl(docs, order='inf', loo=False, cache=False, cls=False) -> float

delta_bits(rules, order='inf', loo=True, cache=False, cls=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', loo=True, cache=False, cls=False, exact=False)

ntp(prefix=(), order='inf', cache=False, cls=False)
gen(prefix=(), max_tokens=64, order='inf', temperature=1.0,
    eos_token=None, seed=None, cache=False, cls=False) -> list[int]

save(path, cache=None, cls=None) -> None
AnyGram.load(path, n_threads=1, *, verify=False) -> AnyGram
free() -> None
```

### 参数和返回值

- `n_threads` 是正整数，原生引擎最多用 256 个工作线程。`fit()` 返回实例本身。
- `vocab_size` 默认取训练集最大 ID 加一。全空语料需显式指定。合法 ID 范围为 `[0, vocab_size)`，词表上限是 `any_gram.MAX_VOCAB = 2**23 - 1`。单篇长度和一批规则两侧的 ID 总数各以 `2**32 - 1` 为上限。
- `order` 接受 `1` 至 `2**31 - 1` 的整数、`'inf'`、`'infinity'`、正无穷浮点数或 `None`。后四种都表示无穷阶。`bits`、`bpb`、`train_bits`、`train_bpb` 在单阶时返回 `float`，非空阶数序列返回按给定顺序排列的 `float64` 一维数组。
- `bits(..., token_wise=True)` 只接受单阶，返回数组列表，每篇一个 `float64` 一维数组。`ppl`、`delta_*`、`ntp`、`gen` 也只接受单阶。`delta_*` 返回每条规则一个值的 `float64` 数组，`ntp` 返回长度为 `vocab_size` 的 `float64` 数组。
- `byte_lens` 取有限非负值，有 token 时总字节数必须为正。空测试集总比特数为 0，PPL 按约定为 1。
- `loo`、`cache`、`cls`、`token_wise`、`exact`、`verify` 使用 `bool` 或 `np.bool_`。`save()` 的两个开关还接受 `None`。

### 只读属性

| 属性 | 类型或形状 | 含义 |
| :--- | :--- | :--- |
| `vocab_size` | `int` 或 `None` | 当前词表大小，未拟合时为 `None` |
| `total_tokens` | `int` | 当前训练语料的 token 总数，未拟合时为 0 |
| `base_params` | `float64[7, 4, 3]` | 基座折扣表 |
| `cache_params` | `float64[16]` | 前缀缓存参数 |
| `cls_params` | `float64[24]` | 词类建模参数 |
| `cls_labels` | `uint8[vocab_size]` | 每个 ID 对应的词类标签 |

数组属性返回副本。首次读取 `cache_params` 会按需拟合前缀缓存；首次读取 `cls_params` 或 `cls_labels` 会按需拟合词类模块。各维参数的含义见[算法原理](algorithm.md)。
