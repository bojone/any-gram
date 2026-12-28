[首页](../README.md) · **指南** · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · [对比](distinction.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](guide_en.md)

# 使用指南与 API 参考

[安装](#1-安装与环境检查) · [训练与评测](#2-训练与评测) · [语料输入](#3-语料输入) · [替换与剪枝](#4-替换与剪枝) · [预测与生成](#5-预测与生成) · [保存与加载](#6-保存与加载) · [接口速查](#7-接口速查)

`AnyGram` 接收按文档分组的整数 token ID。训练、查询和语料编辑使用同一套 ID 映射，分词与解码由外部分词器负责。各节 Python 示例可独立运行。

| 接口 | 功能 | 返回值 |
| :--- | :--- | :--- |
| `AnyGram(n_threads=1).fit(docs, vocab_size=None)` | 构建后缀索引并校准基座与文档前缀缓存参数 | 模型实例 |
| `bits()`、`train_bits()` | 计算指定文档或训练集的负对数似然 | 总比特数；`bits()` 也支持逐词输出 |
| `bpb()`、`train_bpb()`、`ppl()` | 按原文字节数或 token 数归一化 | 每字节比特数或困惑度 |
| `delta_bits()`、`delta_bpb()` | 独立评估每条替换规则 | 总比特数或 BPB 的增量数组 |
| `replace(old, new)` | 改写训练语料 | 非重叠匹配次数 |
| `ntp()`、`gen()` | 下一词预测与自回归生成 | 概率向量或新增 ID 列表 |
| `save()`、`AnyGram.load()`、`free()` | 模型持久化与资源管理 | `load()` 返回模型实例 |

## 1. 安装与环境检查

系统要求：Linux 或 macOS，Python 3.8+，NumPy 1.20+，支持 C++17 的 `g++` 或 `clang++`。

从 PyPI 安装或升级：

```bash
pip install -U any-gram
```

从源码安装时，在含 `pyproject.toml` 的项目根目录执行 `pip install .`。

安装包名为 `any-gram`，Python 模块名为 `any_gram`。在源码目录外执行以下命令可检查已安装的版本及本地编译环境：

```bash
python -c "import any_gram as ag; print(ag.__version__); print(ag.AnyGram().fit([[0], [1]]))"
```

首次创建 `AnyGram` 实例或调用 `AnyGram.load()` 时，若没有可用的动态库，程序会编译 `_core.cpp`。可用环境变量 `CXX` 指定编译器。编译结果按平台和源码指纹缓存，优先写入包目录；若该目录只读，则依次尝试用户缓存目录和临时目录。计时时应将首次编译单独列出。

## 2. 训练与评测

### 2.1 模型拟合与评测指标

`fit()` 构建紧凑后缀索引，并在一次全语料文档级留一扫描中校准 **408** 个门控参数：84 个基座折扣门控和 324 个文档前缀缓存门控。无穷阶目标联合校准其中的 397 个门控（84 个基座门控和 313 个高阶缓存门控），独立的一阶目标校准其余 11 个缓存门控。校准从内置先验出发，收集各门控的归因并做一次投影不动点更新。这一步不保证目标单调改善或更新后达到驻点。

`vocab_size` 需覆盖训练和查询时的全部 ID。示例词表为 `春 → 0`、`风 → 1`、`雨 → 2`、`雪 → 3`；即使训练集未出现「雪」，仍指定 `vocab_size=4`。测试集「春风」和「春雨风」共 5 个 token、15 个 UTF-8 字节。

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
8.2981 bits, 0.5532 BPB, 3.1593 PPL
[0.5418 0.5538 0.5532 0.5532]
```

`costs[d][t]` 是第 `d` 篇文档第 `t` 个 token 的预测代价，两个下标均从 0 开始。设所有位置的代价之和为 $`L`$ 比特，原文共 $`B`$ 字节，分词后共 $`N`$ 个 token。对非空文本：

$$
\mathrm{BPB}=\frac{L}{B}, \qquad \mathrm{PPL}=2^{L/N}.
$$

- **BPB** 适用于比较不同分词方案。评测须固定原文、文档边界和字节总数 $`B`$。`byte_lens` 可传入总数 `15` 或逐篇字节数 `[6, 9]`，两者等价。
- **PPL** 适用于固定分词方案下的模型比较。BPB 和 PPL 均以全语料的总损失计算，直接平均逐篇指标通常会引入偏差。
- **查询阶数**由 `order` 指定。基座在有限阶 `n` 下至多使用前 `n-1` 个 token，`'inf'` 使用全部可匹配的后缀，包括超过 64 层的隐式区间。可在独立留出集上比较各阶指标。

### 2.2 文档级留一评测

数值参数 `loo` 控制文档级留一评测（leave-one-out，LOO）。负数表示使用完整训练集；取 `[0, 1]` 内的阈值时，每篇查询至多从训练统计中扣除一篇文档，词表和已校准的门控保持固定。

| 评测任务 | 调用方式 | 训练统计 |
| :--- | :--- | :--- |
| 独立留出集 | `lm.bits(test)` | 完整训练集 |
| 训练集留一损失 | `lm.train_bits()` | 逐篇扣除一份当前文档 |
| 训练集拟合损失 | `lm.train_bits(loo=-1)` | 完整训练集 |
| 整篇或摘录 | `lm.bits(docs, loo=1)` | 扣除一份完整副本，或覆盖全部查询位置的来源文档 |
| 部分重叠 | `lm.bits(docs, loo=0.5)` | 最佳匹配覆盖至少一半查询位置时扣除 |
| 任意正重叠 | `lm.bits(docs, loo=0)` | 整篇匹配或存在唯一匹配片段时扣除 |

**匹配规则。** 先检查整篇匹配；即使训练集中有多份副本，也只扣除一份。否则，找出查询中在整个训练集里恰好出现一次的连续 token 片段，按来源文档分别计算这些片段覆盖的查询位置数。同一来源覆盖的同一位置只算一次。取覆盖位置最多的来源，并列时取训练顺序靠前的文档。覆盖率以查询篇长为分母，必须大于零且不低于 `loo`；没有符合条件的来源时使用完整训练集。

例如训练集为 `[[0, 1, 2, 3], [4, 5]]`。查询 `[1, 2, 6, 6]` 有两个位置被第一篇覆盖，覆盖率为 50%。设 `loo=0.5` 时，扣除整篇 `[0, 1, 2, 3]`，给查询的四个 token 打分；设 `loo=1` 时保留两篇。若只查摘录 `[1, 2]`，覆盖率为 100%，`loo=1` 也会扣除第一篇。匹配使用整篇查询，与 `order` 无关。前缀缓存仍只使用查询中当前位置之前的 token。

`bits()`、`bpb()`、`ppl()` 默认 `loo=-1`。`train_bits()`、`train_bpb()`、`delta_bits()`、`delta_bpb()` 默认 `loo=1`；这些方法直接评测训练文档，`[0, 1]` 内的阈值均扣除当前篇。校准已经用到训练集的留一统计，报告泛化性能时应另设独立留出集。

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
with AnyGram().fit(train, vocab_size=4) as lm:
    assert np.isclose(lm.train_bits(), lm.bits(train, loo=1))
    assert np.isclose(lm.train_bits(loo=-1), lm.bits(train))
    print(f'{lm.train_bits():.4f}  {lm.bits(train):.4f}')  # 17.8633  16.1182
```

```python
from any_gram import AnyGram

with AnyGram().fit([[0, 1, 2, 3], [4, 5]], vocab_size=7) as lm:
    query = [[1, 2, 6, 6]]
    assert lm.bits(query, loo=0.5) == lm.bits(query, loo=0)
    assert lm.bits(query, loo=1) == lm.bits(query, loo=-1)
    assert lm.bits([[1, 2]], loo=1) > lm.bits([[1, 2]])
```

### 2.3 文档前缀缓存

查询默认使用基座模型（`cache=False`）。在同一模型上指定 `cache=True`，即可利用当前文档已读部分的词频和后缀匹配。打分时先预测，再把真实 token 计入缓存，换篇清空。留一评测时仍可使用这一因果信息。

缓存的后缀匹配深度上限为 64，有限阶 `n` 时为 `min(n-1, 64)`。篇内词频统计覆盖整个已读前缀，一阶（`order=1`）查询通过独立门控使用这些词频。文首没有可用前缀，因此每篇至多一个 token 的批次、`ntp([])` 和 `gen([], max_tokens=1)` 在两种设置下使用相同的预测分布。

```python
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with AnyGram(n_threads=2).fit(train, vocab_size=4) as lm:
    for cache in (False, True):
        value = lm.bpb(test, 15, cache=cache)
        print(f'{cache=}: {value:.6f}')
```

```text
cache=False: 0.553205
cache=True: 0.555534
```

本例的两篇测试文档都很短，启用前缀缓存后 BPB 略有上升。不同语料和分词方案的实测结果见[性能基准](benchmarks.md)。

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

`lengths = np.diff(offsets)`。当 `flat` 和 `lengths` 是 C 连续的 `uint32` 或非负 `int32` 数组时，Python 可把这两个缓冲区直接传给 C++。建模时仍需要内存存放索引、内部语料和临时数组。文档迭代器会先在内存中打包；每次取下一篇前，当前篇的 token 已复制到打包缓冲区，因此生成器可以反复填充并 `yield` 同一个数组。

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
[-0.1681 -0.2923] [-0.4911 -0.4483]
0 2 1.7234 -> 1.2323
```

快速估计把第二条规则排在首位。重校准后，第一条规则的收益更高（BPB 降低 0.4911）。它将两处 `ab` 拆成 `a` 和 `b`，训练集从 11 个 token 增至 13 个，原文长度仍为 15 字节。

### 4.2 快速估计与重校准

- `exact=False` 固定已校准的门控参数，按查询阶数与开关选用专用快速路径：
  - `order=1, cache=False`：直接使用精确的[一阶计数公式](perturbation.md#41-一阶计数公式)。
  - `order=1, cache=True`：整批均为词表内单 token 拆分（右侧长度 2～256）时，用矩近似估计一阶前缀缓存增量。即使 `loo=1`，结果也是近似值。
  - `order=2`：语料流长度在限制内时，对词表内规则使用共享基座统计的二阶专用路径。
  - 有限阶 `order>=3`：对词表内规则执行轻量索引更新。
  - `order='inf'`：留一评测时，基座与启用缓存的模型均支持批量微扰；使用完整训练统计时，批量微扰要求 `cache=True`。
- `exact=True` 对每条规则在语料副本上执行改写、重建索引并重新校准，结果与对改写后语料重新 `fit()` 或 `replace()` 后重打分一致。一阶且关闭前缀缓存时，`exact=False` 与 `exact=True` 均使用一阶计数公式。
- **剪枝策略**：先按估计值排序，再用 `exact=True` 复核多条候选规则，以免因排序变化错过收益更高的规则。多条规则联合应用后，需重新测量实际增量，并在重新分词的独立留出集上评测 BPB。

**批量计算条件。** 无穷阶快速路径支持拆分、合并、等长替换和引入新 ID，允许混合批次，规则两侧长度各为 1～256。关闭前缀缓存时要求 `loo >= 0`，且词表内拆分的右侧不能含源词。容量限制与回退路径见[替换微扰](perturbation.md)。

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

两次改写后的语料依次为 `[[1, 0], [0]]`、`[[2], [0]]`。命中并实际改写后，训练集的 token 数和词表大小立即更新。连续改写按调用顺序生效，下一次查询或保存时集中重建索引并重新校准。词表可扩展，已空出的 ID 保留。若还要删掉词表项或重新编号，需同步更新分词器并据此重新训练。

## 5. 预测与生成

`ntp(prefix)` 返回按 token ID 索引的下一词概率向量。`gen()` 执行自回归生成，仅返回新增的 token ID。`prefix` 为当前文档的一维前缀序列。前缀缓存的统计范围限于本次调用提供的前缀和随后生成的序列。

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
prefix = [0]
with AnyGram().fit(train, vocab_size=4) as lm:
    p = lm.ntp(prefix, cache=True)
    assert np.isclose(p.sum(), 1.0)
    greedy = lm.gen(prefix, max_tokens=5, temperature=0, cache=True)
    assert greedy[0] == int(p.argmax())
    print(greedy)
    print(lm.gen(prefix, max_tokens=5, temperature=0.8, seed=42, cache=True))
```

- `prefix=()` 从平滑后的全局一阶词频分布开始。`temperature=0` 每步选取最大概率项，并列时选最小 ID。正温度 $`T`$ 按 $`p_i^{1/T}`$ 归一化后采样；`T=1` 使用原分布。遇到可能下溢的极小概率时，`gen()` 在对数域施加温度；高温下，这些词仍可能被抽中。`ntp()` 返回的 `float64` 会把过小的概率抬到最小正数，直接对返回值做温度变换可能得到不同的权重。可用整数 `seed` 在相同环境中重复采样实验。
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

`save(path, cache=None)` 将模型写入单个 `ANYGRAM2` 二进制文件（`.agm`）。文件始终包含基座索引、基座门控和训练语料。`cache` 控制是否写入文档前缀缓存的门控参数：

| `cache` | 保存行为 |
| :--- | :--- |
| `None`（默认） | 若内存中已有缓存参数，则一并写入。`fit()` 后默认保存完整模型 |
| `True` | 一定写入缓存参数，必要时先重新校准 |
| `False` | 仅保存基座，内存中的缓存参数仍可使用 |

从基座文件加载后，首次需要缓存参数的查询、读取 `cache_params` 或调用 `save(path, cache=True)` 会触发重建。模型用文件中的训练语料重新校准缓存参数。并行求和的次序可能影响结果的浮点末位。每次查询的篇内统计由当前前缀重新计算。分词器及原文字节数需另行保存。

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
        lm.save(full)
        lm.save(base, cache=False)
        expected = lm.bits(test, cache=True)
    with AnyGram.load(full, n_threads=2, verify=True) as restored:
        assert np.isclose(restored.bits(test, cache=True), expected)
    with AnyGram.load(base) as restored:
        assert np.isclose(restored.bits(test, cache=True), expected)
        restored.save(Path(folder) / 'rebuilt.agm', cache=True)
```

- `save()` 在目标目录中写入临时文件后原子替换目标。`load()` 以只读 `mmap` 映射 `ANYGRAM2` 文件，默认检查文件头和索引结构。`verify=True` 还会扫描文件，核对基于 xxHash64 的校验和并执行额外检查，适合排查传输和存储损坏。文件来源需另行确认。
- **迁移 0.1.3 模型**：0.2.0 的 `load()` 仅读取 `ANYGRAM2` 文件。[转换工具](../tools/README.md) 从 `ANYGRAM1` 文件中恢复训练文档和词表大小，调用 `fit()` 重训后保存为 `ANYGRAM2`。请在项目根目录执行以下命令，指定尚不存在的输出路径。旧版一阶专用文件仅含词频，需从原始分词结果重训。

  ```bash
  python tools/convert_v1.py old.agm new.agm
  ```

- 对加载后的模型执行 `replace()`，改写的是该实例的语料；要保留编辑结果，请再调用 `save()`。实际改写后直接 `save(path)` 会重建索引并重新校准基座与缓存；若仅需保存基座，可传 `cache=False`。
- 退出 `with` 会调用 `free()`，释放模型句柄和文件映射。再次打分前需重新 `fit()` 或 `load()`。每个实例独占原生句柄，`copy.copy()` 和 `copy.deepcopy()` 均会抛出 `TypeError`。需要独立实例时，可用 `save()` 和 `AnyGram.load()`。同一实例的原生调用受锁保护。多进程服务可让各工作进程分别 `load()`，由操作系统共享只读文件页；按总核数分配每个进程的 `n_threads`。

### 内存与存储需求

完整文件比基座文件多存 324 个 `float64` 缓存参数，共 2,592 字节。计入 64 字节对齐和区段表开销后，文件增量为 2,624 或 2,688 字节，与训练集大小无关。若需要使用前缀缓存，建议保存完整模型，省去加载后首次使用时扫描训练语料的开销。

估算 `fit()` 的内存峰值时，需计入输入数组、内部语料、后缀索引和校准工作区。实际占用受词表大小、重复结构、文档长度和并行度影响。不同规模语料的拟合峰值与文件大小见[性能基准](benchmarks.md)，区段布局和内存分配见[代码实现](implementation.md)。

## 7. 接口速查

```text
AnyGram(n_threads=1)
fit(docs, vocab_size=None) -> AnyGram
replace(old, new) -> int

bits(docs, order='inf', loo=-1, cache=False, token_wise=False)
train_bits(order='inf', loo=1, cache=False)
bpb(docs, byte_lens, order='inf', loo=-1, cache=False)
train_bpb(byte_lens, order='inf', loo=1, cache=False)
ppl(docs, order='inf', loo=-1, cache=False) -> float

delta_bits(rules, order='inf', loo=1, cache=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', loo=1, cache=False, exact=False)

ntp(prefix=(), order='inf', cache=False)
gen(prefix=(), max_tokens=64, order='inf', temperature=1.0,
    eos_token=None, seed=None, cache=False) -> list[int]

save(path, cache=None) -> None
AnyGram.load(path, n_threads=1, *, verify=False) -> AnyGram
free() -> None
```

### 参数和返回值

- `n_threads` 是正整数，原生引擎最多用 256 个工作线程。`fit()` 返回实例本身。
- `vocab_size` 默认取训练集最大 ID 加一。全空语料需显式指定。合法 ID 范围为 `[0, vocab_size)`，词表上限是 `any_gram.MAX_VOCAB = 2**23 - 1`。单篇长度（含 `replace()` 或增量评估中改写后的长度）和一批规则两侧的 ID 总数各以 `2**32 - 1` 为上限。
- `order` 接受 `1` 至 `2**31 - 1` 的整数表示有限阶，或用 `'inf'`、`'infinity'`、正无穷浮点数、`None` 表示无穷阶。`bits`、`bpb`、`train_bits`、`train_bpb` 在单阶时返回 `float`，非空阶数序列返回按给定顺序排列的 `float64` 一维数组。
- `bits(..., token_wise=True)` 只接受单阶，返回数组列表，每篇一个 `float64` 一维数组。`ppl`、`delta_*`、`ntp`、`gen` 也只接受单阶。`delta_*` 返回每条规则一个值的 `float64` 数组，`ntp` 返回长度为 `vocab_size` 的 `float64` 数组。
- `byte_lens` 取有限非负值，有 token 时总字节数必须为正。空测试集总比特数为 0，PPL 按约定为 1。
- `loo` 接受不大于 `1` 的有限整数或浮点数，包括 NumPy 数值标量，拒绝布尔值。`cache`、`token_wise`、`exact`、`verify` 使用 `bool` 或 `np.bool_`。`save()` 的 `cache` 还接受 `None`。
- 若直接调用 C ABI，`ag_score_ex` 和 `ag_score_delete_words_ex` 的末尾标志参数只接受 `0`（仅基座）或 `1`（启用文档前缀缓存）。

### 只读属性

| 属性 | 类型或形状 | 含义 |
| :--- | :--- | :--- |
| `vocab_size` | `int` 或 `None` | 当前词表大小，未拟合时为 `None` |
| `total_tokens` | `int` | 当前训练语料的 token 总数，未拟合时为 0 |
| `base_params` | `float64[7, 4, 3]` | 84 个基座折扣门控 |
| `cache_params` | `float64[324]` | 324 个前缀缓存门控（313 个高阶门控与 11 个一阶门控） |

数组属性返回副本。若加载的是基座文件，首次读取 `cache_params` 时会按需重建缓存参数。各维参数的含义见[算法原理](algorithm.md)。
