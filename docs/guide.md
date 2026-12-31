[首页](../README.md) · **指南** · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · [对比](distinction.md) · [工具](../tools/README.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](guide_en.md)

# 使用指南与 API 参考

[安装](#1-安装与环境检查) · [训练与评测](#2-训练与评测) · [语料输入](#3-语料输入) · [序列替换与语料编辑](#4-序列替换与语料编辑) · [预测与生成](#5-预测与生成) · [保存与加载](#6-保存与加载) · [接口速查](#7-接口速查)

any-gram 读入一篇文档时，根据已读的前文预测下一个词。本文把分词器输出的一个 token 简称为「词」。分词器负责在原文与整数 token ID 序列之间转换，`AnyGram` 接收按文档分组的 ID。训练、查询和编辑语料时，同一个 ID 应始终表示同一个词。

先用 `fit()` 拟合模型，再按任务选择接口。各节 Python 示例均可独立运行。

| 任务 | 接口 | 返回值 |
| :--- | :--- | :--- |
| 构建后缀索引，校准基座与文档前缀缓存 | `AnyGram(n_threads=1).fit(docs, vocab_size=None)` | 实例本身 |
| 计算指定文档或训练集的预测代价 | `bits()`、`train_bits()` | 总比特数；`bits()` 也可逐词返回代价 |
| 按原文字节数或词数归一化 | `bpb()`、`train_bpb()`、`ppl()` | 每字节比特数（BPB）或困惑度（PPL） |
| 逐条评估替换规则 | `delta_bits()`、`delta_bpb()` | 总比特数或 BPB 的增量数组 |
| 改写训练语料 | `replace(old, new)` | 非重叠匹配次数 |
| 预测下一词或生成续文 | `ntp()`、`gen()` | 概率向量或新增的 token ID 列表 |
| 保存、加载或释放模型 | `save(path)`、`AnyGram.load(path)`、`free()` | `load()` 返回新实例，其余返回 `None` |

## 1. 安装与环境检查

系统要求：Python 3.8+、NumPy 1.20+。预编译包覆盖 Linux（x86-64、ARM64）、Windows（x64）和 macOS（Intel、Apple Silicon）。同一平台和架构的常规 CPython 3.8 及以上版本可共用 `cp38-abi3` wheel。

从 PyPI 安装或升级：

```bash
pip install -U any-gram
```

`pip` 优先选择匹配的 wheel，安装后可直接加载原生内核。从源码安装时，在含 `pyproject.toml` 的项目根目录执行 `pip install .`。编译需要 C++17 工具链：Linux 或 macOS 用 GCC 或 Clang，Windows 用 Visual Studio Build Tools 的「使用 C++ 的桌面开发」组件和 Windows SDK。

安装包名为 `any-gram`，Python 模块名为 `any_gram`。在源码目录外运行以下命令，检查已安装的版本并实际拟合一个模型：

```bash
python -c "import any_gram as ag; print(ag.__version__); print(ag.AnyGram().fit([[0], [1]]).total_tokens)"
```

标准输出应依次为版本号 `0.2.0` 和两篇训练文档的总词数 `2`。

直接在源码目录运行时，若没有匹配的扩展，程序会在首次创建或加载模型时按需编译，并按平台和源码指纹缓存动态库。可用 `CXX` 指定编译器。Windows 用户请在 MSVC x64 开发者命令提示符中执行。测量拟合或加载耗时时，请将本机编译单独计时。

## 2. 训练与评测

### 2.1 模型拟合与评测指标

给定一组测试文档，先看模型预测每个词要花多少比特，再把总开销换算成 BPB 或 PPL。要比较不同阶数或缓存设置，只需拟合一次，查询时分别指定 `order` 和 `cache`。

示例词表为 `春 → 0`、`风 → 1`、`雨 → 2`、`雪 → 3`。训练集中未出现「雪」，显式指定 `vocab_size=4` 可让查询使用全部四个 ID。测试文档「春风」和「春雨风」共 5 个词、15 个 UTF-8 字节。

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
8.2964 bits, 0.5531 BPB, 3.1586 PPL
[0.5418 0.5537 0.5531 0.5531]
```

**第一行：同一份预测代价，两种归一化。** `costs[d][t]` 是第 `d` 篇文档第 `t` 个词的代价，两个下标均从 0 开始。例如 `costs[1][2]` 是读完「春雨」后预测「风」的代价。模型给实际出现的词分配概率 $`p`$，其代价为 $`-\log_2 p`$ 比特（极小概率的数值处理见[算法原理](algorithm.md)）。

把逐词代价相加，本例的总比特数为 $`L \approx 8.2964`$。设原文共 $`B`$ 字节，分词后共 $`N`$ 个词。两个分母均为正时，

$$
\mathrm{BPB}=\frac{L}{B}, \qquad \mathrm{PPL}=2^{L/N}.
$$

- **比较分词方案用 BPB。** 固定原文、文档边界和字节总数 $`B`$。本例给 `byte_lens` 传入总数 `15` 或逐篇字节数 `[6, 9]`，都得到 0.5531 BPB。
- **固定分词方案时也可用 PPL。** 本例先把总比特数除以 5，再以 2 为底取幂，得到 3.1586。

两项指标都越低越好。计算时先汇总全语料的比特数和对应的字节数或词数。直接平均逐篇得分通常会得到不同的结果。

**第二行：按 `orders` 的顺序返回各阶 BPB。** 阶数把待预测的词也算在内。有限阶 `n` 的基座最多取前文最后 `n-1` 个词作上文。一阶只用平滑后的全局词频，二阶最多看前一个词。默认的无穷阶 `order='inf'` 考虑所有在训练语料中有后继的前文后缀。

本例六阶与无穷阶的 BPB 相同，可以从基座的计数方式看出原因。有限阶只在上文恰有 `n-1` 个词的那一层使用原始频次。较短的非空上文和无穷阶的所有非空上文都用**续接计数**：把候选词接在上文后面，统计所得序列有多少种不同的左邻（文首也算一种）。本例预测时最多只读过两个词，六阶查询始终用不到五词上文，因而两种查询用到的各层计数完全相同。

### 2.2 文档级留一评测

评测时，哪些训练文档可以参与计数？在独立留出集上打分，通常使用全部训练文档。在训练集上打分，常用**文档级留一**（leave-one-document-out，LOO）：每次预测一篇文档，先从训练统计中扣除该篇的一份副本，再给整篇打分。

| 评测任务 | 调用方式 | 训练统计 |
| :--- | :--- | :--- |
| 独立留出集 | `lm.bits(test)` | 使用全部训练文档 |
| 训练集留一损失 | `lm.train_bits()` | 逐篇扣除当前文档的一份副本 |
| 训练集拟合损失 | `lm.train_bits(loo=-1)` | 使用全部训练文档 |
| 整篇或摘录 | `lm.bits(docs, loo=1)` | 扣除一份完整副本，或扣除覆盖全部查询位置的来源文档 |
| 部分重叠 | `lm.bits(docs, loo=0.5)` | 最佳来源覆盖至少一半查询位置时，扣除该篇 |
| 任意正覆盖率 | `lm.bits(docs, loo=0)` | 有完整副本或唯一匹配片段时，扣除一篇 |

`loo` 是数值阈值。负数使用完整训练统计；取 `[0, 1]` 内的值时，每篇查询至多扣除一篇训练文档。

- `bits()`、`bpb()`、`ppl()` 接受外部文档，默认 `loo=-1`。启用留一时，需要先确定查询文档的来源。
- `train_bits()` 和 `train_bpb()` 默认 `loo=1`。来源已知，`[0, 1]` 内的阈值都扣除当前篇。
- `delta_bits()` 和 `delta_bpb()` 固定按篇留一。每条规则比较改写前后的留一损失。

```python
import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
with AnyGram().fit(train, vocab_size=4) as lm:
    assert np.isclose(lm.train_bits(), lm.bits(train, loo=1))
    assert np.isclose(lm.train_bits(loo=-1), lm.bits(train))
    print(f'{lm.train_bits():.4f}  {lm.bits(train):.4f}')  # 17.8334  15.9560
```

同一份训练集，逐篇扣除自身时需 17.8334 比特，保留自身时需 15.9560 比特。两条断言分别核对了两种设置下 `train_bits()` 与 `bits(train)` 的总分。

**校准与评测。** 分层门控模型用门控调节不同长度的上文和篇内统计在预测中的权重。`fit()` 先构建后缀索引，再做**单遍驻点校准**：从内置初值出发，在一次文档级留一扫描中汇总各篇的统计量，按驻点方程更新一次门控。无穷阶目标联合校准 84 个基座门控和 313 个高阶缓存门控，一阶目标另行校准 11 个缓存门控。

留一评测逐篇调整计数，所有文档共用同一词表和这 408 个已校准的门控。若每扣除一篇都重新调用 `fit()`，模型会逐篇重新校准，总分通常不同。评估泛化性能时，请使用独立留出集。

**外部文档的匹配规则。** 当 `loo` 在 `[0, 1]` 内时，按以下顺序为每篇查询确定来源：

1. **整篇匹配。** 若训练集中有与查询完全相同的文档，无论有多少份副本，都只扣除一份。
2. **计算覆盖率。** 若无整篇匹配，找出查询中在整个训练集里只出现一次的连续片段。按来源文档合并这些片段覆盖的查询位置，同一位置对同一来源只计一次。将覆盖位置数除以查询总词数，得到该来源的覆盖率。
3. **选择来源。** 取覆盖率最高的一篇，并列时取训练顺序靠前的一篇。覆盖率须大于零且不低于 `loo`，否则使用全部训练文档。

```python
from any_gram import AnyGram

with AnyGram().fit([[0, 1, 2, 3], [4, 5]], vocab_size=7) as lm:
    query = [[1, 2, 6, 6]]
    assert lm.bits(query, loo=0.5) == lm.bits(query, loo=0)
    assert lm.bits(query, loo=0.5001) == lm.bits(query, loo=1) == lm.bits(query)
    assert lm.bits(query, loo=0.5) != lm.bits(query)
    assert lm.bits([[1, 2]], loo=1) > lm.bits([[1, 2]])
```

第一篇训练文档覆盖 `[1, 2, 6, 6]` 的前两个位置，覆盖率为 50%。阈值取 `0` 或 `0.5` 时，扣除整篇 `[0, 1, 2, 3]`，仍给查询的四个词打分；阈值提高到 `0.5001` 或 `1` 时，保留两篇。只查摘录 `[1, 2]` 时，覆盖率为 100%，即使 `loo=1` 也会扣除第一篇，本例的预测代价随之增加。来源匹配使用整篇查询，与 `order` 无关。

### 2.3 文档前缀缓存

`cache=False`（默认）只用基座预测。`cache=True` 再依据当前文档中已经读过的部分调整预测。**先预测，后更新**：每读到一个词，先计算它的预测代价，再把它计入缓存；换篇时清空缓存。留一评测扣除的是训练计数，查询文档的已读前缀仍然可用。

例如，已读前缀为 `[0, 1, 0]` 时，缓存能提供两类信息：

- **篇内词频。** `0` 出现两次，`1` 出现一次。各阶查询都能利用整个前缀的词频，包括 `order=1`。
- **篇内搭配。** 前缀以 `0` 结尾，上一次 `0` 后面接的是 `1`。从二阶起，缓存还会统计匹配后缀在本篇中已有的后继。有限阶 `n` 最多匹配 `n-1` 个词，无穷阶考虑所有已有后继的匹配后缀。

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
cache=False: 0.553093
cache=True: 0.556232
```

本例每篇测试文档内的词都只出现一次。缓存把一部分概率分给本篇已见的词，实际出现的下一个词却总是本篇未见的词，因此 BPB 略有上升。文首的缓存为空，两种设置对首词给出相同的分布，`ntp([])` 和 `gen([], max_tokens=1)` 也是如此。不同语料和分词方案的结果见[性能基准](benchmarks.md)。

## 3. 语料输入

文档边界决定可用的前文、缓存清空的位置和留一时扣除的单位。每篇从空前文开始，文末没有额外的预测代价。显式传入的填充符和结束符与其他词一样参与计数和打分。

`fit()`、`bits()`、`bpb()` 和 `ppl()` 接受以下三种 `docs`：

| 形式 | 文档边界 | 适用场景 |
| :--- | :--- | :--- |
| 嵌套序列或文档迭代器 | 每个元素是一维整数序列；单篇写作 `[doc]` | 小型语料或变长文档 |
| 二维整型 `ndarray` | 每行一篇 | 等长文档 |
| `(flat, lengths)` | 两个一维整型 `ndarray`，分别存放全部 token ID 和每篇的词数 | 分词器批量输出或内存映射数组 |

两个 NumPy 数组组成的二元组一律按 `(flat, lengths)` 解析，须满足 `sum(lengths) == len(flat)`。若 `a`、`b` 各是一篇文档，请传 `[a, b]`，等长时也可传 `np.stack([a, b])`。

以第 2 节的测试集为例，区分词的位置、每篇的词数和原文的字节数：

```text
docs       = [[0, 1], [0, 2, 1]]
flat       = [0, 1, 0, 2, 1]
offsets    = [0, 2, 5]
lengths    = [2, 3]
byte_lens  = [6, 9]
```

`offsets` 标出 `flat` 中的文档边界，相邻两项之差 `lengths = np.diff(offsets)` 给出每篇的词数。第二篇在 `flat[2:5]`，共 3 个词；对应的原文占 9 个 UTF-8 字节。打包语料用 `lengths`，计算 BPB 用 `byte_lens`。

**内存使用。** 二维 ID 矩阵以及打包的 `flat`、`lengths` 数组，若内存对齐、C 连续且类型为 `uint32` 或取值非负的 `int32`，可直接复用数据缓冲区。二维输入需另建篇长数组。拟合还要为内部语料、后缀索引和临时数组分配内存。

文档迭代器会先在内存中打包。程序在取下一篇之前复制当前篇的词，因此生成器可以反复填充并 `yield` 同一个数组。

### BytePiece 与内存映射输入

以下示例需要提供 `encode_batch_flat()` 的 [BytePiece](https://github.com/bojone/bytepiece)。`Tokenizer()` 使用默认字节词表，`encode_batch_flat()` 返回展平的 ID 和文档边界偏移量。`pack()` 将偏移量转成篇长，检查范围后再转为 `uint32`。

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

输出是按 BytePiece 分词后两篇测试文档的整体 BPB。词表和 ID 与第 2 节不同，原文和文档边界相同，分母仍为 15 字节。

`.npy` 文件保留数组形状和数据类型，`np.load(..., mmap_mode='r')` 以只读方式映射文件。若直接使用内存中的分词结果，调用 `AnyGram().fit(pack(train), vocab_size=tok.vocab_size)` 即可。

## 4. 序列替换与语料编辑

把几个词合成一个词，能节省多少比特？**替换微扰**衡量改写前后整份训练语料的预测代价之差。一次局部改写就可能改变全局计数，影响没有命中的文档。

一条 `p → q` 规则写作 `(old, new)`，表示把连续的 `p` 个词替换成 `q` 个词。两侧都是非空的一维 token ID 序列。`old` 使用当前词表中的 ID，`new` 可引入新 ID。扩词（Grow）可把一串词合成新词，剪枝（Prune）可把一个词拆成已有词。比较分词方案时，须自行确认两侧解码得到完全相同的字节。

`delta_bits()` 和 `delta_bpb()` 在同一份训练语料上独立评估每条规则，按输入顺序返回增量。`delta_bits()` 以总比特数计，`delta_bpb()` 再除以训练原文的字节总数。**增量取改写后减改写前，负值表示节省。** 要实际改写语料，调用 `replace()`。

### 4.1 混合批次：估计、复核与执行

训练原文 `baaba`、`baaabab`、`ba`、`babaa` 共 19 字节。初始词表使用 ID 0～3，解码表还列出候选新词 `aba`（ID 4）。下面以无穷阶留一损失比较拆分、合并、移动词界和扩词。对每种缓存设置，分别计算快速估计值（`fast`）和精确复核值（`refit`），最后按启用缓存时的复核结果选择规则。

```python
import numpy as np
from any_gram import AnyGram

pieces = [b'a', b'b', b'ab', b'ba', b'aba']
train = [[1, 0, 2, 0], [3, 0, 2, 0, 1], [1, 0], [3, 3, 0]]
names = ['split', 'merge', 'shift', 'grow']
rules = [
    ([2], [0, 1]),     # ab -> a | b
    ([1, 0], [3]),     # b | a -> ba
    ([2, 0], [0, 3]),  # ab | a -> a | ba
    ([2, 0], [4]),     # ab | a -> aba
]

def decode(ids):
    return b''.join(pieces[i] for i in ids)

assert all(decode(x) == decode(y) for x, y in rules)
B = sum(len(decode(doc)) for doc in train)
with AnyGram().fit(train, vocab_size=4) as lm:
    refit = {}
    print('cache  rule      fast    refit')
    for cache in (False, True):
        fast = lm.delta_bpb(rules, B, cache=cache)
        refit[cache] = lm.delta_bpb(rules, B, cache=cache, exact=True)
        for name, a, b in zip(names, fast, refit[cache]):
            print(f'{cache!s:5}  {name:5}  {a:+.4f}  {b:+.4f}')

    best = int(refit[True].argmin())
    if refit[True][best] < 0:
        before = lm.train_bpb(B, loo=1, cache=True)
        hits = lm.replace(*rules[best])
        after = lm.train_bpb(B, loo=1, cache=True)
        assert np.isclose(after - before, refit[True][best])
        print(names[best], hits, lm.vocab_size, lm.total_tokens, f'{before:.4f} -> {after:.4f}')
```

```text
cache  rule      fast    refit
False  split  -0.0204  -0.0917
False  merge  -0.0757  +0.4125
False  shift  -0.1914  -0.1624
False  grow   -0.1314  -0.2052
True   split  -0.0847  -0.1172
True   merge  -0.0764  +0.4136
True   shift  -0.1881  -0.1471
True   grow   -0.1397  -0.2116
grow 2 5 12 1.3613 -> 1.1497
```

**读表时先看符号，再比较大小。** 两种缓存设置下，`merge` 的增量在复核后都由负转正；`fast` 列中节省最多的是 `shift`，`refit` 列中则是 `grow`。这两条规则争用同样的两处 `ab | a`，执行其中一条后，另一条就失去了这两处匹配。

**最后一行是实际改写结果。** `grow` 把两处 `ab | a` 都换成 ID 4，词表从 4 扩到 5，词数从 14 降到 12，原文仍为 19 字节。启用缓存时，BPB 从 1.3613 降至 1.1497，增量约为 `-0.2116`。断言用舍入前的数值核对实测增量与复核结果。

### 4.2 候选规则的筛选与复核

比较候选时，固定 `order`、`cache` 和原文字节总数。按篇留一时，改写前扣除原文档，改写后扣除改写过的文档。未命中或两侧相同的规则，增量均为 0。计算有效规则数时，排除这两类规则，重复项只计一次。

1. **初筛（`exact=False`，默认）。** 各阶都沿用原门控，即使规则引入新 ID。从二阶到无穷阶，符合条件的规则可共享一次语料扫描，估计各自的增量。超长规则单独完整重计。适用条件见[替换微扰 §1.4](perturbation.md#14-批量规则的计算路径)。
2. **精确复核（`exact=True`）。** 复核排名靠前或增量接近零的候选。每条规则独立计算，参照值是改写语料后从内置初值重新拟合、打分所得的增量，允许浮点舍入误差。一阶关闭缓存时，可直接由词频求得同一结果。
3. **执行与重评。** 用 `replace()` 执行选中的规则，再在新语料上重评其余候选。多条规则可能相互影响，应直接测量整组编辑前后的总增量。要检验新分词方案的泛化性能，请用它对独立留出集重新分词并评测 BPB。

**怎样核对批量估计？** 对任意有限阶 `n`，逐条调用 `lm.delta_bits([rule], order=n, cache=cache, exact=False)[0]`，即可得到固定门控参照。无穷阶的单条结果仍可能是估计值。若改写前后各篇长度都小于 `2**31 - 1`，可取严格大于所有篇长的有限阶逐条核对。此时两侧都用不到原始频次顶层，预测与无穷阶一致。

**一阶如何打分？** 基座使用平滑后的经验分布，训练折为空时取均匀分布。关闭缓存时，两种 `exact` 设置给出相同的精确增量。开启缓存时，每条规则都要在改写后的语料上完整打分，逐词更新篇内词频。`exact=False` 沿用原来的 11 个一阶缓存门控，`exact=True` 重新校准。

### 4.3 `replace()` 与索引重建

`replace(old, new)` 在每篇文档内从左到右选取互不重叠的匹配，返回命中总数。例如，`[0, 0]` 在 `[0, 0, 0]` 中只命中一次。本次写入的词从下一次调用起才参与匹配。连续调用时，每条规则都作用于上一条规则执行后的语料。

- **立即更新语料。** 若命中 `hits` 次，`total_tokens` 的变化量为 `hits * (q - p)`。有命中时，`vocab_size` 取原词表大小与 `max(new) + 1` 的较大值。空出的 ID 仍保留；要删除词表项或重新编号，需同步更新分词器并重新拟合。
- **按需重建索引。** 语料发生变化后，程序将重建推迟到下一次需要索引的操作。连续多次改写后再打分、读取门控参数或保存模型，只需为最终语料重建一次索引并重新校准。

## 5. 预测与生成

给定当前文档的一维前缀 `prefix`，`ntp(prefix)` 返回下一词的概率向量，`p[i]` 是 token ID 为 `i` 的词的概率。`gen()` 每生成一个词就把它接到前缀末尾，返回值只包含新增的 token ID。启用缓存时，篇内统计仅来自本次调用传入的前缀和随后生成的词。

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

两行输出都从 `[0]` 之后开始，各含 5 个新 ID。第一行是贪心解码结果，首个 ID 与 `p.argmax()` 一致。第二行按温度 `0.8` 采样，用 `seed=42` 可在相同环境中复现。

- **初始分布。** 省略前缀或传 `prefix=()` 时，首词按平滑后的全局一阶词频分布预测。
- **贪心解码。** `temperature=0` 时，每步选概率最大的词，并列时取最小 ID。
- **温度采样。** 温度 $`T \gt 0`$ 时，将权重 $`p_i^{1/T}`$ 归一化后采样；`T=1` 使用原分布。极小概率可能下溢，此时 `gen()` 在对数域处理温度。`ntp()` 返回概率时以最小正 `float64` 为下限，直接对返回值施加温度可能得到不同的权重。
- **停止条件。** `max_tokens` 限制新增词数。若希望模型学习何时结束，可在每篇训练文档末尾追加专用结束符，生成时传入 `eos_token=eos_id`。一旦生成该 ID，`gen()` 就将它计入结果并停止。

<details>
<summary>基于 ntp() 的 top-k 与核采样（top-p）示例</summary>

每步先按概率从高到低保留前 `k` 个词并重新归一化，再从高到低累加概率，达到 `p` 即止。在选出的词中按相对概率抽取一个词。设 `k=lm.vocab_size` 时只做核采样。示例使用温度 1。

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

输出是接在 `[0]` 之后的 8 个 ID。每一步都用包含先前采样结果的完整前缀重新调用 `ntp()`。

</details>

## 6. 保存与加载

`save(path)` 将训练语料、后缀索引和全部 408 个已校准的门控写入一个 `ANYGRAM2` 文件（`.agm`）。加载后可直接选择 `cache=False` 或 `cache=True`。启用缓存时，模型复用文件中的缓存门控，篇内计数从每篇文档的开头重新累积。分词器和原文字节数需另行保存。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from any_gram import AnyGram

train = [[0, 1, 2], [2, 0], [1, 2], [0, 1, 0, 2]]
test = [[0, 1], [0, 2, 1]]
with TemporaryDirectory() as folder:
    path = Path(folder) / 'model.agm'
    with AnyGram().fit(train, vocab_size=4) as lm:
        lm.save(path)
        expected = [lm.bits(test, cache=c) for c in (False, True)]
    with AnyGram.load(path, n_threads=2, verify=True) as restored:
        actual = [restored.bits(test, cache=c) for c in (False, True)]
        np.testing.assert_allclose(actual, expected)
```

断言逐项比较原实例与加载后实例的总比特数。第一项只用基座，第二项启用文档前缀缓存。两项各自应在浮点误差范围内复现。

- **写入与编辑。** `save()` 先在目标目录写临时文件，再原子替换目标。对加载的实例调用 `replace()`，只改写该实例中的语料。要保留编辑结果，请再次调用 `save()`；若还有待重建的索引，保存前会先重建并重新校准。
- **加载与校验。** `AnyGram.load()` 以只读 `mmap` 映射文件，默认检查文件头、索引结构和参数范围。`verify=True` 还会扫描文件、核对基于 xxHash64 的校验和并执行额外检查，用于发现存储或传输损坏。文件来源需另行确认。
- **迁移 0.1.3 模型。** 0.2.0 的 `load()` 读取 `ANYGRAM2` 文件。[转换工具](../tools/README.md) 从 `ANYGRAM1` 文件恢复训练文档和词表大小，调用 `fit()` 重新拟合后保存为 `ANYGRAM2`。旧版一阶专用文件只含词频，需用原始分词结果重新拟合。转换时在项目根目录执行以下命令，指定尚不存在的输出路径：

  ```bash
  python tools/convert_v1.py old.agm new.agm
  ```

- **实例与资源。** 退出 `with` 时，`free()` 释放原生句柄和文件映射。再次打分前需重新拟合或加载模型。每个实例独占句柄，`copy.copy()` 和 `copy.deepcopy()` 均抛出 `TypeError`。需要独立实例时，可保存一次，再分别加载。
- **并发访问。** 同一实例的原生调用通过锁串行执行。多进程服务可让各工作进程分别调用 `AnyGram.load()`，由操作系统共享只读文件页。按可用的总核数为各进程分配 `n_threads`。

### 内存与存储需求

**磁盘空间。** 门控参数段固定占 `408 × 8 = 3,264` 字节，包括 84 个归一化基座门控和 324 个缓存门控。模型文件的大小主要取决于训练语料和后缀索引。

**拟合峰值内存。** 估算 `fit()` 的内存需求时，需计入输入数组、内部语料、后缀索引和校准工作区。实际占用受词表大小、重复模式、篇长和并行度影响。实测峰值与文件大小见[性能基准](benchmarks.md)，文件布局与内存分配见[代码实现](implementation.md)。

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

delta_bits(rules, order='inf', cache=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', cache=False, exact=False)

ntp(prefix=(), order='inf', cache=False)
gen(prefix=(), max_tokens=64, order='inf', temperature=1.0,
    eos_token=None, seed=None, cache=False) -> list[int]

save(path) -> None
AnyGram.load(path, n_threads=1, *, verify=False) -> AnyGram
free() -> None
```

### 参数和返回值

| 参数 | 取值与约定 |
| :--- | :--- |
| `n_threads` | 接受 `1` 至 `2**32 - 1` 的整数，读取时返回实际线程上限（最多 256）。可在拟合或加载后用 `lm.n_threads = 8` 调整后续调用的上限。 |
| `vocab_size` | 正整数，上限为 `any_gram.MAX_VOCAB = 2**23 - 1`。默认为训练集最大 ID 加一。语料中没有词时须显式指定。训练和查询使用的 token ID 须在 `[0, vocab_size)` 内。 |
| `docs` | [输入文档](#3-语料输入)每篇至多 `2**32 - 1` 个词。此限制也适用于执行替换或评估增量时改写后的文档。 |
| `rules` | 由 `(old, new)` 组成的[规则批次](#4-序列替换与语料编辑)。整批规则两侧的 ID 总数至多为 `2**32 - 1`。 |
| `order` | 有限阶为 `1` 至 `2**31 - 1` 的整数。无穷阶可写作 `'inf'`、`'infinity'`（均忽略大小写）、正无穷浮点数或 `None`。 |
| `loo` | [文档级留一阈值](#22-文档级留一评测)，接受不大于 `1` 的有限整数或浮点数，包括相应的 NumPy 标量，拒绝布尔值。 |
| `byte_lens` | 原文字节总数或逐篇字节数。各项及总和须有限且非负；有词时总和须为正。计算 BPB 只使用总和。 |
| `cache`、`token_wise`、`exact`、`verify` | `bool` 或 `np.bool_`。`verify` 只能按关键字传入。 |
| `prefix`、`max_tokens` | `prefix` 是一维 token ID 序列。`ntp()` 要求前缀长度小于 `2**32 - 1`。`gen()` 的 `max_tokens` 为非负整数，取 `0` 时返回 `[]`，取正值时要求前缀长度与它的和小于 `2**32 - 1`。 |
| `temperature`、`eos_token`、`seed` | 温度为有限非负数。`eos_token` 为词表内 ID 或 `None`（不设结束符）。`seed` 为整数或 `None`（随机选取种子）。 |

`fit()` 返回实例本身。打分、预测与生成的返回值如下：

| 方法 | `order` | 返回值 |
| :--- | :--- | :--- |
| `bits()`、`bpb()`、`train_bits()`、`train_bpb()` | 单阶或非空阶数序列 | 单阶返回 `float`；序列返回按输入顺序排列的一维 `float64` 数组 |
| `bits(..., token_wise=True)` | 单阶 | 数组列表，每篇一个一维 `float64` 数组 |
| `ppl()` | 单阶 | `float` |
| `delta_bits()`、`delta_bpb()` | 单阶 | 一维 `float64` 数组，每条规则一个值 |
| `ntp()` | 单阶 | 长度为 `vocab_size` 的一维 `float64` 数组 |
| `gen()` | 单阶 | 新生成的 token ID 列表，含生成的结束符（如有） |

测试集中没有词时，按约定总比特数和 BPB 均为 0，PPL 为 1。

### 只读属性

| 属性 | 类型或形状 | 含义 |
| :--- | :--- | :--- |
| `vocab_size` | `int` 或 `None` | 当前词表大小；拟合前或释放后为 `None` |
| `total_tokens` | `int` | 当前训练语料的总词数；拟合前或释放后为 0 |
| `base_params` | `float64[7, 4, 3]` | 84 个绝对折扣值，依次按层的阶数、该层上文的后继总计数、单个后继的计数分档 |
| `cache_params` | `float64[324]` | 324 个文档前缀缓存门控，前 313 个用于高阶查询，后 11 个用于一阶查询 |

两个数组属性都返回副本。`base_params` 的最后一维对应计数 `1`、`2`、`3` 及以上。将三列分别除以 `1`、`2`、`3`，即可在浮点舍入误差范围内还原文件中的归一化门控。详见[算法原理 §2.2](algorithm.md#22-统一分层门控与基座参数化)。
