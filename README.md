<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/banner.svg" alt="any-gram — 从一阶到无穷阶的统计语言模型" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/any-gram/"><img src="https://img.shields.io/badge/any--gram-0.2.0-6D28D9?style=flat-square&labelColor=334155" alt="any-gram 0.2.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="https://github.com/bojone/any-gram/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/any-gram/blob/main/docs/guide.md">使用指南</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/algorithm.md">算法原理</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/perturbation.md">替换微扰</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/implementation.md">代码实现</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md">性能基准</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/distinction.md">引擎对比</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/tools/README.md">配套工具</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG.md">更新日志</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/tests/README.md">测试套件</a> &nbsp;|&nbsp;
  <a href="https://github.com/bojone/any-gram/blob/main/README_en.md">English</a>
</p>

</div>

**any-gram** 是一个支持任意阶查询的统计语言模型库。给定按文档分组的 token ID，模型逐词预测下一个 token，并用比特数衡量预测代价。调用一次 `fit()`，就能在同一份索引上比较从一阶到无穷阶的预测结果。

例如，读到 `abcab` 时，下一个字节更可能是 `c` 还是 `d`？基座会在训练语料中查找 `b`、`ab`、`cab` 等后缀，统计它们后面出现过哪些字节。开启**文档前缀缓存**后，模型还会利用本篇刚刚出现过的 `ab → c`。

## 快速上手

系统要求：Python 3.8+、NumPy 1.20+。Linux（x86-64、ARM64）、Windows（x64）和 macOS（Intel、Apple Silicon）提供 CPython 预编译包。安装匹配的 wheel 后可直接使用；从源码构建需要 C++17 编译器。

从 PyPI 安装或升级：

```bash
pip install -U any-gram
```

**从 0.1.3 升级。** 旧代码请参照[接口迁移表](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG.md#从-013-升级)。旧版高阶模型可用[迁移工具](https://github.com/bojone/any-gram/blob/main/tools/README.md#命令行用法)从 `ANYGRAM1` 文件恢复语料，重新拟合并保存为 `ANYGRAM2`。旧版一阶专用文件只含词频，需用原始 token 序列重新拟合。

下面以一个字节为一个 token，比较同一测试集上不同阶数的每字节比特数（BPB）。数值越低，预测代价越小。

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
byte_lens = [len(doc) for doc in test]
orders = [1, 2, 3, 6, 'inf']

with AnyGram().fit(train, vocab_size=256) as lm:
    base = lm.bpb(test, byte_lens, order=orders)
    cached = lm.bpb(test, byte_lens, order=orders, cache=True)
    print('order    base  +cache')
    for n, a, b in zip(orders, base, cached):
        print(f'{n!s:>5}  {a:.4f}  {b:.4f}')
```

```text
order    base  +cache
    1  1.9479  1.9381
    2  1.6540  1.3818
    3  1.4579  1.1775
    6  1.3799  1.1420
  inf  1.3799  1.1420
```

**看一个位置。** 预测 `abcabc` 的最后一个字节时，训练集中的 `ab` 后面各出现过一次 `c` 和 `d`，还有一次恰好到达文末。无穷阶基座给 `c` 和 `d` 各约 24.47% 的概率。开启缓存后，篇内已有的 `ab → c` 使两者的概率分别变为 60.87% 和 10.95%。可在上面的 `with` 块中用 `lm.ntp(list(b'abcab'), cache=True)[ord('c')]` 核对。

**看整篇。** 若模型给实际出现的字节分配概率 *p*，预测代价就是 −log₂ *p* 比特。概率为 1/2 时花费 1 比特，为 1/4 时花费 2 比特。把各位置的代价相加，再除以原文的 6 个字节，就得到表中的 BPB。即使一个 token 覆盖多个字节，`byte_lens` 也按分词前的字节数填写。这样才能在同一份文本上比较不同词表。

## 核心特性

| 要回答的问题 | 接口与约定 |
| :--- | :--- |
| 上文要看多长？ | `order=n` 让基座最多使用最近的 `n-1` 个 token；默认 `order='inf'` 使用全部匹配后缀。`bits()` 和 `bpb()` 可一次查询多个阶数。 |
| 哪些训练文档参与计数？ | `bits()` 默认使用全部训练文档（`loo=-1`）。`train_bits()` 默认按篇留一（`loo=1`），`delta_bits()` 始终按篇留一。外部查询可按[整篇匹配或唯一片段覆盖率](https://github.com/bojone/any-gram/blob/main/docs/guide.md#22-文档级留一评测)扣除至多一篇。 |
| 本篇能提供什么信息？ | `cache=True` 使用已读前缀的词频，二阶及以上还参考匹配后缀的历史后继。缓存先预测、后更新，每篇从空缓存开始。 |
| 下一个词有多大概率？ | `ntp()` 给出全词表分布，`gen()` 据此贪心解码或按温度采样。`bits(..., token_wise=True)` 给出实际序列的逐词代价。 |
| 换一种切分能节省多少比特？ | `delta_bits()` 独立评估每条拆分、合并或词界调整规则。增量为改写后减去改写前的代价，负值表示节省。`delta_bpb()` 再除以原文字节数。`exact=False` 在各阶都沿用原门控，从二阶起可批量估计增量。可用 `exact=True` 重新校准并复核，再用 `replace()` [改写语料](https://github.com/bojone/any-gram/blob/main/docs/guide.md#4-序列替换与语料编辑)。 |
| 怎样复用模型？ | `save(path)` 把训练语料、索引和全部门控写入一个 `.agm` 文件。`AnyGram.load()` 以只读内存映射加载，查询时可自由开关缓存。 |

## 算法原理

**分层门控模型。** 长上文通常更具体，短上文通常有更多观测。基座采用插值型 Modified Kneser–Ney 的计数方式：每层给见过的后继分配一部分概率，把余下的概率交给短一级的上文。启用缓存后，模型再用当前文档的前缀调整基座预测。

| 门控 | 个数 | 作用 |
| :--- | ---: | :--- |
| 基座折扣 | 84 | 按阶数、行总数和后继计数分为 `7 × 4 × 3` 档。八阶及以上共享折扣，各层分别计数。 |
| 高阶缓存 | 313 | 二阶及以上，结合篇内词频和后缀匹配结果调整预测。 |
| 一阶缓存 | 11 | 一阶查询时，用篇内词频调整全局词频分布。 |

**单遍驻点校准。** `fit()` 建好索引后，逐篇扣除当前文档的全局计数，再预测这篇文档。一次扫描同时收集两个带缓存目标的统计量：无穷阶目标联合校准前两组门控（84 + 313），一阶目标独立校准第三组（11）。两个目标都在文档级留一对数似然上加入居中 Beta 先验（κ = 2）。从先验众数出发，按驻点方程做一次投影不动点更新，求得近似解。

**初值从哪里来？** 离线元学习在多份语料上搜索一套共享初值，以单步校准后的留出预测代价为准。每个初值同时也是对应先验的众数。源码以 16 位整数保存这张表，训练新语料时直接读取。

**为什么一次拟合能查询任意阶？** 后缀索引把结束位置集合相同的子串合并为一个状态。查询时，阶数决定沿后缀链使用哪些计数。对二阶及以上的基座，只有达到指定有限阶的顶层使用原始频次，其余上文层都数不同的左邻。超过最长有效匹配后，再提高阶数，预测就会稳定下来。这就是[无穷阶极限](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md#13-无穷阶极限)。

[算法推导](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md) · [索引实现](https://github.com/bojone/any-gram/blob/main/docs/implementation.md) · [替换微扰](https://github.com/bojone/any-gram/blob/main/docs/perturbation.md) · [复现 408 个门控初值](https://github.com/bojone/any-gram/blob/main/tools/README.md#复现内置初值)

## 性能摘要

**固定分词器，改变训练语料大小。** 三组实验共用同一份 BytePiece 词表（29,814 个 ID）和 24 MB 留出集。`fit()` 在 16 个线程上构建索引并校准门控，文件大小按 `.agm` 的实际字节数折算为十进制 MB。每行的两列 BPB 来自同一模型，均以 `order='inf', loo=-1` 打分，只切换 `cache`。

| 训练规模 | 训练 token 数 | `fit()` | 模型文件 | Base BPB ↓ | + Cache BPB ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 31,118,957 | 1.715 s | 312.92 MB | 1.848738 | 1.378904 |
| 300 MB | 95,054,347 | 5.906 s | 940.49 MB | 1.664553 | 1.276641 |
| 900 MB | 289,712,857 | 19.348 s | 2,892.13 MB | 1.473325 | 1.165945 |

以 900 MB 这一行为例，开启缓存后，BPB 从 1.473325 降至 1.165945。若要比较**不同词表**，可看 [BytePiece 的剪枝实验](https://github.com/bojone/bytepiece/blob/main/docs/benchmarks.md#21-高阶语言模型剪枝)：固定原文和评测设置，让每种分词器分别编码训练集与留出集。

[基准与测量方法](https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md) · [在自己的语料上测量](https://github.com/bojone/any-gram/blob/main/benchmarks/README.md) · [10 GB 与 30 GB 压力测试](https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md#22-大规模语料与索引位宽) · [引擎对比](https://github.com/bojone/any-gram/blob/main/docs/distinction.md)

## 引用

```bibtex
@misc{anygram2026,
  title={{any-gram}: Any-Order LOO-MLE Language Models up to Infinity},
  author={Jianlin Su},
  year={2026},
  howpublished={\url{https://github.com/bojone/any-gram}},
}
```

## 许可证

[Apache License 2.0](https://github.com/bojone/any-gram/blob/main/LICENSE)
