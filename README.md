<div align="center">

<p>
  <img src="docs/assets/banner.svg" alt="any-gram — 从一阶到无穷阶的统计语言模型" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/any-gram/"><img src="https://img.shields.io/badge/any--gram-0.2.0-6D28D9?style=flat-square&labelColor=334155" alt="any-gram 0.2.0"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="docs/guide.md">使用指南</a> ·
  <a href="docs/algorithm.md">算法原理</a> ·
  <a href="docs/perturbation.md">替换微扰</a> ·
  <a href="docs/implementation.md">代码实现</a> ·
  <a href="docs/benchmarks.md">性能基准</a> ·
  <a href="docs/distinction.md">引擎对比</a> ·
  <a href="docs/CHANGELOG.md">更新日志</a> ·
  <a href="tests/README.md">测试套件</a> &nbsp;|&nbsp;
  <a href="README_en.md">English</a>
</p>

</div>

**any-gram** 是一个任意阶统计语言模型库。给定按文档分组的 token ID，训练一次基座，就能在同一份索引上比较一阶、二阶、六阶乃至无穷阶模型，计算一段文本需要多少比特，或预测下一个 token 的概率分布。

以 `abc` 为前文预测下一个 token。二阶模型只看 `c`，三阶模型最多看 `bc`。**无穷阶**让模型利用训练语料能提供的所有匹配后缀；长匹配证据稀疏时，短后缀仍会参与预测。`order` 在查询时指定，默认是 `'inf'`。

## 快速上手

需要 Python 3.8+ 和 NumPy 1.20+。在 Linux 或 macOS 上，若没有预编译的动态库，首次构造或加载模型会调用 C++17 编译器（`g++` 或 `clang++`）。

在含 `pyproject.toml` 的源码目录安装：

```bash
python -m pip install .
```

使用包索引安装和检查运行环境的方法见[使用指南](docs/guide.md#1-安装与环境检查)。

下面用两篇短文训练，给第三篇打分。每个字节就是一个 token，所以词表大小是 256。三段 Python 代码可以顺序执行。

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
byte_lens = [6]

lm = AnyGram().fit(train, vocab_size=256)
orders = [1, 2, 3, 6, 'inf']
for n, value in zip(orders, lm.bpb(test, byte_lens, order=orders)):
    print(f'{str(n):>3}  {value:.4f}')
```

```text
  1  1.9479
  2  1.2469
  3  1.0011
  6  0.9187
inf  0.9187
```

第二列是**每字节比特数**（bits per byte，BPB），即全部 token 的预测代价之和除以原文总字节数，越低越好。这里六阶与无穷阶相同：两篇训练文档最长只有五个字节，找不到后面还跟着一个 token 的五字节上文。改用分词器时，`byte_lens` 仍按原文的 UTF-8 字节数计算。

### 一个 token 的代价从哪里来？

`ntp()` 返回给定前文后整个词表的概率。取出 `ab` 后接 `c` 的概率，就能复算测试文档第三个字节的代价：

```python
from math import log2

p = lm.ntp(list(b'ab'))[ord('c')]
costs = lm.bits(test, token_wise=True)[0]
print(f'{p:.4f}  {-log2(p):.4f}  {costs[2]:.4f}')  # 0.2750  1.8624  1.8624
print(f'{costs.sum():.4f}  {lm.bits(test):.4f}')  # 5.5121  5.5121
```

六个位置共花费约 5.5121 比特，除以 6 就是上表的 0.9187 BPB。若要从这篇文档接着写，可以用 `lm.gen(test[0], max_tokens=64)` 生成后续 token。

### 怎样利用当前文档和相似词？

假设分词后训练语料中常见「北京 地铁」和「上海 地铁」，现在想预测「深圳」后面的词。

- **词类建模**（`cls=True`）：若模型根据后继词把这些地名分到同一类，预测时就能借用同类地名的搭配统计。
- **文档前缀缓存**（`cache=True`）：若本篇前面已经出现「深圳 地铁」，模型可以直接利用这次出现。缓存先预测、再更新，换篇清空。

两个模块按需分别拟合。沿用上面的 `lm`，就能比较四种组合：

```python
for cache in (False, True):
    for cls in (False, True):
        value = lm.bpb(test, byte_lens, cache=cache, cls=cls)
        print(f'{cache=}, {cls=}: {value:.4f} BPB')
lm.free()
```

小样例中打开词类开关前后分数相同。下面的词级实验展示了在更丰富的搭配上能学到多少信息。

## 模型怎样训练？

**分配给短上文多少概率？** 基座沿用 Kneser–Ney 式插值回退：从已见后继的计数中扣掉一部分，把省下的概率质量分给较短上文的分布。基座按阶数、上下文频度和后继计数共享 `7 × 4 × 3 = 84` 个折扣参数。八阶及以上共享一组折扣，仍各自使用对应长度的匹配统计。

**用什么数据学折扣？** 轮流扣除一篇训练文档的计数，用其余文档预测这一篇。以全语料的无穷阶文档级留一损失为拟合依据，这就是留一最大似然（LOO-MLE）。目标按文档求和，与文档排列无关。大语料可先按内容指纹选取一组文档求初值，再用全语料优化。前缀缓存的 16 个参数和词类建模的 24 个参数分别在已拟合的基座上学习。详见[算法原理](docs/algorithm.md)和[索引实现](docs/implementation.md)。

**如何评估分词变化？** `delta_bits()` 和 `delta_bpb()` 分别估计每条替换规则对训练集总比特数和 BPB 的影响，负数表示节省。可先用默认模式筛选，再用 `exact=True` 逐条复核。快速路径固定词类划分，重新聚类可能改变收益的正负。`replace()` 用来实际改写语料。详见[替换微扰](docs/perturbation.md)。

## 性能摘要

下表为 Linux x86-64、16 线程实测。`300M` 与 `900M` 指分词前的语料字节规模。`fit()` 只计基座，后两项拟合时间各自为**额外耗时**。峰值是基座拟合结束时记录的进程历史峰值常驻内存，包含输入。

| 训练集 | token 数 | `fit()` | 峰值 | 前缀缓存耗时 | 词类建模耗时 | 基座 / 完整文件 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `300M` 词级 | 54.17M | 2.47 s | 1.17 GiB | 1.78 s | 5.94 s | 520.4 / 585.6 MiB |
| `byte100M` 字节级 | 100.00M | 8.77 s | 1.87 GiB | 7.89 s | 9.00 s | 812.6 / 812.8 MiB |
| `900M` 词级 | 162.62M | 9.51 s | 2.88 GiB | 6.91 s | 18.26 s | 1.53 / 1.66 GiB |

在 `300M` 词级模型（词表大小 97,541）的 10,000 篇留出文档上，六阶到无穷阶的基座 BPB 从 1.7859 降到 1.7813。相比之下，利用本篇已经读过的内容带来了更大的降幅。

![300M 词级模型：四种配置在九个查询阶数下的留出集 BPB](docs/assets/bpb_order_curves.svg)

| 预测设置 | 留出集 BPB-inf ↓ | 相对基座降幅 | 训练集 94,993 条拆分规则的快速评估耗时 |
| :--- | ---: | ---: | ---: |
| 基座 | 1.7813 | — | 7.34 s |
| `cls=True` | 1.6625 | 6.67% | 13.86 s |
| `cache=True` | 1.3901 | 21.96% | 14.23 s |
| `cache=True, cls=True` | **1.3227** | **25.74%** | 20.87 s |

同样的词类建模在 `byte100M` 的字节级留出集上只把基座 BPB 从 1.8438 降到 1.8431。选用扩展时，建议在自己的分词方式和文档边界下比较四种配置。更多数据见[性能基准](docs/benchmarks.md)和[与 KenLM、infini-gram 的比较](docs/distinction.md)。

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

[Apache License 2.0](LICENSE)
