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

**any-gram** 是一个支持任意阶查询的统计语言模型库，采用 Kneser–Ney 插值回退和文档级留一最大似然估计（LOO-MLE）。每种分词方案只需训练一次，即可在同一份索引上评测不同阶数、词类建模和文档前缀缓存对预测性能的影响。

## 快速上手

运行环境：Linux 或 macOS，Python 3.8+，NumPy 1.20+。首次构造或加载模型时，若未找到可用的动态库，程序会调用 C++17 编译器（`g++` 或 `clang++`）。在源码根目录执行：

```bash
python -m pip install .
```

输入为按文档分组的 token ID 序列。以下示例以字节为 token，在同一测试集上计算各阶模型的每字节比特数（BPB，越低越好）。

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
byte_lens = [len(doc) for doc in test]
orders = [1, 2, 3, 6, 'inf']

with AnyGram().fit(train, vocab_size=256) as lm:
    scores = lm.bpb(test, byte_lens, order=orders)
    for n, bpb in zip(orders, scores):
        print(f'BPB-{n}: {bpb:.4f}')
```

```text
BPB-1: 1.9479
BPB-2: 1.2469
BPB-3: 1.0011
BPB-6: 0.9187
BPB-inf: 0.9187
```

`byte_lens` 指原文的字节数。使用分词器时，仍按分词前的原文计算。输入格式、BytePiece 集成及完整方法签名见[使用指南](docs/guide.md)。

## 核心特性

- **任意阶查询**：`order=n` 最多使用最近的 `n-1` 个 token 作为上文；默认的 `order='inf'` 使用全部可匹配的后缀。`bits()` 和 `bpb()` 支持一次指定多个阶数。
- **文档级留一评测**：`loo=True` 从训练计数中扣除一份与待评测文档完全匹配的副本。`train_bits()` 和 `train_bpb()` 默认启用留一评测。
- **词类建模**：`cls=True` 根据后继分布在词之间共享统计量。模型最多划分 64 个粗类、256 个细类，预测时由细类向粗类回退。
- **文档前缀缓存**：`cache=True` 利用当前文档已读前缀的词频和局部搭配。缓存逐词更新，在文档边界重置，可与词类建模和留一评测同时使用。
- **预测与生成**：`ntp()` 返回下一词的完整概率分布，`gen()` 支持贪心解码和温度采样。`bits(..., token_wise=True)` 返回逐词负对数概率，单位为比特。
- **替换微扰**：`delta_bits()` 和 `delta_bpb()` 分别计算候选规则引起的总比特数和 BPB 增量，负值表示节省。支持批量估计、`exact=True` 重拟合复核及 `replace()` 语料改写。详见[替换微扰](docs/perturbation.md)。
- **单文件存储**：`save()` 将索引、训练语料和已拟合的扩展写入 `.agm` 文件。`AnyGram.load()` 通过只读内存映射加载模型。

## 算法原理

基座采用插值型 Modified Kneser–Ney 的计数方式。有限阶顶层使用原始频次，回退层使用不同左邻数。模型按阶数、行总数和后继计数共享 `7 × 4 × 3 = 84` 个折扣参数。八阶及以上共享折扣，各阶保留独立的匹配统计。

基座的训练目标为全语料的无穷阶文档级留一损失与二次正则项之和。大语料可先按内容指纹选择整组文档估计初值，再用全语料优化。前缀缓存的 16 个参数和词类建模的 24 个参数在基座拟合后分别按需学习。

索引利用后缀树与后缀自动机的对偶关系，按出现次数区分显式状态、位置对和单次出现的位置。查询时将连续的回退层合并为一次仿射变换。详见[算法原理](docs/algorithm.md)和[代码实现](docs/implementation.md)。

## 性能摘要

### 训练与存储

测试环境为 Linux x86-64、16 线程。`300M` 与 `900M` 指分词前的语料字节规模。`fit()` 仅计基座训练时间，两个扩展分别列出额外拟合时间。峰值为基座拟合结束时的进程历史峰值常驻内存，包含输入。

| 训练集 | token 数 | `fit()` | 峰值 | 前缀缓存耗时 | 词类建模耗时 | 基座 / 完整文件 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `300M` 词级 | 54.17M | 2.47 s | 1.17 GiB | 1.78 s | 5.94 s | 520.4 / 585.6 MiB |
| `byte100M` 字节级 | 100.00M | 8.77 s | 1.87 GiB | 7.89 s | 9.00 s | 812.6 / 812.8 MiB |
| `900M` 词级 | 162.62M | 9.51 s | 2.88 GiB | 6.91 s | 18.26 s | 1.53 / 1.66 GiB |

### 预测精度与微扰性能

`300M` 词级模型的词表大小为 97,541。在 10,000 篇留出文档上，基座的六阶 BPB 为 1.7859，无穷阶 BPB 为 1.7813。启用词类建模和前缀缓存后，无穷阶 BPB 降至 **1.3227**。

![300M 词级模型：四种配置在九个查询阶数下的留出集 BPB](docs/assets/bpb_order_curves.svg)

| 预测设置 | 留出集 BPB-inf ↓ | 相对基座降幅 | 训练集 94,993 条拆分规则的快速评估耗时 |
| :--- | ---: | ---: | ---: |
| 基座 | 1.7813 | — | 7.34 s |
| `cls=True` | 1.6625 | 6.67% | 13.86 s |
| `cache=True` | 1.3901 | 21.96% | 14.23 s |
| `cache=True, cls=True` | **1.3227** | **25.74%** | 20.87 s |

在 `byte100M` 字节级留出集上，单独启用词类建模使 BPB 从 1.8438 降至 1.8431。分域结果、实验条件和其他引擎的同语料对比见[性能基准](docs/benchmarks.md)及[引擎对比](docs/distinction.md)。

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
