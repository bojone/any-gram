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

**any-gram** 是一个支持任意阶查询的统计语言模型库。输入按文档分组的 token ID，调用一次 `fit()`，即可在同一份索引上比较一阶、有限高阶和无穷阶模型的预测代价。库中还提供文档级留一评测、文档前缀缓存、下一词预测和自回归生成。

研究分词方案时，可以用 `delta_bits()` 批量估计拆分、合并和调整词界带来的比特数变化，再用 `replace()` 改写训练语料。参见[序列替换示例](docs/guide.md#4-序列替换与语料编辑)。

## 快速上手

系统要求：Linux 或 macOS、Python 3.8+、NumPy 1.20+，以及支持 C++17 的 `g++` 或 `clang++`。首次创建或加载模型时编译原生内核。后续调用按平台和源码指纹复用动态库。

从 PyPI 安装或升级：

```bash
pip install -U any-gram
```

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

`byte_lens` 统计分词前的字节数。示例中测试集共 6 字节，因此 `inf` 行的 `base` 列表示总预测代价除以 6。使用其他分词器时也按原文字节数归一化，便于在同一份文本上比较不同词表。详见[使用指南](docs/guide.md)。

## 核心特性

- **任意阶查询**：`order=n` 时，基座最多使用最近的 `n-1` 个 token 作为上文；默认的 `order='inf'` 使用全部可匹配的后缀。`bits()` 和 `bpb()` 支持一次指定多个阶数。
- **文档级留一评测**：`bits()` 默认用完整训练集（`loo=-1`）。`train_bits()` 和 `delta_bits()` 默认逐篇扣除当前文档的一份副本（`loo=1`）。对外部文档，`loo` 取 `[0, 1]` 内的阈值时，按整篇匹配或唯一片段覆盖率选择至多一篇训练文档扣除。见[匹配规则](docs/guide.md#22-文档级留一评测)。
- **文档前缀缓存**：`cache=True` 使用本篇已读部分的词频；二阶及以上还利用篇内匹配的后缀及其后继。模型先预测再更新，换篇时清空缓存。
- **预测与生成**：`ntp()` 返回下一词的完整概率分布，`gen()` 支持贪心解码和温度采样。`bits(..., token_wise=True)` 返回逐词负对数概率，单位为比特。
- **序列替换**：`delta_bits()` 和 `delta_bpb()` 分别返回每条规则引起的总比特数和 BPB 变化。负值表示节省。各条规则独立评估，建议用 `exact=True` 复核候选。见[替换微扰](docs/perturbation.md)。
- **单文件存储**：`save(path)` 将训练语料、索引和全部 408 个校准后的门控写入 `.agm` 文件。`AnyGram.load()` 通过只读内存映射加载，同一模型可直接用于基座和前缀缓存查询。

## 算法原理

**分层门控模型**采用插值型 Modified Kneser–Ney 的计数方式。预测时先计算基座分布，启用缓存后再按篇内统计调整概率。

- **基座折扣（84 个）**：有限阶顶层使用原始频次，回退层使用不同左邻数。折扣按阶数、行总数和后继计数分为 `7 × 4 × 3` 档。八阶及以上的各层共享折扣，各自保留独立的计数。
- **文档前缀缓存（324 个）**：313 个门控用于高阶查询，结合篇内词频和后缀匹配结果；另有 11 个门控用于一阶查询，根据篇内词频调整预测。

**单遍驻点校准**以带居中 Beta 先验（$`\kappa=2`$）的文档级留一对数似然为目标。索引建成后，`fit()` 在一次语料扫描中收集两组统计量。两个目标都启用前缀缓存：无穷阶目标联合校准基座和高阶缓存的 397 个门控，一阶目标独立校准其余 11 个。两组都从先验众数出发，按驻点方程做一次投影不动点更新，更新后通常仍有驻点残差。

**门控初值**通过跨语料元学习确定，优化目标是单步校准后的留出预测代价。408 个初值以 16 位整数存入源码。公开数据分片、训练配方和逐项核验方法见[复现内置初值](tools/README.md#复现内置初值)，新增门控时可按[重新搜索初值](tools/README.md#重新搜索初值)更新参数表。

后缀索引把结束位置集合相同的子串合并为一个状态。除根以外，出现一次或两次的状态用一个或两个位置表示，出现至少三次的状态才存为显式节点。查询时，多层连续回退可合并为一次仿射变换。详见[算法原理](docs/algorithm.md)与[代码实现](docs/implementation.md)。

## 性能摘要

下表使用同一份 BytePiece 词表（29,814 个 ID）和 24 MB 留出集。`fit()` 在 16 个线程上完成索引构建与校准。两列 BPB 来自同一模型，均以 `order='inf', loo=-1` 打分。模型体积为 `.agm` 文件的实测长度，按十进制 MB 计。

| 训练规模 | 训练 token 数 | `fit()` | 模型文件 | 基座 BPB | 启用前缀缓存 BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 31,118,957 | 1.732 s | 312.92 MB | 1.848738 | 1.378904 |
| 300 MB | 95,054,347 | 5.513 s | 940.49 MB | 1.664553 | 1.276641 |
| 900 MB | 289,712,857 | 18.505 s | 2,892.13 MB | 1.473325 | 1.165945 |

[基准与测量方法](docs/benchmarks.md) · [10 GB 与 30 GB 压力测试](docs/benchmarks.md#22-大规模语料与索引位宽) · [引擎对比](docs/distinction.md)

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
