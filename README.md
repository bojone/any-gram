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

**any-gram** 是支持任意阶查询的统计语言模型库。对分词语料调用一次 `fit()`，即可在同一份索引上评测从一阶到无穷阶的模型，用数值阈值 `loo` 控制文档级留一评测。研究分词方案时，可在同一批次中比较拆分、合并、调整边界和引入新词的收益。见[序列替换示例](docs/guide.md#4-序列替换与语料编辑)。

## 快速上手

运行环境：Linux 或 macOS，Python 3.8+，NumPy 1.20+。首次构造或加载模型时，程序会调用 C++17 编译器（`g++` 或 `clang++`）编译原生内核。后续调用按平台和源码指纹复用已缓存的动态库。

从 PyPI 安装或升级：

```bash
pip install -U any-gram
```

输入为按文档分组的 token ID 序列。以下示例以字节为 token，在同一测试集上计算各阶模型的每字节比特数（BPB，越低越好）。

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

`byte_lens` 指原文的字节数。使用分词器时，仍按分词前的原文计算。输入格式、BytePiece 集成及完整方法签名见[使用指南](docs/guide.md)。

## 核心特性

- **任意阶查询**：`order=n` 时，基座最多使用最近的 `n-1` 个 token 作为上文；默认的 `order='inf'` 使用全部可匹配的后缀。`bits()` 和 `bpb()` 支持一次指定多个阶数。
- **文档级留一与防污染评测**：外部打分默认 `loo=-1`，负数使用完整训练集。训练集打分和替换微扰默认 `loo=1`，逐篇扣除一份副本。对外部查询，`[0, 1]` 内的阈值至多扣除一篇训练文档；`1` 要求整篇匹配或完全覆盖，降低阈值可识别部分重叠。详见[使用指南](docs/guide.md#22-文档级留一评测)。
- **文档前缀缓存**：`cache=True` 在各阶查询中利用当前文档已读前缀的词频。高阶查询还利用篇内后缀匹配，有限阶 `n` 至多匹配 `n-1` 个 token，`'inf'` 使用所有匹配深度。缓存逐词更新，在文档边界重置，可配合留一评测使用。
- **预测与生成**：`ntp()` 返回下一词的完整概率分布，`gen()` 支持贪心解码和温度采样。`bits(..., token_wise=True)` 返回逐词负对数概率，单位为比特。
- **通用序列替换**：`delta_bits()` 和 `delta_bpb()` 在同一份训练语料上独立评估每条 `p → q` 规则，负值表示节省。扩词（Grow）和剪枝（Prune）都可先批量估计，再用 `exact=True` 逐条复核，用 `replace()` 执行选中的规则。详见[替换微扰](docs/perturbation.md)。
- **单文件存储**：`save(path)` 将训练语料、索引和全部 408 个校准后的门控写入 `.agm` 文件。`AnyGram.load()` 通过只读内存映射加载，同一模型可直接用于基座和前缀缓存查询。

## 算法原理

**分层门控模型**沿用插值型 Modified Kneser–Ney 的计数方式，用两组参数控制不同统计量对预测的贡献：

- **基座折扣（84 个）**：有限阶顶层使用原始频次，回退层使用不同左邻数。折扣按阶数、行总数和后继计数分为 `7 × 4 × 3` 档。八阶及以上共享折扣，仍分别统计各阶的匹配结果。
- **文档前缀缓存（324 个）**：313 个门控用于高阶查询，结合篇内词频和后缀匹配结果；另有 11 个门控用于一阶查询，根据篇内词频调整预测。

**单遍驻点校准**以带居中 Beta 先验（$`\kappa=2`$）的文档级留一对数似然为目标。`fit()` 构建后缀索引后，遍历一次训练语料，同时累积两个目标的统计量：无穷阶目标联合校准 84 个基座门控与 313 个高阶缓存门控，一阶目标独立校准其余 11 个。两组参数均从先验众数出发，按驻点方程做一次投影不动点更新。查询时通过 `order` 和 `cache` 选择阶数及是否使用缓存。

**门控初值**通过跨语料元学习确定，优化目标是单步校准后的留出预测代价。408 个初值以 16 位整数存入源码。公开数据分片、训练配方和逐项核验方法见[复现内置初值](tools/README.md#复现内置初值)，新增门控时可按[重新搜索初值](tools/README.md#重新搜索初值)更新参数表。

索引利用后缀树与后缀自动机的对偶关系，按出现次数区分显式状态、位置对和单次出现的位置，并通过紧凑定长边编码与分字段位宽控制内存占用；查询时将连续回退层合并为一次仿射变换。详见[算法原理](docs/algorithm.md)和[代码实现](docs/implementation.md)。

## 性能摘要

三组训练语料使用同一份 BytePiece 词表（29,814 个 token）和同一份 24 MB 留出集。`fit()` 用 16 个线程构建索引并校准全部 408 个门控。表中两列 BPB 来自同一模型在 `order='inf', loo=-1` 下的查询。文件大小按[存储布局](docs/implementation.md)核算，以十进制 MB 计。

| 训练规模 | 训练 token 数 | `fit()` | 模型文件 | 基座 BPB | 启用前缀缓存 BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 96 MB | 31,118,957 | 1.75 s | 312.92 MB | 1.84874 | 1.37890 |
| 300 MB | 95,054,347 | 5.98 s | 940.49 MB | 1.66455 | 1.27664 |
| 900 MB | 289,712,857 | 19.49 s | 2,892.13 MB | 1.47333 | 1.16594 |

[评测方法与基准](docs/benchmarks.md) · [引擎对比](docs/distinction.md)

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
