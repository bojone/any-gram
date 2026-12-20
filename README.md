<div align="center">

<p>
  <img src="https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/banner.svg" alt="any-gram — Any-Order Modified Kneser-Ney Language Models up to Infinity" width="860"/>
</p>

<p align="center">
  <a href="https://pypi.org/project/any-gram/"><img src="https://img.shields.io/badge/PyPI-v0.1.3-6D28D9?style=flat-square&labelColor=334155" alt="PyPI v0.1.3"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.10+"/></a>
  <a href="https://github.com/bojone/any-gram/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/any-gram/blob/main/docs/guide.md">使用指南</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/algorithm.md">算法原理</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/perturbation.md">删词微扰</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/implementation.md">代码实现</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md">性能基准</a> &emsp; &emsp;
  <a href="https://github.com/bojone/any-gram/blob/main/docs/distinction.md">引擎对比</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG.md">更新日志</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/tests/README.md">测试套件</a> |
  <a href="https://github.com/bojone/any-gram/blob/main/README_en.md">English</a>
</p>

</div>

**any-gram** 是一个支持任意阶的 Modified Kneser–Ney（MKN）语言模型库。每种分词方案**只需训练一次**，就能用同一个模型比较不同上下文长度、词类学习和文档缓存对预测的影响。

## 快速上手

正式版可用 `pip install any-gram` 安装。本文介绍 `main` 分支的 **0.2.0 开发版**，包含 `cls` 和 `cache`。运行全部示例需要 Python 3.10+、Git 和 C++17 编译器：

```bash
python -m pip install --upgrade git+https://github.com/bojone/any-gram.git
```

输入是按文档分组的 token ID。下面直接用 UTF-8 字节作为 token，比较同一段文本在不同阶数下的每字节比特数（BPB，越低越好）。

```python
from any_gram import AnyGram

train = [list(b'abcab'), list(b'abd')]
test = [list(b'abcabc')]
sizes = [len(test[0])]
lm = AnyGram()
lm.fit(train, vocab_size=256)

for n in (1, 2, 6, 'inf'):
    bpb = lm.bpb(test, sizes, order=n)
    print(f'BPB-{n}: {bpb:.4f}')
```

使用分词器时，`byte_lens` 仍填原文的字节数。更多示例见[使用指南](https://github.com/bojone/any-gram/blob/main/docs/guide.md)，包括 BytePiece 零拷贝输入、文本生成和模型存取。

## 核心特性

- **任意阶查询**：`AnyGram().fit(docs)` 一次构建完整索引。查询时选择 `order=1`、`order=6` 等有限阶，或使用默认的 `order='inf'`。
- **词类学习**：训练时，模型根据后继词的相似性，自动将词分为最多 64 类。查询时设置 `cls=True`，同类词就能在回退时共享后继统计。
- **文档级留一法**：`loo=1` 在打分时扣除匹配的训练文档，避免模型靠记住原文获得过低的 BPB。也可降低阈值以识别近重复文档。
- **在线文档缓存**：`cache=True` 利用当前文档中已经出现的词和短语预测下一个词。每篇文档独立计数，可与留一法同时使用。
- **单文件存储**：`ANYGRAM2` 把词索引和类别统计保存在同一个 `.agm` 文件里。默认用 `mmap` 按需读取，也可用 `unpack=True` 换取更高打分吞吐。旧文件见[迁移指南](https://github.com/bojone/any-gram/blob/main/docs/guide.md#3-模型保存与加载)。

### 词类和缓存分别用什么信息？

训练时见过「北京 的 地铁」和「上海 的 地铁」，那么「深圳 的」后面可能接什么？如果三个地名同属一类，开启 `cls=True` 后，模型退到「的」时仍能借助另外两个城市的搭配来预测「地铁」。`cache=True` 则利用当前文档的前文，例如本文刚刚提过「深圳 的 地铁」。

```python
for cache in (False, True):
    for cls in (False, True):
        bpb = lm.bpb(test, sizes, cache=cache, cls=cls)
        print(f'{cache=}, {cls=}: {bpb:.4f} BPB')
```

字节小样例用来演示接口。下方的[四组实测](#词类学习与文档缓存)展示两种机制各自和合用时的效果。推导见[词类学习](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md#8-词类学习cls)与[在线文档缓存](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md#7-在线文档缓存cache)。

## 算法原理

长短语往往只出现一次。如果直接沿用逐阶估计的 Good-Turing 折扣，这些短语分到的概率可能趋近于零。**Shrinkage-MKN** 让各阶折扣向全语料估计的先验收缩，并以该先验为上界，使模型在上下文变长时仍能利用稀疏的匹配。

训练时，模型利用后缀树与后缀自动机的对偶关系，只为重复状态建立索引，所需空间随 token 数线性增长。打分时，连续多步回退可以合并为一次计算。详见[数学推导](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md)与[代码实现](https://github.com/bojone/any-gram/blob/main/docs/implementation.md)。

## 性能摘要

### 构建与打分

以下是 `ANYGRAM1` 词模型的历史基准。在 900 MB 中文、英文和代码混合语料上，使用 BytePiece 100k 词表，训练并保存模型用时 **7.2 秒**，峰值内存 **6.69 GB**。同一个索引打分，BPB 从 6 阶的 1.7238 降至无穷阶的 **1.7110**。

![900 MB 语料上各引擎的构建耗时、模型体积和打分吞吐](https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/engine_comparison.svg)

构建使用 48 线程，打分使用 32 线程。infini-gram 只构建检索索引，不直接提供平滑概率。不同引擎的内存与磁盘策略不同，详见[引擎对比](https://github.com/bojone/any-gram/blob/main/docs/distinction.md)。

### 词类学习与文档缓存

沿用 900 MB 训练集和 BytePiece 100k 词表，用新版 `AnyGram` 训练一次，在完整的 **900 MB 独立留出集**上比较四种设置。左侧是 BPB-inf（越低越好），右侧是相对纯词模型的降幅。

![混合 BPB-inf：纯词模型 1.7110，仅词类 1.6357，仅缓存 1.3519，两者合用 1.3106](https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/class_cache.svg)

仅使用词类，混合 BPB 下降 **4.4%**；仅使用缓存，下降 **21.0%**；两者合用，下降 **23.4%**。以已开启缓存的模型为基准，加入词类还能再降 **3.1%**。

[性能基准](https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md)列出了各阶 BPB、不同分词器的对比以及 10 GB 和 30 GB 语料上的内存与耗时。

## 引用

```bibtex
@misc{anygram2026,
  title={{any-gram}: Any-Order Modified Kneser-Ney Language Models up to Infinity},
  author={Jianlin Su},
  year={2026},
  howpublished={\url{https://github.com/bojone/any-gram}},
}
```

## License

[Apache License 2.0](https://github.com/bojone/any-gram/blob/main/LICENSE)
