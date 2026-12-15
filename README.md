[中文|[English](https://github.com/bojone/any-gram/blob/main/README_en.md)]

# any-gram

any-gram 是一个统一的**任意阶 Modified Kneser-Ney（MKN）语言模型**库：用**同一个数学定义、同一个索引**支持 $`1 \le n \le \infty`$ 的任意阶 $`n`$-gram 建模，借助后缀自动机–后缀树对偶定理在 $`O(N)`$ 线性空间内全核并行构建重复状态后缀自动机，纯 C++17 核心，运行时仅依赖 `numpy`。

> **当前定位**：`any-gram` 目前采用单机全内存并行构建，定位为面向**数十 GB 至数百 GB 级语料**的快速实验与评测工具（如分词器全阶 BPB 评测、无界统计语言模型研究等），暂时还不算面向 TB 级外存或分布式部署的工业级库；未来如有必要，可基于现有 `lcp == 0` 桶天然解耦的结构向外存分片构建等工业级方向拓展。

**最新动态（`0.1.2`，相对上一版 `0.1.1`）**：① 新增**内存直建平铺视图**（`fit(..., compact=False)`）与**任意 $`k \ge 2`$ 段替换的文档级 LOO 删除微扰引擎**（`score_delete_words(docs, splits, order=None, loo=1.0)`），单遍扫描即可零重训评估删词对任意阶 NLL 的一阶影响（300 MB 吞吐达 **96～108 MB/s** @ 32T、**161～166 MB/s** @ 64T）；② **分字段独立位宽 + 5 字节 `U40` 四档平滑升宽**，彻底消除 32→64 位内存陡跳，10 GB 纯构建降至 **1.4 min / 76.2 GB（37.0 B/token）**、30 GB 悟道降至 **5.3 min / 267.3 GB（38.5 B/token，直省 123 GB 内存且提速 1.43×）**；③ **LOO 与防污染引擎全面重构**（Kahn 拓扑聚合 + `FlatMap` + 无界防污染单遍融合），300 MB 干净测试集 `loo=1` 吞吐跃升至 **580 MB/s（2.46×，追平关闭 LOO）**，训练集 `loo=1` 达 **218 MB/s（32T）/ 407 MB/s（64T）**，零 `.agm` 格式变更（详见[更新日志](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG.md)）。

## 文档

- [与主流实现的区别](https://github.com/bojone/any-gram/blob/main/docs/distinction.md)（[English](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md)）：设计初衷（为何不是重复造轮子），以及与 KenLM、官方 infini-gram 在精度、训练、推理速度、体积与易用性上的同场对比。
- [使用指南与 API 速查](https://github.com/bojone/any-gram/blob/main/docs/guide.md)（[English](https://github.com/bojone/any-gram/blob/main/docs/guide_en.md)）：参数说明、零拷贝大规模语料训练、多阶查询、留一法与模型存取。
- [算法数学原理](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md)（[English](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md)）：收缩 MKN 的统一极限、后缀树对偶精确 $`c^\ast`$、并行虚树 Weiner 链接、非最长后缀引理、望远镜跳跃、零重训留一法与删除微扰。
- [代码实现解析](https://github.com/bojone/any-gram/blob/main/docs/implementation.md)（[English](https://github.com/bojone/any-gram/blob/main/docs/implementation_en.md)）：`_core.cpp` 的数据结构、构建、流式打分与 `mmap` 加载流程。
- [性能数据与可复现基准](https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md)（[English](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md)）：`any-gram` 在开源语料上的构建开销、吞吐与不同分词器的全阶 BPB 评测。
- [更新日志](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG.md)（[English](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md)）：自 `0.1.0` 起的版本变更记录。
- [测试套件](https://github.com/bojone/any-gram/blob/main/tests/README.md)（[English](https://github.com/bojone/any-gram/blob/main/tests/README_en.md)）：独立暴力参考逐位对拍、收敛性验证与 Sanitizer 检查。

## 核心特性

- **任意阶严格统一**：有限阶 $`n`$ 与 $`n \to \infty`$ 共用同一个收缩 MKN（Shrinkage-MKN）定义——各阶 Chen & Goodman 折扣按有效样本量向全语料共享先验平滑收缩，并以先验为上界（后缀最小值），无固定阶数分桶；消除了高阶 Good-Turing 退化与驼峰（$`D_1 \to 1`$）。当 $`n-1`$ 超过最长匹配上文长度时，$`n`$ 阶模型输出与 $`\infty`$ 阶模型**严格收敛到同一数值**。
- **一次训练，任意阶评测**：全局先验、逐阶回退折扣与重复状态后缀自动机只依赖语料，与 $`n`$ 无关。只需训练一次 `AnyGram(order='inf')`，即可通过 `score(docs, order=n)` 直接评测任意有限阶，结果与单独训练 $`n`$ 阶模型**逐位一致**。
- **单模型零重训文档级留一法（LOO）与防污染打分**：在不修改 `.agm` 索引与存盘格式（0 字节额外存储）的前提下，`score / scores / bpb / ppl` 原生支持统一数值参数 `loo`（默认 `-1.0`，负数关闭，`[0, 1]` 为重叠率阈值）：`loo=1` 仅当文档 100% 匹配训练文档时精确动态扣减其频次、$`c^\ast`$ 与回退权重（训练集上固定折扣下与“删 1 篇重训 $`D`$ 次”逐 token 误差 $`< 10^{-12}`$，无 100% 匹配的干净测试文档上自动退化为不扣减）；传入 $`\tau \in [0, 1]`$（如 `0.5`）按唯一匹配区间并集覆盖率自动识别并扣减高重合训练文档（`loo=0` 总是扣减最相近的训练文档）。
- **精确无界平滑概率**：原生 infini-gram 在去重留出集上有 56%～59% 的零概率，无法单独计算困惑度；`any-gram` 在所有阶数上直接输出严格归一的正概率分布，原生支持 `ppl` 与 `bpb`。
- **全核并行极速构建、流式打分与无损紧凑存储**：通过反转后缀数组 + 并行后缀树 + 直爬虚树 Weiner 链接直接构造重复状态子自动机，900 MB 语料训练加保存仅需 **7.2 秒 / 6.69 GB 内存**（比 KenLM-6 快 82×～117×，比仅建后缀数组的官方 infini-gram 快 29×）；结合“非最长后缀引理”与望远镜级数整段跳跃，32 线程打分吞吐达**数百 MB/s**；单文件 `.agm` 采用免解压无损紧凑布局（仅 12～17 B/token，接近信息论熵下界的 1.4×），支持 `mmap` 零拷贝毫秒级冷启动，内存充裕时可用 `AnyGram.load(..., unpack=True)` 展开平铺数组获得最高吞吐；仅依赖 C++17 编译器与 `numpy`。

## 算法原理

标准插值 MKN 只在顶层使用原始频次，低阶全部使用左扩展种类数 $`c^\ast`$，因此 $`n \to \infty`$ 的计数极限天然确定；唯一的障碍是高阶 Good-Turing 折扣会因单例泛滥而退化为 $`1`$。`any-gram` 提出 **Shrinkage-MKN**：按各阶有效样本量将 Chen & Goodman 折扣向全语料共享先验 $`\bar{D}`$ 做经验贝叶斯收缩并以先验为上界，使任意有限阶与无穷阶严格统一。工程上借助**后缀自动机–后缀树对偶定理**，从反转流的并行后缀数组与后缀树直接读出全部重复状态及其精确 $`c^\ast`$，再以并行虚树 Weiner 链接生成正向出边，并利用非最长后缀引理与望远镜级数将整段回退压缩为 $`O(1)`$ 跳跃。详见[算法数学原理](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md)与[与主流实现的区别](https://github.com/bojone/any-gram/blob/main/docs/distinction.md)。

## 安装

```bash
pip install any-gram
```

或从 GitHub 源码安装：

```bash
pip install git+https://github.com/bojone/any-gram.git
```

也可不安装直接源码导入（首次导入时自动调用 `g++`/`clang++` 编译 `any_gram/_core.cpp`）。

## 快速上手

```python
from any_gram import AnyGram

train_docs = [[1, 2, 3, 1, 2], [2, 3, 4, 5], [1, 2, 3, 4]]
test_docs = [[1, 2, 3, 4], [2, 4, 1]]

# 训练一次无界模型（默认 order='inf'；token ID 为 [0, vocab_size) 内的非负整数，词表上限 V < 2^23）
lm = AnyGram(order='inf', n_threads=32).fit(train_docs, vocab_size=6)

# 在同一个模型上评测任意阶
print('BPB (6-gram):', lm.bpb(test_docs, byte_lens=[16, 12], order=6))
print('BPB (inf-gram):', lm.bpb(test_docs, byte_lens=[16, 12]))
print('PPL (3-gram):', lm.ppl(test_docs, order=3))
token_bits = lm.scores(test_docs)  # 逐 token 比特数，求和等于 score() 的总比特数

# 单模型零重训留一法（默认 loo=-1 关闭；[0, 1] 为重叠率阈值：1 仅扣 100% 匹配，0.5 拦截近重复，0 总是扣最相近文档）
print('Train LOO BPB-inf:', lm.bpb(train_docs, byte_lens=[20, 16, 16], loo=1))
print('Test anti-contamination BPB-inf:', lm.bpb(test_docs, byte_lens=[16, 12], loo=0.5))

# 下一词概率分布与自回归随机采样（支持空 prefix、任意阶与温度缩放）
probs = lm.next_probs(prefix=[1, 2])
sampled = lm.generate(prefix=[1, 2], max_tokens=16, temperature=0.8, seed=42)

# 保存与加载
lm.save('model.agm')
lm2 = AnyGram.load('model.agm')
```

与 `bytepiece` 配合（零拷贝训练与评测）：

```python
from bytepiece import Tokenizer
from any_gram import AnyGram

def encode_flat(tok, texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=32)
    return ids, (offsets[1:] - offsets[:-1]).astype('uint32')

tok = Tokenizer('bytepiece.bpk')
lm = AnyGram(order='inf').fit(encode_flat(tok, train_texts), vocab_size=tok.vocab_size)
byte_lens = [len(t.encode('utf-8')) for t in eval_texts]
print('BPB-inf:', lm.bpb(encode_flat(tok, eval_texts), byte_lens))
```

## 性能摘要

开源混合语料同机实测（中文维基 + 英文维基 + GitHub 代码 1:1:1 混合，独立子进程统计训练耗时与内核峰值内存；训练统一为 48 线程，打分吞吐列为 32 线程；96 MB 组为 BytePiece 16k 词表，900 MB 组为 BytePiece 100k 词表；详细口径见[基准文档](https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md)）：

| 规模 | 引擎与阶数 | 训练 + 转二进制耗时 ↓ | 峰值内存 ↓ | 模型体积 ↓ | 混合 BPB ↓ | 代码 BPB ↓ | 32 线程吞吐 ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96M | KenLM-3（probing / trie-q8） | 20.9 s / 28.1 s | 2.24 GB | 283 / 47 MB | 1.9483 / 1.9489 | 1.9060 / 1.9070 | 302.9 / 215.1 MB/s |
| 96M | KenLM-6（probing / trie-q8） | 84.9 s / 127.0 s | 2.06 GB | 1612 / 298 MB | 1.8503 | 1.7767 / 1.7770 | 141.3 / 123.2 MB/s |
| 96M | **any-gram（$`n=6`$ / $`n=\infty`$，一次训练）** | **1.4 s** | **1.08 GB** | 320 MB | 1.8523 / **1.8443** | 1.7783 / **1.7588** | **281.9 / 284.9 MB/s** |
| 96M | 官方 infini-gram（仅后缀数组索引） | 16.2 s | 1.01 GB | 303 MB | $`+\infty`$ （无平滑） | — | — |
| 900M | KenLM-6（probing / trie-q8） | 596.2 s / 846.4 s | 11.69 / 8.60 GB | 11689 / 2362 MB | 1.7237 / 1.7244 | 1.3368 / 1.3372 | 41.1 / 60.5 MB/s |
| 900M | **any-gram（$`n=6`$ / $`n=\infty`$，一次训练）** | **7.2 s** | **6.69 GB** | 2815 MB | 1.7238 / **1.7110** | 1.3355 / **1.2995** | **303.5 / 272.9 MB/s** |
| 900M | 官方 infini-gram（仅后缀数组索引） | 212.9 s | 6.68 GB | 2003 MB | $`+\infty`$ （无平滑） | — | — |

- **精度**：`any-gram` 的 6 阶 BPB 与 KenLM-6 差距仅 0.01%～0.11%（两者在折扣收缩与句首处理上不同）；而在**同一个模型**上，$`n=\infty`$ 在全部 6 组对比中都比 KenLM-6 更低（混合 BPB 低 **0.25%～1.31%**，代码 BPB 低 **0.8%～4.4%**）。
- **效率与体积**：一次训练即可支持 $`1 \le n \le \infty`$ 全阶数查询；`ANYGRAM1` 无损重复状态紧凑格式仅 **12～17 B/token**（96M/900M 体积接近甚至媲美 8-bit 有损量化的 KenLM-6 trie），支持 `mmap` 零拷贝毫秒级冷加载，内存充裕时用 `unpack=True` 进一步提升吞吐。完整对照见下方链接。
- **全阶评测**：更长上下文通常降低 BPB，但不保证任意语料上逐阶单调；900M 下 BytePiece 8k 词表的 BPB-inf 达 **`1.6262`**（代码 **`1.2200`**）。
- **大规模语料支持**：分字段 32 位 / 5 字节 `U40` 四档平滑升宽（0 GB～5 TB 全程仅 37～42 B/token，零 64 位内存陡跳）；**10 GB** 中英代码混合语料（20.6 亿 tokens，BytePiece 50k，64 线程，Tier 0）仅需 **1.4 分钟构建 / 76.2 GB 内存**，`ANYGRAM1` 模型 **28.4 GB**（13.8 B/token），BPB-6 / BPB-inf 为 **`1.1820` / `1.1535`**；**30 GB** 悟道中文（69.4 亿 tokens，BytePiece 20k，64 线程，Tier 2）仅需 **5.3 分钟构建 / 267.3 GB 内存（38.5 B/token）**，模型 **109.8 GB**（15.8 B/token），BPB-6 / BPB-inf 为 **`1.3247` / `1.2786`**。与主流实现的完整对比及选型建议见 [与主流实现的区别](https://github.com/bojone/any-gram/blob/main/docs/distinction.md)，自身完整性能数据与复现脚本见 [性能数据与可复现基准](https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md)。

## 引用

```
@misc{anygram2026,
  title={any-gram: Any-order Modified Kneser-Ney Language Models up to Infinity},
  author={Jianlin Su},
  year={2026},
  howpublished={\url{https://github.com/bojone/any-gram}},
}
```

## License

[Apache License 2.0](https://github.com/bojone/any-gram/blob/main/LICENSE)
