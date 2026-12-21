[首页](../README.md) · **指南** · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · [对比](distinction.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](guide_en.md)

# 使用指南与 API 速查

第一次使用？从[训练与打分](#2-训练与打分)开始。已有模型可以直接看[保存与加载](#3-模型保存与加载)。

### 安装

**any-gram 0.2.0** 需要 Python 3.10 或更高版本。pip 会安装 NumPy；从源码构建时还需要 C++17 编译器。

```bash
python -m pip install --upgrade any-gram==0.2.0
```

从 0.1.x 升级时，将 `order` 从构造函数移到查询方法。已有 `.agm` 文件请先按[迁移说明](#3-模型保存与加载)转换。下文的 Python 示例按顺序运行。

## 1. 核心类 `AnyGram`

```python
from any_gram import AnyGram

lm = AnyGram(m_prior=1e5, eps=1e-4, n_threads=32, verbose=False)
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `m_prior` | `1e5` | 经验贝叶斯先验强度：控制各阶 Chen & Goodman 折扣向全语料共享先验 $`\bar{D}`$ 收缩的力度。 |
| `eps` | `1e-4` | 底层 1 阶分布对未登录 token 的加性平滑系数。 |
| `n_threads` | `32` | 构建和查询使用的工作线程数。删词收益按线程归约，浮点尾数可能随累加顺序略有不同。 |
| `verbose` | `False` | 训练时向标准错误输出各构建阶段的完成耗时。 |

### 方法与属性速查

| 接口 | 用途 |
| :--- | :--- |
| `fit()` | 训练并返回模型本身。`compact=False` 直接构建平铺视图。 |
| `score()` | 总比特数与 token 总数。 |
| `scores()` | 每篇文档一个数组，逐词记录 $`-\log_2 P`$。 |
| `ppl()` | 每个 token 的困惑度。 |
| `bpb()` | 原文每字节的平均比特数。 |
| `score_delete_words()` | 估计拆分各候选词对总损失的影响。 |
| `next_probs()` | 给定前缀的下一词概率分布。 |
| `generate()` | 只返回新生成的 token ID。 |
| `save()` / `load()` | 保存模型或从 `.agm` 文件加载。 |
| `free()` | 释放内存和文件映射，也可以使用 `with`。 |
| `vocab_size` / `global_discount` | 词表大小与全局先验折扣。 |

<details>
<summary>查看完整方法签名与默认值</summary>

```text
fit(docs, vocab_size=None, compact=True)
score(docs, order='inf', loo=-1.0, cache=False, cls=False)
scores(docs, order='inf', loo=-1.0, cache=False, cls=False)
ppl(docs, order='inf', loo=-1.0, cache=False, cls=False)
bpb(docs, byte_lens, order='inf', loo=-1.0, cache=False, cls=False)
score_delete_words(docs, splits, order='inf', loo=1.0, cache=False, cls=False)
next_probs(prefix=(), order='inf', cache=False, cls=False)
generate(prefix=(), max_tokens=64, order='inf', temperature=1.0,
         eos_token=None, seed=None, cache=False, cls=False)
save(path)
AnyGram.load(path, n_threads=32, unpack=False)
free()
```

</details>

## 2. 训练与打分

下面的例子用字节作为 token。换成自己的分词器时，`vocab_size` 要覆盖训练集与测试集中的所有 ID；省略时默认为训练集最大 ID 加一。

```python
from any_gram import AnyGram

train_docs = [list(b'abcabc'), list(b'abdc')]
test_docs = [list(b'abcab'), list(b'abd')]
train_byte_lens = [len(doc) for doc in train_docs]
test_byte_lens = [len(doc) for doc in test_docs]
lm = AnyGram().fit(train_docs, vocab_size=256)

for n in (1, 2, 3, 6, 'inf'):
    bpb = lm.bpb(test_docs, test_byte_lens, order=n)
    ppl = lm.ppl(test_docs, order=n)
    print(f'n={n}: BPB={bpb:.4f}, PPL={ppl:.2f}')

bits, n_tokens = lm.score(test_docs)
token_bits = lm.scores(test_docs)
```

`order` 是查询参数。正整数表示有限阶，`'inf'`（默认）、`math.inf` 和 `None` 表示无穷阶。迁移旧调用时，将 `AnyGram(order=6).fit(docs).score(test)` 改写为 `AnyGram().fit(docs).score(test, order=6)`。构造函数的参数均按名称传递。

`score()` 返回总比特数 $`\mathcal{L}`$（`bits`）和 token 总数 $`N_{\mathrm{eval}}`$（`n_tokens`）。两项指标的区别在于用什么作分母：

- **BPB** 为 $`\mathcal{L} / N_{\mathrm{bytes}}`$，其中 `sum(test_byte_lens)` 是测试原文的 UTF-8 总字节数。比较不同分词器时，应使用同一批原文。
- **PPL** 为 $`2^{\mathcal{L} / N_{\mathrm{eval}}}`$。它依赖分词方式，适合在固定分词器下比较模型。

### 下一词预测与生成

```python
prefix = list(b'ab')
probs = lm.next_probs(prefix)
gen = lm.generate(prefix, max_tokens=32, temperature=0.8, seed=42)
```

`next_probs()` 返回长度为 `vocab_size` 的 `float64` 数组，概率之和为 1。

`generate()` 的参数与特性：
- `prefix`：上下文 token 序列，可为空 `()`（从文档首词分布 $`P_{\mathrm{emp}}`$ 起采样）；返回值仅包含新生成的 token ID 列表（若遇到 `eos_token` 则包含该 token 并提前停止）。
- `temperature=1.0` 按模型分布采样，`temperature=0.0` 选择概率最大的词，其他正数按 $`P^{1/T}`$ 缩放后归一化。传入整数 `seed` 可复现采样。自定义 `top_k` 或 `top_p` 时可直接调用 `next_probs()`。
- `next_probs()` 和 `generate()` 都能在同一模型上切换 `order`、`cls` 与 `cache`。

### 留一法（LOO）与防污染打分

`score()`、`scores()`、`bpb()` 与 `ppl()` 均接受可选参数 `loo`，无需重训、也不增加任何 `.agm` 存盘开销：

```python
train_bpb = lm.bpb(train_docs, train_byte_lens, loo=1)
eval_bpb = lm.bpb(test_docs, test_byte_lens, loo=0.5)
```

| `loo` 取值 | 适用场景 | 行为说明 |
| :--- | :--- | :--- |
| 负数（默认 `-1.0`） | 独立留出集 | 使用完整训练统计。 |
| `1` | 训练集交叉验证、原文去重 | 整篇精确匹配或唯一片段覆盖率达到 100% 时扣除一篇。 |
| $`0 \lt \tau \lt 1`$（如 `0.5`） | 含近重复文本的测试集 | 最高覆盖率达到阈值 $`\tau`$ 时扣除对应文档。 |
| `0` | 检查较小的重合片段 | 最高覆盖率大于零就扣除对应文档。 |

开启留一后，模型先找整篇精确匹配，再用训练语料中只出现一次的片段计算覆盖率。覆盖率按这些片段在待测文档中覆盖的位置取并集。每次最多扣除一篇，即使训练集中有多份副本。

扣除文档时，模型更新频次、续接计数和回退权重，保留全语料估计的折扣。开启词类时还固定类别划分和已选行，扣除随文档消失的票。详见[算法原理 §5](algorithm.md#5-文档级留一法与防污染打分)。

例如，一段摘录可能只占训练文档的一小部分，但摘录中的每个位置都能由这篇文档的唯一片段覆盖，此时覆盖率仍为 100%。需要独立测试集时，应在划分语料时先去重。参见[悟道测试切片的核对过程](benchmarks.md#词类与缓存)。

### 词类学习（`cls`）

`fit()` 根据每个词后面接过哪些词，自动学出最多 64 个词类。打分时，`cls=True` 让同类词在回退时共享后继统计。分组和各阶筛选出的统计量随模型保存。文首和一阶查询没有可用的左邻，因此开关 `cls` 得到的分数相同。

用同一个模型依次比较四种设置。每一对结果只改变 `cls`，便于区分词类与缓存的贡献：

```python
for cache in (False, True):
    for cls in (False, True):
        bpb = lm.bpb(test_docs, test_byte_lens, order='inf', cache=cache, cls=cls)
        print(f'{cache=}, {cls=}: {bpb:.4f} BPB')
```

在本节的字节样例中，0.2.0 关闭缓存时得到 0.9383 BPB，开启后为 1.0562。两种设置下，切换词类都得到相同的分数。小样本可能缺少同类词共享后继的证据，短前缀也可能让缓存偏向错误的词。参见[词类学习与回退](algorithm.md#8-词类学习cls)、[900 MB 实测](benchmarks.md#词类学习与文档缓存)及[10 GB 实测](benchmarks.md#词类与缓存)。

### 在线文档缓存（`cache`）

一篇文章初次提到的人名，或一段程序新定义的变量，往往很快就会再次出现。`cache=True` 让模型在预测下一个词时参考这篇文档里已经出现过的词和短语。**先预测，再更新；换篇即清空。**

```python
base = lm.bpb(test_docs, test_byte_lens)
adapted = lm.bpb(test_docs, test_byte_lens, cache=True)
held_out = lm.bpb(train_docs, train_byte_lens, loo=1, cache=True)

prefix = list(b'abcab')
probs = lm.next_probs(prefix, cache=True)
gen = lm.generate(prefix, max_tokens=32, seed=42, cache=True)
```

- **打分**：`score()`、`scores()`、`bpb()` 和 `ppl()` 默认关闭缓存。比较两组结果时，保持文档边界和 `cache` 设置一致。
- **生成**：每次调用都从 `prefix` 开始。`generate()` 会把刚生成的词加入本次缓存，不保留到下次调用。
- **留一**：`loo` 从训练统计中扣除匹配文档，缓存仍可使用正在打分的文档前文。两者都不改动模型文件。

缓存需要额外的打分时间。详见[缓存原理](algorithm.md#7-在线文档缓存cache)与[实测结果](benchmarks.md#在线文档缓存)。

### 删词微扰

如果把词表中的一个词拆成几个子词，总损失会怎样变化？`score_delete_words()` 可同时估计多个候选词的影响。下面分别把 `c` 拆为 `ab`、把 `d` 拆为 `abc`，仅用于演示 ID 的写法。

```python
splits = [(99, (97, 98)), (100, (97, 98, 99))]
left, right, counts = lm.score_delete_words(train_docs, splits, cache=True)
delete_loss = -(left + right)
```

`splits` 也可以是每行包含三个 ID 的二维数组。损失越小，越值得拆分。该方法默认 `loo=1.0`。`cls=True` 时按固定分组估计基底变化，保留高阶词模型的桥接近似。

每个候选独立估计。`left`、`right` 是整份语料的收益（bit），`counts` 是源词出现次数。手算示例与重训对照见[删词微扰](perturbation.md)。

### 大规模语料零拷贝输入

`docs` 除了接受嵌套列表或二维 NumPy 数组，还接受 `(flat, lens)`。`flat` 是连续的一维 `uint32` 或 `int32` 数组，`lens` 是每篇文档的 token 数（`uint32`），不要与原文字节数混淆。

下面的函数需要已加载的 BytePiece 分词器 `tok`。`compact=False` 可跳过紧凑编码，适合反复打分，之后仍可保存。

```python
def encode_flat(tok, texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=32)
    return ids, (offsets[1:] - offsets[:-1]).astype('uint32')


def evaluate(tok, train_texts, test_texts):
    docs = encode_flat(tok, train_texts)
    sizes = [len(text.encode('utf-8')) for text in test_texts]
    with AnyGram().fit(docs, vocab_size=tok.vocab_size, compact=False) as model:
        return model.bpb(encode_flat(tok, test_texts), sizes)
```

## 3. 模型保存与加载

```python
lm.save('model.agm')
with AnyGram.load('model.agm') as restored:
    assert restored.score(test_docs) == lm.score(test_docs)
```

`AnyGram.load()` 只读取完整的 `ANYGRAM2` 文件，其中包含词索引、类别统计和查询目录。默认以 `mmap` 映射模型，按连续区间校验类别数据。`n_threads` 控制加载校验和 `unpack=True` 时的并行度。

**迁移旧文件。** 在仓库根目录运行[转换工具](../tools/convert_v1.py)，指定一个尚不存在的输出文件：

```bash
python tools/convert_v1.py old.agm new.agm
```

工具从 `ANYGRAM1` 恢复 token 流、文档边界、词表大小、`m_prior` 和 `eps`，调用一次完整的 `fit()` 生成新模型。请按重新训练的规模预留时间和内存。要复现旧有限阶模型的分数，在查询时显式传入原阶数，如 `lm.score(docs, order=6)`。旧版一阶专用文件只有词频，需要用原语料重新训练。

**选择加载方式。** `AnyGram.load(path)` 保留紧凑布局，由操作系统按需调入页面，适合内存有限或多个进程共享模型文件的场景。`AnyGram.load(path, unpack=True)` 在加载时展开词索引，适合内存充足、需要反复打分的场景。两者使用同一套概率和词类统计。

### 内存占用与大规模语料

先用目标分词器估算 token 数，再按相近语料和词表选择参考行。下表为 **0.2.0** 实测，单位均为十进制 GB，已包含词类学习及[类别索引](implementation.md#36-词类与续接列classindex)。峰值 RSS 指拟合和保存阶段的进程峰值，包含输入数组。

| 训练集 | 词表 | 训练 token 数 | 峰值 RSS | 模型体积 |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB 中英代码 | 50,000 | 19,592,818 | 0.81 | 0.25 |
| 300 MB 中英代码 | 50,000 | 59,438,271 | 2.32 | 0.77 |
| 900 MB 中英代码 | 100,000 | 166,655,405 | 5.80 | 2.89 |
| 9.92 GB 中英代码 | 49,895 | 2,064,022,931 | 81.44 | 28.35 |
| 30 GB 悟道 | 20,000 | 6,935,053,091 | 267.38 | 110.78 |

例如，9.92 GB 混合语料每个训练 token 对应约 39.5 字节峰值内存，30 GB 悟道约为 38.6 字节。词表、语料的重复程度和索引位宽都会影响这一比例。详见[构建与保存耗时](benchmarks.md#2-构建与打分)。

训练大语料时可用 `numpy.memmap` 读取 `(flat, lens)`，避免将每个 token 包装成 Python 对象。设置 `AnyGram(verbose=True)` 可观察构建进度。

## 4. 注意事项

- **文档边界与 EOS**：每篇文档独立建模（句首视为 `<s>`，上文不跨文档），打分不计句尾 `</s>`。若希望建模自然停机 EOS（用于完整 $`\mathcal{V}^\ast`$ 分布或生成停机），只需由分词器/数据层将 `<eos>` 作为词表内普通 token 追加到每篇文档末尾，采样时传入 `eos_token=eos_id` 即可。
- **Token ID 范围**：必须为非负整数且 `< vocab_size`（支持最大词表 $`V \lt 2^{23}`$，约 838 万）；建议传入连续编号的词表 ID。使用 `(flat, lens)` 零拷贝接口时须满足 `lens.sum() == len(flat)`。
- **线程安全**：单个模型句柄**不是线程安全的**——有限阶查询会按需重建该句柄的顶层回退权重缓存，请勿在多线程中并发调用同一对象（尤其在不同 `order` 下）。多进程评测建议每个进程独立 `load()`（默认 `mmap` 模式下物理页由操作系统自动共享），单进程多阶评测建议按同一 `order` 批量打分。
