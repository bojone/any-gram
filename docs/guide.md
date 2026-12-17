[首页](../README.md) · [与主流区别](distinction.md) · **使用指南** · [算法原理](algorithm.md) · [代码实现](implementation.md) · [性能基准](benchmarks.md) · [更新日志](CHANGELOG.md) &nbsp;|&nbsp; **中文** / [English](guide_en.md)

# 使用指南与 API 速查

## 1. 核心类 `AnyGram`

```python
AnyGram(order='inf', m_prior=1e5, eps=1e-4, n_threads=32, verbose=False)
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `order` | `'inf'` | 模型阶数 $`n \ge 1`$；`'inf'`（默认，亦兼容 `math.inf` 或 `None`）表示无界模型（$`n \to \infty`$）。训练 `'inf'` 模型后可在任意有限阶 $`n`$ 上直接打分。 |
| `m_prior` | `1e5` | 经验贝叶斯先验强度：控制各阶 Chen & Goodman 折扣向全语料共享先验 $`\bar{D}`$ 收缩的力度。 |
| `eps` | `1e-4` | 底层 1 阶分布对未登录 token 的加性平滑系数。 |
| `n_threads` | `32` | 构建与打分的 C++ 工作线程数（结果与线程数严格无关）。 |
| `verbose` | `False` | 训练时向标准错误输出各构建阶段的完成耗时。 |

### 方法与属性速查

| 接口 | 说明 |
| :--- | :--- |
| `fit(docs, vocab_size=None, compact=True)` | 在语料上训练模型并返回 `self`。`docs` 支持嵌套列表、二维 NumPy 数组或零拷贝 `(flat, lens)`（`flat` 支持连续 `uint32` 或 `int32`，`lens` 为 `uint32`）；`compact=False` 跳过紧凑编码直建内存平铺视图（可随时再 `save()`）。 |
| `score(docs, order=None, loo=-1.0, cache=-1.0)` | 返回 `(total_bits, total_tokens)`，即 $`-\sum \log_2 P(w_i \mid w_{ \lt i })`$ 与总 token 数；`order=None` 沿用训练阶，`loo < 0` 关闭，`[0, 1]` 为留一重叠率阈值；`cache < 0` 关闭，`[0, 1]` 为全前文几何缓存衰减率 $`\beta`$。 |
| `scores(docs, order=None, loo=-1.0, cache=-1.0)` | 返回 `list[np.ndarray]`，每篇文档一个 `float64` 逐 token 比特数（$`-\log_2 P`$）数组，求和严格等于 `score()` 的总比特数。 |
| `ppl(docs, order=None, loo=-1.0, cache=-1.0)` | 返回逐 token 困惑度 $`2^{\text{total\_bits} / \text{total\_tokens}}`$。 |
| `bpb(docs, byte_lens, order=None, loo=-1.0, cache=-1.0)` | 返回每字节比特数 $`\text{total\_bits} / \sum \text{byte\_lens}`$。 |
| `score_delete_words(docs, splits, order=None, loo=1.0, cache=-1.0)` | 一阶微扰评估将每个候选词 $`w`$ 全局替换为 $`(a_0, \dots, a_{k-1})`$（$`k \ge 2`$）的 $`n`$ 阶 NLL 变化，`loo` 与 `cache` 口径与 `score()` 统一（负数关闭，`[0, 1]` 开启），返回 `(left_gain, right_gain, counts)`（删除损失为 `-(left_gain + right_gain)`）。 |
| `next_probs(prefix=(), order=None, cache=-1.0)` | 返回给定 `prefix`（可为空）的精确下一词分布 `float64[V]`（归一化，浮点求和与 `1` 的误差约 $`10^{-16}`$）；支持 `cache` 衰减率 $`\beta \in [0, 1]`$。 |
| `generate(prefix=(), max_tokens=64, order=None, temperature=1.0, eos_token=None, seed=None, cache=-1.0)` | 自回归采样最多 `max_tokens` 个新 token ID（`temperature=0` 为贪心；支持 `cache`）。 |
| `save(path)` / `AnyGram.load(path, n_threads=32, unpack=False)` | 保存或零拷贝 `mmap` 加载 `.agm`（`ANYGRAM1`）；`unpack=True` 展开为内存平铺视图以获得更高打分吞吐。 |
| `free()` / `with AnyGram.load(...) as lm:` | 显式释放底层 C++ 内存与 `mmap` 句柄（也支持上下文管理器自动释放）。 |
| `order` / `vocab_size` / `global_discount` | 只读属性：训练阶数（`'inf'` 或整数）、词表大小、全局先验折扣三元组 $`(\bar{D}_1, \bar{D}_2, \bar{D}_3)`$。 |

## 2. 训练与打分

```python
from any_gram import AnyGram

train_docs = [[10, 25, 300, 10, 25], [25, 300, 4000]]
test_docs = [[10, 25, 300, 4000], [10, 9999]]

# vocab_size 须覆盖训练与测试中的最大 token ID；不传时默认取训练集 max_id + 1
lm = AnyGram(order='inf', n_threads=32).fit(train_docs, vocab_size=10000)

# 一次训练，任意阶评测
for n in (2, 3, 6, 12, 'inf'):
    bpb = lm.bpb(test_docs, byte_lens=[24, 12], order=n)
    ppl = lm.ppl(test_docs, order=n)
    print(f'n={n}: BPB={bpb:.4f}, PPL={ppl:.2f}')

# 获取总比特数与逐 token 比特数（-log2 P）
bits, n_tokens = lm.score(test_docs, order=6)
token_bits = lm.scores(test_docs)  # list[np.ndarray]，每篇文档一个 float64 数组，求和等于总 bits

# 查询下一词精确概率分布 P(. | prefix)（返回 float64[V]，归一化，浮点求和误差约 1e-16）
probs = lm.next_probs(prefix=[10, 25], order='inf')

# 给定 prefix（可为空）自回归采样生成新 token
gen = lm.generate(prefix=[10, 25], max_tokens=32, order='inf',
                  temperature=0.8, eos_token=None, seed=42)
```

`generate()` 的参数与特性：
- `prefix`：上下文 token 序列，可为空 `()`（从文档首词分布 $`P_{\mathrm{emp}}`$ 起采样）；返回值仅包含新生成的 token ID 列表（若遇到 `eos_token` 则包含该 token 并提前停止）。
- `temperature=1.0` 为按模型原始分布精确采样，`temperature=0.0` 为确定性贪心解码，其他正数按 $`P^{1/T}`$ 缩放；传入整数 `seed` 保证跨平台确定复现；需要自定义 `top_k` / `top_p` 时可直接调用 `next_probs()`。
- 支持任意 `order`（在同一个 `'inf'` 模型上直接切换 `order=2 / 3 / 6 / 'inf'` 采样）。

### 留一法（LOO）与防污染打分

`score()`、`scores()`、`bpb()` 与 `ppl()` 均接受可选参数 `loo`，无需重训、也不增加任何 `.agm` 存盘开销（要求模型以 `order >= 2` 或 `'inf'` 训练）：

```python
# 1. 100% 匹配文档级留一（loo=1：固定全局折扣下精确扣减匹配的训练文档；干净测试集上自动不扣减）
train_loo_bpb = lm.bpb(train_docs, train_byte_lens, order='inf', loo=1)

# 2. 未知测试集防污染打分（0 <= loo <= 1：如 0.5 拦截近重复，0 总是扣减最相近训练文档）
eval_clean_bpb = lm.bpb(test_docs, test_byte_lens, order='inf', loo=0.5)
eval_closest_bpb = lm.bpb(test_docs, test_byte_lens, order='inf', loo=0)
```

| `loo` 取值 | 适用场景 | 行为说明 |
| :--- | :--- | :--- |
| 负数（默认 `-1.0`） | 标准留出集评测 | 原生流式打分，不开启留一扣减。 |
| `1` / `1.0` | 训练集交叉验证 / 精确原文去重 | 仅当文档 100% 匹配某篇训练文档（全篇精确命中 `SEP · d · SEP`，含训练集内重复副本；或 100% 唯一片段满覆盖）时动态精确扣减该训练文档的频次、$`c^\ast`$ 与回退权重；无 100% 匹配时自动不做扣减（干净测试集零误伤）。 |
| $`0 \lt \tau \lt 1`$（如 `0.5`） | 来源未知、可能混有近重复的测试集 | 计算待测文档 $`d`$ 与各训练文档 $`d'`$ 的**唯一匹配区间并集覆盖率** $`\mathrm{overlap}(d, d') \in [0, 1]`$；当最大覆盖率 $`\ge \tau`$ 时动态扣减最相近的训练文档 $`d^\ast`$，干净文档自动走标准打分。 |
| `0` / `0.0` | 最严防污染探针 | 只要存在任意唯一叶子命中（$`\mathrm{overlap} \gt 0`$），**总是**扣减最相近的那篇训练文档 $`d^\ast`$。 |

300 MB 开源语料（32 线程，内存平铺视图 `compact=False`）上，`loo=1` 在训练集上吞吐达 **218 MB/s**（全量 300 MB 留一仅 1.38 s；64 线程达 **407 MB/s**）、在干净测试集上达 **580 MB/s**（基本追平关闭 LOO，干净中文/英文 BPB 变动均为 `0.0000`）；`loo=0.5` 在干净测试集上达 **498 MB/s**，可将 90%～100% 近重复污染样本拉回正常留出水平（98% 重合从 `0.3631` 恢复至 `1.6229`），干净中文 / 英文变动仅 `+0.002`～`+0.005`。

两点边界说明：(1) 所有频次、$`c^\ast`$ 与回退权重均精确动态扣减，仅全局折扣 $`\hat{D}_k`$ 固定为全语料估计值（若连折扣一起重估，差异为单篇文档长度占比 $`O(L_d / N)`$）；(2) 防污染模式每次至多扣减重合度最高的一篇训练文档，且依赖全语料唯一匹配（`occ == 1`）定位重合片段，数学细节见[算法文档 §5](algorithm.md#5-单模型零重训文档级留一法loo与防污染打分)。

### 全前文几何衰减缓存（`cache`）

`score()`、`scores()`、`bpb()`、`ppl()`、`next_probs()`、`generate()` 与 `score_delete_words()` 均接受可选参数 `cache`（默认 `-1.0`，负数关闭，`[0, 1]` 开启并设置衰减率，与 `loo` 口径完全对称），无需额外训练、不修改 `.agm` 文件，可直接用于任何已有模型与任意阶数（$`1 \le n \le \infty`$），并与 `loo` 及删词微扰完全正交：

```python
# 推荐配置：全前文几何衰减 cache=0.995（衰减半衰期约 138 token，不截断前文长度）
eval_bpb = lm.bpb(test_docs, test_byte_lens, order='inf', cache=0.995)

# 与留一法、精确分布、自回归采样及删词微扰自由组合
loo_cache_bpb = lm.bpb(train_docs, train_byte_lens, order='inf', loo=1, cache=0.995)
probs = lm.next_probs(prefix=[10, 25, 300], order='inf', cache=0.995)
gen = lm.generate(prefix=[10, 25, 300], max_tokens=32, seed=42, cache=0.995)
lg, rg, cc = lm.score_delete_words(train_docs, [(300, (10, 25))], order='inf', loo=1, cache=0.995)
```

| `cache` 取值 | 行为说明 |
| :--- | :--- |
| 负数（默认 `-1.0`） | 关闭缓存，走原生打分 / 采样路径。 |
| `0` / `0.0` | 1 步近邻缓存（按 $`0^0 = 1`$ 约定，仅对紧邻前词 $`w_{t-1}`$ 赋予权重 $`1`$）。 |
| $`0 \lt \beta \lt 1`$（推荐 `0.995`） | 开启全前文指数衰减缓存，距当前词距离 $`g`$ 的前文权重为 $`\beta^{g-1}`$，以先验集中度 $`S_t / b(h)`$ 按 Dirichlet–Witten-Bell 后验预测自适应融合（无需校准超参，严格归一）。 |
| `1` / `1.0` | 全前文均匀缓存（等价于不衰减的文档内经验词频分布）。 |

900 MB 混合语料（50k 词表，24 MB 留出集 = 8 MB 中文 + 8 MB 英文 + 8 MB 代码，32 线程平铺视图）实测：`cache=0.995` 在全阶显著降熵且吞吐几乎无损——$`n = 1`$ 由 `2.7138` 降至 **`2.2649`**（`-0.4489` / `-16.5%`，2,011 MB/s），$`n = 6`$ 由 `1.5801` 降至 **`1.4459`**（`-0.1342` / `-8.5%`，298 MB/s），$`n = \infty`$ 由 `1.5627` 降至 **`1.4261`**（`-0.1366` / `-8.7%`，283 MB/s；其中中文 `-0.1263`、英文 `-0.0771`、代码 `-0.2063`），详见[算法文档 §7](algorithm.md#7-全前文几何衰减缓存cache)与[性能基准](benchmarks.md)。

### 大规模语料零拷贝输入

对于数百 MB～数十 GB 的语料，推荐预先拼接为连续一维 `uint32` 或 `int32` token 数组（如 BytePiece `encode_batch_flat` 的直接输出）与 `uint32` 文档长度数组（支持 `numpy.memmap` 映射磁盘文件），零拷贝传入：

```python
# BytePiece 示例：零拷贝编码后直接训练 any-gram
from bytepiece import Tokenizer
from any_gram import AnyGram

def encode_flat(tok, texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=32)
    return ids, (offsets[1:] - offsets[:-1]).astype('uint32')

tok = Tokenizer('bytepiece.bpk')
lm = AnyGram(order='inf', n_threads=32).fit(encode_flat(tok, train_texts),
                                           vocab_size=tok.vocab_size)
byte_lens = [len(t.encode('utf-8')) for t in eval_texts]
print('BPB-inf:', lm.bpb(encode_flat(tok, eval_texts), byte_lens))
```

```python
# 内存直建平铺视图（跳过紧凑编码，适合高频迭代；需要落盘时仍可直接 lm.save()）
lm = AnyGram(order='inf', n_threads=32).fit(train_docs, vocab_size=10000, compact=False)

# 任意 k >= 2 段替换的 LOO 删除微扰：支持 (w, u, v) 二维数组或 (w, (a_0, ..., a_{k-1})) 变长序列
splits = [(300, (10, 25)), (4000, (10, 25, 300))]
left_gain, right_gain, counts = lm.score_delete_words(train_docs, splits, order='inf', loo=1.0)
deletion_loss = -(left_gain + right_gain)  # 越小（或越负）越值得删除该 token
```

## 3. 模型保存与加载

```python
lm.save('model.agm')
with AnyGram.load('model.agm', n_threads=32) as lm2:
    assert lm2.order == lm.order and lm2.vocab_size == lm.vocab_size
lm3 = AnyGram.load('model.agm', n_threads=32, unpack=True)  # 内存充裕时展开为平铺数组，吞吐更高
```

`.agm` 为单一二进制文件（`ANYGRAM1`），采用无损重复状态紧凑布局（仅存 `occ >= 2` 重复子自动机 + 原始语料流 + 闭式还原回退权重，体积约为平铺存储的 15%～20%，仅 12～17 B/token，打分结果与平铺逐位一致）。默认 `load()` 采用 `mmap` 只读零拷贝映射紧凑数组，无需解压，GB 级模型冷加载仅需数毫秒，多进程加载同一文件可共享物理内存，模型大于物理内存时亦可运行；若内存充裕且需要反复打分，可传 `unpack=True` 在加载时并行展开为平铺数组以获得最高吞吐（900 MB 模型 32 线程 `order='inf'` 实测：`unpack=False` 中/英/代码为 151 / 132 / 145 MB/s，`unpack=True` 提升至 **299 / 255 / 323 MB/s**，约 **2.0～2.4 倍**）。若训练时指定 `order='inf'`，加载后依然支持 `score(docs, order=n)` 查询任意有限阶。

### 内存占用与大规模语料

无界模型（`order='inf'`）的索引与语料 token 数 $`N`$ 近似线性增长。构建引擎按语料规模自适应分档选择索引位宽，0 GB～5 TB 全程峰值内存平稳保持在 **37～42 B/token**；无损紧凑 `ANYGRAM1` 模型体积仅 **12.4～16.9 B/token**，单机可轻松支持数十～上百 GB 级语料：

| 语料规模 | Token 数 | 峰值内存 | 模型体积 | 耗时 |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB（中英代码混合，50k 词表） | 1,959 万 | 0.82 GB | 0.24 GB | 0.9 s |
| 300 MB（中英代码混合，50k 词表） | 5,944 万 | 2.43 GB | 0.75 GB | 2.5 s |
| 900 MB（中英代码混合，100k 词表） | 16,666 万 | 6.69 GB | 2.81 GB | 7.2 s |
| 10 GB（中英代码混合，50k 词表） | 20.6 亿 | 76.2 GB | 28.4 GB | 1.4 min（构建） |
| 30 GB（悟道中文，20k 词表） | 69.4 亿 | 267.3 GB | 109.8 GB | 5.3 min（构建） |

（96M～900M 是在 `ANYGRAM1`、48 线程下实测的训练加保存耗时；10 GB 与 30 GB 为 64 线程端到端实测纯构建耗时，另写盘耗时分别为 28.6 s 与 254.3 s，详见[基准文档](benchmarks.md)；内存统一为十进制 GB。）

大语料训练建议通过 `numpy.memmap` 传入零拷贝的 `(flat, lens)`（`flat` 为连续 `uint32` 或 `int32`，`lens` 为 `uint32`，避免 Python 列表占用额外内存），并开启 `AnyGram(..., verbose=True)` 查看各阶段进度；模型保存后通过 `AnyGram.load()` 以 `mmap` 零拷贝映射打分，物理内存不足模型体积时由操作系统页缓存按需调度。

## 4. 注意事项

- **文档边界与 EOS**：每篇文档独立建模（句首视为 `<s>`，上文不跨文档），打分不计句尾 `</s>`。若希望建模自然停机 EOS（用于完整 $`\mathcal{V}^\ast`$ 分布或生成停机），只需由分词器/数据层将 `<eos>` 作为词表内普通 token 追加到每篇文档末尾，采样时传入 `eos_token=eos_id` 即可。
- **Token ID 范围**：必须为非负整数且 `< vocab_size`（支持最大词表 $`V \lt 2^{23}`$，约 838 万）；建议传入连续编号的词表 ID。使用 `(flat, lens)` 零拷贝接口时须满足 `lens.sum() == len(flat)`。
- **线程安全**：单个模型句柄**不是线程安全的**——有限阶查询会按需重建该句柄的顶层回退权重缓存，请勿在多线程中并发调用同一对象（尤其在不同 `order` 下）。多进程评测建议每个进程独立 `load()`（默认 `mmap` 模式下物理页由操作系统自动共享），单进程多阶评测建议按同一 `order` 批量打分。
