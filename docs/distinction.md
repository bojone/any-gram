[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · **对比** · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](distinction_en.md)

# 引擎对比与选型

本页按任务比较 infini-gram、KenLM 和 any-gram 对语料统计的使用方式。第 2、3 节用一个训练中未见的三元组说明计数、回退和篇内适应的区别。第 4 节在六组中英代码混合语料上比较 KenLM 和 any-gram 的留出预测代价与模型体积。

[1. 选型](#1-按任务选引擎) · [2. 计数](#2-同一段上文的三种计数) · [3. 复算](#3-逐词核对预测代价) · [4. 同语料实测](#4-同语料实测) · [实测数据 CSV](assets/engine_comparison.csv)

## 1. 按任务选引擎

| 任务 | 建议起点 | 需要考虑的取舍 |
| :--- | :--- | :--- |
| 查原文片段的频次、位置和来源文档 | [infini-gram](https://infini-gram.io/) 的后缀数组索引 | 保留匹配位置，可按最长匹配后缀估计经验分布。用它单独计算对数损失时，要检查零概率。 |
| 在解码器中复用固定阶模型，给大量候选扩展打分 | [KenLM](https://github.com/kpu/kenlm) 的增量打分接口 | 训练时指定最高阶。可将同一 ARPA 模型转为 `probing` 哈希表或压缩 `trie`，按内存预算和实测延迟选布局。 |
| 比较多个查询阶数、篇内适应或分词方案 | [any-gram](guide.md) 的 `bpb()`、`train_bpb()` 和 `delta_bits()` | 每种分词方案拟合一次；同一索引支持任意阶查询、文档级留一和可选的前缀缓存。可先筛选替换规则，再重训验证候选词表。 |

## 2. 同一段上文的三种计数

训练集有五篇文档：`ABX`、`ABX`、`ABX`、`CBY`、`DBY`。每个字母是一个 token，重复文档分别计数，匹配不跨篇。测试文档是 `ABYABY`。预测第 3 和第 6 个 token 时，最后两个 token 都是 `AB`。

下表列出折扣和插值前的计数。原始频次统计出现次数；续接计数统计不同左邻数，文首算一种左邻。篇内前缀只包含预测时已经读到的 token。

| 统计来源 | 上文 | X | Y | 计数依据 |
| :--- | :---: | ---: | ---: | :--- |
| 训练集原始频次 | `AB` | 3 | 0 | 三篇 `ABX`，没有 `ABY`。 |
| 训练集原始频次 | `B` | 3 | 2 | `BX` 出现三次，`BY` 出现两次。 |
| 训练集不同左邻数 | `B` | 1 | 2 | `BX` 左侧只有 `A`；`BY` 左侧有 `C` 和 `D`。 |
| 训练集不同左邻数 | `AB` | 1 | 0 | 三个 `ABX` 都从文首开始，共用一种左邻。 |
| 篇内前缀 `AB` | `AB` | 0 | 0 | 还没读到第一个 `Y`。 |
| 篇内前缀 `ABYAB` | `AB` | 0 | 1 | 第一个 `ABY` 已经完整出现。 |

**精确匹配。** `AB` 是两处都能在训练集中找到后继的最长匹配后缀。按 infini-gram 的未平滑相对频率估计，`Y` 的条件概率是 `0/3`。检索时这正好回答了 `ABY` 是否出现过。计算对数损失时，这一个零概率就会使总损失发散；可另与平滑分布插值。

**固定三阶。** 用 KenLM 的 `lmplz` 训练三阶 Modified Kneser–Ney 模型，或查询 any-gram 的 `order=3` 基座时，顶层 `AB` 使用原始频次，回退到 `B` 时使用不同左邻数。即使 `ABY` 没有出现过，`BY` 仍提供正概率。两种引擎的折扣估计和文首处理有差异，最终概率可以不同。

**切换阶数。** 在同一 any-gram 索引上改为 `order=2`，`B` 成了顶层，计数从 `(1, 2)` 变为 `(3, 2)`。改为 `order='inf'`，`AB` 也用不同左邻数，计数从 `(3, 0)` 变为 `(1, 0)`。因此，比较阶数时还要看哪些行采用了原始频次，详见[算法原理](algorithm.md)。

**启用缓存。** 三阶基座在两处看到的都是 `AB`。设 `cache=True` 后，模型还使用篇内词频和已读前缀中的后缀匹配。第二处可利用第一次出现的 `ABY`。若把 `ABYABY` 拆成两篇 `ABY`，两篇都会从空缓存开始。有限阶时，缓存至多匹配 `order - 1` 个 token；无穷阶时使用篇内所有已有后继的匹配后缀。一阶只使用篇内词频。

## 3. 逐词核对预测代价

### 3.1 any-gram：比较两次预测和文档边界

以下示例以 ASCII 字节值为 ID，在同一空目录中依次执行。`bits(..., token_wise=True)` 返回各篇的逐词比特数。代码同时为 KenLM 准备输入：一行一篇，空格只分隔十进制 ID。

```python
from pathlib import Path
from math import isclose
from any_gram import AnyGram

train = [b'ABX'] * 3 + [b'CBY', b'DBY']
rows = [' '.join(map(str, d)) for d in train]
Path('train.txt').write_text('\n'.join(rows) + '\n', encoding='ascii')

doc = list(b'ABYABY')
with AnyGram().fit([list(d) for d in train], vocab_size=256) as lm:
    for cache in (False, True):
        opts = dict(order=3, cache=cache, token_wise=True)
        costs, = lm.bits([doc], **opts)
        first, second = lm.bits([doc[:3], doc[3:]], **opts)
        assert isclose(costs[2], first[2]) and isclose(first[2], second[2])
        if not cache:
            assert isclose(costs[2], costs[5])
        print('cache:', cache, 'Y bits:', costs[2], costs[5], 'BPB:', costs.sum() / len(doc))
    print(lm.bpb([doc], len(doc), order=[2, 3, 'inf']))
```

两个 `Y` 的下标分别为 `2` 和 `5`。三阶基座在两处都使用 `AB`，代价均为 `3.649678` 比特。开启缓存时，第一次预测 `Y` 的代价为 `3.655768` 比特；第二次能利用前缀中的 `ABY`，代价降至 `1.069636` 比特。整篇的 BPB 从 `2.319747` 降至 `1.869367`。最后一行依次输出二阶、三阶和无穷阶基座的 BPB。

### 3.2 KenLM：从 ARPA 文件还原回退概率

用 [KenLM 0.3.0](https://pypi.org/project/kenlm/0.3.0/) 的 `lmplz` 训练未剪枝的三阶模型。小语料中有些计数档样本不足，`--discount_fallback` 允许使用回退折扣。

```bash
lmplz -o 3 -S 128M -T ./ --discount_fallback --text train.txt --arpa model.arpa
```

`A`、`B`、`Y` 的 ID 为 `65`、`66`、`89`。ARPA 中查不到三元组 `65 66 89`，所以将 `65 66` 的回退权重乘以 `66 89` 的条件概率。文件按以 10 为底的对数存储，两项相加即可：

```python
from math import log10
from pathlib import Path

rows = [line.split('\t') for line in Path('model.arpa').read_text().splitlines()]
entries = {r[1]: r for r in rows if len(r) >= 2}
assert '65 66 89' not in entries
logp = float(entries['65 66'][2]) + float(entries['66 89'][0])
print(f'P(Y | AB) = {10**logp:.6f}, bits = {-logp / log10(2):.6f}')
```

本例两项分别为 `-0.30103` 和 `-0.40939963`，得到 `P(Y | AB) = 0.194792`，每个 `Y` 的代价为 `2.359996` 比特。可与上节三阶基座的 `Y bits` 对照。

## 4. 同语料实测

在六组混合留出集上，any-gram 六阶基座的 BPB 比 KenLM-6 `probing` 低 **0.13% 至 0.42%**。同一份 any-gram 模型从六阶切到无穷阶，基座 BPB 再降 0.19% 至 1.37%；在无穷阶下启用文档前缀缓存，BPB 进一步下降 21.61% 至 27.72%。

### 4.1 留出集 BPB

每行固定训练集、留出集、词表和文档边界，横向比较五种设置的 BPB。前两列分数来自 KenLM-6，后三列来自 any-gram 0.2.0。`k` 表示千个词项，`∞` 表示 `order='inf'`。末列为启用缓存后相对同一行无穷阶基座的降幅，使用舍入前的值计算。

| 训练集 · 词表 | probing | trie-q8 | 六阶基座 | ∞ 基座 | ∞ + 缓存 | 缓存降幅 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.7165 | 1.7083 | 1.3319 | 22.03% |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.6556 | 1.6329 | 1.2799 | 21.61% |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.8998 | 1.8934 | 1.3685 | 27.72% |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.8496 | 1.8371 | 1.3279 | 27.72% |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9256 | 1.9221 | 1.4517 | 24.47% |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.8478 | 1.8406 | 1.3929 | 24.32% |

三个训练规模各有独立的留出集。比较词表时应固定训练规模；比较引擎时还应固定词表。分域结果可能与混合结果的排序不同。例如 `300 MB · 50k` 的中文六阶 BPB 为 KenLM `probing` 2.3010、any-gram 基座 2.3035。

### 4.2 分域代价与文件大小

![900 MB · 100k：KenLM 两种六阶布局与 any-gram 六阶、无穷阶及开启缓存时的中文、英文、代码 BPB 和单文件大小](assets/engine_comparison.svg)

- **分域表现。** 在 `900 MB · 100k` 模型上，开启缓存使无穷阶的代码 BPB 从 1.2938 降至 0.7515，降幅为 41.92%。中文和英文的降幅分别为 17.23% 和 12.97%。
- **词表影响体积。** `900 MB · 100k` 的 any-gram 模型文件为 1.684 GB，小于 KenLM `trie-q8` 的 2.362 GB。改用 16k 词表，训练词流从 1.67 亿增长到 2.39 亿个 token，模型文件为 2.397 GB，超过 `trie-q8` 的 2.148 GB。这里 1 GB 为十亿字节。
- **存盘与查询。** `save(path)` 保存训练语料、后缀索引和全部 408 个门控。六阶基座、无穷阶基座和无穷阶加前缀缓存共用同一份文件。篇内统计随文档重置。

### 4.3 数据与复算

语料来自[中英文维基百科](https://huggingface.co/datasets/wikimedia/wikipedia)和 [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean)，三域字节数大致相等。每档跳过各域预留的前 8 MB，取完整训练文档，再顺序取约等量的留出文档并去重。BytePiece 0.9.3 从左到右编码后，六组训练集与各自留出集的整篇 token 序列重合数均为 0。

**与[性能基准](benchmarks.md)的区别。** 本页 CSV 的 `train_bytes` 按训练文档原始文本的 UTF-8 字节数求和；基准页先做 NFC 规范化。96 MB 档两者均为 96,151,981 B；300 MB 和 900 MB 档的原始文本分别比规范化后多 3 B 和 39 B。本页每档另取留出集，基准页三档共用一份留出集和一个分词器。

- **KenLM 0.3.0**：将十进制 ID 按篇写成一行，用 `lmplz -o 6 --discount_fallback` 训练，同一 ARPA 分别导出 `probing` 和量化 `trie`（`-q 8 -b 8 -a 64`）。每篇从 `<s>` 开始，按 `BaseFullScore` 的以 10 为底的对数概率换算为比特。
- **any-gram 0.2.0**：每行拟合一次，用 `bits(..., loo=-1)` 从空前缀开始打分。仅末个分数列设置 `cache=True`。
- **计分范围**：两边都只累计原文 token 的代价，篇末不额外预测 `</s>`。各组有 12 至 54 个留出位置使用了训练中未见的 ID（`unseen_positions`）。KenLM 将这些 ID 映射到 `<unk>`，any-gram 按声明词表中的 ID 分别平滑。

[逐域数据 CSV](assets/engine_comparison.csv) 共 30 行。`layout` 区分 KenLM 的文件布局或 any-gram 的查询模式，`file_bytes` 是实测文件大小。同一训练集和词表下，any-gram 的三行共用同一份[模型文件](implementation.md#5-模型文件格式)。`*_bits` 是各域总预测比特数，`*_bytes` 是分词前 UTF-8 字节数。在项目根目录执行以下代码可复算混合 BPB：

```python
import csv
from math import isclose

with open('docs/assets/engine_comparison.csv', encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        domains = ('zh', 'en', 'code')
        bits = sum(float(r[d + '_bits']) for d in domains)
        size = sum(int(r[d + '_bytes']) for d in domains)
        assert size == int(r['eval_bytes'])
        assert isclose(bits / size, float(r['bpb']), rel_tol=1e-12)
        print(r['scale_mb'], r['vocab_size'], r['layout'], r['order'], f'{bits / size:.4f}')
```

[any-gram 性能基准](benchmarks.md) · [KenLM 查询结构](https://aclanthology.org/W11-2123/) · [infini-gram 的匹配与插值](https://arxiv.org/abs/2401.17377)
