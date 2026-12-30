[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · **对比** · [工具](../tools/README.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](distinction_en.md)

# 引擎对比与选型

训练集中，`AB` 后面只出现过 `X`。读到 `AB` 时，该给 `Y` 多大概率？读到 `ABYAB` 时，答案会变吗？第 2、3 节用五篇短文档逐项核对这两次预测。比较引擎时，先分清四个问题：

- **模型定义：怎样从匹配得到概率？** infini-gram 的未平滑估计取最长匹配后缀之后各个词的相对频率。插值型 Modified Kneser–Ney（MKN）还把较短上文的分布纳入预测。
- **计数：同一个串出现三次，记几次？** 原始频次记三次。续接计数看左邻有几种，若三次的左邻相同，就只记一次。文档前缀缓存另行统计本篇已读部分。
- **训练方法：从已见后继的计数中扣去多少？** KenLM 的 `lmplz` 按各阶的频数直方图估计折扣。any-gram 的 `fit()` 在预测每篇训练文档时，先从基座计数中扣除该篇（文档级留一），再汇总各篇的预测结果，做单遍驻点校准。各查询阶数共用校准后的基座折扣表和缓存门控表。
- **具体实现：测量的是哪种配置？** 第 4 节比较 KenLM 0.3.0 和 any-gram 0.2.0 的留出集预测代价与模型文件大小，分别考察文件布局、查询阶数和缓存。

[1. 选型](#1-按任务选引擎) · [2. 计数](#2-同一段上文的三种计数) · [3. 复算](#3-逐词核对预测代价) · [4. 同语料实测](#4-同语料实测) · [实测数据 CSV](assets/engine_comparison.csv)

## 1. 按任务选引擎

| 任务 | 建议起点 | 选型依据 |
| :--- | :--- | :--- |
| 查一段原文出现了多少次、出现在哪里 | [infini-gram](https://infini-gram.io/) 的后缀数组索引 | 从匹配位置追溯来源文档。若还要用未平滑的经验分布打分，需考虑未见后继的零概率。 |
| 在解码器中给同一前缀的多个候选后继打分 | [KenLM](https://github.com/kpu/kenlm) 的增量打分接口 | 训练时指定最高阶，查询时复用前缀状态。可将同一 ARPA 模型转为 `probing` 哈希表或压缩 `trie`，按内存预算和实测延迟选择布局。 |
| 比较查询阶数、篇内适应或分词方案 | [any-gram](guide.md) 的 `bpb()`、`train_bpb()` 和 `delta_bits()` | 每种分词方案拟合一次，在同一索引上切换阶数和文档前缀缓存，做留出集或文档级留一评测。也可先筛选替换规则，再重新拟合以验证候选词表。 |

## 2. 同一段上文的三种计数

**约定。** 训练文档为 `ABX`、`ABX`、`ABX`、`CBY`、`DBY`。每个字母是一个 token，重复文档分别计数，匹配不跨篇。测试文档 `ABYABY` 中，第 3 和第 6 个 token 都是 `Y`。两次预测的已读前缀分别是 `AB` 和 `ABYAB`，末尾两个 token 相同。

下表列出折扣和插值前的计数。读表时，先把列标题中的候选词接到上文右侧，再统计整个串。例如，上文为 `B`、候选词为 `Y` 时，续接计数看的是 `BY` 左侧出现过多少种词。所有文首共用一种左邻。篇内计数只包括预测前已经读完的串。

| 统计来源 | 上文 | X | Y | 计数依据 |
| :--- | :---: | ---: | ---: | :--- |
| 训练集原始频次 | `AB` | 3 | 0 | 三篇 `ABX`，没有 `ABY`。 |
| 训练集原始频次 | `B` | 3 | 2 | `BX` 出现三次，`BY` 出现两次。 |
| 训练集续接计数 | `B` | 1 | 2 | `BX` 左侧只有 `A`；`BY` 左侧有 `C` 和 `D`。 |
| 训练集续接计数 | `AB` | 1 | 0 | 三个 `ABX` 都从文首开始，共用一种左邻。 |
| 篇内前缀 `AB` | `AB` | 0 | 0 | 还没读到第一个 `Y`。 |
| 篇内前缀 `ABYAB` | `AB` | 0 | 1 | 第一个 `ABY` 已经完整出现。 |

**最长匹配：`ABY` 出现过吗？** 两处前缀在训练集中能找到后继的最长后缀都是 `AB`。三次匹配的后继全是 `X`，所以按 infini-gram 的未平滑估计，`Y` 的条件概率为 $`0/3=0`$。这准确反映了检索结果。若直接用这个估计打分，一个零概率就使总对数损失为无穷大。与平滑分布插值可以为未见后继保留概率。

**三阶插值：`Y` 的概率从哪里来？** 在 `lmplz` 训练的三阶 MKN 模型和 any-gram 的三阶基座中，`AB` 行都用原始频次 `(3, 0)`。唯一见过的后继是 `X`。把从它的计数中扣去的量 $`D(3)`$ 除以行总数 3，就得到分给短上文 `B` 的回退权重。记 `B` 这一层插值后的分布为 $`q_{\mathrm{B}}`$。`Y` 在 `AB` 行的计数为零，概率全部来自回退项：

$$
P(\mathrm{Y}\mid\mathrm{AB})=\gamma_{\mathrm{AB}}\thinspace q_{\mathrm{B}}(\mathrm{Y}),\qquad
\gamma_{\mathrm{AB}}=\frac{D(3)}{3}.
$$

`B` 行用续接计数 `(1, 2)`。`BY` 虽比 `BX` 少出现一次，却多一种左邻。`Y` 占这行续接计数的 $`2/3`$。对这一行施加折扣，再与一阶分布插值，才得到 $`q_{\mathrm{B}}(\mathrm{Y})`$。两种实现对这两行的计数相同，但折扣估计和文首处理有差异，最终概率可以不同。

**切换阶数：哪一行用原始频次？** any-gram 基座查询有限阶 $`n\ge 2`$ 时，最多取前文末尾的 $`n-1`$ 个 token。对非空上文，只有长度恰为 $`n-1`$ 的顶层才用原始频次。在同一索引上，三阶查询（`order=3`）回退到 `B` 时用 `(1, 2)`；单独查询二阶（`order=2`）时，`B` 成为顶层，改用 `(3, 2)`。

无穷阶（`order='inf'`）对所有非空上文都用续接计数，`AB` 行由三阶时的 `(3, 0)` 变为 `(1, 0)`。两处最长匹配都只有两个 token。查四阶时，长度为 3 的顶层已经没有匹配，`AB` 和 `B` 都用续接计数。因此从四阶起，基座对两个 `Y` 的预测都已达到[无穷阶极限](algorithm.md#13-无穷阶极限)。

**文档前缀缓存：第二次多了什么？** 设 `cache=True` 后，模型先用篇内词频调整基座预测，再利用前缀中已有后继的匹配后缀。第一次只读过 `A` 和 `B`。第二次已读完一个 `ABY`，所以 `B` 和 `AB` 都有过后继 `Y`。若拆成两篇 `ABY`，每篇从空缓存开始，两个 `Y` 的代价应当相同。

有限阶查询的缓存至多匹配 `order - 1` 个 token，一阶只用篇内词频。无穷阶查询使用篇内所有已有后继的匹配后缀。

## 3. 逐词核对预测代价

给真实词的概率为 $`p`$ 时，预测代价为 $`-\log_2 p`$ 比特。总预测比特数除以分词前的原文字节数，得到每字节比特数（BPB），越低越好。本例中每个 token 恰好占一字节，整篇 `ABYABY` 的分母为 6。

### 3.1 any-gram：比较两次预测和文档边界

请在同一空目录中依次执行第 3 节的代码。以下示例以 ASCII 字节值为 ID，同时为 KenLM 准备 `train.txt`：一行一篇，空格只分隔十进制 ID。

`bits(..., token_wise=True)` 按篇返回逐词代价。下标 `2` 和 `5` 对应两个 `Y`。第一条断言检查拆篇后两个 `Y` 的代价是否都与原文第一个 `Y` 相同。第二条断言检查关闭缓存时，原文中两个 `Y` 的代价是否相同。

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

整篇打分的结果如下，保留六位小数。最后一行 `print` 另列出二阶、三阶和无穷阶基座的 BPB。

| 三阶查询 | 第一个 `Y`（比特） | 第二个 `Y`（比特） | 整篇 BPB |
| :--- | ---: | ---: | ---: |
| 基座（`cache=False`） | `3.649678` | `3.649678` | `2.319747` |
| 基座 + 文档前缀缓存（`cache=True`） | `3.655768` | `1.069636` | `1.869367` |

开启缓存后，第一个 `Y` 的代价略有上升：前缀 `AB` 的篇内词频分布只给 `A` 和 `B` 分配概率。到第二个 `Y` 时，`B` 和 `AB` 在本篇已读部分都只接过 `Y`，两层后缀插值都会提高 `Y` 的概率。两次预测的代价一升一降，整篇 BPB 下降。

### 3.2 KenLM：从 ARPA 文件还原回退概率

用 [KenLM 0.3.0](https://pypi.org/project/kenlm/0.3.0/) 的 `lmplz` 在同一份 `train.txt` 上训练未剪枝的三阶模型。五篇短文档不足以估计所有计数档的折扣，`--discount_fallback` 允许在估计失败时采用预设折扣。

```bash
lmplz -o 3 -S 128M -T ./ --discount_fallback --text train.txt --arpa model.arpa
```

`A`、`B`、`Y` 的 ID 分别是 `65`、`66`、`89`。ARPA 中没有三元组 `65 66 89`。按第 2 节的公式，需要查两项：`65 66` 的回退权重 $`\gamma_{\mathrm{AB}}`$ 和 `66 89` 的条件概率 $`q_{\mathrm{B}}(\mathrm{Y})`$。文件存储的是以 10 为底的对数，两项相乘在对数域中就是相加：

```python
from math import log10
from pathlib import Path

rows = [line.split('\t') for line in Path('model.arpa').read_text().splitlines()]
entries = {r[1]: r for r in rows if len(r) >= 2}
assert '65 66 89' not in entries
logp = float(entries['65 66'][2]) + float(entries['66 89'][0])
print(f'P(Y | AB) = {10**logp:.6f}, bits = {-logp / log10(2):.6f}')
```

两个对数分别为 `-0.30103` 和 `-0.40939963`，得到 `P(Y | AB) = 0.194792`。每个 `Y` 的代价为 `2.359996` 比特，低于本例中 any-gram 三阶基座的 `3.649678` 比特。这里比较的是一个未见三元组。下一节把留出集的所有位置都计入总分。

## 4. 同语料实测

**比较范围。** 三档训练规模各用一份留出集。每档用两种词表编码同一批训练和留出文档，共六组配置。比较引擎时看同一行，固定分词结果和文档边界；比较词表时看同一规模的两行。跨规模时留出集也随之改变。要考察训练量的影响，见固定分词器和留出集的[主基准](benchmarks.md#11-训练集与留出集)。

**取样与去重。** 语料来自[中英文维基百科](https://huggingface.co/datasets/wikimedia/wikipedia)和 [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean)，三个领域的字节数大致相等。每档在各域跳过预留的前 8 MB，取完整文档作训练集，再顺序取字节数大致相等的一批文档作留出集，按整篇去重。用 BytePiece 0.9.3 从左到右编码后，六组训练集与各自留出集的整篇 token 序列重合数均为 0。

**留出集与初值学习。** 本页的「留出」指未参与本行语言模型的拟合。any-gram 的内置初值另有一次[离线学习和选表](../tools/README.md#复现内置初值)。将两边的整篇文本统一为 NFC 后按 UTF-8 字节逐篇比对，得到以下交集。同一规模的两种词表只计一次。

| 训练规模 | 留出文档 | 用于元训练 | 用于开发集选表 | 重合比例 |
| :--- | ---: | ---: | ---: | ---: |
| 96 MB | 67,783 | 0 | 0 | 0% |
| 300 MB | 147,121 | 29,628 | 15,274 | 30.52% |
| 900 MB | 338,385 | 0 | 0 | 0% |

300 MB 档有 **44,902 篇**文档参与过初值学习或选择，合计 93,914,366 个原文字节，占该档留出字节的 31.30%。该档的引擎差异可能包含数据复用的影响，本实验无法单独估计其大小。若要求评测文档也与初值学习任务隔离，可看 96 MB、900 MB 两档，或另用主基准的 24 MB 留出集。

**字节口径。** 本页 CSV 的 `train_bytes` 按原始训练文本的 UTF-8 字节数求和，主基准先做 NFC 规范化。96 MB 档两者均为 96,151,981 B；300 MB 和 900 MB 档的原始文本分别比规范化后多 3 B 和 39 B。

### 4.1 留出集 BPB

每行有五个 BPB 值。`k` 表示千个词项，`∞` 表示无穷阶（`order='inf'`）。

- **KenLM 0.3.0（前两个分数）。** 将十进制 ID 写成一行一篇的文本，用 `lmplz -o 6 --discount_fallback` 训练。从同一份 ARPA 导出 `probing` 和量化的 `trie-q8`（`-q 8 -b 8 -a 64`）。量化会改变概率和回退权重的精度，两列分数可略有差异。每篇从 `<s>` 开始，将 `BaseFullScore` 返回的以 10 为底的对数概率换算为比特。
- **any-gram 0.2.0（后三个分数）。** 每行拟合一次，用 `bits(..., loo=-1)` 保留全部训练计数，每篇从空前缀开始。依次测六阶基座、无穷阶基座和启用文档前缀缓存的无穷阶模型。三种查询共用校准结果，只有最后一种设置使用 `cache=True`。
- **计分范围。** 两边只累计原文 token 的代价，篇末不额外预测 `</s>`。每组有 12 至 54 个留出位置使用训练中未见的 ID（`unseen_positions`）。在这些位置，KenLM 将未见 ID 合并为 `<unk>` 打分；any-gram 对声明词表中的每个 ID 分别平滑，按实际 ID 打分。

在同一行中，记打分设置 $`S`$ 在领域 $`d`$ 的总预测比特数为 $`L_d(S)`$，该域分词前的 UTF-8 字节数为 $`B_d`$。混合 BPB 按字节数加权。从 $`S`$ 切换到 $`T`$ 的相对降幅用舍入前的值计算：

$$
\mathrm{BPB}(S)=\frac{\sum_d L_d(S)}{\sum_d B_d},\qquad
R(S\to T)=1-\frac{\mathrm{BPB}(T)}{\mathrm{BPB}(S)}.
$$

末列的参照是同一行的无穷阶基座，只切换缓存。

| 训练集 · 词表 | probing | trie-q8 | 六阶基座 | ∞ 基座 | ∞ + 缓存 | 缓存降幅 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.7165 | 1.7083 | 1.3319 | 22.03% |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.6556 | 1.6329 | 1.2799 | 21.61% |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.8998 | 1.8934 | 1.3685 | 27.72% |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.8496 | 1.8371 | 1.3279 | 27.72% |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9256 | 1.9221 | 1.4517 | 24.47% |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.8478 | 1.8406 | 1.3929 | 24.32% |

六行结果可以分三步读：

1. **同为六阶，比较引擎。** any-gram 六阶基座的混合 BPB 比 KenLM-6 `probing` 低 **0.13% 至 0.42%**。单个领域的排序可能不同。例如，在 `300 MB · 50k` 留出集的中文部分，KenLM `probing` 为 2.3010，any-gram 六阶基座为 2.3035。
2. **固定基座，切换阶数。** 在同一份 any-gram 模型上，从六阶切到无穷阶，混合 BPB 降低 0.19% 至 1.37%。
3. **固定无穷阶，切换缓存。** 在同一份模型上启用文档前缀缓存，混合 BPB 相对无穷阶基座降低 21.61% 至 27.72%。

### 4.2 分域代价与文件大小

下图取 `900 MB · 100k` 一行，把混合 BPB 拆成三个领域的 BPB。最右列是单个模型文件的大小，1 GB 为十亿字节。any-gram 的 `save(path)` 将训练语料、后缀索引和全部 408 个门控写入同一文件，三种查询共用这份文件。篇内统计在预测时建立，换篇即清空。

![900 MB · 100k：KenLM 两种六阶布局与 any-gram 六阶、无穷阶及开启缓存时的中文、英文、代码 BPB 和单文件大小](assets/engine_comparison.svg)

- **缓存与领域。** 图中最后两行只相差一个缓存开关。代码 BPB 从 1.2938 降至 0.7515，降幅为 41.92%；中文和英文的降幅分别为 17.23% 和 12.97%。
- **词表与体积。** 在 900 MB 档，使用 100k 词表时，any-gram 文件为 1.684 GB，小于 KenLM `trie-q8` 的 2.362 GB。换成 16k 词表后，同一批训练原文从 1.67 亿个 token 增至 2.39 亿个，any-gram 文件为 2.397 GB，大于 `trie-q8` 的 2.148 GB。

### 4.3 数据与复算

[逐域数据 CSV](assets/engine_comparison.csv) 的 30 行对应表中的六组配置，每组五行。`layout` 表示文件布局或查询模式，`order` 表示阶数，`file_bytes` 是实测文件大小。每组中 any-gram 的三行记录同一份[模型文件](implementation.md#5-模型文件格式)的大小。

领域前缀 `zh`、`en`、`code` 分别表示中文、英文和代码。每个领域的 `*_bits` 和 `*_bytes` 对应公式中的 $`L_d(S)`$ 和 $`B_d`$。在项目根目录执行以下代码，先核对分母 `eval_bytes`，再复算混合 BPB：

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
