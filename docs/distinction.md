[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · **对比** · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](distinction_en.md)

# 引擎对比与选型

给定一篇文章，怎样查出一句话出现过几次？怎样估计下一个词的概率？怎样比较两个分词器？这三个问题都要用到语料计数，但所需的输出和评测方法各不相同。

[1. 选工具](#1-从任务选择工具) · [2. 实验设置](#2-怎样做成对比较) · [3. 分数与体积](#3-预测代价与文件大小) · [4. 速度与加载](#4-打分吞吐与加载时间) · [5. 复算与示例](#5-从原始计时到一个可运行的例子) · [数据表](assets/engine_comparison.csv)

## 1. 从任务选择工具

| 需要的结果 | 可以从哪里开始？ | 怎样判断是否合适？ |
| :--- | :--- | :--- |
| 某段原文出现的次数和位置 | [infini-gram](https://infini-gram.io/) | 看匹配是否精确、能否定位到文档、索引能够容纳多大的语料。 |
| 固定阶的语言模型分数，例如解码时对许多候选打分 | [KenLM](https://github.com/kpu/kenlm) | 给定阶数后，比较哈希表 `probing` 的查询速度与量化前缀树 `trie-q8` 的文件大小。 |
| 比较分词方案、查询阶数、文档前缀缓存或词类建模 | [any-gram](guide.md) | 在同一批原文上比较每字节比特数（BPB）。一个分词方案拟合一次基座，各阶共用；扩展按需拟合。词表调整前可先用 `delta_bits()` 筛选候选。 |

### 一个例子：最长匹配之后有几种可能？

假设训练集中「每晚 读」后面只出现过「书」，而「读」后面既有「书」也有「报」。

- **检索**：「每晚 读 报」出现了几次？答案是 0。做数据重合检查时，这就是所需的计数。
- **预测**：在「每晚 读」之后，「报」有多大可能？只按这个上文的原始相对频率估计，概率为 0。平滑模型还能利用短上文「读」的证据，给「报」分配正概率。

infini-gram 可根据最长匹配后缀给出经验分布，也可与其他模型插值。如果只用未平滑的分布，一个真实词被赋予零概率就会让理论对数损失发散。以下 BPB、文件和速度实验比较 any-gram 与 KenLM 两种平滑模型。

## 2. 怎样做成对比较？

### 2.1 固定输入

实验使用中文、英文和代码混合语料。每种训练规模配两套 BytePiece 0.9.3 从左到右（L2R）的词表，`k` 代表一千个词项。一行代表一组实验。组内两种引擎使用相同的分词结果和文档边界；换词表时，重新编码训练集和留出集，再训练两种模型。

| 训练规模 · 词表 | 训练篇数 | 训练 token | 评测 token | 未见 ID 位置数 | 计时 token |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 439,889 | 166,655,405 | 177,712,944 | 12 | 4,713,690 |
| 900 MB · 16k | 439,889 | 238,989,596 | 249,805,020 | 12 | 6,623,767 |
| 300 MB · 50k | 172,439 | 59,438,271 | 66,538,018 | 54 | 5,297,801 |
| 300 MB · 16k | 172,439 | 75,622,521 | 83,572,094 | 54 | 6,646,329 |
| 96 MB · 50k | 47,918 | 19,592,818 | 20,341,641 | 26 | 5,053,194 |
| 96 MB · 16k | 47,918 | 25,195,207 | 25,552,757 | 25 | 6,359,827 |

**未见 ID** 指在指定词表内、训练词流中没有出现的 ID。上表按它们在完整留出集中的出现次数计数。例如 `900 MB · 100k` 的 100,000 个词项中有 99,947 个在训练时出现过，留出集中有 12 个位置用到了其余 ID。any-gram 对各 ID 分别平滑，KenLM 评分器将查不到的 ID 映射到 `<unk>`。

本页的 `900 MB · 100k` 与[性能基准](benchmarks.md)的 `900M` 同为约 900 MB 的训练原文，但分词方案不同。前者含 166,655,405 个 token，后者含 162,615,111 个 token。本页各档另有配套留出集。

### 2.2 分开计算分数和速度

**预测代价**用完整留出集。分别累加中文、英文和代码的预测比特数，再除以三域原文的 UTF-8 总字节数。**打分速度**用固定的文档子集：从每个域的第一篇开始取，直到原文字节数首次达到 8,000,000，保留最后一篇全文。

| 训练规模 | 评测总字节数 | 计时字节数 | 计时篇数 |
| :--- | ---: | ---: | ---: |
| 900 MB | 900,037,372 | 24,003,290 | 12,176 |
| 300 MB | 300,021,065 | 24,044,079 | 9,564 |
| 96 MB | 96,012,916 | 24,062,370 | 10,205 |

### 2.3 每个引擎怎样打分？

- **any-gram 0.2.0**：每组拟合并保存一个基座，用 `bits(..., loo=False)` 查询三阶、六阶和无穷阶。`900 MB · 100k` 还保存一个带两种扩展的文件，以便分别测量三种扩展配置。每篇从空前文开始。
- **KenLM 0.3.0**：用 `lmplz --discount_fallback` 训练固定阶模型。每组都测六阶，`900 MB · 100k` 加测三阶。每个阶数从同一份 ARPA 导出 `probing` 与 `trie-q8` 两种二进制布局。后者对概率和回退权重各用 8 位量化，并使用偏移数组压缩指针（`-q 8 -b 8 -a 64`）。每篇从 `<s>` 状态开始。

两边都只累计文档中实际 token 的代价，篇末不额外预测 `</s>`。KenLM 返回以 10 为底的对数概率，换算为比特时乘以 $`-1/\log_{10}2`$。

## 3. 预测代价与文件大小

### 3.1 完整留出集的 BPB

先固定六阶，比较相同上文长度限制下的分数，再看 any-gram 在同一索引上放开阶数限制后的变化。`∞` 表示 `order='inf'`。BPB 越低越好。

| 训练集 · 词表 | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 3 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.8027 | 1.7166 | **1.7061** |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.8692 | 1.6560 | **1.6305** |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.9715 | 1.8988 | **1.8909** |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.9923 | 1.8490 | **1.8345** |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9685 | 1.9252 | **1.9206** |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.9458 | 1.8482 | **1.8388** |

在这六组混合评测中，any-gram 六阶比 KenLM-6 `probing` 的 BPB 低 0.11% 至 0.41%，无穷阶低 0.42% 至 1.78%。分域结果可帮助判断差异来自哪里。例如 `96 MB · 16k` 的六阶混合分数为 1.8482 对 1.8503，单看中文则为 1.9050 对 1.9022，排序反转。

换词表也会改变结论。以 `900 MB` 为例，any-gram 无穷阶基座使用 16k 词表时的 BPB 为 1.6305，使用 100k 时为 1.7061。两者的训练 token 数分别约为 2.39 亿和 1.67 亿。要同时考虑序列长度，可以结合下表的文件大小和第 4 节的吞吐来选。

### 3.2 保存一个模型要多少空间？

这里按十进制计算 GB（$`10^9`$ 字节）。比较的是单个可供打分的模型文件。any-gram 文件包含可还原的训练词流、文档边界和各阶共享的索引；两种 KenLM 文件各自服务于固定的六阶模型。最后两列是基座文件大小除以对应的 KenLM 文件大小。

| 训练集 · 词表 | KenLM-6 probing | KenLM-6 trie-q8 | any-gram（基座 `.agm`） | 相对 trie-q8 | 相对 probing |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 11.689 | 2.362 | **1.684** | 0.71× | 0.14× |
| 900 MB · 16k | 11.716 | **2.148** | 2.397 | 1.12× | 0.20× |
| 300 MB · 50k | 4.099 | 0.805 | **0.593** | 0.74× | 0.14× |
| 300 MB · 16k | 4.157 | 0.765 | **0.756** | 0.99× | 0.18× |
| 96 MB · 50k | 1.539 | 0.304 | **0.197** | 0.65× | 0.13× |
| 96 MB · 16k | 1.612 | 0.298 | **0.254** | 0.85× | 0.16× |

六组中有五组的 any-gram 基座小于 `trie-q8`。例外是 `900 MB · 16k`：基座为 2.397 GB，`trie-q8` 为 2.148 GB。同为 `900 MB`，使用 100k 词表时，基座缩至 1.684 GB。具体的字节开销取决于语料长度、重复状态数和边数，见[存储核算](implementation.md#7-实测从数组大小算到每个-token-的成本)。

## 4. 打分吞吐与加载时间

### 4.1 计时包括什么？

在 Linux x86-64 上，将两个程序限制在同一组 32 个物理核上（`26-41,73-88`）。文档已在内存中，模型已加载。每种配置预热一次，随后连续计时三次，取中位数。`MB/s` 用计时部分的原文 UTF-8 字节数除以秒数再除以一百万；`M tok/s` 换用实际 token 数。

- **any-gram** 计时覆盖一次 `bits((flat, lengths), ...)`，包括 Python 调用、输入检查和原生打分。线程池可以复用。
- **KenLM** 在计时前将十进制 ID 字符串映射到内部词表。C++ 评分器通过 `BaseFullScore` 逐词打分，按篇累加。多线程时每次启动并回收工作线程，按每批 8 篇动态分配任务。

以下吞吐描述这些调用方式下的整篇打分。单独生成下一个 token 的开销见[性能基准第 6 节](benchmarks.md#6-单线程预测与生成)。

### 4.2 六组实验的 32 线程吞吐（MB/s）

| 训练规模 · 词表 | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: |
| 900 MB · 100k | **428.6** | 221.9 | 352.6 | 368.2 |
| 900 MB · 16k | 217.6 | 119.1 | **224.7** | 219.0 |
| 300 MB · 50k | **546.6** | 210.5 | 462.7 | 475.2 |
| 300 MB · 16k | 284.9 | 144.4 | 305.2 | **308.6** |
| 96 MB · 50k | **799.6** | 332.9 | 685.4 | 696.3 |
| 96 MB · 16k | **550.2** | 215.4 | 459.4 | 451.6 |

在 50k 与 100k 的三组中，`probing` 最快。16k 的三组中，`probing` 在 96 MB 上最快，any-gram 在 300 MB 和 900 MB 上最快。以 `900 MB · 100k` 为例，六阶 `probing` 的三次读数为 71.1、56.0 和 44.7 ms；表中 428.6 MB/s 来自中间的 56.0 ms。判断相近的读数时，可以直接查看[三次计时](assets/engine_comparison.csv)。

### 4.3 打开文件时做了多少工作？

`any-gram` 在 32 线程下先打开一次，再计三次取中位数。默认加载通过只读 `mmap` 访问大数组，检查结构并重建派生表；`verify=True` 还扫描文件做校验。KenLM 一列记录 32 线程评分进程中单次 `LoadVirtual` 的时间。其默认配置 `POPULATE_OR_READ` 在支持 `MAP_POPULATE` 的 Linux 上请求预先建立页面映射。

下表单位为毫秒。两种引擎在打开阶段所做的工作和计时次数不同。估算短任务时，建议从打开文件一直计时到首批文档打分完成，把首次访问映射页的成本也包括进去。

| 训练规模 · 词表 | KenLM-6 probing | KenLM-6 trie-q8 | 基座默认加载 | 基座 `verify=True` |
| :--- | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 331.1 | 61.7 | 13.8 | 76.7 |
| 900 MB · 16k | 329.3 | 58.8 | 21.7 | 122.6 |
| 300 MB · 50k | 126.0 | 21.0 | 5.6 | 32.6 |
| 300 MB · 16k | 133.1 | 23.4 | 7.9 | 41.6 |
| 96 MB · 50k | 47.7 | 8.7 | 2.1 | 8.2 |
| 96 MB · 16k | 53.5 | 10.6 | 3.0 | 11.5 |

### 4.4 细看 900 MB · 100k

这一组还测了两个三阶 KenLM 文件和 any-gram 的扩展。图中每列的条长按该列最大值缩放。最后三行共用同一份全量文件，标签表示打分时启用的功能。

![900 MB · 100k：BPB、单文件体积、加载耗时与单线程、32 线程吞吐对比](assets/engine_comparison.svg)

下表 `1T`、`32T` 表示打分线程数。加载列沿用第 4.3 节的测法；括号内为 `verify=True` 时的总耗时。

| 模型 | 体积 (GB) | 加载 (ms) | 1T MB/s | 32T MB/s | 32T M tok/s | 完整 BPB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 · probing | 2.410 | 78.0 | 27.17 | 692.5 | 136.00 | 1.8044 |
| KenLM-3 · trie-q8 | 0.451 | 19.3 | 12.50 | 343.4 | 67.44 | 1.8056 |
| KenLM-6 · probing | 11.689 | 331.1 | 19.52 | 428.6 | 84.17 | 1.7237 |
| KenLM-6 · trie-q8 | 2.362 | 61.7 | 7.45 | 221.9 | 43.57 | 1.7244 |
| any-gram · 3 | 1.684 | 13.8 (76.7) | 11.56 | 350.1 | 68.75 | 1.8027 |
| any-gram · 6 | 1.684 | 13.8 (76.7) | 10.60 | 352.6 | 69.25 | 1.7166 |
| any-gram · ∞ | 1.684 | 13.8 (76.7) | 10.28 | 368.2 | 72.30 | 1.7061 |
| ∞ + `cls` | 1.818 | 255.0 (313.6) | 7.67 | 252.2 | 49.53 | 1.6232 |
| ∞ + `cache` | 1.818 | 255.0 (313.6) | 8.18 | 265.1 | 52.06 | 1.3368 |
| ∞ + `cls` + `cache` | 1.818 | 255.0 (313.6) | 6.04 | 199.0 | 39.08 | **1.2901** |

可以按实际约束读这张表：

- **文件预算。** 若限于 2 GB，KenLM-3 `trie-q8` 占 0.451 GB，any-gram 基座与全量文件分别占 1.684 和 1.818 GB，均能放下。六阶 `probing` 的 11.689 GB 文件换来 428.6 MB/s 的 32 线程吞吐。
- **预测代价。** 同一份 any-gram 基座从六阶切到无穷阶，BPB 从 1.7166 降至 1.7061。再开启前缀缓存和词类建模，BPB 降至 1.2901，较无穷阶基座下降 24.38%，32 线程吞吐从 368.2 降至 199.0 MB/s。
- **存盘策略。** 全量文件比基座大 134,472,512 字节，主要来自词类表。只需前缀缓存时可用 `lm.save(path, cache=True, cls=False)`。缓存参数本身占 128 字节，文件另有目录和对齐开销。

## 5. 从原始计时到一个可运行的例子

### 5.1 复算表中的吞吐

[附表 CSV](assets/engine_comparison.csv) 有 70 行数据，每行对应一组语料、词表、引擎、布局、阶数、功能和线程数。`bpb` 与 `bpb_zh`、`bpb_en`、`bpb_code` 来自完整留出集；`timed_bpb`、`timed_bytes`、`timed_tokens` 和三次用时只对应计时文档。`open_ms` 与 `verified_ms` 只在 32 线程行记录，共用一个文件的查询重复列出同一加载读数。空白表示该项未记录或不适用。

从项目根目录运行下面的 Python 代码，复算第 4.2 节的第一行：

```python
import csv
from statistics import median

with open('docs/assets/engine_comparison.csv', encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        if (r['scale'], r['vocab_size'], r['threads']) != ('900m', '100000', '32'):
            continue
        if r['order'] not in ('6', 'inf') or r['layout'] == 'full':
            continue
        seconds = median(float(r[f'time{i}_s']) for i in (1, 2, 3))
        rate = int(r['timed_bytes']) / seconds / 1e6
        print(r['engine'], r['layout'], r['order'], f'{rate:.1f} MB/s')
```

输出依次为 `428.6`、`221.9`、`352.6`、`368.2` MB/s。以 any-gram 六阶为例，`timed_bytes` 为 24,003,290，时间中位数为 0.068068 秒。该行的完整留出集 BPB 为 1.7166，计时子集上的 BPB 为 1.6614。

### 5.2 给同一组文档打分

这个小实验演示如何对齐两边的输入和计分单位。用字节作为 token，每个 ID 的十进制表示在 KenLM 中充当一个词。分母按测试原文计算，共 27 字节。请在一个空目录中依次操作。

**第一步：准备输入，并用 any-gram 计算三阶 BPB。** 每行是一篇文档。文本中的空格也编码为一个 ID（32）。

```python
from pathlib import Path
from any_gram import AnyGram

train = [b'read a book', b'read a paper', b'write a book',
         b'read the book', b'write the paper', b'read a book']
test = [b'write a paper', b'read the paper']

for name, docs in [('train', train), ('test', test)]:
    rows = [' '.join(map(str, doc)) for doc in docs]
    Path(name + '.txt').write_text('\n'.join(rows) + '\n', encoding='ascii')

with AnyGram().fit([list(d) for d in train], vocab_size=256) as lm:
    bpb = lm.bpb([list(d) for d in test], sum(map(len, test)), order=3)
    print(f'any-gram: {bpb:.6f} BPB')
```

**第二步：将下面的评分器保存为 `score.cpp`。** 它从标准输入逐篇读取 ID，重置句首状态，把对数概率换成比特。这里每个 ID 代表一个字节，所以每读一个 ID 就将 `bytes` 加一。

```cpp
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include "lm/model.hh"
#include "lm/virtual_interface.hh"

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::unique_ptr<lm::base::Model> m(lm::ngram::LoadVirtual(argv[1]));
    double bits = 0.0;
    size_t bytes = 0;
    std::string line, word;
    while (std::getline(std::cin, line)) {
        std::istringstream row(line);
        lm::ngram::State state, next;
        m->BeginSentenceWrite(&state);
        while (row >> word) {
            auto id = m->BaseVocabulary().Index(word);
            bits -= m->BaseFullScore(&state, id, &next).prob / std::log10(2.0);
            state = next;
            ++bytes;
        }
    }
    if (!bytes) return 1;
    std::cout << std::fixed << std::setprecision(6) << bits / bytes << " BPB\n";
}
```

**第三步：构建两个 KenLM 文件并打分。** 下列命令用于 Linux。将 `KENLM` 设为 [KenLM 0.3.0](https://pypi.org/project/kenlm/0.3.0/) 源码目录的绝对路径，事先在 `build` 中按 `KENLM_MAX_ORDER=6` 编译好共享库、`lmplz` 和 `build_binary`。

```bash
set -eu
export LD_LIBRARY_PATH="$KENLM/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$KENLM/build/bin/lmplz" -o 3 -S 128M -T ./ --discount_fallback \
    --text train.txt --arpa model.arpa
"$KENLM/build/bin/build_binary" probing model.arpa probing.klm
"$KENLM/build/bin/build_binary" -q 8 -b 8 -a 64 trie model.arpa trie.klm
g++ -O3 -std=c++17 -DKENLM_MAX_ORDER=6 -I"$KENLM" score.cpp \
    -L"$KENLM/build/lib" -lkenlm -pthread -o score
./score probing.klm < test.txt
./score trie.klm < test.txt
```

这组输入上，第一步给出 `0.720473 BPB`，第三步的两个布局均给出 `0.929400 BPB`。小语料上部分计数档样本不足，`lmplz` 会报告使用了回退折扣。换成 BytePiece 等分词器后，仍要用**分词前的原文字节数**作分母。测量打分速度时，应像第 4.1 节一样，把 ID 映射和文本解析移到计时区间之外。

## 6. 延伸阅读

- [KenLM](https://aclanthology.org/W11-2123/)：固定阶查询的数据结构。SRILM、IRSTLM、MITLM 和 OpenGrm NGram 也支持固定阶语言建模。
- [infini-gram](https://arxiv.org/abs/2401.17377)：从大语料中的匹配估计下一个词的概率，以及如何与神经语言模型插值。
- [NLTK 语言模型教程](https://www.nltk.org/api/nltk.lm.html)：用 Python 观察计数、回退与平滑。若关注小字母表上的无损压缩，还可研究 PPM 和上下文树加权（CTW）。
