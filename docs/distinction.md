[首页](../README.md) · [指南](guide.md) · [原理](algorithm.md) · [微扰](perturbation.md) · [实现](implementation.md) · [基准](benchmarks.md) · **对比** · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](distinction_en.md)

# 引擎对比与选型

## 1. 如何选择？

| 任务 | 工具 | 适用条件 |
| :--- | :--- | :--- |
| 比较分词器、词表或上下文长度 | **any-gram** | 一次训练，评测不同阶数的平滑概率与 BPB。 |
| 部署固定阶语言模型 | **KenLM** | 用 `probing` 优先考虑查询延迟，或用 `trie-q8` 减少存储。 |
| 查找原文、统计共现或检查污染 | **infini-gram** | 需要在大规模语料上做精确检索，或与神经模型插值。 |

any-gram 和 KenLM 都为未见搭配分配概率。infini-gram 提供未平滑的频次，适合查找原文和统计匹配；若一次预测的概率为零，整份语料的负对数损失就会发散。因此下文只比较提供平滑概率的两个引擎。

## 2. 评测设置

比较 **any-gram 0.2.0** 与 **KenLM 0.3.0**。使用[公开混合语料](benchmarks.md#1-评测环境与指标口径)和 BytePiece 0.9.3 L2R 词表。每档各选两套词表，核对训练及留出集的 token ID 和文档长度数组。每篇从句首开始，句尾符号不计入损失。

- **any-gram**：每套词表重新训练并保存一份 `ANYGRAM2`，默认用纯词目标（`cls=False, cache=False, loo=-1`）。切换阶数和特性都共用同一文件。
- **KenLM**：复用相同训练流得到的 `lmplz --discount_fallback` 模型。三阶与六阶分别训练，各由 `build_binary` 导出 `probing` 哈希表和 `trie-q8` 量化前缀树。对每个文件重新打分并测量体积和吞吐。

**BPB 用完整留出集，吞吐用固定切片。** 每域从首篇开始依次取完整文档，直到原文首次达到 8 MB。三域合计，96 MB、300 MB 和 900 MB 档的计时切片依次为 24,062,370、24,044,079 和 24,003,290 字节。

## 3. 预测精度与模型体积

以下为混合 BPB，越低越好。固定在六阶时，KenLM `probing` 在六组中都略低于 any-gram，差距为 0.005%～0.111%。在同一份 any-gram 索引上放开阶数限制，BPB 则比 KenLM-6 `probing` 低 0.26%～1.31%。

| 训练集 · 词表 | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 3 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 900 MB · 100k | 1.7237 | 1.7244 | 1.8051 | 1.7238 | **1.7110** |
| 900 MB · 16k | 1.6600 | 1.6601 | 1.8724 | 1.6612 | **1.6383** |
| 300 MB · 50k | 1.9031 | 1.9037 | 1.9754 | 1.9039 | **1.8946** |
| 300 MB · 16k | 1.8525 | 1.8534 | 1.9972 | 1.8541 | **1.8407** |
| 96 MB · 50k | 1.9287 | 1.9285 | 1.9719 | 1.9296 | **1.9238** |
| 96 MB · 16k | 1.8503 | 1.8503 | 1.9507 | 1.8523 | **1.8443** |

![900 MB、100k：BPB、文件体积和单线程、32 线程吞吐](assets/engine_comparison.svg)

以 900 MB、100k 词表为例：KenLM-6 的两个文件分别为 11.689 GB 和 2.362 GB。any-gram 文件为 2.887 GB，图中最后三行是在无穷阶上分别开启词类、缓存和两者。

## 4. 加载与打分吞吐

打分前把相同的文档载入内存，预热一次后计时三次，取中位数。计时覆盖文档打分与损失求和，排除进程启动、读入文档、词表 ID 转换和加载模型。两种引擎都使用相同的 32 个物理核心范围。MB/s 按切片的 UTF-8 字节数计算，M tok/s 按实际 token 数计算。

下表固定六阶，展示三种实现的 32 线程吞吐（MB/s），并列出同一 any-gram 文件的无穷阶结果。`probing` 在六组中的五组最快。

| 训练集 · 词表 | KenLM-6 probing | KenLM-6 trie-q8 | any-gram 6 | any-gram ∞ |
| :--- | ---: | ---: | ---: | ---: |
| 900 MB · 100k | **361.7** | 151.9 | 298.5 | 322.9 |
| 900 MB · 16k | **255.3** | 90.2 | 202.3 | 177.5 |
| 300 MB · 50k | **450.7** | 191.0 | 355.6 | 283.7 |
| 300 MB · 16k | **302.1** | 96.8 | 258.1 | 239.8 |
| 96 MB · 50k | 388.7 | 243.3 | 389.8 | **510.6** |
| 96 MB · 16k | **454.3** | 190.4 | 286.8 | 309.9 |

### 900 MB · 100k：不同加载方式和预测选项

`flat` 对应 `AnyGram.load(path, unpack=True)`，`mmap` 对应默认映射。加载列记录一次打开模型的耗时，`flat` 包含解压，多个查询共用这次加载。文件系统页缓存会影响这一列。表中的 `+` 表示在 any-gram 无穷阶上开启相应选项。

| 模型 | 加载 (ms) | 1T MB/s | 32T MB/s | 32T M tok/s | 完整 BPB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KenLM-3 · probing | 84.0 | 18.17 | 404.7 | 79.48 | 1.8044 |
| KenLM-3 · trie-q8 | 21.9 | 10.89 | 241.1 | 47.35 | 1.8056 |
| KenLM-6 · probing | 349.6 | 14.49 | 361.7 | 71.04 | 1.7237 |
| KenLM-6 · trie-q8 | 65.5 | 5.47 | 151.9 | 29.83 | 1.7244 |
| any-gram · 3 · flat | 1006.0 | 11.10 | 351.5 | 69.03 | 1.8051 |
| any-gram · 6 · flat | 1006.0 | 13.61 | 298.5 | 58.63 | 1.7238 |
| any-gram · ∞ · flat | 1006.0 | 13.31 | 322.9 | 63.41 | 1.7110 |
| ∞ + cls · flat | 1006.0 | 10.05 | 218.2 | 42.84 | 1.6357 |
| ∞ + cache · flat | 1006.0 | 9.77 | 172.5 | 33.88 | 1.3519 |
| ∞ + cls + cache · flat | 1006.0 | 7.61 | 143.7 | 28.23 | 1.3106 |
| ∞ · mmap | 25.9 | 5.27 | 175.8 | 34.52 | 1.7110 |

在这套词表上，双开将无穷阶 BPB 从 1.7110 降到 1.3106，32 线程吞吐从 322.9 降到 143.7 MB/s。需要反复打分时，可比较整次任务的加载成本和累计打分时间。[全部 100 条记录](../benchmarks/comparison.csv)含切片大小、模型体积与原始计时中位数。

## 5. 复现

先按[基准说明](benchmarks.md#5-复现方式)生成 `RESULTS` 中的模型和打分记录。以下示例使用 Linux 和按 `KENLM_MAX_ORDER=6` 编译的 KenLM 0.3.0 共享库。`KENLM` 指向其源码根目录；`RAW` 应包含与分词流顺序一致的 `eval_zh.jsonl`、`eval_en.jsonl` 和 `eval_code.jsonl`，每行有 `text` 字段。

```bash
export LD_LIBRARY_PATH="$KENLM/build/lib:${LD_LIBRARY_PATH:-}"
g++ -O3 -std=c++17 -DKENLM_MAX_ORDER=6 -I"$KENLM" benchmarks/kenlm_scorer.cpp \
    -L"$KENLM/build/lib" -lkenlm -pthread -o kenlm_scorer
python benchmarks/run_lm_compare.py --suite 900m --model bp_0.9.3_l2r \
    --data-dir DATA --out-dir RESULTS --kenlm-dir WORK --scorer "$PWD/kenlm_scorer" \
    --kenlm-bin "$KENLM/build/bin"
python benchmarks/run_infer_bench.py --suite 900m --model bp_0.9.3_l2r \
    --data-dir DATA --out-dir RESULTS --kenlm-dir WORK --scorer "$PWD/kenlm_scorer" \
    --raw-dir RAW --domain-mb 8 --threads 1 32 --repeats 3 --mapped --features
python benchmarks/build_compare_tables.py RESULTS --out-dir TABLES
```

已有相同输入的 KenLM 文件时，省略 `--kenlm-bin` 即可复用。`--domain-mb 0` 用完整留出集计时。仅测 any-gram 时，可在吞吐脚本中省略 `--kenlm-dir` 与 `--scorer`。

## 6. 相关工具

- **固定阶建模**：SRILM、IRSTLM、MITLM 和 OpenGrm NGram 提供不同的训练与平滑工具。
- **语料检索**：infini-gram mini 使用 FM-index，Rusty-DAWG 使用压缩后缀自动机。SoftMatcha 2 与 Cascade 分别关注软模式匹配和 GPU 外存后缀数组构建。
- **压缩与教学**：PPM、CTW 常用于小字母表上的无损压缩；`nltk.lm` 方便用 Python 探索平滑方法。
