[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [微扰](../docs/perturbation.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · [对比](../docs/distinction.md) · [日志](../docs/CHANGELOG.md) · **测试** &nbsp;|&nbsp; [English](README_en.md)

# 测试套件

Python 测试仅依赖标准库 `unittest` 与 `numpy`（无需 `pytest`）；原生测试使用 C++17 编译器。

## 运行测试

在仓库根目录执行。前两条命令分别检查 Python 接口和中英文档，后三条编译并运行原生测试。

```bash
python3 tests/test_any_gram.py
python3 tests/check_docs.py
mkdir -p build
g++ -O2 -std=c++17 -pthread tests/test_core.cpp -o build/test_core
./build/test_core
```

## 新特性的验收协议

先看[接口测试](test_any_gram.py)中的 `test_feature_contract`。它把默认词模型和 `cls=True` 分别交给[同一套验收程序](feature_contract.py)，在相同语料、前缀和拆分上与独立参考实现对照。

| 检查对象 | 测试入口 | 验收条件 |
| :--- | :--- | :--- |
| 词类学习与留一 | `test_class_index` | 与逐词移出再加入的参考划分一致；留一时正确扣除被排除文档带走的高阶类别票。 |
| 单文件存取 | `test_class_index` | 拒绝损坏的类别块和缺少目录的文件；映射后可原路径重存。 |
| 格式迁移 | `test_convert_v1` | 主库拒绝 `ANYGRAM1`，独立转换与直接训练的 `ANYGRAM2` 逐字节一致。 |
| 并行计数池 | `check_class_columns`（[C++](test_core.cpp)） | 校验分段偏移，覆盖空段、重叠和截断。 |

接入新特性时，为 `check_feature(fit, load, reference, **query)` 提供三个入口：

- `fit(docs, V, threads, compact)` 和 `load(path, threads, unpack)` 返回支持上下文管理的模型，使用 `AnyGram` 的打分、生成、微扰和保存接口。
- `reference(docs, V, n, drop)` 返回独立的 `bits(doc, cache)` 参考函数。`n=None` 表示无穷阶，`drop=None` 使用全语料；否则按文档下标排除，固定全语料折扣和特性的训练期选择。

协议逐项检查单点损失、完整分布、采样、留一和候选独算与批算，覆盖两种内存布局及映射、解压加载。词 6 只在最后一篇出现一次；固定该折，在二阶关闭 Cache 时，显式展开即可分别核对左右收益。其他近似按下节验证。原生测试中的 `ProbeRows`、`ProbeEdits`、`ProbeCacheEdits` 还分别检查概率行、三个基底截点和缓存重放顺序。

## 删词微扰的验收标准

1. **局部递推**：逐行检查归一化，分别对照概率和回退质量。覆盖有限阶顶层、无穷阶、留一、重复与空文档、跨窗口重复词和多段拆分。`test_any_gram.py` 中的 `local_left_step`、`local_right_step` 和 `cache_right_terms` 提供显式后继表参考。新增近似须写明固定量和改变的量，给出能区分新旧公式的例子。
2. **单词替换**：小语料用 `reference_deletion` 分解历史、基底计数、上层行计数与折扣影响（[微扰专篇 §2](../docs/perturbation.md#2-逐位置重训基准)）。真实语料用 `eval_deletion.py` 对同一批候选打分，再抽取出现过的候选逐个全局替换并重训。固定词表大小、ID、文档边界和 `loo=1`，每次重训重估全局折扣。
3. **训练与留出集**：记录每轮实际分词与批量选择。比较相同线程数下的耗时、最终词表大小、字节/token 和独立留出集 BPB。普通与缓存打分分别报告。

将某一轮的 token 流、内部词表大小（含未出现的 ID）和候选保存为 `snapshot.json`，例如：

```json
{"docs":[[4,4,1],[],[0,1,0,1,1],[1,3,1,3]],"vocab_size":6,"splits":[[4,[0,1]],[1,[3,0]]]}
```

```bash
python3 tests/eval_deletion.py snapshot.json --order inf --sample 32 --seed 42 --details
python3 tests/eval_deletion.py snapshot.json --order inf --sample 32 --seed 42 --cache
```

`perturbation_seconds` 只计全部候选的一次微扰调用。`rows` 按输入下标给出总收益（bit），`refit_left` 与 `refit_right` 按原位置对齐。`mae_bits_per_occurrence` 先把各候选的绝对误差除以该词出现次数，再对抽样候选等权平均。`false_deletes` 和 `missed_deletes` 分别统计误删和漏删，判据是 BytePiece 加约束前的总收益乘 $`10^6`$ 后是否至少为 $`0.5`$。两次运行使用相同输入顺序和种子，便于配对比较。

### BytePiece 剪枝与打分交叉验证

[微扰专篇 §8.2](../docs/perturbation.md#82-900-mb-验收实例) 使用 BytePiece `64882db`。下面的实验适配器依赖该版本的私有 `_build_anygram_config` 五元组。`plain` 和 `cache` 选择训练目标；每次训练后都用两种方式打分。固定词表上限时使用剪枝回调。仅设 `min_compression` 的档位还会在满足压缩率后调用生长阶段的 LOO 停止探针，因此两个回调要成对切换。

把下列代码保存为 `compare.py`。每行 JSON 的 `text` 字段对应一篇文档，保留原始顺序和边界。使用同一份训练集和三份独立留出集。

```python
import ctypes
import hashlib
import json
import sys

import numpy as np
from any_gram import AnyGram
from any_gram._binding import get_lib
from bytepiece import Trainer


class CacheTrainer(Trainer):
    def _build_anygram_config(self):
        fit, _, free, order, _ = super()._build_anygram_config()
        lib = get_lib()
        prune = ctypes.cast(lib.ag_score_delete_words_cache, ctypes.c_void_p).value
        probe = ctypes.cast(lib.ag_score_cache, ctypes.c_void_p).value
        return fit, prune, free, order, probe


def read(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line)['text'] for line in f]


def encode(tok, texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=32)
    return ids, np.diff(offsets)


mode, source, zh, en, code = sys.argv[1:]
trainer = {'plain': Trainer, 'cache': CacheTrainer}[mode]
train = read(source)
tok = trainer(order='inf', max_vocab_size=64000).train(train, workers=32, verbose=False)
print(mode, tok.vocab_size, hashlib.sha256(tok.to_bytes()).hexdigest())
bits = [0., 0.]
nbytes = 0
with AnyGram(n_threads=32).fit(encode(tok, train), tok.vocab_size, compact=False) as lm:
    del train
    for path in (zh, en, code):
        docs = read(path)
        nbytes += sum(len(doc.encode('utf-8')) for doc in docs)
        batch = encode(tok, docs)
        for i, cache in enumerate((False, True)):
            bits[i] += lm.score(batch, order='inf', loo=-1., cache=cache)[0]
        del docs, batch
print(nbytes, 'plain BPB', bits[0] / nbytes, 'cache BPB', bits[1] / nbytes)
```

```bash
python3 compare.py plain train_mix.jsonl eval_zh.jsonl eval_en.jsonl eval_code.jsonl
python3 compare.py cache train_mix.jsonl eval_zh.jsonl eval_en.jsonl eval_code.jsonl
```

900 MB 实例的留出集共 900,037,372 字节，两个导出模型的 SHA-256 前 12 位依次为 `726ff77b7609`、`051cb486e00a`。先核对字节数与模型指纹，再比较同一打分列的 BPB。

## 测试覆盖

<details>
<summary>概率、折扣与生成</summary>

- **独立暴力参考逐词核对**：`order = 1, 2, 3, 4, 6, 8, inf` 在随机与嵌套前缀语料上与纯 Python 字典枚举参考实现逐词对比（最大相对误差 `< 1e-14`）。
- **$`n \to \infty`$ 收敛与多阶一致性**：验证 同一模型的 `score(docs, order=n)` 在紧凑、平铺和重载布局上 逐位一致；当 $`n - 1`$ 超过最长匹配上文长度时与 `inf` 严格相等。
- **全阶折扣与超长匹配**：独立枚举核对超过 96 阶的折扣和概率；验证回退折扣与有限阶顶层折扣均以全局先验为上界、回退折扣随阶数单调不减，且常数尾部冗余行已裁剪；覆盖分块边界、无证据尾部、乘积下溢，以及有限阶预测只依赖所需后缀的性质。旧格式与非法折扣表明确拒绝加载。
- **稀疏顶层缓存与多阶一致性**：在 `order = 1..8, inf` 上核对稀疏位图索引的顶层回退权重（`top_vals`）与独立参考逐词一致，并验证同一个无界模型跨多个有限阶连续查询（含 32/64 位路径及 `unpack`）结果逐位不变。
- **下一词分布与自回归采样**：验证 `next_probs()` 跨 `order = 1, 2, 3, 6, 'inf'`、空/非空前缀及 `mmap` / `unpack` 与 `scores()` 逐词精度一致且严格归一；验证 `generate()` 大样本频率分布、固定 `seed` 确定性复现、`temperature=0` 贪心与温度缩放、`eos_token` 提前停机及非法参数校验。

</details>

<details>
<summary>留一法、删词微扰与在线文档缓存</summary>

- **单模型零重训 LOO 与防污染打分**：在固定折扣下逐词对拍 `order = 1, 2, 3, 4, 6, inf` 的 `loo=1` 与独立删文档重训参考实现（compact、`mmap` 与 `unpack=True` 误差均 `< 1e-11`）；验证负数关闭等价默认打分、`loo=1` 在干净集上自动退化为不扣减、100% 原文摘录命中、`loo=0` 总是扣减最相近文档，以及非法参数（含 `bool`、越界数）的拒绝逻辑；另覆盖 $`V = 1`$ 单词表下 `p ≈ 1` 浮点舍入不产生负比特或误报越界、与训练集同文档数同总长的伪训练流冲突集不误入快速路径，以及超长重复文档与空文档混合下的 Kahn 树形聚合一致性。
- **内存平铺训练视图与任意 $`k \ge 2`$ 删除微扰**：覆盖 `fit(..., compact=False)` 直建 `FlatNode`、`save()/load()` 往返一致，以及 `score_delete_words(docs, splits, order=..., loo=..., cache=...)` 在 `order = 1, 2, 3, 6, 'inf'`、二段与多段（$`k = 3, 4`$）替换、紧凑/平铺视图、数值阈值 `loo = 1.0 / 0.5 / -1.0` 及非法 `loo`（含 `bool`）/ 非法 `splits` / 空文档等全量回归校验。
- **前向记录**：`check_step_trace` 比较记录与普通打分的预测结果，并独立重放各截点的后缀，核对概率和回退质量。对可复用的二段拆分，再把移位上段和桥层的组合与完整回退链对拍。
- **桥接求交与稀疏扫描**：原生测试检查 32/64 位共享槽的并发发布、有序键、满桶、折内文档隔离，以及续接计数换桶、隐式短串和原始频次顶层。`test_parallel_bridge_folds` 在大出度共享行上核对单线程、四线程、候选逆序和逐篇留一。`test_sparse_delete_scan` 比较同一候选稀疏与密集查询的左右收益和次数，`test_delete_loo_matched_prefix` 核对摘录与整篇的起始左邻扣减。
- **前缀梯度与数值边界**：`test_cache_prefix_gradients` 以显式编辑前缀和中心差分核对种类差、长度和首次命中时序；`test_cache_prefix_remainder` 验证固定上层时的联合余项与种类数误差界。`test_cache_prefix_floor` 覆盖命中越过概率下限，`test_cache_subnormal_backoff` 检查次正规回退质量经四次方根门控放大时的单独与批量打分。`test_cache_window_last_match` 和 `check_cache_match_depth` 核对后缀树的窗口终止条件。
- **在线文档缓存（`cache`）**：在 `order = 1, 2, 3, 4, 6, 'inf'`（含重复长短语、空语料、`compact=True/False` / `mmap` / `unpack=True`）上与纯 Python 独立参考逐词对拍（误差 `< 1e-11`）；验证 `cache=False` 逐位等价、`next_probs()` 严格归一及与 `scores()` 逐词一致、`generate()` 贪心与同种子复现、固定折扣下 `loo=1.0 + cache=True` 与逐篇删文重训精确对拍（`< 1e-11`）、缓存下 `score_delete_words(..., cache=True)` 跨后端一致与暴力重训相关性验证，以及全入口非 `bool` 参数校验。

</details>

<details>
<summary>索引、存储与并行调度</summary>

- **存读一致性与指标**：`.agm` 存读逐位一致、`ppl` / `bpb` 公式核对、元信息完整恢复。
- **宽数组解包**：覆盖 `link / root` 的全部 4 种窄/宽组合、6/8 字节边与 2/4 字节语料流、`mmap` 解包与重存回读；原生测试另覆盖内存构建后保留的宽数组，检查原缓冲区复用、重复解包及重新紧凑化后的逐位一致性。
- **索引与布局的独立检查**：`check_suffix_order` 直接按字典序排列所有后缀，逐项核对后缀数组与相邻最长公共前缀。`check_compact_layout` 以普通数组为参考，覆盖单字节溢出、位图秩前缀和 CSR 块跨度 65,535/65,536 的切换。
- **大规模索引、四档 `U40` 与紧凑存储**：四档分字段位宽（Tier 0～3，覆盖 32 位与 5 字节 `U40` 全部组合）× `{compact=True, compact=False}` 逐位对拍、长度 $`\ge 2^{18}`$ 的超长文档与超 262k 单桶偏斜语料的并行后缀数组二次分桶及前缀倍增多线程一致性，以及无损重复状态紧凑格式 `ANYGRAM2` 的独立 Python 解码校验、`mmap` 直接加载、`unpack=True` 平铺展开与重存的逐位一致性（含大词表 8 字节边、4 字节语料流与超高出度重块路径）。
- **超大任务量调度与超深树兜底**：原生测试直接检查超过 $`2^{31}`$、$`2^{32}`$、$`2^{40}`$ 的任务区间划分、线程数和覆盖总量，验证幂等重复 `compact()`，并构造深度超过 $`512`$ 的重复长串专门覆盖 `build_hld` 重链剖分兜底路径。

</details>

<details>
<summary>参数校验与边界情形</summary>

- **边界情形与输入校验**：空文档、全空语料、未登录词、连续 `int32` 零拷贝输入及其全入口负值拒绝、负长度、不匹配的 `(flat, lens)`、非法超参（`m_prior`、`eps`、`n_threads`、`vocab_size >= 2^23`）报错，以及上下文管理器（`with AnyGram.load(...) as lm:`）自动释放。

</details>

## Sanitizer 检查

### 内存错误与未定义行为

```bash
# ASan + UBSan（Python 全量单测）
g++ -O1 -g -std=c++17 -fsanitize=address,undefined -fno-omit-frame-pointer \
    -shared -fPIC -pthread any_gram/_core.cpp -o /tmp/libag_asan.so

LD_PRELOAD=$(g++ -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0 python3 -c "
import ctypes, sys, unittest
sys.path.insert(0, '.')
_orig = ctypes.CDLL
ctypes.CDLL = lambda path, *a, **kw: _orig('/tmp/libag_asan.so', *a, **kw)
sys.path.insert(0, 'tests')
import test_any_gram as t
res = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(t))
sys.exit(0 if res.wasSuccessful() else 1)
"
```

### 多线程数据竞争

```bash
g++ -O1 -g -std=c++17 -fsanitize=thread -pthread tests/test_core.cpp -o /tmp/test_core_tsan
/tmp/test_core_tsan
```
