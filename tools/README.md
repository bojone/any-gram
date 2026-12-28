[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [微扰](../docs/perturbation.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · [对比](../docs/distinction.md) · [日志](../docs/CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](README_en.md)

# 工具脚本

本目录提供模型格式迁移与门控初值学习工具。请在源码仓库或解压后的源码包根目录运行。

| 脚本 | 用途 |
| :--- | :--- |
| [`convert_v1.py`](convert_v1.py) | 从 0.1.3 的 `ANYGRAM1` 文件读取训练 token 流，重新拟合保存为 0.2.0 的 `ANYGRAM2` 文件 |
| [`reproduce_init.py`](reproduce_init.py) | [复现内置初值](#复现内置初值)：从公开语料重建任务、重跑元学习、核对源码中的 408 个整数 |
| [`meta_init.py`](meta_init.py) | [重新搜索初值](#重新搜索初值)：在指定任务上训练，导出 `uint16` 参数表 |

## `convert_v1.py`

0.2.0 的 `AnyGram.load()` 仅读取 `ANYGRAM2` 格式，不直接兼容 0.1.3 的 `ANYGRAM1` 文件。`convert_v1.py` 以只读内存映射打开旧文件，校验文件头与块长度，从第 23 号块按分隔符 `SEP` 恢复原始文档序列（保留空文档）及词表大小，再调用 0.2.0 的 `AnyGram.fit()` 重新训练并保存。

### 命令行用法

在源码仓库或解压后的源码包根目录执行，指定一个尚不存在的目标路径：

```bash
python tools/convert_v1.py old.agm new.agm
```

目标目录所在的文件系统须支持硬链接，并允许当前用户创建硬链接。工具只读源文件，将新模型写入目标目录下的临时目录，保存完成后用 `os.link()` 原子创建目标文件。若目标已存在（包括悬空符号链接），或在转换期间被其他进程创建，转换会报错并保留该目录项。成功或报错后都会清理临时目录。

可选参数：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--threads N` | `32` | 重训与保存使用的线程数 |
| `--no-cache` | 关 | 存盘时传入 `cache=False`，省略文档前缀缓存参数段 |

默认保存基座和文档前缀缓存参数。若只保存基座，可执行：

```bash
python tools/convert_v1.py old.agm new_base.agm --threads 16 --no-cache
```

### Python 调用

`convert(source, target, n_threads=32, cache=None)` 将 `cache` 传给 `save()`。省略缓存参数段后，加载模型并首次需要这些参数时，程序会根据文件中的训练语料重新校准。

```python
from tools.convert_v1 import convert

convert('old.agm', 'new.agm', n_threads=16)
```

### 兼容性

- 0.1.3 中 `order=1` 的一阶专用文件仅保存了词频，不包含文档 token 流，无法通过本脚本转换；脚本会直接报错，请从原始分词结果重新调用 `AnyGram.fit()`。
- 转换结果与在 0.2.0 中使用相同语料、词表大小和保存选项直接调用 `fit()` 和 `save()` 生成的 `ANYGRAM2` 文件等价。
- 详见[使用指南 §6](../docs/guide.md#6-保存与加载)与[代码实现 §5](../docs/implementation.md#5-模型文件格式)。

## 复现内置初值

`fit()` 从内置表出发，在目标语料上做一次校准。学习这张表是独立的离线任务。`reproduce_init.py` 从固定的[搜索起点](meta/seed.npy)出发，重建 15 个元训练任务和 9 个开发任务，重新优化，再将输出与 `_core.cpp` 中的 `kInitU16` 逐项比较。`seed.npy` 保存优化器的输入数组，408 个整数可与[固定源码快照中的 `kInitU16`](https://github.com/bojone/any-gram/blob/d7f62fc7ee3b6b0b74ca76c5df785ee7a76fb546/any_gram/_core.cpp#L3476-L3503)逐项核对。若希望从统一的 0.5 开始独立搜索，使用下文的 `--neutral`。

### 运行方法

参考环境为 Linux x86-64、GCC 11.4、Python 3.12.2（Unicode 15.0.0）。以下依赖用于还原公开语料和分词。原始分片合计约 825 MB，任务文件约 335 MB。输出目录须为新路径。

```bash
python -m pip install numpy==2.5.5 bytepiece==1.0.1 pyarrow==27.0.0 huggingface_hub
python tools/reproduce_init.py replay --download
```

已有原始分片时，使用 `python tools/reproduce_init.py replay --raw /path/to/raw`。将以下文件按表中的相对路径放入 `raw/`。数据集版本与 SHA-256 见[复现配方](meta/recipe.json)。

| 数据集 | 相对路径（按读取顺序） |
| :--- | :--- |
| [中文维基百科](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh) | `20231101.zh/train-00002-of-00006.parquet`、`20231101.zh/train-00001-of-00006.parquet` |
| [英文维基百科](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en) | `20231101.en/train-00028-of-00041.parquet` |
| [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean/tree/35a59fb025bc0a102f7d96eac09d145b896d487b) | `file-000000000001.json.gz` |

### 数据与校验

1. 按[基准语料](../docs/benchmarks.md#11-训练集与留出集)的顺序和过滤条件读取完整文档。每个领域先排除约 8 MB 评测集及其后约 100 MB 训练集，从该领域 300 MB 训练池的其余部分取样。配方的 `range` 用过滤后的文档序号固定起止位置，左闭右开。按 NFC 规范化后的 UTF-8 字节做整篇 SHA-256 去重，排除集合跨领域生效。其余文档分域按摘要升序排列。
2. 按字节或用随附的两份 BytePiece 词表（15,789、29,649 个 ID）编码。`bp16.tsv.gz` 与 `bp30.tsv.gz` 每行依次为词条的十六进制字节串和整数频次，以制表符分隔，ID 从 3 递增，0–2 保留。各任务在 `tasks` 中记录编码方式、中文/英文/代码三组切点及校验值。切点 `[a, b, c]` 表示 `[a, b)` 用于内层校准，`[b, c)` 用于留出打分；`null` 表示省略该领域。混合任务按各域内文档起始 token 偏移升序交错，平局按领域名排序。
3. 每组都核对输入数组的哈希。元训练任务共 49,052,913 个校准 token 和 5,529,032 个留出 token；开发任务分别为 26,127,489 和 2,873,429。加 `--prepare-only` 时到此结束，输出 `replay/train/` 和 `replay/dev/`。
4. 使用 32 线程、8 步全批量 Adam、学习率 0.035。开发损失最低的是第 8 步，输出 `replay/init.npy`。对按小端 `uint16` 排列的 408 个整数（不含 `.npy` 文件头）计算 SHA-256，参考值为 `b0fc112c4d6df736dcafbf34667b9c105868118f05bb2a285efd7c88d9cbbc44`。若有差异，脚本保留结果并报错；先核对输入和版本，再检查浮点归约与量化边界。

## 重新搜索初值

每个任务由两组完整文档组成。内层在 `train` 上执行一次与 `fit()` 相同的文档留一校准，得到该任务的门控。外层以这些门控对 `valid` 打分，沿校准映射反向求导，更新各任务共享的 408 个初值。`train/` 中的任务提供梯度；`dev/` 中的独立任务只用于选择量化表。最终评测文档应另行保留。各任务可使用不同词表和任意 token ID 编码。

### 数据格式

每个任务存为一个 `.npz`。`train` 和 `valid` 是展平的一维 token ID 数组，取值范围为 `[0, vocab_size)`；`lengths` 和 `valid_lengths` 存各篇长度，允许空篇，两个集合都至少有一个 token。`valid_bytes` 可选，为留出文档对应的原始总字节数；省略时按 token 数归一化。建议对所有任务采用相同的计量单位。

```python
from pathlib import Path
import numpy as np

def save_task(path, train, valid, vocab_size, valid_bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train=np.concatenate(train), lengths=list(map(len, train)),
             valid=np.concatenate(valid), valid_lengths=list(map(len, valid)),
             vocab_size=vocab_size, valid_bytes=valid_bytes)

save_task('tasks/train/a.npz', [[0, 1, 2], [1, 2, 1]], [[0, 1, 0]], 3, 3)
save_task('tasks/dev/b.npz', [[2, 0, 2], [0, 2]], [[2, 0, 1]], 3, 3)
```

### 通过单步校准求导

对一个任务，设 $`c`$ 为初值兼先验中心，$`A(c),B(c)`$ 为训练文档上的两组非负归因，$`p`$ 为投影后的校准结果，$`L(p)`$ 为留出损失。记 $`D_j=A_j+B_j+\kappa`$，$`r_j=(\partial L/\partial p_j)/D_j`$，在投影截断的坐标上取 $`r_j=0`$。由商法则，

$$
\nabla_c L = \kappa r + \nabla_c \sum_j \bigl[\beta_j B_j(c) - \alpha_j A_j(c)\bigr],
\qquad \alpha_j=r_j p_j,\quad \beta_j=r_j(1-p_j).
$$

右侧求导时固定 $`\alpha,\beta`$。第一项来自先验中心，第二项来自归因对起点的依赖。`meta_init.cpp` 在额外一次训练集扫描中计算第二项：对每个词沿门控链传播概率及一个方向导数，再逆序求导。共享参数在不同层的归因符号可以不同，须逐次确定方向；隐式长区间使用与校准相同的几何尾归因。

### 训练与导出

```bash
python tools/meta_init.py tasks/train tasks/dev init.npy --threads 1
```

脚本使用 NumPy 和 C++17 编译器（可用 `CXX` 指定）。[原生辅助代码](meta_init.cpp)直接包含 `_core.cpp`，仅在工具运行时编译。各任务的训练索引在进程内复用，峰值内存随任务总规模增长。按文件名顺序汇总全部任务，单线程适合复现实验；多线程的归约顺序可能影响末位。

- 默认从源码中的 `kInitU16` 继续训练。`--start seed.npy` 指定与门控布局一致的 `uint16` 起始表；`--neutral` 将所有坐标初始化为 0.5。两项互斥。
- 内层的无穷阶联合目标与独立一阶目标见[算法原理 §2.5](../docs/algorithm.md#25-从逐词梯度到单次投影不动点更新)。外层取每个基座阶数组的代表阶数 `2, 3, 4, 5, 6, 7, inf`，分别求基座、带缓存模型的平均留出损失，再加一阶缓存损失，最后对任务求平均。脚本逐轮输出三个分项。
- 外层使用全批量 Adam 更新初值的 logit，默认 `--steps 8 --rate 0.035`。每轮将初值量化到 16 位，再在开发任务上重做单步校准与打分。保留开发损失之和最低的表，包含第 0 步；平局取较早的一步。
- 输出路径须为新的 `.npy` 文件。终端同时打印可替换 `any_gram/_core.cpp` 中 `kInitU16` 的数组定义。主库运行时只读取内置表。

### 模型扩展后的更新流程

若只更换语料或分词器，按上文格式提供新任务即可。若增加门控、改变分桶或校准公式，按以下步骤重新搜索：

1. **对齐参数和前向计算。** 更新 `_core.cpp` 的门控布局、约束与校准逻辑。`meta_init.py` 从 C++ 的 `meta_size()` 读取维度。保留语义相同的旧坐标，新坐标可先填 `32768`（接近 0.5）。若布局重排，按含义映射坐标。完整重搜可直接使用 `--neutral`。
2. **对齐梯度。** 在 `meta_init.cpp` 的 `heldout` 中覆盖新增预测路径，在 `Tape` 与 `pullback` 中补齐对应归因的导数。检查独立目标之间的归一化和 `evaluate` 中的单步更新。扩展 `tests/test_any_gram.py` 的 `test_meta_init_one_step_and_pullback`，核对 `fit()`、留出打分和各参数组的中心差分。若校准改成多步，须对每一步反传。
3. **固定任务，比较起点。** 可用 `reproduce_init.py --prepare-only` 生成的两组目录，对比从中性值和映射后的初值开始的搜索。训练和选表完成后，用另外保留的语料核对各阶 BPB、缓存开关及快速微扰与重拟合的一致性。

```bash
python tools/meta_init.py replay/train replay/dev neutral.npy --neutral --threads 32
python tools/meta_init.py replay/train replay/dev warm.npy --start mapped.npy --threads 32
```

4. **随表保存配方。** 合入 `kInitU16` 时，保存实际起点、输入摘要、学习率、步数、线程数和选中表的摘要。若从中性值开始，复现入口也应使用精确的 `0.5`。更新 `kSchemaTag`，保证按需补齐缓存时使用相同的先验。最后用新配方重跑，逐项核对内置表并执行完整测试。
