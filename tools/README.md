[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [微扰](../docs/perturbation.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · [对比](../docs/distinction.md) · [日志](../docs/CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](README_en.md)

# 工具脚本

本目录放置与主库解耦的独立辅助工具，供格式迁移与日常维护使用。

| 脚本 | 用途 |
| :--- | :--- |
| [`convert_v1.py`](convert_v1.py) | 从 0.1.3 的 `ANYGRAM1` 文件读取训练 token 流，重新拟合保存为 0.2.0 的 `ANYGRAM2` 文件 |

## `convert_v1.py`

0.2.0 的 `AnyGram.load()` 仅读取 `ANYGRAM2` 格式，不直接兼容 0.1.3 的 `ANYGRAM1` 文件。`convert_v1.py` 以只读内存映射打开旧文件，校验文件头与块长度，从第 23 号块按分隔符 `SEP` 恢复原始文档序列（保留空文档）及词表大小，再调用 0.2.0 的 `AnyGram.fit()` 重新训练并保存。

### 命令行用法

在项目根目录执行，指定一个尚不存在的目标路径（工具不会修改源文件，也不会覆盖已有目标文件）：

```bash
python tools/convert_v1.py old.agm new.agm
```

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
