# 在自己的语料上测量 any-gram

[English](README_en.md) · [测量方法](../docs/benchmarks.md)

安装 any-gram 和 NumPy 后，在仓库根目录运行以下 Python 示例。ID 0–3 分别表示 `a`、`b`、`c`、`ab`。训练集有两篇文档，测试集是 `abcaba`。

```python
from pathlib import Path
import numpy as np

np.savez('sample.npz', vocab_size=4,
         train_ids=np.array([3, 2, 0, 1] * 8 + [3, 2, 3], np.uint32),
         train_lens=np.array([32, 3], np.uint32), train_bytes=45,
         test_ids=np.array([3, 2, 3, 0], np.uint32),
         test_lens=np.array([4], np.uint32), test_bytes=6)
Path('rules.json').write_text('[[[3], [0, 1]]]', encoding='utf-8')
```

```shell
python benchmarks/benchmark.py sample.npz --threads 2 --rules rules.json > result.json
```

`*_ids` 是按文档拼接的一维 ID 数组，`*_lens` 是每篇的词数，两者均用 `uint32`。`*_bytes` 是每个集合分词前的总字节数。大语料可把七个字段分别保存为同名 `.npy`，把目录路径传给脚本以只读映射。省略 `--rules` 可跳过微扰；规则文件是 `[原 ID 列表, 新 ID 列表]` 的 JSON 数组。

输出 JSON 中，拟合和保存各计时一次，两种加载方式各取三次中位数（秒）。`fit_peak_rss_bytes` 和 `peak_rss_bytes` 是进程启动至拟合结束和全程的峰值驻留字节数，含输入，Linux 和 macOS 以外返回 `null`。

Cache 关、开各测一次：按 `orders` 输出留出集和训练集留一法（`loo=1`）BPB；微扰在 6 阶和无限阶各重新加载后计时，按规则顺序输出留一损失增量 `delta_bits`。单线程无限阶推理取首篇训练文档的前 32 个词（不足 32 个时取整篇），预热后取五轮中位数，每轮 200 次预测（微秒/次）、10 次生成（每次至多 128 词，按实际词数计词/秒）。
