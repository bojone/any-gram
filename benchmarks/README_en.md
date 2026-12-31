# Benchmark any-gram on your corpus

[中文](README.md) · [Measurement details](../docs/benchmarks_en.md)

Install any-gram and NumPy, then run this Python example from the repository root. IDs 0–3 represent `a`, `b`, `c`, `ab`. There are two training documents and one test document, `abcaba`.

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

Use flat `uint32` arrays for concatenated token IDs (`*_ids`) and per-document token counts (`*_lens`). Each `*_bytes` is the original byte count of the entire split before tokenization. For read-only memory mapping, save each of the seven fields as a separate `.npy` file named after the field and pass the directory instead. Omit `--rules` to skip perturbations. The rules file is a JSON array of `[old_ids, new_ids]` pairs.

The JSON reports one fit and save and the median of three loads per verification mode, in seconds. `fit_peak_rss_bytes` and `peak_rss_bytes` measure peak resident bytes since process start through fit and through the whole run respectively, including inputs. Both are `null` outside Linux and macOS.

With Cache off and on, read held-out and leave-one-out training BPB (`loo=1`) in `orders` order. Each timed leave-one-document-out `delta_bits` batch (orders 6 and infinity) uses a fresh load and returns values in rule order. Single-threaded infinite-order inference uses the first 32 tokens of the first training document, or the whole document if shorter. After warmup, take the median of five rounds of 200 predictions (µs/call) and ten generations (up to 128 tokens each, actual tokens/s).
