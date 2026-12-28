[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · [Changelog](../docs/CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](README.md)

# Utility scripts

These tools migrate saved models and learn initial gate values. Run them from the repository root or an unpacked source distribution.

| Script | Purpose |
| :--- | :--- |
| [`convert_v1.py`](convert_v1.py) | Recover the training token stream from a 0.1.3 `ANYGRAM1` file and refit it into a 0.2.0 `ANYGRAM2` file |
| [`reproduce_init.py`](reproduce_init.py) | [Reproduce the built-in table](#reproducing-the-built-in-table) from public data and check all 408 integers against the source |
| [`meta_init.py`](meta_init.py) | [Learn a new table](#learning-a-new-table) on your tasks and export `uint16` gate values |

## `convert_v1.py`

`AnyGram.load()` in 0.2.0 reads only the `ANYGRAM2` format and does not load 0.1.3 `ANYGRAM1` files directly. `convert_v1.py` opens the legacy file with a read-only memory map, validates its header and block sizes, decodes the `SEP`-delimited token stream from block 23 (preserving empty documents) together with the vocabulary size, and calls 0.2.0 `AnyGram.fit()` to rebuild and save a fresh `ANYGRAM2` model.

### Command-line usage

Run from the root of the repository or unpacked source distribution and specify a target path that does not yet exist:

```bash
python tools/convert_v1.py old.agm new.agm
```

The destination filesystem must support hard links, and you must have permission to create them. The converter reads the source without modifying it and saves the new model in a temporary directory under the destination directory. It then calls `os.link()` to create the target atomically. If the target already exists (including a dangling symbolic link) or another process creates it during conversion, the converter reports an error and leaves that entry intact. It cleans up the temporary directory on success or error.

Options:

| Option | Default | Description |
| :--- | :--- | :--- |
| `--threads N` | `32` | Number of worker threads used for refitting and saving |
| `--no-cache` | off | Pass `cache=False` to `save()` to omit the document-prefix cache parameters |

By default the converter saves the base model and the document-prefix cache parameters. To save only the base model, run:

```bash
python tools/convert_v1.py old.agm new_base.agm --threads 16 --no-cache
```

### Python usage

`convert(source, target, n_threads=32, cache=None)` passes `cache` to `save()`. If the cache parameters are omitted, the loaded model recalibrates them from the stored corpus when first needed.

```python
from tools.convert_v1 import convert

convert('old.agm', 'new.agm', n_threads=16)
```

### Compatibility

- Legacy 0.1.3 unigram-only files (`order=1`) store only token counts and do not contain the document token stream. The script rejects them with an error; refit directly from the original tokenized corpus with `AnyGram.fit()`.
- The converted `ANYGRAM2` file is equivalent to one produced by `fit()` and `save()` in 0.2.0 with the same corpus, vocabulary size, and save options.
- See [Guide §6](../docs/guide_en.md#6-saving-and-loading) and [Implementation §5](../docs/implementation_en.md#5-model-file-format).

## Reproducing the built-in table

`fit()` starts from the built-in table and calibrates once on the target corpus. Learning that table is a separate offline task. `reproduce_init.py` starts from a fixed [input table](meta/seed.npy), rebuilds 15 meta-training and 9 development tasks, optimizes the starting values again and compares every entry to `kInitU16` in `_core.cpp`. `seed.npy` contains the optimizer's starting coordinates. All 408 integers can be checked against [`kInitU16` in a pinned source snapshot](https://github.com/bojone/any-gram/blob/d7f62fc7ee3b6b0b74ca76c5df785ee7a76fb546/any_gram/_core.cpp#L3476-L3503). For an independent search starting from 0.5, use `--neutral` below.

### Running the recipe

The reference environment uses Linux x86-64, GCC 11.4 and Python 3.12.2 (Unicode 15.0.0). The following dependencies reconstruct the public data and tokenization. Allow about 825 MB for raw shards and 335 MB for tasks. Use a new output directory.

```bash
python -m pip install numpy==2.5.5 bytepiece==1.0.1 pyarrow==27.0.0 huggingface_hub
python tools/reproduce_init.py replay --download
```

For local shards, run `python tools/reproduce_init.py replay --raw /path/to/raw`. Place the files under `raw/` at the relative paths below. The [recipe](meta/recipe.json) pins the revisions and SHA-256 digests.

| Dataset | Relative paths in reading order |
| :--- | :--- |
| [Chinese Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh) | `20231101.zh/train-00002-of-00006.parquet`, `20231101.zh/train-00001-of-00006.parquet` |
| [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en) | `20231101.en/train-00028-of-00041.parquet` |
| [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean/tree/35a59fb025bc0a102f7d96eac09d145b896d487b) | `file-000000000001.json.gz` |

### Data and checks

1. Read whole documents in [benchmark](../docs/benchmarks_en.md#11-training-and-held-out-sets) order with the same filters. Within each domain, exclude the first roughly 8 MB of evaluation data and the next roughly 100 MB of training data. Use the rest of that domain's 300 MB training pool. The `range` entries fix half-open document ranges after filtering. Deduplicate whole NFC-normalized UTF-8 documents by SHA-256, applying exclusions across domains. Sort remaining documents by digest within each domain.
2. Encode bytes directly or use the bundled BytePiece vocabularies (15,789 and 29,649 IDs). Each row in `bp16.tsv.gz` or `bp30.tsv.gz` contains a hex-encoded piece and its integer count, separated by a tab. IDs start at 3, reserving 0–2. Each `tasks` entry lists the encoding, Chinese/English/code boundaries and a checksum. `[a, b, c]` assigns `[a, b)` to calibration and `[b, c)` to held-out scoring. `null` omits the domain. Interleave mixed tasks by increasing document start offset in tokens within each domain, breaking ties by domain name.
3. Check the input arrays for each task. The training tasks contain 49,052,913 calibration tokens and 5,529,032 held-out tokens. The corresponding development counts are 26,127,489 and 2,873,429. `--prepare-only` stops here, leaving `replay/train/` and `replay/dev/`.
4. Run eight full-batch Adam steps with 32 threads and learning rate 0.035. Step 8 has the lowest development loss. The output is `replay/init.npy`. The reference SHA-256 over the 408 little-endian `uint16` values, excluding the `.npy` header, is `b0fc112c4d6df736dcafbf34667b9c105868118f05bb2a285efd7c88d9cbbc44`. A mismatch retains the output and reports an error. Check input hashes and versions first, then floating-point reduction order and quantization boundaries.

## Learning a new table

Each task has two sets of whole documents. The inner step performs the same leave-one-document-out calibration as `fit()` on `train`. The outer step scores `valid` with the resulting gates and differentiates through calibration to update the 408 shared initial values. Tasks in `train/` supply gradients; independent tasks in `dev/` select the quantized table. Reserve separate documents for final evaluation. Tasks can use different vocabularies and arbitrary token ID encodings.

### Input format

Store one task per `.npz` file. `train` and `valid` are flat, one-dimensional token arrays with IDs in `[0, vocab_size)`. `lengths` and `valid_lengths` hold document lengths. Empty documents are allowed, but each split needs at least one token. The optional `valid_bytes` is the total original byte count of the validation documents. Omitting it normalizes by token count. Use the same unit across tasks.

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

### Differentiating through one calibration step

For one task, let $`c`$ be both the starting point and prior center, $`A(c),B(c)`$ the nonnegative training attributions, $`p`$ the projected calibrated gates, and $`L(p)`$ the held-out loss. Write $`D_j=A_j+B_j+\kappa`$ and $`r_j=(\partial L/\partial p_j)/D_j`$, setting $`r_j=0`$ where the projection clips the update. The quotient rule gives

$$
\nabla_c L = \kappa r + \nabla_c \sum_j \bigl[\beta_j B_j(c) - \alpha_j A_j(c)\bigr],
\qquad \alpha_j=r_j p_j,\quad \beta_j=r_j(1-p_j).
$$

Hold $`\alpha,\beta`$ fixed on the right. The first term comes from the prior center and the second from the dependence of the attributions on the starting point. `meta_init.cpp` evaluates the second term in one additional training pass: for each token, propagate a probability and one directional derivative through the gates, then differentiate in reverse order. The same parameter can have opposite attribution signs in different layers, so the direction is chosen per occurrence. Long implicit intervals retain the geometric tail attribution used in calibration.

### Training and export

```bash
python tools/meta_init.py tasks/train tasks/dev init.npy --threads 1
```

The script uses NumPy and a C++17 compiler (set `CXX` to override it). The [native helper](meta_init.cpp) includes `_core.cpp` and builds only when the tool runs. Each training index stays in memory for reuse, so peak memory grows with total task size. Tasks are reduced in filename order. One thread favors reproducibility; parallel reductions may affect the last digits.

- The default continues from `kInitU16` in the source. Supply a `uint16` table matching the gate layout with `--start seed.npy`, or start every coordinate at 0.5 with `--neutral`. These options are mutually exclusive.
- The inner unbounded joint objective and separate unigram objective are defined in [Algorithm §2.5](../docs/algorithm_en.md#25-from-token-gradients-to-a-single-projected-fixed-point-step). For the outer objective, use one representative per base order group: `2, 3, 4, 5, 6, 7, inf`. Sum the mean held-out loss across these orders for Base, the corresponding mean with caching enabled, and the unigram cache loss. Average over tasks. The script prints the three components at each step.
- Full-batch Adam updates the logits of the initial gates. Defaults: `--steps 8 --rate 0.035`. At every step, quantize to 16 bits and repeat calibration and scoring on the development tasks. Select the lowest summed development loss, including step zero. Ties favor the earlier step.
- Specify a new `.npy` output path. The script also prints a replacement definition of `kInitU16` for `any_gram/_core.cpp`. The runtime uses only the built-in table.

### Updating the table after a model extension

For a different corpus or tokenizer, supply new tasks in the format above. For new gates, different bins or a revised calibration rule, use the following procedure:

1. **Align parameters and prediction.** Update the gate layout, constraints and calibration in `_core.cpp`. `meta_init.py` reads the dimension through `meta_size()` in C++. Preserve coordinates with the same meaning, and initialize new ones to `32768` (near 0.5). Map reordered coordinates by meaning. Use `--neutral` for a fresh search.
2. **Align derivatives.** Cover new prediction paths in `heldout` in `meta_init.cpp` and implement the corresponding attribution derivatives in `Tape` and `pullback`. Check normalization across independent objectives and the one-step update in `evaluate`. Extend `test_meta_init_one_step_and_pullback` in `tests/test_any_gram.py` to check `fit()`, held-out scoring and central differences for every parameter group. A multi-step calibration requires differentiating through every step.
3. **Fix tasks and compare starting points.** Reuse the two directories generated by `reproduce_init.py --prepare-only` to compare a neutral start with a mapped seed. After fitting and selection, check BPB across orders, both cache settings and fast versus refitted perturbations on separate evaluation data.

```bash
python tools/meta_init.py replay/train replay/dev neutral.npy --neutral --threads 32
python tools/meta_init.py replay/train replay/dev warm.npy --start mapped.npy --threads 32
```

4. **Ship the recipe with the table.** When adopting `kInitU16`, record the actual starting point, input digests, learning rate, steps, thread count and selected table digest. For neutral initialization, replay with exactly `0.5`. Update `kSchemaTag` so lazy cache calibration uses the same prior. Replay the new recipe, compare every value to the built-in table and run the full tests.
