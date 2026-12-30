[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · [Changelog](../docs/CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](README.md)

# Utility scripts

These tools migrate saved models and learn initial gate values. Run them from the repository root or an unpacked source distribution.

| Script | Purpose |
| :--- | :--- |
| [`convert_v1.py`](convert_v1.py) | Recover the training token stream from a 0.1.3 `ANYGRAM1` file and refit it into a 0.2.0 `ANYGRAM2` file |
| [`reproduce_init.py`](reproduce_init.py) | [Reproduce the built-in table](#reproducing-the-built-in-table) from public data and check all 408 integers against the source |
| [`meta_init.py`](meta_init.py) | [Learn a new table](#learning-a-new-table) on your tasks and export `uint16` gate values |

## `convert_v1.py`

In 0.2.0, `AnyGram.load()` reads `ANYGRAM2` files. To migrate an `ANYGRAM1` model from 0.1.3, `convert_v1.py` maps the old file read-only and checks its header and block lengths. It reads the vocabulary size from the header, recovers documents including empty ones from block 23 using the `SEP` separator, then calls `AnyGram.fit()` and `save()` from 0.2.0.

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

### Python usage

`convert(source, target, n_threads=32)` calls `save(path)` to store the training corpus, index and all 408 calibrated gates.

```python
from tools.convert_v1 import convert

convert('old.agm', 'new.agm', n_threads=16)
```

### Compatibility

- Legacy 0.1.3 unigram-only files (`order=1`) store only token counts and do not contain the document token stream. The script rejects them with an error; refit directly from the original tokenized corpus with `AnyGram.fit()`.
- The converted `ANYGRAM2` file is equivalent to one produced by `fit()` and `save()` in 0.2.0 with the same corpus and vocabulary size.
- See [Guide §6](../docs/guide_en.md#6-saving-and-loading) and [Implementation §5](../docs/implementation_en.md#5-model-file-format).

## Reproducing the built-in table

The recipe distinguishes three sets of values:

| Name | Role |
| :--- | :--- |
| [`seed.npy`](meta/seed.npy) | Fixed starting point of the offline search. Check all 408 integers against [`kInitU16` in a pinned source snapshot](https://github.com/bojone/any-gram/blob/d7f62fc7ee3b6b0b74ca76c5df785ee7a76fb546/any_gram/_core.cpp#L3476-L3503). |
| `replay/init.npy` | The 16-bit table selected by the search. A successful replay matches all 408 entries of `kInitU16` in the current `_core.cpp`. |
| Gates for the target corpus | `fit()` decodes the built-in table and uses those values as both the starting point and the prior centers for one-pass stationary calibration. `save()` stores the 408 calibrated double-precision values. |

`reproduce_init.py` rebuilds 15 meta-training tasks and nine development tasks from public corpora, learns the initialization according to the fixed recipe and checks the output. Ordinary calls to `fit()` use the built-in table directly.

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

1. Read complete documents in the order above, skipping blank texts. For code, exclude files marked `autogenerated` and keep only records with a `license` in [`LICENSES`](reproduce_init.py). Each `range` is a half-open interval of document indices after filtering. In each domain, exclude the [main benchmark](../docs/benchmarks_en.md#11-training-and-held-out-sets) evaluation split (about 8 MB) and the next 100 MB of training data. Select documents from the rest of that domain’s 300 MB training pool. Use SHA-256 of the NFC-normalized UTF-8 bytes to remove reserved documents from any domain, then deduplicate across domains in priority order: `zh`, `en`, `code`. Sort the remaining documents by digest within each domain before applying the cut points in `tasks`.
2. Encode bytes directly or use the bundled BytePiece vocabularies (15,789 and 29,649 IDs). Each row in `bp16.tsv.gz` or `bp30.tsv.gz` contains a hex-encoded piece and its integer count, separated by a tab. IDs start at 3, reserving 0–2. Each `tasks` entry lists the encoding, Chinese/English/code boundaries and a checksum. `[a, b, c]` assigns `[a, b)` to calibration and `[b, c)` to held-out scoring. `null` omits the domain. Interleave mixed tasks by increasing document start offset in tokens within each domain, breaking ties by domain name.
3. Check the input arrays for each task. The training tasks contain 49,052,913 calibration tokens and 5,529,032 held-out tokens. The corresponding development counts are 26,127,489 and 2,873,429. `--prepare-only` stops here, leaving `replay/train/` and `replay/dev/`.
4. Run eight full-batch Adam steps with 32 threads and learning rate 0.035. Step 8 has the lowest development loss. The output is `replay/init.npy`. The reference SHA-256 over the 408 little-endian `uint16` values, excluding the `.npy` header, is `b0fc112c4d6df736dcafbf34667b9c105868118f05bb2a285efd7c88d9cbbc44`. A mismatch retains the output and reports an error. Check input hashes and versions first, then floating-point reduction order and quantization boundaries.

Use the following values to check intermediate results. Step 0 uses the fixed starting table; step 8 uses the selected quantized table. Each development task first calibrates once on its own training documents, then scores held-out BPB. The first two metrics average over orders `2, 3, 4, 5, 6, 7, inf` with equal weights. The third evaluates the unigram cache alone. Average each metric equally across the nine tasks and select the table by the sum of the three metrics.

| Step | `dev_base` | `dev_cache` | `dev_order1` |
| ---: | ---: | ---: | ---: |
| 0 | 2.49589184 | 1.84374441 | 3.65292042 |
| 8 | 2.49453423 | 1.84064507 | 3.65219420 |

## Learning a new table

Each task consists of two sets of complete documents, `train` and `valid`. The inner step runs the same leave-one-document-out calibration as `fit()` on `train`. The outer step scores `valid` using all counts from `train` (as in `bits(..., loo=-1)`) and differentiates through calibration to update the initial gates shared across tasks.

The directory determines the role of a task file: tasks in `train/` supply gradients, while those in `dev/` select the quantized table. Reserve separate documents for final evaluation. Each task can use its own vocabulary and ID mapping.

### Input format

Store one task per `.npz` file. `train` and `valid` are flat, one-dimensional token arrays with IDs in `[0, vocab_size)`. `lengths` and `valid_lengths` hold document lengths. Empty documents are allowed, but each split needs at least one token. The optional `valid_bytes` must be a positive integer counting all bytes of validation text before tokenization (UTF-8 after NFC normalization in the built-in recipe). Omitting it normalizes by token count. Use the same unit across tasks.

```python
from pathlib import Path
import numpy as np

def save_task(path, train, valid, vocab_size, valid_bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def flat(docs):
        return np.concatenate([doc for doc in docs if len(doc)])

    np.savez(path, train=flat(train), lengths=list(map(len, train)),
             valid=flat(valid), valid_lengths=list(map(len, valid)),
             vocab_size=vocab_size, valid_bytes=valid_bytes)

save_task('tasks/train/a.npz', [[0, 1, 2], [1, 2, 1]], [[0, 1, 0]], 3, 3)
save_task('tasks/dev/b.npz', [[2, 0, 2], [0, 2]], [[2, 0, 1]], 3, 3)
```

### Differentiating through one calibration step

For one task, let $`c`$ be both the starting point and prior center, $`A(c),B(c)`$ the nonnegative training attributions ($`\tilde A,\tilde B`$ in [Algorithm §2.5](../docs/algorithm_en.md#25-from-token-gradients-to-a-single-projected-fixed-point-step)), $`p`$ the projected calibrated gates, and $`L(p)`$ the held-out loss. Write $`D_j=A_j+B_j+\kappa`$ with $`\kappa=2`$ and $`r_j=(\partial L/\partial p_j)/D_j`$. The implementation sets $`r_j=0`$ when $`p_j`$ equals either bound and takes the nonnegative branch on ties in local attribution sign tests. On differentiable branches, the quotient rule gives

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

- **Starting point.** By default the search starts from the current `kInitU16`. Use `--start tools/meta/seed.npy` for the original starting point of the recipe, or supply another `uint16` table with the same layout. `--neutral` starts from exactly 0.5. The two options are mutually exclusive.
- **Objective.** The inner step uses the [joint unbounded-order and separate unigram objectives](../docs/algorithm_en.md#23-joint-leave-one-out-objective-and-centered-beta-prior). The outer step sums the three held-out losses above, weighting all tasks equally. The script prints all three components for the meta-training and development tasks at each step.
- Full-batch Adam updates the logits of the initial gates. Defaults: `--steps 8 --rate 0.035`. Meta-training uses the clipped continuous starting values. For development, first quantize with `floor(65536 * c)`. When starting from an integer table, retain the original integers for coordinates whose logits have not moved, so clipping at a bound preserves the starting point. Decode the 16-bit table as in [Algorithm §2.3](../docs/algorithm_en.md#23-joint-leave-one-out-objective-and-centered-beta-prior), then repeat calibration and scoring. Select the lowest summed development loss, including step zero. Ties favor the earlier step.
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

4. **Ship the recipe with the table.** When adopting `kInitU16`, record the actual starting point, input digests, learning rate, steps, thread count and selected table digest. For neutral initialization, replay with exactly `0.5`. Update `kSchemaTag` if the parameter layout or interpretation changes. Replay the new recipe, compare every value to the built-in table and run the full tests.
