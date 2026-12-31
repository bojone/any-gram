[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · **Tools** · [Changelog](../docs/CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](README.md)

# Utility scripts

To fit any-gram 0.2.0 to your own corpus, call `AnyGram.fit()`. It reads the initial gate values from the built-in table and runs one-pass stationary calibration on that corpus. Use the tools below to migrate an older model, reproduce the built-in table, or learn a new one.

| Task | Script | What to check |
| :--- | :--- | :--- |
| [Migrate a 0.1.3 model](#command-line-usage) | [`convert_v1.py`](convert_v1.py) | Recover the documents from `ANYGRAM1`, refit the model, and load the resulting `ANYGRAM2` file. |
| [Reproduce the built-in table](#reproducing-the-built-in-table) | [`reproduce_init.py`](reproduce_init.py) | Reconstruct the tasks from public corpora, run the fixed recipe, and compare all 408 integers with the source. |
| [Learn a new table](#learning-a-new-table) | [`meta_init.py`](meta_init.py) | Learn shared initial values on your own tasks and select a `uint16` table by development loss. |

Run the commands below from the root of the repository or an unpacked source distribution. All three scripts require NumPy. The converter looks for the native library in the source tree and builds it on demand. Learning initial values compiles a separate [native helper](meta_init.cpp). Local builds require a C++17 toolchain: GCC or Clang on Linux or macOS, or an x64 Developer Command Prompt for MSVC on Windows. Set `CXX` to select the compiler.

## `convert_v1.py`

In 0.2.0, `AnyGram.load()` reads `ANYGRAM2` files. Before migrating a 0.1.3 `ANYGRAM1` file, check that it contains the training documents. **In 0.1.3, `order=1` files store only token counts.** The converter rejects them because it cannot recover the token order or document boundaries. In this case, call `AnyGram.fit()` on the original tokenized corpus.

### Command-line usage

Choose a target path that does not yet exist. The destination filesystem must support hard links, and you must have permission to create them.

```bash
python tools/convert_v1.py old.agm new.agm
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--threads N` | `32` | Number of worker threads for refitting and saving |

The script maps the source file read-only and checks its header, layout, and block lengths. It reads `vocab_size` from the header and splits the token stream in block 23 at `SEP = vocab_size`. Two consecutive separators delimit an empty document. The script preserves document order and empty documents, then calls `fit()` from 0.2.0 with the recovered documents and original vocabulary size.

The script saves the new model in a temporary directory under the destination directory. Once the write completes, `os.link()` creates the target atomically. If the target already exists (including a dangling symbolic link) or another process creates it during conversion, the script reports an error and leaves that entry intact. It cleans up the temporary directory on success or error.

### Python usage

You can also call `convert(source, target, n_threads=32)`. Choose either interface. If you have already run the command above, use a different target path.

```python
from tools.convert_v1 import convert

convert('old.agm', 'new.agm', n_threads=16)
```

### Compatibility

`save(path)` stores the training corpus, index, and all 408 calibrated gates in double precision. The result is equivalent to calling `fit()` and `save()` directly in 0.2.0 with the same documents and vocabulary size. Continue to encode text with the original tokenizer and ID mapping.

Import the class with `from any_gram import AnyGram`, then use `with AnyGram.load('new.agm', verify=True) as lm:` to load and verify the file. Inside the `with` block, compare `lm.vocab_size` and `lm.total_tokens` with the original corpus records. See [Guide §6](../docs/guide_en.md#6-saving-and-loading) and [Implementation §5](../docs/implementation_en.md#5-model-file-format).

## Reproducing the built-in table

`reproduce_init.py` reconstructs 15 meta-training tasks and 9 development tasks from public corpora. The meta-training tasks supply gradients; the development tasks determine which table to keep. When checking the results, distinguish the starting table, the selected table, and the gates stored in a fitted model:

| Values | Source and use |
| :--- | :--- |
| [`seed.npy`](meta/seed.npy) | Fixed starting point for the offline search. Compare all 408 integers with [`kInitU16` in a pinned source snapshot](https://github.com/bojone/any-gram/blob/d7f62fc7ee3b6b0b74ca76c5df785ee7a76fb546/any_gram/_core.cpp#L3476-L3503). |
| `replay/init.npy` | The 16-bit table selected on the development tasks. A successful replay matches all 408 entries of `kInitU16` in the current `any_gram/_core.cpp`. |
| Gates for the target corpus | `fit()` decodes the built-in table and uses the values as both the starting point for attribution and the prior centers. `save()` stores the 408 double-precision values obtained by one-pass stationary calibration on this corpus. |

### Running the recipe

The reference environment uses Linux x86-64, GCC 11.4, and Python 3.12.2 (Unicode 15.0.0). Allow about 825 MB for the raw shards and 335 MB for the tasks. Use a new output path for `replay/`. Install the dependencies, then choose either `--download` or `--raw`:

```bash
python -m pip install numpy==2.5.5 bytepiece==1.0.1 pyarrow==27.0.0 huggingface_hub
python tools/reproduce_init.py replay --download
```

If you have the shards locally, replace the second command with `python tools/reproduce_init.py replay --raw /path/to/raw`. The table gives the paths relative to that directory in reading order. The [recipe](meta/recipe.json) pins dataset revisions, SHA-256 digests for each shard, and document ranges for each domain.

| Dataset | Relative paths in reading order | `range` after filtering |
| :--- | :--- | :--- |
| [Chinese Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.zh) | `20231101.zh/train-00002-of-00006.parquet`, `20231101.zh/train-00001-of-00006.parquet` | `[125039, 271900)` |
| [English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en) | `20231101.en/train-00028-of-00041.parquet` | `[47974, 148455)` |
| [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean/tree/35a59fb025bc0a102f7d96eac09d145b896d487b) | `file-000000000001.json.gz` | `[10925, 31033)` |

To reconstruct and verify the tasks only, add `--prepare-only`. The script stops after writing `replay/train/` and `replay/dev/`. For a subsequent full replay, run the full command with a new output path.

### Data and checks

**1. Filter whole documents.** The script checks the SHA-256 digest of each raw shard before reading it in the order above. It skips blank texts. For code, it also excludes files marked `autogenerated` and keeps only records whose `license` appears in [`LICENSES`](reproduce_init.py). Each domain uses zero-based document indices and a half-open `range`. The documents before the start of the range are the evaluation split (about 8 MB) and the next 100 MB of training data reserved for the [main benchmark](../docs/benchmarks_en.md#11-training-and-held-out-sets). Candidates come from the rest of that domain’s 300 MB training pool.

**2. Deduplicate and split.** Normalize each document to NFC, encode it as UTF-8, and compute SHA-256 over the entire byte string. First exclude documents matching a reserved digest from any domain. Then deduplicate in priority order: `zh`, `en`, `code`. Sort the remaining documents by digest within each domain. Each `tasks` entry lists the encoding, the cut points for Chinese, English, and code, and the task digest, in that order. The cut points `[a, b, c]` assign `[a, b)` to inner calibration and `[b, c)` to outer held-out scoring. A `null` entry omits that domain.

**3. Encode and interleave.** Use bytes directly as IDs (vocabulary size 256) or one of the bundled BytePiece vocabularies, `bp16.tsv.gz` and `bp30.tsv.gz` (15,789 and 29,649 IDs, respectively). The script checks the SHA-256 digest of each decompressed TSV. Each row contains a hex-encoded piece and its integer count, separated by a tab. IDs start at 3, with 0–2 reserved. For mixed tasks, interleave each split separately: sort documents by their starting token offset within their domain and split, breaking ties by domain name.

**4. Verify the tasks.** Compute one SHA-256 digest over `train`, `lengths`, `valid`, `valid_lengths`, `vocab_size`, and `valid_bytes`, in that order. For each field, feed the digest the element count as an 8-byte little-endian integer, followed by the data as little-endian `uint32` values. Check the token totals against the table below:

| Directory | Tasks | Calibration tokens | Held-out tokens |
| :--- | ---: | ---: | ---: |
| `replay/train/` | 15 | 49,052,913 | 5,529,032 |
| `replay/dev/` | 9 | 26,127,489 | 2,873,429 |

**5. Search and verify the integer table.** The recipe runs 8 full-batch Adam updates with 32 threads and a learning rate of 0.035. Step 0 evaluates the fixed starting table. In the reference run, step 8 has the lowest summed development loss. Each column below reports BPB averaged equally over the development tasks, each scored after its own calibration step. See [Inner calibration and outer scoring](#inner-calibration-and-outer-scoring) for the orders and cache settings.

| Step | `dev_base` | `dev_cache` | `dev_order1` |
| ---: | ---: | ---: | ---: |
| 0 | 2.49589184 | 1.84374441 | 3.65292042 |
| 8 | 2.49453423 | 1.84064507 | 3.65219420 |

For both tables, compute SHA-256 over the contiguous bytes of the 408 little-endian `uint16` values, excluding the `.npy` header:

| File | SHA-256 |
| :--- | :--- |
| `tools/meta/seed.npy` | `f87700e23cefb42ef45455defeaa79672c6c5db2180df83a76e4f121e303cd8b` |
| `replay/init.npy` | `b0fc112c4d6df736dcafbf34667b9c105868118f05bb2a285efd7c88d9cbbc44` |

The script checks the seed before preparing the tasks. After the search, it writes `replay/init.npy`, checks the digest, and compares every integer with the source. The final line of the reference run starts with `Step 8: all 408 gates match kInitU16.` If output verification fails, the script keeps the result and reports an error. Check input digests and software versions first, then floating-point reduction order and quantization boundaries.

## Learning a new table

`meta_init.py` learns a starting point shared across tasks. The data has two levels of partitioning:

- **Across tasks, directories determine the role of each task.** Tasks in `train/` supply gradients. Tasks in `dev/` serve only to select the table. Use separate directories with at least one `.npz` file each. Reserve a separate set of documents for final evaluation.
- **Within a task, documents determine the two splits.** Each `.npz` contains its own `train` split for calibration and `valid` split for scoring. Both splits must use the same ID mapping. Different tasks may use different vocabularies.

### Input format

| Field | Requirements |
| :--- | :--- |
| `vocab_size` | An integer satisfying `0 < vocab_size < 2**23` |
| `train`, `valid` | Flat one-dimensional integer arrays with IDs in `[0, vocab_size)`. Each split must contain at least one token. |
| `lengths`, `valid_lengths` | One-dimensional integer arrays of document lengths in input order. Each length must be in `[0, 2**32)`. The lengths must sum to the token count of the corresponding split. Use 0 for an empty document. |
| `valid_bytes` (optional) | A positive integer counting all bytes of held-out text before tokenization. The built-in recipe counts UTF-8 bytes after NFC normalization. Omit this field to normalize by the number of held-out tokens. |

Use the same unit across all tasks. In this minimal example, each token represents one byte, so both held-out splits have `valid_bytes` equal to 3.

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

### Training and export

Choose a new `.npy` file in an existing directory. For the example above, run:

```bash
python tools/meta_init.py tasks/train tasks/dev init.npy --threads 1
```

| Option | Default | Purpose |
| :--- | :--- | :--- |
| `--start PATH` | `kInitU16` in the current source | Supply a one-dimensional `uint16` table with the same layout. Use `--start tools/meta/seed.npy` for the original starting point of the recipe. |
| `--neutral` | Off | Start from exactly `0.5`. Mutually exclusive with `--start`. |
| `--steps N` | `8` | Number of Adam updates, a positive integer. Step 0 is also a candidate for selection. |
| `--rate R` | `0.035` | A positive, finite learning rate. |
| `--threads N` | `1` | Number of threads, from 1 to 256. One thread makes results easier to reproduce. Parallel reductions may affect the last digits. |

`meta_init.cpp` includes `_core.cpp` directly. The script aggregates tasks in filename order within each directory. It keeps all training indexes in memory for reuse, so peak memory grows with the total size of the tasks. Each step prints three loss columns for meta-training and three for development. At the end, check `Best step`, the saved `.npy` file, and the printed definition of `kInitU16`. The runtime uses the table compiled into `any_gram/_core.cpp`. To adopt the new table, replace that definition with the exported array and rebuild the native library.

### Inner calibration and outer scoring

**Inner step: fit the gates for one task.** Run the same leave-one-document-out calibration as `fit()` on the task’s `train` split. When predicting a document, exclude the whole document from the base counts. The document prefix cache sees only the part of that document already read. The unbounded-order objective jointly calibrates 84 base gates and 313 higher-order cache gates. A separate unigram objective calibrates the other 11 cache gates. Both groups use the shared starting values as prior centers and take one simultaneous projected step. See [Algorithm §2.3](../docs/algorithm_en.md#23-joint-leave-one-out-objective-and-centered-beta-prior).

**Outer step: measure predictive performance after calibration.** Keep the calibrated gates fixed and score `valid` using all counts from `train`, as in `bits(..., loo=-1)`. The cache starts empty for each held-out document. Each loss counts only prediction bits. Divide by `valid_bytes` for BPB, or by the number of held-out tokens for bits per token if the field is absent.

| Meta-training | Development | Prediction path | Orders and weights |
| :--- | :--- | :--- | :--- |
| `base` | `dev_base` | Base, `cache=False` | Unweighted mean over the seven orders `2, 3, 4, 5, 6, 7, inf` |
| `cache` | `dev_cache` | Base plus document prefix cache, `cache=True` | Same mean, with `inf` denoting unbounded order |
| `order1` | `dev_order1` | Empirical unigram distribution plus unigram document prefix cache, `cache=True` | `order=1` alone |

Each task’s loss is the sum of the three components. Meta-training and development each average their tasks with equal weights, so a large task and a small one contribute equally to the mean. The `cache` column reports the full cost with the cache enabled. Subtract it from `base` to measure the savings.

### Differentiating through one calibration step

For one meta-training task, let $`c`$ be the continuous starting values, $`p`$ the calibrated gates, and $`L(p)`$ the held-out loss. At the starting point, the two nonnegative attributions in [Algorithm §2.5](../docs/algorithm_en.md#25-from-token-gradients-to-a-single-projected-fixed-point-step) are $`\tilde A(c),\tilde B(c)`$. Abbreviate them as $`A(c),B(c)`$. Let $`\Pi_j`$ project onto $`[\varepsilon_j,1-\varepsilon_j]`$. One-pass stationary calibration computes

$$
D_j=A_j(c)+B_j(c)+\kappa,\qquad
p_j=\Pi_j\left(\frac{B_j(c)+\kappa c_j}{D_j}\right),\qquad \kappa=2.
$$

The starting point $`c`$ determines the attributions and sets the mode of the centered Beta prior. Both paths contribute to the derivative. We differentiate the single step actually taken; the resulting point can still have a nonzero stationarity residual.

**Interior of the projection interval.** Fix the counts, bins, matching paths, and attribution branches. Where the held-out loss and attributions are differentiable and the quotient lies strictly inside the interval before projection, the quotient rule gives

$$
D_j\thinspace\mathrm d p_j=\kappa\thinspace\mathrm d c_j+(1-p_j)\thinspace\mathrm d B_j-p_j\thinspace\mathrm d A_j.
$$

In the interior, set $`r_j=(\partial L/\partial p_j)/D_j`$. If $`p_j`$ lies on either bound, the implementation sets $`r_j=0`$, including when the unprojected quotient equals the bound exactly. Summing the contributions across coordinates gives

$$
\nabla_c L = \kappa r + \nabla_c \sum_j \bigl[\beta_j B_j(c) - \alpha_j A_j(c)\bigr],
\qquad \alpha_j=r_j p_j,\quad \beta_j=r_j(1-p_j).
$$

Hold $`\alpha,\beta`$ fixed when differentiating on the right. The first term comes from the prior center; the second captures how the attributions change with the starting point. `meta_init.cpp` computes the second term in one extra pass over the training data. For each token, it propagates a probability and one directional derivative through the gates, then differentiates in reverse order.

**Branches and boundaries.** A shared parameter can have opposite local attribution signs in different layers. The implementation tests the sign at each occurrence, taking the nonnegative branch on ties. Implicit uniform intervals use the same geometric tail attribution as calibration. For higher-order held-out scoring, a token contributes to the gradient of the bit cost only when its probability satisfies $`10^{-300}\lt P\lt1`$. Check derivatives with central differences on smooth branches and one-sided differences along the selected branch at sign changes.

### Continuous starting values, Adam updates, and table selection

At each step, both sets of tasks start from the same logits $`z`$. Meta-training tasks use continuous initial values. Development tasks use values decoded from the quantized table. Each task recalibrates and scores on its own documents.

**Continuous starting values.** Let $`s_j`$ be the starting probability decoded from the seed table, or `0.5` with `--neutral`. Initialize $`z_{0,j}=\ln(s_j/(1-s_j))`$. At each step, set $`u_j=1/(1+\exp(-z_j))`$ and $`c_j=\Pi_j(u_j)`$. If a logit still equals its initial value, the script uses the starting probability directly for $`u_j`$. This avoids rounding a boundary seed outside its interval on a logit round trip. Let $`g`$ be the gradient from the previous section averaged over the meta-training tasks. Adam receives the gradient

$$
h_j=g_j\thinspace u_j(1-u_j)\thinspace\mathbf{1}[u_j=c_j].
$$

This projection acts on the **starting value**. It blocks the gradient outside the interval and passes it through at the boundary. The projection of the **calibrated value** in the previous section uses a zero derivative at the boundary.

**Full-batch Adam.** Initialize $`m_0=v_0=0`$. Update $`t`$ uses the full-batch gradient $`h`$ from step $`t-1`$. All operations below are elementwise, with learning rate $`\rho`$:

$$
\begin{aligned}
m_t &= 0.9m_{t-1}+0.1h,\qquad v_t=0.999v_{t-1}+0.001h^2, \\
z_t &= z_{t-1}-\rho\frac{m_t/(1-0.9^t)}{\sqrt{v_t/(1-0.999^t)}+10^{-8}}.
\end{aligned}
$$

**Quantization and selection.** Form the 16-bit integers with `floor(65536 * c)`, then project the bin midpoints as in [Algorithm §2.3](../docs/algorithm_en.md#23-joint-leave-one-out-objective-and-centered-beta-prior):

$$
Q_j=\lfloor65536c_j\rfloor,\qquad
c_j^{\mathrm{dev}}=\Pi_j\left(\frac{Q_j+0.5}{65536}\right).
$$

When starting from an integer table, keep the original integer wherever the logit still equals its initial value. For example, base coordinate 0 has a lower bound of $`10^{-4}`$. Decoding the integer `0` projects it to that bound; quantizing the result directly would give `6`. The integers `0` and `6` decode to the same gate value but have different byte representations. Keeping the original integer recovers the entire starting table at step 0. With `--neutral`, the continuous start is exactly `0.5`, and the step 0 development table contains `32768` in every entry.

Development tasks evaluate only $`c^{\mathrm{dev}}`$. Gradients flow through the continuous path alone. The script compares the sum of the three development columns at step 0 and after each update. It keeps the table with the lowest sum, breaking ties in favor of the earlier step.

### Updating the table after a model extension

For a different corpus or tokenizer, supply new tasks in the format above. When adding gates, changing bins, or revising the calibration rule, follow these steps:

1. **Align parameters and forward computation.** Update the gate layout, constraints, and calibration logic in `_core.cpp`. `meta_init.py` reads the dimension through `meta_size()` in C++. Map retained coordinates by meaning and initialize new entries to `32768` (near 0.5). Use `--neutral` for a fresh search.
2. **Align derivatives.** Cover new prediction paths in `heldout` in `meta_init.cpp` and implement the corresponding attribution derivatives in `Tape` and `pullback`. Check normalization for each independent objective and the update in `evaluate`. Extend `test_meta_init_one_step_and_pullback` in `tests/test_any_gram.py` to check `fit()`, held-out scoring, central differences for every parameter group, and one-sided differences at sign changes. For multi-step calibration, differentiate through every step.
3. **Fix tasks and compare starting points.** Reuse the two directories generated by `reproduce_init.py --prepare-only` to compare a neutral start with the mapped seed in `mapped.npy`. After selection, use separate evaluation data to check BPB across orders and both cache settings, and compare fast perturbation estimates with refitted results.

```bash
python tools/meta_init.py replay/train replay/dev neutral.npy --neutral --threads 32
python tools/meta_init.py replay/train replay/dev warm.npy --start mapped.npy --threads 32
```

4. **Ship the recipe with the table.** When adopting `kInitU16`, record the actual starting point, input digests, learning rate, step count, thread count, and selected table digest. For a neutral start, replay with exactly `0.5`. Update `kSchemaTag` if the parameter layout or interpretation changes. Replay the new recipe, compare every value with the built-in table, and run the full tests.
