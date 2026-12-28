[Home](../README_en.md) · [Guide](../docs/guide_en.md) · [Algorithm](../docs/algorithm_en.md) · [Perturbation](../docs/perturbation_en.md) · [Implementation](../docs/implementation_en.md) · [Benchmarks](../docs/benchmarks_en.md) · [Comparison](../docs/distinction_en.md) · [Changelog](../docs/CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](README.md)

# Utility scripts

This directory holds standalone helper scripts decoupled from the core library.

| Script | Purpose |
| :--- | :--- |
| [`convert_v1.py`](convert_v1.py) | Recover the training token stream from a 0.1.3 `ANYGRAM1` file and refit it into a 0.2.0 `ANYGRAM2` file |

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
