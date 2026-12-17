<div align="center">

<img src="https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/banner.svg" alt="any-gram — Any-Order Modified Kneser-Ney Language Models up to Infinity" width="860"/>

<p align="center">
  <a href="https://pypi.org/project/any-gram/"><img src="https://img.shields.io/badge/PyPI-v0.1.3-6D28D9?style=flat-square&labelColor=334155" alt="PyPI v0.1.3"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.8%2B-D97706?style=flat-square&labelColor=334155" alt="Python 3.8+"/></a>
  <a href="https://github.com/bojone/any-gram/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-64748B?style=flat-square&labelColor=334155" alt="Apache-2.0"/></a>
</p>

<p align="center">
  <a href="https://github.com/bojone/any-gram/blob/main/README.md">简体中文</a> · <strong>English</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md">Distinction</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/guide_en.md">User Guide</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md">Algorithm</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/implementation_en.md">Implementation</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md">Benchmarks</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md">Changelog</a> ·
  <a href="https://github.com/bojone/any-gram/blob/main/tests/README_en.md">Test Suite</a>
</p>

</div>

any-gram is a unified **any-order Modified Kneser-Ney (MKN) language model** library: a **single mathematical definition and a single index** support every order $`1 \le n \le \infty`$, building its exact repeat-only suffix automaton in parallel in $`O(N)`$ linear space via suffix-automaton / suffix-tree duality with a pure C++17 core and `numpy` as the sole runtime dependency.

> **What's new (`v0.1.3`)**
> - **OS-backed large allocator (`BigAlloc`)**: Large arrays ($`\ge 1`$ MiB) allocate via `mmap` / `VirtualAlloc` + Linux Transparent Huge Pages and return freed pages directly to the kernel, cutting 900 MB flat-fit peak RSS by **14.5%** (6.82 → **5.83 GB**), 10 GB default fit + save by **7.0%** (122.6 → **114.0 s**), and 10 GB flat fit by **14.2%** (110.7 → **94.9 s**) with zero RSS retention across repeated fit/free cycles.
> - **Zero-copy `int32` token input**: Accepts contiguous `int32` token arrays directly (matching BytePiece `encode_batch_flat`), with bit-equivalent scores across all orders (see [Changelog](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md)).
> - **Scope**: Built for single-node in-memory parallel construction on **tens to hundreds of GB** of corpora (full-order tokenizer BPB benchmarking and unbounded statistical LM research); its per-first-token bucket decomposition naturally extends toward external-memory sharded construction if needed.

## Key Features

- **Strictly unified across orders**: Finite $`n`$ and $`n \to \infty`$ share the exact same Shrinkage-MKN definition—per-order Chen & Goodman discounts shrink smoothly toward a corpus-wide prior by effective sample size and are capped above by that prior, eliminating high-order Good-Turing degeneration ($`D_1 \to 1`$). MKN-$`n`$ converges **exactly** to the $`\infty`$-gram model once $`n - 1`$ exceeds the longest matched history suffix.
- **Fit once, query any order**: The global prior, continuation discounts, and repeat-only suffix automaton depend only on the corpus. Train `AnyGram(order='inf')` once and call `score(docs, order=n)` for any finite $`n`$—**bit-identical** to fitting an $`n`$-gram model separately.
- **Zero-retrain document-level LOO & anti-contamination scoring**: Without adding a single byte to the `.agm` format, `score / scores / bpb / ppl` accept a unified numeric `loo` parameter (default `-1.0`; negative disables LOO, `[0, 1]` sets the overlap threshold): `loo=1` deducts exact counts, $`c^\ast`$, and backoff weights only on 100%-matched training documents (matching brute-force leave-one-doc-out retraining to $`\lt 10^{-12}`$ per token under fixed discounts while becoming a no-op on clean test documents); any $`\tau \in [0, 1]`$ (e.g. `0.5`) deducts the closest training document whenever unique-span union coverage reaches $`\tau`$ (`loo=0` always deducts the closest matching training document).
- **Full-prefix geometric document cache (`cache`)**: Works on any existing `.agm` model with zero retraining and zero format changes; `score / scores / bpb / ppl / next_probs / generate / score_delete_words` accept `cache` (default `-1.0`; negative disables cache, `[0, 1]` sets the geometric decay $`\beta`$, e.g. `0.995`), tracking full-prefix token counts and decayed distinct count $`S_t`$ in $`O(1)`$/token without window truncation via a Dirichlet–Witten-Bell posterior predictive with prior concentration $`S_t / b(h)`$ (no calibration hyperparameters, strictly normalized). Composable with `loo`, deletion perturbation, and any order ($`1 \le n \le \infty`$); on the 900 MB mixed held-out set, `cache=0.995` reduces BPB by **8.2%–16.5%** across all orders (**-0.1366 BPB** at $`n = \infty`$, **-0.2063 BPB** on code).
- **Exact smoothed unbounded probabilities**: Raw infini-gram assigns zero probability to 56–59% of tokens on deduplicated held-out sets; `any-gram` produces strictly normalized positive probabilities at every order, with built-in `ppl`, `bpb`, `next_probs`, and `generate`.
- **Parallel build, fast streaming scoring & lossless succinct storage**: Linear-space multi-core construction builds and saves the 900 MB (100k) model in **7.2 s / 6.69 GB RAM** (82–117× faster than KenLM-6 and 29× faster than official infini-gram's unsmoothed SA indexer); $`O(1)`$ interval-skipping backoff delivers **hundreds of MB/s** at 32 threads; single-file `.agm` uses only **12–17 B/token** (~1.4× empirical Shannon entropy lower bound) with millisecond zero-copy `mmap` loading, or `unpack=True` for maximum throughput.

## Algorithm Overview

Interpolated MKN uses raw counts only at the top order and left-continuation counts $`c^\ast`$ everywhere below, so the counting limit as $`n \to \infty`$ is well-defined; the only obstacle is that high-order Good-Turing discounts degenerate to $`1`$ as singletons dominate. `any-gram` introduces **Shrinkage-MKN**, shrinking per-order Chen & Goodman discounts toward a corpus-wide prior $`\bar{D}`$ by effective sample size and capping them at that prior so that finite orders and $`n \to \infty`$ share one exact definition. Exploiting **suffix-automaton / suffix-tree duality**, a parallel reversed suffix array and suffix tree yield all repeated states and exact $`c^\ast`$ directly, parallel virtual-tree Weiner links build all forward transitions, and the non-longest-suffix lemma plus telescoping products skip entire backoff intervals in $`O(1)`$. See [Algorithm](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md) and [Distinction](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md).

## Installation

```bash
pip install any-gram
```

Or install from GitHub source:

```bash
pip install git+https://github.com/bojone/any-gram.git
```

You can also import directly from a source checkout (`any_gram/_core.cpp` is compiled automatically on first import).

## Quickstart

```python
from any_gram import AnyGram

train_docs = [[1, 2, 3, 1, 2], [2, 3, 4, 5], [1, 2, 3, 4]]
test_docs = [[1, 2, 3, 4], [2, 4, 1]]

lm = AnyGram(order='inf', n_threads=32).fit(train_docs, vocab_size=6)

print('BPB (6-gram):', lm.bpb(test_docs, byte_lens=[16, 12], order=6))
print('BPB (inf-gram):', lm.bpb(test_docs, byte_lens=[16, 12]))
print('PPL (3-gram):', lm.ppl(test_docs, order=3))
token_bits = lm.scores(test_docs)  # per-token bits; sums to score()'s total bits

# Single-model zero-retrain LOO (default -1 disables; [0, 1] sets overlap threshold: 1=exact, 0.5=near-dup, 0=closest)
print('Train LOO BPB-inf:', lm.bpb(train_docs, byte_lens=[20, 16, 16], loo=1))
print('Test anti-contamination BPB-inf:', lm.bpb(test_docs, byte_lens=[16, 12], loo=0.5))

# Full-prefix geometric cache (default -1 disables; [0, 1] sets decay beta, composable with loo & any order)
print('BPB-inf + cache:', lm.bpb(test_docs, byte_lens=[16, 12], cache=0.995))

# Next-token probabilities & autoregressive sampling (supports empty prefix, any order, temperature, cache)
probs = lm.next_probs(prefix=[1, 2], cache=0.995)
sampled = lm.generate(prefix=[1, 2], max_tokens=16, temperature=0.8, seed=42, cache=0.995)

lm.save('model.agm')
lm2 = AnyGram.load('model.agm')
```

With `bytepiece` (zero-copy fitting and evaluation):

```python
from bytepiece import Tokenizer
from any_gram import AnyGram

def encode_flat(tok, texts):
    ids, offsets = tok.encode_batch_flat(texts, num_threads=32)
    return ids, (offsets[1:] - offsets[:-1]).astype('uint32')

tok = Tokenizer('bytepiece.bpk')
lm = AnyGram(order='inf').fit(encode_flat(tok, train_texts), vocab_size=tok.vocab_size)
byte_lens = [len(t.encode('utf-8')) for t in eval_texts]
print('BPB-inf:', lm.bpb(encode_flat(tok, eval_texts), byte_lens))
```

## Performance Summary

![Build Speed, Footprint and Scoring Throughput vs. KenLM and infini-gram](https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/engine_comparison.svg)

Open 1:1:1 mixed corpora (ZH/EN Wikipedia + GitHub code), isolated subprocesses with kernel-tracked peak RSS (48 threads for training; 32 threads for the scoring column; BytePiece 16k vocab at 96 MB and 100k at 900 MB; see the [benchmark details](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md)):

| Scale | Engine & Order | Train + Convert ↓ | Peak RSS ↓ | Model Size ↓ | Mixed BPB ↓ | Code BPB ↓ | 32T Throughput ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 MB | KenLM-3 (probing / trie-q8) | 20.9 s / 28.1 s | 2.24 GB | 283 / 47 MB | 1.9483 / 1.9489 | 1.9060 / 1.9070 | 302.9 / 215.1 MB/s |
| 96 MB | KenLM-6 (probing / trie-q8) | 84.9 s / 127.0 s | 2.06 GB | 1612 / 298 MB | 1.8503 | 1.7767 / 1.7770 | 141.3 / 123.2 MB/s |
| 96 MB | **any-gram ($`n = 6`$ / $`n = \infty`$, single fit)** | **1.4 s** | **1.08 GB** | 320 MB | 1.8523 / **1.8443** | 1.7783 / **1.7588** | **281.9 / 284.9 MB/s** |
| 96 MB | Official infini-gram (SA index only) | 16.2 s | 1.01 GB | 303 MB | $`+\infty`$ (unsmoothed) | — | — |
| 900 MB | KenLM-6 (probing / trie-q8) | 596.2 s / 846.4 s | 11.69 / 8.60 GB | 11689 / 2362 MB | 1.7237 / 1.7244 | 1.3368 / 1.3372 | 41.1 / 60.5 MB/s |
| 900 MB | **any-gram ($`n = 6`$ / $`n = \infty`$, single fit)** | **7.2 s** | **6.69 GB** | 2815 MB | 1.7238 / **1.7110** | 1.3355 / **1.2995** | **303.5 / 272.9 MB/s** |
| 900 MB | Official infini-gram (SA index only) | 212.9 s | 6.68 GB | 2003 MB | $`+\infty`$ (unsmoothed) | — | — |

![Full-Order BPB-n Spectrum (900 MB) and Linear Scaling up to 30 GB](https://raw.githubusercontent.com/bojone/any-gram/main/docs/assets/bpb_order_curves.svg)

- **Accuracy**: BPB-6 is within 0.01–0.11% of KenLM-6 (discount shrinkage and sentence-start handling differ); on the **same** index, $`n = \infty`$ beats KenLM-6 across all six settings (**0.25–1.31%** lower mixed BPB, **0.8–4.4%** lower code BPB).
- **Efficiency & size**: One fit serves every order $`1 \le n \le \infty`$. The lossless repeat-only `ANYGRAM1` format uses only **12–17 B/token** (approaching 8-bit lossy KenLM-6 trie size while remaining exact and unbounded), loads in milliseconds via zero-copy `mmap`, and supports `unpack=True` for maximum repeated-scoring throughput.
- **Full-order evaluation**: Longer contexts generally lower BPB, without a guarantee of monotonicity on every corpus; on 900 MB, BytePiece 8k reaches **1.6262** mixed BPB-inf (**1.2200** on code).
- **Large-scale corpora**: Adaptive multi-tier indexing keeps peak build memory flat at **37–42 B/token**—**10 GB** of mixed ZH/EN/code text (2.06B tokens, BytePiece 50k, 64 threads) builds in **1.4 min / 76.2 GB RAM** with a **28.4 GB** model (13.8 B/token) and **1.1820 / 1.1535** BPB-6 / BPB-inf, and **30 GB** of WuDao Chinese text (6.94B tokens, BytePiece 20k, 64 threads) builds in **5.3 min / 267.3 GB RAM (38.5 B/token)** with a **109.8 GB** model (15.8 B/token) and **1.3247 / 1.2786** BPB-6 / BPB-inf. See [Distinction](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md) for head-to-head comparisons and [Benchmarks](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md) for full self-benchmark tables.

## Citation

```bibtex
@misc{anygram2026,
  title={{any-gram}: Any-Order Modified Kneser-Ney Language Models up to Infinity},
  author={Jianlin Su},
  year={2026},
  howpublished={\url{https://github.com/bojone/any-gram}},
}
```

## License

[Apache License 2.0](https://github.com/bojone/any-gram/blob/main/LICENSE)
