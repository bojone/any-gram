[[中文](https://github.com/bojone/any-gram/blob/main/README.md)|English]

# any-gram

any-gram is a unified **any-order Modified Kneser-Ney (MKN) language model** library: a **single mathematical definition and a single index** support every order $`1 \le n \le \infty`$, building its exact repeat-only suffix automaton in parallel in $`O(N)`$ linear space via suffix-automaton / suffix-tree duality with a pure C++17 core and `numpy` as the sole runtime dependency.

> **Scope & Status**: `any-gram` currently uses single-node in-memory parallel construction and is positioned as a fast experimentation and evaluation tool for **tens to hundreds of GB** of corpora (e.g., full-order tokenizer BPB benchmarking and unbounded statistical LM research), rather than a production-grade library for TB-scale out-of-core or distributed deployment. If needed in the future, its per-first-token bucket decomposition naturally extends toward external-memory sharded construction.

**What's new (`0.1.2`)**: ① Adds in-memory flat-view fitting (`fit(..., compact=False)`) and a general $`k \ge 2`$ token-replacement document-level LOO deletion-perturbation engine (`score_delete_words(docs, splits, order=None, loo=1.0)`) for single-pass zero-retrain evaluation of vocabulary deletions across any order (**96–108 MB/s** @ 32T, **161–166 MB/s** @ 64T on 300 MB); ② Adaptive multi-tier index widths keep large-scale peak build RSS flat at **37–42 B/token**, cutting 10 GB pure fit to **1.4 min / 76.2 GB** and 30 GB WuDao to **5.3 min / 267.3 GB**; ③ Accelerated LOO & anti-contamination scoring lifts 300 MB clean held-out `loo=1` throughput to **580 MB/s (matching non-LOO)** and in-corpus training `loo=1` to **218 MB/s (32T) / 407 MB/s (64T)** (see the [Changelog](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md)).

## Documentation

- [How any-gram Differs from Existing Tools](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md) ([中文](https://github.com/bojone/any-gram/blob/main/docs/distinction.md)): Why this is not reinventing the wheel, plus head-to-head accuracy, training, inference speed, size, and usability comparisons against KenLM and official infini-gram.
- [User Guide & API](https://github.com/bojone/any-gram/blob/main/docs/guide_en.md) ([中文](https://github.com/bojone/any-gram/blob/main/docs/guide.md)): parameters, zero-copy training at scale, multi-order querying, LOO scoring, and persistence.
- [Algorithm & Mathematical Principles](https://github.com/bojone/any-gram/blob/main/docs/algorithm_en.md) ([中文](https://github.com/bojone/any-gram/blob/main/docs/algorithm.md)): Shrinkage-MKN, suffix-tree duality for exact $`c^\ast`$, parallel virtual-tree Weiner links, non-longest-suffix lemma, telescoping jumps, zero-retrain LOO, and deletion perturbation.
- [Implementation Walkthrough](https://github.com/bojone/any-gram/blob/main/docs/implementation_en.md) ([中文](https://github.com/bojone/any-gram/blob/main/docs/implementation.md)): data structures, parallel build, streaming scoring, and `mmap` loading in `_core.cpp`.
- [Benchmarks & Reproducible Evaluation](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md) ([中文](https://github.com/bojone/any-gram/blob/main/docs/benchmarks.md)): build cost, throughput, and full-order BPB across tokenizers on open corpora.
- [Changelog](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG_en.md) ([中文](https://github.com/bojone/any-gram/blob/main/docs/CHANGELOG.md)): release notes since `0.1.0`.
- [Test Suite](https://github.com/bojone/any-gram/blob/main/tests/README_en.md) ([中文](https://github.com/bojone/any-gram/blob/main/tests/README.md)): brute-force parity checks, convergence tests, and Sanitizer instructions.

## Key Features

- **Strictly unified across orders**: Finite $`n`$ and $`n \to \infty`$ share the exact same Shrinkage-MKN definition—per-order Chen & Goodman discounts shrink smoothly toward a corpus-wide prior by effective sample size and are capped above by that prior, eliminating high-order Good-Turing degeneration ($`D_1 \to 1`$). MKN-$`n`$ converges **exactly** to the $`\infty`$-gram model once $`n - 1`$ exceeds the longest matched history suffix.
- **Fit once, query any order**: The global prior, continuation discounts, and repeat-only suffix automaton depend only on the corpus. Train `AnyGram(order='inf')` once and call `score(docs, order=n)` for any finite $`n`$—**bit-identical** to fitting an $`n`$-gram model separately.
- **Zero-retrain document-level LOO & anti-contamination scoring**: Without adding a single byte to the `.agm` format, `score / scores / bpb / ppl` accept a unified numeric `loo` parameter (default `-1.0`; negative disables LOO, `[0, 1]` sets the overlap threshold): `loo=1` deducts exact counts, $`c^\ast`$, and backoff weights only on 100%-matched training documents (matching brute-force leave-one-doc-out retraining to $`< 10^{-12}`$ per token under fixed discounts while becoming a no-op on clean test documents); any $`\tau \in [0, 1]`$ (e.g. `0.5`) deducts the closest training document whenever unique-span union coverage reaches $`\tau`$ (`loo=0` always deducts the closest matching training document).
- **Exact smoothed unbounded probabilities**: Raw infini-gram assigns zero probability to 56–59% of tokens on deduplicated heldout sets; `any-gram` produces strictly normalized positive probabilities at every order, with built-in `ppl`, `bpb`, `next_probs`, and `generate`.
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

# Next-token probabilities & autoregressive sampling (supports empty prefix, any order, temperature)
probs = lm.next_probs(prefix=[1, 2])
sampled = lm.generate(prefix=[1, 2], max_tokens=16, temperature=0.8, seed=42)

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

- **Accuracy**: BPB-6 is within 0.01–0.11% of KenLM-6 (discount shrinkage and sentence-start handling differ); on the **same** index, $`n = \infty`$ beats KenLM-6 across all six settings (**0.25–1.31%** lower mixed BPB, **0.8–4.4%** lower code BPB).
- **Efficiency & size**: One fit serves every order $`1 \le n \le \infty`$. The lossless repeat-only `ANYGRAM1` format uses only **12–17 B/token** (approaching 8-bit lossy KenLM-6 trie size while remaining exact and unbounded), loads in milliseconds via zero-copy `mmap`, and supports `unpack=True` for maximum repeated-scoring throughput.
- **Full-order evaluation**: Longer contexts generally lower BPB, without a guarantee of monotonicity on every corpus; on 900 MB, BytePiece 8k reaches **1.6262** mixed BPB-inf (**1.2200** on code).
- **Large-scale corpora**: Adaptive multi-tier indexing keeps peak build memory flat at **37–42 B/token**—**10 GB** of mixed ZH/EN/code text (2.06B tokens, BytePiece 50k, 64 threads) builds in **1.4 min / 76.2 GB RAM** with a **28.4 GB** model (13.8 B/token) and **1.1820 / 1.1535** BPB-6 / BPB-inf, and **30 GB** of WuDao Chinese text (6.94B tokens, BytePiece 20k, 64 threads) builds in **5.3 min / 267.3 GB RAM (38.5 B/token)** with a **109.8 GB** model (15.8 B/token) and **1.3247 / 1.2786** BPB-6 / BPB-inf. See [Distinction](https://github.com/bojone/any-gram/blob/main/docs/distinction_en.md) for head-to-head comparisons and [Benchmarks](https://github.com/bojone/any-gram/blob/main/docs/benchmarks_en.md) for full self-benchmark tables.

## Citation

```
@misc{anygram2026,
  title={any-gram: Any-order Modified Kneser-Ney Language Models up to Infinity},
  author={Jianlin Su},
  year={2026},
  howpublished={\url{https://github.com/bojone/any-gram}},
}
```

## License

[Apache License 2.0](https://github.com/bojone/any-gram/blob/main/LICENSE)
