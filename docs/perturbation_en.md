[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Perturbation** · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](perturbation.md)

# Replacement perturbations: definitions, algorithms, and error analysis

A replacement perturbation measures the change in prediction loss on the training corpus under a single replacement rule. `delta_bits()` reports the change in total bits and `delta_bpb()` the change in bits per byte. Negative values indicate lower loss. Each candidate rule applies independently to the original corpus.

For example, splitting `ab → a b` or merging `a b → ab` alters both prediction positions and global counts, which can affect documents without any match. Fast batch estimation reuses the original scores in a single pass across in-vocabulary splits, merges, equal-length edits, new token IDs, and mixed batches, recomputes losses near each match, and estimates the effect of count changes elsewhere. Per-rule refitting rebuilds the index on the transformed corpus, recalibrates the model, and scores it directly.

| Topic | Sections |
| :--- | :--- |
| Evaluation modes and interpretation | [1. Rules and modes](#1-replacement-rules-and-evaluation-modes) · [2. Loss decomposition](#2-decomposition-of-the-change-in-loss) |
| Count changes and loss propagation | [3. From probabilities to bits](#3-from-probabilities-to-bits) · [4. Local replay and global estimation](#4-local-replay-and-global-estimation) |
| Prefix cache and implementation | [5. Prefix-cache perturbation](#5-prefix-cache-perturbation) · [6. Execution and source map](#6-execution-order-and-source-map) |
| Error analysis and verification | [7. Interacting edits](#7-interactions-between-replacement-rules-and-pruning-error) · [8. Per-rule checks](#8-fast-estimates-versus-per-rule-refits) |

## 1. Replacement rules and evaluation modes

### 1.1 Corpus transformation and notation

Both sides of a rule $`r:u\to v`$ are nonempty token sequences. In each training document, select non-overlapping matches of $`u`$ from left to right and replace each by $`v`$. This takes corpus $`D`$ to $`D_r`$. Inserted tokens do not match again during the same application. For $`m_r`$ matches the token count changes by $`m_r(\vert v\vert-\vert u\vert)`$.

```text
delta_bits(rules, order='inf', loo=1, cache=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', loo=1, cache=False, exact=False)
```

Both methods return one delta per rule in input order, each relative to the same $`D`$. To apply an edit to the model, use `replace(u, v)`. The right side may introduce new IDs, growing the vocabulary on a match. When comparing tokenizations of the same text, ensure that both sides decode to the same bytes.

Hold `order`, `loo`, and `cache` fixed. Write $`L`$ for the training cost reported by `train_bits()` and $`B`$ for the original byte count. **Subtract the cost before the edit from the cost after it. Negative values mean fewer bits.**

$$
\Delta\mathrm{bits}_r=L(D_r)-L(D),\qquad
\Delta\mathrm{BPB}_r=\frac{\Delta\mathrm{bits}_r}{B}.
$$

The per-token cost is $`\ell(P)=\max(0,-\log_2\max(P,10^{-300}))`$. Away from clipping the difference is $`-\log_2(P'/P)`$. When clipping applies, evaluate both costs separately before subtracting. For a multi-token replacement, sum the costs of its tokens first.

### 1.2 Fast estimation and recalibration

`fit()` builds the suffix index and calibrates 408 gates in one document-level leave-one-out (LOO) pass over the corpus: 84 for the base model and 324 for the document prefix cache. The unbounded-order objective jointly calibrates 397 gates (84 base and 313 cache). A separate unigram objective calibrates the 11 order-one cache gates. See [Algorithm](algorithm_en.md).

- **Screening (`exact=False`, default).** The order and scoring settings select a fast path that computes or estimates the loss change $`\widehat\Delta`$ with gates fixed. Ineligible cases fall back to per-rule recalibration (§1.4).
- **Verification (`exact=True`).** Except in the unigram case below, edits a corpus copy for each effective rule, rebuilds the index, and recalibrates the model from scratch (`fit_joint`), measuring $`\Delta_{\mathrm{refit}}`$ directly. Results match both a fresh `fit()` on the edited corpus and rescoring after `replace()`.
- **Order one without the prefix cache.** Only frequencies, document lengths, and vocabulary size matter. Both modes use the exact unigram count formula.

`train_bits()` and `delta_bits()` default to `loo=1`, whereas `bits(docs)` defaults to `loo=-1`. Each side of the delta scores its own training corpus. Every threshold in `[0, 1]` excludes one copy of the current document. Negative values use full counts. Use the same evaluation settings and the appropriate vocabulary size for each corpus.

### 1.3 Example of count changes across documents

Take documents `[0, 2]` and `[0, 1]` with $`V=3`$. Score `[2] → [0, 1]` at order one with LOO enabled and the prefix cache off. With $`\varepsilon=10^{-4}`$, multiplying numerator and denominator by 10,000 gives a ratio of integers: $`P(x)=(10000c_x+1)/(10000N+3)`$.

- **Document 1 (contains the source).** Train on `[0, 1]`. The unseen token has probability $`a=1/20003`$, and each observed token has probability $`b=10001/20003`$. Rewriting `[0, 2]` as `[0, 0, 1]` changes its probability from $`ba`$ to $`b^3`$, giving a delta of $`-\log_2(b^2/a)\approx-12.287785`$ bits.
- **Document 2 (no source).** Its training document changes from `[0, 2]` to `[0, 0, 1]`. The probabilities of `0` and `1` change from $`(b,a)`$ to $`(c,d)=(20001/30003,1/3)`$, giving a delta of $`-\log_2(cd/(ba))\approx-13.118004`$ bits.

```python
import math
from any_gram import AnyGram

docs = [[0, 2], [0, 1]]
edited = [[0, 0, 1], [0, 1]]
rules = [([2], [0, 1])]
a, b = 1 / 20003, 10001 / 20003
c, d = 20001 / 30003, 1 / 3
expected = -math.log2(b**2 / a) - math.log2(c * d / (b * a))
with AnyGram().fit(docs, 3) as lm, AnyGram().fit(edited, 3) as other:
    observed = other.train_bits(order=1) - lm.train_bits(order=1)
    assert abs(observed - expected) < 1e-12
    for exact in (False, True):
        delta = lm.delta_bits(rules, order=1, exact=exact)[0]
        assert abs(delta - observed) < 1e-12
    print(f'{observed:.6f} bits')  # -25.405788 bits
```

Together the documents save about 25.405788 bits. The unedited second document accounts for 51.6% of the savings.

### 1.4 Evaluation paths for rule batches

First deduplicate the rules. Identity rules and rules with no matches contribute zero and are ignored when selecting the path. In the table, a **split** replaces one token by 2–256 tokens in the current vocabulary, and a **general $`p\to q`$ replacement** covers any rule with $`1\le p,q\le 256`$ (including merges $`k\to 1`$, equal-length edits, new token IDs $`\ge V`$, and batches mixing splits with general rules). The unbounded and unigram-cache fast paths require every effective rule in the batch to qualify; finite orders $`\ge 2`$ partition rules by whether they introduce new IDs.

| Query | Path for `exact=False` |
| :--- | :--- |
| `order=1, cache=False` | `Unigram` computes the exact closed-form count delta for any rule, including merges and new IDs. |
| `order=1, cache=True` | Splits on a nonempty corpus use the 11-gate unigram cache (`dispatch_unigram_cache_gains`). The right side may include the source. |
| `order=2` | For in-vocabulary rules and a stream of length $`\le 2^{25}`$ including separators, `BigramDeltaEngine` shares the original bigram statistics to compute exact fixed-gate deltas without building a suffix array. Longer streams use the index rebuild in the next row. |
| Finite `order >= 3` | For each in-vocabulary rule, rewrite the corpus, rebuild the index with `build_index`, and rescore in full with the original gates. |
| `order='inf'` | `PerturbTurboEngine<IdxT>` handles splits, general replacements, and mixed batches in one pass. An active cache supports either `loo` setting. Otherwise `loo >= 0` is required and in-vocabulary splits must exclude the source from the right side. |
| Other cases | Rewrite and recalibrate per rule (`fit_joint`). This includes new IDs at finite `order >= 2` and batches ineligible for the unigram-cache or unbounded-order fast path. |

All finite orders support both `loo` settings. With `exact=True`, every case except uncached unigrams uses per-rule recalibration.

For unbounded-order dispatch the cache is active when `cache=True` and at least one document contains two or more tokens. The fast path requires a nonempty corpus with at least four symbols including separators. `can_run_turbo` checks the document count, maximum document length, index ranges, batch dimensions, and local counts: each token frequency must be below $`2^{30}`$ for a 32-bit index or $`2^{31}`$ for a 64-bit index. Exceeding a limit sends the batch to per-rule recalibration.

For the unbounded fast path, eligibility is decided per batch, so **independent edits** and **choice of approximation** are separate issues. In-vocabulary splits and general $`p\to q`$ rules (such as merges) run together in `PerturbTurboEngine`, whereas mixing in a rule that is ineligible at `cache=False` (such as an in-vocabulary split whose right side contains the source token) sends the whole batch to per-rule recalibration:

```python
import numpy as np
from any_gram import AnyGram

split = ([2], [0, 1])
self_split = ([2], [2, 1])
docs = [[2, 1], [2, 3], [0, 1, 3], [0, 1, 0, 1]]
with AnyGram().fit(docs) as lm:
    single = lm.delta_bits([split])[0]
    mixed = lm.delta_bits([split, self_split])
    refit = lm.delta_bits([split, self_split], exact=True)
    np.testing.assert_allclose(mixed, refit, atol=1e-10, rtol=0)
    print(f'{single:.4f}  {mixed[0]:.4f}')
```

Both results refer to the same split. Grouping candidates by evaluation path avoids fallback for an entire batch during screening. Per-rule verification uses `exact=True`.

## 2. Decomposition of the change in loss

### 2.1 Alignment of positions before and after replacement

From here on consider a single-token split $`w\to(a_0,\ldots,a_{k-1})`$ at fixed vocabulary size. Write $`s=k-1`$ and $`x_i`$ for token $`i`$ in the original document. Let $`o_0=0`$ and $`o_{i+1}=o_i+1+s\mathbf{1}[x_i=w]`$. Position $`i`$ maps to block $`[o_i,o_{i+1})`$ in the edited sequence. For example, `[w, x, w] → [a, b, x, a, b]` has block boundaries `[0, 2, 3, 5]`. Restart numbering in every document.

![Source positions map to multi-piece blocks on the left; remaining positions belong to the right; all blocks contribute to parameter refitting](assets/perturbation_blocks_en.svg)

Let $`S`$ be the set of source-token positions, with the document index implicit in $`i`$. The **left side** denotes the loss change at these positions. The **right side** covers all remaining positions, including those in documents without the source token. The following five scoring configurations decompose the change in loss. The base includes the empirical and continuation unigram distributions. Upper layers are rows with nonempty contexts.

| Path | Scored sequence & prefix cache | Base counts | Upper counts | Gate parameters |
| :---: | :---: | :---: | :---: | :---: |
| $`A_i`$ | Original | Original | Original | Original |
| $`H_i`$ | Edited | Original | Original | Original |
| $`I_i`$ | Edited | Edited | Original | Original |
| $`C_i`$ | Edited | Edited | Edited | Original |
| $`F_i`$ | Edited | Edited | Edited | Recalibrated |

Each letter denotes the sum of token costs in a block. With LOO enabled, exclude one copy by the same document index from the corresponding version of each statistic. The cache starts empty and follows the scored sequence. $`H`$ and $`I`$ are intermediate quantities for isolating effects. Compare $`A\to C\to F`$ at source positions and $`A\to H\to C\to F`$ elsewhere:

$$
\begin{aligned}
\Delta_{\mathrm{left}} &= \sum_{i \in S} (C_i - A_i),
&\Delta_{\mathrm{history}} &= \sum_{i \notin S} (H_i - A_i), \\
\Delta_{\mathrm{counts}} &= \sum_{i \notin S} (C_i - H_i),
&\Delta_{\mathrm{param}} &= \sum_i (F_i - C_i),
\end{aligned}
$$

$$
\Delta_{\mathrm{refit}} = \sum_i (F_i - A_i) = \Delta_{\mathrm{left}} + \Delta_{\mathrm{history}} + \Delta_{\mathrm{counts}} + \Delta_{\mathrm{param}}.
$$

Using $`I`$, we can further split the count term $`C_i-H_i`$ into a base change $`I_i-H_i`$ and an upper-row change $`C_i-I_i`$. With this ordering, the terms telescope exactly. Changing the order of intermediate steps can assign interactions to different terms.

### 2.2 Fixed-parameter and refitted references

- $`\Delta_{\mathrm{fix}}=\sum_i(C_i-A_i)`$: rewrite each corpus, recount, and rescore it in full while holding all 408 calibrated gates fixed. This equals $`\Delta_{\mathrm{left}}+\Delta_{\mathrm{right}}`$, where $`\Delta_{\mathrm{right}}=\Delta_{\mathrm{history}}+\Delta_{\mathrm{counts}}`$. For in-vocabulary rules at finite `order >= 2`, `exact=False` computes $`\Delta_{\mathrm{fix}}`$ directly; for the unbounded fast path, it serves as the experimental control for the approximation.
- $`\Delta_{\mathrm{refit}}=\sum_i(F_i-A_i)`$: rebuild the index on the edited corpus and recalibrate the model (§1.2). Request this quantity with `exact=True`; it matches rescoring after `replace()`. The difference between the two references is $`\Delta_{\mathrm{param}}`$.

The difference between the refit and the fast estimate is therefore

$$
\Delta_{\mathrm{refit}} - \widehat\Delta
= (\Delta_{\mathrm{refit}} - \Delta_{\mathrm{fix}}) +
(\Delta_{\mathrm{fix}} - \widehat\Delta).
$$

The first term, $`\Delta_{\mathrm{param}}`$, measures gate recalibration. The second measures fast-estimation error at fixed gates. Even with the gate parameters frozen, counts can cross bin boundaries and select different gate values at a position. This effect belongs to $`\Delta_{\mathrm{fix}}`$.

**When can gates be frozen?** For the same smooth LOO objective, the first-order recalibration term cancels along a differentiable path of stationary points with a fixed active set (see the envelope theorem in [Algorithm](algorithm_en.md)). Calibration includes a centered Beta prior, whereas `train_bits()` counts prediction loss alone. The query order and cache setting also affect the evaluation objective. When the two objectives differ, recalibration can still contribute at first order. [Section 8](#8-fast-estimates-versus-per-rule-refits) shows how to measure the two errors separately.

## 3. From probabilities to bits

Count changes caused by a split propagate along the backoff chain to the final prediction. A change in one layer admits a direct finite difference. Loss derivatives with respect to intermediate variables can be reused across candidate rules that affect the same positions.

### 3.1 Probability propagation along the backoff chain

Each nonempty backoff layer applies $`(p, b) \mapsto (R_y + \gamma p,\thinspace \gamma b)`$ ([Algorithm §1.2](algorithm_en.md)). Composing an upper segment into $`(u, v)`$ (where $`v`$ is its product of backoff weights) gives $`P = u + v p`$. When both upper and lower segments change simultaneously:

$$
P' - P = (u' - u) + (v' - v) p + v' (p' - p).
$$

If the upper segment is fixed, the change from below is multiplied by $`v`$. If the upper weight also changes, $`v'`$ in the last term includes the interaction. For example, if $`p`$ increases by 0.1 and $`v`$ rises from 0.2 to 0.3, the last term contributes 0.03.

In the hierarchical gated model, `Prediction` carries three scalars: the predicted probability `p`, the calibrated backoff mass `backoff` (product of row weights $`\gamma`$), and the anchor reference backoff weight `b_ref` (product of fixed anchor factors $`1/2`$ per uniform order and $`\min(1, \tfrac{1}{2}(b_0+2b_1+3b_2)/T)`$ per continuation row). The prefix cache indexes its discrete gate bins using `b_ref`.

### 3.2 Finite differences at the base and first-order approximation error

Consider $`H\to I`$ from §2. Hold all nonempty context layers, prefix counts, and cache gates fixed. Change the unigram input to the chain from $`q`$ to $`q'`$. Composing the fixed affine layers gives $`P=u+\beta q`$ and $`P'=u+\beta q'`$. Let $`b`$ be the product of global backoff weights. Without caching, $`\beta=b`$. With caching, $`\beta=bK_{\mathrm{suf}}\pi_0`$ using the serial retention factor derived in §3.3.

**Theorem (Base Finite-Difference Bounds).** For $`q, q', P \gt 0`$ with neither endpoint clipped, let $`\rho = \beta q / P \in [0, 1]`$ be the base share and $`z = q' / q \gt 0`$ the probability ratio. The exact bit delta $`\Delta \ell = -\log_2\bigl(1 + \rho(z - 1)\bigr)`$ satisfies

$$
-\frac{\rho(z - 1)}{\ln 2} \le \Delta \ell \le -\rho \log_2 z.
$$

**Proof.** Concavity of $`\log_2`$ (Jensen's inequality) gives $`\log_2\bigl((1 - \rho) \cdot 1 + \rho z\bigr) \ge \rho \log_2 z`$; the elementary inequality $`\ln(1 + x) \le x`$ for $`x = \rho(z - 1) \gt -1`$ gives $`\log_2\bigl(1 + \rho(z - 1)\bigr) \le \frac{\rho(z - 1)}{\ln 2}`$. Multiplying by $`-1`$ yields both bounds. Q.E.D.

The lower bound is the tangent at $`z=1`$. Its accuracy depends on the relative change $`\rho(z-1)`$. For $`\rho=1`$ and $`z=1.01`$, the exact change and the tangent are about $`-0.01436`$ and $`-0.01443`$ bits. A token gaining its first count after relying solely on smoothing gives a very different picture.

**Example of a new left neighbor.** Use a vocabulary of four tokens, $`\varepsilon=10^{-4}`$, and documents `[2, 3]` and `[1, 0, 1]`. Hold out the first document and predict `3` after `2`. The rule `[0] → [3, 1]` rewrites the second document as `[1, 3, 1, 1]`. Both training folds lack `2`, so both predictions use the continuation unigram directly: $`\rho=1`$.

- Initially `3` has no left neighbor and $`q=\varepsilon/4`$.
- The edited fold has four distinct bigrams: `(SEP, 1)`, `(1, 3)`, `(3, 1)`, and `(1, 1)`. Token `3` now has one left neighbor, giving $`q'=(1-\varepsilon)/4+\varepsilon/4=1/4`$.

Here $`z=10{,}000`$. The exact change is $`-\log_2(10{,}000)\approx-13.2877`$ bits. The tangent gives about $`-14{,}425.51`$ bits. The following code checks this position alone:

```python
import math
from any_gram import AnyGram

def last_cost(training_doc):
    query = [2, 3]
    with AnyGram().fit([query, training_doc], vocab_size=4) as lm:
        return lm.bits([query], loo=1, token_wise=True)[0][-1]

before = last_cost([1, 0, 1])
after = last_cost([1, 3, 1, 1])
assert math.isclose(after - before, -math.log2(10000))
print(f'{after - before:.4f} bits')  # -13.2877 bits
```

**Independent check of the continuation base.** Represent document starts and adjacent pairs as directed edges. Let $`\pi(x)`$ be the expansion of $`x`$, a singleton for unchanged tokens and the separator. Map each original edge $`(x,y)`$ from the last token of $`\pi(x)`$ to the first token of $`\pi(y)`$. Add the internal edges of each expansion. Union the supporting document sets of identical edges. After exclusion, count the distinct incoming edges that still have support to get the new continuation count.

### 3.3 Clean linear cache adjoint

Differentiating a single backoff row gives the probability differential

$$
\mathrm d p_{\mathrm{out}} = \mathrm d R_y + p \thinspace \mathrm d\gamma + \gamma \thinspace \mathrm d p.
$$

Consider the forward pass of the [hierarchical gated prefix cache](algorithm_en.md). The unigram prefix tier applies a convex gate $`\pi_0`$ to the global prediction: $`p_{\mathrm{uni}} = \pi_0 p_{\mathrm{glob}} + (1 - \pi_0) q_{\mathrm{uni}}`$. Each matched octave suffix band $`t = 1, \ldots, m`$ then applies serial convex gating from shortest to longest: $`p_t = \pi_t p_{t-1} + (1 - \pi_t) q_t`$. Every cache gate is looked up by discrete bins of the fixed anchor reference backoff weight $`b_{\mathrm{ref}}`$ and in-document counts $`(Z, U)`$, and the final prediction is $`P = p_m`$.

Expanding the unigram and suffix tiers gives an exact affine relation in $`p_{\mathrm{glob}}`$:

$$
P = K_{\mathrm{suf}} \pi_0 \thinspace p_{\mathrm{glob}} + \mathrm{const},
\qquad
K_{\mathrm{suf}} = \prod_{t=1}^{m} \pi_t,
$$

with empty product $`K_{\mathrm{suf}} = 1`$ and all in-document terms collected in the constant. Because $`b_{\mathrm{ref}}`$ acts as a discrete bin key derived from fixed anchor weights, $`\pi_0`$ and $`K_{\mathrm{suf}}`$ remain constant under continuous probability perturbations within a fixed $`b_{\mathrm{ref}}`$ bucket and fixed in-document counts. Away from loss clipping, the first-order bit change reduces to a single probability adjoint:

$$
\mathrm d \ell = -\frac{K_{\mathrm{suf}} \pi_0}{P \ln 2} \thinspace \mathrm d p_{\mathrm{glob}}.
$$

Every row in the global backoff chain receives the scalar factor `invP_eff` $`= K_{\mathrm{suf}} \pi_0 / P`$ (or $`1/P`$ with caching off) purely along the probability path. Local $`b_{\mathrm{ref}}`$ bin transitions and in-document count changes are handled directly in §5.

## 4. Local replay and global estimation

### 4.1 Unigram count formula

For `order=1, cache=False`, probabilities in a given training fold depend only on counts and total length. For a general replacement, let $`a_x`$ be the multiplicity of token $`x`$ on the right minus its multiplicity on the left, and $`s=\sum_x a_x`$. In the scored document let $`q_x`$ be the original count, $`L`$ the length, and $`m`$ the number of non-overlapping matches. The new document count is $`q'_x=q_x+m a_x`$.

Let $`n_x,N,f`$ be the original counts, length, and number of matches in the training fold used for prediction. With LOO, the fold excludes this document; otherwise it contains the entire corpus. Let $`V,V'`$ denote the model vocabulary sizes before and after the edit. The smoothed numerators and denominators are

$$
\begin{aligned}
u_x &= n_x+\varepsilon, &Z &= N+\varepsilon V, \\
u_x' &= n_x+f a_x+\varepsilon, &Z' &= N+sf+\varepsilon V'.
\end{aligned}
$$

Expanding $`-\log_2(u_x/Z)`$ gives the bit change for this document:

$$
\Delta L=(L+sm)\log_2 Z'-L\log_2 Z
-\sum_x\left(q_x'\log_2 u_x'-q_x\log_2 u_x\right).
$$

The denominator term depends only on lengths. The numerator term involves only tokens with $`a_x\ne0`$. The source of the counts depends on the scoring mode:

- **`loo < 0`**: All documents share one distribution. Summing over documents gives the delta directly from `total_tokens`, `root_occ`, and the number of non-overlapping matches. A single-token split needs only frequency lookups. A multi-token source without a nonempty proper prefix that is also a suffix cannot overlap itself, so its indexed occurrence count suffices too. For potentially overlapping sources with multiple occurrences, count matches left to right within each document. For example, `[0, 0]` occurs twice in `[0, 0, 0]`, but only one replacement fits.
- **`loo >= 0`**: The training fold varies by document. The engine builds histograms of document lengths and per-document token counts. For a split, it first evaluates the global count shifts on the histograms, then corrects for documents containing both the source and a target token. For a multi-token source, its least frequent token in the corpus triggers a candidate check. After checking the multiplicity of each source token in the document, the engine counts non-overlapping matches from left to right. It processes at most 1,024 multi-token rules per batch to limit temporary storage. A split at fixed vocabulary size has a special case: if the training fold is empty, both distributions are uniform and the cost increases by $`sm\log_2 V`$.

**Probability lower bound.** At order one without caching, each token has probability at least $`\varepsilon/(N+\varepsilon V)`$. For supported corpus and vocabulary sizes, the fixed $`\varepsilon=10^{-4}`$ keeps this bound well above the per-token scoring floor of $`10^{-300}`$. Both `exact` settings use the count formula above.

### 4.2 Left side: local recomputation of split blocks

Sections 4.2 through 5 describe the **unbounded-order fast path** (`PerturbTurboEngine`) in §1.4. A split replaces $`w`$ by $`k`$ pieces, increasing the length by $`s=k-1`$. At each source position $`e`$, first estimate the cost of its new block. Write $`h`$ for the original history and $`a_{\lt j}`$ for the first $`j`$ emitted pieces. The tilde denotes local replay:

$$
\widehat\Delta_{\mathrm{left}}(e) = \sum_{j=0}^{k-1} \ell\bigl(\widetilde P(a_j \mid h \cdot a_{\lt j})\bigr) - \ell\bigl(P(w \mid h)\bigr).
$$

At a document start the first piece uses the updated empirical unigram distribution. Elsewhere, update rows along the backoff chain. Suppose $`r`$ distinct predecessors already vote for successor $`a_j`$, the split brings in $`z`$ more predecessor types, and the sets overlap in $`d`$ types. The new continuation count is their union size $`r'=r+z-d`$. The table shows the change for one transfer. Zero counts occupy no discount category:

| Sub-step | Row operation | Row total shift | Discount-bucket shift (evaluated at $`\mathrm{rbin}(Z')`$) |
| :--- | :--- | :---: | :--- |
| $`j = 0`$ ($`a_0 \ne w`$) | Delete $`w`$ edge, redirect to $`a_0`$ | $`-d`$ | Remove old $`r`$ and $`z`$ buckets; insert $`r'`$ bucket |
| $`j \ge 1`$ | Inject internal transition into $`a_j`$ | $`+z - d`$ | Remove old $`r`$ bucket; insert $`r'`$ bucket |

**Overlap estimation.** At depth $`m`$ the new context is the length-$`m`$ suffix of $`h\cdot a_{\lt j}`$. If $`m\lt j`$, both the context and its predecessor lie inside the split. The predecessor is always $`a_{j-m-1}`$. If the training fold contains $`w`$, this gives one vote. Check whether $`a_{j-m-1}\cdots a_j`$ already exists to decide if this vote is redundant.

For $`m\ge j`$, let $`v`$ be the last $`m-j`$ tokens of $`h`$. The incoming set consists of the $`z=c^\ast(v w)`$ distinct predecessors of $`v w`$. For some short strings the implementation precomputes a full-corpus intersection and scales it by a count ratio for each fold. When only set sizes are available, `est_cap` uses

$$
M=\max(1,L_v,r,z),\qquad \widehat d=\left\lfloor\frac{rz}{M}+\frac12\right\rfloor.
$$

Here $`L_v`$ estimates the number of available predecessor types, often $`c^\ast(v)`$ or the active vocabulary size for an empty context. For two independent uniform subsets of a population of size $`M`$, each member of the first belongs to the second with probability $`z/M`$. Hence the expected overlap is $`rz/M`$. The implementation evaluates and rounds this expression directly. Real collocations can violate this independence assumption.

For example, the split `w → a a b` introduces both `a` and `b` as successors of `a`. A full recount must include both edges in the same row. The implementation corrects some shared updates, but conserving counts for one transfer alone cannot establish agreement with a corpus-wide recount.

### 4.3 Right side: suffix chains and backoff bridges

![Right backoff bridge: reuse lower segment 0..t, merge bridge and source rows at t+1..t+s, shift upper segment l>t to l+s](assets/perturbation_bridge_en.svg)

**Backoff bridge.** For the original context `h w r` and split `w → a b c`, the suffix `r` is unchanged and `w r` expands to `a b c r`. The intervening suffixes `c r` and `b c r` form the bridge layers.

In general let the source be at position $`e`$, the target at $`i=e+1+t`$, and the intervening $`t`$ tokens be $`R_t`$. Replay for this rule stops before the next source or at the document end, and requires $`0\le t\lt H`$. The horizon is $`H=6`$ without the prefix cache and $`H=8`$ with it. This limits the **number of positions** replayed to the right of each split. The context within each position can still be long.

| Depth | Local computation |
| :--- | :--- |
| Lower segment $`0,\ldots,t`$ | These contexts exclude the source. Reuse the probability, backoff mass, and reference backoff mass `b_ref` in `StepOutT::tail[t]`. |
| Bridge $`t+j`$, $`1\le j\le s`$ | Add the successor support row $`B`$ of $`wR_t`$ to the original row $`A`$ for $`a_{k-j}\cdots a_{k-1}R_t`$. The incoming row contributes one vote per surviving successor and updates this layer's `b_ref` factor. |
| Upper segment $`l+s`$, $`l\ge t+1`$ | Contexts containing $`w`$ gain $`s`$ tokens. Reuse the original row statistics and `b_ref` with discounts indexed by the shifted order $`l+s+1`$. |

**Discounts for merged rows.** The bridge uses $`A+B`$ as an approximation to the edited row. Given these two rows, use the same discount function $`D`$ throughout the merge, chosen by the **combined row total**. Write $`S(A)=\sum_y D(A_y)`$. A shared successor had two discounts before merging and now has one, giving

$$
\begin{aligned}
S(A+B)&=S(A)+S(B) \\
&\quad+\sum_{y:A_y B_y\gt0}\bigl[D(A_y+B_y)-D(A_y)-D(B_y)\bigr].
\end{aligned}
$$

For example let both rows be `{x: 1, y: 1}`, discounting every positive count by $`1/2`$. Both merged counts are two, so direct mass sums to $`3/4`$. Correcting for both shared tokens gives $`S=1`$ and backoff mass $`1/4`$, completing the distribution. Correcting only for the target `x` gives $`S=3/2`$ and backoff mass $`3/8`$, bringing the total to $`9/8`$.

**Updating count bins.** For binary $`B`$, let $`g=\sum_y B_y`$. Let $`m_1,m_2,m_3`$ count the shared successors whose counts in $`A`$ are one, two, and at least three, respectively. For initial category sizes $`b_1,b_2,b_3`$ in $`A`$, `Row::apply_bridge` implements

$$
\begin{aligned}
b_1' &= b_1+g-2m_1-m_2-m_3, \\
b_2' &= b_2+m_1-m_2, \\
b_3' &= b_3+m_2.
\end{aligned}
$$

The first category gains $`g-m_1-m_2-m_3`$ new successors and loses $`m_1`$ singletons promoted to count two. Thus three intersection counts and $`g`$ suffice to update the discount sum for the merged row.

**Reusing intersections under document exclusion.** Denote the intersection triple by $`J(A,B)`$, and the rows after document exclusion by $`A',B'`$. First adjust $`B`$, then $`A`$:

$$
J(A', B') = J(A, B) + \bigl[J(A, B') - J(A, B)\bigr] + \bigl[J(A', B') - J(A, B')\bigr].
$$

The first difference involves only successors lost from $`B`$. The second looks up changed edges of $`A`$ against the already adjusted $`B'`$. This handles changes on both sides of the same successor. `BridgeBank` shares some full-corpus intersections across workers. `BridgeMemo` reuses results within a worker and checks the document ID when looking up a fold-specific intersection.

### 4.4 Global estimates outside the local window

Loss changes outside the window can be aggregated by row and edge. In §1.3, for example, count changes alone affect the second document. To avoid scanning all documents for each rule, the algorithm first accumulates position sensitivities on the corresponding rows and edges. Each rule then accesses only the statistics it can affect.

**General replacement boundaries.** Record neighbors of non-overlapping matches and assign a shared edge between adjacent matches to the right side of the earlier block. Aggregate bigram and trigram count changes by actual token IDs. Keep the continuation total if the training fold has no source match; use a uniform base if that total is zero. Right-side replay combines existing successors of the full destination string with successors transferred from the source. Intersections of large successor sets are still estimated.

**New IDs and the prior.** Growing the vocabulary from $`V`$ to $`V'`$ adds $`\log_2(V'/V)`$ bits at a pure-prior position. If the prior contributes a fraction $`\rho`$ of the final probability, changing vocabulary size alone produces a relative change of $`\rho(V/V'-1)`$. Subtract positions covered by local replay before approximating the rest by moments.

![Probabilities and reference backoff masses on the original stream yield serial gating adjoints pooled through the FP64 hot table. Each rule uses these to estimate the cost of count changes.](assets/perturbation_emit_settle_en.svg)

**First- and second-order approximations.** Consider a local variable $`x`$. For probability $`P_i`$ at position $`i`$, define $`r_i=(\partial P_i/\partial x)/P_i`$. In a smooth region the loss derivative is $`-r_i/\ln 2`$. The sensitivities propagated from loss to intermediate variables are called **adjoints**. Pooling $`\sum_i r_i`$ lets us estimate the first-order effect of a given $`\Delta x`$ over many positions.

To retain curvature information, let $`u_i`$ be an estimated relative change in probability, for instance $`u_i=r_i\Delta x`$. Set $`M_1=\sum_i u_i`$ and $`M_2=\sum_i u_i^2`$. For small $`u_i`$,

$$
-\sum_i\log_2(1+u_i)\approx\frac{-M_1+M_2/2}{\ln 2}.
$$

`hessian_log_loss` also uses a moment-matching approximation. For $`M_1\ne0`$ and $`M_2\gt0`$, replacing the original group by an effective count $`M_1^2/M_2`$ of equal changes $`M_2/M_1`$ preserves both sums. On the ordinary logarithmic branch, the estimate is

$$
-\frac{M_1^2}{M_2}\log_2\left(1+\frac{M_2}{M_1}\right).
$$

For six positions each gaining 10%, this recovers $`-6\log_2(1.1)`$. Unequal changes generally leave the loss underdetermined by these two moments. The implementation uses a quadratic expansion for small ratios and a `safe_log1p` continuation near $`-1`$. When direct and backoff mass change in opposite directions, `split_channel_log_loss` estimates the two channels separately and uses a cross term for the interaction.

**Updates to affected rows.** The implementation groups this work into two steps:

1. Collect count changes. `emit_left_1step` and `emit_left_deep` handle immediate and longer left contexts. `emit_right_dfs` explores successors. `emit_internal_B` handles transitions inside the expansion. The search has its own depth limits, including `kMaxRightDepth` of 16 for rightward traversal, distinct from the position window in §4.3.
2. Combine count changes with pooled sensitivities. `settle_base_delta` handles empirical and continuation unigrams, `settle_row_edge_and_zero_birth` handles row and edge changes including newly positive counts, and `settle_layer_birth` handles newly active contexts.

**Correction for local coverage.** For some rows and edges, `row_locs` or `loc_occ` records local coverage. For $`n\gt0`$ occurrences of which $`l`$ were handled locally, `keep_frac` scales the pooled quantity by $`\max(0,1-l/n)`$. Suppose two positions have sensitivities 1 and 3 and the first has already been handled. Proportional scaling leaves 2, whereas subtracting the first position explicitly leaves 3. The proportional correction can therefore introduce approximation error of its own.

**Sparse storage.** On the unbounded fast path, let $`K`$ count distinct effective rules. With at least 4,096 explicit states (`n_states`) and $`24K\lt V`$, the implementation premarks the rows and edges that need sensitivity buffers and allocates double-precision sparse arrays directly. Otherwise it uses dense storage.

**High-frequency slots and floating-point accumulation.** A frequent token or context row can accumulate hundreds of thousands of sensitivity updates spanning wide magnitudes. The unbounded fast path accumulates both empirical and continuation unigram statistics in double precision. In dense mode, cold rows and edges use compact single-precision structures. To reduce rounding error in long sums, `TaggedSink<LoT, HiT>` redirects frequent slots to double-precision hot tables using in-band tags:

| Slot type (cold / hot) | Cold size | In-band tag and index encoding | Hot table |
| :--- | :---: | :--- | :--- |
| `RowGradF` / `RowGradD` | 28 B | Quiet-NaN tag `kHiTag = 0x7FC00001` in `R1_a`, 32-bit index in `R1_g` | `hi_row_grad` |
| `EdgeSlot12` / `EdgeSlotD` | 12 B | Quiet-NaN tag `kHiTag = 0x7FC00001` in `raw_a`, 32-bit index in `raw_r2` | `hi_n3_slot` |

Before scanning, `prepare_candidates` selects separate row and edge frequency thresholds from `{256, 1024, 4096, 16384, 65536}`, targeting capacities of `max(65536, n_states/32)` and `max(65536, E_n3/32)` respectively. Length-one context rows have priority. Each worker batches double-precision updates in `FastWriteCache`. On flush, `TaggedSink::add` routes tagged slots to the double-precision hot tables and writes the remaining slots in single precision. Parallel reduction order can still affect last-bit rounding and flip the sign of a delta close to zero.

## 5. Prefix-cache perturbation

With `cache=True`, splitting affects the prefix cache in two ways. Changes to local suffix matches can be replayed near the source token. Changes to prefix length and word counts can persist to the end of the document. The fast path estimates their cumulative effect using prefix sums. This section covers the 324-gate hierarchical prefix cache (313 higher-order gates plus 11 independent order-1 gates).

### 5.1 Global distribution and serial cache adjoint

At each original position, `cache_query_only` uses the preceding tokens to predict $`P`$. It records the unigram retention gate $`\pi_0`$ (in `k_0`), the cumulative suffix retention $`K_{\mathrm{suf}} = \prod_t \pi_t`$ (in `K_eff`), and the matched Patricia-trie segments in `QueryPath`. Holding document counts and the discrete $`b_{\mathrm{ref}}`$ bin fixed, the serial gating identity of §3.3 yields a single bit-loss derivative with respect to the global probability:

$$
w_p = \frac{\partial\ell}{\partial p_{\mathrm{glob}}} = -\frac{K_{\mathrm{suf}}\pi_0}{P\ln 2}.
$$

Each row and edge in the global backoff chain receives the factor `invP_eff` $`= K_{\mathrm{suf}}\pi_0 / P`$. The weight reaching the unigram base is $`b K_{\mathrm{suf}}\pi_0 / P`$. The negative sign and `kInvLn2` are applied at finalization.

### 5.2 Prefix statistics within the split block

The prefix before position $`i`$ contains $`i`$ tokens. Let $`c_x`$ count token $`x`$ and $`h=c_w`$ count the source $`w`$. Write $`m_x`$ for the multiplicity of $`x`$ in the replacement and $`m_x^{(j)}`$ for its multiplicity among the first $`j`$ pieces. When predicting piece $`j`$, starting at zero, the edited prefix length, count, and number of distinct types are

$$
Z_j' = i + s h + j,
\qquad
c_{x,j}' = c_x + (m_x - \mathbf{1}[x = w]) h + m_x^{(j)},
\qquad
U_j' = \sum_x \mathbf{1}[c_{x,j}' \gt 0].
$$

For example, suppose `w` splits into `[a, a, b]` and the preceding sequence is `[w, x]`. When predicting the second `a` in the next occurrence of `w`, the expanded prefix is `[a, a, b, x, a]`. Its length is five, `a` occurs three times, and there are three types. The term $`m_x^{(j)}`$ accounts for pieces already read in this split.

`cache_split_step` evaluates the unigram prefix tier directly from the formula above via `cache_uni_step` at the updated $`b_{\mathrm{ref}}`$ bin. To avoid rebuilding a separate suffix trie per candidate, it replays the suffix octave bands (`[1,1], [2,2], [3,4], [5,8], [9,16], [17,32], [33,64]`, mapped to the 5 suffix depth bins `1, 2, 3..4, 5..8, 9+`) on **the original Patricia trie**. Each suffix band blends the empirical count ratio $`c/Z`$ with the recency indicator via the recency gate $`\psi_{\mathrm{rec}}`$ (for $`U \gt 1`$; deterministic $`\mathbf{1}[c \gt 0]`$ when $`U = 1`$):

$$
q_{\mathrm{loc}} = \psi_{\mathrm{rec}} \thinspace \mathbf{1}[\text{hit last}] + (1 - \psi_{\mathrm{rec}}) \frac{c}{Z},
\qquad
p \leftarrow \pi_{\mathrm{suf}} p + (1 - \pi_{\mathrm{suf}}) q_{\mathrm{loc}},
$$

where $`\pi_{\mathrm{suf}}`$ is indexed by depth band, $`b_{\mathrm{ref}}`$ bin, and $`(Z, U)`$ bin. Replay splits into two cases:

- **First piece ($`j=0`$):** if $`a_0=w`$, reuse the successor statistics along `orig_path`. Otherwise transfer the count of $`w`$ to $`a_0`$ ($`c'=c_{a_0}+c_w`$). Reduce the distinct successor count by one if both counts were positive. A recency hit occurs if either token occupied the latest position `ref_pos`.
- **Later pieces ($`j \ge 1`$):** walk `TrieCursor` after appending the first $`j`$ pieces to the original prefix, coalescing identical consecutive depths in `SegRun`. For $`d\le j`$, each of the `h_src` earlier splits contributes one internal transition; at greater depth, inject the count of successor $`w`$ from `orig_path` at depth $`d-j`$, comparing `ref_pos` on both sides to determine the recency hit.

Several splits can create new suffixes spanning multiple blocks. This is where suffix replay can differ from rebuilding, even with exact prefix unigram counts.

For general replacement, `GenMatchHistory` indexes all earlier matches of each rule in the current document using a compressed reverse trie. Querying before insertion gives counts and the latest preceding position at each depth of the original left context. Match history is complete; suffix depth follows the 64-token prefix-cache limit. Reconstruction of edited contexts remains approximate.

### 5.3 Replay of both chains in the right-side window

For target position $`i=e+1+t`$ from §4.3, the cache path uses $`0\le t\lt8`$. `cache_right_step` receives the updated global probability $`p_{\mathrm{glob}}`$ and anchor reference backoff $`b_{\mathrm{ref}}`$, runs `cache_uni_step` on the original unigram frequencies at the updated $`b_{\mathrm{ref}}`$ bin, and replays the cached suffix path in three serial segments (depth capped at 64, each band using the empirical count ratio $`c/Z`$ and the recency gate $`\psi_{\mathrm{rec}}`$):

1. **Short suffixes** (depth 1 through $`t`$): reuse the original counts in `orig_path` and look up $`\pi_{\mathrm{suf}}`$ under the updated $`b_{\mathrm{ref}}`$ bin.
2. **Bridge layers** (depth $`t+j`$, $`1\le j\le s`$): pool the document successor rows for $`a_{k-j}\cdots a_{k-1}R_t`$ and $`wR_t`$. Here the units are **occurrences in the document**: add counts and totals, compute `union_size` for the distinct successor count, and take the recency hit from the later `ref_pos`.
3. **Long suffixes**: shift original depth $`d\gt t`$ to $`d+s`$ and evaluate octave bands at the shifted depth range.

**Decomposition of the difference between chains.** Hold prefix unigram counts fixed. Write $`b_0,b_1`$ for anchor reference backoff masses before and after updating the global inputs, with corresponding unigram outputs $`r_0,r_1`$. Let $`T_0,T_1`$ represent the original and bridged serial suffix paths. Define

$$
P_{ij}=T_j(r_i;b_i),\qquad P_{\mathrm{fr}}=T_0(r_1;b_0).
$$

$`P_{\mathrm{fr}}`$ updates the unigram output while retaining the suffix gates of $`b_0`$. Scoring the two changes separately gives $`\Delta_{\mathrm{sep}}=-\log_2(P_{\mathrm{fr}}/P_{00})-\log_2(P_{01}/P_{00})`$. Joint replay gives $`\Delta_{\mathrm{joint}}=-\log_2(P_{11}/P_{00})`$. For positive probabilities away from clipping, the difference is

$$
\Delta_{\mathrm{joint}} - \Delta_{\mathrm{sep}}
= -\log_2\frac{P_{10}}{P_{\mathrm{fr}}} -
\log_2\frac{P_{11}P_{00}}{P_{10}P_{01}}.
$$

The first term is the gate-bin correction; the second captures the interaction between the two bridges.

Check the two corrections with a one-layer gated example. Take $`T_j(r;b)=\pi(b) r + \bigl(1-\pi(b)\bigr) q_j`$ with gate values $`(\pi(b_0),\pi(b_1))=(7/10, 41/50)`$, local probabilities $`(q_0,q_1)=(1/2,3/4)`$, and inputs $`(r_0,r_1)=(1/4,1/3)`$. Substitution gives

| $`P_{00}`$ | $`P_{01}`$ | $`P_{10}`$ | $`P_{11}`$ | $`P_{\mathrm{fr}}`$ |
| ---: | ---: | ---: | ---: | ---: |
| $`13/40`$ | $`2/5`$ | $`109/300`$ | $`49/120`$ | $`23/60`$ |

The separate estimate is $`-0.53772`$ bits. Adding the gate correction $`0.07731`$ and the interaction $`0.13111`$ gives approximately $`-0.32931`$ bits jointly. The identity holds for the specified paths. Replay itself is a local approximation.

### 5.4 Exact unigram-layer derivatives and interval aggregation

**Prefix length and distinct word count.** In the figure, each split `w → a b` increases the prefix length at later positions by one. The change in the distinct word count depends on the presence of `w`, `a`, and `b` before and after replacement.

![Two source occurrences and two first occurrences of pieces: the length change rises from one to two, while the type change falls from one through zero to minus one.](assets/perturbation_prefix_settle_en.svg)

At a non-source position with a nonempty prefix, let $`Z_0,U_0,c_0`$ denote prefix length, distinct types, and target count, with excess count $`E_0 = Z_0 - U_0`$. Starting from the [gated cache unigram layer](algorithm_en.md) (`cache_uni_step`), write the serial suffix chain as an affine map:

$$
\begin{aligned}
q_{\mathrm{unif}} &= \frac{\mathbf{1}[c_0 \gt 0]}{U_0},
&q_{\mathrm{exc}} &= \frac{\max(c_0 - 1, 0)}{E_0} \quad (Z_0 \gt U_0), \\
p_{\mathrm{uni}} &= \pi_0 p_{\mathrm{glob}} + (1 - \pi_0)\bigl[\phi_0 q_{\mathrm{exc}} + (1 - \phi_0) q_{\mathrm{unif}}\bigr],
&P &= R_{\mathrm{suf}} + K_{\mathrm{suf}} p_{\mathrm{uni}}.
\end{aligned}
$$

When $`Z_0 = U_0`$ no repeats exist in the prefix, so $`\phi_0 = 0`$ and $`p_{\mathrm{uni}} = \pi_0 p_{\mathrm{glob}} + (1 - \pi_0) q_{\mathrm{unif}}`$. The gates $`(\pi_0, \phi_0)`$ are indexed by `u0_bin_of(Z_0, U_0)` (and the 4-bin coarsened $`b_{\mathrm{ref}}`$ bucket for higher orders; at `order=1, cache=True`, `dispatch_unigram_cache_gains` uses its own independent 11-gate table with $`K_{\mathrm{suf}} = 1`$).

Holding global inputs, target count, the active gate bin, and the suffix map fixed, differentiating `cache_uni_step` yields exact partial derivatives:

- For $`Z_0 \gt U_0`$:

$$
\frac{\partial p_{\mathrm{uni}}}{\partial Z_0} = -(1 - \pi_0)\phi_0 \frac{q_{\mathrm{exc}}}{E_0},
\qquad
\frac{\partial p_{\mathrm{uni}}}{\partial U_0} = (1 - \pi_0)\left(\phi_0 \frac{q_{\mathrm{exc}}}{E_0} - (1 - \phi_0)\frac{q_{\mathrm{unif}}}{U_0}\right).
$$

- For $`Z_0 = U_0`$: $`\partial p_{\mathrm{uni}}/\partial Z_0 = 0`$ and $`\partial p_{\mathrm{uni}}/\partial U_0 = -(1 - \pi_0) q_{\mathrm{unif}} / U_0`$.

Following the implementation, write $`g_i`$ for the bit-loss derivative with respect to length and $`u_i`$ for the **negative** bit-loss derivative with respect to distinct types, evaluated in `cache_query_only`:

$$
g_i = \frac{\partial \ell}{\partial Z_0} = -\frac{K_{\mathrm{suf}}}{P \ln 2}\frac{\partial p_{\mathrm{uni}}}{\partial Z_0},
\qquad
u_i = -\frac{\partial \ell}{\partial U_0} = \frac{K_{\mathrm{suf}}}{P \ln 2}\frac{\partial p_{\mathrm{uni}}}{\partial U_0}.
$$

For changes $`\Delta Z_i`$ and $`\Delta U_i`$, the linearized change in loss is $`g_i\Delta Z_i-u_i\Delta U_i`$. Let $`\mathcal A`$ contain the distinct pieces and $`\mathcal V_i`$ the original prefix types. Then

$$
\Delta U_i = \mathbf{1}[c_w(i) \gt 0]\cdot\Bigl(\bigl|(\mathcal V_i \setminus \lbrace w \rbrace) \cup \mathcal A\bigr| - |\mathcal V_i|\Bigr).
$$

**Changing the order of summation.** Let $`S_v(j)=\sum_{i\lt j}v_i`$ and $`I_v(e,j)=S_v(j)-S_v(e+1)`$ for the open interval $`(e,j)`$. Between source position $`e`$ and the next source or document end $`e^+`$, the length change is always $`sh`$, with $`h`$ including the occurrence at $`e`$. The type change falls by one **after** predicting the first original occurrence of a non-source piece. Let $`J`$ collect those first occurrences within the interval. Its linear contribution is

$$
sh I_g(e,e^+)-\Delta U_{e^+} I_u(e,e^+)-\sum_{j\in J} I_u(e,j+1).
$$

The last term accounts for the contribution of each extra type until it ceases to be extra. In the diagram the second interval is $`(2,7)`$, with $`J=\lbrace3,5\rbrace`$ and a final type change of $`-1`$. The type term is $`I_u(2,7)-I_u(2,4)-I_u(2,6)=-u_3+u_6`$. The code in `close_interval` accumulates savings and reverses the sign for the public bit delta.

With prefix sums, each interval sum and each first-occurrence correction take constant work. The whole document also requires scanning, registering pieces, and walking the candidate list `active_pool` for the current token.

**Hit correction (`cache_hit_gain_corr`).** At positions 3 and 5 in the diagram, the inserted `a` and `b` also change the count of the target itself. When the target is a replacement piece and $`\Delta c \gt 0`$, `active_pool` already identifies the affected candidates. `cache_hit_gain_corr` re-evaluates `cache_uni_step` at $`(Z_0 + \Delta Z, U_0 + \Delta U, c_0 + \Delta c)`$ (handling `u0_bin` crossings and the $`Z_0 = U_0 \to Z_0 \gt U_0`$ transition), forms $`P'_{\mathrm{pre}} = \max\bigl(0, P + K_{\mathrm{suf}}(p'_{\mathrm{uni}} - p_{\mathrm{uni}})\bigr)`$, and subtracts the linear term already covered by interval summation. With the public sign convention this gives

$$
\Delta_{\mathrm{hit,corr}}=\bigl[\ell(P'_{\mathrm{pre}})-\ell(P)\bigr]-\bigl(g_i\Delta Z-u_i\Delta U\bigr).
$$

Adding the correction to the linear term recovers the exact unigram loss difference at fixed global inputs and the original suffix map. On non-target tokens whose $`(Z_0, U_0)`$ crosses a `u0_bin` threshold, interval aggregation uses the smooth within-bin derivatives $`(g_i, u_i)`$, which is a source of approximation error; interactions with simultaneous global-chain or cached-suffix changes at the same position can also contribute error.

The order-one cache approximation corrects for the training fold of each document containing the source. For documents without a match, it also evaluates the fold correction when the document contains at least 1/32 of the training tokens. Other unmatched documents use a global approximation to denominator changes. At most 32 documents per batch need this additional pass over all candidates.

### 5.5 Discrete bins and the prediction probability floor

The hierarchical gated cache maps the anchor reference backoff $`b_{\mathrm{ref}}`$ into 7 discrete bins via `b7_of` (thresholds $`0.15, 3\times 10^{-2}, 5\times 10^{-3}, 5\times 10^{-4}, 3\times 10^{-5}, 10^{-6}`$, coarsened to 4 bins for $`\pi_0`$), so gate lookup has no logarithmic singularity. Numerical clipping applies only at the per-token log-loss floor $`10^{-300}`$ (`kProbFloor`); `cache_query_only` computes unigram derivatives $`(g_i, u_i)`$ only when $`10^{-300} \lt P \lt 1`$.

## 6. Execution order and source map

### 6.1 Update order for the prefix cache

The pseudocode below follows the dependencies in the unbounded-order fast path. Candidates at one position must see the same read-only prefix. Update the cache with the observed token after processing those candidates.

```text
Prepare rules, matching index, sensitivity buffers, and FP64 TaggedSink hot tables
For each document:
    Prepare LOO statistics if needed; reset the cache and candidate windows
    For each original position i:
        Predict the original token, backoff mass, and b_ref; record the suffix chain
        If caching, query the prefix and compute P, K_suf*pi0, and unigram derivatives
        Pool base sensitivities along the backoff chain (routing hot slots to FP64)
        Process hits and first occurrences for candidates containing this piece
        Replay active right windows; stop the old window on source recurrence
        At a source, close the prior interval, score the split, and open a window
        Advance prefix sums; if caching, write the original token once
    Close any remaining intervals at the document end
Combine worker statistics
For each effective rule:
    Collect count changes and estimate the global loss change
    Combine local and global terms; return after minus before in input order
```

### 6.2 Source code index

Batch evaluation starts at `Session::delta_bits` in [`_core.cpp`](../any_gram/_core.cpp). Section 1.4 lists the evaluation paths. Bracketed numbers refer to source sections.

| Computation | Source section | Main symbols |
| :--- | :--- | :--- |
| Deduplication, dispatch, and recalibration | `[5]`, `[6.9]`, `[7]` | `Batch`, `delta_bits`, `fit_joint`, `solve_joint` |
| Unigram counts and 11-gate unigram cache | `[6.1]`, `[6.9]` | `Unigram`, `dispatch_unigram_cache_gains` |
| Shared bigram statistics and finite-order rebuilds | `[5]`, `[6.9]`, `[7]` | `BigramDeltaEngine`, `build_index`, `em_tree_train_bits` |
| Backoff rows, moment estimates, and FP64 hot tables | `[6.1]` | `Row`, `hessian_log_loss`, `TaggedSink`, `RowGradD`, `EdgeSlotD` |
| Document exclusion statistics | `[5]` | `ExclTable`, `ExclNode` |
| State access and intersection reuse | `[6.3]`, `[6.4]` | `FastStats`, `CandidateIndex`, `BridgeBank`, `BridgeMemo` |
| Recording the suffix chain | `[6.8]` | `StepOutT`, `StepTraceT`, `score_step_fast_loo` |
| Split blocks and right bridges | `[6.5]`, `[6.8]` | `del_bridge_layer`, `del_score_step`, `del_score_restored` |
| Candidate preparation, document scan, and worker reduction | `[6.6]`, `[6.8]` | `LooCtx`, `prepare_candidates`, `scan_corpus`, `scan_corpus_local` |
| Cache query, replay, and hit correction | `[4b]` | `cache_uni_step`, `cache_query_only`, `cache_split_step`, `cache_right_step`, `cache_hit_gain_corr` |
| Interval sums on the cache path | `[6.9]` | `scan_corpus_cache`, `CacheDocCand`, `close_interval` |
| Global count effects and loss aggregation | `[6.7]` | `accumulate_global_adjoint`, `finalize_gains` |

### 6.3 Validation cases and criteria

The following cases isolate individual calculations on small corpora. The [test documentation](../tests/README_en.md) lists the automated checks.

| Property | Case and criterion |
| :--- | :--- |
| Excluding the only document | Split a token at order one with fixed vocabulary size and verify the uniform prediction of §4.1. |
| Duplicate documents | Check which pairs survive after removing one copy. Exclusion requires a whole-document match. |
| Rows sharing multiple successors | Check the discount sum and total probability in the example of §4.3. |
| Row totals crossing a boundary | Recompute the discount bin when moving between 4 and 5, 32 and 33, or 256 and 257. |
| Source appears in its own expansion | Expand original matches only once. Use §1.4 to check whether the batch stays on a fast path or triggers recalibration. |
| Adjacent sources | The first window stops before the next source. The second split now follows the last piece of the first. |
| First original occurrence of a piece | At positions 3 and 5 of §5.4 the type change updates after scoring the position. |
| Several rules share one piece | Compute $`\Delta c`$ using each rule's multiplicity and source count separately. |
| Fixed-gate bigram agreement | At `order=2`, verify `BigramDeltaEngine` against a fixed-gate index rebuild for each `cache` and `loo` setting. |
| Single and batch results differ | Check that the whole batch uses the same path, then inspect sparse/dense FP64 `TaggedSink` parity and floating-point reduction order. |

## 7. Interactions between replacement rules and pruning error

`delta_bits(rules)` evaluates each edit relative to the same starting corpus. Even with `exact=True` for every rule, multiple edits can affect the same count row. Their individual deltas need not sum to the effect of the whole batch.

To analyze one pruning round, fix a set $`D`$ of source tokens with one split per token. Assume an acyclic dependency graph so recursive expansion terminates. Recalibrate each edited corpus under the same document-level LOO settings and measure all changes relative to the original cost.

| Delta | Stream used for refitting | Vocab size |
| :---: | :--- | :---: |
| $`\Delta_B`$ | Expand all selected sources in $`D`$ simultaneously once in the original token stream | Original $`V`$ |
| $`\Delta_Q`$ | Recursively expand those splits until every piece lies outside $`D`$ | Original $`V`$ |
| $`\Delta_{\mathrm{seg}}`$ | Re-encode original bytes with the pruned tokenizer, keeping original IDs for surviving tokens | Original $`V`$ |
| $`\Delta_R`$ | Same re-encoded stream using the next round's compacted internal vocabulary | New $`V'`$ |

For example, select `abc → (ab, c)` and `ab → (a, b)` together. The input `abc ab` becomes `ab c a b` after one simultaneous expansion, then `a b c a b` after recursive expansion. If `bc` survives, retokenization can instead produce `a bc a b`. Consecutive calls to `replace()` act in call order. To reproduce the first row, mark all matches on the original sequence.

Let $`S_{\mathrm{fast}}=\sum_{w\in D}\widehat\Delta_w`$ and $`S_{\mathrm{refit}}=\sum_{w\in D}\Delta_{\mathrm{refit}}(w)`$. Adding and subtracting adjacent checkpoints gives

$$
\begin{aligned}
\Delta_R-S_{\mathrm{fast}}={}&(S_{\mathrm{refit}}-S_{\mathrm{fast}})+(\Delta_B-S_{\mathrm{refit}}) \\
&+(\Delta_Q-\Delta_B)+(\Delta_{\mathrm{seg}}-\Delta_Q)+(\Delta_R-\Delta_{\mathrm{seg}}).
\end{aligned}
$$

In order, the terms measure the gap between estimates and individual recalibrations, interactions within a batch, nested expansion, retokenization, and vocabulary compaction. Even with identical segmentation, shrinking the vocabulary changes the smoothing distribution. To assess generalization, retokenize the same held-out texts with each tokenizer and score the resulting sequences.

## 8. Fast estimates versus per-rule refits

For a batch of in-vocabulary rules, three calls to `delta_bits()` separate the two errors in §2.2. Check that the entire batch qualifies for the unbounded fast path in §1.4. Choose a finite order greater than every document length before and after editing. This covers all available contexts while rebuilding counts with the original gates, giving $`\Delta_{\mathrm{fix}}`$. Rules introducing new IDs trigger finite-order recalibration and cannot provide a fixed-gate reference this way.

```python
import numpy as np
from any_gram import AnyGram

docs = [[2, 1], [2, 3], [0, 1, 3], [0, 1, 0, 1]]
rules = [([2], [0, 1]), ([3], [1, 0]), ([0, 1], [2])]
with AnyGram().fit(docs) as lm:
    for cache in (False, True):
        opts = dict(loo=1, cache=cache)
        fast = lm.delta_bits(rules, order='inf', **opts)
        fixed = lm.delta_bits(rules, order=2**31-1, **opts)
        refit = lm.delta_bits(rules, order='inf', exact=True, **opts)
        print(cache, 'fixed - fast:', fixed - fast, 'refit - fixed:', refit - fixed)
        print('false selections:', np.count_nonzero((fast < 0) & (refit >= 0)))
        print('misses:', np.count_nonzero((fast >= 0) & (refit < 0)))
```

Select a rule when $`\Delta\lt0`$. A negative estimate with a nonnegative refit is a **false selection**; the reverse is a **miss**. Verifying negative estimates can remove false selections. To assess misses, also verify a sample of rejected rules. When source frequencies vary widely, stratify the sample by frequency and evaluate each sampled rule on the full corpus.

To compare rules across frequencies, divide each absolute error by the number of non-overlapping matches $`m_r`$ and average over rules to obtain mean absolute error per occurrence. See [Benchmarks](benchmarks_en.md) for larger evaluations. When pruning, also account for the interactions in [Section 7](#7-interactions-between-replacement-rules-and-pruning-error) and evaluate the resulting tokenizer on held-out BPB.
