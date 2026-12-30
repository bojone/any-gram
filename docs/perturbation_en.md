[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Perturbation** · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](perturbation.md)

# Replacement perturbations: definitions, algorithms, and error analysis

A replacement delta measures the change in prediction cost on the training corpus after applying one rule. `delta_bits()` measures the change in bits and `delta_bpb()` in bits per byte. Both subtract the original cost from the edited cost, so a negative value indicates savings. Each rule in a batch starts from the same original corpus.

Splitting `ab → a b`, merging `a b → ab` and moving a boundary `ab c → a bc` all change global counts. Even documents without a match can change in prediction cost. The unbounded-order fast path scores the original corpus once per batch, recomputes costs near matches and estimates changes elsewhere. Refitting each rule separately provides a reference for checking these estimates.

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

An edit changes counts and within-document histories. Calling `fit()` on the edited corpus can also change the gates. The two evaluation modes differ in how they handle these effects.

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

First deduplicate the rules. Identity rules and rules with no matches return zero and are ignored when selecting the path. Write $`p=|u|, q=|v|`$. The unbounded fast path supports $`1\le p,q\le 256`$ and assigns each rule to one of two branches:

- **In-vocabulary split** (split for short): $`p=1, q\ge 2`$, every destination ID is below $`V`$, and the source token does not appear on the right side.
- **General replacement**: all other rules, including merges, equal-length edits, many-to-many substitutions, splits introducing new IDs, and in-vocabulary splits whose right side contains the source.

Both branches can run in one batch. The unbounded and unigram-cache fast paths each require every effective rule in the batch to qualify. Finite orders $`\ge 2`$ partition rules by whether they introduce new IDs.

| Query | Path for `exact=False` |
| :--- | :--- |
| `order=1, cache=False` | `Unigram` computes the exact closed-form count delta for any rule, including merges and new IDs. |
| `order=1, cache=True` | Use the 11-gate unigram cache (`dispatch_unigram_cache_gains`) on a nonempty corpus when every effective rule has $`p=1, 2\le q\le 256`$ and all destination IDs are below $`V`$. The destination may contain the source. |
| `order=2` | For in-vocabulary rules and a stream of length $`\le 2^{25}`$ including separators, `BigramDeltaEngine` shares the original bigram statistics to compute exact fixed-gate deltas without building a suffix array. Longer streams use the index rebuild in the next row. |
| Finite `order >= 3` | For each in-vocabulary rule, rewrite the corpus, rebuild the index with `build_index`, and rescore in full with the original gates. |
| `order='inf'` | `PerturbTurboEngine<IdxT>` shares one scoring pass across the batch. An active cache supports both negative and nonnegative `loo`; otherwise `loo >= 0` is required. Splits flagged by the overlap check in §4.4 receive a separate index rebuild and a full scoring pass at the original gates. |
| Other cases | Rewrite and recalibrate per rule (`fit_joint`). This includes new IDs at finite `order >= 2` and batches ineligible for the unigram-cache or unbounded-order fast path. |

All finite orders support both `loo < 0` and `loo >= 0`. With `exact=True`, every case except uncached unigrams uses per-rule recalibration. Before the shared unbounded scoring pass, each rule whose source can overlap itself and occurs more than once requires an extra pass to count non-overlapping matches by document (§4.2).

With `cache=True`, unbounded-order scoring replays the cache for the edited prefix. Even when the original document consists of a single token, the second and later pieces of a split have a nonempty history. The fast path requires a nonempty corpus with at least four symbols including separators. `can_run_turbo` checks the document count, maximum document length, index ranges, batch dimensions, and local counts: each token frequency must be below $`2^{30}`$ for a 32-bit index or $`2^{31}`$ for a 64-bit index. Exceeding a limit sends the batch to per-rule recalibration.

**Each edit is independent, and the batch shares one scoring pass.** On the unbounded fast path, an in-vocabulary split whose destination contains the source uses the general replacement branch. The example compares an ordinary split evaluated alone and in a mixed batch:

```python
import numpy as np
from any_gram import AnyGram

split = ([2], [0, 1])
self_split = ([2], [2, 1])
docs = [[2, 1], [2, 3], [0, 1, 3], [0, 1, 0, 1]]
with AnyGram().fit(docs) as lm:
    single = lm.delta_bits([split])[0]
    mixed = lm.delta_bits([split, self_split])
    np.testing.assert_allclose(mixed[0], single, atol=1e-12, rtol=0)
    print(f'{single:.4f}  {mixed[0]:.4f}')
```

Both results refer to the same split. Adding a self-containing rule keeps the batch on the fast path if it still meets the dispatch, corpus and capacity conditions above. Changing the batch size may switch the [accumulator layout](#44-global-estimates-outside-the-local-window) and slightly affect rounding. Use `exact=True` for per-rule verification.

## 2. Decomposition of the change in loss

### 2.1 Alignment of positions before and after replacement

For any $`p\to q`$ rule, partition each original document into blocks. Each non-overlapping match occupies one block of $`p`$ tokens; every untouched token occupies a block of its own. Align the edited blocks in the same order. A matched block now has length $`q`$ and every other block still has length 1. For the merge `[a, b, x, a, b] → [w, x, w]`, the first block compares the cost of predicting `w` with the sum of the original costs of predicting `a` and then `b`.

The figure shows the reverse operation, a split $`w\to(a_0,\ldots,a_{k-1})`$ with $`s=k-1`$. Each original block now consists of one token $`x_i`$ at position $`i`$. Set $`o_0=0`$ and $`o_{i+1}=o_i+1+s\mathbf{1}[x_i=w]`$. The edited block is $`[o_i,o_{i+1})`$, with boundaries `[0, 2, 3, 5]` in this example.

![Source positions map to multi-piece blocks on the left; remaining positions belong to the right; all blocks contribute to parameter refitting](assets/perturbation_blocks_en.svg)

Let $`S`$ be the set of matched blocks, with $`i`$ indexing both document and block. The **left side** denotes the loss change in matched blocks. The **right side** covers all remaining blocks, including those in documents without a match. The table decomposes the loss change at fixed vocabulary size. The base includes empirical and continuation unigram distributions. Upper layers are rows with nonempty contexts.

| Path | Scored sequence & prefix cache | Base counts | Upper counts | Gate parameters |
| :---: | :---: | :---: | :---: | :---: |
| $`A_i`$ | Original | Original | Original | Original |
| $`H_i`$ | Edited | Original | Original | Original |
| $`I_i`$ | Edited | Edited | Original | Original |
| $`C_i`$ | Edited | Edited | Edited | Original |
| $`F_i`$ | Edited | Edited | Edited | Recalibrated |

Each letter denotes the sum of token costs in a block. With LOO enabled, exclude one copy by the same document index from the corresponding version of each statistic. The cache starts empty and follows the scored sequence. $`H`$ and $`I`$ are intermediate quantities for isolating effects. Compare $`A\to C\to F`$ in matched blocks and $`A\to H\to C\to F`$ elsewhere:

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

For new IDs, use the original vocabulary for $`A`$ and the enlarged vocabulary for $`C,F`$. This assigns the effect of vocabulary growth to the fixed-gate term without asking the original model to score new IDs. In either case,

$$
\Delta_{\mathrm{refit}} - \widehat\Delta
= (\Delta_{\mathrm{refit}} - \Delta_{\mathrm{fix}}) +
(\Delta_{\mathrm{fix}} - \widehat\Delta).
$$

The first term, $`\Delta_{\mathrm{param}}`$, measures gate recalibration. The second measures fast-estimation error at fixed gates. Even with the gate parameters frozen, counts can cross bin boundaries and select different gate values at a position. This effect belongs to $`\Delta_{\mathrm{fix}}`$.

**Conditions for freezing gates.** First-order cancellation in [Algorithm §2.4](algorithm_en.md#24-the-envelope-theorem-and-conditions-for-freezing-parameters) requires identical calibration and evaluation objectives, a smooth perturbation and a differentiable path of stationary points with a fixed set of active bounds.

`exact=True` repeats the one-pass stationary calibration in `fit()`, which can leave a gradient residual. `train_bits()` counts prediction cost alone, whereas calibration also includes the Beta prior. Query order, exclusion and cache settings can differ as well. Thus $`\Delta_{\mathrm{param}}`$ may contain a first-order term. [Section 8](#8-fast-estimates-versus-per-rule-refits) describes how to measure it.

## 3. From probabilities to bits

Count changes caused by a replacement propagate along the backoff chain to the final prediction. A change in one layer admits a direct finite difference. Rules affecting the same position can reuse the loss derivatives with respect to intermediate variables.

### 3.1 Probability propagation along the backoff chain

Each nonempty backoff layer applies $`(p, b) \mapsto (R_y + \gamma p,\thinspace \gamma b)`$ ([Algorithm §1.2](algorithm_en.md)). Composing an upper segment into $`(u, v)`$ (where $`v`$ is its product of backoff weights) gives $`P = u + v p`$. When both upper and lower segments change simultaneously:

$$
P' - P = (u' - u) + (v' - v) p + v' (p' - p).
$$

If the upper segment is fixed, the change from below is multiplied by $`v`$. If the upper weight also changes, $`v'`$ in the last term includes the interaction. For example, if $`p`$ increases by 0.1 and $`v`$ rises from 0.2 to 0.3, the last term contributes 0.03.

`Prediction` carries the predicted probability `p` and the calibrated backoff mass `backoff` (the product of the row weights $`\gamma`$). When caching, the model also computes a reference backoff mass `b_ref` to select cache gate bins. Let $`T`$ be the continuation row total and $`b_1,b_2,b_3`$ the numbers of successors with counts one, two and at least three. In the product for `b_ref`, each uniform order contributes a factor $`1/2`$ and each nonempty continuation row contributes $`\min(1,\tfrac{1}{2}(b_1+2b_2+3b_3)/T)`$.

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

### 3.3 Serial cache adjoint

Differentiating a single backoff row gives the probability differential

$$
\mathrm d p_{\mathrm{out}} = \mathrm d R_y + p \thinspace \mathrm d\gamma + \gamma \thinspace \mathrm d p.
$$

Fix the gate table, the bin of the reference mass $`b_{\mathrm{ref}}`$, and the prefix statistics. The unigram tier retains a fraction $`\pi_0`$ of the base probability $`p_{\mathrm{glob}}`$, and the suffix steps jointly retain $`K_{\mathrm{suf}}=\prod_{t=1}^m\pi_t`$ (empty product 1). Multiplying the log-likelihood derivative in [Algorithm §6.3](algorithm_en.md) by $`-1/\ln 2`$ gives the change in bits away from loss clipping:

$$
\mathrm d \ell = -\frac{K_{\mathrm{suf}} \pi_0}{P \ln 2} \thinspace \mathrm d p_{\mathrm{glob}}.
$$

Propagation to the unigram base adds a factor $`b`$, the product of the global backoff weights. With caching off, set $`K_{\mathrm{suf}}\pi_0=1`$. This partial derivative holds the bins and prefix statistics fixed. Section 5 covers the other effects.

**Two shares of a row.** Let the row output be $`a+g p`$ and let $`B`$ be the combined retention factor of the layers above it and the cache. The direct and backoff shares of the final probability are $`r_a=Ba/P`$ and $`r_g=Bgp/P`$. Multiplying the two terms by $`1+u_a`$ and $`1+u_g`$, respectively, with everything else fixed, changes the final probability by a fraction $`u_a r_a+u_g r_g`$. Thus `AdjointWriter` can pool the first and second moments of the two shares and their cross product by row, then reuse them across rules in the loss approximation of §4.4.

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

### 4.2 Left side: local replay of a matched block

Consider the unbounded fast path. Let $`u\to v`$ match at position $`e`$ with original history $`h`$. Starting from the original state there, predict the $`q`$ destination tokens in sequence and subtract the cost of the $`p`$ source tokens. The tilde denotes a local approximation to the edited predictions:

$$
\widehat\Delta_{\mathrm{left}}(e)=\sum_{j=0}^{q-1}\ell\bigl(\widetilde P(v_j\mid h\cdot v_{\lt j})\bigr)-\sum_{j=0}^{p-1}\ell\bigl(P(u_j\mid h\cdot u_{\lt j})\bigr).
$$

**General replacements.** `gen_score_match` predicts the whole destination at the match start. `GenDoc` accumulates the original costs token by token as the scan advances. The first token at a document start uses the empirical update in §4.1. Later steps estimate surviving and incoming edges along the continuation chain. Matches in the original stream are selected left to right without overlap. Local replay uses two additional approximations for the **training fold**:

- If the source can overlap itself, let $`O`$ and $`m_r`$ be its raw and non-overlapping counts in the full corpus. Given a positive raw count $`o`$ after exclusion, `gen_fold` estimates the fold match count as $`\max(1,\mathrm{round}(o m_r/O))`$. For four all-zero documents of lengths `3, 2, 2, 2`, the source `[0, 0]` has $`O=5,m_r=4`$. Excluding the first document leaves 3 matches; the estimate is 2.
- Except for the self-containing expansions below, a match in the fold changes the continuation total $`T`$ to $`\max(1,T+\texttt{dT\_est})`$, using a change estimated on the full corpus. With no matches, retain $`T`$ and use a uniform base if $`T=0`$. Global aggregation in §4.4 separately tallies observed boundary changes.

**Internal support.** Let $`a,b`$ be the multiplicities of a bigram $`(x,y)`$ inside the source and destination and $`C`$ its original corpus count. Internal edits change this count to $`C+m_r(b-a)`$. The change in the indicator of a positive count gives the pair's contribution to the continuation total. When estimating the left boundary transfer, first exclude old predecessors that lose all support when the internal source transitions are removed. For a destination token absent from the fold or occurring only inside matches, local replay counts distinct internal predecessors in the destination, adding the source predecessors for the initial token. For example, replacing `[0, 1]` with `[2, 2, 2, 2]` in two documents `[0, 1]` leaves just two edges, `(SEP, 2)` and `(2, 2)`, so the continuation total is 2.

**Self-containing expansion of a single token.** Suppose the destination $`v`$ contains the source token $`w`$ and has length at least two. Let $`F(x)`$ and $`L(x)`$ denote the first and last tokens of the edited block for $`x`$. Both equal $`x`$ when $`x\ne w`$, including for a document separator. Let $`E`$ be the bigram support in the training fold, where only the left token may be a separator. When the fold contains a match, the edited support is

$$
E'=\bigl\lbrace (L(x),F(y)):(x,y)\in E\bigr\rbrace
\cup\bigl\lbrace (v_{j-1},v_j):1\le j\lt q\bigr\rbrace.
$$

The continuation total is $`|E'|`$, and the continuation count for $`y`$ is the number of edges ending in $`y`$. For example, after `a → b a`, every `a` follows `b`, so $`c^{\ast\prime}(a)=1`$. In each training fold, `gen_fold` removes duplicate votes from common predecessors, common successors and internal pairs. The matched block uses this continuation base. Section 4.4 specifies which tokens to its right receive local updates. Longer contexts still use approximate local replay.

**Split case.** Set $`p=1,u_0=w,q=k,v_j=a_j`$, increasing the length by $`s=k-1`$. `split_dc0` computes the change in the corpus continuation total from bigram support. Local replay applies this increment to a training fold if it contains $`w`$ and the resulting total is positive. Otherwise it retains the original fold total. Suppose a split replaces $`w`$ by repeated copies of $`a`$ in a fold that contains $`w`$ but no $`a`$. Each copy then uses the same continuation count, $`c^\ast(w)+1-\mathbf{1}[(w,w)\in E]`$. The extra vote comes from the internal edge $`(a,a)`$. An existing $`(w,w)`$ maps to that same edge and must be counted only once.

For each left context, `del_score_split` extends the destination prefix one token at a time. Layers whose contexts lie entirely inside the block depend only on the rule and training fold. For repeated matches in a document, `SplitMemo` can reuse these layers while preserving composition from longest to shortest context. The prefix cache depends on position and is updated separately (§5).

Suppose $`r`$ distinct predecessors already vote for successor $`a_j`$ in a row, the split brings in $`z`$ predecessor types, and the sets overlap in $`d`$ types. After this transfer the continuation count is their union size $`r'=r+z-d`$. The table gives the effect on row statistics. Zero counts occupy no discount category:

| Sub-step | Row operation | Row total shift | Discount-bucket shift (evaluated at $`\mathrm{rbin}(Z')`$) |
| :--- | :--- | :---: | :--- |
| $`j = 0`$ ($`a_0 \ne w`$) | Delete $`w`$ edge, redirect to $`a_0`$ | $`-d`$ | Remove old $`r`$ and $`z`$ buckets; insert $`r'`$ bucket |
| $`j \ge 1`$ | Inject internal transition into $`a_j`$ | $`+z - d`$ | Remove old $`r`$ bucket; insert $`r'`$ bucket |

**Overlap estimation.** At depth $`m`$ the new context is the length-$`m`$ suffix of $`h\cdot a_{\lt j}`$. If $`m\lt j`$, both the context and its predecessor lie inside the split. The predecessor is always $`a_{j-m-1}`$. If the training fold contains $`w`$, this gives one vote. Check whether $`a_{j-m-1}\cdots a_j`$ already exists to decide if this vote is redundant.

For $`m\ge j`$, let $`h'`$ be the last $`m-j`$ tokens of $`h`$. The incoming set consists of the $`z=c^\ast(h'w)`$ distinct predecessors of $`h'w`$. For some short strings the implementation precomputes full-corpus overlaps and rescales them by count ratios for each fold. When replaying the first piece, both predecessor sets for $`h'w`$ and $`h'a_0`$ are subsets of the predecessors of $`h'`$. Their intersection size must lie in $`[\max(0,r+z-c^\ast(h')),\min(r,z)]`$. For explicit rows with nonempty context, clip the table estimate to this interval. The table can omit contexts occurring only twice, so a missing entry uses the lower bound.

For other transfers where only set sizes are available, `est_cap` estimates the overlap as

$$
M=\max(1,L_{h'},r,z),\qquad \widehat d=\left\lfloor\frac{rz}{M}+\frac12\right\rfloor.
$$

Here $`L_{h'}`$ estimates the number of available predecessor types, often $`c^\ast(h')`$ or the active vocabulary size for an empty context. For two independent uniform subsets of a population of size $`M`$, each member of the first belongs to the second with probability $`z/M`$. Hence the expected overlap is $`rz/M`$. The implementation evaluates and rounds this expression directly. Real collocations can violate this independence assumption.

For example, the split `w → a a b` introduces both `a` and `b` as successors of `a`. A full recount must include both edges in the same row. The implementation corrects some shared updates, but conserving counts for one transfer alone cannot establish agreement with a corpus-wide recount.

### 4.3 Right side: suffix chains and backoff bridges

![Right backoff bridge: reuse lower segment 0..t, merge bridge and source rows at t+1..t+s, shift upper segment l>t to l+s](assets/perturbation_bridge_en.svg)

**Backoff bridge.** For the original context `h w r` and split `w → a b c`, the suffix `r` is unchanged and `w r` expands to `a b c r`. The intervening suffixes `c r` and `b c r` form the bridge layers.

For any $`p\to q`$ rule, let the match start at $`e`$, the prediction position be $`i=e+p+t`$, and the intervening $`t`$ tokens be $`R_t`$. Replay stops no later than the next match or the end of the document, with $`0\le t\lt H`$. The horizon is $`H=6`$ without the prefix cache and $`H=8`$ with an active cache. This limits the **number of positions** replayed. The context at each position can still be long.

**Depth alignment for general replacements.** `gen_score_right` keeps contexts through depth $`t`$ and merges the row for $`u R_t`$ into the existing row for $`v R_t`$ at depth $`t+q`$. If the destination is a proper prefix of the source, the training fold has matches, and a token $`x`$ precedes the current block, it also merges $`xu R_t`$ with $`xv R_t`$ at depth $`t+q+1`$. For example, after `a b → a`, occurrences of `x a c` elsewhere can still contribute successor `c` to the `x a` row. Above these merged rows, original depth $`l`$ shifts to $`l+q-p`$.

For nonempty proper suffixes of the destination, the base replays only lengths $`1\le j\le\min(q-1,32)`$. The incoming row contributes one vote per surviving successor. Shared suffixes normally retain their original rows; a contraction to a proper prefix also needs to account for internal repeats, as described below. When both rows have more than 16 in-vocabulary successors in the full corpus, the engine keeps counts for individually processed successors, including the predicted token, and estimates the overlap among the others.

**Shared prefixes.** Let $`L`$ be the common prefix length. At position $`j\lt L`$, the original row already accounts for both the context and the successor. At $`j=L\lt\min(p,q)`$, the same prefix now predicts $`v_j`$. The engine removes the count for $`u_j`$, estimates how many votes survive, and credits the incoming votes to $`v_j`$.

**Contraction to a proper prefix.** If $`L=q\lt p`$, a right-side context may already occur inside the source. Consider `a b c → a`:

- At $`t=0`$, the `a` row loses votes for `b` contributed by `a b c`. Each predecessor votes once, so a vote survives if another `a b` retains that predecessor.
- At $`t=1`$, reading `b` on the right gives the context `a b`, so the vote to check is for `c`. Reading `d` gives `a d`, whose original row does not contain this internal transition.

`merge_gen_prefix` checks both the original and the edited boundary. Let $`H_j`$ consist of the last $`j`$ destination tokens followed by $`R_t`$. If the first $`r`$ tokens of $`R_t`$ fall inside the block and the rest outside, the successors come from the row for $`u R_t[r:]`$. Remove matches lost from the original block and add matches formed at the edited boundary. For example, after `a a b → a a` and one `a` on the right, `a a` occurs both at the start of the edited block and across its right boundary. The first occurrence is followed by the first token on the right; the second draws its successors from the row after that token.

For each successor, a fixed predecessor contributes just one vote. Remove it only if its last supporting occurrence disappears and no incoming occurrence restores it. At the block start the predecessor can vary. Exclude the fixed predecessors already counted before estimating the intersection of the remaining sets. For large rows, combine the unenumerated part by count category.

**Depth alignment for splits.** With $`p=1,q=k`$, shift the contexts containing the source and insert the bridge layers in between. For two- and three-piece splits at $`t=0`$, `try_t0_merge` can also merge the source and full destination rows at depth $`k`$ when both statistics are available. It corrects the discount categories using the full-corpus intersection.

| Depth | Local computation |
| :--- | :--- |
| Lower segment $`0,\ldots,t`$ | These contexts exclude the source. Reuse the probability in `StepOutT::tail[t]` and, when caching, the reference backoff mass `b_ref`. |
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

**Recovering row inputs.** `CaptureBuf` records the suffix chain from longest to shortest context. Starting from the continuation base, `AdjointWriter::replay` evaluates $`p_{\mathrm{out}}=a+g p_{\mathrm{in}}`$ in reverse order to recover the two shares in §3.3. Sparse mode accumulates sensitivities only for rows and edges relevant to the candidates, retaining the intermediate transformations needed to recover their inputs.

**Count changes for general replacements.** The continuation count of a sequence $`s`$ is the number of distinct predecessors. Let $`C`$ denote the original frequency and $`\Delta C`$ the edited frequency minus the original frequency. Sum all changes for the same $`xs`$ before checking whether its count crosses zero:

$$
\Delta c^\ast(s)=\sum_x\bigl(\mathbf 1[C(xs)+\Delta C(xs)\gt0]-\mathbf 1[C(xs)\gt0]\bigr).
$$

Bigrams determine the continuation base. Trigrams and four-token sequences determine continuation rows at depths 1 and 2, respectively. Count internal transitions once per offset in the source and destination, weighted by the total number of non-overlapping matches. For transitions crossing a boundary, retain up to three neighboring units on each side. A neighboring match supplies tokens from the source or destination as appropriate. When two matches touch, only the earlier block records transitions across the boundary that end at the first token of the next block. With $`B`$ distinct boundary records, aggregation takes $`O(B+p+q)`$ input records.

**Several edits of one source.** The rules `a b → c` and `a b → d e` have identical match positions, original boundaries and per-document match counts. `GenIndex` groups general replacements by source, keeping self-containing single-token expansions in a separate group. Each group records `GenLeftHit` boundaries once and shares local coverage statistics by token. Each rule rewrites the boundaries, selects the applicable coverage terms and computes its own delta.

**Numerators and denominator of the continuation base.** At a noninitial position $`i`$, let $`d`$ be the document, $`y`$ the target token and $`T_d\gt0`$ the continuation total in its training fold. With $`\beta`$ from §3.2, define

$$
\alpha_i=\frac{\beta_i(1-\varepsilon)}{P_i T_d},\qquad
\rho_i=\alpha_i c_d^\ast(y).
$$

Here $`\rho_i`$ is the share of the final probability attributable to the continuation count. The denominator affects every token, whereas a numerator affects only positions predicting its token. Accordingly, `GenDoc::cover` tracks two kinds of local coverage:

- **Denominator:** cover matched blocks. Also cover replayed positions to the right for self-containing expansions or when `dT_est` is nonzero.
- **Numerator:** cover matched blocks and right-side positions where the continuation count of the token is updated locally. Except for self-containing expansions, `local_right_count` selects a token for a boundary update only at $`t=0`$ when the last token changes and $`y`$ occurs on neither side. A self-containing expansion updates tokens on either side. If the source token and the last destination token have a common successor, it covers other tokens in the right window too. For a single-token source, skip its global numerator term: local replay covers every original occurrence.

Compute the two moments separately for $`j=1,2`$. If $`M_d`$ is the relevant sum of $`\rho_i^j`$ in one document and $`A_d`$ the locally covered part, first subtract $`A_d`$. With LOO, the document's $`m_d`$ matches are absent from its training fold. For the denominator and the numerator of each token in a multi-token source, retain $`(1-m_d/m_r)(M_d-A_d)`$. For other numerators, and throughout when LOO is off, retain $`M_d-A_d`$. This allocation of the fold effect by match frequency is approximate.

Let the corpus continuation total change from $`T`$ to $`T+\Delta T`$. `settle_denominators` uses the harmonic mean $`T_{\mathrm{eff}}`$ of the fold totals $`T_d`$, weighted by $`\rho_i`$. For the denominator term, scale the shares by $`-\Delta T/\max(1,T_{\mathrm{eff}}+\Delta T)`$. For a numerator, divide the effective increment $`\delta=T\Delta c^\ast(y)/\max(1,T+\Delta T)`$ by the original corpus count $`c^\ast(y)`$. If a general replacement brings this count close to zero ($`\delta\lt0`$ and $`c^\ast(y)+\delta\le 1/2`$), use a finite difference down to the smoothing probability, factoring out the vocabulary change already charged.

**Counts rising from zero.** When $`c_d^\ast(y)=0`$, the share $`\rho_i`$ vanishes, yet a new predecessor can still raise the probability. `BaseZeroAcc` accumulates the number of such positions and the sum of $`\alpha_i`$ separately, grouping by whether $`\alpha_i\lt1`$ when caching. General replacements first subtract zero-count records already covered locally for that numerator. If the destination contains $`y`$ and $`\delta\gt0`$, estimate the loss change for a group of $`n`$ positions with mean $`\bar\alpha`$ as $`-n\log_2(1+\bar\alpha\delta)`$. Skip this term if all matches lie in the single document responsible for these zero counts: excluding it leaves no new predecessor.

**Local coverage.** For two-occurrence and leaf edges with known positions, global aggregation excludes matched blocks and their right windows. For a source of length $`p`$ and a window of length $`H`$, position $`i`$ is covered exactly when an accepted match in the same document starts in $`[i-p-H+1,i]`$. A skipped start is at most $`p-1`$ positions after the match that blocked it. If the last raw start in the interval is at least $`p-1`$ positions from its left endpoint, coverage is certain. Otherwise, replay the left-to-right selection over just the connected run of overlapping matches.

**Empirical probability at document starts.** A document start already scored in a matched block contributes zero to global aggregation. Otherwise let $`c`$ be the count of the initial token $`x`$ in the training fold, $`N`$ the number of tokens in that fold and $`f`$ its number of non-overlapping matches. With net multiplicity $`a_x`$ and length change $`s=q-p`$ as in §4.1, the loss change at the start is

$$
\log_2\frac{N+sf+\varepsilon V'}{N+\varepsilon V}
-\log_2\frac{c+a_x f+\varepsilon}{c+\varepsilon}.
$$

`FirstWords` aggregates the first term over the lengths of nonempty documents and the second over groups of $`(x,c)`$. Both sums initially use the corpus-wide match count $`m_r`$. The first sum then depends only on the total length change $`s m_r`$ and the edited vocabulary size $`V'`$. Rules with the same two values share the sum. For each rule and matching document the algorithm removes a replayed term or substitutes the fold-specific value. With LOO, $`f`$ excludes the document's own matches. Otherwise all documents share the full corpus statistics.

![In-vocabulary splits: pool sensitivities on the original sequence, then use four kinds of count changes to estimate the loss outside local replay.](assets/perturbation_emit_settle_en.svg)

**New IDs and the two unigram bases.** After a match, $`V'=\max(V,1+\max_j v_j)`$, including any skipped IDs. Hold counts and gates fixed to isolate the effect of vocabulary growth:

- At a document start the empirical base gives an exact increase of $`\log_2[(N+\varepsilon V')/(N+\varepsilon V)]`$ bits for a training fold of $`N`$ tokens. If the token count also changes, the first term above accounts for both effects together.
- At later positions the uniform component of the continuation base scales by $`V/V'`$. If it accounts for a fraction $`\rho`$ of the final probability, the relative change is $`\rho(V/V'-1)`$. After removing locally replayed positions, the engine adds $`\log_2(V'/V)`$ bits per position with $`\rho=1`$ and uses the moment approximation below for the rest.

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

**Row updates for splits.** The in-vocabulary split branch also tracks longer contexts and newly active layers in two steps:

1. Collect count changes. `emit_left_1step` and `emit_left_deep` handle immediate and longer left contexts. `emit_right_dfs` explores successors. `emit_internal_B` handles transitions inside the expansion. The search has its own depth limits, including `kMaxRightDepth` of 16 for rightward traversal, distinct from the position window in §4.3.
2. Combine count changes with pooled sensitivities. `settle_base_delta` handles empirical and continuation unigrams, `settle_row_edge_and_zero_birth` handles row and edge changes including newly positive counts, and `settle_layer_birth` handles newly active contexts.

**Local coverage of rows and edges.** For some rows and edges, `row_loc`, `row_locs` or `loc_occ` records local coverage. Given $`N\gt0`$ occurrences of which $`L`$ were handled locally, `keep_frac` scales the pooled quantity by $`\max(0,1-L/N)`$. Suppose two positions have sensitivities 1 and 3 and the first has already been handled. Proportional scaling leaves 2, whereas subtracting the first position explicitly leaves 3.

**Shrinking edges in general replacements.** Under LOO, consider edges with separate statistics and at least three occurrences in continuation rows at depth 1 or 2, representing bigrams or trigrams respectively. Here $`N`$ is the original frequency and $`L`$ counts removals before offsetting any additions. Let $`C`$ be the number of distinct predecessors in the corpus and $`C_d`$ the count after excluding document $`d`$. `ExclTable` supplies the edge frequency $`n_d`$ in that document (`occ_e`) and the number of lost predecessors $`C-C_d`$ (`d_cstar`). Thus we can count the **positions** whose training fold retains every predecessor:

$$
K=\sum_d n_d\mathbf 1[C_d=C].
$$

Suppose the edge loses occurrences, its continuation count falls from $`C\ge2`$ but stays positive, and all removed occurrences belong to one document. At least one predecessor had support only in that document. Excluding it loses a vote, so all $`K`$ positions lie among the $`N-L`$ uncovered positions. For a shared edge with $`0\lt K\le N-L`$, assign count $`C-1`$ to the other uncovered positions. This gives

$$
\widehat c=\frac{KC+(N-L-K)(C-1)}{N-L}=C-1+\frac{K}{N-L}.
$$

For example, $`C=4,N=6,L=1,K=2`$ gives 3.4. A fold can lose multiple votes, so its actual count can be lower. The formula is an upper bound on the equally weighted mean of the pre-edit fold counts at uncovered positions. It enters `effective_a` to estimate the discounted direct mass. When the conditions above do not hold, the ordinary effective-count estimate applies.

This step affects only the effective count. Let $`R_1,R_2`$ be the sums of the original edge's direct shares and their squares. The first sum still scales by `keep_frac`, and the estimated second-to-first moment ratio remains $`\min(1,\max(R_2/R_1,R_1/N))`$ for $`R_1\gt0`$.

**Cross-row overlap.** Several modified rows can affect a single position. In a periodic string, for example, the same history can end in `a`, `aa`, and `aaa`. If several rows switch discount bins, the new backoff weight for a longer context changes the contribution of every shorter context. Adding independent row estimates computed at the old weights can count the same gain repeatedly.

For a set $`S`$ of rows entering split settlement, let $`r_{iv}`$ be the sum of the direct and backoff shares at position $`i`$ for row $`v`$, before the local coverage correction. Suppose the rows affect at most $`N`$ positions and at most one row has a nonzero share at each position. By Cauchy–Schwarz,

$$
\left(\sum_i\sum_{v\in S}r_{iv}\right)^2\le N\sum_i\sum_{v\in S}r_{iv}^2.
$$

`RowReach` reuses the first and second moments to check two sets of rows. For all rows in the calculation, $`N`$ is the original token count. For rows predicted to change discount bins, a tighter bound follows from the last token of each context: sum the original frequencies of the source, its predecessors, the split pieces, and relevant tokens along the rightward search, capped at the corpus token count. Duplicates only loosen the bound. A violation establishes overlap; the converse need not hold.

If either check detects overlap or the split estimate is nonfinite, the engine rebuilds the index for that candidate and scores the edited corpus at the original gates, yielding $`\Delta_{\mathrm{fix}}`$. Each flagged candidate costs one index build and scoring pass. The original corpus score can be reused. Recalibration can still reverse the sign through $`\Delta_{\mathrm{refit}}-\Delta_{\mathrm{fix}}`$ (§8).

**Sparse storage.** Let $`M`$ count distinct effective rules. With at least 4,096 explicit states (`n_states`) and $`24M\lt V`$, the unbounded fast path marks the rows and edges it needs and allocates double-precision buffers for the selected rows and edges with at least three occurrences. Otherwise it uses dense storage. Values retained by position for two-occurrence and leaf edges use a separate 16-bit floating-point encoding.

**High-frequency slots and floating-point accumulation.** Unigram statistics accumulate in double precision. In dense mode, low-frequency rows and edges with at least three occurrences use compact single-precision structures. In-band tags redirect high-frequency slots to double-precision hot tables to reduce rounding error in long sums:

| Slot type (cold / hot) | Cold size | In-band tag and index encoding | Hot table |
| :--- | :---: | :--- | :--- |
| `RowGradF` / `RowGradD` | 28 B | Quiet-NaN tag `kHiTag = 0x7FC00001` in `R1_a`, 32-bit index in `R1_g` | `hi_row_grad` |
| `EdgeSlot12` / `EdgeSlotD` | 12 B | Quiet-NaN tag `kHiTag = 0x7FC00001` in `raw_a`, 32-bit index in `raw_r2` | `hi_n3_slot` |

Before scanning, `prepare_candidates` selects separate row and edge frequency thresholds from `{256, 1024, 4096, 16384, 65536}`, targeting capacities of `max(65536, n_states/32)` and `max(65536, E_n3/32)` respectively. Length-one context rows have priority. Each worker batches double-precision updates in `FastWriteCache`. When writing to dense storage, `FastWriteCache::write` routes tagged slots to the double-precision hot tables and writes the remaining slots in single precision.

**Rounding and branch selection.** When recovering an effective count from floating-point moments, last-bit differences in parallel sums can change the formula used next. Suppose an edge's corpus-wide continuation count falls from 4 to 3. For an original effective count $`\widehat c`$ just below 3.5, proportional scaling gives $`3\widehat c/4\approx2.625`$. At exactly 3.5, subtracting one vote gives 2.5. The resulting deltas can therefore differ by more than the rounding error in the sums. For borderline decisions, check individual rules as in [Section 8](#8-fast-estimates-versus-per-rule-refits).

## 5. Prefix-cache perturbation

The unbounded fast path uses the 313 higher-order cache gates. It replays suffix matches near each edit. Changes in prefix length and word counts can persist to the end of the document, so the engine estimates their cumulative effect using prefix sums. The separate 11-gate order-one cache uses only the frequency tier (§5.4).

### 5.1 Cache queries on the original sequence

The first token uses the empirical distribution directly. At later positions, `cache_query_only` computes $`P`$ from the original prefix and records unigram retention `k_0`, cumulative suffix retention `K_eff`, and the matched path `QueryPath`. The first two enter the adjoint in §3.3; each rule can replay the path. The cache receives the observed token after all candidates at that position have been processed.

### 5.2 Prefix statistics within the split block

The prefix before position $`i`$ contains $`i`$ tokens. Let $`c_x`$ count token $`x`$ and $`h=c_w`$ count the source $`w`$. Write $`m_x`$ for the multiplicity of $`x`$ in the replacement and $`m_x^{(j)}`$ for its multiplicity among the first $`j`$ pieces. When predicting piece $`j`$, starting at zero, the edited prefix length, count, and number of distinct types are

$$
Z_j' = i + s h + j,
\qquad
c_{x,j}' = c_x + (m_x - \mathbf{1}[x = w]) h + m_x^{(j)},
\qquad
U_j' = \sum_x \mathbf{1}[c_{x,j}' \gt 0].
$$

For example, suppose `w` splits into `[a, a, b]` and the preceding sequence is `[w, x]`. When predicting the second `a` in the next occurrence of `w`, the expanded prefix is `[a, a, b, x, a]`. Its length is five, `a` occurs three times, and there are three types. The term $`m_x^{(j)}`$ accounts for pieces already read in this split. Ordinary splits and the order-one cache share `SplitPiece`: the total multiplicity and the number of earlier occurrences at each position are computed once per rule. When the destination contains the source token, the order-one cache uses the total multiplicity in the expanded prefix and the net multiplicity to update counts in the training fold.

Splits and general replacements share `cache_replace_step`. It evaluates the unigram prefix tier via `cache_uni_step` at the updated $`b_{\mathrm{ref}}`$ bin and replays the suffix tiers on **the original Patricia trie**. Each nonempty intersection of a matched segment with an octave interval `[1,1], [2,2], [3,4], [5,8], …` contributes one update. Depths from 9 onward share the same parameter bin. Each suffix band blends the empirical count ratio $`c/Z`$ with the recency indicator via the recency gate $`\psi_{\mathrm{rec}}`$ (for $`U \gt 1`$; deterministic $`\mathbf{1}[c \gt 0]`$ when $`U = 1`$):

$$
q_{\mathrm{loc}} = \psi_{\mathrm{rec}} \thinspace \mathbf{1}[\text{hit last}] + (1 - \psi_{\mathrm{rec}}) \frac{c}{Z},
\qquad
p \leftarrow \pi_{\mathrm{suf}} p + (1 - \pi_{\mathrm{suf}}) q_{\mathrm{loc}},
$$

where $`\pi_{\mathrm{suf}}`$ is indexed by depth band, $`b_{\mathrm{ref}}`$ bin, and $`(Z, U)`$ bin. For a single-token source, compute depth one using the block boundary mapping in §5.3. At piece $`j`$, include transitions formed by the first $`j`$ pieces already read in this block, including the transition from the edited left neighbor's last token to the first piece. For an ordinary split, deeper suffixes have two cases:

- **First piece ($`j=0`$):** transfer the count of $`w`$ to $`a_0`$ ($`c'=c_{a_0}+c_w`$). Reduce the distinct successor count by one if both counts were positive. A recency hit occurs if either token occupied the latest position `ref_pos`.
- **Later pieces ($`j\ge1`$):** append the first $`j`$ pieces to the original prefix and query suffixes with `TrieCursor`. For $`d\le j`$, each of the $`h`$ earlier splits contributes one internal transition. At greater depths, use the count of successor $`w`$ at original depth $`d-j`$ as the incoming count. Compare the latest positions of the original and incoming transitions to determine the recency hit. If $`w`$ once followed the original suffix $`g`$ but was not its latest successor, then the most recent $`gw`$ already has a successor. Querying `ref_pos` for $`gw`$ and subtracting one gives the incoming position.

Several splits can create new suffixes spanning multiple blocks. This is where suffix replay can differ from rebuilding, even with exact prefix unigram counts.

For general replacements, let $`h`$ count earlier completed matches, set $`s=q-p`$, and replace $`m_x-\mathbf{1}[x=w]`$ in the frequency formula by the net multiplicity $`a_x`$ from §4.1. For suffix replay, `GenMatchHistory` maintains a compressed reverse trie for each source group in §4.4. Querying before inserting the current match gives the count and most recent position of earlier matches with each left context. All destinations in the group share this query. For example, if only some occurrences of `a` start a match of `a b`, changing the first token transfers the counts of the selected matches only. All depths of a `QueryPath` segment match the same historical positions. Restricting those positions to selected matches preserves this equality, so one record per segment suffices.

When source and destination share a prefix of length $`L`$, replay avoids injecting a second copy of the match count for $`j\lt L`$. For multi-token sources at $`1\le j\le L`$ and $`j\lt\min(p,q)`$, `GenRuleMeta::build_subseq_diff` uses a segmented Z-algorithm to precompute the difference between the occurrence counts of each internal suffix in the destination and source. Replay looks up the difference by end position and length and adjusts successor counts, support and recency.

**Coalescing consecutive depths.** Two suffixes on one compressed edge of the original trie may need different cache rows after an edit. In `0 1 2 → 0 1 3 1 3`, for example, when predicting the first `3`, each completed match adds one occurrence of the suffix `1` and none of `0 1`. `CacheReplay::push` merges consecutive depths only when the adjusted total, number of distinct successors, target count and recency indicator all agree. Each intersection of the resulting segment with an octave interval applies the gate once.

### 5.3 Replay of both chains in the right-side window

For a split in §4.3 the target position is $`i=e+1+t`$, with $`0\le t\lt8`$ when the cache is active. `cache_right_step` receives the updated global prediction $`p_{\mathrm{glob}}`$ and reference backoff $`b_{\mathrm{ref}}`$. Update the prefix length, type count and target count as in §5.2, run `cache_uni_step` with the new $`b_{\mathrm{ref}}`$ bin and replay the suffix chain. Recount depth one at the block boundary. Align the remaining depths as follows:

1. **Short suffixes** (up to depth $`t`$): reuse the contexts in `orig_path` and transfer the count of successor $`w`$ to $`a_0`$.
2. **Bridge layers and the full destination row** (depth $`t+j`$, $`1\le j\le k`$): pool the successor rows for $`a_{k-j}\cdots a_{k-1}R_t`$ and $`wR_t`$. Count a shared cache node once. Otherwise add counts and totals in units of **occurrences in the document**, compute `union_size` for the distinct successor count and take the recency hit from the later `ref_pos`. Transfer successor $`w`$ to $`a_0`$ here as well. If the destination path ends early, extend the source row over the remaining depths.
3. **Long suffixes**: shift original depth $`d\gt t+1`$ to $`d+s`$ and evaluate octave bands at the shifted depth range.

**General replacements.** Align original depth $`t+p`$ with edited depth $`t+q`$. A shared tail already contains the original successors, so avoid adding the same row twice. Longer original contexts shift by $`q-p`$ tokens. Cache replay follows the entire matched path. The 32-token proper-suffix limit in §4.3 applies only to the global model in the general branch. Self-containing single-token expansions replay the unigram and suffix tiers jointly, as ordinary splits do. Other general rules retain the original prefix length, type count and target count during suffix replay and account for frequency changes separately in §5.4.

**Counts at block boundaries.** For a single-token source, the depth-one cache row uses the first and last token mapping from §4.2. Every occurrence contributes to document counts; only the successor support deduplicates tokens. In a contraction to a proper prefix, remove an internal transition only when the entire suffix context matches and its successor lies inside the deleted segment. If the full destination followed by $`R_t`$ begins with the source, the edit has consumed those original matches; adding them to the incoming row would double-count them. For `a b → a` at the first prediction after the block, the current block has contributed `a → b`, but `a b` has no observed successor yet. The count removed from `a → b` must therefore include the current block.

**Decomposition of the difference between chains.** Write $`b_0,b_1`$ for the reference backoff masses before and after the update, with corresponding unigram outputs $`r_0,r_1`$. At each replayed position an ordinary split jointly updates the global input, prefix counts and suffix rows. Replay subtracts the linear term from §5.4 so that the unigram effect is counted once. If the current token is a split piece, the next position within the window also needs its successor row checked. Let $`T_0,T_1`$ represent the original and bridged serial suffix paths. Define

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

- For $`Z_0=U_0`$, differentiate the branch with no excess term: $`\partial p_{\mathrm{uni}}/\partial Z_0=0`$ and $`\partial p_{\mathrm{uni}}/\partial U_0=-(1-\pi_0)q_{\mathrm{unif}}/U_0`$. The first repeat switches branches, an effect that must be accounted for separately.

With fixed bins and unclipped loss, `cache_query_only` computes the bit-loss derivative $`g_i`$ with respect to length and the **negative** bit-loss derivative $`u_i`$ with respect to distinct types:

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

With prefix sums, each interval sum and each first-occurrence correction take constant work. The whole document also requires scanning, registering pieces, and walking the candidate list `split_doc.active.pool` for the current token.

**Hit correction (`cache_hit_gain_corr`).** At positions 3 and 5 in the example, the inserted pieces `a` and `b` change the frequency of the token being predicted. The engine first replays right windows jointly as in §5.3, then looks up candidates containing the current piece in `split_doc.active`. For a candidate already replayed at this position, only the first-occurrence adjustment to the distinct count remains, after prediction.

For other hits, `cache_hit_gain_corr` calls `cache_uni_step` with $`(Z_0+\Delta Z,U_0+\Delta U,c_0+\Delta c)`$. This accounts for changes to `u0_bin` and for activation of the excess-frequency term when $`Z_0=U_0`$ becomes $`Z_0\gt U_0`$. Set $`P'_{\mathrm{pre}}=\max(0,P+K_{\mathrm{suf}}(p'_{\mathrm{uni}}-p_{\mathrm{uni}}))`$. Subtracting the linear term covered by the interval sum gives the correction in the public sign convention:

$$
\Delta_{\mathrm{hit,corr}}=\bigl[\ell(P'_{\mathrm{pre}})-\ell(P)\bigr]-\bigl(g_i\Delta Z-u_i\Delta U\bigr).
$$

Adding the correction to the linear term recovers the exact unigram loss difference at fixed global inputs and the original suffix map. On non-target tokens whose $`(Z_0, U_0)`$ crosses a `u0_bin` threshold, interval aggregation uses the smooth within-bin derivatives $`(g_i, u_i)`$, which is a source of approximation error; interactions with simultaneous global-chain or cached-suffix changes at the same position can also contribute error.

**General replacements.** At an untouched position after $`h`$ completed matches, $`\Delta Z=(q-p)h`$ and $`\Delta c=a_x h`$ (§4.1). A merge can make both negative, so `cache_hit_gain_corr` accepts signed corrections. For example, if a token occurred only inside earlier merged blocks and now has count zero, its first occurrence outside a block increases $`\Delta U`$ by one after prediction.

**Self-containing expansions.** When a single source token also occurs in the destination, the right window replays the unigram and suffix tiers jointly. Existing occurrences of added tokens outside the window can also affect the score. For example, `a → a b` changes the history of successors to `b`, so a later `b x` in the original text can change the prediction of `x`. The engine looks up affected rules by the previous and current tokens, replaying a rule just once if both match. Each replay subtracts the linear contribution already included in the interval sum. Outside the window, the global input is the original prediction.

**Independent order-one cache.** The `order=1, cache=True` split path updates both the empirical base and prefix counts at piece hits. Only with `loo >= 0` and a nonempty training fold does it apply fold corrections to documents containing the source. Under the same conditions it also corrects unmatched documents containing at least 1/32 of all training tokens (at most 32 documents). Other unmatched documents use a global approximation to denominator changes.

### 5.5 Discrete bins and the prediction probability floor

The reference mass $`b_{\mathrm{ref}}`$ only selects a bin ([Algorithm §6.1](algorithm_en.md)); underflow to zero still selects the last bin. After the first token, the unbounded fast path treats the two derivatives separately:

- **Cache frequency tier:** `cache_query_only` computes $`(g_i,u_i)`$ only when the final probability satisfies $`10^{-300}\lt P\lt1`$.
- **Global backoff chain:** `AdjointWriter::record` requires $`P\gt10^{-300}`$. With caching, it also requires $`p_{\mathrm{glob}}\gt10^{-300}`$ and a positive weight propagated to the global model. For vocabulary size $`V\gt1`$, smoothing and positive retention factors keep the mathematical probability strictly below one. A long chain can round it to one; the global adjoint is retained in this case. For $`V=1`$ and $`P\ge1`$, skip the ordinary adjoint and handle the uniform component of vocabulary growth separately.

See [Algorithm §2.5](algorithm_en.md) for attribution at tiny probabilities during calibration.

## 6. Execution order and source map

### 6.1 Update order for the prefix cache

The pseudocode below follows the dependencies in the unbounded-order fast path. Candidates at one position must see the same read-only prefix. Update the cache with the observed token after processing those candidates.

```text
Prepare the matching index, group general rules by source and allocate sensitivity buffers
For each document:
    Build ExclTable if needed; for general rules with LOO, count positions retaining all predecessors
    Reset the prefix cache, match histories and candidate windows
    For each original position i:
        Compute the global probability and backoff mass; record b_ref and the suffix chain as needed
        If caching and i > 0, query the prefix for P, retention factors and frequency derivatives
        Record the initial token or accumulate sensitivities along the backoff chain
        For ordinary splits: replay active right windows and mark candidates scored jointly here
            If caching, correct frequencies for unreplayed piece hits, then handle first occurrences
            At a source token, close the preceding interval, score the split and open a window as needed
        For general rules: score the destination at the match start, collect source costs token by token
            Open a right window at the block end; replay active windows and track each kind of coverage
            If caching, handle frequency changes, first occurrences and suffix replay for self-containing expansions outside blocks
        If caching, update prefix sums; insert the observed token if another token follows
    Close open intervals and settle coverage and document-start corrections for matching rules
Combine worker statistics; share document-start denominator terms by length change and new vocabulary size
For each effective rule:
    Aggregate count changes and use local coverage to estimate global effects on unigrams, rows and edges
    Combine local and global terms; flag splits requiring full scoring
Rebuild the index for each flagged split and rescore at the original gates
Return after minus before in input order
```

### 6.2 Source code index

Batch evaluation starts at `Session::delta_bits` in [`_core.cpp`](../any_gram/_core.cpp). Section 1.4 lists the evaluation paths. Bracketed numbers refer to source sections.

| Computation | Source section | Main symbols |
| :--- | :--- | :--- |
| Deduplication, dispatch, and recalibration | `[5]`, `[6.9]`, `[7]` | `Batch`, `delta_bits`, `fit_joint`, `solve_joint` |
| Unigram counts and 11-gate unigram cache | `[6.1]`, `[6.9]` | `Unigram`, `dispatch_unigram_cache_gains` |
| Shared bigram statistics and finite-order rebuilds | `[5]`, `[6.9]`, `[7]` | `BigramDeltaEngine`, `build_index`, `em_tree_train_bits` |
| Backoff rows, moment estimates, and FP64 hot tables | `[6.1]` | `Row`, `hessian_log_loss`, `FastWriteCache`, `RowGradD`, `EdgeSlotD` |
| Exclusion statistics and positions retaining all predecessors | `[5]`, `[6.6]`, `[6.9]` | `ExclTable`, `ExclNode`, `LooCtx::full_folds` |
| State access and intersection reuse | `[6.3]`, `[6.4]` | `FastStats`, `CandidateIndex`, `BridgeBank`, `BridgeMemo` |
| Suffix-chain records and adjoints | `[6.8]` | `StepOutT`, `StepTraceT`, `score_step_fast_loo`, `CaptureBuf`, `AdjointWriter` |
| Split blocks and right bridges | `[6.5]`, `[6.8]` | `del_bridge_ref`, `SplitMemo`, `del_score_split`, `del_score_restored`, `try_t0_merge` |
| General replacements: matched blocks and right replay | `[6.4]`, `[6.8]` | `GenIndex`, `GenDoc`, `gen_fold`, `gen_score_match`, `gen_score_right`, `merge_gen_prefix` |
| Local coverage for general replacements | `[6.4]`, `[6.6]`, `[6.8]` | `GenRuleMeta::local_right_count`, `GenWordCover`, `GenDoc::cover` |
| Candidate preparation, document scan, and worker reduction | `[6.6]`, `[6.8]`, `[6.9]` | `LooCtx`, `prepare_candidates`, `scan_corpus`, `scan_corpus_impl` |
| Cache queries, match history and replay | `[4b]` | `cache_uni_step`, `cache_query_only`, `GenMatchHistory`, `CacheReplay`, `cache_replace_step`, `cache_right_step` |
| Cache interval sums and hit correction | `[4b]`, `[6.7]`, `[6.9]` | `cache_hit_gain_corr`, `ActiveByToken`, `CacheSplits::Cand::close_interval`, `scan_corpus_impl` |
| Document starts, global count changes and final costs | `[6.6]`, `[6.7]` | `FirstWords`, `accumulate_global_adjoint`, `finalize_gains` |

### 6.3 Validation cases and criteria

The following cases isolate individual calculations on small corpora. The [test documentation](../tests/README_en.md) lists the automated checks.

| Property | Case and criterion |
| :--- | :--- |
| Excluding the only document | At fixed vocabulary size and `order=1, cache=False`, verify the uniform prediction in §4.1. With caching enabled, the document prefix is still available. |
| Duplicates and partial matches | Check which pairs survive removal of one duplicate. For an external query without a whole-document match, test coverage at and just below the threshold in [Algorithm §5.4](algorithm_en.md). |
| Rows sharing multiple successors | Check the discount sum and total probability in the example of §4.3. |
| Row totals crossing a boundary | Recompute the discount bin when moving between 4 and 5, 32 and 33, or 256 and 257. |
| Source appears in its own expansion | Expand original matches only once. Per §1.4 it uses the general replacement fast path, and single and mixed-batch results must agree. |
| Adjacent sources | The first window stops before the next source. The second split now follows the last piece of the first. |
| First original occurrence of a piece | At positions 3 and 5 of §5.4 the type change updates after scoring the position. |
| Several rules share one piece | Compute $`\Delta c`$ using each rule's multiplicity and source count separately. |
| Fixed-gate bigram agreement | At `order=2`, verify `BigramDeltaEngine` against a fixed-gate index rebuild for each `cache` and `loo` setting. |
| Proper-prefix contraction | Use `a a b → a a` to check `a a` inside the block and across its boundary. Check predecessor votes separately from prefix occurrence counts. |
| Several destinations for one source | Keep the last token in one edit and change it in another. Compare individual and batched runs, checking numerator, denominator and zero-count coverage for each edit. |
| An edge survives removals from one document | Count predecessors after each exclusion and accumulate $`K`$ using the edge frequency in the excluded document. Compare effective counts across thread counts. |
| Single and batch results differ | Check dispatch first, then examine sparse versus dense storage, hot slots and rounding in parallel reductions. |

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

For a batch of in-vocabulary rules, three calls to `delta_bits()` separate the two errors in §2.2. Check that the entire batch qualifies for the unbounded fast path in §1.4; otherwise the default call may already have fallen back to per-rule recalibration. Choose a finite order $`n\ge 2`$ strictly greater than every document length before and after editing. All base context rows then use continuation counts and the cache reaches the same depths as at unbounded order. Finite-order `exact=False` rescoring with new counts and original gates gives $`\Delta_{\mathrm{fix}}`$. Rules introducing new IDs trigger finite-order recalibration. For these rules, compare the unbounded fast estimate directly with `exact=True` to measure the combined error.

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
        print(cache, 'merge:', fast[-1], fixed[-1], refit[-1])
        print('fixed - fast:', fixed - fast, 'refit - fixed:', refit - fixed)
        print('false selections:', np.count_nonzero((fast < 0) & (refit >= 0)))
        print('misses:', np.count_nonzero((fast >= 0) & (refit < 0)))
```

Consider the last rule, the merge `[0, 1] → [2]`. With caching off, the fast estimate, full fixed-gate rescore, and refit give about `+6.727`, `−2.000`, and `−2.018` bits, respectively. The sign has already flipped at the fixed-gate rescore. Recalibration adds only about `−0.017` bits, so the fixed-gate approximation accounts for most of this miss.

Select a rule when $`\Delta\lt0`$. A negative estimate with a nonnegative refit is a **false selection**; the reverse is a **miss**. Verifying negative estimates can remove false selections. To assess misses, also verify a sample of rejected rules. When source frequencies vary widely, stratify the sample by frequency and evaluate each sampled rule on the full corpus.

To compare rules across frequencies, divide each absolute error by the number of non-overlapping matches $`m_r`$ and average over rules to obtain mean absolute error per occurrence. See [Benchmarks](benchmarks_en.md) for larger evaluations. When pruning, also account for the interactions in [Section 7](#7-interactions-between-replacement-rules-and-pruning-error) and evaluate the resulting tokenizer on held-out BPB.
