[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Perturbation** · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](perturbation.md)

# Replacement perturbations: definitions, algorithms, and error analysis

A replacement perturbation measures the change in prediction loss on the training corpus under a single replacement rule. `delta_bits()` reports the change in total bits and `delta_bpb()` the change in bits per byte. Negative values indicate lower loss. Each candidate rule applies independently to the original corpus.

For example, splitting `ab → a b` adds prediction positions and changes global counts, which can affect documents that contain no `ab`. Fast batch estimation reuses the original scores, recomputes losses near each split, and estimates the effect of count changes elsewhere. A per-rule refit estimates parameters and scores the transformed corpus directly.

| Topic | Sections |
| :--- | :--- |
| Evaluation modes and interpretation | [1. Rules and modes](#1-replacement-rules-and-evaluation-modes) · [2. Loss decomposition](#2-decomposition-of-the-change-in-loss) · [9. Measured differences](#9-fast-estimates-versus-refits) |
| Count changes and loss propagation | [3. From probabilities to bits](#3-from-probabilities-to-bits) · [4. Local replay and global estimation](#4-local-replay-and-global-estimation) |
| Prefix caching and word-class modeling | [5. Prefix cache](#5-prefix-cache-perturbation-cachetrue) · [6. Word classes and the cache](#6-word-classes-and-the-prefix-cache) |
| Implementation and pruning error | [7. Execution and source map](#7-execution-order-and-source-map) · [8. Interacting edits](#8-interactions-between-replacement-rules-and-pruning-error) |

## 1. Replacement rules and evaluation modes

### 1.1 Corpus transformation and notation

Both sides of a rule $`r:u\to v`$ are nonempty token sequences. In each training document, select non-overlapping matches of $`u`$ from left to right and replace each by $`v`$. This takes corpus $`D`$ to $`D_r`$. Inserted tokens do not match again during the same application. For $`m_r`$ matches the token count changes by $`m_r(\vert v\vert-\vert u\vert)`$.

`delta_bits(rules)` returns one value per input rule, each relative to the same $`D`$. To apply an edit to the model, use `replace(u, v)`. The right side may introduce new IDs, growing the vocabulary on a match. When comparing tokenizations of the same text, ensure that both sides decode to the same bytes.

Hold `order`, `loo`, `cache`, and `cls` fixed. Write $`L`$ for the training cost reported by `train_bits()` and $`B`$ for the original byte count. **Subtract the cost before the edit from the cost after it. Negative values mean fewer bits.**

$$
\Delta\mathrm{bits}_r=L(D_r)-L(D),\qquad
\Delta\mathrm{BPB}_r=\frac{\Delta\mathrm{bits}_r}{B}.
$$

The per-token cost is $`\ell(P)=\max(0,-\log_2\max(P,10^{-300}))`$. Away from clipping the difference is $`-\log_2(P'/P)`$. When clipping applies, evaluate both costs separately before subtracting. For a multi-token replacement, sum the costs of its tokens first.

### 1.2 Fast estimation and refitting

- **Screening.** With the default `exact=False`, the engine uses a specialized algorithm when the batch qualifies. The unbounded-order fast path holds the base discounts, enabled extension parameters, class assignments, and selected higher-order class rows fixed. It approximates the change in loss, denoted by $`\widehat\Delta`$.
- **Verification.** Except in the unigram case below, `exact=True` edits a separate copy for each effective rule, rebuilds its index, warm-starts the required modules from the current parameters, and measures $`\Delta_{\mathrm{refit}}`$ directly. When classes are used, it recomputes the clusters and reselects rows. This finite-step warm-start result can differ from an independent cold `fit()`.
- **Order one without the prefix cache.** Only frequencies, document lengths, and vocabulary size matter. Both modes use a count formula, and `cls` has no effect at this order.

`train_bits()` and `delta_bits()` default to `loo=True`, whereas `bits(docs)` defaults to `loo=False`. Use matching evaluation settings and the appropriate vocabulary size for each corpus. Leave-one-out (LOO) scoring excludes one copy of the document being evaluated.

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

First deduplicate the rules. Identity rules and rules with no matches contribute zero and are ignored when selecting the path. In the table, a **split** replaces one token by 2–256 tokens in the current vocabulary. Every effective rule in the batch must qualify.

| Query | Path for `exact=False` |
| :--- | :--- |
| Order one, cache off | Count formula for general sequence replacements, including merges and new IDs. |
| Order one, cache on | Splits on a nonempty corpus qualify for the unigram cache approximation with either `loo` setting. |
| Unbounded, cache off | Fast path for splits with `loo=True` and the source absent from the right side. |
| Unbounded, cache on | Fast path for splits with either `loo` setting. The right side may contain the source. |
| Other cases | Refit per rule. This includes every finite order above one. |

Both unbounded fast paths also require a 32-bit index, a nonempty corpus, and a training stream of at least four tokens including separators. Both support `cls=True`. **Independent edits** and **choice of approximation** are separate issues. A single merge can send a whole batch of splits to per-rule refitting:

```python
import numpy as np
from any_gram import AnyGram

split = ([2], [0, 1])
merge = ([0, 1], [2])
docs = [[2, 1], [2, 3], [0, 1, 3], [0, 1, 0, 1]]
with AnyGram().fit(docs) as lm:
    single = lm.delta_bits([split])[0]
    mixed = lm.delta_bits([split, merge])
    refit = lm.delta_bits([split, merge], exact=True)
    np.testing.assert_allclose(mixed, refit, atol=1e-10, rtol=0)
    print(f'{single:.4f}  {mixed[0]:.4f}')  # -2.8481  -8.7212
```

Both results refer to the same split. Grouping candidates by evaluation path avoids fallback for an entire batch during screening. Per-rule verification uses `exact=True`.

## 2. Decomposition of the change in loss

### 2.1 Alignment of positions before and after replacement

From here on consider a single-token split $`w\to(a_0,\ldots,a_{k-1})`$ at fixed vocabulary size. Write $`s=k-1`$ and $`x_i`$ for token $`i`$ in the original document. Let $`o_0=0`$ and $`o_{i+1}=o_i+1+s\mathbf{1}[x_i=w]`$. Position $`i`$ maps to block $`[o_i,o_{i+1})`$ in the edited sequence. For example, `[w, x, w] → [a, b, x, a, b]` has block boundaries `[0, 2, 3, 5]`. Restart numbering in every document.

![Source positions map to multi-piece blocks on the left; remaining positions belong to the right; all blocks contribute to parameter refitting](assets/perturbation_blocks_en.svg)

Let $`S`$ be the set of source-token positions, with the document index implicit in $`i`$. The **left side** denotes the loss change at these positions. The **right side** covers all remaining positions, including those in documents without the source token. The following five scoring configurations decompose the change in loss. The base includes the empirical and continuation unigram distributions. Upper layers are rows with nonempty contexts. Class counts change with their respective layers.

| Path | Scored sequence & prefix cache | Base counts | Upper counts | Model parameters (discounts / cache / cls) |
| :---: | :---: | :---: | :---: | :---: |
| $`A_i`$ | Original | Original | Original | Original |
| $`H_i`$ | Edited | Original | Original | Original |
| $`I_i`$ | Edited | Edited | Original | Original |
| $`C_i`$ | Edited | Edited | Edited | Original |
| $`F_i`$ | Edited | Edited | Edited | Edited (warm refit) |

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

- $`\Delta_{\mathrm{fix}}=\sum_i(C_i-A_i)`$: rewrite each corpus, recount and rescore it in full while holding the continuous parameters, class labels and selected higher-order class rows fixed. This equals $`\Delta_{\mathrm{left}}+\Delta_{\mathrm{right}}`$, where $`\Delta_{\mathrm{right}}=\Delta_{\mathrm{history}}+\Delta_{\mathrm{counts}}`$. It is an experimental control for the approximation.
- $`\Delta_{\mathrm{refit}}=\sum_i(F_i-A_i)`$: also refit on the edited training corpus. Request this quantity with `exact=True`. The difference between the two references is $`\Delta_{\mathrm{param}}`$.

The difference between the refit and the fast estimate is therefore

$$
\Delta_{\mathrm{refit}} - \widehat\Delta
= \underbrace{(\Delta_{\mathrm{refit}} - \Delta_{\mathrm{fix}})} _ {\Delta_{\mathrm{param}}:\text{ parameter refit / re-clustering}}
+ \underbrace{(\Delta_{\mathrm{fix}} - \widehat\Delta)} _ {\text{fast perturbation approximation}}.
$$

- **Refitting continuous parameters.** For the same smooth objective, the first-order refit term cancels along a differentiable path of optima with a fixed active set ([Algorithm §2.4](algorithm_en.md#24-the-envelope-theorem-and-conditions-for-freezing-parameters)). Scoring without the regularizer, changing the order, or combining independently fitted extensions calls for a separate check of these conditions.
- **Reclustering and row selection.** With `cls=True`, changing counts in an LOO fold differs from reclustering the entire corpus. To separate effects further, define a conceptual intermediate $`\Delta_{\mathrm{cont}}`$ by refitting only the continuous parameters while keeping labels and selected rows fixed. Then

$$
\Delta_{\mathrm{param}}=(\Delta_{\mathrm{cont}}-\Delta_{\mathrm{fix}})+(\Delta_{\mathrm{refit}}-\Delta_{\mathrm{cont}}).
$$

The first term measures parameter changes at fixed structure. The second includes how continuous parameters adapt to the changed structure. [Section 9](#9-fast-estimates-versus-refits) measures the two endpoints $`\Delta_{\mathrm{fix}}`$ and $`\Delta_{\mathrm{refit}}`$ directly.

## 3. From probabilities to bits

Count changes caused by a split propagate along the backoff chain to the final prediction. A change in one layer admits a direct finite difference. Loss derivatives with respect to intermediate variables can be reused across candidate rules that affect the same positions.

### 3.1 Probability propagation along the backoff chain

Each nonempty backoff layer applies $`(p, b) \mapsto (R_y + \gamma p,\thinspace \gamma b)`$ ([Algorithm §1.2](algorithm_en.md#12-raw-counts-continuation-counts-and-interpolation)). Composing an upper segment into $`(u, v)`$ (where $`v`$ is its product of backoff weights) gives $`P = u + v p`$. When both upper and lower segments change simultaneously:

$$
P' - P = (u' - u) + (v' - v) p + v' (p' - p).
$$

If the upper segment is fixed, the change from below is multiplied by $`v`$. If the upper weight also changes, $`v'`$ in the last term includes the interaction. For example, if $`p`$ increases by 0.1 and $`v`$ rises from 0.2 to 0.3, the last term contributes 0.03.

With the prefix cache enabled, its gates also depend on the global backoff mass $`b`$. The `Prediction` structure therefore carries both `p` and `backoff`. Two contexts that assign the same probability to one token can give different weights to the cache.

### 3.2 Finite differences at the base and first-order approximation error

Consider $`H\to I`$ from §2. Hold all nonempty context layers, prefix counts, and cache gates fixed. Change the unigram input to the chain from $`q`$ to $`q'`$, including bottom-level class mixing in both when applicable. Composing the fixed affine layers gives $`P=u+\beta q`$ and $`P'=u+\beta q'`$. Without caching, $`\beta=b`$; with caching, multiply by the additional retention factor $`K_{\mathrm{eff}} k_0`$ derived in §3.3.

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
        return lm.bits([query], loo=True, token_wise=True)[0][-1]


before = last_cost([1, 0, 1])
after = last_cost([1, 3, 1, 1])
assert math.isclose(after - before, -math.log2(10000))
print(f'{after - before:.4f} bits')  # -13.2877 bits
```

**Independent check of the continuation base.** Represent document starts and adjacent pairs as directed edges. Let $`\pi(x)`$ be the expansion of $`x`$, a singleton for unchanged tokens and the separator. Map each original edge $`(x,y)`$ from the last token of $`\pi(x)`$ to the first token of $`\pi(y)`$. Add the internal edges of each expansion. Union the supporting document sets of identical edges. After exclusion, count the distinct incoming edges that still have support to get the new continuation count.

### 3.3 Two derivative paths through the prefix cache

Each backoff row propagates a probability $`p`$ and a backoff mass $`b`$. Differentiating that row gives

$$
\mathrm d p_{\mathrm{out}} = \mathrm d R_y + p \thinspace \mathrm d\gamma + \gamma \thinspace \mathrm d p,
\qquad
\mathrm d b_{\mathrm{out}} = b \thinspace \mathrm d\gamma + \gamma \thinspace \mathrm d b.
$$

For [one prefix-cache layer](algorithm_en.md#61-causal-two-tier-structure-and-16-parameter-encoding-map), write $`r`$ for the depth group, $`x`$ for the input and $`y=Kx+(1-K)q`$ for the output. Let $`b=b_{\mathrm{glob}}\gt10^{-12}`$ and $`f_r=\alpha_r b^{\beta_r}`$. Then $`k=U_{\mathrm{eff}}/(U_{\mathrm{eff}}+f_r M)`$ and $`K=k^m`$. Holding document counts and the global prediction fixed, write $`\dot x=\partial x/\partial\ln b`$ and start from $`\dot p_{\mathrm{glob}}=0`$:

$$
\frac{\partial K}{\partial \ln b} = -m K (1 - k) \beta_r,
\qquad
\dot y = K \dot x + (x - q)\frac{\partial K}{\partial \ln b}.
$$

For $`m=1`$, substituting $`y-x=(1-k)(q-x)`$ gives $`\dot y=k[\dot x+\beta_r(y-x)]`$. Let $`K_{\mathrm{suf}}`$ be the product of the suffix retention factors, with empty product one. After the final blend, the retained fraction of the unigram output and the gate derivative are

$$
K_{\mathrm{eff}}=\varepsilon_f+(1-\varepsilon_f)K_{\mathrm{suf}},\qquad
\dot P=\varepsilon_f\dot p_{\mathrm{uni}}+(1-\varepsilon_f)\dot p_{\mathrm{suf}}.
$$

Away from loss clipping, the first-order bit change due to changes in the global prediction is therefore

$$
\mathrm d \ell = -\frac{K_{\mathrm{eff}} k_0 \thinspace \mathrm d p_{\mathrm{glob}} + \dot P \thinspace \mathrm d \ln b_{\mathrm{glob}}}{P \ln 2}.
$$

The first term comes from the global probability, the second from the cache weights. Below the gate floor, the local derivative of the gate with respect to $`b_{\mathrm{glob}}`$ is zero. Section 5 also accounts for changes to document counts themselves.

## 4. Local replay and global estimation

### 4.1 Unigram count formula

For `order=1, cache=False`, probabilities in a given training fold depend only on counts and total length. For a general replacement in `Unigram::gain`, let $`a_x`$ be the multiplicity of token $`x`$ on the right minus its multiplicity on the left, and $`s=\sum_x a_x`$. In the scored document let $`q_x`$ be the original count, $`L`$ the length and $`m`$ the number of non-overlapping matches. The new document count is $`q'_x=q_x+m a_x`$.

Let $`n_x,N,f`$ be the original counts, length and number of matches in the training fold used for prediction. With LOO, the fold excludes this document; otherwise it contains the entire corpus. Let $`V,V'`$ denote the model vocabulary sizes before and after the edit. The smoothed numerators and denominators are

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

- **`loo=False`**: All documents share one distribution. Summing over documents gives the delta directly from `total_tokens`, `root_occ`, and the number of non-overlapping matches. A single-token split needs only frequency lookups. A multi-token source without a nonempty proper prefix that is also a suffix cannot overlap itself, so its indexed occurrence count suffices too. For potentially overlapping sources with multiple occurrences, count matches left to right within each document. For example, `[0, 0]` occurs twice in `[0, 0, 0]`, but only one replacement fits.
- **`loo=True`**: The training fold varies by document. Build histograms of document counts and update them using the match counts. Multi-token sources also require locating non-overlapping matches in candidate documents. A split at fixed vocabulary size has a special case: if the training fold is empty, both distributions are uniform and the cost increases by $`sm\log_2 V`$.

**Probability lower bound.** At order one without caching, each token has probability at least $`\varepsilon/(N+\varepsilon V)`$. For supported corpus and vocabulary sizes, the fixed $`\varepsilon=10^{-4}`$ keeps this bound well above the per-token scoring floor of $`10^{-300}`$. Both `exact` settings use the count formula above.

### 4.2 Left side: local recomputation of split blocks

Sections 4.2 through 6 describe the **unbounded-order fast path** in §1.4. A split replaces $`w`$ by $`k`$ pieces, increasing the length by $`s=k-1`$. At each source position $`e`$, first estimate the cost of its new block. Write $`h`$ for the original history and $`a_{\lt j}`$ for the first $`j`$ emitted pieces. The tilde denotes local replay:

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
| Lower segment $`0,\ldots,t`$ | These contexts exclude the source. Reuse the probability and backoff mass in `StepOutT::tail[t]`. See §6 for changes in class evidence. |
| Bridge $`t+j`$, $`1\le j\le s`$ | Add the successor support row $`B`$ of $`wR_t`$ to the original row $`A`$ for $`a_{k-j}\cdots a_{k-1}R_t`$. The incoming row contributes one vote per surviving successor. |
| Upper segment $`l+s`$, $`l\ge t+1`$ | Contexts containing $`w`$ gain $`s`$ tokens. Reuse the original row statistics with discounts indexed by the shifted order $`l+s+1`$. |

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

![Probabilities and backoff masses on the original stream yield sensitivities. Each rule uses these to estimate the cost of count changes.](assets/perturbation_emit_settle_en.svg)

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
2. Combine count changes with pooled sensitivities. `settle_base_delta` handles empirical and continuation unigrams, `settle_row_edge_and_zero_birth` handles row and edge changes including newly positive counts, and `settle_layer_birth` handles newly active contexts. With word classes enabled, class statistics also contribute (§6).

**Correction for local coverage.** For some rows and edges, `row_locs` or `loc_occ` records local coverage. For $`n\gt0`$ occurrences of which $`l`$ were handled locally, `keep_frac` scales the pooled quantity by $`\max(0,1-l/n)`$. Suppose two positions have sensitivities 1 and 3 and the first has already been handled. Proportional scaling leaves 2, whereas subtracting the first position explicitly leaves 3. The proportional correction can therefore introduce approximation error of its own.

**Sparse storage.** On the unbounded fast path, let $`K`$ count distinct effective rules. With at least 4,096 explicit states (`n_states`) and $`24K\lt V`$, the implementation premarks the rows and edges that need sensitivity buffers. Otherwise it uses dense storage.

**Floating-point accumulation.** A frequent word can occur hundreds of thousands of times, with a different sensitivity at each position. The unbounded fast path accumulates per-word statistics for both unigram bases in double precision. For rows, edges, and class cells, `FastWriteCache` combines updates within each thread before writing batches to the shared tables. Even a single thread uses batching to limit rounding error in long sums of single-precision values. Parallel merge order can still affect rounding and change the sign of a delta close to zero.

## 5. Prefix-cache perturbation (`cache=True`)

Splitting affects the prefix cache in two ways. Changes to local suffix matches can be replayed near the source token. Changes to prefix length and word counts can persist to the end of the document. The fast path estimates their cumulative effect using prefix sums.

### 5.1 Global distribution and cache gating

At each original position, `query_only` uses the preceding tokens to predict $`P`$. It also records the unigram retention $`k_0`$, effective suffix retention $`K_{\mathrm{eff}}`$, and gate derivative $`\dot P`$. With document counts fixed and under the conditions of §3.3, the bit-loss derivatives are

$$
w_p=\frac{\partial\ell}{\partial p_{\mathrm{glob}}}=-\frac{K_{\mathrm{eff}}k_0}{P\ln 2},\qquad
w_b=\frac{\partial\ell}{\partial\ln b_{\mathrm{glob}}}=-\frac{\dot P}{P\ln 2}.
$$

The first path carries changes in the global probability. The second carries changes in the gates. Global backoff mass is a product of row weights, so its logarithm is a sum. Each relevant row can accumulate a log sensitivity. The code stores $`\dot P/P`$ in `row_grad_b` and later multiplies it by $`-1/\ln 2`$ and the estimated $`\Delta\ln\gamma`$. Section 6.3 gives the factor for a class-modulated layer.

### 5.2 Prefix statistics within the split block

The prefix before position $`i`$ contains $`i`$ tokens. Let $`c_x`$ count token $`x`$ and $`h=c_w`$ count the source $`w`$. Write $`m_x`$ for the multiplicity of $`x`$ in the replacement and $`m_x^{(j)}`$ for its multiplicity among the first $`j`$ pieces. When predicting piece $`j`$, starting at zero, the edited prefix length, count and number of distinct types are

$$
Z_j' = i + s h + j,
\qquad
c_{x,j}' = c_x + (m_x - \mathbf{1}[x = w]) h + m_x^{(j)},
\qquad
U_j' = \sum_x \mathbf{1}[c_{x,j}' \gt 0].
$$

For example, suppose `w` splits into `[a, a, b]` and the preceding sequence is `[w, x]`. When predicting the second `a` in the next occurrence of `w`, the expanded prefix is `[a, a, b, x, a]`. Its length is five, `a` occurs three times, and there are three types. The term $`m_x^{(j)}`$ accounts for pieces already read in this split.

The formula gives the unigram counts directly. To avoid rebuilding a separate suffix trie per candidate, `split_step` approximates the suffix updates using **the original prefix trie**:

- First piece: transfer successor counts from $`w`$ to $`a_0`$ on the matched path. When the tokens differ and both counts were positive, reduce the distinct successor count by one.
- Later pieces: look up suffixes after appending the first $`j`$ pieces to the original prefix. For $`d\le j`$, each earlier split contributes one internal transition. At greater depth use the count of successor $`w`$ in the original row at depth $`d-j`$. The most recent positions on both sides inform the recency bonus.

Several splits can create new suffixes spanning multiple blocks. This is where suffix replay can differ from rebuilding, even with exact prefix unigram counts.

### 5.3 Replay of both chains in the right-side window

For target position $`i=e+1+t`$ from §4.3, the cache path uses $`0\le t\lt8`$. `bridge_full` receives the updated global probability and backoff mass and recomputes the gates using the original prefix frequencies. It divides the cached suffix path into three segments:

1. **Short suffixes** (depth 1 through $`t`$): reuse the original counts and compute weights with the new global backoff mass.
2. **Bridge layers** (depth $`t+j`$, $`1\le j\le s`$): pool the document successor rows for $`a_{k-j}\cdots a_{k-1}R_t`$ and $`wR_t`$. Here the units are **occurrences in the document**. Add the counts and totals, take the size of the union of the successor sets, and assign the recency bonus to the later successor.
3. **Long suffixes**: shift original depth $`d\gt t`$ to $`d+s`$ and choose parameters using the new depth. Cache depth is capped at 64.

**Decomposition of the difference between chains.** Hold prefix unigram counts fixed. Write $`b_0,b_1`$ for backoff masses before and after updating the global inputs, with corresponding unigram outputs $`r_0,r_1`$. Let $`T_0,T_1`$ represent the original and bridged suffix paths, including the final blend. Define

$$
P_{ij}=T_j(r_i;b_i),\qquad P_{\mathrm{fr}}=T_0(r_1;b_0).
$$

$`P_{\mathrm{fr}}`$ updates the unigram output while retaining the original suffix gates. Scoring the two changes separately gives $`\Delta_{\mathrm{sep}}=-\log_2(P_{\mathrm{fr}}/P_{00})-\log_2(P_{01}/P_{00})`$. Joint replay gives $`\Delta_{\mathrm{joint}}=-\log_2(P_{11}/P_{00})`$. For positive probabilities away from clipping, the difference is

$$
\Delta_{\mathrm{joint}} - \Delta_{\mathrm{sep}}
= \underbrace{-\log_2\frac{P_{10}}{P_{\mathrm{fr}}}} _ {\text{gate correction}}
+ \underbrace{-\log_2\frac{P_{11} P_{00}}{P_{10} P_{01}}} _ {\text{bridge interaction}}.
$$

Check the two corrections with a one-layer example. Take $`T_j(r;b)=r+0.9b(q_j-r)/(1+b)`$, local probabilities $`(q_0,q_1)=(1/2,3/4)`$, inputs $`(r_0,r_1)=(1/4,1/3)`$, and backoff masses $`(b_0,b_1)=(1/2,1/4)`$. Substitution gives

| $`P_{00}`$ | $`P_{01}`$ | $`P_{10}`$ | $`P_{11}`$ | $`P_{\mathrm{fr}}`$ |
| ---: | ---: | ---: | ---: | ---: |
| $`13/40`$ | $`2/5`$ | $`109/300`$ | $`49/120`$ | $`23/60`$ |

The separate estimate is $`-0.53772`$ bits. Adding the gate correction $`0.07731`$ and the interaction $`0.13111`$ gives approximately $`-0.32931`$ bits jointly. The identity holds for the specified paths. Replay itself is a local approximation.

### 5.4 Interval aggregation for the unigram layer

**Prefix length and distinct word count.** In the figure, each split `w → a b` increases the prefix length at later positions by one. The change in the distinct word count depends on the presence of `w`, `a`, and `b` before and after replacement.

![Two source occurrences and two first occurrences of pieces: the length change rises from one to two, while the type change falls from one through zero to minus one.](assets/perturbation_prefix_settle_en.svg)

At a non-source position let $`Z_0,U_0,c_0`$ denote prefix length, distinct types and target count. Starting from the [cache equations](algorithm_en.md#61-causal-two-tier-structure-and-16-parameter-encoding-map), write the suffix part as an affine map:

$$
\begin{aligned}
U_{\mathrm{eff}}&=U_0+u_0, & B_0&=U_{\mathrm{eff}}+f_0(Z_0-\delta_0 U_0), \\
p_{\mathrm{uni}}&=\frac{U_{\mathrm{eff}}p_{\mathrm{glob}}+f_0\max(c_0-\delta_0,0)}{B_0},
& P&=R_{\mathrm{suf}}+K_{\mathrm{eff}}p_{\mathrm{uni}}.
\end{aligned}
$$

Hold the global inputs, target count and suffix map fixed. Following the implementation, use $`g_i`$ for the loss derivative with respect to length and $`u_i`$ for the **negative** loss derivative with respect to distinct types.

$$
g_i = \frac{\partial \ell}{\partial Z_0} = \frac{K_{\mathrm{eff}} f_0 p_{\mathrm{uni}}}{B_0 P \ln 2},
\qquad
u_i = -\frac{\partial \ell}{\partial U_0} = \frac{K_{\mathrm{eff}}\bigl[p_{\mathrm{glob}} - (1 - f_0 \delta_0) p_{\mathrm{uni}}\bigr]}{B_0 P \ln 2}.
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

#### Correction for changes in target frequency

At positions 3 and 5 in the diagram, the inserted `a` and `b` also change the count of the target itself. Write $`\Delta a=\max(c_0+\Delta c-\delta_0,0)-\max(c_0-\delta_0,0)`$, $`\Delta Z=sh`$, and $`d=\Delta U_i`$. To isolate the change in unigram statistics, introduce three dimensionless quantities:

$$
\begin{aligned}
\Delta B &= f_0 \Delta Z + (1 - f_0 \delta_0) d, &\zeta &= \frac{\Delta B}{B_0}, \\
\xi &= \frac{K_{\mathrm{eff}} f_0 \Delta a}{B_0 P}, &\eta &= \frac{R_{\mathrm{suf}} \Delta B + K_{\mathrm{eff}} p_{\mathrm{glob}} d}{B_0 P},
\end{aligned}
$$

Substituting both unigram predictions into the same suffix map gives $`P'/P=(1+\xi+\eta)/(1+\zeta)`$. Accounting for the target-count change alone and linearizing the other two changes gives $`\widehat\Delta_{\mathrm{iso}}=-\log_2(1+\xi)-(\eta-\zeta)/\ln 2`$. Let $`\omega=\eta/(1+\xi)`$. For $`t\gt-1`$, the integral $`\phi(t)=t-\ln(1+t)=\int_0^t x/(1+x)\thinspace\mathrm dx`$ gives $`0\le\phi(t)\le F(t)=t^2/[2\min(1,1+t)]`$. Away from loss clipping, the remainder $`E=-\log_2(P'/P)-\widehat\Delta_{\mathrm{iso}}`$ satisfies

$$
E \ln 2 = -\phi(\zeta) + \phi(\omega) + \xi \omega,
\qquad
-F(\zeta) + \xi \omega \le E \ln 2 \le F(\omega) + \xi \omega.
$$

For a simple special case, change only the number of distinct types ($`\xi=\Delta Z=0`$) and assume $`f_0\delta_0\le1`$. Set $`t=d/U_{\mathrm{eff}}\gt-1`$. From the denominator formula, $`\zeta`$ lies between zero and $`t`$. The value $`\omega=\eta`$ is a convex combination of $`\zeta`$, $`t`$, and zero, so it lies in the same interval. Both values of $`\phi`$ therefore lie between zero and $`\phi(t)`$, giving

$$
|E| \le \frac{\phi(d / U_{\mathrm{eff}})}{\ln 2} \le \frac{(d / U_{\mathrm{eff}})^2}{2 \min(1, 1 + d / U_{\mathrm{eff}})\ln 2}.
$$

**Hit correction.** When the target is a replacement piece and $`\Delta c\gt0`$, `active_pool` already identifies the affected candidates. `hit_gain_corr` updates $`c_0,Z_0,U_0`$ together and measures the loss change at $`P'_{\mathrm{pre}}=P+K_{\mathrm{eff}}(p'_{\mathrm{uni}}-p_{\mathrm{uni}})`$. Subtract the linear term already covered by interval summation. With the public sign convention this gives

$$
\Delta_{\mathrm{hit,corr}}=\bigl[\ell(P'_{\mathrm{pre}})-\ell(P)\bigr]-\bigl(g_i\Delta Z-u_i\Delta U\bigr).
$$

Adding the correction to the linear term recovers the unigram loss difference at fixed global inputs and the original suffix map. If the global chain or cached suffix also changes at that position, its interaction with the unigram layer can still contribute error.

### 5.5 Numerical floors for backoff mass and prediction probability

Cache gates use $`\ln\max(b_{\mathrm{glob}},10^{-12})`$. At $`b_{\mathrm{glob}}\le10^{-12}`$, `query_only` sets the gate-path derivative to zero. The other floor, $`10^{-300}`$, is used when taking the log of a token probability. The two floors apply to backoff mass and predicted probability, respectively.

## 6. Word classes and the prefix cache

### 6.1 Effect of word counts on class interpolation

Hold class labels, selected higher-order rows, continuous parameters, and this layer's class statistics fixed. Consider a continuation row with positive direct mass. For one target token, write $`R`$ for word-level direct mass, $`\gamma`$ for the original backoff weight, and $`p_{\mathrm{in}}`$ for the shorter-context prediction. Expand the [coarse and fine mixtures](algorithm_en.md#74-class-distributions-and-backoff-weights) in order. The retained word weight $`\omega`$ and the weighted class contribution $`Q_{\mathrm{cls}}`$ are

$$
\omega=(1-\lambda_c)(1-\lambda_f),\qquad
Q_{\mathrm{cls}}=(1-\lambda_f)\lambda_c Q_c+\lambda_f Q_f.
$$

Summing $`Q_{\mathrm{cls}}`$ over the vocabulary gives $`1-\omega`$. Set $`E_\tau=\exp(\tau_c\lambda_c+\tau_f\lambda_f)`$ and $`D=\gamma+(1-\gamma)E_\tau`$. Substitute the class mixture and adjusted backoff weight $`\gamma'=\gamma/D`$ into the prediction:

$$
P_{\mathrm{out}}=\frac{E_\tau\omega R+E_\tau(1-\gamma)Q_{\mathrm{cls}}+\gamma p_{\mathrm{in}}}{D}.
$$

Keeping $`p_{\mathrm{in}}`$ fixed and treating $`R`$ and $`\gamma`$ as separate inputs, differentiate the quotient to obtain

$$
s_R = \frac{\partial P_{\mathrm{out}}}{\partial R} = \frac{E_\tau\omega}{D},\qquad
s_g = \frac{\partial P_{\mathrm{out}}}{\partial\gamma}
= \frac{E_\tau}{D^2}\Bigl[p_{\mathrm{in}}-Q_{\mathrm{cls}}-(1-E_\tau)\omega R\Bigr].
$$

A quick check: set both class weights to zero. Then $`\omega=E_\tau=D=1`$ and $`Q_{\mathrm{cls}}=0`$. The two derivatives reduce to 1 and $`p_{\mathrm{in}}`$, matching §3.3.

Bottom-level bigram votes can change too. `ClsCellSlot` pools sensitivities for one class and successor pair. `ClsGrpGrad` pools sensitivities to the total and support size of a class. `settle_cls_level` combines changes in votes with these summaries to estimate the cost at other positions.

### 6.2 Changes in left neighbors and corrections to class counts

Consider `w → a b` in `x w y z`. The edited sequence is `x a b y z`. Let $`g`$ denote the class at the relevant granularity:

| Position scored | Class information to check |
| :--- | :--- |
| First piece `a` | Use the class of `x`, redirect votes from `w` to `a`, and estimate overlap with existing votes. If the preceding token is itself `w`, its expansion ends in `b`. At a document start use the empirical unigram. |
| Second piece `b` | The left neighbor is now `a`. Add a vote if `w` occurs in the training fold and the pair `(a,b)` was absent. |
| Immediate successor `y` | The bottom class changes from $`g(w)`$ to $`g(b)`$. This can matter even when longer contexts do not match. |
| Next token `z` | The immediate predecessor is still `y`, but when backing off to `y`, the neighbor to its left changes from `w` to `b`. An active higher-order class row can therefore change the backoff weight. |

More generally, for $`t\ge1`$ in §4.3, the length-$`t`$ suffix $`R_t`$ stays intact while its left neighbor changes. The code saves this layer in `cls_tail[t]` so that it can recompute the row using the class of the final piece.

### 6.3 Perturbations with both word classes and the prefix cache

In the forward calculation the global chain supplies its adjusted prediction and backoff mass to the prefix cache. For loss derivatives, apply the chain rule in reverse order. The derivative $`w_p`$ from §5.1 measures the effect of global probability; $`s_R,s_g`$ propagate this effect to each row. For the gate path, differentiate $`\ln\gamma'=\ln\gamma-\ln D`$:

$$
\frac{\partial\ln\gamma'}{\partial\ln\gamma}
=1-\frac{\gamma(1-E_\tau)}{D}=\frac{E_\tau}{D},\qquad
\left.\frac{\partial\ell}{\partial\ln\gamma}\right| _ {\mathrm{gate}}
=w_b\frac{E_\tau}{D}.
$$

`emit_hot_cache` accumulates $`(\dot P/P)(E_\tau/D)`$ into `row_grad_b`. As in §5.1, the negative sign and conversion to bits are applied later. These derivatives describe continuous changes along a given path. The refit experiment in §9 also includes discrete changes in labels and row selection.

## 7. Execution order and source map

### 7.1 Update order for the prefix cache

The pseudocode below follows the dependencies in the unbounded-order fast path. Candidates at one position must see the same read-only prefix. Update the cache with the observed token after processing those candidates.

```text
Prepare rules, matching index, and sensitivity buffers
For each document:
    Prepare LOO statistics if needed; reset the cache and candidate windows
    For each original position i:
        Predict the original token and backoff mass; record the suffix chain
        If caching, query the prefix and compute the output and derivatives
        Pool sensitivities for the base and active extensions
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

### 7.2 Source code index

The entry point for batch evaluation is `Session::delta_bits` (`void delta_bits(`) in [`_core.cpp`](../any_gram/_core.cpp). Section 1.4 lists the evaluation paths. Bracketed numbers refer to the section map at the beginning of the source file.

| Computation | Source section | Main symbols |
| :--- | :--- | :--- |
| Deduplication and dispatch | `[6.9]`, `[7]` | `Batch`, `all_single_splits`, `delta_bits` |
| Unigram counts and cache | `[6.1]`, `[6.9]` | `Unigram`, `dispatch_unigram_cache_gains` |
| Backoff rows and moment estimates | `[6.1]` | `Row`, `BridgeDelta`, `hessian_log_loss` |
| LOO and class counts | `[5.4]`, `[5.6]`, `[6.2]` | `ExclTable`, `ClassFold`, `apply_cls_mod` |
| State access and intersection reuse | `[6.3]`, `[6.4]` | `FastStats`, `CandidateIndex`, `BridgeBank`, `BridgeMemo` |
| Recording the suffix chain | `[6.5]` | `StepOutT`, `StepTraceT`, `score_step_fast_loo` |
| Split blocks and right bridges | `[6.6]` | `del_score_step`, `del_bridge_layer`, `del_score_restored` |
| Candidate preparation, document scan, and worker reduction | `[6.7]` | `LooCtx`, `prepare_candidates`, `scan_corpus`, `scan_corpus_local` |
| Cache query, replay and hit correction | `[4]` | `query_only`, `split_step`, `bridge_full`, `hit_gain_corr` |
| Interval sums on the cache path | `[6.9]` | `scan_corpus_cache`, `CacheDocCand`, `close_interval` |
| Global effects | `[6.8]` | `accumulate_global_adjoint`, `finalize_gains`, `settle_cls_level` |

### 7.3 Validation cases and criteria

The following cases isolate individual calculations on small corpora. The [test documentation](../tests/README.md) lists the automated checks.

| Property | Case and criterion |
| :--- | :--- |
| Excluding the only document | Split a token at order one with fixed vocabulary size and verify the uniform prediction of §4.1. |
| Duplicate documents | Check which pairs survive after removing one copy. Exclusion requires a whole-document match. |
| Rows sharing multiple successors | Check the discount sum and total probability in the example of §4.3. |
| Row totals crossing a boundary | Recompute the discount bin when moving between 4 and 5, 32 and 33, or 256 and 257. |
| Source appears in its own expansion | Expand original matches only once. Use §1.4 to check whether this triggers a refit. |
| Adjacent sources | The first window stops before the next source. The second split now follows the last piece of the first. |
| First original occurrence of a piece | At positions 3 and 5 of §5.4 the type change updates after scoring the position. |
| Several rules share one piece | Compute $`\Delta c`$ using each rule's multiplicity and source count separately. |
| Changed left neighbor in a class row | In `x w y z`, check the bottom layer for `y` and the higher row for `z` as in §6.2. |
| Single and batch results differ | Check that the whole batch uses the same path, then compare sparse layout and floating-point reduction effects. |

## 8. Interactions between replacement rules and pruning error

`delta_bits(rules)` evaluates each edit relative to the same starting corpus. Even with `exact=True` for every rule, multiple edits can affect the same count row. Their individual deltas need not sum to the effect of the whole batch.

To analyze one pruning round, fix a set $`D`$ of source tokens with one split per token. Assume an acyclic dependency graph so recursive expansion terminates. Refit each edited corpus, use the same document-level LOO settings, and measure all changes relative to the same original cost.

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

In order, the terms measure the gap between estimates and individual refits, interactions within a batch, nested expansion, retokenization, and vocabulary compaction. The last term can include changes in clustering or initialization caused by renumbering. To assess generalization, retokenize the same held-out texts with each tokenizer and score the resulting sequences.

## 9. Fast estimates versus refits

The two agreement rates use different references. Holding parameters and class structure fixed isolates the approximation error in estimating the effects of count changes. Agreement with a per-rule refit measures accuracy in predicting the direction of the final loss change.

| Setting | Agreement with fixed parameters | Agreement with refits | False selections / misses vs. refits |
| :--- | ---: | ---: | ---: |
| Base | 43 / 48 | 43 / 48 | 1 / 4 |
| Prefix cache | 42 / 48 | 42 / 48 | 2 / 4 |
| Word classes | 46 / 48 | 28 / 48 | 2 / 18 |
| Cache and classes | 48 / 48 | 23 / 48 | 2 / 23 |

Select a split when $`\Delta\lt0`$. A false selection predicts savings that disappear on refitting. A miss overlooks savings that appear on refitting. With both extensions, the fast estimate selected six splits. Four of these still saved bits after refitting, out of 27 splits with refitted savings. **Checking only negative estimates would miss 23 beneficial splits in this sample.**

### 9.1 Experimental design

- Take the first 1,500 documents in the word-level training stream (548,351 tokens). Map observed IDs in increasing order to a contiguous vocabulary of 57,188 tokens. Use `order='inf'` and `loo=True`.
- Keep splits whose source occurs at least three times and whose replacement consists of 2–16 observed IDs excluding the source. Sort the 29,149 eligible rules by frequency, then source ID. Partition with `np.array_split` into eight groups. Use `np.random.default_rng(42)` to pick six per group without replacement. Selected source frequencies range from 3 to 153 with median 6.5. Sampling selects evaluation rules only. Each rule is evaluated on all 1,500 documents.
- `fast_bits` and `refit_bits` come from `exact=False` and `exact=True` on the same batch. `fixed_bits` comes from a separate diagnostic: rewrite and rebuild counts for each rule, restore the original continuous parameters and labels, identify selected higher-order rows by the original contexts and classes, clear any cached training loss, and rescore with LOO. This is $`\Delta_{\mathrm{fix}}`$ in §2.2.

### 9.2 Per-rule data and reproduction of results

The [per-rule CSV](assets/perturbation_48.csv) has 192 rows: 48 rules evaluated with four settings. `source_id` and `target_ids` use the local vocabulary of this experiment. The last three columns are total changes in bits across the corpus. Run the following from the project root:

```python
import csv
from collections import defaultdict
from statistics import mean

batches = defaultdict(list)
with open('docs/assets/perturbation_48.csv', encoding='utf-8', newline='') as f:
    for row in csv.DictReader(f):
        batches[int(row['cache']), int(row['cls'])].append(row)

for flags, rows in batches.items():
    for ref in ('fixed_bits', 'refit_bits'):
        pairs = [(float(x['fast_bits']), float(x[ref]), int(x['occurrences']))
                 for x in rows]
        mae = mean(abs(a - b) / n for a, b, n in pairs)
        agree = sum((a < 0) == (b < 0) for a, b, _ in pairs)
        print(flags, ref, f'{mae:.3f} bit/occ', f'{agree}/{len(rows)}')
```

See [Benchmarks](benchmarks_en.md) for errors and correlations against both references. With word classes, the difference between the fixed and refitted controls includes changes in continuous parameters, clustering and row selection. Actual pruning also involves the batch interactions of §8. Evaluate the resulting tokenizer on held-out BPB.
