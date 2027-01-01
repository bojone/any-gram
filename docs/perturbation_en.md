[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Perturbation** · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Tools](../tools/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](perturbation.md)

# Replacement perturbations: definitions, algorithms, and error analysis

To assess the cost of removing `ab` from a vocabulary, try splitting it into two tokens: `ab → a b`. The reverse edit, `a b → ab`, merges tokens. The edit `ab c → a bc` moves a boundary while keeping the token count fixed. All three ask the same question: **How many more or fewer bits would it take to predict the same text with this tokenization?**

A **replacement perturbation** measures how one rule changes prediction cost on the training corpus. `delta_bits()` reports the change in bits and `delta_bpb()` the change in bits per byte. Both use **after minus before: negative values mean savings**.

An edit changes the tokens to predict at a match. It can also change the history for later predictions. Changes in global counts can even affect documents with no matches. At orders two and above, rules can share a scoring pass over the original corpus. The fast path recomputes costs near matches and estimates the remaining effects. To check the estimates, apply each rule separately, refit the model, and rescore the edited corpus.

| Topic | Sections |
| :--- | :--- |
| Evaluation modes and interpretation | [1. Rules and modes](#1-replacement-rules-and-evaluation-modes) · [2. Loss decomposition](#2-decomposition-of-the-change-in-loss) |
| Count changes and loss propagation | [3. From probabilities to bits](#3-from-probabilities-to-bits) · [4. Local replay and global estimation](#4-local-replay-and-global-estimation) |
| Prefix cache and implementation | [5. Prefix-cache perturbation](#5-prefix-cache-perturbation) · [6. Execution and source map](#6-execution-order-and-source-map) |
| Error analysis and verification | [7. Interacting edits](#7-interactions-between-replacement-rules-and-pruning-error) · [8. Per-rule checks](#8-fast-estimates-versus-per-rule-refits) |

## 1. Replacement rules and evaluation modes

### 1.1 Corpus transformation and notation

A rule $`r:u\to v`$ maps a nonempty source sequence $`u`$ to a nonempty destination sequence $`v`$. Their lengths in tokens are $`p=|u|`$ and $`q=|v|`$. In each document of the training corpus $`D`$, select non-overlapping matches from left to right. Replace each matched $`u`$ with $`v`$ to obtain $`D_r`$. Inserted tokens are ineligible for matching during this pass. With $`m_r`$ matches, the token count changes by $`m_r s`$, where $`s=q-p`$.

```text
delta_bits(rules, order='inf', cache=False, exact=False)
delta_bpb(rules, byte_lens, order='inf', cache=False, exact=False)
```

Both methods evaluate each rule independently against the same corpus and return the results in input order. To edit the model's corpus, call `replace(u, v)`, which returns the match count. Source IDs must be in the original vocabulary. Destination IDs may be new, in which case a match grows the vocabulary as needed.

**What removal means.** For pruning, replace a token with a nonempty sequence that decodes to the same bytes. The caller checks byte equivalence because the API works with IDs. Even if the token disappears from the corpus, its ID still occupies a vocabulary slot. [Section 7](#7-interactions-between-replacement-rules-and-pruning-error) separates the effects of retokenization and vocabulary compaction.

Hold `order` and `cache` fixed. Write $`L(D)`$ for the leave-one-document-out prediction cost reported by `train_bits()` after fitting on $`D`$ and $`B`$ for the original byte count summed over `byte_lens`. For $`B\gt0`$, the exact quantities of interest are

$$
\Delta\mathrm{bits}_r=L(D_r)-L(D),\qquad
\Delta\mathrm{BPB}_r=\frac{\Delta\mathrm{bits}_r}{B}.
$$

A nonempty corpus requires $`B\gt0`$. An empty corpus permits $`B=0`$ and gives zero for every rule. Each token costs $`\ell(P)=\max(0,-\log_2\max(P,10^{-300}))`$ bits. Away from clipping the difference is $`-\log_2(P'/P)`$. When clipping applies, evaluate the two costs before subtracting. The cost of a sequence is the sum of its successive token costs.

### 1.2 Fast estimation and recalibration

In the hierarchical gated model, an edit can change counts and within-document histories. A fresh `fit()` can also change the gate parameters. The evaluation modes serve two purposes:

- **Screening (`exact=False`, default).** Keep the original gate table at every order, even if an edit grows the vocabulary. Estimate the bit deltas $`\widehat\Delta`$ in a shared scan for eligible rules and recount the others individually (§1.4).
- **Verification (`exact=True`).** Use the per-rule refit delta $`\Delta_{\mathrm{refit}}`$ as the reference. It is defined by applying each edit independently and recalibrating the gates (`fit_joint`) with the same one-pass stationary calibration as `fit()`. Check it by rescoring an independent copy after `replace()`.

**Why do the two modes agree at order one without caching?** Every position uses the smoothed empirical distribution of its training fold. Only counts, lengths, and vocabulary size enter this distribution, so recalibration leaves it unchanged. Both deltas equal the count formula in §4.1. With caching enabled, a full recount at the original gates and a refit can give different results.

**Why leave one document out?** Excluding one copy of the current document from global counts prevents the model from recovering the answer from that document’s own long contexts. The cache can still use its observed prefix. Exclude the original document before the edit and its rewritten version afterward. To verify a rule, use `train_bits(loo=1)` with matching `order` and `cache`, retaining vacated IDs in the vocabulary.

### 1.3 Example of count changes across documents

Take documents `[0, 2]` and `[0, 1]` with $`V=3`$. Score `[2] → [0, 1]` at order one with LOO enabled and the cache off. Call the remaining training corpus the **training fold**. If it contains $`N`$ tokens, including $`c_x`$ copies of $`x`$, smoothing with $`\varepsilon=10^{-4}`$ gives $`P(x)=(10000c_x+1)/(10000N+3)`$.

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

Together the documents save about 25.405788 bits. The unedited second document accounts for 51.6% of the savings. Even in this unigram example, rescoring only the match would miss over half the gain.

### 1.4 Evaluation paths for rule batches

`Batch` deduplicates rules by the full pair $`(u,v)`$. Identity rules and rules with no matches return zero. Duplicate rules share one result. Let $`K`$ count the distinct effective rules that remain. At orders two and above, the fast path handles rules with $`1\le p,q\le256`$ in two branches:

- **Ordinary split:** $`p=1, q\ge 2`$, all destination IDs are in the original vocabulary, and the destination excludes the source token.
- **General replacement:** all other rules, including merges, equal-length edits, many-to-many replacements, splits introducing new IDs, and self-containing expansions of one token (the destination includes the source).

Both branches can run in one batch. Every order supports both cache settings. Let $`M`$ denote the stream length including separators and $`K_f`$ the number of effective rules that pass the length, count, and edit budget checks.

| Query | Path for `exact=False` |
| :--- | :--- |
| `order=1` | Score each rule in full. The base uses the smoothed empirical distribution (§4.1). With caching enabled, recount each edited corpus in full using the original 11 unigram cache gates (§5.4). |
| Finite `order >= 2` | If $`K_f\lt2`$ or $`K_f M\le 2^{14}`$, recount each rule in full. Otherwise eligible rules can share a scan to estimate deltas and the others receive individual recounts. |
| `order='inf'` | Eligible rules share the original scoring pass, replay local edits and estimate global effects. Even one rule can take this path. Recount the other rules individually. |

**Full recount and recalibration.** For a full recount, `build_index` builds a lightweight index for each edited corpus and `em_tree_train_bits` scores it in full at the original gates. Rules flagged during estimation also receive this check (§4.4). For `exact=True`, a per-rule refit defines the reference. At order one without caching, only the smoothed empirical distribution affects the result. If only one document is nonempty, the count formula in §4.1 gives the delta directly.

**Limits of the shared scan.** The corpus must contain at least one token, and the stream including separators must contain at least four symbols. `can_run_turbo` checks the document count, maximum document length, index ranges, batch dimensions, and local count limits. Each token frequency must be below $`2^{30}`$ for a 32-bit index or $`2^{31}`$ for a 64-bit index. If the corpus or the entire candidate set exceeds these limits, recount each rule in full. A rule that exceeds the length limit or whose added counts may overflow a signed 32-bit integer leaves the shared scan individually.

**Which rules share a scan?** General replacements at finite order require collecting count changes near matches (§4.2). To bound temporary storage, the engine can divide candidates into blocks based on the estimated cost of these records. Rules in each block share one scoring pass over the original corpus. The table uses the eligible count $`K_f`$ before blocking. For a source that can overlap itself and occurs more than once, preparation also counts non-overlapping matches by document. Cache replay accounts for the edited prefix: even a one-token document has a history once the first piece of a split has been read.

**Mixed batch.** `split` is an ordinary split. `self_split` contains the source on the right and takes the general branch. Compare the result for `split` alone and in a mixed batch:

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

Both calls here qualify for the unbounded-order fast path. In general, batching can change the evaluation path or the [accumulator layout](#44-global-estimates-outside-the-local-window). When comparing results, check dispatch first, then consider rounding and its effect on branch selection.

## 2. Decomposition of the change in loss

### 2.1 Alignment of positions before and after replacement

**Align blocks before comparing costs.** After the merge `[a, b, x, a, b] → [w, x, w]`, the same `x` has a different index. Partitioning the original into `[a, b] | [x] | [a, b]` aligns it with `[w] | [x] | [w]`. For the first block, subtract the original cost of predicting `a` and then `b` from the new cost of predicting `w`.

For any $`p\to q`$ rule, each non-overlapping match occupies one block whose length changes from $`p`$ to $`q`$. Every untouched token occupies a block of length 1. Matching by document and block number lets us compare costs even when token counts change.

The figure shows the reverse operation, a split $`w\to(a_0,\ldots,a_{k-1})`$ with $`s=k-1`$. Each original block now consists of one token $`x_i`$ at position $`i`$. Set $`o_0=0`$ and $`o_{i+1}=o_i+1+s\mathbf{1}[x_i=w]`$. The edited block is $`[o_i,o_{i+1})`$, with boundaries `[0, 2, 3, 5]` in this example.

![Source positions map to multi-piece blocks on the left; remaining positions belong to the right; all blocks contribute to parameter refitting](assets/perturbation_blocks_en.svg)

Let $`i`$ index both document and block, and let $`S`$ contain the matched blocks. The **left side** is the loss change in matched blocks. The **right side** covers all other blocks, including tokens before the first match and entire documents with no match. Local windows to the right of matches cover only part of this set.

First hold the vocabulary fixed. Switch one column at a time in the table to separate history, count, and gate effects. The **base model** comprises the **unigram base** (empirical and continuation distributions) and the **upper layers** (rows with nonempty contexts).

| Path | Scored sequence and cached prefix | Unigram counts | Upper-layer counts | Gate parameters |
| :---: | :---: | :---: | :---: | :---: |
| $`A_i`$ | Original | Original | Original | Original |
| $`H_i`$ | Edited | Original | Original | Original |
| $`I_i`$ | Edited | Edited | Original | Original |
| $`C_i`$ | Edited | Edited | Edited | Original |
| $`F_i`$ | Edited | Edited | Edited | Recalibrated |

Each letter denotes a sum of token costs within a block. Exclude the same document index from the corpus version used for each column. Start the cache empty in each document and update it with the sequence being scored. The intermediate quantities $`H,I`$ isolate individual effects. Compare $`A\to C\to F`$ for matched blocks. Elsewhere, the target token stays the same, so change the history first, then counts, then gates: $`A\to H\to C\to F`$.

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

Inserting $`I`$ splits $`C_i-H_i`$ into a unigram change $`I_i-H_i`$ and an upper-layer change $`C_i-I_i`$. The intermediate terms cancel exactly. Attribution depends on the order: here the count term absorbs the interaction between history and counts because counts change second.

### 2.2 Fixed-parameter and refitted references

- **Fixed gates:** $`\Delta_{\mathrm{fix}}=\sum_i(C_i-A_i)`$. Recount and fully rescore the edited corpus with all 408 gate parameters fixed. Then $`\Delta_{\mathrm{fix}}=\Delta_{\mathrm{left}}+\Delta_{\mathrm{right}}`$, where $`\Delta_{\mathrm{right}}=\Delta_{\mathrm{history}}+\Delta_{\mathrm{counts}}`$. At any finite order, pass one rule per call with `exact=False` to obtain this reference.
- **Per-rule refit:** $`\Delta_{\mathrm{refit}}=\sum_i(F_i-A_i)`$. Recalibrate the gates on the edited corpus before scoring. `exact=True` gives this reference (§1.2). It differs from the fixed-gate reference by $`\Delta_{\mathrm{param}}`$.

For new IDs, use just $`A,C,F`$: the original vocabulary for $`A`$ and the enlarged vocabulary for $`C,F`$. This assigns vocabulary growth to the fixed-gate term without asking the original model to score new IDs. In both cases, define error as **reference minus estimate**:

$$
\Delta_{\mathrm{refit}} - \widehat\Delta
= (\Delta_{\mathrm{refit}} - \Delta_{\mathrm{fix}}) +
(\Delta_{\mathrm{fix}} - \widehat\Delta).
$$

The first term measures the effect of recalibration; the second measures estimation error at fixed gates. They can reinforce or offset each other. **The gate table stays fixed.** Counts can still cross bin boundaries and select a different entry at the same position. This change belongs to $`\Delta_{\mathrm{fix}}`$.

**When does the first-order gate effect vanish?** [Algorithm §2.4](algorithm_en.md#24-the-envelope-theorem-and-conditions-for-freezing-parameters) gives sufficient conditions: calibration and evaluation use the same objective, the perturbation is smooth, and the gates follow a differentiable path of stationary points with a fixed set of active bounds. Under these conditions, freezing and reoptimizing agree to first order.

Actual edits are discrete. One-pass stationary calibration can leave a gradient residual. The calibration objective includes a Beta prior, whereas `train_bits()` measures prediction cost alone. Order and cache settings can also differ. Even along a smooth path, $`\Delta_{\mathrm{param}}`$ can therefore contain a first-order term. [Section 8](#8-fast-estimates-versus-per-rule-refits) shows how to measure the gap.

## 3. From probabilities to bits

Why can one extra count save a dozen bits in one case and almost nothing in another? First track how much of the probability change reaches the end of the backoff chain. Then compare it with the original prediction probability.

### 3.1 Probability propagation along the backoff chain

A base model row maps the input probability $`x`$ to $`R_y+\gamma x`$ ([Algorithm §1.2](algorithm_en.md#12-raw-counts-continuation-counts-and-interpolation)). Compose the layers above a chosen input as $`P=A+\Gamma x`$, where $`\Gamma`$ is the product of their backoff weights. When both segments change, the exact identity is

$$
P'-P=(A'-A)+(\Gamma'-\Gamma)x+\Gamma'(x'-x).
$$

With the upper segment fixed, multiply the change from below by $`\Gamma`$. When the upper segment also changes, the last term uses the new weight $`\Gamma'`$ and includes the interaction. If $`x`$ increases by 0.1 and $`\Gamma`$ rises from 0.2 to 0.3, the last term contributes 0.03, including 0.01 from the interaction.

**Continuation state and top-layer readout.** The base model uses the smoothed empirical distribution at document starts and at every position at order one (§4.1). For orders two and above, consider predicting $`y`$ after a prefix of length $`t\ge1`$. At depth $`j`$, write the affine map as $`F_j^\ast`$ for continuation counts and $`F_j^c`$ for raw frequencies. An empty row gives the identity map. Starting with $`Q_0=P_{\mathrm{cont}}(y)`$, compute $`Q_j=F_j^\ast(Q_{j-1})`$ from short to long suffixes. For finite order $`n\ge2`$ the maximum depth is $`d_{\max}=n-1`$, giving

$$
P^{(n)}(y)=\begin{cases}
Q_t,& t\lt d_{\max},\\
F_{d_{\max}}^c(Q_{d_{\max}-1}),& t\ge d_{\max},
\end{cases}
\qquad P^{(\infty)}(y)=Q_t.
$$

At order two, $`d_{\max}=1`$ and the result is $`F_1^c(Q_0)`$. At order six a four-token prefix yields $`Q_4`$. Prepend one token and the output becomes $`F_5^c(Q_4)`$. At order seven this same five-token prefix yields $`Q_5`$. For an edit, align the continuation layers first and select the top layer by the **edited depth**. This decomposition is exact. The approximations concern edited statistics and the loss outside the replay window.

**Two backoff masses.** `Prediction` stores the base model probability `p` and the calibrated `backoff` (the product of the row weights $`\gamma`$). With caching, `b_ref` supplies a reference backoff mass for gate selection. Let $`Z`$ be the row total and $`b_0,b_1,b_2`$ the numbers of successors with counts one, two, and at least three. In the product for $`b_{\mathrm{ref}}`$, an empty row contributes 1, each order in an implicit uniform span contributes $`1/2`$, and a nonempty explicit row contributes $`(b_0+2b_1+3b_2)/(2Z)\le 1/2`$.

### 3.2 Finite differences at the base and first-order approximation error

Consider $`H\to I`$ in §2.1. Fix the upper layers, prefix counts, and cache gates, changing only the unigram probability from $`Q`$ to $`Q'`$. Composing the fixed layers gives $`P=A+\beta Q`$ and $`P'=A+\beta Q'`$. Let $`b`$ be the product of backoff weights in the base model. Without caching, $`\beta=b`$; with caching, $`\beta=bK_{\mathrm{suf}}\pi_0`$, using the cache retention factors in §3.3.

**Theorem (bounds on the unigram finite difference).** Suppose $`Q,Q',P\gt0`$ and neither endpoint is clipped. Let $`\rho=\beta Q/P\in[0,1]`$ be the unigram share and $`z=Q'/Q`$ the probability ratio. The exact bit delta $`\Delta\ell=-\log_2(1+\rho(z-1))`$ satisfies

$$
-\frac{\rho(z - 1)}{\ln 2} \le \Delta \ell \le -\rho \log_2 z.
$$

**Proof.** Write $`P'/P=1+\rho(z-1)=(1-\rho)+\rho z`$. Apply $`\ln(1+x)\le x`$ for $`x\gt-1`$ to the first form for the lower bound. Concavity of the logarithm applied to the second gives $`\log_2(P'/P)\ge\rho\log_2 z`$, yielding the upper bound.

The lower bound is the tangent at $`z=1`$. Its accuracy depends on the relative change $`\rho(z-1)`$. For $`\rho=1`$ and $`z=1.01`$, the exact change and the tangent are about $`-0.01436`$ and $`-0.01443`$ bits. A token gaining its first count after relying solely on smoothing gives a very different picture.

**Example of a new left neighbor.** Use a vocabulary of four tokens, $`\varepsilon=10^{-4}`$, and documents `[2, 3]` and `[1, 0, 1]`. Hold out the first document and predict `3` after `2`. The rule `[0] → [3, 1]` rewrites the second document as `[1, 3, 1, 1]`. Both training folds lack `2`, so both predictions use the continuation unigram directly: $`\rho=1`$.

- Initially `3` has no left neighbor and $`Q=\varepsilon/4`$.
- The edited fold has four distinct bigrams: `(SEP, 1)`, `(1, 3)`, `(3, 1)`, and `(1, 1)`. Token `3` now has one left neighbor, giving $`Q'=(1-\varepsilon)/4+\varepsilon/4=1/4`$.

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

**Independent check of the continuation unigram.** For a single-token source, draw a directed edge for each document start and each adjacent pair. Let $`\pi(x)`$ be the expansion of $`x`$, a singleton for unchanged tokens and the separator. Map each original edge $`(x,y)`$ from the last token of $`\pi(x)`$ to the first of $`\pi(y)`$. Add internal edges of each expansion. Merge the sets of documents supporting identical edges. The number of distinct incoming edges still supported after exclusion gives the new continuation count. For a multi-token source, align blocks as in §2.1 before processing internal and cross-block edges.

### 3.3 Serial cache adjoint

Differentiate the single-row update $`x_{\mathrm{out}}=R_y+\gamma x`$:

$$
\mathrm d x_{\mathrm{out}}=\mathrm d R_y+x\thinspace\mathrm d\gamma+\gamma\thinspace\mathrm d x.
$$

Fix the gate table, the bin of the reference mass $`b_{\mathrm{ref}}`$, and the prefix statistics. The cache frequency tier retains a fraction $`\pi_0`$ of the base model probability $`p_{\mathrm{glob}}`$. The suffix steps jointly retain $`K_{\mathrm{suf}}=\prod_{t=1}^m\pi_t`$ (empty product 1). Multiplying the log-likelihood derivative in [Algorithm §6.3](algorithm_en.md#63-joint-calibration-of-cache-gates) by $`-1/\ln 2`$ gives the change in bits away from clipping:

$$
\mathrm d \ell = -\frac{K_{\mathrm{suf}} \pi_0}{P \ln 2} \thinspace \mathrm d p_{\mathrm{glob}}.
$$

Propagating back to the unigram input adds a factor of $`b`$. With caching off or an empty prefix, set $`K_{\mathrm{suf}}\pi_0=1`$. Section 5 covers changes in bins and prefix statistics.

**Two shares of a row.** Suppose the row returns $`a+gx`$ and the longer contexts and cache jointly retain a fraction $`\lambda`$ of that output. The direct and backoff shares of the final probability are $`r_a=\lambda a/P`$ and $`r_g=\lambda gx/P`$. Multiplying just those terms by $`1+u_a`$ and $`1+u_g`$, respectively, changes the final probability by exactly the fraction $`u_a r_a+u_g r_g`$. `AdjointWriter` pools the first and second moments of both shares and their cross product by row for reuse across rules (§4.4).

## 4. Local replay and global estimation

### 4.1 Unigram count formula

Start with the case that counts solve completely. At `order=1, cache=False`, a token has the same probability everywhere in a document for a given training fold and vocabulary. Let $`\nu_x`$ be the multiplicity of token $`x`$ in the destination minus its multiplicity in the source. Then $`\sum_x\nu_x=s=q-p`$. A document of length $`n`$ with counts $`q_x`$ and $`m`$ non-overlapping matches now has length $`n+sm`$ and counts $`q'_x=q_x+m\nu_x`$.

Now consider the training fold used to predict that document. Its original counts are $`n_x`$ and its token count is $`N`$. Excluding the current document’s $`m`$ matches leaves $`f=m_r-m`$ matches in the fold. Let $`V,V'`$ be the vocabulary sizes before and after editing and set $`\varepsilon=10^{-4}`$. The smoothed numerators and denominators are

$$
\begin{aligned}
u_x &= n_x+\varepsilon, &Z &= N+\varepsilon V, \\
u_x' &= n_x+f\nu_x+\varepsilon, &Z' &= N+sf+\varepsilon V'.
\end{aligned}
$$

Expand $`-\log_2(u_x/Z)`$ and sum by token frequency to get the document's bit delta, taking the original counts of new IDs to be zero:

$$
\Delta L_{\mathrm{doc}}=(n+sm)\log_2 Z'-n\log_2 Z
-\sum_x\left(q_x'\log_2 u_x'-q_x\log_2 u_x\right).
$$

The denominator term depends on lengths and vocabulary sizes. Only tokens with $`\nu_x\ne0`$ contribute to the numerator term. Moving a boundary can therefore change unigram cost even at fixed length. Permuting the same tokens leaves all $`\nu_x`$ equal to zero, so uncached unigram cost stays the same.

If the current document contains all matches, its training fold has none. Count only the non-overlapping matches selected from left to right. For example, `[0, 0]` occurs twice in `[0, 0, 0]`, but only one replacement fits.

**Empty folds and the probability floor.** With an empty training fold, the base distribution is uniform at every order. With caching off, the document delta is $`(n+sm)\log_2 V'-n\log_2 V`$, or $`sm\log_2 V`$ at fixed vocabulary size. With caching on, the observed document prefix can still affect predictions. In general, the uncached unigram probability is at least $`\varepsilon/(N+\varepsilon V)`$, well above $`10^{-300}`$ for supported corpus and vocabulary sizes. Per-token clipping thus leaves the count formula valid for both `exact` settings.

### 4.2 Left side: local replay of a matched block

At orders two and above, token order also matters. Let $`u\to v`$ match at position $`e`$ with original history $`h`$. Starting from the original state there, predict the destination in sequence and subtract the original block cost. Indices start at zero, so $`v_{\lt j}`$ denotes the first $`j`$ destination tokens. The tilde marks a prediction reconstructed approximately from the original state and the rule:

$$
\widehat\Delta_{\mathrm{left}}(e)=\sum_{j=0}^{q-1}\ell\bigl(\widetilde P(v_j\mid h\cdot v_{\lt j})\bigr)-\sum_{j=0}^{p-1}\ell\bigl(P(u_j\mid h\cdot u_{\lt j})\bigr).
$$

**Raw frequency rows at finite order.** When an ordinary split reaches depth $`d_{\max}`$, `raw_after` searches the original index for strings that can produce the edited context. A context may start or end inside an expansion. A partial start requires distinguishing offsets; a partial end fixes the next token directly. At a block boundary the successors come from the original frequency row. Sum the frequencies of each successor in the training fold before choosing its discount bin.

For example, consider `w → a b` with a one-token top context. A `b` can come from an original `b` or the end of an expanded `w`. In either case an original successor `w` becomes `a`. Each expansion also gives context `a` one more successor `b`.

**General replacements.** A contraction may expose earlier history. At finite order `GenEdits` collects disappearing and newly formed fragments near matches as negative and positive events. `gen_local_score` looks them up by the edited suffix, excluding events from the current document. The top layer uses frequency changes. For a small edit footprint, lower layers can also check support predecessor by predecessor. In one training fold let $`c_x=c(xhy)`$ be the original count and $`\delta_x`$ its net change. The two changes are

$$
\Delta c(hy)=\sum_x\delta_x,\qquad
\Delta c^\ast(hy)=\sum_x\bigl(\mathbf1[c_x+\delta_x\gt0]-\mathbf1[c_x\gt0]\bigr).
$$

Here $`x`$ includes the document-start marker. If $`c_x=3`$ and $`\delta_x=-2`$, the raw count falls by two while the predecessor still contributes one vote. Combine all changes for a predecessor before deciding whether its vote survives.

**Estimating the continuation chain.** At unbounded order and for finite-order rules with large edit footprints, `gen_score_match` predicts the destination at the match start. `GenDoc` accumulates the original cost as the scan advances. The first token at a document start uses the empirical distribution in §4.1. Matches are selected exactly from left to right without overlap. Two points matter when estimating continuation statistics for a training fold:

- **Fold match count.** For a source that can overlap itself, let $`O`$ and $`m_r`$ be its raw and non-overlapping counts in the corpus, and $`o`$ its raw count in the fold. The fold has no matches if $`o=0`$. For $`o\gt0`$, `gen_fold` estimates the count as $`\max(1,\mathrm{round}(o m_r/O))`$. In four all-zero documents of lengths `3, 2, 2, 2`, the source `[0, 0]` has $`O=5,m_r=4`$. Excluding the first document gives $`o=3`$. The estimate is 2; the true count is 3. The finite-order event table also records actual match positions and can subtract the exact non-overlapping count for the excluded document.
- **Continuation total.** Let $`T_d`$ count distinct bigrams, including document-start edges, in the fold used to predict document $`d`$. Except for the self-containing expansions below, a fold with matches uses the corpus-wide estimate `dT_est` to update the total to $`\max(1,T_d+\texttt{dT\_est})`$. With no matches, retain $`T_d`$ and use a uniform unigram base if $`T_d=0`$. Global aggregation in §4.4 separately tallies the observed boundary changes.

**Internal support.** Let $`a,b`$ be the multiplicities of a bigram $`(x,y)`$ inside the source and destination, and $`C`$ its original corpus frequency. Internal changes alone give $`C+m_r(b-a)`$. A rise from zero adds one to the continuation total; a fall to zero subtracts one. Boundary changes can also affect the same bigram.

When estimating transfers at the left boundary, first exclude predecessors that lose all support as internal transitions disappear. In a fold with matches, a destination token may be unseen or estimated to occur only in matched blocks. Count its distinct internal predecessors in the destination. If it is also the initial destination token, add the source predecessors. For example, rewriting two copies of `[0, 1]` with `[0, 1] → [2, 2, 2, 2]` leaves only `(SEP, 2)` and `(2, 2)`, so the continuation total is 2.

**Self-containing expansion of a single token.** Suppose the destination $`v`$ contains the source token $`w`$ and has length at least two. Let $`F(x)`$ and $`L(x)`$ denote the first and last tokens of the edited block for $`x`$. Both equal $`x`$ when $`x\ne w`$, including for a document separator. Let $`E`$ be the bigram support in the training fold, where only the left token may be a separator. When the fold contains a match, the edited support is

$$
E'=\bigl\lbrace (L(x),F(y)):(x,y)\in E\bigr\rbrace
\cup\bigl\lbrace (v_{j-1},v_j):1\le j\lt q\bigr\rbrace.
$$

The continuation total is $`|E'|`$, and the continuation count for $`y`$ is the number of edges ending in $`y`$. For example, after `a → b a`, every `a` follows `b`, so $`c^{\ast\prime}(a)=1`$. In each training fold, `gen_fold` removes duplicate votes from common predecessors, common successors and internal pairs. The matched block uses this continuation unigram. Section 4.4 specifies which tokens to its right receive local updates. Longer contexts still use approximate local replay.

**Ordinary splits.** Set $`p=1,u_0=w,q=k,v_j=a_j`$, increasing the length by $`s=k-1`$. `split_dc0` computes the change in the corpus continuation total from bigram support. Local replay applies this increment to a training fold if it contains $`w`$ and the resulting total is positive. Otherwise it retains the original fold total. Suppose a split replaces $`w`$ by repeated copies of $`a`$ in a fold that contains $`w`$ but no $`a`$. Each copy then uses the same continuation count, $`c^\ast(w)+1-\mathbf{1}[(w,w)\in E]`$. The extra vote comes from the internal edge $`(a,a)`$. An existing $`(w,w)`$ maps to that same edge and must be counted only once.

For each left context, `del_score_split` extends the destination prefix one token at a time. Layers whose contexts lie entirely inside the block depend only on the rule and training fold. For repeated matches in a document, `SplitMemo` can reuse these layers while preserving composition from longest to shortest context. The prefix cache depends on position and is updated separately (§5).

**Transferring one edge.** In a continuation row each distinct predecessor votes once per successor. Suppose $`r`$ predecessors already vote for $`a_j`$, the split brings in $`z`$, and the sets overlap in $`d`$ types. Their union has size $`r'=r+z-d`$. The table isolates this transfer. Zero counts occupy no discount bin. If the new row total $`Z'\gt0`$, select the new discounts with `rbin`; an empty row simply backs off.

| Step | Row operation | Change in row total | Changes to count bins |
| :--- | :--- | :---: | :--- |
| $`j = 0`$ | Redirect the $`w`$ edge to $`a_0`$ | $`-d`$ | Subtract one each from the bins for $`r,z`$ and add one to the bin for $`r'`$ |
| $`j \ge 1`$ | Add an internal transition to $`a_j`$ | $`+z-d`$ | Subtract one from the bin for $`r`$ and add one to the bin for $`r'`$ |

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

For any $`p\to q`$ rule, let the match start at original position $`e`$, the prediction position be $`i=e+p+t`$, and the intervening $`t`$ tokens be $`R_t`$. The standard right window has $`0\le t\lt H`$, with $`H=6`$ without caching and $`H=8`$ with caching. Replay stops by the next match of the same rule or the document end, and can stop earlier if the relevant paths die out. The window limits the **number of positions**. Each position can still use a long context. Section 5.4 covers additional cache corrections outside this window.

**Depth alignment for general replacements.** `gen_score_right` keeps contexts at depths 1 through $`t`$ and updates the depth-zero continuation unigram as in §4.4. It aligns the original row for $`u R_t`$ at depth $`t+p`$ with the row for $`v R_t`$ at depth $`t+q`$, carrying over source continuation counts into the merge. If the destination is a proper prefix of the source, the fold has matches, and a token $`x`$ precedes the block, it also merges $`xu R_t`$ with $`xv R_t`$ at depth $`t+q+1`$. For example, after `a b → a`, other occurrences of `x a c` can still contribute successor `c` to the `x a` row. Deeper contexts shift from depth $`l`$ to $`l+q-p`$.

**Proper-suffix bridges.** The base model replays proper destination suffixes of lengths $`1\le j\le\min(q-1,32)`$. Each suffix has a fixed predecessor inside the block, so the incoming row contributes just one vote per surviving successor. Shared suffixes usually retain the original row. Contraction to a proper prefix also requires handling internal repeats. If both rows have more than 16 in-vocabulary successors in the corpus, the engine handles selected successors, including the predicted token, individually and estimates the remaining overlap.

**Shared prefixes.** Let $`L`$ be the common prefix length. At position $`j\lt L`$, the original row already accounts for both the context and the successor. At $`j=L\lt\min(p,q)`$, the same prefix now predicts $`v_j`$. The engine removes the count for $`u_j`$, estimates how many votes survive, and credits the incoming votes to $`v_j`$.

**Contraction to a proper prefix.** If $`L=q\lt p`$, a right-side context may already occur inside the source. Consider `a b c → a`:

- At $`t=0`$, the `a` row loses votes for `b` contributed by `a b c`. Each predecessor votes once, so a vote survives if another `a b` retains that predecessor.
- At $`t=1`$, reading `b` on the right gives the context `a b`, so the vote to check is for `c`. Reading `d` gives `a d`, whose original row does not contain this internal transition.

`merge_gen_prefix` checks alignments of the same context against the original and edited blocks. Let $`H_j`$ consist of the last $`j`$ destination tokens followed by $`R_t`$. In an alignment against the original block, if the first $`r`$ tokens of $`R_t`$ fall inside the block and the rest outside, the successors come from the row for $`u R_t[r:]`$. Subtract lost matches and add those formed by the edit.

For example, after `a a b → a a` and one `a` on the right, take $`j=1`$ so $`H_j`$ is `a a`. It occurs both at the start of the edited block and across its boundary. The first occurrence is followed by the first token on the right; the second draws its successors from the row after that token.

For each successor, a fixed predecessor contributes just one vote. Remove it only if its last supporting occurrence disappears and no incoming occurrence restores it. At the block start the predecessor can vary. Exclude the fixed predecessors already counted before estimating the intersection of the remaining sets. For large rows, combine the unenumerated part by count category.

**Depth alignment for ordinary splits.** With $`p=1,q=k`$, shift the contexts containing the source and insert the bridge layers in between. For two- and three-piece splits at $`t=0`$, `try_t0_merge` can merge the source and full destination rows at depth $`k`$ if this is a continuation layer and both sets of statistics are available. It corrects the discount categories using the full-corpus intersection.

| Depth | Local computation |
| :--- | :--- |
| Lower segment $`0,\ldots,t`$ | These contexts exclude the source. Reuse the probability in `StepOutT::tail[t]` and, when caching, the reference backoff mass `b_ref`. |
| Bridge $`t+j`$, $`1\le j\le s`$ | Add the successor support row $`B`$ of $`wR_t`$ to the original row $`A`$ for $`a_{k-j}\cdots a_{k-1}R_t`$. The incoming row contributes one vote per surviving successor and updates this layer's `b_ref` factor. |
| Upper segment $`l+s`$, $`l\ge t+1`$ | Contexts containing $`w`$ gain $`s`$ tokens. Reuse the original row statistics and `b_ref` with discounts indexed by the shifted order $`l+s+1`$. |

At finite order, keep only continuation layers whose **shifted depth is less than $`d_{\max}`$**. At depth $`d_{\max}`$ read out the edited raw frequency row. For example, at order six, `w → a b` lengthens `u v w r` at depth four to `u v a b r` at depth five. The old continuation votes cannot serve as the new top counts. Even when depth five lies inside a compressed index interval, its raw counts and loss contribution must be handled separately.

**Discounts for merged rows.** A bridge approximates the edited row by $`A+B`$. Given these two rows, select a discount function $`D`$ by the **combined row total** and the order, taking $`D(0)=0`$. Use that same function to compute $`S(X)=\sum_y D(X_y)`$ for every row $`X`$. A shared successor contributes two discounts before the merge and one afterward, so

$$
\begin{aligned}
S(A+B)&=S(A)+S(B) \\
&\quad+\sum_{y:A_y B_y\gt0}\bigl[D(A_y+B_y)-D(A_y)-D(B_y)\bigr].
\end{aligned}
$$

For example let both rows be `{x: 1, y: 1}`, discounting every positive count by $`1/2`$. Both merged counts are two, so direct mass sums to $`3/4`$. Correcting for both shared tokens gives $`S=1`$ and backoff mass $`1/4`$, completing the distribution. Correcting only for the target `x` gives $`S=3/2`$ and backoff mass $`3/8`$, bringing the total to $`9/8`$.

**Updating count bins.** For binary $`B`$, set $`g=\sum_y B_y`$. As in §3.1, $`b_0,b_1,b_2`$ are the three bin sizes in row $`A`$. Let $`m_1,m_2,m_3`$ count the successors in these respective bins shared with $`B`$, matching `m1,m2,m3` in `BridgeDelta`. Given exact intersections, `Row::apply_bridge` implements

$$
\begin{aligned}
Z' &= Z+g, \\
b_0' &= b_0+g-2m_1-m_2-m_3, \\
b_1' &= b_1+m_1-m_2, \\
b_2' &= b_2+m_2.
\end{aligned}
$$

The first bin gains $`g-m_1-m_2-m_3`$ new successors and loses $`m_1`$ singletons promoted to count two. Three intersection counts and $`g`$ thus suffice to update the bins and discount sum. The code also clamps bin sizes to nonnegative values when using estimated intersections.

**Reusing intersections under document exclusion.** Denote the intersection triple by $`J(A,B)`$, and the rows after document exclusion by $`A',B'`$. First adjust $`B`$, then $`A`$:

$$
J(A', B') = J(A, B) + \bigl[J(A, B') - J(A, B)\bigr] + \bigl[J(A', B') - J(A, B')\bigr].
$$

The first difference involves only successors lost from $`B`$. The second looks up changed edges of $`A`$ against the already adjusted $`B'`$. This handles changes on both sides of the same successor. `BridgeBank` shares some full-corpus intersections across workers. `BridgeMemo` reuses results within a worker and checks the document ID when looking up a fold-specific intersection.

### 4.4 Global estimates outside the local window

Global count changes can affect even a document with no matches (§1.3). Conversely, a row reused inside a window can still need a global correction. The engine tracks coverage **by effect**. It first pools position sensitivities by row and edge on the original corpus. For each rule it then computes count changes and subtracts the effects already handled locally. Known positions allow explicit subtraction; aggregates alone may require estimating the fraction covered.

**Recovering row inputs.** `CaptureBuf` records the suffix chain from longest to shortest context. Starting at the continuation unigram, `AdjointWriter::replay` traverses these records in reverse, applying $`x_{\mathrm{out}}=a+gx_{\mathrm{in}}`$ to recover the inputs and compute the two shares in §3.3. Sparse mode pools sensitivities only for relevant rows and edges, retaining the intermediate transformations needed to recover their inputs.

**Count changes for general replacements.** Apply the support-change identity from §4.2 to each sequence $`\sigma`$ that can affect a global row. Aggregate removals and additions for the same predecessor before testing for a zero crossing.

Bigrams determine the continuation unigram. Trigrams and four-token sequences determine continuation rows at depths 1 and 2. For internal transitions, traverse the source and destination once each and weight by the total non-overlapping matches. For cross-boundary transitions, retain up to three adjacent units on each side. Neighboring matches supply source tokens before editing and destination tokens afterward.

When two matches touch, only the earlier block records transitions across the boundary ending at the first token of the next block. With $`G`$ distinct boundary groups, each rule generates $`O(G+p+q)`$ records before sorting and aggregation.

**Sharing statistics for one source.** The rules `a b → c` and `a b → d e` have identical match positions, original boundaries, and per-document match counts. Within each source, `GenIndex` groups rules by two flags: whether a rule is a self-containing single-token expansion and whether it recounts all local continuation votes (`full_local`). The latter applies only at finite orders. Let $`L`$ be the longest original document length and $`R=\max(8,\min(n-1,L))`$. The engine enables `full_local` when $`m_r(p+q+4R+2)\le 2^{13}`$. Different target lengths can therefore put rules with the same source in different groups. Each group records `GenLeftHit` boundaries once and pools coverage statistics by token. Each rule then rewrites those boundaries, selects the relevant coverage terms, and computes its own delta.

Within a computation block, `GenIndex` counts non-overlapping matches once per self-overlapping source before forming the coverage groups. Both finite-order event preparation and streaming scoring match group leaders through `GenIndex::for_matches`. Both branches store the targets of each group contiguously in a document, so `doc_group_start` records only the first slot. Ordinary splits can append a group directly when the source token is known to occur only once in that document.

**Numerator and denominator of the continuation unigram.** At a noninitial position $`i`$ in document $`d`$, let $`y`$ be the target and $`T_d\gt0`$ the fold continuation total. With $`\beta_i`$ from §3.2, define

$$
\alpha_i=\frac{\beta_i(1-\varepsilon)}{P_i T_d},\qquad
\rho_i=\alpha_i c_d^\ast(y).
$$

Here $`\rho_i`$ measures only the contribution from the continuation count. The unigram share in §3.2 also includes uniform smoothing. A denominator change affects all tokens; a numerator change affects only positions predicting the corresponding token. Accordingly, `GenDoc::cover` tracks two kinds of coverage:

- **Denominator:** cover matched blocks. Also cover replayed positions to the right when `full_local` is set, the rule is a self-containing single-token expansion, or `dT_est` is nonzero.
- **Numerator:** cover matched blocks and right-side positions where replay updates the target continuation count. With `full_local`, `local_right_count` selects every replayed position on the right. Otherwise, for a regular replacement it selects a token only at $`t=0`$ when the last token changes and $`y`$ occurs on neither side. Self-containing expansions cover tokens on either side. If the last token changes and the original source and new last token share a successor in the corpus, they cover other tokens in the right window too. For a single-token source, skip its global numerator term because replay covers every original occurrence.

Handle the first and second moments separately. For $`j=1,2`$, let $`M_d`$ sum the relevant $`\rho_i^j`$ in a document and $`A_d`$ sum the locally covered part. Start with $`M_d-A_d`$. Under LOO, the document's $`m_d`$ matches are absent from its training fold. For the denominator and for numerators of tokens in a multi-token source, retain $`(1-m_d/m_r)(M_d-A_d)`$ instead. This allocation is approximate: removing half the matches need not remove half the distinct predecessors.

Why scale the terms separately? Let $`T`$ be the corpus continuation total and $`c=c^\ast(y)`$. For $`T,T+\Delta T\gt0`$ we have

$$
\frac{c+\Delta c}{T+\Delta T}-\frac{c}{T}
=\frac{c}{T}\frac{-\Delta T}{T+\Delta T}+\frac{\Delta c}{T+\Delta T}.
$$

The terms on the right capture the denominator and numerator effects, respectively. Aggregation approximates fold changes using corpus-wide changes:

- Denominator: `settle_denominators` uses the harmonic mean $`T_{\mathrm{eff}}`$ of fold totals weighted by $`\rho_i`$, scaling the shares by $`-\Delta T/\max(1,T_{\mathrm{eff}}+\Delta T)`$.
- Numerator: set $`\delta=T\Delta c/\max(1,T+\Delta T)`$. Normally the scale for positive counts is $`\delta/c`$. If $`\delta\lt0`$ and $`c+\delta\le1/2`$, the general branch uses an effective number of positions for tokens with positive shares. It estimates a finite difference down to the smoothing probability, factoring out vocabulary growth already charged.

**Counts rising from zero.** If $`c_d^\ast(y)=0`$, then $`\rho_i=0`$, yet a new predecessor can still raise the probability substantially (§3.2). `BaseZeroAcc` separately accumulates the number of such positions and the sum of $`\alpha_i`$, grouping by whether $`\alpha_i\lt1`$ when caching. General replacements first subtract zero-count records already covered for that numerator. If the destination contains $`y`$ and $`\delta\gt0`$, estimate the loss change for a group of $`n`$ positions with mean $`\bar\alpha`$ as $`-n\log_2(1+\bar\alpha\delta)`$. Skip this term if all matches and zero-count records come from one document: excluding it leaves no new predecessor.

**Excluding local coverage by position.** For two-occurrence and leaf edges with known positions, `in_local_gen` tests coverage for general replacements. It uses the matched block and the full horizon $`H`$ even when replay stops early. Position $`i`$ falls in this range exactly when an accepted match in the same document starts in $`[i-p-H+1,i]`$.

A start skipped because of overlap is at most $`p-1`$ positions after the match that blocked it. If the last raw start in the interval is at least $`p-1`$ positions from its left endpoint, then even if skipped, its blocking match also starts in the interval. Otherwise, repeat the left-to-right selection over just the connected run of overlapping matches.

**Empirical probability at document starts.** A document start already scored in a matched block contributes zero to global aggregation. Otherwise let $`c`$ be the count of the initial token $`x`$ in the training fold, $`N`$ the number of tokens in that fold and $`f`$ its number of non-overlapping matches. With net multiplicity $`\nu_x`$ and length change $`s=q-p`$ as in §4.1, the loss change at the start is

$$
\log_2\frac{N+sf+\varepsilon V'}{N+\varepsilon V}
-\log_2\frac{c+\nu_x f+\varepsilon}{c+\varepsilon}.
$$

`FirstWords` aggregates the first term over the lengths of nonempty documents and the second over groups of $`(x,c)`$. Both sums initially use the corpus-wide match count $`m_r`$. The first sum then depends only on the total length change $`s m_r`$ and the edited vocabulary size $`V'`$. Rules with the same two values share the sum. For each rule and matching document the algorithm removes a replayed term or substitutes the fold-specific value.

![In-vocabulary splits: pool sensitivities on the original sequence, then use four kinds of count changes to estimate the loss outside local replay.](assets/perturbation_emit_settle_en.svg)

**New IDs and the two unigram bases.** After a match, $`V'=\max(V,1+\max_j v_j)`$, including any skipped IDs. Hold counts and gates fixed to isolate the effect of vocabulary growth:

- At a document start the empirical unigram gives an exact increase of $`\log_2[(N+\varepsilon V')/(N+\varepsilon V)]`$ bits for a training fold of $`N`$ tokens. If the token count also changes, the first term above accounts for both effects together.
- At later positions the uniform component of the continuation unigram scales by $`V/V'`$. If its share of the final probability is $`\rho_{\mathrm{unif}}`$, the relative change is $`\rho_{\mathrm{unif}}(V/V'-1)`$. After removing replayed positions, `ContinuationPrior` treats $`\rho_{\mathrm{unif}}\ge1-10^{-12}`$ as purely uniform, adding $`\log_2(V'/V)`$ bits per such position. It uses the moment approximation below for the rest.

**First- and second-order approximations.** Consider a local variable $`x`$. For probability $`P_i`$ at position $`i`$, define $`r_i=(\partial P_i/\partial x)/P_i`$. In a smooth region the loss derivative is $`-r_i/\ln 2`$. The sensitivities propagated from loss to intermediate variables are called **adjoints**. Pooling $`\sum_i r_i`$ lets us estimate the first-order effect of a given $`\Delta x`$ over many positions.

To retain curvature information, let $`u_i`$ be an estimated relative change in probability, for instance $`u_i=r_i\Delta x`$. Set $`M_1=\sum_i u_i`$ and $`M_2=\sum_i u_i^2`$. For small $`u_i`$,

$$
-\sum_i\log_2(1+u_i)\approx\frac{-M_1+M_2/2}{\ln 2}.
$$

`hessian_log_loss` also uses a moment-matching approximation. For $`M_1\ne0`$ and $`M_2\gt0`$, replacing the original group by an effective count $`M_1^2/M_2`$ of equal changes $`M_2/M_1`$ preserves both sums. On the ordinary logarithmic branch, the estimate is

$$
-\frac{M_1^2}{M_2}\log_2\left(1+\frac{M_2}{M_1}\right).
$$

For six probabilities each rising by 10%, this recovers $`-6\log_2(1.1)`$. For unequal changes, two moments generally cannot determine the loss.

**Numerical branches.** `hessian_log_loss` returns zero for nonfinite moments or $`M_1=0`$. Otherwise, it uses only the linear term for $`M_2\le10^{-30}`$, the quadratic expansion for $`|M_2/M_1|\lt10^{-4}`$, and a `safe_log1p` extension for ratios below $`-0.95`$. When direct and backoff mass change in opposite directions, `split_channel_log_loss` estimates them separately and corrects for interaction when the cross moment and both first moments are large enough.

**Row updates for ordinary splits.** This branch also tracks longer contexts and newly active layers. It proceeds in two steps:

1. Collect count changes. `emit_left_1step` and `emit_left_deep` handle immediate and longer left contexts. `emit_right_dfs` explores successors. `emit_internal_B` handles transitions inside the expansion. The search has its own depth limits, including `kMaxRightDepth` of 16 for rightward traversal, distinct from the position window in §4.3.
2. Combine count changes with pooled sensitivities. `settle_base_delta` handles empirical and continuation unigrams, `settle_row_edge_and_zero_birth` handles row and edge changes including newly positive counts (summing same-target probability increments across depths and single-position unigram births before taking one logarithm), and `settle_layer_birth` handles newly active contexts.

**Document support under right extension.** Let $`D(s)`$ be the set of documents containing $`s`$. For a successor $`y`$, $`D(sy)\subseteq D(s)`$. If only one document contains $`s`$, every nonempty extension belongs to that same document. If several documents contain $`s`$, each branch needs a separate check. For example, both documents may contain `ab` while only the first contains `abc`. When the first document is held out, that branch cannot contribute to a new successor count.

**Local coverage of rows and edges.** For some rows and edges, `row_loc` and `loc_occ` record local coverage of the row and edge respectively. Given $`N\gt0`$ occurrences of which $`L`$ were handled locally, `keep_frac` scales the pooled quantity by $`\max(0,1-L/N)`$. Suppose two positions have sensitivities 1 and 3 and the first has already been handled. Proportional scaling leaves 2, whereas subtracting the first position explicitly leaves 3.

**Shrinking edges in general replacements.** Under LOO, consider edges with separate statistics and at least three occurrences in continuation rows at depth 1 or 2, representing bigrams or trigrams respectively. Here $`N`$ is the original frequency and $`L`$ counts removals before offsetting any additions. Let $`C`$ be the number of distinct predecessors in the corpus and $`C_d`$ the count after excluding document $`d`$. `ExclTable` supplies the edge frequency $`n_d`$ in that document (`occ_e`) and the number of lost predecessors $`C-C_d`$ (`d_cstar`). Thus we can count the **positions** whose training fold retains every predecessor:

$$
N_{\mathrm{full}}=\sum_d n_d\mathbf 1[C_d=C].
$$

Suppose the edge loses occurrences, its continuation count falls from $`C\ge2`$ but stays positive, and all removed occurrences belong to one document. At least one predecessor had support only in that document. Excluding it loses a vote, so all $`N_{\mathrm{full}}`$ positions lie among the $`N-L`$ uncovered positions. For a shared edge with $`0\lt N_{\mathrm{full}}\le N-L`$, assign count $`C-1`$ to the other uncovered positions. This gives

$$
\widehat c=\frac{N_{\mathrm{full}}C+(N-L-N_{\mathrm{full}})(C-1)}{N-L}=C-1+\frac{N_{\mathrm{full}}}{N-L}.
$$

For example, $`C=4,N=6,L=1,N_{\mathrm{full}}=2`$ gives 3.4. A fold can lose multiple votes, so its actual count can be lower. The formula is an upper bound on the equally weighted mean of the pre-edit fold counts at uncovered positions. It enters `effective_a` to estimate the discounted direct count. When the conditions above do not hold, the ordinary effective-count estimate applies.

This step affects only the effective count. Let $`R_1,R_2`$ be the sums of the original edge's direct shares and their squares. The first sum still scales by `keep_frac`, and the estimated second-to-first moment ratio remains $`\min(1,\max(R_2/R_1,R_1/N))`$ for $`R_1\gt0`$.

**Cross-row overlap.** Several modified rows can affect a single position. In a periodic string, for example, the same history can end in `a`, `aa`, and `aaa`. If several rows switch discount bins, the new backoff weight for a longer context changes the contribution of every shorter context. Adding independent row estimates computed at the old weights can count the same gain repeatedly.

For a set $`\mathcal R`$ of rows entering the aggregate estimate for an ordinary split, let $`r_{iv}`$ be the sum of the direct and backoff shares at position $`i`$ for row $`v`$, before the local coverage correction. Suppose the rows affect at most $`N`$ positions and at most one row has a nonzero share at each position. By Cauchy–Schwarz,

$$
\left(\sum_i\sum_{v\in\mathcal R}r_{iv}\right)^2\le N\sum_i\sum_{v\in\mathcal R}r_{iv}^2.
$$

`RowReach` reuses first and second moments to check two sets of rows. For all participating rows, $`N`$ is the original token count. For rows predicted to change discount bins, the last context token gives a tighter bound: sum the original frequencies of the source, its predecessors, the split pieces, and relevant tokens along the rightward search, capped at the corpus token count. Duplicates only loosen this bound.

With a valid bound and exact sums, a violation establishes overlap. Passing the check still allows overlap. Floating-point arithmetic adds a further consideration. When the sum of row frequencies is below $`N`$, applying Cauchy–Schwarz to all row occurrences rules out a strict violation. Otherwise the engine recounts candidates near equality with fixed gates as well, so small differences in parallel summation order need not switch the evaluation path. Sparse and dense layouts estimate the rounding margin from the same row frequency distribution.

Either overlap check triggers a full recount of that split at fixed gates. A nonfinite estimate also triggers a recount, as does an LOO estimate that relies on an extreme sensitivity for a source token found in just one document. Only affected rules are recounted. At finite order the engine also recounts individual rules when the reverse search for a split or the event table for a general replacement exceeds its work or space allowance. All recounts share the original corpus score. Recalibration can still reverse the sign through $`\Delta_{\mathrm{refit}}-\Delta_{\mathrm{fix}}`$ (§8).

**Sparse storage.** Here $`K`$ counts all rules entering the shared scan before blocking. At finite orders this is $`K_f`$ from §1.4. With at least 4,096 explicit states (`n_states`) and $`24K\lt V`$, the higher-order fast path marks the rows and edges it needs and allocates double-precision buffers for the selected rows and edges with at least three occurrences. Otherwise it uses dense storage. Each nonnegative sensitivity for a two-occurrence or leaf edge occupies 16 bits. The usual encoding is BF16. Above its largest finite value, the sign bit is set and the remaining 15 bits store the nearest integer to $`32\log_2\alpha`$. This keeps the slot size fixed even for large sensitivities at very small probabilities, with a log rounding error of at most $`1/64`$ bit in the tail.

**High-frequency slots and floating-point accumulation.** Unigram statistics accumulate in double precision. In dense mode, low-frequency rows and edges with at least three occurrences use compact single-precision structures. In-band tags redirect high-frequency slots to double-precision hot tables to reduce rounding error in long sums:

| Slot type (cold / hot) | Cold size | In-band tag and index encoding | Hot table |
| :--- | :---: | :--- | :--- |
| `RowGradF` / `RowGradD` | 28 B | Quiet-NaN tag `kHiTag = 0x7FC00001` in `R1_a`, 32-bit index in `R1_g` | `hi_row_grad` |
| `EdgeSlot12` / `EdgeSlotD` | 12 B | Quiet-NaN tag `kHiTag = 0x7FC00001` in `raw_a`, 32-bit index in `raw_r2` | `hi_n3_slot` |

Before scanning, `prepare_candidates` selects separate row and edge frequency thresholds from `{256, 1024, 4096, 16384, 65536}`, targeting capacities of `max(65536, n_states/32)` and `max(65536, E_n3/32)` respectively. Length-one context rows have priority. Each worker batches double-precision updates in `FastWriteCache`. When writing to dense storage, `FastWriteCache::write` routes tagged slots to the double-precision hot tables and writes the remaining slots in single precision.

**Rounding and branch selection.** When recovering an effective count from floating-point moments, last-bit differences in parallel sums can change the formula used next. Suppose an edge's corpus-wide continuation count falls from 4 to 3. For an original effective count $`\widehat c`$ just below 3.5, proportional scaling gives $`3\widehat c/4\approx2.625`$. At exactly 3.5, subtracting one vote gives 2.5. The resulting deltas can therefore differ by more than the rounding error in the sums. For borderline decisions, check individual rules as in [Section 8](#8-fast-estimates-versus-per-rule-refits).

## 5. Prefix-cache perturbation

LOO removes the current document from global counts, while the document-prefix cache can still use tokens already read in that document. An edit can change both the contexts and followers seen by the **suffix tier** and the prefix length, type count, and token frequencies seen by the **frequency tier**. At order one, the cache uses 11 frequency-tier gates and scores every token against its edited prefix (§5.4). At higher orders the cache uses 313 gates. In a shared scan, local replay estimates most suffix effects. Frequency changes can persist to the document end, making prefix sums useful.

### 5.1 Cache queries on the original sequence

The first token uses the empirical distribution directly. At later positions, `cache_query_only` queries the original prefix for the final probability $`P`$ and records frequency-tier retention `k_0`, cumulative suffix retention `K_eff`, and the matched path `QueryPath`. The first two enter the adjoint in §3.3. Each rule can replay the path. All candidates see the same prefix. Only after processing the position does the cache receive the observed token, provided another token follows.

At finite order only suffixes at depths $`1,\ldots,d_{\max}`$ enter the prediction. Frequencies still cover the entire observed prefix. Replay applies the cutoff to the edited depths and keeps the original match path for updates and lookups. For example, a merge that shortens a context from depth $`d_{\max}+1`$ to $`d_{\max}`$ brings that layer into the new prediction.

### 5.2 Prefix statistics within the split block

**Count completed matches separately from the current block.** The original prefix before position $`i`$ has $`i`$ tokens. Let $`c_x`$ count token $`x`$ and $`h=c_w`$ count the source $`w`$. Write $`m_x`$ for the multiplicity of $`x`$ in the destination and $`m_x^{(j)}`$ for its multiplicity among the first $`j`$ pieces. When predicting piece $`a_j`$ (zero-based), the edited prefix length, token count, and type count are

$$
Z_j' = i + s h + j,
\qquad
c_{x,j}' = c_x + (m_x - \mathbf{1}[x = w]) h + m_x^{(j)},
\qquad
U_j' = \sum_x \mathbf{1}[c_{x,j}' \gt 0].
$$

For example, take `w → a a b` with the original prefix `[w, x]`. When predicting the second `a` of the next split, the edited prefix is `[a, a, b, x, a]`. It contains five tokens of three types, including three copies of `a`. The last `a` comes from $`m_x^{(j)}`$, which counts only the pieces already read in this block.

For ordinary splits, the engine precomputes each piece's total multiplicity in the destination and its number of earlier occurrences at each position. Each match reuses these values.

**From frequencies to suffixes.** Both higher-order branches use `cache_replace_step`. It calls `cache_uni_step` with updated prefix statistics and the new $`b_{\mathrm{ref}}`$ bin, then approximates suffix replay on **the original prefix's Patricia trie**. Each nonempty intersection of a matched segment with an octave interval `[1,1], [2,2], [3,4], [5,8], …` triggers one update. Depths from 9 onward share a parameter bin but still update separately by interval.

For a cache row, let $`Z`$ be the total number of followers, $`U`$ the number of distinct followers, $`c`$ the count of target $`y`$, and $`y_{\mathrm{last}}`$ the latest follower. Skip empty rows. If $`U=1`$, set $`q_{\mathrm{loc}}=\mathbf 1[c\gt0]`$. If $`U\gt1`$, the recency gate $`\psi_{\mathrm{rec}}`$ blends the latest observation and the empirical frequency. Each step retains a fraction $`\pi_{\mathrm{suf}}`$ of its input:

$$
q_{\mathrm{loc}} = \psi_{\mathrm{rec}}\thinspace\mathbf{1}[y=y_{\mathrm{last}}]+(1-\psi_{\mathrm{rec}})\frac{c}{Z}\quad(U\gt1),
\qquad
x_{\mathrm{out}}=\pi_{\mathrm{suf}} x_{\mathrm{in}}+(1-\pi_{\mathrm{suf}})q_{\mathrm{loc}}.
$$

The depth band, $`b_{\mathrm{ref}}`$ bin, and $`(Z,U)`$ bin select $`\pi_{\mathrm{suf}}`$. For a single-token source, update depth one as needed with the block boundary mapping in §5.3. When predicting $`a_j`$, include transitions formed by the first $`j`$ pieces. These include the edge from the preceding block's last token to $`a_0`$ if that block exists and $`j\gt0`$. For ordinary splits, deeper suffixes have two cases:

- **First piece ($`j=0`$):** transfer the count of $`w`$ to $`a_0`$ ($`c'=c_{a_0}+c_w`$). Reduce the distinct successor count by one if both counts were positive. A recency hit occurs if either token occupied the latest position `ref_pos`.
- **Later pieces ($`j\ge1`$):** append the first $`j`$ pieces to the original prefix and query suffixes with `TrieCursor`. For $`d\le j`$, each of the $`h`$ earlier splits contributes one internal transition. At greater depths, use the count of successor $`w`$ at original depth $`d-j`$ as the incoming count. Compare the latest positions of the original and incoming transitions to determine the recency hit. If $`w`$ once followed the original suffix $`g`$ but was not its latest successor, then the most recent $`gw`$ already has a successor. Querying `ref_pos` for $`gw`$ and subtracting one gives the incoming position.

The prefix length and frequency formulas are count identities. Suffix replay transfers statistics on the original trie and can miss new suffixes spanning multiple edited blocks.

**Multi-token sources.** For general replacements, let $`h`$ count earlier completed matches, set $`s=q-p`$, and replace $`m_x-\mathbf{1}[x=w]`$ in the frequency formula with the net multiplicity $`\nu_x`$ from §4.1. For instance, if only some occurrences of `a` start a match of `a b`, changing the first token should transfer only the counts of the selected matches.

For this purpose `GenMatchHistory` maintains a compressed reverse trie for each group of general rules in §4.4. Querying before inserting the current match gives the count and latest position of earlier matches with each left context in this document. Every destination in the group shares the query. All depths in a `QueryPath` segment match the same historical positions. Restricting them to selected matches preserves this equality, so one record per segment suffices.

When source and destination share a prefix of length $`L`$, replay avoids injecting a second copy of the match count for $`j\lt L`$. For multi-token sources at $`1\le j\le L`$ and $`j\lt\min(p,q)`$, `GenRuleMeta::build_subseq_diff` uses a segmented Z-algorithm to precompute the difference between the occurrence counts of each internal suffix in the destination and source. Replay looks up the difference by end position and length and adjusts successor counts, support and recency.

**Coalescing consecutive depths.** Two suffixes on one compressed edge of the original trie may need different cache rows after an edit. In `0 1 2 → 0 1 3 1 3`, for example, when predicting the first `3`, each completed match adds one occurrence of the suffix `1` and none of `0 1`. `CacheReplay::push` merges consecutive depths only when the adjusted total, number of distinct successors, target count and recency indicator all agree. Each intersection of the resulting segment with an octave interval applies the gate once.

### 5.3 Replay of both chains in the right-side window

For an ordinary split in §4.3 with caching enabled, the target in the right window is at $`i=e+1+t`$, with $`0\le t\lt8`$. `cache_right_step` receives the updated base model probability $`p_{\mathrm{glob}}`$ and reference backoff mass $`b_{\mathrm{ref}}`$. Update prefix length, type count, and target count as in §5.2, run `cache_uni_step` with the new bin, and replay the suffix chain. Recount the depth-one boundary as needed and align the remaining depths as follows:

1. **Short suffixes** (up to depth $`t`$): reuse the contexts in `orig_path` and transfer the count of successor $`w`$ to $`a_0`$.
2. **Bridge layers and the full destination row** (depth $`t+j`$, $`1\le j\le k`$): pool the successor rows for $`a_{k-j}\cdots a_{k-1}R_t`$ and $`wR_t`$. Count a shared cache node once. Otherwise add counts and totals in units of **occurrences in the document**, compute `union_size` for the distinct successor count and take the recency hit from the later `ref_pos`. Transfer successor $`w`$ to $`a_0`$ here as well. If the destination path ends early, extend the source row over the remaining depths.
3. **Long suffixes**: shift original depth $`d\gt t+1`$ to $`d+s`$ and evaluate octave bands at the shifted depth range.

**General replacements.** Align the original depth $`t+p`$ with the edited depth $`t+q`$. A shared tail already contains the original followers, so avoid adding them twice. Longer original contexts shift by $`q-p`$ tokens. Cache replay follows the available match path. The 32-token proper-suffix limit in §4.3 applies only to the base model in the general branch.

Self-containing expansions of one token replay the frequency and suffix tiers jointly, as ordinary splits do. Other general rules retain the original prefix length, type count, and target frequency during suffix replay and estimate frequency changes separately in §5.4. Thus two effects at one position can be estimated separately.

**Counts at block boundaries.** For a single-token source, the depth-one cache row uses the first and last token mapping from §4.2. Every occurrence contributes to document counts; only the successor support deduplicates tokens. In a contraction to a proper prefix, remove an internal transition only when the entire suffix context matches and its successor lies inside the deleted segment. If the full destination followed by $`R_t`$ begins with the source, the edit has consumed those original matches; adding them to the incoming row would double-count them. For `a b → a` at the first prediction after the block, the current block has contributed `a → b`, but this occurrence of `a b` has no observed successor yet. The count removed from `a → b` must therefore include the current block.

**Decomposing the difference between the two chains.** At each replayed position an ordinary split jointly updates the base model input to the cache, prefix counts, and suffix rows. Replay subtracts the interval's linear term from §5.4 to count the frequency effect once. If the current token is a split piece, the next position within the window also needs its successor row checked.

What does separate estimation miss? Write $`b_{\mathrm{ref}}^{(0)},b_{\mathrm{ref}}^{(1)}`$ for the original and updated reference backoff masses and $`r_0,r_1`$ for the corresponding frequency-tier outputs. Let $`T_0,T_1`$ be the original and bridged suffix paths. The first index selects the input and the second selects the path:

$$
P_{ij}=T_j(r_i;b_{\mathrm{ref}}^{(i)}),\qquad P_{\mathrm{fr}}=T_0(r_1;b_{\mathrm{ref}}^{(0)}).
$$

$`P_{\mathrm{fr}}`$ updates the frequency-tier output but retains suffix gates from the original bin. Scoring the input and path changes separately gives $`\Delta_{\mathrm{sep}}=-\log_2(P_{\mathrm{fr}}/P_{00})-\log_2(P_{01}/P_{00})`$. Joint replay gives $`\Delta_{\mathrm{joint}}=-\log_2(P_{11}/P_{00})`$. For positive probabilities away from clipping, the difference is

$$
\Delta_{\mathrm{joint}} - \Delta_{\mathrm{sep}}
= -\log_2\frac{P_{10}}{P_{\mathrm{fr}}} -
\log_2\frac{P_{11}P_{00}}{P_{10}P_{01}}.
$$

The first term measures the effect of switching suffix gate bins on the original path. The second measures the interaction between path and input changes. It vanishes if switching paths produces the same probability ratio at both inputs, that is, $`P_{11}/P_{10}=P_{01}/P_{00}`$.

Check the two corrections with a one-layer gated example. Take $`T_j(r;b)=\pi(b) r + \bigl(1-\pi(b)\bigr) q_j`$ with gate values $`(\pi(b_{\mathrm{ref}}^{(0)}),\pi(b_{\mathrm{ref}}^{(1)}))=(7/10, 41/50)`$, local probabilities $`(q_0,q_1)=(1/2,3/4)`$, and inputs $`(r_0,r_1)=(1/4,1/3)`$. Substitution gives

| $`P_{00}`$ | $`P_{01}`$ | $`P_{10}`$ | $`P_{11}`$ | $`P_{\mathrm{fr}}`$ |
| ---: | ---: | ---: | ---: | ---: |
| $`13/40`$ | $`2/5`$ | $`109/300`$ | $`49/120`$ | $`23/60`$ |

The separate estimate is $`-0.53772`$ bits. Adding the gate correction $`0.07731`$ and the interaction $`0.13111`$ gives approximately $`-0.32931`$ bits jointly. The identity holds for the specified paths. Replay itself is a local approximation.

### 5.4 Exact unigram-layer derivatives and interval aggregation

**Prefix length and type count.** In the figure, each split `w → a b` increases the prefix length at later positions by one. The change in the type count depends on the presence of `w`, `a`, and `b` before and after replacement.

![Two source occurrences and two first occurrences of pieces: the length change rises from one to two, while the type change falls from one through zero to minus one.](assets/perturbation_prefix_settle_en.svg)

At a non-source position with a nonempty prefix, let $`Z_0`$ be its length, $`U_0`$ its type count, $`c_0`$ the target count, and $`E_0=Z_0-U_0`$ the excess count. Use the frequency tier in [Algorithm §6.1](algorithm_en.md#61-hierarchical-gated-cache-structure-324-parameters) and write the entire suffix chain as an affine map:

$$
\begin{aligned}
q_{0,\mathrm{unif}} &= \frac{\mathbf{1}[c_0 \gt 0]}{U_0},
&q_{0,\mathrm{exc}} &= \frac{\max(c_0 - 1, 0)}{E_0} \quad (Z_0 \gt U_0), \\
p_{\mathrm{uni}} &= \pi_0 p_{\mathrm{glob}} + (1 - \pi_0)\bigl[\phi_0 q_{0,\mathrm{exc}} + (1 - \phi_0) q_{0,\mathrm{unif}}\bigr],
&P &= R_{\mathrm{suf}} + K_{\mathrm{suf}} p_{\mathrm{uni}}.
\end{aligned}
$$

If $`Z_0=U_0`$, the prefix contains no repeats. Skip the excess term and use $`p_{\mathrm{uni}}=\pi_0 p_{\mathrm{glob}}+(1-\pi_0)q_{0,\mathrm{unif}}`$. `u0_bin_of(Z_0, U_0)` selects the frequency bin. Look up $`\phi_0`$ only when there is excess mass. At higher orders $`\pi_0`$ also depends on the four-way coarse bin of $`b_{\mathrm{ref}}`$.

**Full recount with the unigram cache.** At `order=1, cache=True`, $`R_{\mathrm{suf}}=0`$ and $`K_{\mathrm{suf}}=1`$. The engine takes $`p_{\mathrm{glob}}`$ from the empirical distribution in §4.1. Each edited document starts with an empty prefix, and counts update after each prediction. With `exact=False`, the original 11 unigram cache gates stay fixed. The interval sums below apply to shared scans at orders two and above.

**Exact partial derivatives within a branch.** Fix the base model input, target count, gate bins, and suffix map. Treat $`Z_0,U_0`$ as continuous variables in the formula for the active branch:

- For $`Z_0 \gt U_0`$:

$$
\frac{\partial p_{\mathrm{uni}}}{\partial Z_0} = -(1 - \pi_0)\phi_0 \frac{q_{0,\mathrm{exc}}}{E_0},
\qquad
\frac{\partial p_{\mathrm{uni}}}{\partial U_0} = (1 - \pi_0)\left(\phi_0 \frac{q_{0,\mathrm{exc}}}{E_0} - (1 - \phi_0)\frac{q_{0,\mathrm{unif}}}{U_0}\right).
$$

- For $`Z_0=U_0`$, extend the formula without an excess term smoothly and differentiate that expression: $`\partial p_{\mathrm{uni}}/\partial Z_0=0`$ and $`\partial p_{\mathrm{uni}}/\partial U_0=-(1-\pi_0)q_{0,\mathrm{unif}}/U_0`$. The first repeat switches branches, an effect to consider separately.

With fixed bins and unclipped loss, `cache_query_only` computes the bit-loss derivative $`g_i`$ with respect to length and the **negative** bit-loss derivative $`u_i`$ with respect to distinct types:

$$
g_i = \frac{\partial \ell}{\partial Z_0} = -\frac{K_{\mathrm{suf}}}{P \ln 2}\frac{\partial p_{\mathrm{uni}}}{\partial Z_0},
\qquad
u_i = -\frac{\partial \ell}{\partial U_0} = \frac{K_{\mathrm{suf}}}{P \ln 2}\frac{\partial p_{\mathrm{uni}}}{\partial U_0}.
$$

For changes $`\Delta Z_i,\Delta U_i`$, the linearized loss change is $`g_i\Delta Z_i-u_i\Delta U_i`$. For an ordinary split, let $`\mathcal A`$ contain the distinct pieces, $`\mathcal V_i`$ the original prefix types, and $`c_w(i)`$ count the source in that prefix. Then $`\Delta Z_i=s c_w(i)`$ and

$$
\Delta U_i = \mathbf{1}[c_w(i) \gt 0]\cdot\Bigl(\bigl|(\mathcal V_i \setminus \lbrace w \rbrace) \cup \mathcal A\bigr| - |\mathcal V_i|\Bigr).
$$

**Changing the order of summation.** Let $`S_v(j)=\sum_{i\lt j}v_i`$ and $`I_v(e,j)=S_v(j)-S_v(e+1)`$ for the open interval $`(e,j)`$. Between source position $`e`$ and the next source or document end $`e^+`$, the length change is always $`sh`$, with $`h`$ including the occurrence at $`e`$. The type change falls by one **after** predicting the first original occurrence of a non-source piece. Let $`J`$ collect those first occurrences within the interval. Its linear contribution is

$$
sh I_g(e,e^+)-\Delta U_{e^+} I_u(e,e^+)-\sum_{j\in J} I_u(e,j+1).
$$

The last term accounts for the contribution of each extra type until it ceases to be extra. In the diagram the second interval is $`(2,7)`$, with $`J=\lbrace3,5\rbrace`$ and a final type change of $`-1`$. The type term is $`I_u(2,7)-I_u(2,4)-I_u(2,6)=-u_3+u_6`$. The code in `close_interval` accumulates savings and reverses the sign for the public bit delta.

With prefix sums, each interval sum and each first-occurrence correction take constant work. The whole document also requires scanning, registering pieces, and walking the candidate list `split_doc.active.pool` for the current token.

**Hit correction (`cache_hit_gain_corr`) and outside-window suffix replay.** At positions 3 and 5 in the example, the inserted pieces `a` and `b` change the frequency of the predicted token, alter depth-1 successor rows when a piece appears as the previous token, and rename `w → a_0` along matching prefixes when predicting the first piece. Across all orders from two through unbounded order, the engine first replays right windows jointly as in §5.3, then checks `split_doc.active` by the previous and current tokens: when the previous token is an inserted piece, or when the current token is the initial piece with a nonempty match path, it replays the affected cache suffix rows (folding the peeled depth-$`\ge 2`$ affine map in constant time whenever deeper layers need no renaming) and subtracts the linear interval contribution. For a candidate already replayed at this position, only the first-occurrence adjustment to the distinct count remains, after prediction.

For other hits, `cache_hit_gain_corr` calls `cache_uni_step` with $`(Z_0+\Delta Z,U_0+\Delta U,c_0+\Delta c)`$. This accounts for changes to `u0_bin` and for activation of the excess-frequency term when $`Z_0=U_0`$ becomes $`Z_0\gt U_0`$. Starting from $`(R_{\mathrm{suf}},K_{\mathrm{suf}})=(0,1)`$, the original query composes the affine map over the suffix layers used for prediction. Computing $`P'_{\mathrm{pre}}=R_{\mathrm{suf}}+K_{\mathrm{suf}}p'_{\mathrm{uni}}`$ directly avoids cancellation between the old probability and the correction when a merge removes all previous occurrences of a token. Subtracting the linear term covered by the interval sum gives the correction in the public sign convention:

$$
\Delta_{\mathrm{hit,corr}}=\bigl[\ell(P'_{\mathrm{pre}})-\ell(P)\bigr]-\bigl(g_i\Delta Z-u_i\Delta U\bigr).
$$

Adding the correction to the linear term gives the exact frequency-tier loss difference with the base model input, reference bin, and original suffix map fixed. Positions using only the linear term can incur curvature error even within a bin. Crossing a `u0_bin` threshold adds a gate switch that the original derivative misses. If the base model or suffix cache changes at the same position, separate estimation can also miss interactions (§5.3).

**General replacements.** At an untouched position after $`h`$ completed matches, $`\Delta Z=(q-p)h`$ and $`\Delta c=\nu_x h`$ (§4.1). A merge can make both negative, so `cache_hit_gain_corr` accepts signed corrections. For example, if a token occurred only inside earlier merged blocks and now has count zero, its first occurrence outside a block increases $`\Delta U`$ by one after prediction.

**Self-containing expansions.** When a single source token also occurs in the destination, the right window replays the frequency and suffix tiers jointly. Existing occurrences of added tokens outside the window can also affect the score. For example, `a → a b` changes the history of successors to `b`, so a later `b x` in the original text can change the prediction of `x`. The engine looks up affected rules by the previous and current tokens, replaying a rule just once if both match. Each replay subtracts the linear contribution already included in the interval sum. Outside the window, the cache receives the original base model prediction.

### 5.5 Discrete bins and the prediction probability floor

The reference mass $`b_{\mathrm{ref}}`$ only selects a bin ([Algorithm §6.1](algorithm_en.md#61-hierarchical-gated-cache-structure-324-parameters)). Underflow to zero still selects the last bin. After the first token, the higher-order fast path treats the two derivatives separately:

- **Cache frequency tier:** `cache_query_only` computes $`(g_i,u_i)`$ only when the final probability satisfies $`10^{-300}\lt P\lt1`$.
- **Global backoff chain:** `AdjointWriter::record` requires $`P\gt10^{-300}`$. With caching, it also requires $`p_{\mathrm{glob}}\gt10^{-300}`$ and a positive weight propagated to the global model. For vocabulary size $`V\gt1`$, smoothing and positive retention factors keep the mathematical probability strictly below one. A long chain can round it to one; the global adjoint is retained in this case. For $`V=1`$ and $`P\ge1`$, skip the ordinary adjoint and handle the uniform component of vocabulary growth separately.

See [Algorithm §2.5](algorithm_en.md#25-from-token-gradients-to-a-single-projected-fixed-point-step) for attribution at tiny probabilities during calibration.

## 6. Execution order and source map

### 6.1 Update order for the prefix cache

The pseudocode follows the shared scan at orders two and above. When candidates are divided into blocks, each block scans the original corpus and results are combined in input order. Rules within a block share the original prefix and track their changes separately. Insert the observed token only after every candidate has made its prediction at that position. Inserting it earlier would reveal the answer to later candidates.

```text
Prepare the matching index, group general rules by source and allocate sensitivity buffers
For finite-order general rules, collect matches and index changes by original and edited suffix
For each document:
    Build ExclTable; for general rules, count positions retaining all predecessors
    Reset the prefix cache, match histories and candidate windows
    For each original position i:
        Compute the global probability and backoff mass; record b_ref and the suffix chain as needed
        If caching and i > 0, query the prefix for P, retention factors and frequency derivatives
        Record the initial token or accumulate sensitivities along the backoff chain
        For ordinary splits: replay active right windows and mark candidates scored jointly here
            If caching, correct frequencies for unreplayed piece hits, then handle first occurrences
            At a source token, close the preceding interval, score the split and open a window as needed
        For general rules: score the destination at the match start and update the rule's block endpoint
            For each active rule, collect source costs inside the block or replay the right window by offset from its end
            Track numerator and denominator coverage separately
            If caching, handle frequency changes, first occurrences and suffix replay for self-containing expansions outside blocks
        If caching, update prefix sums; insert the observed token if another token follows
    Close open intervals and settle coverage and document-start corrections for matching rules
Combine worker statistics; share document-start denominator terms by length change and new vocabulary size
For each effective rule:
    Aggregate count changes and use local coverage to estimate global effects on unigrams, rows and edges
    Combine local and global terms; flag rules requiring full scoring
Recount each flagged rule and score it in full at the original gates
Return after minus before in input order
```

### 6.2 Source code index

The Python entry point in [`core.py`](../any_gram/core.py) validates and packs rules, calls the native interface, and scales bits to BPB. Batch computation starts at `Session::delta_bits` in [`_core.cpp`](../any_gram/_core.cpp). Section 1.4 lists the paths. Bracketed numbers refer to source sections.

| Computation | Source section | Main symbols |
| :--- | :--- | :--- |
| Deduplication, dispatch, and recalibration | `[5]`, `[6.9]`, `[7]` | `Batch`, `delta_bits`, `fit_joint`, `solve_joint` |
| Full recount at fixed gates | `[5]`, `[7]` | `build_index`, `em_tree_train_bits` |
| Budget and blocking for finite-order general replacements | `[6.2]`, `[7]` | `EditBudget`, `Session::delta_bits` |
| Finite-order top layer and local count changes | `[6.4]`, `[6.7]`, `[6.8]` | `GenEdits`, `raw_row`, `raw_after`, `gen_local_score` |
| Backoff rows, moment estimates, and FP64 hot tables | `[6.1]` | `Row`, `hessian_log_loss`, `FastWriteCache`, `RowGradD`, `EdgeSlotD` |
| Exclusion statistics and positions retaining all predecessors | `[5]`, `[6.6]`, `[6.9]` | `ExclTable`, `ExclNode`, `LooCtx::full_folds` |
| State access and intersection reuse | `[6.3]`, `[6.4]` | `FastStats`, `CandidateIndex`, `BridgeBank`, `BridgeMemo` |
| Suffix-chain records and adjoints | `[6.8]` | `StepOutT`, `StepTraceT`, `score_step_fast_loo`, `CaptureBuf`, `AdjointWriter` |
| Split blocks and right bridges | `[6.5]`, `[6.8]` | `del_bridge_ref`, `SplitMemo`, `del_score_split`, `del_score_restored`, `try_t0_merge` |
| General replacements: matched blocks and right replay | `[6.4]`, `[6.8]` | `GenIndex`, `GenDoc`, `gen_fold`, `gen_score_match`, `gen_score_right`, `merge_gen_prefix` |
| Local coverage for general replacements | `[6.4]`, `[6.6]`, `[6.8]` | `GenRuleMeta::local_right_count`, `GenWordCover`, `GenDoc::cover` |
| Candidate preparation, document scan, and worker reduction | `[6.6]`, `[6.8]`, `[6.9]` | `LooCtx`, `prepare_candidates`, `scan_corpus`, `scan_corpus_impl` |
| Cache queries, match history and replay | `[4b]` | `cache_uni_step`, `cache_query_only`, `GenMatchHistory`, `CacheReplay`, `cache_replace_step`, `cache_right_step` |
| Cache interval sums and hit correction | `[4b]`, `[6.7]`, `[6.8]`, `[6.9]` | `cache_hit_gain_corr`, `ActiveByToken`, `CacheCand::close_interval`, `scan_corpus_impl` |
| Document starts, global count changes and final costs | `[6.6]`, `[6.7]` | `FirstWords`, `accumulate_global_adjoint`, `finalize_gains` |

### 6.3 Validation cases and criteria

The following cases isolate individual calculations on small corpora. The [test documentation](../tests/README_en.md) lists the automated checks.

| Property | Case and criterion |
| :--- | :--- |
| Excluding the only document | At fixed vocabulary size and `order=1, cache=False`, verify the uniform prediction in §4.1. With caching enabled, the document prefix is still available. |
| Duplicates and partial matches | Check which pairs survive removal of one duplicate. For an external query without a whole-document match, test positive coverage at and just below the threshold in [Algorithm §5.4](algorithm_en.md#54-overlap-thresholds-for-external-documents). |
| Rows sharing multiple successors | Check the discount sum and total probability in the example of §4.3. |
| Row totals crossing a boundary | Recompute the discount bin when moving between 4 and 5, 32 and 33, or 256 and 257. |
| Source appears in its own expansion | Expand each original match once. Under the conditions in §1.4, check the general branch at unbounded order. Compare dispatch and numerical differences for single and mixed batches. |
| Adjacent sources | The first window stops before the next source. The second split now follows the last piece of the first. |
| First original occurrence of a piece | At positions 3 and 5 of §5.4 the type change updates after scoring the position. |
| Several rules share one piece | Compute $`\Delta c`$ using each rule's multiplicity and source count separately. |
| Fixed-gate reference at finite orders | Apply a rule introducing a new ID independently, fit the edited corpus with the new vocabulary size and copy all 408 gates from the original model. Vary `cache` at orders one, two and higher finite orders. Compare the change in training totals with the single-rule `exact=False` result. |
| Proper-prefix contraction | Use `a a b → a a` to check `a a` inside the block and across its boundary. Check predecessor votes separately from prefix occurrence counts. |
| Several destinations for one source | Keep the last token in one edit and change it in another. Compare individual and batched runs, checking numerator, denominator and zero-count coverage for each edit. |
| An edge survives removals from one document | Count predecessors after each exclusion. If all survive, add the edge frequency in the excluded document to $`N_{\mathrm{full}}`$. Compare effective counts across thread counts. |
| Single and batch results differ | Check dispatch first, then examine sparse versus dense storage, hot slots and rounding in parallel reductions. |

## 7. Interactions between replacement rules and pruning error

**Individual refits and joint edits.** `delta_bits(rules)` applies each rule independently to the original corpus. Joint edits need a conflict policy. For instance, `a b → x` and `b c → y` compete for the same `b` in `a b c`. The order determines whether the result is `x c` or `a y`. Even disjoint matches can affect the same row's denominator, discount bin, or set of successors. Individual deltas therefore need not add up to the joint delta, even with `exact=True`.

**Five effects in a pruning round.** Fix a set $`\mathcal W`$ of tokens to remove, with one byte-preserving, in-vocabulary split per token. Assume acyclic dependencies so recursive expansion terminates. At each stage below, refit on the indicated corpus, score it under the same leave-one-document-out settings, and subtract the original corpus cost in bits.

| Delta | Stream used for refitting | Vocabulary size |
| :---: | :--- | :---: |
| $`\Delta_B`$ | In one simultaneous pass, expand every original occurrence of a token in $`\mathcal W`$ | Original $`V`$ |
| $`\Delta_Q`$ | Expand recursively until every piece lies outside $`\mathcal W`$ | Original $`V`$ |
| $`\Delta_{\mathrm{seg}}`$ | Remove $`\mathcal W`$ from the tokenizer and re-encode the original bytes, keeping the IDs of surviving tokens | Original $`V`$ |
| $`\Delta_R`$ | Same re-encoded stream using the next round's compacted internal vocabulary | New $`V'`$ |

For example, select `abc → (ab, c)` and `ab → (a, b)` together. The input `abc ab` becomes `ab c a b` after one simultaneous expansion, then `a b c a b` after recursive expansion. If `bc` survives, retokenization can instead produce `a bc a b`. Consecutive calls to `replace()` act in call order. To reproduce the first row, mark all matches on the original sequence.

Let $`S_{\mathrm{fast}}=\sum_{w\in\mathcal W}\widehat\Delta_w`$ and $`S_{\mathrm{refit}}=\sum_{w\in\mathcal W}\Delta_{\mathrm{refit}}(w)`$. Taking successive differences along this path gives the exact decomposition:

$$
\begin{aligned}
\Delta_R-S_{\mathrm{fast}}={}&(S_{\mathrm{refit}}-S_{\mathrm{fast}})+(\Delta_B-S_{\mathrm{refit}}) \\
&+(\Delta_Q-\Delta_B)+(\Delta_{\mathrm{seg}}-\Delta_Q)+(\Delta_R-\Delta_{\mathrm{seg}}).
\end{aligned}
$$

The five terms measure **individual estimation error, interactions in the batch, nested expansion, retokenization, and vocabulary compaction**, in that order. Section 2.2 further splits the first term into estimation error at fixed gates and the effect of recalibration. Even if the first three streams have the same segmentation, vocabulary compaction changes the smoothing distribution.

These quantities all use the training corpus. To compare performance on new text, encode the same bytes of a held-out set with each tokenizer. Compare BPB using the corresponding models and identical scoring options.

## 8. Fast estimates versus per-rule refits

**Separate two errors with three sets of scores.** Hold the cache setting fixed for the same candidates. Consider an unbounded-order batch meeting the fast-path conditions in §1.4:

1. `fast`: use the default mode at unbounded order for the screening value $`\widehat\Delta`$. For an ordinary split flagged for full scoring in §4.4, this is already the fixed-gate reference.
2. `fixed`: **pass one rule per call** at finite order $`n\ge2`$ with `exact=False`, choosing $`n`$ **strictly greater than** the maximum document length in the original corpus and every edited corpus. Since the API requires $`n\le 2^{31}-1`$, this check applies when the longest document is shorter than that limit. At every prediction, the raw-count top layer at depth $`n-1`$ lies beyond the available prefix. All active nonempty context rows use continuation counts, and the cache reaches the same depths as at unbounded order ([Algorithm §1.3](algorithm_en.md#13-the-unbounded-order-limit)). This gives $`\Delta_{\mathrm{fix}}`$.
3. `refit`: use `exact=True` at unbounded order to obtain the per-rule refitted reference $`\Delta_{\mathrm{refit}}`$.

To check a finite-order batch, use the same finite order for all three sets of scores. Still call the second step once per rule. For new IDs, both references compute smoothing with the expanded vocabulary.

```python
import numpy as np
from any_gram import AnyGram

docs = [[2, 1], [2, 3], [0, 1, 3], [0, 1, 0, 1]]
rules = [([2], [0, 1]), ([3], [1, 0]), ([0, 1], [2])]
with AnyGram().fit(docs) as lm:
    for cache in (False, True):
        opts = dict(cache=cache)
        fast = lm.delta_bits(rules, order='inf', **opts)
        fixed = np.array([lm.delta_bits([r], order=2**31-1, **opts)[0] for r in rules])
        refit = lm.delta_bits(rules, order='inf', exact=True, **opts)
        print(cache, 'merge:', fast[-1], fixed[-1], refit[-1])
        print('fixed - fast:', fixed - fast, 'refit - fixed:', refit - fixed)
        print('false selections:', np.count_nonzero((fast < 0) & (refit >= 0)))
        print('misses:', np.count_nonzero((fast >= 0) & (refit < 0)))
```

**Reading the results.** The last rule merges `[0, 1] → [2]`. With caching off, `fast`, `fixed`, and `refit` give about `+6.727`, `−2.000`, and `−2.018` bits, respectively. The sign flips with `fixed - fast`. The additional `refit - fixed` is only about `−0.017` bits using unrounded values. Screening would discard a merge that saves bits. Most of this miss comes from the approximation at fixed gates.

**False selections and misses.** Select a rule when $`\Delta\lt0`$. A negative estimate with a nonnegative refit is a **false selection**. A nonnegative estimate with a negative refit is a **miss**. Verifying all negative estimates can remove false selections. To estimate misses, also sample rejected rules. When frequencies vary widely, stratify by source frequency and evaluate each sampled rule on the full corpus.

**Normalizing by match count.** Let $`\Delta_r`$ denote the chosen reference. For $`K\gt0`$ distinct effective rules, divide each absolute error by its non-overlapping match count $`m_r\gt0`$ and average equally across rules:

$$
\mathrm{MAE}=\frac{1}{K}\sum_{r=1}^{K}\frac{|\widehat\Delta_r-\Delta_r|}{m_r}.
$$

The unit is bits per occurrence (bit/occ). Each rule carries equal weight. Pooling all occurrences first would give more weight to frequent rules. See [Benchmarks](benchmarks_en.md) for larger comparisons. In pruning, account for the interactions in [Section 7](#7-interactions-between-replacement-rules-and-pruning-error) and assess the final tokenizer by BPB on a held-out set.
