[Home](../README_en.md) · [Guide](guide_en.md) · [Algorithm](algorithm_en.md) · **Perturbation** · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](perturbation.md)

# Deletion perturbations: from forward probabilities to vocabulary updates

`score()` asks how many bits a tokenization costs. `score_delete_words()` asks how many bits we could save by splitting every occurrence of a particular token. The former evaluates the objective; the latter attributes changes in that objective to vocabulary decisions. This is the role perturbations share with backpropagation.

A split changes the sequence length, the support of count tables and even which tree nodes a prediction visits. We need a **finite difference for a discrete edit**. Some terms have closed forms, others require local replay, and a few use derivatives. When adding a forward feature, list the state it reads and writes before choosing a method for each term.

| Question | Start here |
|---|---|
| What does one split mean? Which sign favors deletion? | [1. Worked example](#1-what-one-split-means) · [2. Refitting](#2-position-aligned-refitting) |
| How do counts and backoff change? | [3. Forward state](#3-what-to-keep-from-the-forward-pass) · [4. Left](#4-left-predicting-the-pieces) · [5. Right](#5-right-restoring-the-backoff-bridge) |
| How do changes propagate through the document cache? | [6. Cache](#6-online-document-cache) |
| How do I implement and diagnose a new feature? | [7. Extension steps](#7-implementing-a-perturbation-for-a-new-feature) · [8. Acceptance criteria](#8-from-unit-tests-to-pruning) |
| Why can a batch behave differently from a single split? | [8.1 Decomposition](#81-five-sources-of-error-in-a-pruning-round) · [8.2 Measurements](#82-a-900-mb-acceptance-run) |

## 1. What one split means

Pick a candidate $`w\to(a_0,\ldots,a_{k-1})`$, $`k\ge 2`$, and write $`s=k-1`$. Mark every $`w`$ **in the original stream** and expand all marks simultaneously, once. Even if a piece is itself $`w`$, expansion stops there. Preserve document boundaries, token IDs and vocabulary size $`V`$. Every split in a batch starts from the same original data.

The three arrays follow candidate order: `left_gain` and `right_gain` estimate gains at source and remaining positions, and `counts` gives source occurrences in the original corpus. We query the training corpus and index positions and sub-steps from zero. **Gain is old loss minus new loss**, in bits over the entire corpus. For $`B`$ original bytes,

$$
\begin{aligned}
\widehat G_w&=\widehat G_{\rm left}+\widehat G_{\rm right}, &\Delta\widehat{\mathcal L}&=-\widehat G_w,\\
\Delta T&=s\cdot\mathrm{counts}, &\Delta\widehat{\mathrm{BPB}}&=-\widehat G_w/B.
\end{aligned}
$$

A positive gain favors splitting. BPB assumes the same underlying bytes on both sides. Multiply the length change by `counts` once; gains already sum over occurrences.

**Loss convention.** For a complete prediction, `token_bits` computes $`\ell(P)=\max(0,-\log_2\max(P,10^{-300}))`$. Log ratios below assume both endpoints are in the unclipped range. When clipping occurs, use $`\ell(P)-\ell(P')`$, computing each piece's loss before summing over a split. The isolated hit term with a fixed denominator is an intermediate quantity; see §6.4.

### Worked example: why can a document without the source contribute gain?

Take `[2, 1]` and `[0, 1]` and split `2` into `[0, 1]`. Query an uncached unigram with leave-one-document-out (LOO) scoring. Set $`V=3,\varepsilon=1/2`$ for easy arithmetic, giving probability $`(c_x+1/2)/(N+3/2)`$.

- When scoring the first document, train on the second. The source probability is $`1/7`$ and the two pieces each have probability $`3/7`$, so the left gain is $`\log_2(9/7)`$. The last original `1` retains its probability.
- When scoring the second document, the training data changes from `[2, 1]` to `[0, 1, 1]`. The two probabilities go from $`(1/7,3/7)`$ to $`(1/3,5/9)`$, giving a right gain of $`\log_2(245/81)`$. All the gain here comes from count changes in the other document.

```python
import math
from any_gram import AnyGram

docs = [[2, 1], [0, 1]]
edited = [[0, 1, 1], [0, 1]]
opts = dict(order=1, loo=1.0, cache=False)
with AnyGram(eps=0.5).fit(docs, 3) as old, AnyGram(eps=0.5).fit(edited, 3) as new:
    left, right, counts = old.score_delete_words(docs, [(2, (0, 1))], **opts)
    gain = old.score(docs, **opts)[0] - new.score(edited, **opts)[0]
    assert counts[0] == 1
    assert abs(left[0] - math.log2(9 / 7)) < 1e-12
    assert abs(right[0] - math.log2(245 / 81)) < 1e-12
    assert abs(left[0] + right[0] - gain) < 1e-12
```

The total is 1.959358 bits, of which 1.596788 come from the second document. The term “right” includes statistical effects in other documents and earlier positions of the same document.

> **Pin the comparison settings.** `score_delete_words()` defaults to `loo=1.0`, while `score()` and `scores()` default to `loo=-1.0`. Omitting `loo` only from the two calls to `score()` above gives a refit gain of 0.587668 bits. Pass `order`, `loo`, `cls` and `cache` explicitly to both paths and keep `vocab_size`, `eps` and `m_prior` fixed.

## 2. Position-aligned refitting

Map each original position $`i`$ to a block of edited tokens. Set $`o_0=0`$ and $`o_{i+1}=o_i+1+s\mathbf 1[x_i=w]`$. Position $`i`$ corresponds to $`[o_i,o_{i+1})`$. For example, `[w, x, w] → [a, b, x, a, b]` has boundaries `[0, 2, 3, 5]`. Sum edited losses over each block. Reset offsets at the next document.

Let $`S`$ contain the original source positions, with the document index implicit. Compare five losses at each original position. Every edited loss is the sum over the corresponding block. The **base** comprises the empirical and continuation unigram distributions. Upper rows are the follower rows for all nonempty histories.

| Loss | Sequence and cache prefix | Base | Upper counts | Discounts |
|---|---|---|---|---|
| $`A_i`$ | Original | Original | Original | Original |
| $`H_i`$ | Edited | Original | Original | Original |
| $`I_i`$ | Edited | Edited | Original | Original |
| $`C_i`$ | Edited | Edited | Edited | Original |
| $`F_i`$ | Edited | Edited | Edited | Edited |

Estimate discounts on the corresponding full corpus, then hold them fixed across LOO folds. Exclude the document **by index** on the specified training side, removing just one copy of duplicates. Each scoring path starts with an empty cache and updates it with its own prefix. For $`H`$, remove the original document from the original counts, then score the edited document. Rematching the edited text against the old model could exclude a different document. See [Algorithm §5](algorithm_en.md#5-document-level-leave-one-out-scoring) for external queries.

Take differences along $`A\to C\to F`$ at source positions and $`A\to H\to I\to C\to F`$ elsewhere:

$$
\begin{aligned}
G_{\rm left}&=\sum_{i\in S}(A_i-C_i), &G_{\rm history}&=\sum_{i\notin S}(A_i-H_i),\\
G_{\rm counts}&=\sum_{i\notin S}(H_i-C_i), &G_{\rm discount}&=\sum_i(C_i-F_i).
\end{aligned}
$$

$$
G_{\rm refit}=\sum_i(A_i-F_i)=G_{\rm left}+G_{\rm history}+G_{\rm counts}+G_{\rm discount}.
$$

This telescopes at each position. Changing the prefix first assigns its interaction with counts to the counts term. With discounts fixed, the target for `left_gain` is $`G_{\rm left}`$ and that for `right_gain` is $`G_{\rm history}+G_{\rm counts}`$. Before adding a global count correction, subtract the effects already represented on either side.

**How do we locate count errors?** Insert $`I`$ between $`H`$ and $`C`$ by changing only the base. Split $`H_i-C_i`$ into $`(H_i-I_i)+(I_i-C_i)`$. The first difference is `base_counts`, the second `row_counts`, including gate responses to upper-row changes. `row_counts` vanishes for unigrams with or without caching and at document start for any order. Both diagnostic arrays are zero at source positions because the left side already includes all fixed-discount changes there.

![Splitting w into a b maps positions 0 and 2 to two-piece blocks on the left. Position 1 belongs to the right. All three blocks contribute to discount refitting.](assets/perturbation_blocks_en.svg)

| Path | What the fast algorithm computes |
|---|---|
| Uncached unigram | Exact on both sides for the training corpus at fixed $`V`$ |
| Cached unigram | Exact left; the right side fixes the global probability, computes the isolated hit term exactly and linearizes the effects of prefix length and distinct count |
| Higher orders | Local row edits per left sub-step; the right side restores local contexts and associated counts for the nearest source, omitting distant global count feedback |
| Cached higher orders | Joint global and document bridge replay plus separate full-prefix estimates for hits, length and distinct count |

The [dictionary reference](../tests/test_any_gram.py) `reference_deletion` enumerates the five paths. Write $`G_{\rm fix}=\sum_i(A_i-C_i)`$ for fixed-discount gain and $`G_{\rm local}`$ for an explicit evaluation of the local formulas. Report the three differences separately to expose cancellation:

$$
\begin{aligned}
G_{\rm refit}-\widehat G_w
&=\underbrace{G_{\rm refit}-G_{\rm fix}} _ {\rm discount}
+\underbrace{G_{\rm fix}-G_{\rm local}} _ {\rm approximation}
+\underbrace{G_{\rm local}-\widehat G_w} _ {\rm implementation}.
\end{aligned}
$$

The first term is due to re-estimating discounts, the second to local approximation, and the third to differences between native code and the local formulas. The same decomposition applies separately to source and non-source positions.

## 3. What to keep from the forward pass

For a whole follower row, let $`r_y`$ be its counts, $`T=\sum_y r_y`$ its total and $`S_D=\sum_y D(r_y)`$ its discount sum, with $`D(0)=0`$. One MKN layer transforms the lower probability $`p`$ and the mass $`b`$ reaching the base as follows:

$$
R_y=\frac{r_y-D(r_y)}{T},\qquad \gamma=\frac{S_D}{T},\qquad
(p,b)\longmapsto(R_y+\gamma p,\thinspace\gamma b).
$$

An empty row uses $`R_y=0,\gamma=1`$. All targets in a fixed row share the denominator and backoff mass. With $`0\le D(r)\le r`$, we have $`R_y\ge0`$, $`0\le\gamma\le1`$ and $`\sum_y R_y+\gamma=1`$. Hold the row and discounts fixed when summing over targets.

Start with $`b=1`$. Use empirical unigram probabilities for order one or the first token in a document. Else start at the continuation base and consider available depths $`1\le m\le\min(i,n-1)`$. Only depth $`m=n-1`$ at finite order uses raw counts. Other layers use continuation counts $`c^\ast`$, including the longest match when history falls short of the top. The document boundary can contribute a predecessor type, but the separator is excluded from follower sums. See [Algorithm §§1–2](algorithm_en.md#1-from-language-models-to-mkn).

`CountRow{total, count, discount_sum}` holds $`(T,r_y,S_D)`$ for edits before normalization. Its `layer` method returns `Affine{direct, keep}`, i.e. $`(R_y,\gamma)`$. When the normalized backoff weight is available, `MknRow{total, gamma, D}` evaluates the same transform directly with `layer(count)`. Calling `append` from longest to shortest history combines the upper segment $`(u,v)`$ with the next layer to give $`(u+vR_y,v\gamma)`$. Finally `apply` supplies the base and returns a `Prediction`. Preserve the grouping of floating-point products (§6.1).

Write a segment of the backoff chain as $`P=u+vp`$, where $`v`$ is the product of its backoff weights. The following identity separates changes above and below the cut:

$$
P'-P=(u'-u)+(v'-v)p+v'(p'-p).
$$

For a fixed upper segment, $`v`$ transmits a lower-level change to the output. When gates also change, $`v^{\prime}`$ in the last term includes the interaction. Both `score_step` and `del_score_step` return `Prediction{p, backoff}`: the global probability and backoff mass. The caller applies the document cache, if enabled, before computing loss with `token_bits`. The final bit cost alone cannot recover both dependencies.

**Forward trace contract.** `StepTrace` lasts for one prediction. `finish` folds the original layers from shortest to longest, storing both probability and backoff mass for depths $`0\ldots t`$ in `StepOut::tail[t]`. The two-piece shortcut also composes the shifted `Up1Slot::upper` from longest to shortest. All candidates share the current `StepOut` and must consume it before the next prediction. Given the combined upper segment and bridge $`(u,v)`$, `restore` returns $`(u+vp_t,vb_t)`$. `check_step_trace` verifies both values at each cut.

### 3.1 How large is a change to the base alone?

This section and the next give diagnostic formulas. To check $`H\to I`$ in §2, use the **edited stream** and hold the nonempty history rows, document cache and gates fixed. Change only the target's base probability from $`q`$ to $`q'`$. The upper layers are nonnegative affine maps, so their composition gives $`P=u+\beta q`$. Without caching $`\beta=b`$; with caching also multiply by `keep` for each document layer, including the frequency layer. For $`q,q',P\gt0`$ with neither endpoint clipped, set $`\rho=\beta q/P`$ and $`z=q'/q`$. Then

$$
\rho\log_2 z\le\log_2\big(1+\rho(z-1)\big)\le\frac{\rho(z-1)}{\ln 2}.
$$

The middle term is the exact gain for this target. The lower bound follows from concavity of the logarithm, the upper from $`\ln(1+x)\le x`$. The base supplies a fraction $`\rho\in[0,1]`$ of the prediction, equal to $`\partial\ln P/\partial\ln q`$. When a token absent in a fold gains its first predecessor, $`z`$ can be large. Use `log1p` for small changes when the ratio is representable. If it overflows, either endpoint clips or $`1+\rho(z-1)`$ is near zero, evaluate the two endpoint losses separately and subtract. If the upper path also changes, fix one path first and allocate interactions using the identity in §3 or replay the layers.

For example, in `test_base_and_gate_response`, the held-out document is `[2,2,1,4,2,3,1]` and the split is `0 → 4 1`. When predicting `4`, the edited training fold supplies its first predecessor. Here $`\rho=1`$ and $`z=7500.25`$. The exact gain is 12.873 bits; the tangent on the right gives 10,819.13 bits.

**How can we check the continuation base independently?** Build a directed graph of start edges $`(\mathrm{SEP},x_0)`$ and adjacent pairs within documents. Map $`w`$ to its pieces by $`\pi`$, and other tokens and the separator to themselves. Map each original edge $`(x,y)`$ to $`(\mathrm{last}(\pi(x)),\mathrm{first}(\pi(y)))`$ and add the internal edges of each expansion. Map a self-loop once. Union the supporting documents of colliding edges; remove the excluded document and retain edges with remaining support. Each target's in-degree counts its distinct predecessors. For LOO it suffices to track the sole owner of an edge or mark it as shared. Use §4.1 for the empirical base.

`Prediction::shift_base` propagates a base difference through the current backoff mass. For a predecessor-dependent base, `BaseCut` identifies three evaluation sites: the original target, a replacement piece, and the immediate follower. Pieces use the edited continuation base. The immediate follower has a new predecessor (the last piece), so evaluate it even when both histories miss. Later followers keep their predecessor and propagate the original base difference through the restored backoff mass. The first piece at a document start uses the empirical distribution.

### 3.2 A second path through backoff mass

When $`R_y,\gamma`$ change, propagate both $`p`$ and $`b`$ up the model. An MKN step has differential

$$
\mathrm d p_{\rm out}=\mathrm dR_y+p\thinspace\mathrm d\gamma+\gamma\thinspace\mathrm dp,\qquad
\mathrm d b_{\rm out}=b\thinspace\mathrm d\gamma+\gamma\thinspace\mathrm db.
$$

Take a document layer from §6.1 with input $`x`$, output $`y`$, retention $`\kappa=U/B`$ and gate $`f=b^\alpha`$. Freeze its row and the global probability entering the cache. With $`\dot x=\partial x/\partial\ln b`$, start at $`\dot p=0`$ and update

$$
\dot y=\kappa\big[\dot x+\alpha(y-x)\big].
$$

Use $`\alpha=1`$ at the frequency layer, $`1/4`$ for ordinary suffixes and $`0`$ at the finite suffix top. Empty rows pass through. Let $`K_{\rm all}`$ be the product of these retention factors. For $`b\gt0`$ and unclipped loss with fixed rows and path, the first-order gain is

$$
\mathrm d\log_2 P=\frac{K_{\rm all}\thinspace\mathrm dp+\dot P\thinspace\mathrm d\ln b}{P\ln 2}.
$$

`test_base_and_gate_response` checks the second path by central differences at $`b\exp(\pm h)`$. For $`b=0`$ or a change of suffix nodes, replay both endpoints. To locate a change by depth, replace one row at a time starting at the base, replaying the cache with the new backoff mass each time. Consecutive loss differences must sum to $`H_i-C_i`$, with first step $`H_i-I_i`$. These diagnostics check global feedback; §2 describes the scope of the fast higher-order algorithm.

## 4. Left: predicting the pieces

Let $`e`$ be a source position, $`h`$ its original history and $`a_{\lt j}=a_0\cdots a_{j-1}`$ the already predicted pieces of this split. The local contribution is

$$
\widehat G_{\rm left}(e)=\sum_{j=0}^{k-1}\log_2\widetilde P(a_j\mid h\cdot a_{\lt j})-\log_2 P(w\mid h).
$$

Use fold-adjusted counts throughout. The global model uses the original history and current split prefix. The cache also adjusts for earlier source occurrences. Add sub-step losses and aggregate across original occurrences.

### 4.1 Exact uncached unigram change

Write $`n_x,N`$ for corpus frequencies and length, $`q_x,L`$ for the query document, and $`e_x,E`$ for the excluded document. On the training corpus $`e_x=q_x`$ under LOO and $`e_x=0`$ without LOO. Let $`m_x`$ count occurrences of $`x`$ among the pieces and let $`f=n_w-e_w`$. Each split consumes one source and adds $`s`$ positions. The smoothed numerator and denominator become

$$
\begin{aligned}
u_x&=n_x-e_x+\varepsilon, &Z&=N-E+\varepsilon V,\\
u_x'&=u_x+(m_x-\mathbf 1[x=w])f, &Z'&=Z+sf.
\end{aligned}
$$

Take log ratios and collect the denominator change shared by non-source positions. Per document,

$$
\begin{aligned}
G_{\rm left}&=q_w\left[\sum_{x:m_x\gt 0}m_x\log_2(u_x'/Z')-\log_2(u_w/Z)\right],\\
G_{\rm counts}&=\sum_{x\ne w}q_x\log_2(1+m_x f/u_x)-(L-q_w)\log_2(1+sf/Z).
\end{aligned}
$$

History and discount terms vanish. To avoid visiting all documents for each candidate, `UnigramDeletion::accumulate` groups $`q_x`$ by $`(x,e_x)`$ and $`L`$ by $`E`$. `finish` uses $`n_w`$ for $`f`$ in the shared contribution and adds corrections recorded by `accumulate` for folds with $`q_w+e_w\gt0`$, including removal of denominator terms already charged to source positions.

For example, the denominator correction uses `log1p` and $`\ln(1+sn_w/Z)-\ln(1+sf/Z)=\ln(1+se_w/Z')`$. For numerator corrections substitute $`(m_x,u_x,u_x')`$ for $`(s,Z,Z')`$ only when $`x\ne w`$. Finally divide the right side by $`\ln 2`$ to get bits. The left side evaluates each endpoint with `token_bits`.

**Probability clipping.** The log ratios above assume both endpoints exceed $`\tau=10^{-300}`$. In a nonempty fold only zero counts can reach the floor. Write $`u_{\rm zero}(Z)=\max(\varepsilon,\tau Z)`$ for the effective numerator at count zero. For an originally unseen non-source token, retain the common denominator term and replace the numerator gain by

$$
\log_2\frac{u_{\rm zero}(Z')}{u_{\rm zero}(Z)} + \mathbf 1[m_x f\gt0]\log_2\frac{\varepsilon+m_x f}{u_{\rm zero}(Z')}.
$$

The first term applies to all occurrences of unseen types in the fold; the second only to pieces. `unseen_bin` groups them by excluded length $`E`$, using the same pooling and correction scheme. Empty folds remain uniform, giving $`-s q_w\log_2 V`$ on the left and zero on the right. `test_unigram_floor` covers crossings of the floor, tiny smoothing values and empty folds.

### 4.2 Local higher-order row updates

For the very first piece at document start use $`u'_{a_0}/Z'`$ above. For other sub-steps `del_score_step` takes $`u=\mathrm{suffix}_m(h\cdot a_{\lt j})`$ on the edited path and $`v=\mathrm{suffix}_{\max(m-j,0)}(h)`$ on the original path at each depth $`1\le m\le\min(e+j,n-1)`$. A zero-length suffix denotes the empty string.

Let $`r`$ be the original count for $`a_j`$ in row $`u`$, $`z`$ the count brought in from $`v\to w`$, and $`d`$ the overlap. The target edge becomes $`r'=r+z-d`$. There are two kinds of row update:

| Operation | Change in total | Change in discount sum |
|---|---|---|
| $`j=0`$: remove the $`w`$ edge and redirect it to $`a_0`$ | $`-d`$ | $`D(r')-D(r)-D(z)`$ |
| $`j\ge1`$: inject into $`a_j`$ | $`z-d`$ | $`D(r')-D(r)`$ |

Keep the original row when $`j=0`$ and $`a_0=w`$. **Choose the count type before determining $`z,d`$**:

- Finite top: $`z=c(vw),\quad d=0`$. When $`m\le j`$, $`z=c(w)`$ and all occurrences contribute raw counts.
- Continuation layer with $`m\ge j`$: $`z=c^\ast(vw)`$. Take $`L_v=c^\ast(v)`$ or the active vocabulary of the fold for empty $`v`$. If the two predecessor sets are uniform samples from $`M=\max(1,L_v,r,z)`$ types, each incoming predecessor is already present with probability $`r/M`$. `est_cap` rounds the expectation $`rz/M`$ to the nearest integer, rounding halves up. This overlap is an estimate.
- Continuation layer with $`m\lt j`$: the predecessor is fixed at $`a_{j-m-1}`$. If $`w`$ survives exclusion, take $`z=1`$ and use survival of the original string $`a_{j-m-1}\cdots a_j`$ to determine $`d\in\{0,1\}`$. Otherwise $`z=d=0`$.

Apply the same continuation rules to depth zero. At $`j\ge1`$, increment by one only when $`w`$ survives and the pair $`(a_{j-1},a_j)`$ is absent in the fold. Smooth with $`(1-\varepsilon)r'/T'+\varepsilon/V`$, using $`1/V`$ when $`T'=0`$. **Use full $`V`$ for smoothing and the active vocabulary after exclusion for overlap.**

Row conservation and agreement with refitting are separate checks. For a bigram corpus containing only `[w]` with LOO disabled, split it into `[a,a,b]`. Steps 1 and 2 separately inject `a` and `b` into the originally empty row `a`, each giving total 1. Refitting puts both edges into one row of total 2. `left_row` constructs explicit local rows and `local_left_step` composes them bottom-up to locate the first discrepancy.

## 5. Right: restoring the backoff bridge

### 5.1 Ownership and depth shifts

For target $`z_t=x_i`$ after the source at $`e`$, let $`i=e+1+t`$ and let $`R_t`$ contain the $`t`$ intervening tokens. Write $`e^+`$ for the next source position or document length. With $`H=\min(n-1,8)`$ or 8 at unbounded order, a bridge covers $`e\lt i\lt e^+`$ and $`i-e\le H`$, so $`0\le t\lt H`$. Source positions belong to the left. Each other position gets at most one bridge from the nearest source. Document frequencies use the full prefix separately.

There are two independent approximations here. Nearby replacements can affect the same target, and nearest ownership omits their joint effect. For $`n\gt9`$ the ninth target can still change. To isolate truncation, hold ownership fixed and extend the distance in `local_right_step`. The implementation limit is `kDeleteHorizon`.

In `h w r → h a b c r`, predict the token after `r`. Here `h` is one token, $`t=1,s=2`$. The original `w r` supplies followers to the two inserted rows `c r` and `b c r`. Its own context shifts to `a b c r` with the full expansion.

![Reuse the lower segment, insert bridge depths 2 and 3 and shift the upper segment by two. At order four, stop at b c r, dropping depths 4 and 5.](assets/perturbation_bridge_en.svg)

In general, the lower segment covers depths $`0\ldots t`$. The middle segment at $`t+j`$ corresponds to $`a_{k-j}\cdots a_{k-1}R_t`$, $`1\le j\le s`$. The upper segment moves original depths $`l\ge t+1`$ to $`l+s`$. Drop rows above $`n-1`$ and use raw counts at the new top. At $`n=4`$ in this example the top is `b c r`.

One repeated suffix automaton (SAM) state can represent multiple lengths. Non-maximal intervals and unique leaves in the upper segment take the shifted discounts $`\hat D_{l+1+s}`$. A maximal repeated-state continuation layer keeps its native $`\hat D_{l+1}`$ and backoff weight. Split intervals crossing $`t`$ so only lengths above $`t`$ enter that segment. Compose the upper and middle segments as $`u+vP`$ and attach the lower segment to get $`(u+vp_t,vb_t)`$. `local_right_step` reconstructs this local model bottom-up.

For uncached higher orders, each owned target contributes $`\log_2(P_{\rm restored}/P_{\rm old})`$. Outside the window the local bridge contributes zero. If the original match length is at most $`t`$ and all bridge cursors have failed, extending the contexts cannot restore a global match. With caching enabled also check the document bridge. Let $`d_i`$ be the maximum matched depth of `cache_path` before updating. Once the global match has failed, retire the window if $`d_i\lt t`$. At $`d_i=t`$, a suffix formed by the split and $`R_t`$ may still match.

**Why can we stop?** The lazy suffix trie satisfies $`d_{i+1}\le d_i+1`$. Let $`T_i`$ be the trie before predicting position $`i`$. By induction on length, if $`hx`$ is in $`T_{i+1}`$, then $`h`$ is in $`T_i`$. This is immediate for empty $`h`$. Suppose $`hx`$ was first inserted at position $`j\le i`$ and write $`h=a h'`$. Each update adds only the first missing edge, so $`h'x`$ was already in $`T_j`$. By induction $`h'`$ was in $`T_{j-1}`$. Since the history at $`j-1`$ ended in $`h`$, that update ensured $`h`$ was in $`T_j`$. Applying this to the next longest match proves the bound. Distance $`t`$ also increases by one per step, so a shorter path stays behind.

### 5.2 Merge the whole row

At each middle layer let $`A_y`$ be the original bridge-context counts and $`B_y`$ the injection from $`wR_t`$. Both use raw counts at the finite top. In a continuation layer $`A_y`$ counts predecessors and $`B_y`$ indicates whether the source has surviving follower $`y`$: the local model treats the fixed predecessor $`a_{k-j-1}`$ as new. With $`S(A)=\sum_yD(A_y)`$ and $`D(0)=0`$, row totals add directly but the discount sum needs an overlap correction:

$$
\begin{aligned}
J(A,B)&=\sum_{y:A_y B_y\gt0}\big[D(A_y+B_y)-D(A_y)-D(B_y)\big],\\
S(A+B)&=S(A)+S(B)+J(A,B).
\end{aligned}
$$

**Counterexample.** Both rows are `{x: 1, y: 1}` with discount $`1/2`$ on positive counts. The merged total is 4, the discount sum is 1 and $`\gamma=1/4`$. Correcting only `x` when predicting `x` gives $`\gamma=3/8`$. Direct probabilities already sum to $`3/4`$, so adding this backoff mass exceeds 1. `del_bridge_layer` may use the target alone for the intersection only when one row concentrates all its mass on that target.

### 5.3 LOO and intersection reuse

Let $`A',B'`$ be the rows after exclusion. Deduct from the source row first, then from the bridge row:

$$
J(A',B')=J(A,B)+[J(A,B')-J(A,B)]+[J(A',B')-J(A,B')].
$$

With the layer discounts fixed, the first difference depends only on changed edges of $`B`$. The second uses changed edges of $`A`$ with **the already adjusted $`B'`$**. This handles followers changed on both sides. Discounts currently depend on the buckets $`0,1,2,3+`$, so changes within a bucket can be skipped. Discounts based on exact frequency or whole-row statistics require rechecking that shortcut and the local update formulas.

While computing a folded continuation row, `ensure_cont_cache` records edges that disappear or change buckets. Source row $`B`$ injects only 0 or 1, so only disappearing edges matter. For bridge row $`A`$, the longest string in a state uses the recorded bucket changes. Shorter implicit strings count each live edge as 1, so again only disappearing edges matter. At the raw-count top or when records are unavailable, recompute deltas from the edges touched by the fold. `shared` tracks whether the rows intersect: contributions from different followers can cancel even when $`J=0`$.

`bridge_intersection` merges two sorted repeated-state rows when their degrees differ by a factor of at most 16. Otherwise it scans the smaller row and probes the other. Precompute the first bridge at $`t=0`$ per candidate. All other reuse requires the full ordered key (bridge state, source state, depth); order and discounts are fixed per call. These tables are independent of the `cache=True` document probability model:

- **Full corpus:** On large parallel batches, `BridgeBank` shares four slots per bucket for intersections whose smaller degree is at least 16. Each slot is published once. Readers skip writes in progress and can recompute on a full bucket.
- **Worker-local:** Each `BridgeMemo` bucket keeps the latest insertion and the most expensive evicted entry. Cost is the smaller degree, or zero for the first bridge. Each worker uses up to 8,192 buckets with a shared table or 16,384 without it. Only this local table stores fold corrections, and reuse also requires a matching document index.

## 6. Online document cache

### 6.1 Predict before updating

The [forward cache](algorithm_en.md#7-online-document-cache-cache) first mixes in document frequencies, then recorded suffix rows from shortest to longest. Given row total $`Z`$, distinct followers $`U`$, target count $`c`$ and input probability $`p`$, `CacheMix` computes

$$
\begin{aligned}
a(c)&=\max(c-1/2,0), &B&=U+f(Z-U/2),\\
M(p)&=\frac{Up+f a(c)}{B}.
\end{aligned}
$$

Empty rows return $`p`$. Use $`f=b`$ at the frequency layer, $`f=b^{1/4}`$ for ordinary suffixes and $`f=1`$ at the finite top. Order one has only the frequency layer. LOO deducts global training counts while the prefix of the current document stays visible. The suffix trie creates at most one node at the first missing edge and starts counting there. Refitting must replay this process on the edited stream; full suffix histograms would include earlier events the node never saw.

**Underflow counterexample.** `test_cache_subnormal_backoff` trains on three documents: 1,536 zeros, seven zeros followed by `3`, and a single `1`. Use $`V=11`$, unbounded order, LOO off, the query $`0^{893}\,1\,0^{894}\,1`$ and the split `1 → 1 1`. At the second `1` the global probability falls below the probability floor used for scoring. With binary64 subnormals, multiplying backoff factors in the original order can yield $`b=2^{-1074}`$. Multiplying a reused product by one more factor can instead round to zero. The former suffix gate, $`2^{-268.5}`$, gives weight to evidence from the first `1` in the document; the latter gate is zero. We measured cached losses of 260.70 and 996.58 bits respectively. Changing the association only on the split path shifts the left gain by 735.88 bits. Validate reuse by comparing post-mix losses and scoring the same candidate alone and in a batch.

### 6.2 Left counts and exact unigram decomposition

Before position $`i`$, the prefix has length $`i`$ and frequencies $`c_x`$, with $`h=c_w`$. Let $`m_x^{(j)}`$ count $`x`$ among the first $`j`$ pieces of the current expansion. After expanding all earlier occurrences, the state for predicting piece $`j`$ is

$$
\begin{aligned}
Z_j'&=i+sh+j,\\
c_{x,j}'&=c_x+(m_x-\mathbf 1[x=w])h+m_x^{(j)},\\
U_j'&=\sum_x\mathbf 1[c_{x,j}'\gt0].
\end{aligned}
$$

At the first source, start with the original distinct count. At later occurrences, add the distinct-count difference maintained in §6.4. After each sub-step, increment the type count only if the predicted token previously had zero count. This handles repeated pieces and splits containing the source. With the new global probability in §4.1 the unigram left gain is exact.

For non-source unigram targets $`x\ne w`$ use $`j=0`$ and drop the subscript. Denote the global probabilities by $`p,p'`$ and set $`a=a(c_x),a'=a(c'_x)`$, $`B=i+U/2,B'=i+sh+U'/2`$. For a nonempty prefix, change hit mass, length, distinct count and global probability in that order:

$$
\begin{aligned}
G_{\rm hit}&=\log_2\frac{Up+a'}{Up+a},\qquad G_{\rm len}=-\log_2(1+sh/B),\\
G_U&=\log_2\frac{U'p+a'}{Up+a'}-\log_2\frac{B'}{B+sh},\\
G_{\rm counts}&=\log_2\frac{U'p'+a'}{U'p+a'}.
\end{aligned}
$$

Summing the first three terms over non-source positions gives the history gain in §2. At document start history gain is zero and count gain is $`\log_2(p'/p)`$. `unigram_cache_terms` checks these components. The fast right side fixes $`p`$, takes $`r=(Up+a)/B`$ on the **original path** and uses $`G_{\rm hit}-sh/(B\ln 2)+(U'-U)(p-r/2)/(Br\ln 2)`$. The last term differentiates at the original hit mass and length, whereas $`G_U`$ above takes a finite difference after changing both. Their difference includes interactions.

With $`z=sh/B`$ and $`\widehat G_{\rm len}=-z/\ln 2`$, the length term alone in the unclipped range satisfies $`0\le G_{\rm len}-\widehat G_{\rm len}=(z-\ln(1+z))/\ln 2\le z^2/(2\ln 2)`$. The upper bound follows by integrating $`u/(1+u)\le u`$ over $`[0,z]`$.

### 6.3 Higher-order local replay

`WordEdits` declares base and cache changes separately. A cache extension can supply replacement counts `PairRow{total, count, support}` at depth one through `pair`. Cuts $`1\le j\lt k`$ cover internal pairs and $`j=k`$ covers the immediate follower. An empty row passes the lower probability through; `std::nullopt` requests the default replay below.

For effects across positions, `activate` registers a candidate on its source's first occurrence. `feedback` reads this state on later predictions before the original token updates the cache. Holding the upper layers and gate fixed, `PairResponse::gain` multiplies the change at depth one by the upper retention coefficient and takes the difference of endpoint losses.

**Left.** Mix the new probability and backoff mass from §4 with the integer counts in §6.2. Follow the edited local suffixes on the old trie. The first sub-step redirects follower $`w`$ to $`a_0`$. If both are present and distinct, decrement $`U`$. Later sub-steps inject internal transitions into $`a_j`$: add $`h`$ at depths $`d\le j`$, and the original count of follower $`w`$ at depth $`d-j`$ otherwise. This approximates the effects of earlier splits on the trie.

**Right.** Freeze the original trie before updating it with the target. Restore the global probability and backoff mass from §5 and recompute the frequency layer using original document counts. `PrefixCache::bridge` replays three segments with the new gates:

1. Keep original rows at depths 1 through $`t`$. Their gates can change even with identical counts.
2. At depth $`t+j`$ for $`1\le j\le s`$, merge **document follower counts** $`A,B`$ for $`a_{k-j}\cdots a_{k-1}R_t`$ and $`wR_t`$. Missing rows are empty. Use $`c'_y=A_y+B_y`$, $`Z'=Z_A+Z_B`$ and $`U'=|\mathrm{supp}(A)\cup\mathrm{supp}(B)|`$. Merge before applying the half-count discount. `union_size` counts the entire union.
3. Shift old depths $`d\gt t`$ to $`d+s`$. Truncate all segments at $`n-1`$ and use the new depth to select the unit gate at the finite top.

**How can we check the interaction?** Fix the original document counts at one target. Let $`(p_i,b_i)`$ be the pair before and after restoring the global bridge ($`i=0,1`$), and $`r_i`$ the resulting frequency-layer probability. $`T_j`$ replays the original or edited suffix path ($`j=0,1`$). Define $`P_{\rm fr}`$ by updating the frequency layer while freezing the original suffix gates:

$$
P_{ij}=T_j(r_i;b_i),\qquad P_{\rm fr}=T_0(r_1;b_0).
$$

The fast path evaluates $`G_{\rm joint}=\log_2(P_{11}/P_{00})`$ in one replay. Adding separately computed gains as $`G_{\rm sep}=\log_2(P_{\rm fr}/P_{00})+\log_2(P_{01}/P_{00})`$ would miss two terms:

$$
G_{\rm joint}-G_{\rm sep}=\underbrace{\log_2(P_{10}/P_{\rm fr})} _ {\rm gate}+\underbrace{\log_2\frac{P_{11}P_{00}}{P_{10}P_{01}}} _ {\rm interaction}.
$$

At order two the only suffix gate is always 1. The first term vanishes while the second can remain nonzero. For the trigram example from `test_cache_bridge_interaction`, train on `[0,2]` and `[1,3]` with $`V=5,\varepsilon=10^{-4}`$, LOO off and a fixed discount of $`1/2`$ for positive counts. Evaluate `0 → [4,1]` at the last `2` of `[0,2,1,3,0,2]`. Here $`b_0=1/2,b_1=1/4`$.

![Four trigram predictions. The document bridge gains 0.040976 bits on the original global path and 0.020510 after restoring the global bridge.](assets/perturbation_interaction_en.svg)

The arrows show $`\log_2(P_{i1}/P_{i0})`$. Subtract the top row from the bottom row to get the interaction. With $`P_{\rm fr}\approx0.722103`$, we can reproduce the bridge gain (computed before rounding probabilities):

$$
G_{\rm joint}\approx 0.197194-0.027704-0.020466=0.149024\quad\text{bit}.
$$

The three terms are the separate gain, gate correction and interaction correction. `cache_right_terms` also includes the hit, length and distinct-count terms in §6.4. Sum over all positions before comparing with `right_gain`.

### 6.4 Prefix gradients: assigning downstream effects to splits

On the original path the frequency layer outputs $`r=(Up+b a(c_x))/B`$, where $`B=U+b(Z-U/2)`$ and $`Z=i`$. The final prediction is $`P=R+Kr`$. The product of `keep` over the suffix layers, $`K=\partial P/\partial r`$, transmits changes in the frequency layer. For a non-source target $`x`$, the split adds $`\Delta=m_x c_w`$ hits. A finite difference handles the half-count discount on a first hit. Differentiate length and distinct count separately, holding $`p,b,c_x,R,K`$ and the other variable fixed:

$$
\begin{aligned}
G_{\rm hit}&=\log_2\left(1+\frac{Kb[a(c_x+\Delta)-a(c_x)]}{BP}\right),\\
g_i&=-\frac{\partial\log_2 P}{\partial Z}=\frac{Kbr}{BP\ln 2},\\
u_i&=\frac{\partial\log_2 P}{\partial U}=\frac{K[p-(1-b/2)r]}{BP\ln 2}.
\end{aligned}
$$

Each extra prefix token costs an estimated $`g_i`$ bits here. A new type increases the weight on the global prediction and changes the denominator, so $`u_i`$ can have either sign. Use zero gradients at document start and where loss is clipped. The isolated hit term holds the denominator fixed, so its intermediate value may exceed 1. Floor the two endpoints separately before subtracting their logarithms.

Let $`\mathcal A`$ be the set of distinct pieces and $`\mathcal V_i`$ the set of types in the original prefix. If $`c_w(i)=0`$, the difference in distinct counts is $`\Delta U_i=0`$; otherwise

$$
\Delta U_i=\left|(\mathcal V_i\setminus\lbrace w\rbrace)\cup\mathcal A\right|-|\mathcal V_i|.
$$

This difference is an exact integer; its effect on the score is linearized. Exchange the length summations **within one document**:

$$
-s\sum_{i\notin S}c_w(i)g_i=-s\sum_{e\in S}\sum_{i\gt e,\thinspace i\notin S}g_i.
$$

![In w x w y z, charge x once and y and z twice. The later w is scored on the left.](assets/perturbation_reverse_en.svg)

**How does one pass suffice?** Summing suffixes by row in the figure is equivalent to summing by column over intervals between sources. Let $`e^+`$ be the next source or document end and $`h=c_w(e^+)`$. For $`v=g,u`$, define $`S_v(j)=\sum_{i\lt j}v_i`$ and $`I_v(e,j)=S_v(j)-S_v(e+1)`$. Source positions belong to the left, so only the open interval contributes on the right. At $`e`$, `PrefixCut` stores both inclusive prefix sums $`S_v(e+1)`$. Then:

1. After the first split initialize `delta` to the distinct count after all pieces minus the original $`U_e+1`$. `active_head` and `active_pool` register each distinct non-source piece once with its multiplicity.
2. When a piece first occurs in the original document at $`j`$, the extra type disappears **after predicting that position**. Add back $`I_u(e,j+1)`$ and decrement `delta`. For example, with `w → a b` in `w x a y b z`, the differences before predicting `x a y b z` are $`1,1,0,0,-1`$.
3. At $`e^+`$, `close_interval` adds $`-sh I_g(e,e^+)+\Delta U_{e^+} I_u(e,e^+)`$. This uses the final difference in the interval; step 2 already covered each disappearing type up to its first occurrence. At another source, also use this difference to initialize the next left prediction.

Let $`W`$ be the union of the windows in §5.1. The estimated right gain at each non-source position is

$$
\widehat G_i=\mathbf 1[i\in W]G_{\rm joint}+G_{\rm hit}-s c_w(i)g_i+\Delta U_i u_i.
$$

The final three terms use the entire original prefix. The approximation omits interactions among them and with the bridges, effects of a full trie rebuild and distant global count feedback. `test_cache_prefix_gradients` explicitly expands prefixes to count types and uses central differences to check the joint length and distinct-count directional derivative for unigrams.

### 6.5 Distinct-count error bound and joint remainder

Consider only the three prefix terms in §6.4. Fix the global prediction $`p,b`$ and suffix transform $`R,K`$, and use a nonempty prefix in the unclipped range. Write $`d=\Delta U_i`$, $`\Delta Z=s c_w`$ and $`\Delta a=a(c_x+\Delta)-a(c_x)`$. From $`BP=RB+K(Up+b a(c_x))`$, define

$$
\begin{aligned}
\Delta B&=b\Delta Z+(1-b/2)d, & \zeta&=\Delta B/B,\\
\xi&=Kb\Delta a/(BP), & \eta&=(R\Delta B+Kpd)/(BP).
\end{aligned}
$$

Changing all three terms gives the exact probability ratio $`P'/P=(1+\xi+\eta)/(1+\zeta)`$. The fast estimate is $`\widehat G_{\rm pre}=\log_2(1+\xi)+(\eta-\zeta)/\ln 2`$, since the second term equals $`-g_i\Delta Z+u_i d`$. Set $`\omega=\eta/(1+\xi)`$ and $`\phi(t)=t-\ln(1+t)`$. Factoring out the hit term $`1+\xi`$ gives the exact gain minus the estimate:

$$
E\ln 2=\phi(\zeta)-\phi(\omega)-\xi\omega,\qquad E=\log_2(P'/P)-\widehat G_{\rm pre}.
$$

The last term comes from differentiating at the original hit mass. For $`t\gt-1`$, integrating $`t/(1+t)`$ gives $`0\le\phi(t)\le F(t)=t^2/(2\min(1,1+t))`$, so the joint error satisfies

$$
-F(\omega)-\xi\omega\le E\ln 2\le F(\zeta)-\xi\omega.
$$

**Changing the distinct count alone.** Hold the original hit mass and length fixed, setting $`\xi=\Delta Z=0`$ and $`t=d/U`$. Expanding a nonempty prefix leaves it nonempty, so $`U+d\gt0`$. Then $`\omega`$ and $`\zeta`$ equal $`t`$ times $`U[R(1-b/2)+Kp]/(BP)`$ and $`U(1-b/2)/B`$, respectively. Both coefficients lie in $`[0,1]`$. Since $`\phi`$ increases away from zero on either side,

$$
|E|\le\frac{\phi(d/U)}{\ln 2}\le\frac{(d/U)^2}{2\min(1,1+d/U)\ln 2}.
$$

This single-term bound depends on the relative change in distinct count. When all three quantities change, check their interaction too. For example, take a unigram with $`p=1/4`$ and predict `x` after `[w]`. Split `w → x y` with three distinct tokens. The frequency-layer output goes from $`1/6`$ to $`1/3`$. Here $`(\xi,\eta,\zeta)=(2,1,1)`$ and the first-order length and distinct-count terms cancel. The fast estimate is $`\log_2 3`$ bits and the exact gain is 1 bit. `test_cache_prefix_remainder` reproduces the difference through the scoring and split APIs.

**Correcting only piece hits.** `active_pool` already enumerates events with $`\Delta a\gt0`$ while the pre-prediction `delta` is available. Updating length and distinct count before scoring a hit replaces the isolated hit term with $`\log_2(1+\xi/(1+\eta))`$. Keeping both original first-order terms simplifies the remainder to $`[\phi(\zeta)-\phi(\eta)]/\ln 2`$. Alternatively, use the exact prefix gain at that position and subtract $`-g_i\Delta Z+u_i d`$ to cancel the contribution that the interval sum will add. Both experiments add constant work per hit; see §8.3 for results.

## 7. Implementing a perturbation for a new feature

### 7.1 Inventory the state first

Answer these questions before writing C++. As an example, generalize the half-count discount to a constant $`0\le\delta\lt1`$:

| Question | Derivation and code dependencies |
|---|---|
| Which state is read and when is it updated? | Read pre-prediction $`p,b,c,Z,U`$ and suffix depth. Candidates share a read-only prefix. Update once with the original token. |
| Which row changes and how is mass conserved? | $`a_\delta(c)=\max(c-\delta,0)`$ gives total mass $`Z-\delta U`$. `CacheMix::mass` and `make` share `discount` to keep the numerator consistent with `keep` and `scale`. |
| Which changes are discrete? | For $`\Delta\gt0`$, added mass is $`\Delta-\delta`$ at $`c=0`$ and $`\Delta`$ otherwise. Merge new types before discounting. |
| Which terms allow linearization? | With gates fixed, keep the length formula in §6.4 and replace $`1-b/2`$ by $`1-b\delta`$ in the distinct-count derivative. Use the new $`B,r,K,P`$ in both. A gate depending on prefix statistics needs its own derivative or full replay. |
| Are memoization and shortcuts valid? | Check reuse if a parameter depends on document, depth, candidate or follower. Frequency-dependent $`\delta`$ generally requires more statistics than $`Z,U`$ to recover total mass. |
| Which example discriminates between formulas? | Try an empty row, a first hit, a repeat and a follower shared by two rows. Check the zero-discount limit at $`\delta=0`$ and the current result at $`1/2`$. |

For a new layer $`P=R(\theta)+K(\theta)p`$, start with the finite difference $`\Delta P=\Delta R+p\Delta K+K'\Delta p`$. Substitute exact changes where possible. For every linearization, name the frozen variables, omitted terms and an example where it fails. The table is a worked extension; `CacheMix` currently uses $`1/2`$.

### 7.2 Map state to code

Follow the [Python API](../any_gram/core.py) into the [C++ core](../any_gram/_core.cpp). Search for `// [8.7]` to read the single pass in `DeletionScan::run`. For counts, start with `Statistics` in `[6.2]`. To check a cut, compare the forward trace in `[7.1]` with the restored right side in `[8.5]`. The MKN and cache formulas are in `[3]` and `[4]` respectively.

| Stage | Entry points or state | What to verify |
|---|---|---|
| Forward prediction | `WordRows`, `walk_rows`, `score_step`, `fill_next_probs` | With LOO off, compare target and distribution at the same prefix. With LOO on, exclude the same document in the reference distribution. |
| Extension rules | `WordEdits`, `BaseCut`, `PairRow`, `PairResponse` | Declare base and cache changes separately. Check the three base cuts, pair replay and pre-update feedback. |
| Document exclusion | `build_excl_table`, `Statistics::alive`, `occ`, `cstar` | Deduct before estimating overlap. Distinguish raw counts, distinct predecessors and active vocabulary. |
| Candidate preparation | `CandidateIndex`, `count_pieces`, `for_distinct` | Count separately for splits of the same source. Total and previous multiplicities correspond to $`m_x`$ and $`m_x^{(j)}`$. Visit distinct pieces in first-occurrence order. |
| Source sub-steps | `UnigramDeletion`, `del_score_step`, `PrefixCache::split_suffix` | Check empirical and continuation bases, finite top and internal proper suffixes separately. |
| Remaining positions | `StepOut`, `del_score_restored`, `del_bridge_layer` | The two-piece `Up1Slot` fast path and the general path implement the same row formulas. |
| Frequency-layer perturbation | `CacheScore`, `CacheMix::hit_gain`, `prefix_gradient` | On the same original path, check the hit by finite difference and each length and support derivative by central differences. |
| Document state | `PrefixCache::query_only`, `bridge`, `PrefixCut`, `update_only` | Order of original-path queries, candidate replay, interval settlement and original-token updates. |
| Word classes | `ClassFold`, `ClassEdits::base`, `ClassEdits::pair` | Check the predecessor at each cut, votes removed and added, and pair replay. |
| Outputs | `score_delete_words_impl`, `ag_score_delete_words_ex` | Two total gains and an occurrence count per candidate, with the caller's sign and units. |

#### Word classes: what changes after a split?

From order two to infinity, `cls=True` uses the current fold's [class base](algorithm_en.md#8-word-class-learning-cls). Consider splitting $`w\to(a,b)`$ in $`x\thinspace w\thinspace y`$. Both the original token and the first piece follow $`x`$. The second piece $`b`$ follows $`a`$, and the predecessor of $`y`$ changes from $`w`$ to $`b`$.

- **Adjust the base.** `ClassEdits` merges votes for the source and first piece, estimating their overlap. Internal pieces add votes only for new pairs.
- **Replay the cache.** With caching enabled, replay pairs involving repeated pieces directly. Estimate competition between the first new pair and existing followers using excess frequency.
- **Freeze the partition and row selection.** Higher-order bridges use the word model and omit changes in higher-order class allocation. A full refit can also change labels and the set of selected rows.

#### Scan order

`DeletionScan::run` follows this sequence. `Target::ct` holds the cursor before the target; `score_step` advances the original cursor. `PrefixReplay::before` is $`S_v(i)`$ and `score_prefix` computes `Target::through` as $`S_v(i+1)`$. Both `score_right` and `score_left` can read these sums before `commit` updates the prefix.

```text
for each document d:
    build fold statistics; clear windows and document cache
    for each original target i:
        save ct; compute original prediction and shared tails; query the pre-update cache
        compute length and distinct-count gradients; score hits and first-occurrence adjustments
        accumulate right bridges; retire windows on source recurrence
        close same-source intervals and mark new cuts; register cursors and score left pieces
        accumulate both gradients and update the document cache once with the original token
    close the final open interval of each observed candidate
```

**When is a state update sufficient?** Under the local model, a document containing no candidate source contributes zero to both sides. Before the first source, advance the global cursor with the original token and update the document prefix if caching is on. With caching off, a position between windows only needs a cursor advance when it has neither a source nor a pending window. With caching on, prefix terms extend to the end of the document. The exact uncached unigram count term (§4.1) covers the entire corpus, including documents without a source. Revisit these conditions when adding any global feedback.

### 7.3 Failure modes

| Symptom | Check first | Regression |
|---|---|---|
| Only LOO fails | Vanishing source, active vocabulary, empty fold, the same edge lost on both sides | `test_delete_loo_active_vocabulary`, `test_bridge_overlap_across_folds` |
| A document and its excerpt select the same training document but give different left gains on a shared prefix | Recover `leaf_from` from the full training document with `build_matched_excl`. In `[[0,1,2],[1,0]]`, the excerpt `[0,1]` selects the first document. After exclusion, `1` is the only predecessor of `0`, so `1→(0,2)` at this position must give the same gain as in the full query. | `test_delete_loo_matched_prefix` |
| Target looks plausible but row sum exceeds 1 | Discount correction for only the target, or summing degrees instead of counting a union | `check_bridge_row`, `check_cache_bridge_row` |
| Uncached score is accurate but cached gain drifts | Backing off directly to the base at $`b\le\eta p`$ has an uncached error bound $`\log_2(1+\eta)`$ that does not cover the $`b^{1/4}`$ gate. Complete the local recursion on both sides. | `test_cache_bridge_backoff_mass` |
| A candidate scores differently on its own and in a batch | Advance the cursor and original prefix even when skipping predictions. Prefix effects can outlive eight steps with Cache; uncached unigrams include documents without a source. | `test_sparse_delete_scan` |
| Retiring a window early misses the document bridge | The maximum trie match depth grows by at most one per step. Keep the boundary $`d_i=t`$ even after the global match fails. | `check_cache_match_depth`, `test_cache_window_last_match` |
| Long splits or adjacent sources fail | `pending` stores offsets per candidate. Consume step eight before recycling a `windows` slot. Reset per document. | `test_right_window_ownership`, `test_interleaved_deletion_scan` |
| Only certain orders or long prefixes fail | Re-select the top after shifting. `Up1Slot` applies only to two-piece splits at orders 2–9 or infinity. | `test_cache_right_terms`, `test_right_bridge_normalization` |
| Changing memo capacity changes decisions | Reuse only on a full memo key and matching fold. Check reduction error near the quantization threshold. | `check_bridge_memo`, `check_bridge_bank`, `check_bridge_changes`, `test_parallel_bridge_folds` |

## 8. From unit tests to pruning

**Level 1: Does the implementation reproduce the formulas?** Materialize rows independently in the [Python reference](../tests/test_any_gram.py) and check normalization and $`(p,b)`$. Force shortcuts and collisions in the [native tests](../tests/test_core.cpp). Small-corpus comparisons typically use absolute tolerances of $`10^{-11}`$ to $`10^{-10}`$ bits. On larger corpora record parallel reduction differences and decision changes too.

For each new feature, record at least:

- **Reproduction settings:** documents, split, $`V`$, order, smoothing, discounts, LOO, cache and threads. Include a case that would fail under the old formula.
- **Component checks:** locate the first difference by document, original position, sub-step and depth. Compare row totals, discount sums and backoff mass before target probability and left/right gains. Compute expectations with an independent reference.
- **Boundaries and cost:** cover empty folds, repeated sources, shared followers, the finite top and unbounded order. Identify new state lifetimes and overhead. For pure speedups, compare candidate counts, quantized decisions and final model fingerprints too.

**Level 2: How closely does the local model match refitting?** Separate history, base, upper-row counts and discounts with the five paths in §2. Use [eval_deletion.py](../tests/eval_deletion.py) to expand each real candidate separately and refit with newly estimated discounts. Its `refit_left` and `refit_right` sum $`A_i-F_i`$ at source and remaining positions respectively, including the corresponding discount terms. Fix the snapshot, candidate order and seed. Divide each absolute error by its occurrence count before averaging equally across candidates. Report false deletions, missed deletions and runtime.

```bash
python3 tests/test_any_gram.py TestAnyGram.test_deletion_reference TestAnyGram.test_cache_right_terms
python3 tests/eval_deletion.py snapshot.json --order inf --sample 32 --seed 42 --cache --details
```

See the [test suite](../tests/README_en.md#acceptance-criteria-for-deletion-perturbations) for a snapshot example and full regression commands.

**Level 3: What actually changed in a pruning round?** BytePiece runs `anygram_prune` for up to two rounds. Each round encodes the documents and runs `alt_viterbi_split` on each source's own bytes using current frequencies with that source disabled. Freeze the round's token stream, splits and internal $`V`$, then query the requested order with `loo=1`. The default model is uncached. Cache experiments use the same setting for the pruning callback and the LOO stopping probe when active.

`solve_prune` receives `dnll` $`=-\widehat G_w`$ and `dtok` $`=s\cdot\mathrm{counts}`$. The initial criterion is $`\mathrm{round}(10^6(\mathrm{dnll}+\lambda\thinspace\mathrm{dtok}))\lt0`$, rounding halves away from zero. At $`\lambda=0`$ this is the direction tested by the evaluation tool. A vocabulary cap can force additional deletions. A compression constraint also adjusts $`\lambda`$ and re-estimates nested split lengths with all selected tokens disabled.

### 8.1 Five sources of error in a pruning round

Fix the actual set $`D`$ of distinct sources selected in this round, with one split per source. Measure all gains from the same original LOO loss. **Exclude by document index and re-estimate discounts on the corresponding full corpus for each path.** Three diagnostic steps retain the original vocabulary size even if some IDs become unused.

| Gain | Stream used for refitting | Vocabulary size |
|---|---|---|
| $`G_B`$ | Expand all selected sources simultaneously, once in the original token stream | Original $`V`$ |
| $`G_Q`$ | Recursively apply those same splits until all pieces survive | Original $`V`$ |
| $`G_{\rm seg}`$ | Re-encode the original bytes after pruning and label surviving tokens with their original IDs | Original $`V`$ |
| $`G_R`$ | The same re-encoded stream with the next round's actual internal vocabulary | New $`V`$ |

For example, select `abc → ab c` and `ab → a b` together. The first two steps map `abc ab` to `ab c a b` and `a b c a b` respectively. If `bc` survives, re-encoding may instead give `a bc a b`. BytePiece splits into strictly shorter byte strings, so recursion terminates. Check generic split graphs for cycles first. `eval_nested_inc` disables all selected pieces and reruns segmentation on each deleted piece's bytes in isolation. This differs from both recursively applying existing splits and re-encoding whole documents.

$$
\begin{aligned}
G_R-\sum_{w\in D}\widehat G_w
={}&\sum_{w\in D}\big(G_{\rm refit}(w)-\widehat G_w\big)
+\left(G_B-\sum_{w\in D}G_{\rm refit}(w)\right)\\
&+(G_Q-G_B)+(G_{\rm seg}-G_Q)+(G_R-G_{\rm seg}).
\end{aligned}
$$

In order: single-split estimation error, within-batch interaction, nested expansion, resegmentation and vocabulary change. With only batch measurements, the first two terms together equal $`G_B-\sum_{w\in D}\widehat G_w`$. Separating them requires individual refits. Record token counts and total bits at every step. Track zero-frequency removals, internal ID remapping and export cleanup separately. Finally evaluate both uncached and cached BPB on the same independent held-out set.

### 8.2 A 900 MB acceptance run

The [public mixed corpus](benchmarks_en.md#1-setup--metrics) contains 439,889 training documents (900,019,660 bytes) and 338,385 independent held-out documents (900,037,372 bytes), about 300 MB each of Chinese, English and code per split. BytePiece `64882db` used `order='inf'`, `max_vocab_size=64000`, 32 workers and otherwise default training settings. Training used `loo=1`. Cache experiments replaced the `ag_score_delete_words` and `ag_score_loo` callbacks with `ag_score_delete_words_cache` and `ag_score_cache`. For each exported tokenizer, re-encode training data, fit an unbounded AnyGram model and evaluate both scoring modes on held-out data with `loo=-1`. Mixed BPB divides total bits by total bytes.

The [cross-check example](../tests/README_en.md#cross-checking-bytepiece-pruning-and-scoring) shows both training configurations, the four BPB calculations and tokenizer fingerprints.

**First-round length check.** Both runs started with the same 162,615,111 tokens and 96,890 candidates. The first two numeric columns count types. A nested split contains another selected type. The last three columns show additional tokens relative to the original stream. Actual changes use the next round's input.

| Pruning | Selected | Of which nested | One pass | Recursive | Re-encoded |
|---|---:|---:|---:|---:|---:|
| Uncached | 56,315 | 26,157 | 56,999,778 | 87,222,683 | 78,117,535 |
| Cached | 48,701 | 19,268 | 46,638,087 | 67,926,934 | 60,859,668 |

Both runs also removed 395 unused multi-byte types. For cached pruning, the next round's internal vocabulary therefore had $`97{,}541-48{,}701-395=48{,}445`$ entries. The deepest chain of selected splits in each run had nine levels.

**End-to-end results.** The baseline is AnyGram `4cf9643`. Perturbation time sums both callbacks and is included in training time. Wall times are single runs excluding diagnostic snapshot collection. Memory is peak training-process RSS in GiB. Vocabulary size is the final exported size.

| Pruning | Vocab | Perturbation / training (s) | Peak GiB | Bytes/token | Uncached BPB | Cached BPB |
|---|---:|---:|---:|---:|---:|---:|
| Uncached, baseline | 31,287 | 62.66 / 96.20 | 10.75 | 3.329 | 1.610862 | 1.274192 |
| Uncached, this method | 31,287 | 47.50 / 80.73 | 10.74 | 3.329 | 1.610862 | 1.274192 |
| Cached, baseline | 40,009 | 73.85 / 106.53 | 10.07 | 3.461 | 1.616251 | 1.271493 |
| Cached, this method | 38,118 | 58.88 / 91.46 | 10.16 | 3.436 | 1.615638 | 1.271219 |

Uncached pruning matched the baseline decisions for all 137,352 candidates across both rounds and produced the same tokenizer SHA-256. With cached pruning, adding the distinct-count term in §6.4 changed 3,070 first-round decisions to delete and 162 to retain. Held-out cached BPB fell by 0.000274 relative to the cached baseline. Changes by domain were −0.000091 for Chinese, −0.000733 for English and +0.000002 for code. Paired resampling of 64-document contiguous blocks within each domain, recomputing total bits and bytes for each of 3,000 draws, gave a 95% percentile interval of [−0.000297, −0.000253] for the mixed difference. This interval measures held-out sampling variation for fixed models.

### 8.3 Experimental trade-offs

The following ablations used the same cached pruning setup. The implementation above uses the eight-position window and scores candidates independently. The additional variants were research prototypes.

| Variant | Cached BPB | Training (s) | Peak GiB |
|---|---:|---:|---:|
| Eight positions, prefix gradients from §6.4 | 1.271219 | 91.46 | 10.16 |
| Extend only the window to 16 | 1.271173 | 96.90 | 10.20 |
| Update additional document token-pair counts | 1.272086 | 101.49 | 9.99 |
| Add global base and one-token context feedback | 1.273357 | 121.59 | 18.15 |
| Combine the two count corrections | 1.269537 | 134.55 | 17.40 |
| Combine them and attenuate global feedback by batch inflow | 1.269008 | 127.23 | 16.89 |

**How much do hit interactions matter?** Both hit corrections at the end of §6.5 recovered the example's exact 1 bit. In the first round on 900 MB, each changed 15 of 96,890 decisions from deletion to retention. The two corrections agreed on all 144,961 decisions over two rounds and exported the same 38,129-token vocabulary. The change in cached BPB relative to the implementation in §6.4 was −0.00000064, with a 95% paired interval of [−0.00000288, +0.00000151] using §8.2. In 12 interleaved runs on a fixed sample of 16,384 first-round documents with 16 workers, median paired time increased by 2.0% for updating length and distinct count before the hit and 1.7% for computing the joint gain at the hit. The fast path therefore retains the calculation in §6.4.

The window extension gained 0.000046 BPB for about 6% more training time. Each count correction alone raised BPB, while their combination lowered it. Evaluate the joint edit as well as the individual terms. The global prototype aggregated sensitivities from §3 over the training corpus at unbounded order; it required visiting positions outside the local windows.

For the last row, form a provisional deletion set using the combined gains. Let $`n_w`$ be the current count and $`M_w`$ the number of copies of $`w`$ introduced by a single expansion of that set, including multiplicities. Multiply the global correction by $`n_w/(n_w+M_w)`$ before selecting again. This couples the score to the other candidates in the batch, so it belongs in the trainer. With uncached pruning the analogous adjustment gave uncached BPB 1.613581 versus 1.610862 for the local method.
