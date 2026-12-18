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

> **Pin the comparison settings.** `score_delete_words()` defaults to `loo=1.0`, while `score()` and `scores()` default to `loo=-1.0`. Omitting `loo` only from the two calls to `score()` above gives a refit gain of 0.587668 bits. Pass `order`, `loo` and `cache` explicitly to both paths and keep `vocab_size`, `eps` and `m_prior` fixed. Even for order-one queries, build the index at order two or higher, or infinity, for LOO and perturbations.

## 2. Position-aligned refitting

Map each original position $`i`$ to a block of edited tokens. Set $`o_0=0`$ and $`o_{i+1}=o_i+1+s\mathbf 1[x_i=w]`$. Position $`i`$ corresponds to $`[o_i,o_{i+1})`$. For example, `[w, x, w] → [a, b, x, a, b]` has boundaries `[0, 2, 3, 5]`. Sum edited losses over each block. Reset offsets at the next document.

Let $`S`$ contain the original source positions, with the document index implicit. Compare four losses at each original position. Every edited loss is the sum over the corresponding block.

| Loss | Sequence and cache prefix | Training counts | Discounts |
|---|---|---|---|
| $`A_i`$ | Original | Original | Original |
| $`H_i`$ | Edited | Original | Original |
| $`C_i`$ | Edited | Edited | Original |
| $`F_i`$ | Edited | Edited | Edited |

Estimate discounts on the corresponding full corpus, then hold them fixed across LOO folds. Exclude the document **by index** on the specified training side, removing just one copy of duplicates. Each scoring path starts with an empty cache and updates it with its own prefix. For $`H`$, remove the original document from the original counts, then score the edited document. Rematching the edited text against the old model could exclude a different document. See [Algorithm §5](algorithm_en.md#5-document-level-leave-one-out-scoring) for external queries.

Take differences along $`A\to C\to F`$ at source positions and $`A\to H\to C\to F`$ elsewhere:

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

![Splitting w into a b maps positions 0 and 2 to two-piece blocks on the left. Position 1 belongs to the right. All three blocks contribute to discount refitting.](assets/perturbation_blocks_en.svg)

| Path | What the fast algorithm computes |
|---|---|
| Uncached unigram | Exact on both sides for the training corpus at fixed $`V`$ |
| Cached unigram | Exact left; exact isolated hit term and linearized length term on the right, with support size and global probability fixed |
| Higher orders | Local row edits per left sub-step; the right side restores local contexts and associated counts for the nearest source, omitting distant global count feedback |
| Cached higher orders | Joint global and document bridge replay plus separate full-prefix hit and length estimates |

The [dictionary reference](../tests/test_any_gram.py) `reference_deletion` enumerates the four paths. Write $`G_{\rm fix}=\sum_i(A_i-C_i)`$ for fixed-discount gain and $`G_{\rm local}`$ for an explicit evaluation of the local formulas. Report the three differences separately to expose cancellation:

$$
\begin{aligned}
G_{\rm refit}-\widehat G_w
&=\underbrace{G_{\rm refit}-G_{\rm fix}}_{\rm discount}
+\underbrace{G_{\rm fix}-G_{\rm local}}_{\rm approximation}
+\underbrace{G_{\rm local}-\widehat G_w}_{\rm implementation}.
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

Write a segment of the backoff chain as $`P=u+vp`$, where $`v`$ is the product of its backoff weights. The following identity separates changes above and below the cut:

$$
P'-P=(u'-u)+(v'-v)p+v'(p'-p).
$$

For a fixed upper segment, $`v`$ transmits a lower-level change to the output. When gates also change, $`v^{\prime}`$ in the last term includes the interaction. During perturbation `score_step` returns the global probability `p_ag` and backoff mass `prod` via `StepOut`. For an active horizon it records `tail` at each cut, and also `tail_prod` when caching is enabled. The final bit cost alone cannot recover both dependencies.

## 4. Left: predicting the pieces

Let $`e`$ be a source position, $`h`$ its original history and $`a_{\lt j}=a_0\cdots a_{j-1}`$ the already predicted pieces of this split. The local contribution is

$$
\widehat G_{\rm left}(e)=\sum_{j=0}^{k-1}\log_2\widetilde P(a_j\mid h\cdot a_{\lt j})-\log_2 P(w\mid h).
$$

Use fold-adjusted counts throughout. The global model uses the original history and current split prefix. The cache also adjusts for earlier source occurrences. Add sub-step losses and aggregate across original occurrences.

### 4.1 Exact uncached unigram change

Write $`n_x,N`$ for corpus frequencies and length, $`q_x,L`$ for the query document, and $`e_x,E`$ for the excluded document. On the training corpus $`e_x=q_x`$ under LOO and $`e_x=0`$ without LOO. Let $`m_x`$ count occurrences of $`x`$ among the pieces and let $`f=n_w-e_w`$. Each split consumes one source and adds $`s`$ positions. The smoothed numerator and denominator become

$$
u_x=n_x-e_x+\varepsilon,\quad Z=N-E+\varepsilon V,\quad
u'_x=u_x+(m_x-\mathbf 1[x=w])f,\quad Z'=Z+sf.
$$

Take log ratios and collect the denominator change shared by non-source positions. Per document,

$$
\begin{aligned}
G_{\rm left}&=q_w\left[\sum_{x:m_x\gt 0}m_x\log_2(u'_x/Z')-\log_2(u_w/Z)\right],\\
G_{\rm counts}&=\sum_{x\ne w}q_x\log_2(1+m_x f/u_x)-(L-q_w)\log_2(1+sf/Z).
\end{aligned}
$$

History and discount terms vanish. To avoid visiting all documents for each candidate, `UnigramDeletion::accumulate` groups $`q_x`$ by $`(x,e_x)`$ and $`L`$ by $`E`$. `finish` uses $`n_w`$ for $`f`$ in the shared contribution and adds corrections recorded by `accumulate` for folds with $`q_w+e_w\gt0`$, including removal of denominator terms already charged to source positions.

For example, the denominator correction uses `log1p` and $`\ln(1+sn_w/Z)-\ln(1+sf/Z)=\ln(1+se_w/Z')`$. For numerator corrections substitute $`(m_x,u_x,u'_x)`$ for $`(s,Z,Z')`$ only when $`x\ne w`$. Finally divide by $`\ln 2`$ to get bits.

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

For uncached higher orders, each owned target contributes $`\log_2(P_{\rm restored}/P_{\rm old})`$. Outside the window the local bridge contributes zero. If the original match length is at most $`t`$ and all bridge cursors have failed, extending the contexts cannot restore a global match. With caching enabled the document bridge can still match, so retain that window.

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

`bridge_intersection` scans the smaller row and probes the other for matching followers. The first bridge at $`t=0`$ can be precomputed per candidate. `BridgeMemo` caches intersections for repeated states by ordered key (bridge state, source state, depth); the query order is fixed per call. A fold-specific correction also requires the document index to match. `shared` tracks the existence of an intersection because corrections may cancel to zero.

Per worker, round the state count up to a power of two, capped at 16,384 buckets. Each bucket keeps its latest insertion and the most expensive entry it has evicted. Cost is the smaller degree, or zero for the precomputed first bridge. Match full keys on lookup. This memoization is independent of the `cache=True` document probability model.

## 6. Online document cache

### 6.1 Predict before updating

The [forward cache](algorithm_en.md#7-online-document-cache-cache) first mixes in document frequencies, then recorded suffix rows from shortest to longest. Given row total $`Z`$, distinct followers $`U`$, target count $`c`$ and input probability $`p`$, `CacheMix` computes

$$
a(c)=\max(c-1/2,0),\qquad B=U+f(Z-U/2),\qquad
M(p)=\frac{Up+f a(c)}{B}.
$$

Empty rows return $`p`$. Use $`f=b`$ at the frequency layer, $`f=b^{1/4}`$ for ordinary suffixes and $`f=1`$ at the finite top. Order one has only the frequency layer. LOO deducts global training counts while the prefix of the current document stays visible. The suffix trie creates at most one node at the first missing edge and starts counting there. Refitting must replay this process on the edited stream; full suffix histograms would include earlier events the node never saw.

### 6.2 Left counts and exact unigram decomposition

Before position $`i`$, the prefix has length $`i`$ and frequencies $`c_x`$, with $`h=c_w`$. Let $`m_x^{(j)}`$ count $`x`$ among the first $`j`$ pieces of the current expansion. After expanding all earlier occurrences, the state for predicting piece $`j`$ is

$$
Z'_j=i+sh+j,\qquad c'_{x,j}=c_x+(m_x-\mathbf 1[x=w])h+m_x^{(j)},\qquad U'_j=\sum_x\mathbf 1[c'_{x,j}\gt0].
$$

If $`h\gt0`$, remove the source type and add the distinct types introduced by the split. After each sub-step, increment the type count only if the predicted token previously had zero count. This handles repeated pieces and splits containing the source. With the new global probability in §4.1 the unigram left gain is exact.

For non-source unigram targets $`x\ne w`$ use $`j=0`$ and drop the subscript. Denote the global probabilities by $`p,p'`$ and set $`a=a(c_x),a'=a(c'_x)`$, $`B=i+U/2,B'=i+sh+U'/2`$. For a nonempty prefix, change hit mass, length, distinct count and global probability in that order:

$$
\begin{aligned}
G_{\rm hit}&=\log_2\frac{Up+a'}{Up+a},\qquad G_{\rm len}=-\log_2(1+sh/B),\\
G_U&=\log_2\frac{U'p+a'}{Up+a'}-\log_2\frac{B'}{B+sh},\\
G_{\rm counts}&=\log_2\frac{U'p'+a'}{U'p+a'}.
\end{aligned}
$$

Summing the first three terms over non-source positions gives the history gain in §2. At document start history gain is zero and count gain is $`\log_2(p'/p)`$. `unigram_cache_terms` checks these components. The fast right side uses $`G_{\rm hit}-sh/(B\ln 2)`$, holding $`U,p`$ fixed. Since $`\ln(1+z)\le z`$, the length approximation overestimates dilution; the other two terms can have either sign.

For $`z=sh/B`$, the length term alone satisfies $`0\le G_{\rm len}-\widehat G_{\rm len}=(z-\ln(1+z))/\ln 2\le z^2/(2\ln 2)`$. The upper bound follows by integrating $`u/(1+u)\le u`$ over $`[0,z]`$.

### 6.3 Higher-order local replay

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
G_{\rm joint}-G_{\rm sep}=\underbrace{\log_2(P_{10}/P_{\rm fr})}_{\rm gate}+\underbrace{\log_2\frac{P_{11}P_{00}}{P_{10}P_{01}}}_{\rm interaction}.
$$

At order two the only suffix gate is always 1. The first term vanishes while the second can remain nonzero. For the trigram example from `test_cache_bridge_interaction`, train on `[0,2]` and `[1,3]` with $`V=5,\varepsilon=10^{-4}`$, LOO off and a fixed discount of $`1/2`$ for positive counts. Evaluate `0 → [4,1]` at the last `2` of `[0,2,1,3,0,2]`. Here $`b_0=1/2,b_1=1/4`$.

![Four trigram predictions. The document bridge gains 0.040976 bits on the original global path and 0.020510 after restoring the global bridge.](assets/perturbation_interaction_en.svg)

The arrows show $`\log_2(P_{i1}/P_{i0})`$. Subtract the top row from the bottom row to get the interaction. With $`P_{\rm fr}\approx0.722103`$, we can reproduce the bridge gain (computed before rounding probabilities):

$$
G_{\rm joint}\approx 0.197194-0.027704-0.020466=0.149024\quad\text{bit}.
$$

The three terms are the separate gain, gate correction and interaction correction. `cache_right_terms` also includes the hit and length terms in §6.4. Sum over all positions before comparing with `right_gain`.

### 6.4 Which part actually accumulates backward?

On the original path let $`r`$ be the frequency-layer output and $`P=R+Kr`$ the final prediction. $`K`$ is the product of `keep` over the suffix layers, i.e. $`\partial P/\partial r`$ with these layers fixed. For a non-source target $`x`$ with nonempty prefix $`Z=i`$, let $`\Delta=m_x c_w`$ and let $`B=U+b(i-U/2)`$ be the frequency-layer denominator. Increasing hit mass alone and changing prefix length alone give

$$
\begin{aligned}
G_{\rm hit}&=\log_2\left(1+\frac{Kb[a(c_x+\Delta)-a(c_x)]}{BP}\right),\\
g_i&=-\frac{\partial\log_2 P}{\partial Z}=\frac{Kbr}{BP\ln 2},\qquad \widehat G_{\rm len}=-s c_w g_i.
\end{aligned}
$$

Hold $`p,b,U,c_x`$ and the suffix transform fixed when differentiating. $`g_i`$ estimates the extra bits at this position per added prefix token. At document start there are no earlier splits; set $`g_0=0`$ directly to avoid division by zero. Let $`c_w(i)`$ count source occurrences before position $`i`$. Exchange the summations **within one document**:

$$
-s\sum_{i\notin S}c_w(i)g_i=-s\sum_{e\in S}\sum_{i\gt e,\thinspace i\notin S}g_i.
$$

![In w x w y z, charge x once and y and z twice. The later w is scored on the left.](assets/perturbation_reverse_en.svg)

The native path stores the cost at each position in `gZ_at`. One backward pass assigns the downstream cost to each split. The suffix sum includes later source positions, so the forward scan adds back $`s c_w(i)g_i`$ at those positions. `active_head` and `active_pool` index hits by piece, registering each distinct piece once with its multiplicity and skipping the source itself.

Let $`W`$ be the union of the windows in §5.1. The right gain per non-source position is $`\mathbf 1[i\in W]G_{\rm joint}+G_{\rm hit}-s c_w(i)g_i`$. Hit and length terms use the original path over the entire prefix. The approximation omits their interactions with the bridges, changes in the number of document types and the effects of a complete trie rebuild.

## 7. Implementing a perturbation for a new feature

### 7.1 Inventory the state first

Answer these questions before writing C++. As an example, generalize the half-count discount to a constant $`0\le\delta\lt1`$:

| Question | Derivation and code dependencies |
|---|---|
| Which state is read and when is it updated? | Read pre-prediction $`p,b,c,Z,U`$ and suffix depth. Candidates share a read-only prefix. Update once with the original token. |
| Which row changes and how is mass conserved? | $`a_\delta(c)=\max(c-\delta,0)`$ gives total mass $`Z-\delta U`$. Change `CacheMix::mass` and `make` together, recomputing `keep` and `scale`. |
| Which changes are discrete? | For $`\Delta\gt0`$, added mass is $`\Delta-\delta`$ at $`c=0`$ and $`\Delta`$ otherwise. Merge new types before discounting. |
| Which terms allow linearization? | With rows and gates fixed, §6.4 still gives the length derivative using the new $`B,r,K,P`$. A length-dependent gate needs its own derivative or full replay. |
| Are memoization and shortcuts valid? | Check reuse if a parameter depends on document, depth, candidate or follower. Frequency-dependent $`\delta`$ generally requires more statistics than $`Z,U`$ to recover total mass. |
| Which example discriminates between formulas? | Try an empty row, a first hit, a repeat and a follower shared by two rows. Check the zero-discount limit at $`\delta=0`$ and the current result at $`1/2`$. |

For a new layer $`P=R(\theta)+K(\theta)p`$, start with the finite difference $`\Delta P=\Delta R+p\Delta K+K'\Delta p`$. Substitute exact changes where possible. For every linearization, name the frozen variables, omitted terms and an example where it fails. The table is a worked extension; `CacheMix` currently uses $`1/2`$.

### 7.2 Map state to code

Start with the [Python API](../any_gram/core.py) and [C++ core](../any_gram/_core.cpp). Trace one feature through these stages:

| Stage | Entry points or state | What to verify |
|---|---|---|
| Forward prediction | `score_step`, `next_probs`, `CacheMix` | With LOO off, compare target and distribution at the same prefix. With LOO on, exclude the same document in the reference distribution. |
| Document exclusion | `build_excl_table`, `alive_dst`, `cstar_ext` | Deduct before estimating overlap. Distinguish raw counts, distinct predecessors and active vocabulary. |
| Source sub-steps | `UnigramDeletion`, `del_score_step` | Check empirical and continuation bases, finite top and internal proper suffixes separately. |
| Remaining positions | `StepOut`, `del_score_restored`, `del_bridge_layer` | The two-piece `Up1Slot` fast path and the general path implement the same row formulas. |
| Document state | `PrefixCache::query_only`, `bridge`, `update_only` | Order of replay, hit and length contributions, and original-token updates. |
| Outputs | `score_delete_words_impl`, `ag_score_delete_words`, `ag_score_delete_words_cache` | Two total gains and an occurrence count per candidate, with the caller's sign and units. |

The higher-order scan uses this sequence. `ct` holds the cursor before the target; `score_step` advances the original cursor.

```text
for each document d:
    build fold statistics; clear windows and document cache
    for each original target i:
        save ct; compute original prediction and shared tails; query the pre-update cache
        accumulate hits and right bridges for earlier splits; retire windows on source recurrence
        register cursors and score left pieces for each current split; record length cancellation
        update the document cache once with the original token
    accumulate length costs with a backward suffix sum
```

### 7.3 Failure modes

| Symptom | Check first | Regression |
|---|---|---|
| Only LOO fails | Vanishing source, active vocabulary, empty fold, the same edge lost on both sides | `test_delete_loo_active_vocabulary`, `test_bridge_overlap_across_folds` |
| Target looks plausible but row sum exceeds 1 | Discount correction for only the target, or summing degrees instead of counting a union | `check_bridge_row`, `check_cache_bridge_row` |
| Uncached score is accurate but cached gain drifts | Backing off directly to the base at $`b\le\eta p`$ has an uncached error bound $`\log_2(1+\eta)`$ that does not cover the $`b^{1/4}`$ gate. Complete the local recursion on both sides. | `test_cache_bridge_backoff_mass` |
| Long splits or adjacent sources fail | `pending` stores offsets per candidate. Consume step eight before recycling a `windows` slot. Reset per document. | `test_right_window_ownership` |
| Only certain orders or long prefixes fail | Re-select the top after shifting. `Up1Slot` applies only to two-piece splits at orders 2–9 or infinity. | `test_cache_right_terms`, `test_right_bridge_normalization` |
| Changing memo capacity changes decisions | Reuse only on a full memo key and matching fold. Check reduction error near the quantization threshold. | `check_bridge_memo`, `test_cache_right_terms` |

## 8. From unit tests to pruning

**Level 1: Does the implementation reproduce the formulas?** Materialize rows independently in the [Python reference](../tests/test_any_gram.py) and check normalization and $`(p,b)`$. Force shortcuts and collisions in the [native tests](../tests/test_core.cpp). Small-corpus comparisons typically use absolute tolerances of $`10^{-11}`$ to $`10^{-10}`$ bits. On larger corpora record parallel reduction differences and decision changes too.

For each new feature, record at least:

- **Reproduction settings:** documents, split, $`V`$, order, smoothing, discounts, LOO, cache and threads. Include a case that would fail under the old formula.
- **Component checks:** locate the first difference by document, original position, sub-step and depth. Compare row totals, discount sums and backoff mass before target probability and left/right gains. Compute expectations with an independent reference.
- **Boundaries and cost:** cover empty folds, repeated sources, shared followers, the finite top and unbounded order. Identify new state lifetimes and overhead. For pure speedups, compare candidate counts, quantized decisions and final model fingerprints too.

**Level 2: How closely does the local model match refitting?** Isolate discount changes with the four paths in §2. Use [eval_deletion.py](../tests/eval_deletion.py) to expand each real candidate separately and refit with newly estimated discounts. Its `refit_left` and `refit_right` sum $`A_i-F_i`$ at source and remaining positions respectively, including the corresponding discount terms. Fix the snapshot, candidate order and seed. Divide each absolute error by its occurrence count before averaging equally across candidates. Report false deletions, missed deletions and runtime.

```bash
python3 tests/test_any_gram.py TestAnyGram.test_deletion_reference TestAnyGram.test_cache_right_terms
python3 tests/eval_deletion.py snapshot.json --order inf --sample 32 --seed 42 --cache --details
```

See the [test suite](../tests/README_en.md#acceptance-criteria-for-deletion-perturbations) for a snapshot example and full regression commands.

**Level 3: What actually changed in a pruning round?** BytePiece runs `anygram_prune` for up to two rounds. Each round encodes the documents and runs `alt_viterbi_split` on each source's own bytes using current frequencies with that source disabled. Freeze the round's token stream, splits and internal $`V`$, then query the requested order with `loo=1`. The default model is uncached. Cache experiments use the same setting for the pruning callback and the LOO stopping probe when active.

`solve_prune` receives `dnll` $`=-\widehat G_w`$ and `dtok` $`=s\cdot\mathrm{counts}`$. The initial criterion is $`\operatorname{round}(10^6(\mathrm{dnll}+\lambda\thinspace\mathrm{dtok}))\lt0`$, rounding halves away from zero. At $`\lambda=0`$ this is the direction tested by the evaluation tool. A vocabulary cap can force additional deletions. A compression constraint also adjusts $`\lambda`$ and re-estimates nested split lengths with all selected tokens disabled.

Let $`D`$ be the set of distinct sources selected in one round. Let $`G_B`$ be the gain from simultaneous one-pass expansion and refitting at fixed $`V`$, and $`G_R`$ the gain from actual deletion, corpus resegmentation and refitting with the new vocabulary. Measuring from the same original LOO loss gives

$$
G_R-\sum_{w\in D}\widehat G_w=
\sum_{w\in D}(G_{\rm refit}(w)-\widehat G_w)
+\left(G_B-\sum_{w\in D}G_{\rm refit}(w)\right)+(G_R-G_B).
$$

The terms are single-split estimation error, batch interaction, and changes in segmentation and vocabulary. The last two require the actual selection and re-encoding from that round. Finally report uncached and cached BPB on an independent held-out set (total bits divided by total bytes), actual vocabulary size, bytes/token, training time and peak memory.
