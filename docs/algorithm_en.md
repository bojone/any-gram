[Home](../README_en.md) · [Distinction](distinction_en.md) · [User Guide](guide_en.md) · **Algorithm** · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Changelog](CHANGELOG_en.md) &nbsp;|&nbsp; [中文](algorithm.md) / **English**

# Algorithm & Mathematical Principles of any-gram

This document develops the mathematical formulation and linear-space indexing algorithms of `any-gram` from first principles:

1. **Section 1**: $`n`$-gram language models, smoothing, Modified Kneser-Ney (MKN), and why naively taking $`n \to \infty`$ degenerates;
2. **Section 2**: How **Shrinkage-MKN** unifies every finite order $`n`$ and $`n = \infty`$ under one non-degenerate definition;
3. **Section 3**: How **suffix-automaton / suffix-tree duality** and **telescoping sums** evaluate exact unbounded continuation counts in linear space $`O(M)`$ and full multi-core parallelism;
4. **Section 4**: Complexity, fit-once multi-order querying, and exact next-token distributions / autoregressive sampling;
5. **Section 5**: **Zero-retrain document-level leave-one-out (LOO) and anti-contamination scoring** via dynamic state deduction;
6. **Section 6**: **General $`k \ge 2`$ token-replacement document-level LOO first-order perturbation**.

---

## 1. Background: From $`n`$-gram Language Models to MKN

### 1.1 Language models, $`n`$-grams, and why smoothing is needed

**Basic notation**: Let the vocabulary be $`\mathcal{V} = \{0, 1, \dots, V - 1\}`$ of size $`V`$, and let the training corpus consist of $`D`$ documents containing $`N`$ tokens in total. Index the tokens of a single document from 1 as $`w_1, w_2, \dots, w_L`$.

A **language model** assigns a probability to a document via the chain rule:

$$
P(w_1, w_2, \dots, w_L) = \prod_{i=1}^{L} P(w_i \mid w_1, \dots, w_{i-1})
$$

Two equivalent cross-entropy metrics (both lower-is-better) are commonly used to evaluate a model:

- **Perplexity (PPL)**: $`2^{-\frac{1}{N_{\mathrm{eval}}} \sum \log_2 P(w_i \mid w_{ \lt i })}`$, the effective branching factor per token;
- **Bits per byte (BPB)**: $`-\frac{1}{N_{\mathrm{bytes}}} \sum \log_2 P(w_i \mid w_{ \lt i })`$, where $`N_{\mathrm{bytes}}`$ is the total UTF-8 byte length of the held-out text. Because different tokenizers split text into different token counts, normalizing by UTF-8 bytes makes BPB directly comparable across tokenizers.

An **$`n`$-gram model** approximates $`P(w_i \mid w_{1:i-1})`$ using only the preceding $`n-1`$ tokens. More generally, at position $`i \ge 1`$, there are $`i - 1`$ preceding tokens; denote the length-$`k`$ context suffix ($`0 \le k \le i - 1`$) by

$$
h_k = w_{i-k:i-1} \qquad (h_0 = \varepsilon \text{ is the empty context})
$$

Write $`h_k w`$ for the $`(k+1)`$-gram formed by appending $`w`$ to $`h_k`$, and $`c(s)`$ for the raw occurrence count of sequence $`s`$ in the training corpus. All sums over continuations $`w' \in \mathcal{V}`$ below count **within-document** continuations only (never crossing document boundaries).

A naive maximum-likelihood estimate $`P_{\mathrm{MLE}}(w \mid h_{n-1}) = \frac{c(h_{n-1} w)}{\sum_{w' \in \mathcal{V}} c(h_{n-1} w')}`$ suffers from **zero-probability collapse**: any unseen $`n`$-gram receives probability $`0`$, sending $`-\log_2 P`$, PPL, and BPB to $`+\infty`$. As $`n`$ grows, almost every test $`n`$-gram is unseen.

**Smoothing** fixes this in two steps:

1. **Discounting**: shave a small amount of probability mass off every observed continuation;
2. **Interpolated backoff**: redistribute that shaved mass to shorter contexts (stepping down from $`h_{n-1}`$ to $`h_{n-2}`$, all the way to the 1st-order base), so unseen long sequences inherit positive probability from shorter observed patterns.

### 1.2 Full definition of Modified Kneser-Ney (MKN-$`n`$)

**Interpolated Modified Kneser-Ney (MKN; Chen & Goodman, 1998)** is the gold standard among count-based $`n`$-gram models thanks to two key ideas:

1. **Three-tier absolute discounting**: Low-count and high-count $`k`$-grams overfit differently. At each order $`k \ge 2`$, MKN maintains three non-negative discount parameters $`D_{k,1}, D_{k,2}, D_{k,3+}`$ (bounded by $`0 \le D_{k,1} \le 1,\; 0 \le D_{k,2} \le 2,\; 0 \le D_{k,3+} \le 3`$) for counts 1, 2, and $`\ge 3`$, respectively, defining the order-$`k`$ **absolute discount function** $`D_k : \mathbb{Z}_{\ge 0} \to \mathbb{R}_{\ge 0}`$:

$$
D_k(x) = \begin{cases}
0, & x = 0 \\
D_{k,1}, & x = 1 \\
D_{k,2}, & x = 2 \\
D_{k,3+}, & x \ge 3
\end{cases}
$$

Because $`0 \le D_k(x) \le x`$, we always have $`\max(x - D_k(x),\, 0) = x - D_k(x)`$ for every non-negative integer count $`x`$. Sections 1.3 and 2 specify how these discount parameters are estimated.

2. **Left-continuation counts $`c^\ast`$ at backoff levels (the core idea of Kneser-Ney)**: Consider a classic example—in English news, `"Francisco"` has a high raw count $`c(\text{Francisco})`$, yet it almost always follows `"San"`. When a backoff model falls all the way down to a context-free 1st-order base to guess a word after an unfamiliar history, it should *not* assign high probability to `"Francisco"`; it should favor versatile words like `"the"` or `"of"` that appear after thousands of *distinct* preceding words. For any sequence $`s`$, define its **left-continuation count** as

$$
c^\ast(s) = \bigl|\lbrace u \in \mathcal{V} \cup \lbrace\langle \mathrm{s}\rangle\rbrace : c(u s) \gt 0\rbrace\bigr|
$$

where $`u s`$ prepends token $`u`$ to the left of $`s`$ and $`\langle \mathrm{s}\rangle`$ marks document starts. In words, $`c^\ast(s)`$ counts how many *distinct* tokens immediately precede $`s`$ anywhere in the training corpus (appearing at a document start counts as one left neighbor $`\langle \mathrm{s}\rangle`$).

With single-`<s>` boundary truncation (contexts never cross document starts and no extra padding symbols are prepended), standard interpolated MKN-$`n`$ predicts $`w = w_i`$ (preceded by $`i - 1`$ tokens) as follows:

- **Case A: Document-initial token ($`i = 1`$) or 1st-order model ($`n = 1`$)**—no context is available, so the model uses the additively smoothed empirical 1st-order distribution:

$$
P_{\mathrm{emp}}(w) = \frac{c(w) + \varepsilon}{N + \varepsilon V}
$$

with a small floor $`\varepsilon \gt 0`$ (default $`\varepsilon = 10^{-4}`$) ensuring strictly positive probability even for unseen tokens.

- **Case B: $`n \ge 2`$ with full context ($`i - 1 \ge n - 1`$)—top level (order $`n`$)**—uses raw counts $`c(h_{n-1} w)`$, the order-$`n`$ discount function $`D_n(\cdot)`$, and the top-level backoff weight $`\gamma_n(h_{n-1})`$:

$$
P_{\mathrm{top}}^{(n)}(w \mid h_{n-1}) = \frac{\max\Big(c(h_{n-1} w) - D_n\big(c(h_{n-1} w)\big),\thinspace 0\Big)}{\sum_{w' \in \mathcal{V}} c(h_{n-1} w')} + \gamma_n(h_{n-1})\thinspace P_{\mathrm{cont}}(w \mid h_{n-2})
$$

where the **top-level backoff weight** $`\gamma_n(h_{n-1})`$ is uniquely determined by requiring $`\sum_{w \in \mathcal{V}} P_{\mathrm{top}}^{(n)}(w \mid h_{n-1}) = 1`$:

$$
\gamma_n(h_{n-1}) = \begin{cases}
\dfrac{\sum_{w' \in \mathcal{V}} D_n\big(c(h_{n-1} w')\big)}{\sum_{w' \in \mathcal{V}} c(h_{n-1} w')}, & \sum_{w' \in \mathcal{V}} c(h_{n-1} w') \gt 0 \\
1, & \sum_{w' \in \mathcal{V}} c(h_{n-1} w') = 0
\end{cases}
$$

Check normalization: assuming $`\sum_{w \in \mathcal{V}} P_{\mathrm{cont}}(w \mid h_{n-2}) = 1`$, summing $`P_{\mathrm{top}}^{(n)}(w \mid h_{n-1})`$ over $`w \in \mathcal{V}`$ cancels the subtracted $`-D_n(\cdot)`$ terms against the numerator of $`\gamma_n(h_{n-1})`$, yielding exactly $`1`$. When $`h_{n-1}`$ has no within-document continuations (unseen or only observed at document ends, so the denominator is 0), the first term is 0 and $`\gamma_n(h_{n-1}) = 1`$, passing all probability mass unchanged to the shorter context.

- **Case C: Backoff levels (orders $`2 \dots n-1`$, context length $`1 \le k \le n - 2`$), and early document positions $`2 \le i \le n - 1`$ (starting directly at $`k = i - 1`$)**—use left-continuation counts $`c^\ast(h_k w)`$, discount function $`D_{k+1}(\cdot)`$, and backoff weight $`\gamma_{k+1}(h_k)`$:

$$
P_{\mathrm{cont}}(w \mid h_k) = \frac{\max\Big(c^\ast(h_k w) - D_{k+1}\big(c^\ast(h_k w)\big),\thinspace 0\Big)}{\sum_{w' \in \mathcal{V}} c^\ast(h_k w')} + \gamma_{k+1}(h_k)\thinspace P_{\mathrm{cont}}(w \mid h_{k-1})
$$

Again, normalization $`\sum_{w \in \mathcal{V}} P_{\mathrm{cont}}(w \mid h_k) = 1`$ uniquely determines the **order-$`(k+1)`$ backoff weight** $`\gamma_{k+1}(h_k)`$:

$$
\gamma_{k+1}(h_k) = \begin{cases}
\dfrac{\sum_{w' \in \mathcal{V}} D_{k+1}\big(c^\ast(h_k w')\big)}{\sum_{w' \in \mathcal{V}} c^\ast(h_k w')}, & \sum_{w' \in \mathcal{V}} c^\ast(h_k w') \gt 0 \\
1, & \sum_{w' \in \mathcal{V}} c^\ast(h_k w') = 0
\end{cases}
$$

- **Base level ($`k = 0`$, empty context $`h_0 = \varepsilon`$)**—the continuation 1st-order base floored with a tiny uniform prior $`\varepsilon / V`$ for unseen tokens:

$$
P_{\mathrm{cont}}(w \mid h_0) = (1 - \varepsilon)\thinspace\frac{c^\ast(w)}{\sum_{w' \in \mathcal{V}} c^\ast(w')} + \frac{\varepsilon}{V}
$$

By induction from $`k = 0`$ upward, every order and every context produces a strictly positive, exactly normalized distribution over $`\mathcal{V}`$.

### 1.3 What happens if we naively take $`n \to \infty`$?

Let $`l`$ ($`0 \le l \le i - 1`$) be the longest suffix of $`w_{1:i-1}`$ (at $`i \ge 2`$) that appears anywhere in training.

- If $`l = 0`$ (the preceding token was never seen), every level $`k \ge 1`$ has $`\gamma = 1`$ and falls straight through to $`P_{\mathrm{cont}}(w_i \mid h_0)`$.
- If $`l \ge 1`$, then for every $`n \gt l + 1`$, the top-order context $`h_{n-1}`$ is unseen ($`\gamma_n(h_{n-1}) = 1`$), as is every length above $`l`$. Therefore **the count structure has an exact, well-defined limit as $`n \to \infty`$**:

$$
P_{\mathrm{MKN}\text{-}\infty}(w_i \mid w_{1:i-1}) = P_{\mathrm{cont}}(w_i \mid h_l)
$$

i.e. pure $`c^\ast`$ backoff starting from the longest matched history suffix $`h_l`$.

**The sole mathematical obstacle is discount estimation.** Standard MKN estimates discounts independently at each order $`k \ge 2`$ from "count-of-counts" statistics: let $`n_{k,r}`$ be the number of distinct $`k`$-grams whose count ($`c`$ at the top level, $`c^\ast`$ at backoff levels) equals $`r`$ (so $`n_{k,1}`$ is the number of singletons, $`n_{k,2}`$ the number of count-2 types, etc.). Chen & Goodman's Good-Turing formulas are:

$$
y_k = \frac{n_{k,1}}{n_{k,1} + 2 n_{k,2}}, \qquad
D_{k,1}^{\mathrm{CG}} = 1 - 2 y_k \frac{n_{k,2}}{n_{k,1}}, \qquad
D_{k,2}^{\mathrm{CG}} = 2 - 3 y_k \frac{n_{k,3}}{n_{k,2}}, \qquad
D_{k,3+}^{\mathrm{CG}} = 3 - 4 y_k \frac{n_{k,4}}{n_{k,3}}
$$

Boundary fallbacks (matching `any-gram`): if $`n_{k,1} = 0`$ or $`n_{k,2} = 0`$, all three discounts default to $`0.5`$; if $`n_{k,3} = 0`$, set $`D_{k,2}^{\mathrm{CG}} = D_{k,1}^{\mathrm{CG}}`$; if $`n_{k,3} = 0`$ or $`n_{k,4} = 0`$, set $`D_{k,3+}^{\mathrm{CG}} = D_{k,2}^{\mathrm{CG}}`$; if any tier leaves its valid range $`(0, 1]`$, $`(0, 2]`$, $`(0, 3]`$, all three fall back to $`y_k`$.

At high orders, independent per-order estimation breaks down completely:

1. **Singleton domination drives $`D_{k,1}^{\mathrm{CG}} \to 1`$**: Almost all long $`k`$-grams occur once ($`n_{k,2} / n_{k,1} \to 0`$), forcing $`y_k \to 1`$ and $`D_{k,1}^{\mathrm{CG}} \to 1`$. A singleton continuation then retains mass $`1 - D_{k,1} \to 0`$ and $`\gamma \to 1`$, wiping out the high-order match and collapsing the model back to low orders.
2. **Small-sample oscillation**: $`n_{k,3}`$ and $`n_{k,4}`$ vanish quickly, making $`D_{k,2}^{\mathrm{CG}}`$ and $`D_{k,3+}^{\mathrm{CG}}`$ noisy.

---

## 2. Unified Model: Shrinkage-MKN

To give **every finite order $`n`$ and $`n \to \infty`$ one consistent, non-degenerate definition**, `any-gram` makes a single refinement to discount estimation: **each order's Chen & Goodman discounts are shrunk by effective sample size toward a corpus-wide pooled prior, and capped above by that prior.**

This is the core model definition, with no fixed order cutoff or bucket. One notation convention is worth stating explicitly: all count-of-counts histograms (both backoff $`c^\ast`$ histograms $`n_{k,r}`$ and finite-order top-level raw-count histograms) are accumulated over the full separator-delimited stream $`T`$ of Section 3.1—so separator-containing $`k`$-grams are included, and stream prefixes $`T[0..p]`$ with no left neighbor are counted as singletons in $`n_{k,1}`$—whereas predicted continuations $`w'`$ and backoff weights $`\gamma`$ in Section 1.2 strictly range over within-document vocabulary tokens $`\mathcal{V}`$. For all backoff levels ($`k \ge 2`$), define the **highest evidence-bearing discount order** $`J`$ as

$$
J = \max\Big(\lbrace1\rbrace \cup \lbrace k \ge 2 : n_{k,2} + n_{k,3} + n_{k,4} \gt 0\rbrace\Big)
$$

$`J`$ is determined solely by the corpus (not a hyperparameter or a cap on matching/query order). Every order $`k \gt J`$ has $`n_{k,2} = n_{k,3} = n_{k,4} = 0`$, so the shrinkage rule below assigns $`\hat{D}_k = \bar{D}`$ identically; infinitely many orders thus require only a finite table plus a constant prior tail.

### 2.1 Global prior $`\bar{D}`$

Pool the per-order $`c^\ast`$ histograms $`(n_{k,1}, n_{k,2}, n_{k,3}, n_{k,4})`$ across $`2 \le k \le J`$ weighted by effective sample size $`n_{k,2}`$:

$$
N_r = \sum_{k=2}^{J} \frac{n_{k,2}}{\max_{2 \le j \le J} n_{j,2}}\thinspace n_{k,r} \qquad (r = 1, 2, 3, 4)
$$

Dividing by the maximum avoids floating-point overflow while keeping real-valued weights. If no order has $`n_{k,2} \gt 0`$, the prior defaults to $`\bar{D} = (0.5, 0.5, 0.5)`$; otherwise applying the Section 1.3 Chen & Goodman formula once to $`(N_1, N_2, N_3, N_4)`$ yields the **global prior** $`\bar{D} = (\bar{D}_1, \bar{D}_2, \bar{D}_3)`$ (subscript $`3`$ denotes the $`3+`$ bin). Because low orders (2–4) have vastly larger $`n_{k,2}`$, they naturally dominate the pool and prevent high-order singletons from pushing $`\bar{D}_1`$ toward $`1`$.

### 2.2 Per-order shrinkage and prior upper bound (suffix minimum)

Index the three discount bins by $`r \in \{1, 2, 3\}`$ ($`D_{k,3} \equiv D_{k,3+}`$), whose effective sample size in Chen & Goodman is $`n_{k, r+1} \in \{n_{k,2}, n_{k,3}, n_{k,4}\}`$. For every backoff order $`k \ge 2`$:

$$
D_{k,r}^{\mathrm{shr}} = \Pi_{[0,\thinspace r]}\left( \frac{n_{k,r+1}}{n_{k,r+1} + m}\thinspace D_{k,r}^{\mathrm{CG}} + \frac{m}{n_{k,r+1} + m}\thinspace \bar{D}_r \right) \qquad (r \in \lbrace1, 2, 3\rbrace)
$$

where $`\Pi_{[0,r]}(x) = \min(r, \max(0, x))`$ clips to $`[0, r]`$ and $`m \gt 0`$ is the prior strength (default $`m = 10^5`$).

**Why shrinkage alone is not enough**: On multi-billion-token corpora, $`n_{k,2}`$ remains far above $`m = 10^5`$ up to high orders, so the shrinkage weight stays near $`1`$ while Good-Turing already drives $`D_{k,1}^{\mathrm{CG}}`$ toward $`1`$, creating a non-monotone hump that rises above $`\bar{D}_1`$ before dropping back once evidence runs out. This is model misspecification, not just variance: Good-Turing assumes i.i.d. draws from one fixed distribution and mistakes "a long context is rare" for "its continuation is unpredictable", whereas longer contexts usually make the next token *more* predictable.

Setting $`D_{j,r}^{\mathrm{shr}} = \bar{D}_r`$ for all $`j \gt J`$, the final continuation discounts take the **suffix minimum**:

$$
\hat{D}_{k,r} = \min_{j \ge k} D_{j,r}^{\mathrm{shr}} \qquad (k \ge 2,\thickspace r \in \lbrace1, 2, 3\rbrace)
$$

With zero extra hyperparameters, this simultaneously guarantees:

1. Because $`D_{j,r}^{\mathrm{shr}} = \bar{D}_r`$ for $`j \gt J`$, every $`\hat{D}_{k,r} \le \bar{D}_r`$—the global prior acts as both shrinkage center and ceiling, flattening the high-order hump;
2. $`\hat{D}_{k,r}`$ is monotonically non-decreasing in $`k`$, keeping smaller discounts at low orders and smoothly approaching the prior plateau $`\bar{D}_r`$;
3. When querying a finite order $`n \ge 2`$, the top-level raw-count ($`c`$) histogram undergoes the exact same shrinkage formula to produce $`D_{n,r}^{\mathrm{raw,shr}}`$ and is likewise capped at the global prior:

$$
\hat{D}_{n,r}^{\mathrm{raw}} = \min\left(\bar{D}_r,\thickspace D_{n,r}^{\mathrm{raw,shr}}\right) \qquad (r \in \lbrace1, 2, 3\rbrace)
$$

**Key properties**:

1. **Exact unification of finite $`n`$ and $`\infty`$**: $`\bar{D}`$ and every $`\hat{D}_k`$ depend **only on the corpus, never on $`n`$**. Hence a separately fitted $`n`$-gram model and an $`\infty`$-gram model share bit-identical backoff distributions at all orders $`k \lt n`$, and agree bit-for-bit once $`n \gt l + 1`$.
2. **Classic MKN at low orders**: At orders 2–4, $`n_{k,r+1} \gg m`$ and most bins lie below the prior ceiling, preserving standard MKN accuracy.
3. **Insensitive to $`m`$**: With the prior cap in place, sweeping $`m`$ across four orders of magnitude ($`10^2 \dots 10^5`$) shifts 300 MB BPB-inf by only `0.00005` (`0.00012` on 96 MB); only $`m \to 0`$ exposes small-sample downward spikes (`+0.0012` on 96 MB).

### 2.3 Equivalent regularization view

For each bin $`r \in \{1, 2, 3\}`$ with fixed prior $`\mu = \bar{D}_r`$, effective sample size $`s = n_{k,r+1}`$, and local estimate $`x = D_{k,r}^{\mathrm{CG}}`$, the shrinkage step is exactly the solution of the constrained quadratic problem

$$
D_{k,r}^{\mathrm{shr}} = \arg\min_{0 \le d \le r} \left[ s(d - x)^2 + m(d - \mu)^2 \right]
$$

The first term fits local evidence; the second penalizes deviation from the prior (returning $`\mu`$ when $`s = 0`$). The prior $`\mu`$ is fixed via Section 2.1 before solving for $`D_{k,r}^{\mathrm{shr}}`$ and taking the suffix minimum; jointly optimizing $`\mu`$ is a different model that empirically raises $`\bar{D}_1`$ and worsens BPB-inf.

---

## 3. Core Index: Exact Unbounded $`c^\ast`$ in Linear Space $`O(M)`$

![any-gram Parallel Suffix-Tree Duality and Any-Order Inference Architecture](assets/architecture_en.svg)

Storing every $`k`$-gram of all lengths in a hash table would take $`O(N^2)`$ space—completely infeasible at gigabyte scale. `any-gram` uses **suffix-automaton / suffix-tree duality** and the **non-longest-suffix lemma** to compute exact $`c(s)`$ and $`c^\ast(s)`$ for arbitrary lengths in linear space $`O(M)`$ and full multi-core parallelism.

### 3.1 Preliminaries: Suffix Array, Suffix Tree, and Suffix Automaton

Concatenate all $`D`$ training documents using a reserved separator token $`\mathrm{SEP} = V \notin \mathcal{V}`$ into a single stream of length $`M = N + D + 1`$:

$$
T = \mathrm{SEP}\thickspace d_1\thickspace \mathrm{SEP}\thickspace d_2\thickspace \mathrm{SEP}\thickspace \cdots\thickspace d_D\thickspace \mathrm{SEP}
$$

and let $`T^R`$ be its exact reversal, $`T^R[j] = T[M - 1 - j]`$ ($`0 \le j \lt M`$).

1. **Suffix Array ($`\mathrm{SA}`$) & LCP**: Sort all $`M`$ suffixes of a string lexicographically. Recording their starting positions gives the suffix array $`\mathrm{SA}[0..M-1]`$; its inverse $`\mathrm{ISA}`$ maps position $`p`$ to its sorted rank ($`\mathrm{SA}[\mathrm{ISA}[p]] = p`$); $`\mathrm{LCP}[i]`$ is the longest common prefix length between adjacent sorted suffixes $`\mathrm{SA}[i-1]`$ and $`\mathrm{SA}[i]`$. For example, `"ababa"` has sorted suffixes `"a"`, `"aba"`, `"ababa"`, `"ba"`, `"baba"` with LCP `-, 1, 3, 0, 2`. Every repeated substring occupies one contiguous interval in $`\mathrm{SA}`$.
2. **Suffix Tree ($`\mathrm{ST}`$)**: A compressed trie of all suffixes (non-branching chains collapsed into single edges). Each **internal node $`v`$** represents a substring occurring $`\ge 2`$ times at string depth $`d`$; its leaf count is the substring's raw frequency, and its branching degree is the number of distinct characters that immediately follow it.
3. **Suffix Automaton (SAM) & `endpos` equivalence classes**: For any non-empty substring $`s`$, let $`\mathrm{endpos}(s)`$ be the set of ending indices where $`s`$ occurs in $`T`$. Grouping all substrings that share the exact same `endpos` set produces one SAM **state $`v`$**. Those substrings form a contiguous length range $`(L_{\min}(v),\, L_{\max}(v)]`$ of suffixes of the state's longest string $`s_{L_{\max}}(v)`$ (where $`L_{\max}(v) = \mathrm{len}[v]`$). Dropping one more left token to length $`L_{\min}(v)`$ strictly enlarges `endpos`, landing in $`v`$'s **suffix link** $`\mathrm{link}[v]`$ (so $`L_{\min}(v) = \mathrm{len}[\mathrm{link}[v]]`$). A length-$`M`$ string has at most $`2M - 1`$ SAM states and $`3M - 4`$ edges—strictly linear.

### 3.2 Duality: Reversed Suffix Tree $`\mathrm{ST}(T^R)`$ gives states, counts, and $`c^\ast`$ at once

By a classic theorem of Blumer et al. (1985), **the suffix-link tree of the forward SAM $`F`$ over $`T`$ is strictly isomorphic to the suffix tree $`\mathrm{ST}(T^R)`$ of the reversed stream $`T^R`$**.

Intuitively, sharing an ending position in $`T`$ and stripping tokens from the left (following forward suffix links) is identical to sharing a starting position in $`T^R`$ and stripping tokens from the right (climbing parent pointers in $`\mathrm{ST}(T^R)`$).

Let $`\mathrm{SA}_R`$ and $`\mathrm{ISA}_R`$ be the suffix array and inverse suffix array of $`T^R`$. Rather than building two serial SAMs, `any-gram` reads all repeat-state quantities directly off $`\mathrm{ST}(T^R)`$:

- **Repeated states $`S_{\mathrm{rep}}`$ ($`\mathrm{occ} \ge 2`$) $`\Longleftrightarrow`$ internal nodes of $`\mathrm{ST}(T^R)`$** (~23–27% of full SAM states):
  - Each internal node $`v`$ corresponds to a maximal LCP interval $`[l..r]`$ of depth $`d`$ in $`\mathrm{SA}_R`$;
  - Forward suffix link `link[v]` = parent in $`\mathrm{ST}(T^R)`$; `len[v]` = depth $`d`$; raw count `occ[v]` = $`r - l + 1`$;
  - **Left-continuation count $`c^\ast`$ comes for free**: distinct *left* neighbors of $`s = s_{L_{\max}}(v)`$ in $`T`$ are distinct *right* neighbors of $`s^R`$ in $`T^R`$, i.e. the branching degree of $`v`$ in $`\mathrm{ST}(T^R)`$ minus at most one direct leaf reaching the end of $`T^R`$ (index $`0`$ of $`T`$, which has no left neighbor):

$$
c^\ast\big(s_{L_{\max}}(v)\big) = \deg_{\mathrm{ST}(T^R)}(v) - \mathbb{1}\big[\text{a direct leaf } i \text{ of } v \text{ satisfies } M - \mathrm{SA}_R[i] = \mathrm{len}[v]\big]
$$

- **Unique corpus prefixes ($`\mathrm{occ} = 1`$) $`\Longleftrightarrow`$ leaves of $`\mathrm{ST}(T^R)`$**: Any substring appearing once belongs to an `endpos` class whose longest string is a full stream prefix $`T[0..p]`$ ($`p = \mathrm{len}[v] - 1`$). Its sole next token is $`T[p+1]`$, and its suffix link lies inside $`S_{\mathrm{rep}}`$. Thus the ~77% unique-prefix states are **never materialized**—we store only $`S_{\mathrm{rep}}`$ and the raw stream $`T`$, encoding any transition to a unique prefix as target ID $`S_{\mathrm{rep}} + p`$.

Below, $`\mathrm{trans}_F(v, w)`$ denotes the forward transition from $`v`$ on $`w`$ ($`0`$ if absent), and $`\deg_F(v)`$ denotes the number of **non-$`\mathrm{SEP}`$** outgoing edges from $`v`$. Because the final token of $`T`$ is always $`\mathrm{SEP}`$, no within-document context can end at the very end of $`T`$, so subtracting document-final occurrences gives the exact within-document continuation sum:

$$
\sum_{w' \in \mathcal{V}} c\big(s_{L_{\max}}(v)\thinspace w'\big) = \mathrm{occ}[v] - \mathrm{occ}\big[\mathrm{trans}_F(v, \mathrm{SEP})\big]
$$

### 3.3 Parallel Virtual-Tree Weiner Links & `ISA`-Free LF Mapping

To recover every forward transition $`\mathrm{trans}_F(v, w)`$ on $`S_{\mathrm{rep}}`$ directly from $`\mathrm{ST}(T^R)`$, observe that appending $`w`$ on the right of $`s`$ equals prepending $`w`$ on the left of $`s^R`$—a **Weiner link** in $`\mathrm{ST}(T^R)`$. Three exact identities allow generating all $`E_{\mathrm{rep}}`$ edges lock-free in parallel per token $`w`$:

1. **Coordinate reversal & BWT**: The suffix $`T^R[p..M-1]`$ starting at $`p = \mathrm{SA}_R[i]`$ corresponds to forward prefix $`T[0..M - 1 - p]`$. For every $`p \ge 1`$, its next token in $`T`$ is the preceding character in $`T^R`$, i.e. the **Burrows–Wheeler Transform (BWT)**:

$$
w = T[M - p] = T^R[p - 1] = \mathrm{BWT}(T^R)[i]
$$

Appending $`w`$ yields prefix $`T[0..M - p]`$ (encoded as $`S_{\mathrm{rep}} + (M - p)`$ if unique). Only $`p = 0`$ (the end of $`T`$) has no right extension.

2. **`ISA`-free order-preserving LF mapping**: Bucket all SA indices $`i`$ with $`p = \mathrm{SA}_R[i] \gt 0`$ by $`w = \mathrm{BWT}(T^R)[i]`$ to get an ordered list $`i_0 \lt i_1 \lt \cdots \lt i_{m_w - 1}`$ per token $`w`$, and let $`B[w]`$ be the start of bucket $`w`$ in $`\mathrm{SA}_R`$. Because prepending the *same* token $`w`$ to already-sorted suffixes strictly preserves their lexicographical order, the exact SA rank of the $`k`$-th $`w`$-preceded suffix needs no inverse suffix array `ISA`—accounting only for the single length-1 suffix $`T^R[M - 1] = T[0] = \mathrm{SEP}`$ (at rank $`r_{\mathrm{last}} = \mathrm{ISA}_R[M - 1]`$), which has no predecessor and occupies one slot inside the $`\mathrm{SEP}`$ bucket:

$$
\mathrm{LF}(w, k) = B[w] + k + \mathbb{1}\big[\thinspace w = \mathrm{SEP} \thickspace\land\thickspace B[w] + k \ge r_{\mathrm{last}}\thinspace\big]
$$

3. **Virtual-tree monotone stack & endpoint LCA**: For a fixed token $`w`$, state $`v \in S_{\mathrm{rep}}`$ has outgoing edge $`\mathrm{trans}_F(v, w)`$ iff its subtree in $`\mathrm{ST}(T^R)`$ contains at least one leaf $`i_k`$ from bucket $`w`$. Pushing $`u_k = \mathrm{parent}(i_k)`$ in SA order (DFS order of $`\mathrm{ST}(T^R)`$) onto a monotone stack implicitly builds the **virtual tree** over bucket $`w`$:
   - Every internal node along a compressed virtual edge $`(y, x]`$ covers the exact same leaf range $`[a, b]`$ ($`0 \le a \le b \lt m_w`$) and therefore shares the same transition target $`\mathrm{dst}`$;
   - If $`a = b`$ (single leaf), the right extension occurs once and targets unique suffix $`S_{\mathrm{rep}} + M - \mathrm{SA}_R[i_a]`$;
   - If $`a \lt b`$ ($`\ge 2`$ leaves), order-preservation of $`\mathrm{LF}(w, \cdot)`$ implies that the leftmost and rightmost leaves of the target subtree are $`\mathrm{LF}(w, a)`$ and $`\mathrm{LF}(w, b)`$, whose **lowest common ancestor (LCA)** equals the LCA of the entire leaf set:

$$
\mathrm{dst} = \mathrm{LCA}_{\mathrm{ST}(T^R)}\Big(\mathrm{parent}\big(\mathrm{LF}(w, a)\big),\thickspace \mathrm{parent}\big(\mathrm{LF}(w, b)\big)\Big)
$$

Since each token $`w`$ has an independent virtual tree and natural corpora have average $`\mathrm{ST}(T^R)`$ depth ~3.5–4.5 (max ~150–220), a zero-memory 3-line direct-climb LCA generates all $`E_{\mathrm{rep}}`$ edges lock-free across all CPU cores; only pathological deep trees (depth exceeding $`512`$) fall back to **Heavy-Light Decomposition (HLD)** for strict $`O(\log S_{\mathrm{rep}})`$ worst-case bounds.

### 3.4 Non-longest-suffix lemma & shadow-state theorem

We only store `cstar[v]` for each repeated state's *longest* string $`s_{L_{\max}}(v)`$. What about shorter substrings $`s_k`$ ($`L_{\min}(v) \lt k \lt L_{\max}(v)`$) inside the same state?

**Lemma (Non-longest-suffix lemma)**: Let $`s_k`$ be the length-$`k`$ suffix of $`s_{L_{\max}}(v)`$.

1. **When $`L_{\min}(v) \lt k \lt L_{\max}(v)`$ (non-maximal string)**: Because $`s_k`$ and $`s_{k+1}`$ share the exact same `endpos` set, every occurrence of $`s_k`$ is immediately preceded by the *same* token (the first token of $`s_{k+1}`$). Hence for every $`w \in \mathcal{V}`$:

$$
c^\ast(s_k w) = \mathbb{1}\big[\mathrm{trans}_F(v, w) \ne 0\big], \qquad
\sum_{w' \in \mathcal{V}} c^\ast(s_k w') = \deg_F(v), \qquad
\gamma_{k+1}(s_k) = \begin{cases}
\hat{D}_{k+1,1}, & \deg_F(v) \gt 0 \\
1, & \deg_F(v) = 0
\end{cases}
$$

(Since every seen non-$`\mathrm{SEP}`$ edge has $`c^\ast = 1`$, the numerator of $`\gamma_{k+1}`$ is $`\deg_F(v) \hat{D}_{k+1,1}`$ and the denominator is $`\deg_F(v)`$, canceling to $`\hat{D}_{k+1,1}`$.)

2. **When $`k = L_{\max}(v)`$ (maximal string)**: Let $`u = \mathrm{trans}_F(v, w)`$. If $`u \in S_{\mathrm{rep}}`$ and $`\mathrm{len}[u] = L_{\max}(v) + 1`$, then $`s_{L_{\max}} w`$ is the longest string of $`u`$ and $`c^\ast(s_{L_{\max}} w) = \mathrm{cstar}[u]`$; otherwise (including unique-suffix leaves with $`\mathrm{len} \gt L_{\max}(v) + 1`$), $`s_{L_{\max}} w`$ is non-maximal in its target state and has $`c^\ast = 1`$ by part 1 (except for a unique prefix starting at index 0 of $`T`$, which has no left neighbor and $`c^\ast = 0`$).

3. **Shadow-state theorem for unique prefixes**: Streaming scoring and sampling track both the unique-prefix cursor `leaf_pos` (length $`l`$) and a **shadow state** $`(v_{\mathrm{rep}}, l_{\mathrm{rep}})`$ on $`S_{\mathrm{rep}}`$ (the longest *repeated* suffix of the current context). Because every `occ == 1` prefix has its suffix link strictly equal to $`v_{\mathrm{rep}}`$, the entire unique-suffix interval $`[l_{\mathrm{rep}}+1, l]`$ satisfies the non-longest-suffix lemma (with at most one outgoing edge `corpus[leaf_pos + 1]`) and is skipped in one $`O(1)`$ step directly into $`v_{\mathrm{rep}}`$.

### 3.5 Backoff operator composition & $`O(1)`$ telescoping interval jumps

Write each backoff level as the affine operator $`\mathcal{T}_h[P](w) = R_h(w) + b_h P(w)`$, where $`R_h(w)`$ is the retained probability mass at context $`h`$ and $`b_h = \gamma(h)`$ is its backoff weight ($`\sum_w R_h(w) + b_h = 1`$). Composing two adjacent levels gives

$$
(R_1, b_1) \circ (R_2, b_2) = (R_1 + b_1 R_2,\thickspace b_1 b_2)
$$

with an empty-continuation context acting as the identity $`(0, 1)`$. On a non-maximal interval $`[a, b]`$ ($`a = \max(1, L_{\min}(v) + 1)`$, $`b \lt L_{\max}(v)`$) of a state with $`\deg_F(v) \gt 0`$, write $`d_t = \hat{D}_{t+1,1}`$ ($`\bar{D}_1`$ for $`t + 1 \gt J`$). Every level $`t \in [a, b]`$ assigns mass $`\frac{1 - d_t}{\deg_F(v)}`$ to each seen continuation $`w`$ with backoff weight $`d_t`$, so the cumulative contribution across the entire interval collapses into a **telescoping sum**:

$$
\frac{1}{\deg_F(v)} \sum_{t=a}^{b} (1 - d_t) \prod_{j=t+1}^{b} d_j
= \frac{1}{\deg_F(v)} \sum_{t=a}^{b} \left(\prod_{j=t+1}^{b} d_j - \prod_{j=t}^{b} d_j\right)
= \frac{1 - \prod_{j=a}^{b} d_j}{\deg_F(v)}
$$

(with empty product $`\prod_{j=b+1}^{b} d_j = 1`$). Thus whether an interval spans 5 or 50,000 tokens, it is evaluated **exactly in $`O(1)`$ time**.

To prevent floating-point underflow on very long products, the implementation caches both 32-entry block-local prefix products and high-precision log-prefix sums $`A(t) = \sum_{j=1}^{t} \log d_j`$: intra-block intervals divide two cached products, while cross-block or tiny products use

$$
\prod_{j=a}^{b} d_j = \exp\big(A(b) - A(a - 1)\big)
$$

extending linearly with slope $`\log \bar{D}_1`$ beyond $`J`$.

---

## 4. Complexity, Fit-Once Multi-Order Queries & Sampling

- **Build**: Parallel suffix-array sorting and Kasai LCP take $`O(M \log M)`$ worst-case time and $`O(M)`$ peak space (~37–42 B/token); building $`\mathrm{ST}(T^R)`$ in parallel across `lcp == 0` boundaries takes $`O(M)`$; per-token parallel virtual-tree Weiner links use zero-memory direct-climb LCA (falling back to HLD on pathological deep trees) in $`O(E_{\mathrm{rep}} \log S_{\mathrm{rep}})`$ worst-case time. Full-order discount estimation takes $`O(M + J)`$.
- **Scoring**: Amortized $`O(1)`$ state updates per token, at most one edge lookup per suffix-link ancestor, and $`O(1)`$ interval jumps—reaching tens to nearly a hundred million tokens/s at 32 threads.
- **Fit once, query any order**: Because $`\bar{D}`$, $`\hat{D}_k`$, and $`S_{\mathrm{rep}}`$ are independent of $`n`$, querying any finite order $`n \ge 2`$ on a fitted `AnyGram(order='inf')` model scans only the ~23% repeated states $`S_{\mathrm{rep}}`$ to populate two lightweight caches, matching a separately fitted order-$`n`$ model bit-for-bit:
  1. Order-$`n`$ raw-count histogram and $`\hat{D}_n^{\mathrm{raw}}`$: counts $`\ge 2`$ live entirely in $`S_{\mathrm{rep}}`$, while the exact number of length-$`n`$ raw singletons $`n_1^{\mathrm{raw}}(n)`$ follows from subtracting repeated-window occurrences from the $`M - n + 1`$ total length-$`n`$ windows in $`T`$:

$$
n_1^{\mathrm{raw}}(n) = (M - n + 1) - \sum_{\substack{
v \in S_{\mathrm{rep}} \\
L_{\min}(v) \lt n \le L_{\max}(v)
}} \mathrm{occ}[v]
$$

  2. Sparse top-level backoff weights $`\gamma_n`$ only for repeated states covering length $`n - 1`$ (unique suffixes always have top-level backoff weight $`\hat{D}_{n,1}^{\mathrm{raw}}`$).
- **Exact next-token distributions & autoregressive sampling**: Given any prefix (possibly empty) and any order $`1 \le n \le \infty`$, walking the same suffix chain accumulates all non-zero edge masses onto the $`P_{\mathrm{cont}}(\cdot \mid h_0)`$ base to return the exact normalized distribution $`P(\cdot \mid h)`$ (`next_probs()`), directly supporting greedy, exact, and temperature-rescaled sampling (`generate()`).


---

## 5. Zero-Retrain Document-Level LOO & Anti-Contamination Scoring

Evaluating an unbounded model ($`n = \infty`$) directly on its own training set drives BPB near $`0`$, because after a few prefix tokens the cursor enters a unique leaf (`occ == 1`) pointing to the document itself. Classical document-level leave-one-out (LOO) would refit the model $`D`$ times on $`D - 1`$ documents—infeasible for large corpora.

Exploiting `any-gram`'s repeat-only suffix automaton, **a single full-corpus model (zero extra bytes in `.agm`)** can dynamically deduct any excluded document $`e`$ (length $`L_e`$) at scoring time, matching brute-force leave-one-doc-out retraining **to floating-point machine precision ($`\lt 10^{-12}`$)** under fixed global discounts $`\hat{D}_k`$ (and bit-for-bit across the `mmap`, compact in-memory, and `unpack=True` views).

### 5.1 Equivalence-Class Subset Invariance & Document-Local Statistics

Any two substrings $`s_1, s_2`$ belonging to a repeated state $`v \in S_{\mathrm{rep}}`$ share the exact same corpus end-position set $`\mathrm{endpos}_{\mathcal{D}}(v)`$. Intersecting with the stream indices $`P_e \subseteq \{0, \dots, M - 1\}`$ occupied by document $`e`$ preserves equality:

$$
\mathrm{endpos}_e(s_1) = \mathrm{endpos}_{\mathcal{D}}(s_1) \cap P_e = \mathrm{endpos}_{\mathcal{D}}(s_2) \cap P_e = \mathrm{endpos}_e(s_2)
$$

Hence every substring inside state $`v`$ also shares a single document-local occurrence count `occ_e[v]`. Moreover, because the repeated states occurring at position $`i`$ are exactly the suffix-link ancestors of its representative state $`r_i`$, a single $`O(L_e)`$ scan recording only each position's representative $`r_i`$ followed by one $`O(|T_e|)`$ bottom-up topological merge on the induced suffix-link tree suffices to compute per visited repeated state $`v`$:

- `occ_e[v]`: occurrences of $`v`$ in $`e`$ (if `occ_e[v] == occ[v]`, state $`v`$ vanishes and is skipped during matching/backoff);
- `eff_e[v]` and sparse continuation edges `next_e[v]`: non-separator continuations following $`v`$ inside $`e`$ (typically 1–2 edges per state);
- The exact corpus span $`[e_{\mathrm{beg}},\, e_{\mathrm{end}})`$ of $`e`$ when $`e`$ is unique in the corpus (located beforehand by Section 5.4's exact or overlap match; if $`e`$ appears $`\ge 2`$ times in training, none of its substrings belong to a single document's unique leaf, so no span needs locking), allowing $`O(1)`$ filtering of all unique leaves belonging to $`e`$.

### 5.2 Exact Three-Way Decomposition of $`c^\ast(v)`$ Deduction

For any surviving repeated state $`v`$ (longest string $`s`$, length $`L_v = \mathrm{len}[v]`$), the exact drop $`\delta_e(v)`$ in left-continuation count $`c^\ast(v)`$ upon removing $`e`$ is the sum of three disjoint cases:

1. **Vanishing repeated left extensions**: In $`\mathrm{ST}(T^R)`$, each child $`u \in S_{\mathrm{rep}}`$ with $`\mathrm{link}[u] = v`$ corresponds bijectively to one distinct in-document left neighbor occurring $`\ge 2`$ times; if `occ_e[u] == occ[u]`, add $`+1`$;
2. **Vanishing unique in-document left extensions**: At position $`i \ge L_v`$ in $`e`$, if the longest repeated match is $`v`$ (`l_rep == L_v`) and extending one token left enters a unique leaf belonging to $`e`$, that left neighbor occurs only once corpus-wide—add $`+1`$;
3. **Vanishing document-start left neighbor $`\mathrm{SEP}`$**: Whenever the document prefix $`\mathrm{SEP} \cdot e[0 \dots i]`$ is corpus-unique (equivalently, no other training document starts with $`e[0 \dots i]`$, so the first unique index equals the longest common prefix of $`e`$ with all other training documents) while $`e[0 \dots i]`$ is the maximal string of $`v`$ ($`\mathrm{len}[v] = i + 1`$), add $`+1`$.

For any surviving transition $`u = \mathrm{trans}_F(v, w)`$ at context length $`k \ge 1`$, the LOO continuation count $`c^{\ast\prime}(h_k w)`$ is therefore $`\mathrm{cstar}[u] - \delta_e(u)`$ when $`u \in S_{\mathrm{rep}}`$ and $`\mathrm{len}[u] = k + 1`$, $`1`$ for non-maximal or other-document leaf transitions, and $`0`$ if $`u`$ vanishes. At $`k = 0`$, treating the root as the length-0 context with $`u = \mathrm{root}[w]`$ yields the LOO 1st-order continuation count $`c^{\ast\prime}(w)`$ by the exact same formula.

### 5.3 $`O(1)`$ Incremental Backoff-Weight Updates

Only continuations $`w' \in \mathrm{next}_e[v]`$ change count when removing $`e`$, so backoff weights update differentially without rescanning all global outgoing edges:

- **Top level (finite $`n \ge 2`$)** with $`C'(v) = C(v) - \mathrm{eff}_e[v]`$:

$$
\gamma'_n(v) = \frac{\gamma_n(v)\thinspace C(v) - \sum_{w' \in \mathrm{next}_e[v]} \Big[D_n\big(c(v, w')\big) - D_n\big(c(v, w') - c_e(v, w')\big)\Big]}{C'(v)}
$$

- **Maximal continuation level ($`k = \mathrm{len}[v]`$)** with $`T'(v) = T(v) - \sum_{w' \in \mathrm{next}_e[v]} \big(c^\ast(v, w') - c^{\ast\prime}(v, w')\big)`$:

$$
\gamma'_{k+1}(v) = \frac{\gamma_{k+1}(v)\thinspace T(v) - \sum_{w' \in \mathrm{next}_e[v]} \Big[D_{k+1}\big(c^\ast(v, w')\big) - D_{k+1}\big(c^{\ast\prime}(v, w')\big)\Big]}{T'(v)}
$$

- **Non-maximal telescoping intervals**: Subtract vanished edges in `next_e[v]` from $`\deg_F(v)`$ to get $`\deg'_F(v)`$; surviving edges still satisfy $`c^\ast = 1`$, so the interval product $`P = \prod_{j=a}^{b} \hat{D}_{j+1,1}`$ remains exact in $`O(1)`$;
- **1st-order base**: $`P'_{\mathrm{emp}}(w) = \frac{c(w) - c_e(w) + \varepsilon}{(N - L_e) + \varepsilon V}`$, and $`P'_1(w)`$ updates similarly via single-token $`\delta_e`$.

The sole difference versus refitting on $`D - 1`$ documents is the $`O(L_e / N)`$ shift in global discounts $`\hat{D}_k`$: under fixed $`\hat{D}_k`$, per-token error is $`\lt 3 \times 10^{-14}`$ in the unit tests and $`\lt 4 \times 10^{-13}`$ across 20,000 randomized small corpora (744k document–order pairs); with refitted discounts, BPB-inf on the first 80 documents (21,784 tokens) of the open ZH/EN/code mixed corpus differs from 80× brute-force retraining by only $`3.5 \times 10^{-5}`$ (`3.29728` vs `3.29732`).

### 5.4 Unified Numeric Parameter: `loo` $`\in (-\infty, 1]`$ (Negative Disables, $`[0, 1]`$ Threshold)

A single finite numeric parameter `loo` $`\le 1`$ unifies standard scoring, fixed-discount document-level LOO, and anti-contamination scoring (negative values, default `-1.0`, disable LOO; $`\tau \in [0, 1]`$ sets the overlap threshold):

1. **Exact full-document check**: Advance from `root[SEP]` over $`d[0 \dots L - 1]`$ and trailing $`\mathrm{SEP}`$ to test whether $`\mathrm{SEP} \cdot d \cdot \mathrm{SEP}`$ occurs in `corpus`. If so, $`d \in \mathcal{D}`$ is a 100% verbatim training document (whether unique or duplicated $`\ge 2`$ times in $`\mathcal{D}`$): its overlap is $`1`$, so we set $`e = d`$ and deduct one exact copy (locking its unique span $`[e_{\mathrm{beg}},\, e_{\mathrm{end}})`$ immediately when unique);
2. **Unique-span union coverage**: Otherwise, scan $`d`$ forward once: whenever position $`i \in \{0, \dots, L - 1\}`$ lands in a unique leaf (`occ == 1`) with match length $`l_i`$, the entire closed interval $`[i - l_i + 1,\, i]`$ matches the unique enclosing training document $`d'`$ (located via `SEP` in `corpus`). Define the **discontinuous unique overlap rate** as the union coverage of these spans:

$$
\mathrm{overlap}(d, d') = \frac{1}{L}\left|\bigcup_{\substack{
0 \le i \lt L \\
\text{leaf}(i) \in d'
}} [\thinspace i - l_i + 1,\thickspace i\thinspace]\right| \in [0, 1]
$$

Because every suffix-automaton step increases match length by at most 1 ($`l_i \le l_{i-1} + 1`$), both interval endpoints $`i - l_i + 1`$ and $`i`$ are **monotonically non-decreasing**, so a single `last_end` integer per candidate document computes the exact union size in $`O(1)`$ per step. Taking $`d^\ast = \arg\max_{d'} \mathrm{overlap}(d, d')`$, we deduct $`e = d^\ast`$ iff $`\mathrm{overlap}(d, d^\ast) \gt 0`$ and $`\mathrm{overlap}(d, d^\ast) \ge \tau`$.

Both endpoints are clean and continuous:
- **`loo < 0`** (default `-1.0`): Disables LOO (native streaming scoring);
- **`loo=0`**: **Always** deducts the closest matching training document $`d^\ast`$ whenever any unique match exists;
- **`loo=0.5`** (or any $`0 \lt \tau \lt 1`$): Deducts $`d^\ast`$ once coverage reaches $`\tau`$, catching 90%–100% near-duplicates while leaving clean test documents virtually untouched;
- **`loo=1`**: Deducts iff 100% matched (a verbatim training document or 100% verbatim excerpt); implements exact document-level LOO **under fixed global discounts** on training sets (to machine precision; differing from discount-refit LOO only by $`O(L_e / N)`$), and automatically equals `loo < 0` on clean test documents with no 100% match.

---

## 6. General $`k \ge 2`$ Token-Replacement LOO Perturbation (`score_delete_words`)

In vocabulary optimization (such as high-order BytePiece pruning) and sequence compression, a central query is: how much does the document-level LOO $`n`$-gram NLL change if a token $`w`$ is replaced everywhere by a length-$`k`$ ($`k \ge 2`$) sequence $`\mathbf{a} = (a_0, a_1, \dots, a_{k-1})`$? Rebuilding the suffix automaton $`|V|`$ times is intractable; reusing the existing SAM and Section 5's LOO deduction, a single pass evaluates the first-order perturbation for all candidates simultaneously.

### 6.1 Local First-Order Decomposition

Replacing every occurrence of $`w`$ with $`(a_0, \dots, a_{k-1})`$ decomposes the NLL change into the occurrences of $`w`$ themselves (left) plus the immediately following context window (right):

$$
\Delta \widehat{\mathcal{L}}_n^{\mathrm{del}}\big(w \to (a_0, \dots, a_{k-1})\big) = -\big(\Delta_{\mathrm{left}}(w) + \Delta_{\mathrm{right}}(w)\big)
$$

Smaller (or negative) deletion loss means splitting $`w`$ is more favorable for lowering $`n`$-gram LOO cross-entropy. Both baseline and perturbed scores apply the exact same Section 5 document-level LOO deduction, eliminating systematic bias between baseline and perturbation.

### 6.2 Left Side: $`k`$-Step Conditional Prediction & Probability Conservation

At an occurrence $`e`$ of $`w`$ in document $`d`$ with history $`h = A_{d, \lt e}`$ and baseline loss $`b_d(e) = -\log_2 \hat{P}_n^{(-d)}(w \mid h)`$, the split predicts $`a_0, a_1, \dots, a_{k-1}`$ sequentially:

$$
\Delta_{\mathrm{left}}\big|_{(d,e)} = b_d(e) - \sum_{j=0}^{k-1} \Big(-\log_2 \widetilde{P}_n^{(-d)}\big(a_j \mid h \cdot p_j\big)\Big), \qquad p_j = a_0 \cdots a_{j-1}
$$

- **$`n = 1`$ or document start ($`j = 0`$ and $`e = 0`$)** uses exact empirical 1st-order probabilities:

$$
\widetilde{P}_{\mathrm{emp}}(a_j) = \frac{c(a_j) + m_j c(w) + \varepsilon}{N + (k - 1)\thinspace c(w) + \varepsilon V}, \qquad m_j = \sum_{i=0}^{k-1} \mathbb{1}[a_i = a_j]
$$

- **Finite-order raw-count top layer (context length $`m = n - 1`$)** with LOO effective count, target count, and top discount sum $`(C, c_{\mathrm{tgt}}, \mathrm{sd})`$ (any context state reached along $`p_j`$ steps up suffix links until $`L_{\min}(u) \lt m \le L_{\max}(u)`$, avoiding over-long merged equivalence classes):
  - **$`j = 0`$ (context $`s`$, length $`n - 1`$)** — occurrences of $`s \cdot a_0`$ and $`s \cdot w`$ are disjoint and $`w`$ converts to $`a_0`$, conserving the denominator exactly: $`C'(s) = C(s)`$, $`c'(s, a_0) = c(s, a_0) + c(s, w)`$, and $`\mathrm{sd}'(s) = \mathrm{sd}(s) - D_n(c(s, a_0)) - D_n(c(s, w)) + D_n(c'(s, a_0))`$;
  - **$`j \ge 1`$ (context $`s \cdot p_j`$, length $`n - 1`$**, including $`n - 1 \lt j`$ falling inside $`p_j`$) — each $`s \cdot w`$ creates a new $`s \cdot p_j`$ followed by $`a_j`$: $`C'(s \cdot p_j) = C(s \cdot p_j) + c(s, w)`$, $`c'(s \cdot p_j, a_j) = c(s \cdot p_j, a_j) + c(s, w)`$, and $`\mathrm{sd}' = \mathrm{sd} - D_n(c(s \cdot p_j, a_j)) + D_n(c'(s \cdot p_j, a_j))`$.

- **Continuation layers & hypergeometric overlap estimation**: When merging two left-neighbor sets of sizes $`c_1, c_2`$ inside a parent context with left-neighbor bound $`L_{\mathrm{par}}`$ ($`c^\ast(s)`$ for non-empty $`s`$, or active vocabulary size $`V_{\mathrm{active}}`$ for $`s = \varepsilon`$), overlap is estimated by

$$
c_{\cap} = \mathrm{round}\left(\frac{c_1 c_2}{\max(L_{\mathrm{par}},\thinspace c_1,\thinspace c_2,\thinspace 1)}\right) \in [0,\thinspace \min(c_1, c_2)]
$$

  - **$`j = 0`$ (merging outgoing edges $`a_0`$ and $`w`$)** — $`c^{\ast\prime}(s\cdot a_0) = c_a + c_w - c_{\cap}`$, $`T'(s) = T(s) - c_{\cap}`$, and $`\mathrm{sd}' = \mathrm{sd} - D(c_a) - D(c_w) + D(c^{\ast\prime})`$, preserving exact local normalization; on non-maximal telescoping intervals ($`L_{\mathrm{par}} = 1`$), effective degree decrements by $`1`$ when both $`a_0`$ and $`w`$ are alive;
  - **$`j \ge 1`$ (adding continuation $`a_j`$ to $`s \cdot p_j`$)** — $`c^{\ast\prime}(s\cdot p_j\cdot a_j) = c_{pa} + c_w - c_{\cap}`$, $`T'(s\cdot p_j) = T(s\cdot p_j) + c_w - c_{\cap}`$, and $`\mathrm{sd}' = \mathrm{sd} - D(c_{pa}) + D(c^{\ast\prime})`$; for proper suffixes $`a_{j-m}\cdots a_{j-1}`$ inside $`p_j`$ ($`1 \le m \lt j`$, present when $`k \ge 3`$), the left neighbor is fixed at $`a_{j-m-1}`$, so $`c_w = 1`$ and $`c_{\cap} \in \{0, 1\}`$ is decided exactly by querying $`a_{j-m-1}\cdots a_j`$ in the SAM;
  - **1st-order continuation base ($`m = 0`$)** — for $`j = 0`$, $`c_1' = c^\ast(a_0) + c^\ast(w) - c_{\cap,0}`$ and $`\mathrm{tc}_1' = \mathrm{tc}_1 - c_{\cap,0}`$; for $`j \ge 1`$, $`c_1' = c^\ast(a_j) + 1`$ and $`\mathrm{tc}_1' = \mathrm{tc}_1 + 1`$ whenever 2-gram $`(a_{j-1}, a_j)`$ is unseen in the original stream.

### 6.3 Right Side: Strictly Ordered $`(k - 1)`$-Layer Backoff-Bridge Restoration

For the $`t`$-th token $`z_t = A_{d, e+1+t}`$ after $`w`$ (intervening tokens $`R_t = r_0 \cdots r_{t-1}`$; horizon $`t \lt n - 1`$ for finite $`n`$, $`t \lt 8`$ for $`\infty`$), the context changes from $`h \cdot w \cdot R_t`$ to $`h \cdot a_0 \cdots a_{k-1} \cdot R_t`$ with shift $`\mathrm{shift} = k - 1`$. To compose backoff operators in strictly decreasing context length, the walk splits into three segments:

1. **Upper segment (pre-deletion length $`l \ge t + 1`$, containing $`w`$)** — non-maximal telescoping intervals and unique leaves shift to length $`l + \mathrm{shift}`$ with discounts $`\hat{D}_{l+1+\mathrm{shift}}`$, while maximal repeated-state layers retain their stored native $`\hat{D}_{l+1}`$ and $`\gamma_{l+1}`$ (preserving exact local normalization). Any state straddling $`t`$ ($`L_{\min}(v) \lt t \lt l`$) processes only $`[t + 1,\, l]`$ and pauses at $`l = t`$, preserving state $`v`$ for the lower segment;
2. **Middle segment ($`k - 1`$ restored bridge layers, lengths $`m = t + \mathrm{shift}`$ down to $`t + 1`$)** — for each suffix $`a_{k-j}\cdots a_{k-1} \cdot R_t`$ ($`j = \mathrm{shift}, \dots, 1`$), the bridge context is located in the SAM under LOO rules and injected with the LOO surviving follower count $`d_w`$ of $`w \cdot R_t`$ (each follower gains fixed left neighbor $`a_{k-j-1}`$, adding $`d_w`$ to the denominator and $`+1`$ to the numerator if $`w \cdot R_t \cdot z_t`$ survives; when $`m = n - 1`$ is the finite-order top layer, raw counts and top discount sums are merged instead);
3. **Lower segment (pre-deletion length $`l \le t`$, excluding $`w`$)** — resumes from $`(v, l)`$ down through $`[1,\, t]`$ to the 1st-order continuation base with unchanged lengths and discounts.

Lookahead stops only when the pre-deletion cursor no longer contains $`w`$ ($`l \le t`$) **and** all $`k - 1`$ bridge contexts have mismatched, ensuring rare or single-document words still receive accurate bridge restoration.

---

## 7. Full-Prefix Geometric Cache (`cache`)

Both natural language and source code exhibit strong **within-document burstiness**: named entities, technical terms, and local identifiers recur across tens or hundreds of tokens inside the same document, whereas a contiguous suffix model conditioned only on the immediate local history $`h`$ loses that signal whenever the local context backs off. Under the constraint of zero retraining and zero `.agm` format changes, `any-gram` adds an untruncated **full-prefix geometric document cache** at inference time.

### 7.1 Full-Prefix Geometric State & $`O(1)`$ Lazy Recurrence

For a document $`w_0, w_1, \dots, w_{L-1}`$ and decay factor $`\beta \in [0, 1]`$ (with the convention $`0^0 = 1`$), define the exponentially decayed prefix count, total mass, and decayed distinct type count (Witten-Bell effective vocabulary) at position $`t \ge 1`$:

$$
m_t(v) = \sum_{g=1}^{t} \beta^{g-1}\thinspace\mathbb{1}[w_{t-g} = v], \qquad
Z_t = \sum_{g=1}^{t} \beta^{g-1} = \begin{cases}
t, & \beta = 1 \\
\dfrac{1 - \beta^t}{1 - \beta}, & 0 \le \beta \lt 1
\end{cases}, \qquad
S_t = \sum_{g=1}^{t} \beta^{g-1}\thinspace\mathbb{1}\big[w_{t-g} \notin \lbrace w_{t-g+1}, \dots, w_{t-1}\rbrace\big]
$$

All three share the same exponential kernel $`\beta^{g-1}`$: $`Z_t`$ sums over all prefix positions, $`m_t(v)`$ sums over occurrences of $`v`$, and $`S_t`$ sums over only the **most recent** occurrence $`t_{\mathrm{last}}(v)`$ of each distinct token in $`w_{\lt t}`$. This immediately yields $`\sum_v m_t(v) = Z_t`$ and $`1 \le S_t \le Z_t`$ for all document lengths and all $`\beta \in [0, 1]`$ (the $`g = 1`$ term always contributes $`\beta^0 = 1`$). In particular, $`\beta = 0`$ keeps only $`g = 1`$ (a 1-step recency cache on $`w_{t-1}`$ with $`Z_t = S_t = 1`$); $`\beta = 1`$ yields an undecayed uniform full-prefix cache ($`Z_t = t`$, $`S_t = |\{w_0, \dots, w_{t-1}\}|`$); and $`0 \lt \beta \lt 1`$ (recommended $`\beta = 0.995`$, half-life ~138 tokens) balances recency with untruncated full-prefix memory.

Storing only each seen token's last-update timestamp $`t_{\mathrm{last}}(v)`$ and mass $`\tilde{m}(v)`$ makes query, update, and $`(Z_t, S_t)`$ maintenance strictly $`O(1)`$ per token (using a precomputed 64-entry power table for $`\Delta t \lt 64`$):

$$
m_t(v) = \tilde{m}(v)\thinspace\beta^{\thinspace t - 1 - t_{\mathrm{last}}(v)}, \qquad \tilde{m}(v) \leftarrow \tilde{m}(v)\thinspace\beta^{\thinspace t - t_{\mathrm{last}}(v)} + 1, \qquad Z_{t+1} = \beta Z_t + 1, \qquad S_{t+1} = \beta S_t - \beta^{\thinspace t - t_{\mathrm{last}}(w_t)}\mathbb{1}[w_t \in w_{\lt t}] + 1
$$

Per-thread working memory scales only with the number of distinct tokens in the current document (L1/L2 resident).

### 7.2 Dirichlet–Witten-Bell Posterior Predictive

While computing $`P_{\mathrm{AG}}(w \mid h)`$, `any-gram` **already computes the exact total backoff mass** reaching the 1st-order base, $`b(h) = \prod_k \gamma_k(h_{\lt k}) \in (0, 1]`$ ($`b(h) = 1`$ at $`n = 1`$ or document start), which natively measures local context uncertainty.

Modeling the in-document next-token distribution as a **Dirichlet–Multinomial posterior predictive** centered at prior mean $`P_{\mathrm{AG}}(\cdot \mid h)`$ with Witten-Bell / backoff-confidence concentration $`\alpha_t(h) = S_t / b(h)`$ (falling back to $`P_{\mathrm{AG}}`$ at document start $`Z_0 = 0`$) gives:

$$
P_{\mathrm{AG+cache}}(w \mid h) = \frac{\alpha_t(h)\thinspace P_{\mathrm{AG}}(w \mid h) + m_t(w)}{\alpha_t(h) + Z_t} = \frac{S_t\thinspace P_{\mathrm{AG}}(w \mid h) + b(h)\thinspace m_t(w)}{S_t + b(h)\thinspace Z_t}
$$

Equivalently, this is the convex mixture $`(1 - \lambda_t(h))\,P_{\mathrm{AG}}(w \mid h) + \lambda_t(h)\,\frac{m_t(w)}{Z_t}`$ with $`\lambda_t(h) = \dfrac{b(h)\,Z_t}{S_t + b(h)\,Z_t}`$. Free of any calibration parameters, it guarantees four exact properties:
1. **Strict normalization**: Because $`S_t, Z_t, b(h)`$ depend solely on history $`h`$, $`\sum_{w \in V} P_{\mathrm{AG+cache}}(w \mid h) = (S_t \cdot 1 + b(h) Z_t)/(S_t + b(h) Z_t) \equiv 1`$ identically, supporting exact `next_probs` and autoregressive `generate`;
2. **Zero calibration, zero format changes**: Requires no EM tuning and no extra bytes in `.agm`—works immediately on any saved model;
3. **Order- & burstiness-adaptive**: Long high-order matches ($`b(h) \ll 1 \implies \alpha_t(h) \gg Z_t`$) protect exact local phrases; full backoff ($`b(h) = 1`$) reduces to standard Witten-Bell $`Z_t / (Z_t + S_t)`$, automatically assigning stronger cache weight on repetitive code ($`S_t \ll Z_t`$) and staying conservative on high-entropy prose;
4. **Exact LOO composability**: Under `loo`, both $`P_{\mathrm{AG}}^{(-e)}(w \mid h)`$ and $`b^{(-e)}(h)`$ use the exact same excluded-document counts while the cache depends only on the strictly causal in-document prefix $`w_{\lt t}`$, matching genuine leave-one-out retraining + cache to $`\lt 10^{-12}`$ under fixed global discounts.

### 7.3 Cache-Aware $`k \ge 2`$ Deletion Perturbation (`score_delete_words(..., cache=...)`)

Replacing every occurrence of $`w`$ in document $`d`$ by a length-$`k`$ sequence $`(a_0, \dots, a_{k-1})`$ (shift $`s = k - 1`$) alters not only local $`n`$-gram contexts, but also downstream cache masses and partition functions across the entire document (noting $`Z'_t = Z_{t + s\,c_w(t)}`$ depends solely on prefix token count). Writing $`D_q = S_q + b_q Z_q`$ and $`\alpha(w, u) = \sum_{r: a_r = u} \beta^{k - 1 - r}`$, all $`M`$ candidates are evaluated simultaneously in $`O(L)`$ per document via four clean terms:

1. **Left replacement ($`x_i = w`$)** — mixes each sub-step's perturbed AnyGram probability and backoff mass $`(\tilde{P}_{\mathrm{AG}}, \tilde{b}_j)`$ from Section 6.2 with the exact updated cache $`(Z'_{i,j}, S'_{i,j})`$ and $`m'_{i,j}(a_j) = \beta^j\big(m_i(a_j) + \alpha(w, a_j)m_i(w)\big) + \sum_{r \lt j} \beta^{j-1-r}\mathbb{1}[a_r = a_j]`$;
2. **Right local bridge ($`q = i + 1 + t`$)** — mixes the restored $`(\tilde{P}_{\mathrm{AG}, q}, \tilde{b}_q)`$ from Section 6.3 (with exact $`\tilde{b}_q`$ via stored `tail_prod[q, t]`) against the baseline cache $`(m_q, Z_q, S_q)`$, isolating the local $`n`$-gram shift with zero double-counting;
3. **Global subword cache hits (exact nonlinear `C1`)** — maintains a per-document active-piece reverse list containing only splits of **candidates already seen in $`d`$** (~3 probes/token even with all 50k vocabulary words as candidates), adding the exact nonlinear bit gain $`+\log_2\big(1 + \frac{b_q}{D_q P_q}\alpha(w, x_q)m_q(w)\big)`$ at each matching position $`q`$;
4. **Global $`Z`$-dilution & decay-shift loss ($`O(L)`$ reverse adjoint `C2`)** — in the $`Z_q`$-derivative of $`-\log_2 P_q`$, $`P_q`$ cancels cleanly, giving $`g_q^{(Z)} = \beta^q \frac{b_q}{D_q \ln 2}`$ and $`h_q = \frac{b_q}{D_q P_q \ln 2}`$, with the exact increment $`Z_{q+s} - Z_q = \beta^q Z_s`$. A single backward scan gives both the exact $`Z`$-dilution suffix sum $`Z_s \sum_{q \gt i} g_q^{(Z)}`$ (canceling self-occurrences of $`w`$) and the reverse adjoint cache $`B_i(x_i) = \sum_{q \gt i,\, x_q = x_i} h_q \beta^{q-1-i}`$; one prefix sum $`F(i) = \sum_{p \lt i} B_p(x_p) - \sum_{q \le i} h_q m_q(x_q)`$ then yields the exact straddling decay-shift loss $`(1 - \beta^s) F(i)`$.

Verified against brute-force replace-and-refit on 1,500 mixed-domain documents (50k vocab), `score_delete_words(..., cache=0.995)` achieves Pearson $`r = 0.974`$ ($`r = 0.998`$, $`\rho = 0.998`$ at $`n = 1`$) at only ~+18% runtime overhead across all candidates.
