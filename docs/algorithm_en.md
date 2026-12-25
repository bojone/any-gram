[Home](../README_en.md) · [Guide](guide_en.md) · **Algorithm** · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](algorithm.md)

# The mathematics of any-order language modeling

After `reads`, which is more likely: `books` or `newspapers`? We could count occurrences of `reads books`, or count the distinct words that precede that phrase. These two statistics can give opposite rankings on the very same corpus. When should we use each?

We start with **one row of successor probabilities**, combine contexts of different lengths, and learn how much weight to give them by making training documents predict one another. Sections 1–5 describe the base model. Sections 6–7 add evidence from the current document prefix and from word classes learned on the training set.

| Reading path | Questions answered |
| :--- | :--- |
| [1. Interpolated backoff](#1-from-language-models-to-all-order-interpolated-backoff) · [2. Fitting discounts](#2-sharing-discounts-and-fitting-by-leave-one-out-likelihood) | How do counts become probabilities? Why does a finite table suffice at any order? |
| [3. Suffix index](#3-linear-space-index--telescoping-interval-jumps) · [4. Queries](#4-multi-order-queries-complexity-and-ntp--gen) · [5. Exclusion](#5-document-level-leave-one-out-lootrue) | Which contexts can share statistics? What changes when we exclude a document? |
| [6. Prefix cache](#6-document-prefix-cache-cache) · [7. Word classes](#7-word-class-modeling-cls) · [8. Checks and references](#8-verification-protocol--references) | How do we exploit repetition and share evidence across words while preserving normalization? |

## 1. From language models to all-order interpolated backoff

### 1.1 From conditional probabilities to bits

We refer to a tokenizer output token simply as a "word". Let the vocabulary be $`\mathcal V = \lbrace 0, 1, \dots, V - 1 \rbrace`$ of size $`V`$, and write a document of length $`L`$ as $`w_0, \dots, w_{L-1}`$. When predicting $`w_t`$, we have observed $`t`$ preceding tokens, denoted $`h = w_{0:t}`$ (half-open slice). By the chain rule of probability,

$$
P(w_{0:L}) = \prod_{t=0}^{L-1} P(w_t \mid w_{0:t}).
$$

This product is the probability of the first $`L`$ tokens. To predict the end of a document too, include an end token in the sequence. Each document starts with an empty history.

Write $`h_j = w_{t-j:t}`$ for the last $`j`$ tokens, with $`h_0`$ empty. Distinguish three quantities: the **query order** $`n`$ sets the context limit, the **context length** $`j`$ counts the tokens used by the current layer, and the **order of the sequence** $`h_j y`$ including the candidate token $`y`$ is $`k=j+1`$. Even in a sixth-order query, a pair of history tokens followed by a candidate forms a trigram.

A token assigned probability $`p`$ costs $`-\log_2 p`$ bits. For example, $`p=1/4`$ costs two bits. The implementation floors probabilities at $`10^{-300}`$ for the logarithm and clips small negative costs caused by rounding to zero. The total cost is

$$
\ell(P) = \max\Bigl(0,\thinspace -\log_2 \max\bigl(P,\thinspace 10^{-300}\bigr)\Bigr), \qquad \mathcal L = \sum_{d} \sum_{t=0}^{L_d - 1} \ell\bigl(P(w_{d,t} \mid w_{d,0:t})\bigr).
$$

Given $`N_{\mathrm{eval}}`$ evaluated tokens and $`N_{\mathrm{bytes}}`$ UTF-8 bytes of original text, the two standard evaluation metrics are

$$
\mathrm{PPL} = 2^{\mathcal L / N_{\mathrm{eval}}}, \qquad \mathrm{BPB} = \frac{\mathcal L}{N_{\mathrm{bytes}}}.
$$

Perplexity (`ppl()`) normalizes by token count; bits per byte (`bpb()` / `train_bpb()`) normalizes by original UTF-8 byte length so different tokenizations can be compared on identical raw text. Lower is better for both.

#### A five-document example

Each space separates tokens. The first two documents have identical contents and count separately. There are 11 distinct tokens and 28 occurrences.

| Doc | Token sequence |
| :---: | :--- |
| 1 | `Wang sits down and reads books` |
| 2 | `Wang sits down and reads books` |
| 3 | `Li sits down and reads books` |
| 4 | `Zhou sits down and reads newspapers` |
| 5 | `Chen rarely reads newspapers` |

Let $`c(s)`$ count occurrences of a string $`s`$ within the training documents. After `reads`, `books` occurs three times and `newspapers` twice, giving relative frequencies $`3/5`$ and $`2/5`$. Now consider `Chen`. Its only occurrence is followed by `rarely`. Applying the same estimate to `Chen reads newspapers` would assign zero probability to `reads`, even though this word occurs five times in training.

Smoothing answers two questions: **How much probability should observed successors keep? How do we distribute the rest among all candidates?**

### 1.2 Two counts, single-row affine maps, and the suffix chain

Interpolated Modified Kneser–Ney (MKN; Chen & Goodman, 1998) separates counting from discounting. At a finite-order top level where `reads` is the full context, raw frequencies $`c(\text{reads } w)`$ measure how often each follower occurred. When backing off from an unseen longer context to `reads`, however, what matters is **how many distinct left environments each continuation appears in**. Define the **continuation count** of string $`s`$ as its number of distinct left neighbors:

$$
c^\ast(s) = \bigl|\lbrace u \in \mathcal V \cup \lbrace \mathrm{SEP} \rbrace : c(u s) \gt 0 \rbrace\bigr|.
$$

Here $`u s`$ prepends $`u`$ to $`s`$. Define $`c(\mathrm{SEP}\thinspace s)`$ as the number of documents starting with $`s`$. Document starts thus contribute a single kind of left neighbor, however many documents start with the same sequence. In our example:

| String $`s`$ | Raw count $`c(s)`$ | Distinct left neighbors | Continuation count $`c^\ast(s)`$ |
| :--- | ---: | :--- | ---: |
| `reads books` | 3 | `and` | 1 |
| `reads newspapers` | 2 | `and`, `rarely` | 2 |

`reads books` occurs more often, but its left neighbor is always `and`. Two different words precede `reads newspapers`. A continuation row for `reads` therefore gives the latter sequence a larger count.

#### Single-row affine operator and strict normalization

Fix a context $`h_j`$ and write $`r_y`$ for the count of follower $`y \in \mathcal V`$ in its row (sums over followers always range over vocabulary tokens $`\mathcal V`$, excluding $`\mathrm{SEP}`$). Apply three-tier absolute discounting for counts 1, 2, and $`\ge 3`$:

$$
D(r) = \begin{cases}
0, & r = 0, \\
d_1, & r = 1, \\
d_2, & r = 2, \\
d_{3+}, & r \ge 3.
\end{cases}
$$

Write $`Z = \sum_{y \in \mathcal V} r_y`$ for the row total and $`S_D = \sum_{y \in \mathcal V} D(r_y)`$ for the total discounted mass. Given the shorter-context distribution $`q`$, a nonempty row defines the **single-row affine map**:

$$
\boxed{P(y) = R_y + \gamma q(y)}, \qquad R_y = \frac{r_y - D(r_y)}{Z}, \qquad \gamma = \frac{S_D}{Z}.
$$

**Proposition (normalization of a single row).** Whenever $`0 \le D(r) \le r`$ (i.e., $`d_1 \in [0, 1]`$, $`d_2 \in [0, 2]`$, $`d_{3+} \in [0, 3]`$), we have $`R_y \ge 0`$, $`\gamma \in [0, 1]`$, and for any normalized distribution $`q`$:

$$
\sum_{y \in \mathcal V} P(y) = \sum_{y \in \mathcal V} \frac{r_y - D(r_y)}{Z} + \frac{S_D}{Z} \sum_{y \in \mathcal V} q(y) = \frac{Z - S_D}{Z} + \frac{S_D}{Z} \cdot 1 = 1.
$$

If $`Z=0`$ (the context is absent or occurs only at document ends), take $`R_y=0,\thinspace \gamma=1`$ and return $`q`$ unchanged. In a nonempty row even an observed token receives $`\gamma q(y)`$. This is the interpolation in interpolated backoff.

#### Two first-order bases and the full suffix chain

Let $`N`$ be the number of training tokens. The two unigram distributions share a constant $`\varepsilon=10^{-4}`$. It acts as a pseudocount per token type in the empirical distribution and as the weight of a uniform component in the continuation distribution.

$$
\begin{aligned}
P_{\mathrm{emp}}(y) &= \frac{c(y) + \varepsilon}{N + \varepsilon V}, \\
P_{\mathrm{cont}}(y \mid h_0) &= (1 - \varepsilon)\frac{c^\ast(y)}{\sum_{z \in \mathcal V} c^\ast(z)} + \frac{\varepsilon}{V}.
\end{aligned}
$$

An order-one query or the first position in a document uses $`P_{\mathrm{emp}}`$ directly, with $`c(y)`$ counting all positions in the corpus. Elsewhere start from $`P_{\mathrm{cont}}`$ (uniform if the continuation total is zero), then add longer contexts in turn. Set $`m_h=\min(t,n-1)`$ for finite order and $`m_h=t`$ for unbounded order.

$$
\begin{aligned}
P_0(y) &= P_{\mathrm{cont}}(y \mid h_0), \\
P_j(y) &= R_j(y) + \gamma_j P_{j-1}(y), \qquad 1 \le j \le m_h.
\end{aligned}
$$

The final prediction is $`P_{m_h}`$. **Only a layer that reaches the requested finite order uses raw counts.** If the available history is shorter than $`n-1`$, every nonempty context uses continuation counts.

| Condition | Count $`r_y`$ | Discount group |
| :--- | :--- | :--- |
| Finite-order top level ($`j = n - 1`$) | Raw frequency $`c(h_j y)`$ | Order-$`n`$ binned discounts (§2.2) |
| All other layers (including all layers for `order='inf'`) | Continuation count $`c^\ast(h_j y)`$ | Order-$`(j + 1)`$ binned discounts (§2.2) |

**Worked calculation.** To isolate the effect of counts, the hand calculations in §1 and §3 temporarily set every positive count's discount to $`1/2`$ (the fitted model uses the 84 discounts from §2). On our 5-document corpus ($`V = 11`$), both `books` and `newspapers` follow only `reads`, so $`c^\ast(\text{books}) = c^\ast(\text{newspapers}) = 1`$; summing $`c^\ast`$ across all 11 words yields 14 (including document-start $`\mathrm{SEP}`$), giving $`q_0 = P_0(\text{books}) = P_0(\text{newspapers}) = (1 - \varepsilon)/14 + \varepsilon/11`$. When the history is just `reads`:

| Query order | Layer counts (`books`, `newspapers`) | Row total $`Z`$ | Backoff $`\gamma`$ | $`P(\text{books})`$ | $`P(\text{newspapers})`$ |
| :--- | :---: | ---: | :---: | :---: | :---: |
| Order 2 (raw top level) | `(3, 2)` | 5 | $`1/5`$ | $`1/2 + q_0 / 5`$ | $`3/10 + q_0 / 5`$ |
| Order 3+ (continuation layer) | `(1, 2)` | 3 | $`1/3`$ | $`1/6 + q_0 / 3`$ | $`1/2 + q_0 / 3`$ |

Why does order matter with only one token of history? At order two `reads` is the requested top layer; at order three it is a backoff layer. With $`\varepsilon=10^{-4}`$, the probability of `books` is about **0.5143** and **0.1905**, respectively. Some probability also goes to words other than `books` and `newspapers`.

#### Why count each left neighbor just once?

[Teh (2006)](https://aclanthology.org/P06-1124/) derives Kneser–Ney continuation counting from a hierarchical Pitman–Yor process (HPYP). View each context $`h`$ as a restaurant where each observation of $`h w`$ is a customer ordering dish $`w`$, each table serves a single word, and opening a new table sends one request to the parent restaurant (shorter context). Letting $`t_w`$ be the number of tables serving $`w`$, $`T_\ast = \sum_w t_w`$ total tables, $`d \in [0, 1)`$ the discount, and $`\theta \gt -d`$ the concentration strength, we get

$$
P(w \mid h) = \frac{r_w - d \thinspace t_w + (\theta + d T_\ast) q(w)}{Z + \theta}.
$$

With one table per observed word type, $`t_w=\mathbf{1}[r_w\gt 0]`$. Each longer context $`u h`$ sends at most one observation of $`w`$ to $`h`$, regardless of how often $`u h w`$ occurs. Summing over left neighbors $`u`$ gives $`c^\ast(h w)`$. Setting $`\theta=0`$ gives the single-discount interpolated Kneser–Ney formula. The any-gram base keeps this counting rule and learns separate discounts for different count categories. Section 6 uses the same predictive equation to interpret the prefix cache weights.

### 1.3 The unbounded-order limit

Fix a nonempty history $`h`$. Let $`m`$ be the length of its longest matching suffix with at least one in-vocabulary successor, or zero if no nonempty suffix qualifies. For $`j\gt m`$ the row acts as the identity. Once $`n-1\gt m`$, the only possible raw-count layer lies beyond all active rows. Every remaining layer uses the same continuation counts and discounts for all larger orders. The base prediction therefore reaches its limit at a finite order:

$$
P^{[n]}(y\mid h)=P^{[\infty]}(y\mid h)=P_m(y), \qquad n\ge m+2.
$$

Here $`P_m`$ denotes the result of starting at $`P_0`$ and applying $`m`$ continuation rows. For `reads`, $`m=1`$ and the prediction stabilizes at order three. For `reads books`, the final word occurs only at document ends, so $`m=0`$ and the prediction stabilizes at order two. An empty history uses $`P_{\mathrm{emp}}`$ at every order.

This result concerns the **base model**. Section 3 describes how the implementation combines consecutive layers and limits very long products. The cache in Section 6 also uses matches in the current document.

## 2. Sharing discounts and fitting by leave-one-out likelihood

### 2.1 What makes a good discount?

Suppose a row has only one observed successor $`x`$, seen once. Write $`q`$ for the shorter-context distribution and $`d_1`$ for the singleton discount. The previous section gives

$$
P(x)=1-d_1+d_1 q(x), \qquad P(y)=d_1 q(y)\quad (y\ne x).
$$

A small $`d_1`$ favors another occurrence of $`x`$ in the next document. A large $`d_1`$ reduces the loss if another word follows instead. We can learn how often each outcome occurs by predicting each document in turn. A shared discount table lets this singleton benefit from the evidence in other rows.

For comparison, classical Modified Kneser–Ney can estimate discounts from a histogram of counts. Write $`n_{k,r}`$ for the number of order-$`k`$ entries with count $`r`$. Where the denominators are nonzero, Chen and Goodman give the estimate

$$
Y_k=\frac{n_{k,1}}{n_{k,1}+2 n_{k,2}},\qquad
D_{k,r}=r-(r+1)Y_k\frac{n_{k,r+1}}{n_{k,r}}\quad(r=1,2,3).
$$

In particular, $`D_{k,1}=Y_k`$ approaches one when doubletons are rare relative to singletons. Leave-one-out fitting evaluates the cost of predicting other documents directly. Both approaches support interpolated backoff; they use different evidence to determine the discounts.

### 2.2 From one row to the discount table

A separate discount for each context would leave rare contexts with little evidence from other documents. The model shares parameters along three axes. `lm.base_params` has shape `(7, 4, 3)` with zero-based indices.

| Axis | Groups in array order | Selected by |
| :--- | :--- | :--- |
| Order | 2, 3, 4, 5, 6, 7, 8 and above | The layer order $`k=j+1`$ |
| Row total | 1–4, 5–32, 33–256, 257 and above | The total $`Z`$ for the counts used by the layer |
| Successor count | 1, 2, 3 and above | The positive count $`r_y`$ of this successor |

For instance, at order two, the top row for `reads` has total 5 and `books` has count 3, selecting `base_params[0, 1, 2]`. At unbounded order the same row uses continuation counts. Its total is 3 and `books` has count 1, selecting `base_params[0, 0, 0]`. During LOO, choose the bins after exclusion. Orders eight and above share discounts but retain matches of their own lengths.

This gives $`7\times4\times3=84`$ parameters. Each cell in the figure below shows the three indices into `base_params.ravel()`. The two discounts above have indices 5 and 0, respectively. Write $`a=1,2,3`$ for the three successor count categories and $`b`$ for the row bin. Each parameter has bounds and a reference value:

$$
d_{k,b,a}\in [\eta,a-\eta], \qquad d^{(0)}_{k,b,a}=a/2, \qquad \eta=10^{-4}.
$$

The lower bound reserves positive backoff mass in each nonempty row. The upper bound retains positive direct mass for each observed successor. Starting from either unigram distribution, the base therefore assigns positive probability to every vocabulary token in real arithmetic. The bound margin $`\eta`$ has the same numerical value as the unigram smoothing constant $`\varepsilon`$ but serves a different purpose.

### 2.3 How do documents predict one another?

Collect the 84 parameters in $`\theta`$. To predict document $`d`$, define $`c`$ and $`c^\ast`$ on all the other documents, giving $`P^{(-d)}_\infty`$. For instance, after excluding document 4, `reads newspapers` still occurs in document 5, but its only left neighbor is `rarely`. All these predictions share the same $`\theta`$. In natural log units, the objective combines leave-one-out negative log likelihood with a quadratic penalty:

$$
\mathcal J(\theta) = -\sum_{d=1}^{N_{\mathrm{doc}}} \sum_{t=0}^{L_d - 1} \ln P_\infty^{(-d)}\bigl(w_{d,t} \mid w_{d,0:t};\thinspace \theta\bigr) + \frac{\mu}{2}\bigl\lVert\theta - \theta^{(0)}\bigr\rVert_2^2.
$$

Here $`\mu=10^{-4}`$, and $`\theta^{(0)}`$ collects the reference values above. If no leave-one-out prediction uses a bin, only the penalty constrains its parameter. `train_bits()` reports the prediction cost in bits: the first term divided by $`\ln 2`$, subject to the numerical clipping in §1.1.

**How does one row contribute to the gradient?** Fix the shorter-context distribution $`q`$. Let $`m_a`$ count the successors in category $`a`$, and let $`I_a(y)`$ indicate whether the target is in that category. Increasing the discount changes both the target's direct mass and the row's backoff mass:

$$
\frac{\partial P(y)}{\partial d_a}=\frac{m_a q(y)-I_a(y)}{Z}.
$$

In the continuation row for `reads`, the only singleton is `books`. Increasing its discount changes the probability of `books` at rate $`(q_0-1)/3`$ and that of `newspapers` at rate $`q_0/3`$. Each longer context multiplies this derivative by its own $`\gamma`$. If the same parameter occurs in several layers, sum their contributions. Finally, $`\mathrm d(-\ln P)=-\mathrm dP/P`$ converts probability derivatives to a loss gradient.

### 2.4 When does the envelope theorem apply?

A small example separates **parameter changes** from **loss changes**. Let $`s`$ describe a continuous change in the data and let $`a`$ be a scalar parameter. Consider

$$
J(a,s)=1+s+\tfrac12(a-s)^2.
$$

The optimum is $`a^\ast(s)=s`$. Starting at $`s=0`$, refitting increases the objective by $`s`$; freezing $`a=0`$ increases it by $`s+s^2/2`$. The parameters differ by $`s`$, yet the objectives differ by just $`s^2/2`$. The two curves on the right share a tangent at the origin.

![Left: discount groups from order two through eight and above. Right: objective changes with refitted and frozen parameters in a smooth example.](assets/loo_mle_envelope_en.svg)

More generally, let $`s`$ vary the data smoothly and let $`\theta^\ast(s)`$ be a differentiable path of local optima of the same objective $`J`$ with fixed box constraints. The chain rule gives

$$
\frac{\mathrm d}{\mathrm ds}J(\theta^\ast(s),s)
=\partial_s J(\theta^\ast(s),s)
+\nabla_\theta J(\theta^\ast(s),s)^\top\frac{\mathrm d\theta^\ast(s)}{\mathrm ds}.
$$

Interior coordinates have zero partial derivative by first-order optimality. Coordinates pinned to the same bound have zero parameter derivative. The last term therefore vanishes, so the frozen and refitted objectives have equal first derivatives. If both curves have bounded second derivatives locally, their difference is $`O(s^2)`$.

**Which objective are we scoring?** For the base model, $`J`$ can be the regularized LOO objective. At an interior solution the prediction term alone has gradient $`-\mu(\theta^\ast-\theta^{(0)})`$, which can leave a residual. Finite-order scoring, turning off LOO, and composing separately fitted extensions each require a fresh check of stationarity. A discrete edit may also change bins, alter successor sets, or trigger reclustering. [Replacement perturbation](perturbation_en.md) measures the approximation error and the effect of refitting separately.

### 2.5 Full-corpus objective and numerical solution

The objective sums over documents. Permuting the documents preserves each prefix, the counts in all other documents, and the total objective. Changing word order within a document or moving document boundaries changes the prediction problem. The solver uses the training token count $`N`$ to select a strategy:

| Base training size | Solution strategy |
| :--- | :--- |
| $`0\lt N\le 2{,}500{,}000`$ | Record the backoff layers after exclusion on a `PartTape` and reuse it for up to 30 box-constrained Newton iterations, with step-size checks and backtracking. |
| $`N\gt 2{,}500{,}000`$ | When starting from scratch, initialize on documents selected by content fingerprint. Stream the full corpus for the objective and gradient, simplifying the curvature contribution of less influential layers. A refit may start from existing discounts. |

Initialization compares a 64-bit content fingerprint to a threshold. Documents sharing a fingerprint are selected or skipped together. This makes selection independent of input position and requires no random draws. The final steps use the entire corpus. The finite iteration budget means that initialization, stopping criteria and floating-point reduction order can affect the solution.

**Reconstruct one row using learned discounts.** Section 1 used a constant discount to keep the arithmetic simple. Encode our five documents with `7` for `reads`, `8` for `books`, and `9` for `newspapers`. We can reconstruct the predicted probability of `books` after `reads` directly from the fitted parameters:

```python
import numpy as np
from any_gram import AnyGram

docs = [[u, 4, 5, 6, 7, y] for u, y in [(0, 8), (0, 8), (1, 8), (2, 9)]]
docs.append([3, 10, 7, 9])
with AnyGram().fit(docs) as lm:
    eps = 1e-4
    q = (1 - eps) / 14 + eps / 11
    d1, d2, _ = lm.base_params[0, 0]
    p = (1 - d1 + (d1 + d2) * q) / 3
    assert np.isclose(p, lm.ntp([7], order='inf')[8])
    print(f'{p:.6f}')  # 0.333305
```

## 3. Linear-space index & telescoping interval jumps

A stream of length $`M`$ has $`M(M+1)/2`$ nonempty substring intervals. The recursion in §1 seems to call for one row per distinct context. Start with a smaller question: what can `and reads`, `down and reads`, and `sits down and reads` share?

### 3.1 `endpos` equivalence classes

Concatenate all $`N_{\mathrm{doc}}`$ training documents with a reserved separator $`\mathrm{SEP} = V \notin \mathcal V`$ into one stream of length $`M = N + N_{\mathrm{doc}} + 1`$:

$$
T = \mathrm{SEP}\thinspace d_1\thinspace \mathrm{SEP}\thinspace d_2\thinspace \mathrm{SEP}\thinspace \cdots\thinspace d_{N_{\mathrm{doc}}}\thinspace \mathrm{SEP}.
$$

Index positions from 0, and let $`E(s) = \mathrm{endpos}(s)`$ be the set of ending positions of $`s`$ in $`T`$. On our 5-document corpus ($`M = 34`$):

| String $`s`$ | End-position set $`E(s)`$ | Raw count $`c(s)`$ |
| :--- | :--- | ---: |
| `reads` | 5, 12, 19, 26, 31 | 5 |
| `and reads` | 5, 12, 19, 26 | 4 |
| `down and reads` | 5, 12, 19, 26 | 4 |
| `sits down and reads` | 5, 12, 19, 26 | 4 |
| `Wang sits down and reads` | 5, 12 | 2 |

A suffix automaton (SAM) groups substrings with the same set of end positions into one state $`v`$. The diagram shifts each selected position one step to the right to get the end of the extended string. Positions 5, 12, and 19 are followed by `books`; position 26 is followed by `newspapers`.

![Three contexts share four end positions and raw successor counts, but the longest has different continuation counts.](assets/suffix_rows_en.svg)

Two properties explain why one set of transitions suffices:
- **Contiguous lengths**: Every member of state $`v`$ is a suffix of its longest string (length $`L_v = \mathrm{len}[v]`$). Dropping leftmost tokens can only enlarge $`E(s)`$; letting $`p(v) = \mathrm{link}[v]`$ be the parent state where $`E(s)`$ strictly enlarges for the first time ($`L_0 = 0`$), state $`v`$ covers the exact contiguous length interval $`L_{p(v)} \lt j \le L_v`$.
- **Identical right extensions**: Appending $`w`$ selects positions in $`E(s)`$ followed by $`w`$ and shifts them by $`+1`$, depending solely on $`E(s)`$ and $`w`$.

The illustrated state covers lengths 2, 3, and 4. Its parent is `reads` (length 1), since dropping `and` adds end position 31. For $`M\ge 3`$, a standard suffix automaton has at most $`2M-1`$ states and $`3M-4`$ transitions, giving a linear-size index. The last two columns raise a further question: **why can identical raw counts give different continuation counts?** Section 3.4 answers it by examining left neighbors.

### 3.2 From end positions to the reversed suffix tree

Reverse the stream: $`T^R[i]=T[M-1-i]`$. String $`s`$ ends at $`p`$ in $`T`$ exactly when $`s^R`$ starts at $`M-1-p`$ in $`T^R`$. Finding equal end-position sets thus amounts to finding **prefixes shared by the same set of reversed suffixes**.

Build a trie of the nonempty suffixes of the reversed stream, mark the end of each suffix, then compress paths with no intermediate branch or endpoint. Along a compressed edge, the set of covered suffixes stays fixed. It changes at a branch or a suffix endpoint. This is the duality between the suffix-link tree and the reversed suffix tree. In practice, lexicographically sorting the suffixes gives the suffix array $`\mathrm{SA}_R`$. Longest common prefix lengths (LCPs) of adjacent suffixes determine the branch depths. Each subtree covers a contiguous rank interval $`[l,r]`$:

| Forward SAM state $`v`$ | Reversed suffix tree $`\mathrm{ST}(T^R)`$ counterpart |
| :--- | :--- |
| Maximal string length $`L_v`$ | Root-to-node string depth |
| Raw frequency $`\mathrm{occ}[v]`$ | Number of suffixes in the interval, $`r-l+1`$ |
| Continuation count `cstar[v]` of the longest string | Number of distinct next symbols below the node. A suffix ending exactly here has no next symbol. |

A right neighbor after reversal is a left neighbor in the original stream. Thus $`\mathrm{SEP}`$ counts as a left neighbor at document starts. When predicting a successor, only vocabulary tokens receive mass. Subtract occurrences at document ends from the raw total for each nonempty context of vocabulary tokens, counting a missing transition as zero:

$$
Z_{\mathrm{raw}}(v) = \mathrm{occ}[v] - \mathrm{occ}\bigl[\mathrm{trans}(v, \mathrm{SEP})\bigr].
$$

Rare substrings can be represented by their positions. For a 32-bit index, let $`B`$ denote `leaf_base`. Lengths and frequencies refer to the training stream.

| State ID range | Representation | Where the information comes from |
| :--- | :--- | :--- |
| $`[0,n_{\mathrm{hot}})`$ | `FlatNode24` | Root and regular explicit nodes, each using 24 bytes for a suffix link, row statistics, and edge information. |
| $`[n_{\mathrm{hot}},n_{\mathrm{states}})`$ | `ColdNode12` | Explicit nodes whose lengths, frequencies, successor statistics, and other fields fit the narrow encoding. |
| $`[n_{\mathrm{states}},B)`$ | `Pair2` | Two occurrences. Store both end positions and read neighbors from the stream. |
| $`[B,B+M)`$ | `Leaf` | One occurrence. Encode end position $`p`$ as $`B+p`$ and read $`T[p+1]`$ when a successor exists. |

Strings occurring at least three times use explicit nodes. A 64-bit index uses 64-byte `FlatNode` entries and wider positions in `Pair2`. The vocabulary size and the range of destination IDs jointly determine whether edges use 5, 6, or 8 bytes. See [Implementation](implementation_en.md) for details.

### 3.3 How do reversed suffixes yield forward transitions?

Extending $`s\mapsto s w`$ on the right corresponds to extending $`s^R\mapsto w s^R`$ on the left, a Weiner link. We derive the transition from suffix-array ranks below. Readers interested in scoring can go directly to §3.4.

**Step 1: group ranks by successor.** Let the suffix at rank $`i`$ start at $`p=\mathrm{SA}_R[i]`$. Its forward end position is $`M-1-p`$. For $`p\gt 0`$, the forward successor is the token immediately before the reversed suffix:

$$
w=T[M-p]=T^R[p-1].
$$

This is the preceding-character operation of the Burrows–Wheeler transform (BWT), skipping $`p=0`$ to avoid wrapping around. Group ranks by $`w`$, preserving the order $`i_0\lt i_1\lt\cdots`$ within a bucket.

**Step 2: rank the left extensions.** Prepending $`w`$ to every suffix in a bucket preserves lexicographic order. Let $`B[w]`$ be the first rank of a suffix starting with $`w`$. Entry $`a`$ in the bucket, counted from zero, would ordinarily map to $`B[w]+a`$. One position must be skipped: the single-token suffix consisting of the final $`\mathrm{SEP}`$ cannot arise by prepending to a nonempty suffix. Writing its rank as $`r_{\mathrm{last}}`$ gives

$$
\mathrm{LF}(w,a)=B[w]+a+\mathbf{1}\bigl[w=\mathrm{SEP}\thinspace\land\thinspace B[w]+a\ge r_{\mathrm{last}}\bigr].
$$

The special rank and the bucket offsets suffice to compute this mapping during edge construction.

**Step 3: identify the destination.** Intersect the source node's suffix-array interval with the ranks in bucket $`w`$. An empty intersection means there is no edge. Otherwise the selected entries form a contiguous bucket range $`[a,b]`$:

- One entry: the unique end position after extension is $`M-\mathrm{SA}_R[i_a]`$.
- Two entries: store both end positions in `Pair2`.
- Three or more entries: the first and last extended suffixes determine the longest common prefix of the whole range. Their lowest common ancestor (LCA) in the reversed suffix tree is the destination.

A monotone stack maintains the relevant nodes and their common ancestors in rank order, forming a virtual tree. One virtual edge can span several source states. Those covering the same bucket range share a destination. The implementation climbs parent pointers for trees of depth at most 512 and uses heavy-light decomposition for deeper trees.

### 3.4 Non-longest-suffix lemma and shadow states

Return to the three contexts in §3.1. The continuation count depends on the left neighbors of the context **with its successor appended**. Changing the length of the context moves the position where we look for the left neighbor.

| Context | Left neighbors when followed by `books` | Left neighbors when followed by `newspapers` |
| :--- | :--- | :--- |
| `and reads` (len 2) | `down` | `down` |
| `down and reads` (len 3) | `sits` | `sits` |
| `sits down and reads` (len 4, maximal) | `Wang`, `Li` | `Zhou` |

Every live edge at non-maximal lengths has continuation count exactly 1; only the maximal string can exceed 1.

**Lemma (non-longest suffix).** Let $`s_j`$ be a length-$`j`$ substring in state $`v`$ with $`L_{p(v)} \lt j \lt L_v`$. Then every occurrence of $`s_j`$ has the exact same left neighbor, and for every $`w \in \mathcal V`$,

$$
c^\ast(s_j w) = \mathbf{1}\bigl[c(s_j w) \gt 0\bigr].
$$

**Proof.** Because $`j \lt L_v`$, state $`v`$ also contains a length-$`(j + 1)`$ string $`u s_j`$ with $`E(u s_j) = E(s_j)`$. Every occurrence of $`s_j`$ in $`T`$ is therefore immediately preceded by the same token $`u`$. Restricting to occurrences followed by $`w`$ selects a subset of $`E(s_j)`$, whose sole left neighbor remains $`u`$. Thus $`c^\ast(s_j w) = 1`$ whenever $`c(s_j w) \gt 0`$, and $`0`$ otherwise. Q.E.D.

Let $`A_v`$ be the set of vocabulary followers of state $`v`$ and $`g_v = |A_v|`$ its out-degree. At any non-maximal length with $`g_v \gt 0`$, the row total is $`g_v`$, every live edge has count 1, the row bin is $`b = \mathrm{rbin}(g_v)`$, and the discount sum is $`g_v d_{j+1, b, 1}`$. Canceling $`g_v`$ gives

$$
\gamma_j = d_{j+1, b, 1}, \qquad R_j(w) = \frac{1 - d_{j+1, b, 1}}{g_v}\thinspace \mathbf{1}[w \in A_v].
$$

This formula applies to continuation layers. Handle the raw-count top layer of a finite-order query separately.

**Counting left neighbors at the longest length.** Let $`s`$ have length $`j=L_v`$. To look up $`c^\ast(s w)`$, follow the edge labeled $`w`$. For an existing edge there are three cases:

| Destination | Computing $`c^\ast(s w)`$ |
| :--- | :--- |
| Explicit node $`u`$ | If $`j+1=L_u`$, read `cstar[u]`. If $`j+1\lt L_u`$, the lemma applied to the destination gives 1. |
| `Pair2` | Read $`T[p-j-1]`$ at each of the two end positions $`p`$ and count the distinct left neighbors. |
| `Leaf` | A within-document string with a single occurrence has one left neighbor, possibly the separator. |

`reads newspapers` ends at positions 27 and 32. Positions 25 and 30 contain `and` and `rarely`, so this `Pair2` gives a continuation count of **2**. Both occurrences of `Wang` start a document, so they share a left neighbor and the count is **1**.

**Backing off from rare matches.** The cursor tracks three lengths: the longest match $`l`$, the longest match occurring at least twice $`l_2`$, and the longest occurring at least three times $`l_3`$. From long to short the chain traverses a unique span $`(l_2,l]`$, a two-occurrence span $`(l_3,l_2]`$, then explicit suffix links. The shorter matches advance with the cursor as shadow states.

### 3.5 Affine composition and telescoping interval jumps

Writing each layer as an affine pair $`(R, \gamma)`$, composing a longer context $`(R_1, \gamma_1)`$ on top of a shorter context $`(R_2, \gamma_2)`$ obeys

$$
(R_1, \gamma_1) \circ (R_2, \gamma_2) = (R_1 + \gamma_1 R_2,\thinspace \gamma_1 \gamma_2),
$$

with empty rows acting as identity $`(0, 1)`$. Over a contiguous non-maximal interval $`j = a, \dots, b`$ of state $`v`$ ($`g_v \gt 0`$), let $`U_v(w) = \mathbf{1}[w \in A_v]/g_v`$ and $`d_j = d_{j+1, \mathrm{rbin}(g_v), 1}`$. Each layer satisfies $`P_j = (1 - d_j) U_v + d_j P_{j-1}`$; subtracting $`U_v`$ from both sides gives

$$
P_j - U_v = d_j (P_{j-1} - U_v).
$$

Iterating from $`a`$ to $`b`$ collapses the entire span into the **telescoping interval jump**:

$$
\boxed{P_b = (1 - \Pi_{a:b}) U_v + \Pi_{a:b} P_{a-1}}, \qquad \Pi_{a:b} = \prod_{j=a}^{b} d_j.
$$

**From identity to implementation.** The equation above follows exactly from the layer recursion. Shared discounts from order eight onward allow a short-range table, prefix products and tail powers to evaluate one product in $`O(1)`$ time. For an implicit span, `Discounts::product` uses up to 64 factors starting at the short end. Let this product be $`\widetilde\Pi`$. The resulting probability difference relative to the full product is exactly

$$
\widetilde P_b(w)-P_b(w)=(\widetilde\Pi-\Pi_{a:b})\bigl(P_{a-1}(w)-U_v(w)\bigr).
$$

The two computations agree on spans of up to 64 layers. For longer spans the capped product retains more mass from shorter contexts. For example, 100 factors of 0.99 give about 0.3660, versus 0.5256 for the first 64. This limit applies to **the interpolation weight of a single span**. The index still matches longer contexts.

**Worked calculation: from `reads` to `sits down and reads`.** Keeping half-count discounts at unbounded order, let $`p_j = P_j(\text{books})`$. From §1.2, $`p_1 = 1/6 + q_0/3`$. Lengths 2 and 3 form one non-maximal interval with $`g_v = 2`$ (`books`, `newspapers`) and combined product $`\Pi_{2:3} = 1/4`$. Length 4 is maximal with continuation counts `(2, 1)`, $`Z = 3`$, $`S_D = 1`$, $`\gamma_4 = 1/3`$, and $`R_4(\text{books}) = 1/2`$:

$$
\begin{aligned}
p_3 &= \Bigl(1 - \frac{1}{4}\Bigr)\cdot \frac{1}{2} + \frac{1}{4}\thinspace p_1 = \frac{3}{8} + \frac{1}{4}\thinspace p_1, \\
p_4 &= \frac{1}{2} + \frac{1}{3}\thinspace p_3 = \frac{23}{36} + \frac{1}{36}\thinspace q_0.
\end{aligned}
$$

With $`\varepsilon = 10^{-4}`$, $`P(\text{books})`$ rises from `0.1905` (after `reads` alone) to `0.6409`, while the cumulative backoff mass reaching the unigram base is $`b(h) = (1/3)(1/4)(1/3) = 1/36`$, which feeds directly into the prefix-cache gate in §6.

## 4. Multi-order queries, complexity, and `ntp` / `gen`

### 4.1 Where do space and time go?

Let $`M`$ be the stream length including separators and $`V`$ the vocabulary size. The number of suffix automaton states and transitions is $`O(M)`$. Root transitions and unigram distributions use $`O(V)`$ space. The **base index** therefore uses $`O(M+V)`$ space. Peak training memory also includes construction buffers and solver workspace.

| Operation | What determines the work? |
| :--- | :--- |
| Build the suffix array and LCPs | Prefix doubling takes at most $`O(\log M)`$ rounds, refining unresolved buckets in each round. Scans yield the LCPs and compressed tree. |
| Construct forward edges | Bucket the reversed suffixes and merge targets on virtual trees. On deep trees an LCA query takes $`O(\log S)`$ time for $`S`$ explicit nodes. |
| Fit discounts | Each evaluation visits token positions and compressed backoff layers. Small corpora can reuse recorded layers; large ones are processed in batches (§2.5). |
| Score an observed token with the base | Probe the target edge at each visited explicit node and process a constant number of low-frequency spans. For $`s`$ nodes of maximum degree $`D`$, binary edge searches cost $`O(s\log(2+D))`$. Counting a finite-order top row for the first time costs up to an additional $`O(D)`$. |
| Exclude a document | Each worker also needs a temporary table sized according to the nodes and edges touched by the document (§5). |

### 4.2 What can queries at different orders reuse?

All orders share the index and the discount table built by `fit()`. At finite order $`n\ge2`$, the top layer of length $`n-1`$ uses raw counts. Even when that length falls inside a compressed interval, the top layer has to be evaluated separately from the continuation layers.

When $`L_{p(v)}\lt n-1\le L_v`$, the top layer falls in the interval of node $`v`$. All lengths in this interval share the same raw counts. Let $`b_1,b_2,b_{3+}`$ count successors seen once, twice, and at least three times, respectively. Then

$$
S_D=b_1 d_1+b_2 d_2+b_{3+}d_{3+}.
$$

`raw_buckets` computes these three counts on demand and retains them for rows with many outgoing edges. Changing orders then only requires substituting the appropriate discounts. For LOO, move each affected successor to its new count bucket after removing the document, then select discounts using the remaining row total. The other successors retain their contributions to the bucket counts even when the row total crosses a bin boundary.

`bits()`, `train_bits()`, `bpb()`, and `train_bpb()` accept an order sequence. Repeated orders are evaluated once and the results retain the requested order. If the longest document has $`L`$ tokens, a prediction can use at most $`L-1`$ preceding tokens. Orders $`n\gt L`$ can therefore share a result: none reaches the raw-count layer. For example, if the longest document has five tokens, `bits(docs, order=[2, 6, 2, 'inf'])` needs just the order-two and unbounded totals to return four entries. On the training corpus, these high finite orders share a cache entry and the unbounded training total is stored separately.

### 4.3 From one candidate to a vocabulary distribution

For an observed token it suffices to look up its edges on the suffix chain. `ntp()` returns $`V`$ probabilities. To avoid traversing the same chain once per word, expand the recursion of §1. For a base prediction with $`m`$ layers, let $`A_j`$ be the mass passed down by the longer contexts:

$$
A_j=\prod_{i=j+1}^{m}\gamma_i,\qquad A_m=1,\qquad
P_m(w)=A_0 P_0(w)+\sum_{j=1}^{m} A_j R_j(w).
$$

All candidates share the $`A_j`$. Compute them from long contexts to short, write the scaled unigram distribution, then add $`A_j R_j(w)`$ along the outgoing edges of each active row. Given the prefix cursor, expanding the base takes $`O(V+s+E_h)`$ work for $`s`$ compressed steps and $`E_h`$ enumerated edges. The quantity $`A_0`$ is precisely $`b(h)`$ from §3.5.

`gen()` advances the cursor and optional prefix cache within a single call. After computing the next probability vector, temperature $`\tau=0`$ selects the smallest ID among the maximizers. Positive temperatures sample in proportion to $`P(w)^{1/\tau}`$. `seed` initializes the random number sequence.

## 5. Document-level leave-one-out (`loo=True`)

`Zhou` occurs only once, in document 4. When predicting `sits` after `Zhou`, an in-sample query can use the successor recorded from the very same position. Leave-one-out scoring asks: **How well do the other documents predict this one after its counts are removed?** We keep the learned parameters and vocabulary fixed while adjusting the statistics for each document.

### 5.1 `endpos` subset invariance and topological aggregation

Let $`P_e`$ be the stream index set occupied by document $`e`$ (length $`L_e`$). For any two substrings $`s_1, s_2`$ in the same repeated state $`v`$, $`E(s_1) = E(s_2)`$ immediately implies

$$
E_e(s_1) = E(s_1) \cap P_e = E(s_2) \cap P_e = E_e(s_2).
$$

Thus all within-document strings in a state also have equal counts inside $`e`$. After removing $`P_e`$, previously distinct states may have identical remaining positions. We can still use the original states separately and compute counts on the surviving positions.

**Aggregating from longer to shorter contexts.** As we scan the document, credit each position to its longest matching explicit node. Every suffix-link ancestor of that node also deserves the credit. Instead of walking the entire chain at each position, collect the touched nodes and ancestors, count their unprocessed children, then use a Kahn topological traversal:

1. Enqueue all nodes with no unprocessed children.
2. Pop a node and add its accumulated count to its parent. For finite-order raw counts also merge successor counts by token.
3. Decrement the parent's unprocessed child count, enqueuing the parent when it reaches zero.

Each node leaves the queue once and each parent edge carries one total. For a temporary tree of $`S_e`$ nodes, aggregating these totals takes $`O(S_e)`$ time. Merging successor statistics also depends on the edge entries processed. `ExclTable` records the following quantities as needed:

| Notation | Meaning |
| :--- | :--- |
| $`c_e(s)`$ | Occurrences of $`s`$ in $`e`$. If this equals $`c(s)`$, the string vanishes after exclusion. |
| $`c_e(s w)`$ | Occurrences of $`s`$ followed immediately by $`w`$ in $`e`$. |
| $`\sum_{w\in\mathcal V}c_e(s w)`$ | Occurrences in $`e`$ with an in-vocabulary successor, excluding the document end. |

For `Pair2` and `Leaf`, compare one or two end positions with the document interval. The unigram base needs only the token frequencies in this document.

### 5.2 When do we lose a left neighbor?

Raw counts subtract directly: $`c'(s)=c(s)-c_e(s)`$. A continuation count falls only when the **last joint occurrence** of a left neighbor and $`s`$ disappears. Let $`c_e(\mathrm{SEP}\thinspace s)`$ indicate whether $`s`$ is a prefix of $`e`$. Then

$$
\delta_e(s) = \sum_{u \in \mathcal V \cup \lbrace \mathrm{SEP} \rbrace} \mathbf{1}\bigl[c(u s) = c_e(u s) \gt 0\bigr], \qquad c^{\ast\prime}(s) = c^\ast(s) - \delta_e(s).
$$

Classify the left neighbor and the number of occurrences to get three update rules:

| Left neighbor $`u`$ | Condition for losing one distinct neighbor |
| :--- | :--- |
| Vocabulary token, $`c(u s)\ge 2`$ | Every occurrence of $`u s`$ lies in this document. Count the neighbor once however many occurrences are removed. |
| Vocabulary token, $`c(u s)=1`$ | The sole occurrence lies in this document, which can be checked by position. |
| Document separator | This document begins with $`s`$ and no other document does. |

For the first case, consider a corpus of `a b a b` and `c b`. Excluding the first document removes two occurrences of `a b` but only one left neighbor of `b`, namely `a`.

**Worked example.** Removing document 4 (`Zhou sits down and reads newspapers`) leaves `reads newspapers` alive in document 5, but its extension `and reads newspapers` occurs only in document 4 (Case 2), so left neighbor `and` vanishes and $`c^\ast(\text{reads newspapers})`$ drops from 2 to 1. Conversely, removing document 1 (`Wang sits down and reads books`) lowers $`c(\text{reads books})`$ from 3 to 2, yet `and reads books` still survives in documents 2 and 3, so $`c^\ast(\text{reads books})`$ stays 1.

### 5.3 Which discounts apply after exclusion?

**Subtract counts, then select bins.** Still excluding document 4, look at the two rows for `reads`:

| Counts for `books`, `newspapers` | Before | After | Row-total bin |
| :--- | :--- | :--- | :--- |
| Raw top layer at order two | `(3, 2)` | `(3, 1)` | 5 → 4, moving from the second bin to the first |
| Continuation layer at unbounded order | `(1, 2)` | `(1, 1)` | 3 → 2, staying in the first bin |

The raw count of `books` is still three, but its discount changes with the row. If $`m_1',m_2',m_3'`$ count the successors in the updated categories, select discounts using the new total $`Z'`$ and compute

$$
\gamma'=\frac{m_1' d_1'+m_2' d_2'+m_3' d_{3+}'}{Z'}\quad(Z'\gt0).
$$

For an empty row take $`\gamma'=1`$. At the unigram continuation base, removing document 4 eliminates the document-start link to `Zhou` and the pair `Zhou sits`, so the total falls from 14 to 12. The word `newspapers` still has one left neighbor, `reads`. Combining these steps, we can reconstruct the second-order LOO probability of the last token in document 4 using the fitted discounts:

```python
import numpy as np
from any_gram import AnyGram

docs = [[u, 4, 5, 6, 7, y] for u, y in [(0, 8), (0, 8), (1, 8), (2, 9)]]
docs.append([3, 10, 7, 9])
with AnyGram().fit(docs) as lm:
    d1, _, d3 = lm.base_params[0, 0]
    eps = 1e-4
    q = (1 - eps) / 12 + eps / 11
    p = (1 - d1 + (d1 + d3) * q) / 4
    costs = lm.bits([docs[3]], order=2, loo=True, token_wise=True)[0]
    assert np.isclose(-np.log2(p), costs[-1])
    print(f'{p:.6f}  {costs[-1]:.6f}')  # 0.249979  2.000120
```

**Document starts and duplicates.** Once a prefix of $`e`$ uniquely identifies a training document by its beginning, every longer prefix does too. `leaf_from` records the last index of the first such prefix. If none exists, the boundary can be treated as the document length. A duplicate or a longer document starting with all of $`e`$ can supply the same start-of-document neighbor. `loo=True` excludes one copy for a whole-document match. Identifying that match also requires checking the end boundary.

## 6. Document-prefix cache (`cache`)

After the prefix `reads books reads`, the longest suffix found by the base is `reads`. In this document, however, we have already seen `books` follow `reads` once. `cache=True` brings this local evidence into the prediction.

**Predict, then update.** When predicting $`w_i`$, the cache contains only $`w_{0:i}`$ from the current document. Use the global distribution for the first token, update the counts after every observation, and reset at the next document. With `loo=True`, one copy of the document is excluded from the training statistics. Tokens already read in this document remain available.

### 6.1 Causal two-tier structure and 16-parameter encoding map

**Two kinds of counts.** Let $`d`$ denote match depth. Depth zero counts tokens in the current prefix. At depth $`d\ge1`$, look for earlier occurrences of the last $`d`$ tokens in the same document, counting only those whose successor has already been observed. Let $`c(y)`$ count successor $`y`$, $`Z`$ count all successors, and $`U`$ count distinct successors. For `reads books reads`:

| Depth | Context | Observed successors and counts | $`Z`$ | $`U`$ |
| ---: | :--- | :--- | ---: | ---: |
| 0 | Empty | `reads` twice, `books` once | 3 | 2 |
| 1 | `reads` | `books` once | 1 | 1 |
| 2 | `books reads` | None | 0 | 0 |

**One update rule.** Write $`p`$ for the incoming distribution, initially the global prediction $`p_{\mathrm{glob}}`$. Set $`b=\max(b_{\mathrm{glob}},10^{-12})`$, where $`b_{\mathrm{glob}}`$ is the mass reaching the unigram base in §4.3, or one at order one. All cache layers at a given position share this $`b`$. Choose parameter group $`r`$ by depth and set $`f_r=\alpha_r b^{\beta_r}`$.

- The unigram layer uses $`U_{\mathrm{eff}}=U+u_0`$ and no recency bonus ($`a=0`$).
- Suffix layers use $`U_{\mathrm{eff}}=U`$. With $`U\ge2`$, give the most recent successor $`y_{\mathrm{last}}`$ an additional $`a=\eta`$ votes. With just one successor type, set $`a=0`$.

For a nonempty row, $`M`$ is the discounted mass, $`q`$ the local distribution, and $`k`$ the fraction of the input distribution retained:

$$
\begin{aligned}
M &= Z-\delta_r U+a, \\
q(y) &= \frac{\max(c(y)-\delta_r,0)+a\thinspace\mathbf{1}[y=y_{\mathrm{last}}]}{M}, \\
k &= \frac{U_{\mathrm{eff}}}{U_{\mathrm{eff}}+f_r M}, \\
p'(y)&=k p(y)+(1-k)q(y).
\end{aligned}
$$

Skip empty rows. Holding the local counts fixed, a smaller $`b`$ gives a larger $`k`$, so the cache intervenes less. The backoff mass measures how much the global model relies on shorter contexts.

**From short to long.** Depth zero gives $`p_{\mathrm{uni}}`$. Apply matched suffix rows in increasing depth to obtain $`p_{\mathrm{suf}}`$. The depth limit is $`\min(i,64,n-1)`$, or $`\min(i,64)`$ at unbounded order. A compressed trie looks up contexts from right to left. If $`m`$ consecutive depths share a row and a parameter group, the repeated update is equivalent to replacing $`k`$ by $`K=k^m`$.

Whenever a suffix matches, reserve some mass for the unigram prediction:

$$
P_{\mathrm{cache}}=\varepsilon_f p_{\mathrm{uni}}+(1-\varepsilon_f)p_{\mathrm{suf}}.
$$

With no suffix match, return $`p_{\mathrm{uni}}`$ directly. This lets even an order-one query use prefix token frequencies.

**Parameter reference.** `cache_params` returns 16 optimization coordinates. Write $`\sigma(x)=1/(1+e^{-x})`$ and $`\mathrm{pos\_exp}(x)=\exp(\min(12,\max(-12,x)))`$. The solver constrains the coordinates to $`[-10,10]`$.

| Parameter index | Symbol | Encoding & range | Layer / role |
| :--- | :--- | :--- | :--- |
| $`\theta_0, \theta_1, \theta_2`$ | $`\alpha_0, \beta_0, \delta_0`$ | $`\mathrm{pos\_exp}(\theta_0)`$, $`2\sigma(\theta_1) \in (0, 2)`$, $`0.999\sigma(\theta_2) \in (0, 0.999)`$ | Bin 0 document unigram gate & discount |
| $`\theta_3, \theta_4, \theta_5`$ | $`\alpha_1, \beta_1, \delta_1`$ | Same | Bin 1 suffix depth $`d = 1`$ |
| $`\theta_6, \theta_7, \theta_8`$ | $`\alpha_2, \beta_2, \delta_2`$ | Same | Bin 2 suffix depth $`d = 2`$ |
| $`\theta_9, \theta_{10}, \theta_{11}`$ | $`\alpha_3, \beta_3, \delta_3`$ | Same | Bin 3 suffix depth $`d \in [3, 5]`$ |
| $`\theta_{12}`$ | $`\alpha_4`$ | $`\mathrm{pos\_exp}(\theta_{12})`$ (shares $`\beta_4 = \beta_3,\thinspace \delta_4 = \delta_3`$) | Bin 4 suffix depth $`d \in [6, 64]`$ |
| $`\theta_{13}`$ | $`\varepsilon_f`$ | $`0.5\sigma(\theta_{13}) \in (0, 0.5)`$ | Unigram floor weight when a suffix matches |
| $`\theta_{14}`$ | $`u_0`$ | $`\mathrm{pos\_exp}(\theta_{14})`$ | Bin 0 diversity offset $`U_{\mathrm{eff}} = U_0 + u_0`$ |
| $`\theta_{15}`$ | $`\eta`$ | $`\mathrm{pos\_exp}(\theta_{15})`$ | Suffix recency bonus (active when $`U \ge 2`$) |

**Why does this normalize?** Since $`0\lt\delta_r\lt1`$, exactly $`U`$ positive counts each lose $`\delta_r`$. At most one successor receives the bonus. The numerators sum to $`M`$, so $`q`$ is a probability distribution. Each layer and the final blend preserve normalization by convex combination.

### 6.2 Worked example: predicting `books` after `reads books reads`

Start with the hand calculation in §1.2: discount every positive count by $`1/2`$, giving $`p_{\mathrm{glob}}\approx0.1905`$ and $`b=1/3`$. For simple arithmetic, take $`\alpha_0=1`$, $`\alpha_1=3`$, $`\beta_0=\beta_1=1`$, $`\delta_0=\delta_1=1/2`$, $`u_0=1`$, and $`\varepsilon_f=0.1`$.

| Update | Quantities | Probability of `books` |
| :--- | :--- | :--- |
| Unigram | $`M=2,\thinspace U_{\mathrm{eff}}=3,\thinspace q=1/4,\thinspace k=9/11`$ | $`(9p_{\mathrm{glob}}+2/4)/11\approx0.2013`$ |
| Suffix `reads` | $`M=1/2,\thinspace U=1,\thinspace q=1,\thinspace k=2/3`$ | $`(2p_{\mathrm{uni}}+1)/3\approx0.4675`$ |
| Final blend | 10% unigram, 90% suffix | $`0.4409`$ |

**Using fitted parameters.** Return to the five documents of §2.5. The global continuation counts after `reads` are `(1, 2)`, so the backoff mass is the sum of the two discounts divided by three. The local suffix has only one observed successor, so the bonus is zero.

```python
import numpy as np
from any_gram import AnyGram


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


docs = [[u, 4, 5, 6, 7, y] for u, y in [(0, 8), (0, 8), (1, 8), (2, 9)]]
docs.append([3, 10, 7, 9])
with AnyGram().fit(docs) as lm:
    prefix = [7, 8, 7]
    p = lm.ntp(prefix)[8]
    b = lm.base_params[0, 0, :2].sum() / 3
    t = lm.cache_params
    a0, a1 = np.exp(t[[0, 3]])
    b0, b1 = 2 * sigmoid(t[[1, 4]])
    d0, d1 = 0.999 * sigmoid(t[[2, 5]])
    floor, offset = 0.5 * sigmoid(t[13]), np.exp(t[14])

    mass = 3 - 2 * d0
    k0 = (2 + offset) / (2 + offset + a0 * b**b0 * mass)
    uni = k0 * p + (1 - k0) * (1 - d0) / mass
    k1 = 1 / (1 + a1 * b**b1 * (1 - d1))
    suffix = k1 * uni + (1 - k1)
    final = floor * uni + (1 - floor) * suffix
    assert abs(final - lm.ntp(prefix, cache=True)[8]) < 1e-12
    print(f'{p:.7f}  {final:.7f}')  # 0.3333048  0.3333214
```

The two probabilities are close. The learned backoff mass is about $`6.67\times10^{-5}`$, giving the local observations little weight in this case.

**Connection to the Pitman–Yor predictive distribution.** With the recency bonus set to zero, the update becomes

$$
p'(y)=\frac{\max(c(y)-\delta_r,0)+(U_{\mathrm{eff}}/f_r)p(y)}{Z-\delta_r U+U_{\mathrm{eff}}/f_r}.
$$

Compare the one-table-per-type expression in §1.2 with concentration $`U_{\mathrm{eff}}/f_r-\delta_r U`$. The correspondence is algebraic: this value depends on the data and can lie outside the domain allowed by a Pitman–Yor process. The recency bonus changes the numerator of the latest successor directly.

### 6.3 Fitting the cache weights

Hold the base fixed and exclude each training document in turn. At each position, use its global probability, backoff mass and the prefix counts available at that point. The objective sums prediction costs in bits and adds $`10^{-3}\lVert\theta\rVert_2^2/2`$. On first use, the solver reuses intermediate results as follows:

- For up to two million training tokens, record the computation for all documents and reuse it across iterations. The records store global probabilities and log backoff masses in single precision, flooring stored probabilities at $`10^{-35}`$.
- On larger corpora, initialize on roughly two million tokens selected by whole fingerprint groups and then update on the full corpus. If whole groups exceed four million tokens, go directly to the full-corpus solver.

Both paths use box-constrained Levenberg–Marquardt iterations. All orders can reuse the same parameters with word classes on or off.

## 7. Word-class modeling (`cls`)

Backing off from `Shenzhen ’s` to `’s` loses the name of the city. Suppose `Beijing ’s subway` and `Shanghai ’s subway` occur in training. Can we borrow that evidence if the model assigns these cities to the same class?

Write the context as $`x h`$. When backing off to $`h`$, **word-class modeling** retains the literal tokens of $`h`$ and represents the preceding token by its class $`g(x)`$. These classes reflect similarities in successor distributions. First we derive the grouping criterion, then we examine when a class row can affect a prediction.

### 7.1 Why group only the left neighbors?

Let $`g(w)`$ denote the class of word $`w`$. The classical bigram class model of Brown et al. (1992) predicts the next class from the previous class and then emits a word from that class:

$$
P_{\mathrm{B}}(y \mid x) = P\bigl(g(y) \mid g(x)\bigr)\thinspace P\bigl(y \mid g(y)\bigr).
$$

In the long-text limit, maximum likelihood in this model is related to maximizing the mutual information between classes, $`I(g(X);g(Y))`$; see [Brown et al. (1992)](https://aclanthology.org/J92-4003/). In the formula above, if `subway` and `bus` belong to the same class, their odds depend only on the second factor, independently of the preceding class.

The any-gram model retains the token ID of the successor $`Y`$ and measures grouping quality by the one-sided mutual information $`I(g(X);Y)`$. Give each distinct within-document bigram $`(x,y)`$ one vote across the whole training corpus. Evaluating all terms under the **same empirical distribution** of votes, the chain rule gives

$$
I\bigl(g(X); Y\bigr) = I\bigl(g(X); g(Y)\bigr) + I\bigl(g(X); Y \mid g(Y)\bigr).
$$

The second term captures precisely the extra information that the predecessor's class provides for **choosing among words inside the next class**. Since $`H(Y)`$ is fixed, maximizing $`I(g(X); Y)`$ is equivalent to minimizing conditional entropy $`H\bigl(Y \mid g(X)\bigr)`$.

### 7.2 From mutual information to hierarchical classes

**Moving a word.** Let $`C_a(y)`$ count the votes from class $`a`$ to successor $`y`$, $`Z_a=\sum_y C_a(y)`$, and $`Z=\sum_a Z_a`$. Define $`\phi(u)=u\ln u`$ with $`\phi(0)=0`$. When at least one bigram exists, the conditional entropy is

$$
Z H(Y\mid g(X))=\sum_a\phi(Z_a)-\sum_{a,y}\phi(C_a(y)).
$$

Moving one word changes only two class totals and the entries for its successors. As $`Z`$ is fixed for the corpus, we can compare moves directly using the change in the right-hand side.

**Building up to 256 fine classes.**

1. Sort words with successors by decreasing distinct successor count, breaking ties by increasing ID. On the first pass, seed one coarse class per word for up to 64 words, then assign the rest greedily. On the second pass, consider removing each word and putting it back into each candidate class. Choose the lowest conditional entropy. Words with no successors use label 0. This is a finite greedy search.
2. For each coarse class with $`m\ge4`$ members that have successors, apply the same procedure within the class, starting with $`\min(4,\lfloor m/2\rfloor)`$ subclasses. The number retained depends on the partition. The notation “256 → 64” describes the direction of backoff from fine to coarse classes.
3. The coarse class count must be strictly between one and the vocabulary size for class prediction to be active. When the fine count is strictly between the coarse count and the vocabulary size, `cls_labels` encodes $`4\cdot\mathrm{coarse}(x)+\mathrm{sub}(x)`$. Otherwise it stores coarse labels. The interpretation of a label thus depends on the hierarchy in use.

**Retaining the literal context.** At the bottom, $`h`$ is empty and the votes are the bigram counts defined above. For nonempty $`h`$, hold its tokens fixed and pool only the left neighbors that share a class. Suppressing the dependence on $`h`$, write

$$
C_a(y) = \bigl|\lbrace x' : g(x') = a,\thinspace c(x' h y) \gt 0 \rbrace\bigr|, \qquad Z_a = \sum_{y \in \mathcal V} C_a(y), \qquad U_a = \bigl|\lbrace y \in \mathcal V : C_a(y) \gt 0 \rbrace\bigr|.
$$

Ten occurrences of `Beijing ’s subway` and one of `Shanghai ’s subway` still give only two votes to `subway` from these cities. The separator has no word class. During LOO scoring the vote for $`x' h y`$ disappears only when no occurrence survives. Class assignments and the selection of rows remain fixed during scoring.

**Which higher-order rows are worth storing?** The bottom layer counts all successors by class. At higher orders, only selected explicit continuation rows are stored. For stream length $`M`$ from §3, set a cost threshold $`C=\ln(32M)`$. First screen for non-inline nodes with continuation total at least $`\lfloor e C\rfloor+1`$, then require at least as many eligible votes. For a candidate row, estimate the sum of log gains against a reference distribution when holding out one vote at a time. Keep the row if the sum exceeds $`C`$. Coarse rows use all left neighbors as the reference. Fine rows use their retained coarse row when available. This screening selects sparse rows; continuous weights still use document-level exclusion.

### 7.3 Which parameters are shared across layers?

`cls_params` holds 24 coordinates constrained to $`[-10,10]`$ during optimization. The table gives indices in the order $`(d,\rho,\alpha,\kappa,\beta,\tau)`$. Decode the corresponding coordinate $`t`$ as $`0.01+0.98\sigma(t)`$ for the discount, $`e^t`$ for each of the three positive coefficients, $`2\sigma(t)`$ for the diversity exponent, and $`2\tanh(t/2)`$ for the backoff adjustment.

| Regime | Level & granularity | Parameter indices $`(d, \rho, \alpha, \kappa, \beta, \tau)`$ | Sharing & freezing rules |
| :--- | :--- | :--- | :--- |
| `reg[0]` | `root_c` ($`h = \emptyset`$, coarse) | `(0, 1, 2, 3, 4, —)` | Bottom level has no $`\tau`$ modulation |
| `reg[1]` | `k1_c` ($`\vert h \vert = 1`$, coarse) | `(5, 6, 7, 8, 9, 10)` | Full 6 independent parameters |
| `reg[2]` | `k2+_c` ($`\vert h \vert \ge 2`$, coarse) | `(11, 12, 13, 14, 9, 15)` | Shares $`\beta`$ (index 9) with `k1_c` |
| `reg[3]` | `root_f` ($`h = \emptyset`$, fine) | `(16, 17, 18, 19, 4, —)` | Shares $`\beta`$ (index 4) with `root_c`; auto-frozen if no fine sub-classes exist |
| `reg[4]` | `k1+_f` ($`\vert h \vert \ge 1`$, fine) | `(20, 21, 7, 22, 9, 23)` | Shares $`\alpha`$ (7) and $`\beta`$ (9); auto-frozen if no fine sub-classes exist |

Coordinates 0–4 serve the bottom coarse layer. Higher coarse rows (5–15), the fine bottom layer (16–19), and higher fine rows (20–23) activate their coordinates according to the available rows and levels. With the base, labels, and row selection fixed, the solver fits active coordinates using unbounded-order document-level LOO bits plus a quadratic penalty. Its coefficient matches the cache penalty, with the initial class vector as reference.

### 7.4 Class distributions and backoff weights

**Measuring shared evidence.** In a row of $`Z`$ votes for $`U`$ distinct successors, setting aside the first vote for each leaves $`E=Z-U`$ votes. They represent repeated support for the same successor from different left neighbors. For a missing row or $`E=0`$, set the mixing weight $`\lambda=0`$ and skip the row. Otherwise define

$$
\lambda = \frac{E}{(1 + \rho) E + \alpha + \kappa U^\beta}, \qquad Q(y) = \frac{\max(C(y) - d,\thinspace 0)}{Z - d U}.
$$

Since $`0\lt d\lt1`$ and exactly $`U`$ counts are positive, the numerators in $`Q`$ sum to $`Z-dU`$. The denominator term $`(1+\rho)E`$ keeps $`\lambda`$ below one. The term $`\alpha+\kappa U^\beta`$ reduces the class weight when evidence is sparse.

**Bottom layer.** Use subscripts $`c,f`$ for coarse and fine classes. Given an input distribution $`p`$, mix in the coarse distribution first and the fine distribution second. Write this as an operator:

$$
\mathcal M(p)=(1-\lambda_f)\bigl[(1-\lambda_c)p+\lambda_c Q_c\bigr]+\lambda_f Q_f.
$$

For document starts and order-one queries use the empirical unigram distribution directly. Elsewhere take the previous token as $`x`$ and replace the continuation unigram base by $`\mathcal M(P_0)`$. Each use of $`\mathcal M`$ takes the distributions and weights of its own context.

**Worked example: predicting `sits` after `Zhou`.** In our five documents, `sits` is the only successor of `Wang`, `Li`, and `Zhou`. The three IDs share a coarse class. The bottom row has $`Z=3`$ votes and $`U=1`$ distinct successor, giving $`E=2`$ and $`Q(\text{sits})=1`$. Mix the base distribution first, then apply the singleton continuation row for `Zhou`:

```python
import numpy as np
from any_gram import AnyGram

docs = [[u, 4, 5, 6, 7, y] for u, y in [(0, 8), (0, 8), (1, 8), (2, 9)]]
docs.append([3, 10, 7, 9])
with AnyGram().fit(docs) as lm:
    labels = lm.cls_labels
    assert labels[0] == labels[1] == labels[2]
    rho, alpha, kappa = np.exp(lm.cls_params[1:4])
    weight = 2 / (2 * (1 + rho) + alpha + kappa)
    eps = 1e-4
    q = (1 - eps) * 3 / 14 + eps / 11
    bottom = (1 - weight) * q + weight
    d1 = lm.base_params[0, 0, 0]
    p = 1 - d1 + d1 * bottom
    assert abs(p - lm.ntp([2], cls=True)[4]) < 1e-12
    print(f'{lm.ntp([2])[4]:.7f}  {p:.7f}')  # 0.9999214  0.9999997
```

**Higher layers.** When backing off from $`x h`$ to nonempty $`h`$, a selected class row can change both where the direct mass goes and how much mass passes to shorter contexts. This applies to explicit continuation layers. The finite-order raw top layer follows §1.2.

Suppose the layer has direct mass $`R(y)`$ and backoff weight $`\gamma\lt1`$. The direct mass sums to $`1-\gamma`$, so divide by this amount before mixing. Set $`u=\tau_c\lambda_c+\tau_f\lambda_f`$. Then

$$
\begin{aligned}
\tilde R &= \mathcal M\left(\frac{R}{1-\gamma}\right), \\
\gamma' &= \frac{\gamma}{\gamma+(1-\gamma)e^u}, \\
P_{\mathrm{out}}(y)&=(1-\gamma')\tilde R(y)+\gamma' P_{\mathrm{low}}(y).
\end{aligned}
$$

The operator $`\mathcal M`$ preserves normalization. Thus $`\tilde R`$ is a probability distribution, and the final line is another convex combination. Expressing the change in terms of odds gives

$$
\frac{1-\gamma'}{\gamma'}=e^u\frac{1-\gamma}{\gamma}.
$$

Positive $`u`$ favors the current layer over shorter contexts; negative $`u`$ increases backoff. When both class weights are zero we recover the ordinary word layer. The implementation also uses the word layer for $`\gamma\ge1-10^{-15}`$ to avoid division by a tiny number.

### 7.5 How do word classes and the prefix cache interact?

![Word classes operate inside the global chain. The prefix cache uses both the resulting distribution and the backoff mass.](assets/three_tier_flow_en.svg)

The two extensions are fitted separately on top of the fitted base. At prediction time word classes adjust the bottom distribution and selected backoff weights inside the global chain. The prefix cache then receives the global distribution $`p_{\mathrm{glob}}`$ and the product of backoff weights $`b_{\mathrm{glob}}`$. This product includes the adjusted $`\gamma'`$ at higher layers. The bottom class mixtures are already part of the base distribution, so their $`1-\lambda`$ factors do not enter $`b_{\mathrm{glob}}`$.

The switches are independent, but their effects can interact. Compare all four configurations with fixed tokenization, document boundaries, and query order. See [Benchmarks](benchmarks_en.md).

## 8. Verification protocol & references

### Checking the formulas

The examples in §§2, 5, 6, and 7 reconstruct a base, leave-one-out, prefix-cache, and word-class prediction from the public parameters. The [test suite](../tests/test_any_gram.py) checks three related questions:

| Question | Test and criterion |
| :--- | :--- |
| Do token costs agree with next-token predictions? | `test_ntp_four_quadrants_exactness` enumerates the vocabulary and compares the last token cost against `ntp`. It allows at most $`10^{-12}`$ bits of discrepancy and $`10^{-13}`$ error in the sum of probabilities. |
| What happens when documents are reordered? | `test_order_invariance_base_cache_and_cls` compares three permutations, checking labels element by element and testing parameters and held-out total bits to numerical tolerances. |
| Do the class-model LOO interfaces agree? | `test_cls_loo_replace_saveload_and_class_section_tamper` compares `train_bits()`, `bits(docs, loo=True)`, and the sum of per-token costs. It also checks results after saving and reloading. |

These checks compare different paths through the same model. Editing the corpus and refitting introduces a different comparison; see [Perturbation](perturbation_en.md) and [Testing](../tests/README_en.md).

### References

1. Stanley F. Chen and Joshua Goodman. *An Empirical Study of Smoothing Techniques for Language Modeling*. Harvard University, Technical Report TR-10-98, 1998. (§§1–2: Interpolated Modified Kneser–Ney, continuation counts, and three-tier discounting)
2. A. Blumer, J. Blumer, D. Haussler, A. Ehrenfeucht, M. T. Chen, and J. Seiferas. *The Smallest Automaton Recognizing the Subwords of a Text*. Theoretical Computer Science 40, 1985, pp. 31–55. (§3: Suffix automaton `endpos` equivalence classes and reversed-suffix-tree duality)
3. Yee Whye Teh. [*A Hierarchical Bayesian Language Model Based On Pitman-Yor Processes*](https://aclanthology.org/P06-1124/). COLING–ACL 2006, pp. 985–992. (§§1, 6: Hierarchical Pitman–Yor predictive distribution and the one-table-per-type approximation)
4. Peter F. Brown, Vincent J. Della Pietra, Peter V. deSouza, Jenifer C. Lai, and Robert L. Mercer. [*Class-Based n-gram Models of Natural Language*](https://aclanthology.org/J92-4003/). Computational Linguistics 18(4), 1992, pp. 467–480. (§7: Class-based n-grams, mutual-information objective, and word-class interpolation)
