[Home](../README_en.md) · [Guide](guide_en.md) · **Algorithm** · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Tools](../tools/README_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](algorithm.md)

# Mathematical foundations of any-order language modeling

After `reads`, which token is more likely: `books` or `newspapers`? The pair `reads books` may occur more often even though a wider variety of tokens precede `reads newspapers`. The base model in any-gram uses interpolated Modified Kneser–Ney (MKN) smoothing to draw on both kinds of evidence. It starts with a unigram distribution and works through suffixes from shortest to longest. With `cache=True`, the document-prefix cache also draws on token frequencies and patterns observed so far in the current document.

In this **hierarchical gated model**, 408 parameters control how much weight each layer receives. In a single leave-one-document-out (LOO) pass, `fit()` collects statistics for two objectives. The unbounded-order objective jointly calibrates 84 base gates and 313 higher-order cache gates. The unigram objective calibrates the other 11 cache gates separately. **One-pass stationary calibration** starts at the prior modes and takes one projected fixed-point step derived from the stationarity equations. All query orders share the index and the fitted parameters.

| Reading path | Questions |
| :--- | :--- |
| [1. Interpolated backoff](#1-any-order-interpolated-backoff) · [2. Gated model and calibration](#2-hierarchical-gated-model-and-one-pass-stationary-calibration) | Why does query order affect prediction? How do token gradients update all 408 gates together? |
| [3. Suffix index](#3-linear-space-index--telescoping-interval-jumps) · [4. Queries](#4-multi-order-queries-complexity-and-ntp--gen) · [5. Document exclusion](#5-document-level-leave-one-out) | Which rows can we combine? How do we reuse the index, compute a full distribution, and exclude a document? |
| [6. Document-prefix cache](#6-document-prefix-cache-cache) · [7. Checks and references](#7-verification-protocol--references) | How does local evidence affect predictions and gradients? How can we check the numbers? |

## 1. Any-order interpolated backoff

### 1.1 Conditional probabilities and prediction loss

A tokenizer represents each token by an ID in a vocabulary $`\mathcal V = \lbrace 0, 1, \dots, V - 1 \rbrace`$ of size $`V`$. Write a document of length $`L`$ as $`w_0, \dots, w_{L-1}`$. When predicting $`w_t`$, we have already read the prefix $`h = w_{0:t}`$, where the slice excludes its right endpoint. For fixed training statistics and model parameters, the chain rule gives

$$
P(w_{0:L}) = \prod_{t=0}^{L-1} P(w_t \mid w_{0:t}).
$$

This product gives the probability of observing the first $`L`$ tokens in sequence. To include the probability of the document ending there, append an end token. Each document starts with an empty prefix.

Let $`h_j = w_{t-j:t}`$ be the length-$`j`$ suffix of the prefix, with $`h_0`$ empty. The **query order** $`n`$ limits how far back the base model looks. The **context length** $`j`$ counts the tokens used by a particular layer. Appending a candidate token $`y`$ gives a sequence $`h_j y`$ of **order** $`k=j+1`$. For example, an order-six query can look back five tokens. Its two-token context still calls for trigram statistics.

If the model assigns probability $`p`$ to the observed token, the prediction costs $`-\log_2 p`$ bits. For example, $`p=1/4`$ costs two bits. When reporting bit costs, the implementation floors the argument of the logarithm at $`10^{-300}`$ and clips small negative costs due to rounding to zero. Write $`\ell`$ for the cost per token and $`\mathcal L`$ for the total across documents:

$$
\ell(P) = \max\Bigl(0,\thinspace -\log_2 \max\bigl(P,\thinspace 10^{-300}\bigr)\Bigr), \qquad \mathcal L = \sum_{d} \sum_{t=0}^{L_d - 1} \ell\bigl(P(w_{d,t} \mid w_{d,0:t})\bigr).
$$

Let $`N_{\mathrm{eval}}`$ count tokens in the evaluation set and $`N_{\mathrm{bytes}}`$ count bytes before tokenization. For positive denominators, perplexity (PPL) and bits per byte (BPB) are

$$
\mathrm{PPL} = 2^{\mathcal L / N_{\mathrm{eval}}}, \qquad \mathrm{BPB} = \frac{\mathcal L}{N_{\mathrm{bytes}}}.
$$

Use `ppl()` to compare models under the same tokenization. The byte denominator in `bpb()` and `train_bpb()` also lets us compare different tokenizations of the same data. Keep document boundaries and the evaluation protocol fixed. Lower values are better for both metrics.

#### Example corpus

We will follow the prediction after `reads` throughout this example. The five documents contain 28 tokens of 11 distinct types. Spaces mark token boundaries. Documents 1 and 2 are identical and count separately.

| Doc | Token sequence |
| :---: | :--- |
| 1 | `Wang sits down and reads books` |
| 2 | `Wang sits down and reads books` |
| 3 | `Li sits down and reads books` |
| 4 | `Zhou sits down and reads newspapers` |
| 5 | `Chen rarely reads newspapers` |

Let $`c(s)`$ count occurrences of a nonempty string $`s`$ within training documents, allowing overlaps. After `reads`, we observe `books` three times and `newspapers` twice. Their relative frequencies are $`3/5`$ and $`2/5`$. Yet the only occurrence of `Chen` is followed by `rarely`. Applied to `Chen reads newspapers`, the same estimator assigns zero probability to `reads`, giving the sequence infinite cost before the probability floor is applied.

The corpus contains five occurrences of `reads`. How can we use that evidence in an unseen combination? Interpolation does this in two steps: discount the counts of observed successors, then redistribute the reserved mass over the vocabulary according to a shorter-context distribution.

### 1.2 Raw counts, continuation counts, and interpolation

Interpolated MKN (Chen & Goodman, 1998) uses two counts to answer different questions. At the requested order, how often does $`y`$ follow $`h_j`$? At a backoff order, how many distinct tokens precede $`h_j y`$? The first question calls for the raw count $`c`$, the second for the **continuation count**:

$$
c^\ast(s) = \bigl|\lbrace u \in \mathcal V \cup \lbrace \mathrm{SEP} \rbrace : c(u s) \gt 0 \rbrace\bigr|.
$$

Here $`u s`$ denotes $`s`$ with $`u`$ prepended. Define $`c(\mathrm{SEP}\thinspace s)`$ as the number of documents that begin with $`s`$. The separator $`\mathrm{SEP}`$ therefore contributes just one distinct left neighbor, however many documents begin with the same string. Consider the context `reads`:

| String $`s`$ | Raw count $`c(s)`$ | Distinct left neighbors | Continuation count $`c^\ast(s)`$ |
| :--- | ---: | :--- | ---: |
| `reads books` | 3 | `and` | 1 |
| `reads newspapers` | 2 | `and`, `rarely` | 2 |

All three occurrences of `reads books` follow `and`, whereas the two occurrences of `reads newspapers` have different left neighbors. Switching to continuation counts reverses the ranking of the two pairs by count.

#### Single-row affine operator and strict normalization

Fix a context $`h_j`$ and a counting rule. The counts $`r_y`$ for all successors $`y\in\mathcal V`$ form one row. The separator can be a left neighbor but is never a candidate successor. Within the row, apply absolute discounts $`d_1,d_2,d_{3+}`$ to counts of one, two, and at least three, respectively:

$$
D(r) = \begin{cases}
0, & r = 0, \\
d_1, & r = 1, \\
d_2, & r = 2, \\
d_{3+}, & r \ge 3.
\end{cases}
$$

The row total $`Z = \sum_{y \in \mathcal V} r_y`$ and the total discount $`S_D = \sum_{y \in \mathcal V} D(r_y)`$ are both measured in counts. For a nonempty row, dividing by $`Z`$ gives the direct probability mass $`R_y`$ and the backoff weight $`\gamma`$ assigned to the shorter-context distribution $`q`$. The row acts on $`q`$ by an **affine map**:

$$
\boxed{P(y) = R_y + \gamma q(y)}, \qquad R_y = \frac{r_y - D(r_y)}{Z}, \qquad \gamma = \frac{S_D}{Z}.
$$

**Proposition (normalization of a single row).** Whenever $`0 \le D(r) \le r`$ (i.e., $`d_1 \in [0, 1]`$, $`d_2 \in [0, 2]`$, $`d_{3+} \in [0, 3]`$), we have $`R_y \ge 0`$, $`\gamma \in [0, 1]`$, and for any normalized distribution $`q`$:

$$
\sum_{y \in \mathcal V} P(y) = \sum_{y \in \mathcal V} \frac{r_y - D(r_y)}{Z} + \frac{S_D}{Z} \sum_{y \in \mathcal V} q(y) = \frac{Z - S_D}{Z} + \frac{S_D}{Z} \cdot 1 = 1.
$$

If $`Z=0`$, the context is absent or occurs only at document ends. Set $`R_y=0,\thinspace \gamma=1`$ and return $`q`$. If $`Z\gt0`$, an unseen token receives only $`\gamma q(y)`$, while a seen token receives this term in addition to its direct mass. This sharing is what makes the model interpolated.

#### Unigram bases and the suffix chain

There are two ways to start the recursion. Let $`N`$ be the number of training tokens. The constant $`\varepsilon=10^{-4}`$ serves as a pseudocount per type in the empirical unigram distribution and as the weight of a uniform component in the unigram continuation distribution:

$$
\begin{aligned}
P_{\mathrm{emp}}(y) &= \frac{c(y) + \varepsilon}{N + \varepsilon V}, \\
P_{\mathrm{cont}}(y \mid h_0) &= (1 - \varepsilon)\frac{c^\ast(y)}{\sum_{z \in \mathcal V} c^\ast(z)} + \frac{\varepsilon}{V}.
\end{aligned}
$$

For a unigram query ($`n=1`$) or an empty prefix ($`t=0`$), the base model returns $`P_{\mathrm{emp}}`$, where $`c(y)`$ counts occurrences at all training positions. Otherwise start from $`P_{\mathrm{cont}}`$, using a uniform distribution if the continuation total is zero. Set $`m_h=\min(t,n-1)`$ for finite order and $`m_h=t`$ for unbounded order (`order='inf'`). Proceed from shorter to longer suffixes:

$$
\begin{aligned}
P_0(y) &= P_{\mathrm{cont}}(y \mid h_0), \\
P_j(y) &= R_j(y) + \gamma_j P_{j-1}(y), \qquad 1 \le j \le m_h.
\end{aligned}
$$

The base model returns $`P_{m_h}`$. At layer $`j`$, the following rule determines the counts used to compute $`R_j,\gamma_j`$. Only a layer that reaches the requested order uses raw counts. If $`t\lt n-1`$, even the longest available context uses continuation counts.

| Condition | Count $`r_y`$ | Discount group |
| :--- | :--- | :--- |
| Finite-order top level ($`j = n - 1`$) | Raw frequency $`c(h_j y)`$ | Discounts for order $`n`$ (§2.2) |
| All other layers (including all layers for `order='inf'`) | Continuation count $`c^\ast(h_j y)`$ | Discounts for order $`j+1`$ (§2.2) |

**Example with fixed discounts.** To isolate the effect of the counting rule, the hand calculations in §§1 and 3 use $`D(r)=1/2`$ for $`r\gt0`$. The fitted model uses the 84 discounts calibrated in §2. In our example $`V=11`$, and both `books` (ID `8`) and `newspapers` (ID `9`) follow only `reads` (ID `7`). The unigram continuation total counts distinct predecessor–token pairs: four at document starts and ten within documents, for a total of 14. Hence

$$
q_0 = P_0(8) = P_0(9) = (1 - \varepsilon)/14 + \varepsilon/11.
$$

For the one-token prefix `reads`, both counting rules give two distinct successors, so $`S_D=2\times(1/2)=1`$. Substitution in the row formula gives

| Query order | Layer counts (`books`, `newspapers`) | Row total $`Z`$ | Backoff $`\gamma`$ | Probability of `books` | Probability of `newspapers` |
| :--- | :---: | ---: | :---: | :---: | :---: |
| Order 2 (raw top level) | `(3, 2)` | 5 | $`1/5`$ | $`1/2 + q_0 / 5`$ | $`3/10 + q_0 / 5`$ |
| Order 3+ (continuation layer) | `(1, 2)` | 3 | $`1/3`$ | $`1/6 + q_0 / 3`$ | $`1/2 + q_0 / 3`$ |

With $`\varepsilon=10^{-4}`$, the probabilities of `books` at orders two and three are approximately **0.5143** and **0.1905**. The prefix is identical; what changes is whether `reads` is a top row or a backoff row. As a check, the direct masses sum to $`4/5`$ and $`2/3`$, respectively. Adding the backoff weights brings each total to one. All nine other tokens receive positive probability too.

#### Relation to the hierarchical Pitman–Yor process

[Teh (2006)](https://aclanthology.org/P06-1124/) gives a probabilistic interpretation of continuation counts using a hierarchical Pitman–Yor process (HPYP). Think of each context $`h`$ as a restaurant. Each observation of successor $`w`$ is a customer ordering dish $`w`$. A table serves just one dish. Opening a table sends one observation of that dish to the parent restaurant, whose context drops the leftmost token. Here $`r_w`$ counts customers ordering $`w`$, $`Z`$ counts all customers, $`t_w`$ counts tables serving $`w`$, and $`T_\ast=\sum_w t_w`$. Given the seating arrangement and parent distribution $`q`$, take discount $`d\in[0,1)`$ and concentration $`\theta\gt-d`$. In a nonempty restaurant the predictive distribution is

$$
P(w \mid h) = \frac{r_w - d \thinspace t_w + (\theta + d T_\ast) q(w)}{Z + \theta}.
$$

Under the one-table-per-type approximation, $`t_w=\mathbf{1}[r_w\gt 0]`$. Each longer context $`u h`$ that has ever been followed by $`w`$ sends exactly one such observation to $`h`$. Summing over left neighbors $`u`$ gives $`c^\ast(h w)`$. For instance, the three occurrences of `books` after `and reads` contribute just one observation to `reads`. Setting $`0\lt d\lt1,\thinspace\theta=0`$ now gives single-discount interpolated Kneser–Ney. The base model in any-gram keeps this counting rule and calibrates discounts through gates indexed by count tier (§2).

### 1.3 The unbounded-order limit

**How high must the order be before the prediction stabilizes?** Fix the training statistics, gates, and a nonempty prefix $`h`$. Let $`m`$ be the length of its longest suffix with an in-vocabulary successor in training, or set $`m=0`$ if no nonempty suffix qualifies. Write $`P^{[n]}`$ for the order-$`n`$ base distribution. Every row of length $`j\gt m`$ is empty and acts as the identity. Once $`n-1\gt m`$, the raw-count row is either empty or beyond the available history. All active rows then use continuation counts and discounts independent of the query order. Thus

$$
P^{[n]}(y\mid h)=P^{[\infty]}(y\mid h)=P_m(y), \qquad n\ge m+2.
$$

On the right, $`P_m`$ starts at $`P_0`$ and applies $`m`$ continuation rows. The bound $`m+2`$ is sufficient: when $`m\ge1`$ and $`n=m+1`$, the row of length $`m`$ still uses raw counts. For `reads`, $`m=1`$; the order-two and order-three predictions in §1.2 differ, and the prediction is stable from order three onward. For `reads books`, the final token occurs only at document ends, so $`m=0`$ and the prediction stabilizes at order two. An empty prefix uses $`P_{\mathrm{emp}}`$ at every order.

Unbounded order therefore requires only finitely many operations for a fixed prefix. [Section 3.5](#35-affine-composition-and-telescoping-interval-jumps) combines several layers into a single step. With the document-prefix cache enabled, stabilization also depends on the depth of within-document matches; see [§6.1](#61-hierarchical-gated-cache-structure-324-parameters).

## 2. Hierarchical Gated Model and One-Pass Stationary Calibration

[Section 2.1](#21-discount-estimation-criterion) uses a singleton to show how a discount affects prediction. Sections 2.2–2.3 define the gates and their leave-one-document-out objectives. [Section 2.4](#24-the-envelope-theorem-and-conditions-for-freezing-parameters) asks when we can freeze the gates. [Section 2.5](#25-from-token-gradients-to-a-single-projected-fixed-point-step) derives the update used by `fit()`. The unbounded-order objective calibrates the base model with the document-prefix cache enabled. Finite-order and uncached queries reuse these discounts.

### 2.1 Discount estimation criterion

Consider the row for `Chen`. Its only observed successor, `rarely`, occurs once. Denote it by $`x`$, the shorter-context distribution by $`q`$, and the singleton discount by $`d_1`$. Since $`Z=1`$, the backoff weight is exactly $`d_1`$:

$$
P(x)=1-d_1+d_1 q(x), \qquad P(y)=d_1 q(y)\quad (y\ne x).
$$

Holding $`q`$ fixed, increasing $`d_1`$ lowers the probability of `rarely` at slope $`q(x)-1`$ and raises that of any other token, such as `reads`, at slope $`q(y)`$. The observed successor in the held-out set determines which direction helps. In leave-one-document-out calibration, each training document takes a turn as the held-out document. Rows sharing a discount pool their evidence.

Classical MKN can instead estimate discounts from a histogram of counts. Let $`n_{k,r}`$ count order-$`k`$ entries with count exactly $`r`$. Where the denominators are nonzero, the Chen–Goodman estimates are

$$
Y_k=\frac{n_{k,1}}{n_{k,1}+2 n_{k,2}},\qquad
D_{k,r}=r-(r+1)Y_k\frac{n_{k,r+1}}{n_{k,r}}\quad(r=1,2,3).
$$

Substituting $`r=1`$ gives $`D_{k,1}=Y_k`$, which approaches one when doubletons are rare relative to singletons. The expression for $`r=3`$ uses entries with counts of exactly three and four to estimate the discount for the entire $`3+`$ tier. Either criterion can supply discounts for §1.2. The base model in any-gram uses the LOO prediction criterion.

### 2.2 Unified hierarchical gating and base parameterization

**Sequential interpolation and local gates.** Each base row in §1.2 retains a fraction $`\gamma`$ of the shorter-context distribution and adds direct mass $`R_y`$. The document-prefix cache starts from the base prediction. At each step, an outer gate $`\pi_\ell`$ retains part of the incoming distribution and assigns the rest to a local distribution $`q_\ell`$:

$$
P_{\mathrm{out}}(y) = \pi_\ell P_{\mathrm{in}}(y) + (1 - \pi_\ell) q_\ell(y), \qquad 0 \lt \pi_\ell \lt 1.
$$

An inner gate can construct $`q_\ell`$, for example by mixing the most recent successor with empirical successor frequencies ([§6.1](#61-hierarchical-gated-cache-structure-324-parameters)). The outer gate determines how much local evidence to use; the inner gate determines the mix of evidence. A local distribution can cover just part of the vocabulary. The positive unigram base, positive backoff weights, and positive outer cache gates established below ensure that, in exact arithmetic, $`\sum_{y\in\mathcal V}P(y\mid h)=1`$ and $`P(y\mid h)\gt0`$. Two tables hold the 408 parameters:

| Component | Public property | Shape and size | Returned values |
| :--- | :--- | :--- | :--- |
| Base model | `base_params` | `(7, 4, 3)`, 84 values | Absolute discounts by order, row total, and successor count |
| Document-prefix cache | `cache_params` | `(324,)`, 324 values | 313 higher-order gates and 11 independent unigram gates (§6) |

**Discount bins.** Rare contexts supply few LOO observations. To share evidence across contexts, the model assigns the same discount to successors that fall in the same cell along all three axes below. Array indices start at zero.

| Axis | Groups in array order | Selected by |
| :--- | :--- | :--- |
| Order | 2, 3, 4, 5, 6, 7, 8 or higher | Current layer order $`k=j+1`$ |
| Row total | 1–4, 5–32, 33–256, 257 and above | The total $`Z`$ for the counts used by the layer |
| Successor count | 1, 2, 3 and above | The positive count $`r_y`$ of this successor |

For example, at order two the raw row for `reads` has total 5 and `books` has count 3, selecting `base_params[0, 1, 2]`. At unbounded order the continuation row has total 3 and `books` has count 1, selecting `base_params[0, 0, 0]`. In LOO, select bins after exclusion (§5.3). Layers of order eight and above share discounts while retaining their individual context lengths.

**From discounts to gates.** For order $`k`$, the table uses the label $`\min(k,8)`$, corresponding to index $`\min(k,8)-2`$ on the first axis of `base_params`. Let $`b=\mathrm{rbin}(Z)`$ denote the row-total bin and $`r\in\lbrace0,1,2\rbrace`$ the successor tier. Here $`r`$ is a tier index, whereas $`r_y`$ is a count. The smallest count in tier $`r`$ is $`a=r+1`$, where $`a=3`$ represents the entire $`3+`$ tier. Dividing the absolute discount by this minimum gives a probability gate:

$$
x_{k,b,r} = \frac{d_{k,b,r+1}}{r + 1} \in \left[\frac{\eta}{r + 1},\thinspace 1 - \frac{\eta}{r + 1}\right], \qquad \eta = 10^{-4}.
$$

`lm.base_params` returns the decoded absolute discounts $`d_{k,b,r+1}=(r+1)x_{k,b,r}\in[\eta,r+1-\eta]`$. A count of five, for example, incurs a discount of $`3x_{k,b,2}`$. `lm.cache_params` returns the 324 cache gates directly, each in $`[\epsilon_p,1-\epsilon_p]`$ with $`\epsilon_p=10^{-6}`$.

**Proposition (positive direct and backoff mass).** In a nonempty row, let $`b_0,b_1,b_2`$ count distinct successors with counts of one, two, and at least three, respectively. These three counts are distinct from the row-total bin index $`b`$. Replacing each count by the minimum in its tier gives $`\sum_{r=0}^2 b_r(r+1)\le Z`$. Since $`x_{k,b,r}\le1-\eta/(r+1)\le1-\eta/3`$, the total discount satisfies

$$
0 \lt S_D = \sum_{r=0}^2 b_r(r+1)x_{k,b,r} \le (1-\eta/3)\sum_{r=0}^2 b_r(r+1) \le (1-\eta/3)Z.
$$

Thus $`0\lt\gamma=S_D/Z\lt1`$. An observed successor in tier $`r`$ has count at least $`r+1`$ and discount at most $`r+1-\eta`$, leaving $`R_y\ge\eta/Z\gt0`$. By §1.2 the total direct mass is $`1-\gamma`$, so the direct and backoff masses sum to one.

### 2.3 Joint leave-one-out objective and centered Beta prior

**Parameter coordinates.** In the calibration formulas of §§2.3–2.5, $`p`$ denotes the gate vector, $`j`$ a global parameter index, and $`c_j`$ the prior center. Flatten the 84 base gates in row-major order over `(7, 4, 3)` and append the 324 cache gates to obtain $`p\in\overline{\mathcal B}=\prod_{j=0}^{407}[\varepsilon_j,1-\varepsilon_j]`$. For $`0\le j\lt84`$, set $`\varepsilon_j=\eta/(1+(j\bmod 3))`$; for the remaining coordinates use $`\varepsilon_j=10^{-6}`$.

The built-in initialization table stores each coordinate as an unsigned 16-bit integer $`Q_j\in\lbrace0,\dots,65535\rbrace`$. Projecting the midpoint of its quantization interval onto the allowed range gives

$$
c_j = \mathrm{clip}_{[\varepsilon_j,\thinspace 1 - \varepsilon_j]}\left(\frac{Q_j + 0.5}{65536}\right).
$$

The value $`c_j`$ serves both as the starting coordinate for `fit()` and as the mode of the Beta prior below. [Offline meta-learning](../tools/README_en.md#differentiating-through-one-calibration-step) differentiates through the calibration step to minimize held-out prediction cost across tasks. See [Reproducing the built-in table](../tools/README_en.md#reproducing-the-built-in-table) for the tasks, starting table and checksums.

**Two prediction paths.** For each training document $`d`$, fix the vocabulary and compute the raw and continuation counts of the base model on all other documents (§5). The document-prefix cache uses only the observed prefix $`w_{d,0:t}`$ of this document. Write $`P_n^{(-d)}`$ for the resulting order-$`n`$ distribution. The two paths share prefix counts and have disjoint parameter sets:

| Order $`n`$ | Global indices $`J_n`$ | Parameters and role |
| :--- | :--- | :--- |
| $`\infty`$ | $`\lbrace 0,\dots,396\rbrace`$ | **397 gates**: jointly calibrate 84 base discount gates and 313 higher-order cache gates. |
| $`1`$ | $`\lbrace 397,\dots,407\rbrace`$ | **11 gates**: independently calibrate the within-document unigram cache applied to $`P_{\mathrm{emp}}`$. |

**Objective and sign convention.** For either group, calibration seeks to maximize the LOO log likelihood regularized by a **centered Beta prior**. Using natural logarithms and dropping constants independent of $`p`$ gives

$$
\begin{aligned}
\mathcal L_{\mathrm{MAP}}^{[n]}(p)
&= \sum_{d=1}^{N_{\mathrm{doc}}} \sum_{t=0}^{L_d - 1} \ln P_n^{(-d)}\bigl(w_{d,t} \mid w_{d,0:t};\thinspace p\bigr) \\
&\quad + \kappa \sum_{j\in J_n} \Bigl[c_j \ln p_j + (1 - c_j) \ln(1 - p_j)\Bigr], \qquad \kappa = 2.
\end{aligned}
$$

Each coordinate has prior $`\mathrm{Beta}(1+\kappa c_j,\thinspace 1+\kappa(1-c_j))`$. “Centered” refers to its mode $`c_j`$. The two pseudocounts in the log prior sum to $`\kappa=2`$. The first token uses the empirical unigram distribution after exclusion, independently of the gates. Attribution can therefore start at the second token of each document. Below, $`\mathcal L_{\mathrm{MAP}}`$ denotes either objective.

`train_bits()` reports the prediction cost in §1.1 under the requested query settings. It includes only the data term, and lower is better. For the same configuration and $`10^{-300}\lt P\lt1`$, the gradient of the bit cost for one token is $`-\nabla_p\ln P/\ln 2`$. All attribution signs below refer to **increasing log probability**.

**Derivative of one row.** In a nonempty explicit base row $`P(y)=R_y+\gamma q(y)`$, abbreviate $`x_r=x_{k,b,r}`$. Set $`r_{\mathrm{hit}}=\min(r_y,3)-1`$, equal to $`-1`$ on a miss. Hold the input $`q(y)`$ fixed. Increasing $`x_r`$ redirects mass from all $`b_r`$ successors in the tier to backoff, but reduces the target’s direct mass only if the target belongs to that tier. Since $`\gamma=S_D/Z`$,

$$
\frac{\partial P(y)}{\partial x_r} = \frac{r + 1}{Z}\Bigl(b_r q(y) - \mathbf{1}[r = r_{\mathrm{hit}}]\Bigr).
$$

For example, the unbounded-order continuation row for `reads` has $`(b_0,b_1,b_2)=(1,1,0)`$ and $`Z=3`$. For `books`, the partial derivatives with respect to $`(x_0,x_1,x_2)`$ are $`((q_0-1)/3,2q_0/3,0)`$. Increasing the gate in the `books` tier lowers its probability. Increasing the gate in the `newspapers` tier raises it. To obtain the contribution to the final log probability, multiply by the transmission factors of subsequent layers and divide by the final probability (§2.5).

### 2.4 The envelope theorem and conditions for freezing parameters

In a replacement perturbation, how much does freezing the gates at their original values affect prediction cost? Start with a continuous example. Let $`s`$ measure the perturbation and $`a`$ be a scalar parameter. Minimize

$$
J(a,s)=1+s+\tfrac12(a-s)^2.
$$

The minimizer is $`a^\ast(s)=s`$. Relative to $`s=0`$, the loss changes by $`s`$ on reoptimization and by $`s+s^2/2`$ with $`a=0`$ frozen. The parameters differ by $`s`$, yet the losses differ by only $`s^2/2`$. The two curves on the right share a tangent at the origin.

![Left: discount groups from order two through eight and above. Right: objective changes with refitted and frozen parameters in a smooth example.](assets/loo_mle_envelope_en.svg)

More generally, suppose $`J(p,s)`$ is smooth near $`s=0`$ and $`p^\ast(s)`$ is a differentiable path of local optima under fixed box constraints, with the same bounds active throughout. Compare the refitted curve $`J(p^\ast(s),s)`$ with the frozen curve $`J(p^\ast(0),s)`$. The chain rule for the first gives

$$
\frac{\mathrm d}{\mathrm ds}J(p^\ast(s),s)
=\partial_s J(p^\ast(s),s) +
\nabla_p J(p^\ast(s),s)^\top\frac{\mathrm dp^\ast(s)}{\mathrm ds}.
$$

Interior coordinates have zero partial derivative by stationarity. Coordinates fixed at a bound have zero rate of change. The inner product therefore vanishes. The two curves agree in value and first derivative at $`s=0`$. If both have bounded second derivatives locally, their difference is $`O(s^2)`$. Only first-order stationarity is needed for the cancellation.

**Scope.** For calibration, take $`J=-\mathcal L_{\mathrm{MAP}}`$. A single update generally leaves a stationarity residual. For a differentiable evaluation cost $`F`$ along a differentiable one-pass calibration path $`p(s)`$, the derivative of the refitted cost minus the frozen cost at zero is exactly $`\nabla_p F(p(0),0)^\top p'(0)`$. Even at a stationary point of the calibration objective, `train_bits()` can have a different gradient because it omits the prior and may use another order or cache setting.

Discrete replacements can also change count tiers, cache bins, or match positions, so the argument gives no general second-order error bound for them. Check two differences separately: full scoring after recalibration versus full scoring with frozen gates, then full scoring with frozen gates versus the fast estimate. The `exact=True` reference reruns the same one-pass calibration on the edited corpus. Without caching, unigram probabilities depend only on within-fold counts and vocabulary size, so recalibration has no effect. See [Replacement perturbation §2.2](perturbation_en.md#22-fixed-parameter-and-refitted-references).

### 2.5 From token gradients to a single projected fixed-point step

For one target token, fix the counts, bins, and match path. Temporarily treat uses of a shared gate at different layers as separate variables. Compute the final probability $`P_{\mathrm{final}}`$ in a forward pass. In the reverse pass, assign each local output $`P_{\mathrm{gate}}`$ the weight

$$
W=\frac{\partial \ln P_{\mathrm{final}}}{\partial P_{\mathrm{gate}}}
=\frac{1}{P_{\mathrm{final}}}\frac{\partial P_{\mathrm{final}}}{\partial P_{\mathrm{gate}}}.
$$

Start at $`1/P_{\mathrm{final}}`$. Passing back through a base row multiplies the weight by $`\gamma`$. A cache step sends a fraction $`\pi_\ell`$ to its input and $`1-\pi_\ell`$ to its local distribution ([§6.3](#63-joint-calibration-of-cache-gates)). All these weights are nonnegative. For each use of a gate, record two nonnegative attributions $`\Delta\tilde B_j,\Delta\tilde A_j`$, one for the gate and one for its complement. Finally sum by global parameter index $`j`$.

#### Per-token common-mass elimination (binary gates and explicit base rows)

**Binary gates.** Suppose two branches assign the target probabilities $`p_{\mathrm{true}},p_{\mathrm{false}}`$ and receive weights $`g,1-g`$. Both inner and outer cache gates take this form, as do individual gates at orders 2–7 in an implicit uniform span. Holding the branches fixed, factor out the common mass $`m=\min(p_{\mathrm{true}},p_{\mathrm{false}})`$:

$$
P_{\mathrm{gate}}(g) = m + g\thinspace (p_{\mathrm{true}} - m) + (1 - g)\thinspace (p_{\mathrm{false}} - m).
$$

The common mass has zero derivative. Attributing only the excess over this mass leaves at most one nonzero term per use:

$$
\Delta \tilde B_j = W\thinspace g \max\bigl(p_{\mathrm{true}} - p_{\mathrm{false}},\thinspace 0\bigr), \qquad \Delta \tilde A_j = W\thinspace (1 - g) \max\bigl(p_{\mathrm{false}} - p_{\mathrm{true}},\thinspace 0\bigr).
$$

Divide each attribution by its branch weight and take the difference. This recovers the log-probability derivative:

$$
\frac{\Delta \tilde B_j}{g} - \frac{\Delta \tilde A_j}{1 - g} = W\thinspace (p_{\mathrm{true}} - p_{\mathrm{false}}) = \frac{\partial \ln P_{\mathrm{final}}}{\partial g}.
$$

**Explicit base rows.** Put $`P_{\mathrm{in}}=q(y)`$ and $`\delta_r=b_r P_{\mathrm{in}}-\mathbf{1}[r=r_{\mathrm{hit}}]`$. Split the derivative from §2.3 into positive and negative parts. Using the local tier index $`r`$ for the attributions in this row gives

$$
\Delta\tilde B_r=W\frac{r+1}{Z}x_r\max(\delta_r,0),\qquad
\Delta\tilde A_r=W\frac{r+1}{Z}(1-x_r)\max(-\delta_r,0).
$$

A tier without a hit acts only through backoff, so $`\delta_r\ge0`$. In the hit tier, $`\delta_r=b_r P_{\mathrm{in}}-1`$ can have either sign. For `books` after `reads`, only $`\Delta\tilde A_0`$ and $`\Delta\tilde B_1`$ are positive, corresponding to the negative and positive partial derivatives in §2.3, respectively.

#### Geometric tails and a local MM bound for implicit uniform spans

[Section 3.5](#35-affine-composition-and-telescoping-interval-jumps) combines continuation layers that share a uniform distribution into one implicit span. Here and in the next subsection, $`n`$ counts the layers of order eight or higher in this span. For $`n\ge1`$, the entire tail shares the singleton gate $`x=x_{8,b,0}`$. Let $`u`$ be the local probability of the target and $`p_a`$ its probability on entering the tail, after any layers of orders 2–7. Applying the same interpolation $`n`$ times gives

$$
f(x) = (1 - x^n)\thinspace u + x^n\thinspace p_a.
$$

Here $`u=\mathbf{1}[w\in A_v]/g_v`$ assigns equal mass to each of the $`g_v`$ successors. Vary $`x`$ only within this tail while holding its input and the outer affine map fixed. Write $`P_{\mathrm{final}}(x)=C+M f(x)`$. Locally, $`C\ge0`$ is the direct contribution from the outer layers, $`M\gt0`$ is the product of their transmission factors, and $`W_{\mathrm{cur}}=M/P_{\mathrm{final}}(x)`$. To choose attributions for the tail as a whole, construct a local minorization–maximization (MM) bound tangent at the current point $`x`$:

$$
\ln\frac{P_{\mathrm{final}}(x')}{P_{\mathrm{final}}(x)}
\ge \Delta\tilde A\ln\frac{1-x'}{1-x}+\Delta\tilde B\ln\frac{x'}{x}.
$$

**Deriving the bound.** Write $`P_{\mathrm{final}}(x')`$ as a sum of nonnegative terms $`a_i(x')`$, omitting any that vanish identically. Use their current shares $`\lambda_i=a_i(x)/P_{\mathrm{final}}(x)`$ as weights. Concavity of the logarithm gives

$$
\ln\frac{P_{\mathrm{final}}(x')}{P_{\mathrm{final}}(x)}
=\ln\sum_i\lambda_i\frac{a_i(x')}{a_i(x)}
\ge\sum_i\lambda_i\ln\frac{a_i(x')}{a_i(x)}.
$$

At $`x'=x`$ every ratio is one, so equality holds. For terms of the form $`a_i(x')=K_i(1-x')^{\alpha_i}(x')^{\beta_i}`$, the coefficients $`\Delta\tilde A,\Delta\tilde B`$ are the weighted means of the exponents $`\alpha_i,\beta_i`$.

- **Case 1 ($`p_a\ge u`$).** Write $`P_{\mathrm{final}}(x')=(C+Mu)+M(p_a-u)(x')^n`$. Only the second term depends on $`x'`$, giving $`\Delta\tilde A=0`$ and $`\Delta\tilde B=W_{\mathrm{cur}} n x^n(p_a-u)`$.
- **Case 2 ($`u\gt p_a`$).** Write $`P_{\mathrm{final}}(x')=(C+Mp_a)+M(u-p_a)(1-(x')^n)`$. Expand $`1-(x')^n=(1-x')\sum_{k=0}^{n-1}(x')^k`$. The exponent pairs in this expansion are $`(1,k)`$, giving

$$
\Delta \tilde A = W_{\mathrm{cur}}\thinspace (1 - x^n)(u - p_a), \qquad \Delta \tilde B = W_{\mathrm{cur}}\thinspace G_n(x)(u - p_a),
$$

with the geometric-tail polynomial

$$
G_n(x) = (1 - x) \sum_{k=1}^{n-1} k\thinspace x^k = \sum_{k=1}^{n-1} (x^k - x^n) \ge 0.
$$

**Derivative check.** In the second case, $`G_1=0`$ recovers the binary gate for $`n=1`$. For $`n\ge2`$, both attributions can be positive. The identity $`G_n(x)/x-(1-x^n)/(1-x)=-n x^{n-1}`$ verifies the sign:

$$
\frac{\Delta \tilde B}{x} - \frac{\Delta \tilde A}{1 - x} = -W_{\mathrm{cur}}\thinspace n x^{n-1}(u - p_a) = \frac{\partial \ln P_{\mathrm{final}}}{\partial x}.
$$

**Sharpness of the local bound.** In the limiting model $`P_{\mathrm{final}}(x')=1-(x')^n`$ ($`n\ge 2`$), suppose the Beta-form bound above with coefficients $`c_A,c_B`$ holds on all of $`(0,1)`$. Taking $`x'\to 1^-`$ gives $`c_A\ge 1`$, and tangency at $`x'=x`$ requires $`c_B/x-c_A/(1-x)=-n x^{n-1}/(1-x^n)`$. The geometric construction gives $`c_A=1`$ and $`c_B=G_n(x)/(1-x^n)`$. Increasing $`c_A`$ requires increasing $`c_B`$ as well. The new bound minus the original is then concave with maximum zero at $`x`$. Thus the geometric construction gives the pointwise largest bound in this family for this limiting model.

**Shared parameters and simultaneous updates.** If the same $`x`$ also appears in a neighboring explicit row, changing every occurrence together can change $`M`$, $`C`$, or $`p_a`$. Similarly, the common mass removed from a binary gate can depend on other gates. The chain rule lets us add the local derivatives. The sum of the local bounds, however, need not bound the joint objective from below.

For example, take two serial backoff gates, each with local hit probability one, and an input probability of $`1/4`$. Then $`P(g,h)=1-3gh/4`$. At $`g=h=1/2`$, each gate has $`\Delta\tilde A=3/13`$ and $`\Delta\tilde B=0`$. Moving both to $`g'=h'=3/4`$ gives an actual log increment $`\ln(37/52)`$ below the sum of the local bounds $`(6/13)\ln(1/2)`$.

#### Numerical evaluation on long backoff chains

For $`n\le64`$, the implementation tabulates $`x^n`$ and $`G_n(x)`$. For $`n\gt64`$, set $`q=(1-x)/x`$ and $`z=n\ln x`$. In the second case above, the following identities avoid a termwise sum and reduce cancellation when subtracting nearly equal numbers:

$$
1-x^n=-\mathrm{expm1}(z),\qquad G_n(x)=-\frac{\mathrm{expm1}\bigl(z+\mathrm{log1p}(nq)\bigr)}{q}.
$$

**Backpropagation at tiny probabilities.** After many misses, the forward probability may round to zero in `double`, and its reciprocal can overflow even earlier. During higher-order calibration, work backward from the output. Whenever the current probability is below $`2^{-900}`$, bounds on the gates and integer counts imply a pure backoff at that layer. Since $`\ln(gP_{\mathrm{in}})=\ln g+\ln P_{\mathrm{in}}`$, record the contribution of the backoff factor and continue with the saved input probability:

- A cache backoff gate contributes $`\Delta\tilde B=1`$.
- Tier $`r`$ in an explicit base row contributes $`\Delta\tilde B_r=b_r(r+1)x_r/S_D`$.
- Each factor in an implicit span contributes one, so the shared tail gate contributes $`\Delta\tilde B=n`$.

All these terms have $`\Delta\tilde A=0`$. Once the probability reaches or exceeds the threshold, take its reciprocal and resume ordinary backpropagation. This retains the attributions even when the forward product underflows. The floor used to report bit costs in §1.1 applies only to scoring.

#### Gradient-induced projected fixed-point map

Sum the attributions by global parameter index over all documents, positions, and uses of each gate. Denote the totals by $`\tilde B_j(p),\tilde A_j(p)`$. Adding the prior gives the following gradient identity at the current point $`p`$ in exact arithmetic:

$$
\frac{\partial \mathcal L_{\mathrm{MAP}}(p)}{\partial p_j} = \frac{\tilde B_j(p) + \kappa c_j}{p_j} - \frac{\tilde A_j(p) + \kappa(1 - c_j)}{1 - p_j}.
$$

Freeze the attributions evaluated at $`p`$ and replace only the denominators by $`u`$ and $`1-u`$. Equating the two terms gives $`u=T_j(p)`$. Project each solution onto its allowed interval to obtain the simultaneous update:

$$
\boxed{T_j^{\mathrm{clip}}(p) = \mathrm{clip}_{[\varepsilon_j,\thinspace 1-\varepsilon_j]}\left(\frac{\tilde B_j(p)+\kappa c_j}{\tilde A_j(p)+\tilde B_j(p)+\kappa}\right)},\qquad \kappa=2.
$$

With $`\tilde A_j=\tilde B_j=0`$, the update returns the prior center $`c_j`$. More generally, putting the two terms in the gradient over a common denominator shows that the displacement before projection is a positive diagonal rescaling of the gradient:

$$
T_j(p)-p_j=\frac{p_j(1-p_j)}{\tilde A_j(p)+\tilde B_j(p)+\kappa}\thinspace \frac{\partial\mathcal L_{\mathrm{MAP}}(p)}{\partial p_j}.
$$

**Fixed points and stationarity.** Coordinatewise projection can only shorten a displacement or set it to zero. Thus $`T^{\mathrm{clip}}(p)=p`$ is equivalent to the first-order KKT conditions for box-constrained maximization: a zero partial derivative in the interior, a nonpositive one at the lower bound, and a nonnegative one at the upper bound. For example, if a coordinate is at its lower bound and the partial derivative is negative, a gradient ascent step would cross the bound. Projection returns the coordinate to its starting value. If $`v=T^{\mathrm{clip}}(p)-p\ne0`$, then $`\nabla\mathcal L_{\mathrm{MAP}}(p)^\top v\gt0`$. Sufficiently small positive steps in this direction improve the objective. A full simultaneous step has no global monotonicity guarantee.

**One-pass stationary calibration.** For each objective, `fit()` takes one simultaneous step $`p^{\mathrm{new}}=T^{\mathrm{clip}}(c)`$. The gradient decomposition is exact at the starting point. Solving with the attributions held fixed yields a single update. To test stationarity at the new point, recompute the attributions there and check whether the projected residual $`T^{\mathrm{clip}}(p^{\mathrm{new}})-p^{\mathrm{new}}`$ vanishes.

**Permutation invariance.** In exact arithmetic, permuting documents only reorders the summands, leaving the LOO objective, total attributions, and update invariant. Each thread accumulates token contributions in `double`, and the reduction across threads uses `long double`. Document order and thread scheduling can change the grouping of floating-point additions, so numerical checks use tolerances (§7).

**Checking the fitted discounts.** Use the five documents from §1, with IDs `7`, `8`, and `9` for `reads`, `books`, and `newspapers`. Predict `books` after `reads` at unbounded order using the full corpus. The continuation row is still `(1, 2)`. Substituting the fitted discounts $`d_1,d_2`$ from `lm.base_params` for the illustrative ones gives a direct check against `ntp()`:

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
    print(f'{p:.6f}')  # 0.216217
```

For the same row, the probability changes from `0.1905` with fixed discounts to `0.216217` with fitted discounts. How can one index supply these rows for suffixes of any length?

## 3. Linear-space index & telescoping interval jumps

A stream of length $`M`$ has $`M(M+1)/2`$ nonempty substring intervals. Storing a row per distinct string can take quadratic space. Compression proceeds in two steps. First, contexts with identical end positions share transitions (§§3.1–3.3). Then we identify consecutive backoff layers that can be evaluated together (§§3.4–3.5). The suffix structure takes $`O(M)`$ space; §4.1 adds the vocabulary cost.

### 3.1 `endpos` equivalence classes

Assume the training corpus contains at least one token. Join the $`N_{\mathrm{doc}}`$ documents with the reserved separator $`\mathrm{SEP}=V\notin\mathcal V`$ to form a stream of length $`M=N+N_{\mathrm{doc}}+1`$. Here $`d_i`$ denotes the token sequence of document $`i`$. See [Implementation §2](implementation_en.md#2-index-structures-and-memory-layout) for the all-empty case.

$$
T = \mathrm{SEP}\thinspace d_1\thinspace \mathrm{SEP}\thinspace d_2\thinspace \mathrm{SEP}\thinspace \cdots\thinspace d_{N_{\mathrm{doc}}}\thinspace \mathrm{SEP}.
$$

Number positions from zero. Let $`E(s)=\mathrm{endpos}(s)`$ be the set of positions where occurrences of $`s`$ end in $`T`$. For a nonempty string of vocabulary tokens, separators prevent matches across document boundaries, so $`c(s)=\lvert E(s)\rvert`$. In our example $`M=28+5+1=34`$:

| String $`s`$ | End-position set $`E(s)`$ | Raw count $`c(s)`$ |
| :--- | :--- | ---: |
| `reads` | 5, 12, 19, 26, 31 | 5 |
| `and reads` | 5, 12, 19, 26 | 4 |
| `down and reads` | 5, 12, 19, 26 | 4 |
| `sits down and reads` | 5, 12, 19, 26 | 4 |
| `Wang sits down and reads` | 5, 12 | 2 |

A suffix automaton (SAM) groups substrings with the same end-position set into a single state $`v`$. The middle three rows all end at positions 5, 12, 19, and 26. In the diagram, each arrow shifts a position one place to the right to find the end of the extended string. The first three positions lead to `books`, the last to `newspapers`.

![Three contexts share four end positions and raw successor counts, but the longest has different continuation counts.](assets/suffix_rows_en.svg)

Every nonroot state has two properties:

- **Contiguous lengths.** Strings in a state share an end position, so each is a suffix of the longest string, of length $`L_v=\mathrm{len}[v]`$. Dropping leftmost tokens can only preserve or enlarge the end-position set. The first strict enlargement leads to the parent $`p(v)=\mathrm{link}[v]`$ along a suffix link. With root length $`L_0=0`$, state $`v`$ covers exactly the lengths $`L_{p(v)}\lt j\le L_v`$.
- **Shared right extensions.** To append a token $`w`$, select the positions in $`E(s)`$ followed by $`w`$ and add one to each. All strings in the state therefore share the same right extensions and raw successor counts.

The illustrated state covers lengths 2, 3, and 4. Shortening `and reads` by one more token adds position 31, so the parent is `reads` (length 1). For $`M\ge3`$, a standard suffix automaton has at most $`2M-1`$ states and $`3M-4`$ transitions. Sharing transitions saves space. Sharing continuation counts requires a further condition (§3.4).

### 3.2 End-position sets and the reversed suffix tree

How can we find strings with identical end-position sets? Reverse the stream, writing $`T^R[i]=T[M-1-i]`$. A string $`s`$ ends at $`p`$ in $`T`$ exactly when $`s^R`$ starts at $`M-1-p`$ in $`T^R`$. For example, end positions 5, 12, 19, and 26 become start positions 28, 21, 14, and 7. The question becomes: which prefixes are shared by exactly the same set of suffixes of the reversed stream?

Imagine a trie of all nonempty suffixes of the reversed stream. Mark each suffix endpoint and compress paths with no internal branch or endpoint. Along each compressed edge, from just beyond the parent through the child, the set of covered suffixes is constant. This interval corresponds to a single `endpos` class. This is the duality between the suffix-link tree and the suffix tree of the reversed stream.

The implementation sorts the suffixes lexicographically to build the suffix array $`\mathrm{SA}_R`$. Longest common prefix lengths (LCPs) of adjacent suffixes determine the branch depths. Each subtree covers a contiguous rank interval $`[l,r]`$:

| Forward SAM state $`v`$ | Reversed suffix tree $`\mathrm{ST}(T^R)`$ counterpart |
| :--- | :--- |
| Length $`L_v`$ of the longest string | Total length of edge labels from the root to the node |
| Raw frequency $`\mathrm{occ}[v]`$ | Number of suffixes in the interval, $`r-l+1`$ |
| Continuation count `cstar[v]` of the longest string | Number of distinct next symbols below the node. A suffix ending exactly here has no next symbol. |

**Two roles for the separator.** A right neighbor in the reversed stream is a left neighbor in the original, so $`\mathrm{SEP}`$ counts at document starts. The last token of a document, however, has no in-vocabulary successor. For a nonempty context of vocabulary tokens, subtract the occurrences followed by $`\mathrm{SEP}`$ from its raw frequency, treating a missing edge as zero:

$$
Z_{\mathrm{raw}}(v) = \mathrm{occ}[v] - \mathrm{occ}\bigl[\mathrm{trans}(v, \mathrm{SEP})\bigr].
$$

For example, all three occurrences of `books` end a document. Its raw row total is zero, which explains why the prediction after `reads books` stabilizes at order two (§1.3).

**Storing states.** Positions suffice to represent rare strings. In this 32-bit index layout, $`B`$ denotes `leaf_base`. Lengths and frequencies refer to the training stream.

| State ID range | Representation | Source of statistics |
| :--- | :--- | :--- |
| $`[0,n_{\mathrm{hot}})`$ | `FlatNode<uint32_t>` | Root and regular explicit nodes, each using 24 bytes for a suffix link, row statistics, and edge information. |
| $`[n_{\mathrm{hot}},n_{\mathrm{states}})`$ | `ColdNode12` | Explicit nodes whose lengths, frequencies, successor statistics, and other fields fit the narrow encoding. |
| $`[n_{\mathrm{states}},B)`$ | `Pair2` | Two occurrences. Store both end positions and read neighbors from the stream. |
| $`[B,B+M)`$ | `Leaf` | One occurrence. Encode end position $`p`$ as $`B+p`$ and read $`T[p+1]`$ when a successor exists. |

Strings occurring at least three times use explicit nodes. In a 64-bit index, a hot `FlatNode` occupies 32 bytes and a cold `ColdNode16W` occupies 16. The training stream length determines whether a `Pair2` uses 8, 9, or 10 bytes. The vocabulary size and the range of destination IDs jointly determine whether edges use 5, 6, 7, or 8 bytes. See [Implementation](implementation_en.md) for details.

### 3.3 Forward transitions via Weiner links

To predict in the forward direction, convert the right extension $`s\mapsto s w`$ into the left extension $`s^R\mapsto w s^R`$ in the reversed stream, known as a Weiner link. The following steps recover the destination from the suffix-array interval for a nonempty source string.

**Step 1: group ranks by successor.** Let the suffix at rank $`i`$ start at $`p=\mathrm{SA}_R[i]`$. Its forward end position is $`M-1-p`$. For $`p\gt 0`$, the forward successor is the token immediately before the reversed suffix:

$$
w=T[M-p]=T^R[p-1].
$$

This is the preceding-character operation of the Burrows–Wheeler transform (BWT), excluding $`p=0`$ to avoid wrapping around. Group ranks by $`w`$, preserving the order $`i_0\lt i_1\lt\cdots`$ within a bucket.

**Step 2: rank the left extensions.** Prepending $`w`$ to every suffix in a bucket preserves lexicographic order. In this section, $`B[w]`$ is the first rank of a suffix starting with $`w`$. Entry $`a`$ in the bucket, counted from zero, would ordinarily map to $`B[w]+a`$. One rank must be skipped: the one-symbol suffix consisting of the final $`\mathrm{SEP}`$ of the reversed stream cannot arise by prepending to a nonempty suffix. Writing its rank as $`r_{\mathrm{last}}`$ gives

$$
\mathrm{LF}(w,a)=B[w]+a+\mathbf{1}\bigl[w=\mathrm{SEP}\thinspace\land\thinspace B[w]+a\ge r_{\mathrm{last}}\bigr].
$$

The special rank and the bucket offsets suffice to compute this mapping during edge construction.

**Step 3: identify the destination.** Intersect the source node's suffix-array interval with the ranks in bucket $`w`$. An empty intersection means there is no edge. Otherwise the selected entries form a contiguous bucket range $`[a,b]`$:

- One entry: the unique end position after extension is $`M-\mathrm{SA}_R[i_a]`$.
- Two entries: store both end positions in `Pair2`.
- Three or more entries: the first and last extended suffixes determine the longest common prefix of the whole range. Their lowest common ancestor (LCA) in the reversed suffix tree is the destination.

**Checking the destinations.** From `reads`, appending `books` gives end positions 6, 13, and 20, hence an explicit node. Appending `newspapers` gives 27 and 32, hence a `Pair2`. Appending `newspapers` to `and reads` leaves only position 27, hence a `Leaf`.

The implementation scans each bucket in rank order. A monotone stack maintains the relevant nodes and their common ancestors, forming a virtual tree. One virtual edge can span several source states. Those covering the same bucket range share a destination. For trees of depth at most 512 the implementation climbs parent pointers to find the LCA; for deeper trees it uses heavy-light decomposition.

### 3.4 Non-longest-suffix lemma and shadow states

The three contexts in §3.1 share their end positions and the raw counts `(3, 1)` for `books` and `newspapers`. Computing $`c^\ast(s w)`$ requires the left neighbors of $`s w`$. Even with identical end positions, changing the context length moves the position of each left neighbor:

| Context | Left neighbors when followed by `books` | Left neighbors when followed by `newspapers` |
| :--- | :--- | :--- |
| `and reads` (len 2) | `down` | `down` |
| `down and reads` (len 3) | `sits` | `sits` |
| `sits down and reads` (len 4, maximal) | `Wang`, `Li` | `Zhou` |

The first two rows both have continuation counts `(1, 1)`. Only at the longest length do two left neighbors appear in the first column, giving `(2, 1)`. The following lemma explains why only the longest string needs a separate check.

**Lemma (non-longest suffix).** Let $`s_j`$ be a string of vocabulary tokens in state $`v`$, with length $`j`$ satisfying $`L_{p(v)}\lt j\lt L_v`$. Every occurrence of $`s_j`$ has the same left neighbor. For every $`w\in\mathcal V`$,

$$
c^\ast(s_j w) = \mathbf{1}\bigl[c(s_j w) \gt 0\bigr].
$$

**Proof.** By contiguity of lengths, the same state contains a string $`u s_j`$ of length $`j+1`$ with $`E(u s_j)=E(s_j)`$. Thus every occurrence of $`s_j`$ has the same preceding symbol $`u`$, possibly $`\mathrm{SEP}`$. Restricting the successor to $`w`$ merely selects a subset of these occurrences. Any nonempty subset has exactly one distinct left neighbor. An empty subset gives continuation count zero.

Let $`A_v`$ be the set of in-vocabulary successors of state $`v`$ and $`g_v=\lvert A_v\rvert`$. At any of these shorter lengths with $`g_v\gt0`$, the continuation row has $`Z=g_v`$ and $`(b_0,b_1,b_2)=(g_v,0,0)`$. With row-total bin $`b=\mathrm{rbin}(g_v)`$, the total discount is $`g_v d_{j+1,b,1}`$. Substituting in §1.2 and canceling the common factor gives

$$
\gamma_j = d_{j+1, b, 1}, \qquad R_j(w) = \frac{1 - d_{j+1, b, 1}}{g_v}\thinspace \mathbf{1}[w \in A_v].
$$

Each of these layers therefore distributes its direct mass uniformly over the same successors. The top row of a finite-order query still uses raw frequencies.

**Counting left neighbors at the longest length.** Let $`s`$ have length $`j=L_v`$. To look up $`c^\ast(s w)`$, follow the edge labeled $`w`$. For an existing edge there are three cases:

| Target | Computation of $`c^\ast(s w)`$ |
| :--- | :--- |
| Explicit node $`u`$ | If $`j+1=L_u`$, read `cstar[u]`. If $`j+1\lt L_u`$, the lemma applied to the destination gives 1. |
| `Pair2` | Read $`T[p-j-1]`$ at each of the two end positions $`p`$ and count the distinct left neighbors. |
| `Leaf` | A within-document string with a single occurrence has one left neighbor, possibly the separator. |

`reads newspapers` ends at positions 27 and 32. Positions 25 and 30 contain `and` and `rarely`, so this `Pair2` gives a continuation count of **2**. Both occurrences of `Wang` start a document, so they share a left neighbor and the count is **1**.

**Backoff from rare matches.** The cursor tracks three lengths: the longest matching suffix $`l`$, the longest occurring at least twice $`l_2`$, and the longest occurring at least three times $`l_3`$. From long to short, the suffix chain passes through a unique span $`(l_2,l]`$, a two-occurrence span $`(l_3,l_2]`$, and the explicit nodes. The shorter matches advance with the cursor as shadow states. After `Wang sits down and reads`, for example, $`(l,l_2,l_3)=(5,5,4)`$. The two-occurrence span contains only length 5. The next step goes straight to the explicit state at length 4.

**Span boundaries in LOO calibration.** The geometric tails in §2.5 use end-position classes from the full corpus and counts from the held-out fold’s remaining documents. For three or more occurrences, group only the non-longest layers of each state and process its longest layer separately. In a two-occurrence span, at least one occurrence belongs to the held-out document. At most one survives, so any remaining successor is shared by the entire span, including its longest layer. Overlapping occurrences count separately; if both belong to the held-out document, the span is empty after exclusion. Within each span, only orders eight and above form the geometric tail.

### 3.5 Affine composition and telescoping interval jumps

For a fixed candidate, write a backoff layer as an affine pair $`(R,\gamma)`$ acting by $`p\mapsto R+\gamma p`$. Applying the shorter layer $`(R_2,\gamma_2)`$ first and then the longer layer $`(R_1,\gamma_1)`$ gives

$$
(R_1, \gamma_1) \circ (R_2, \gamma_2) = (R_1 + \gamma_1 R_2,\thinspace \gamma_1 \gamma_2).
$$

The empty row $`(0,1)`$ is the identity. Take consecutive continuation layers $`j=a,\dots,b`$ below the longest length in one state $`v`$, with $`g_v\gt0`$. Here $`a,b`$ are interval endpoints and $`d_j=d_{j+1,\mathrm{rbin}(g_v),1}`$ is the singleton discount at layer $`j`$. Write $`U_v(w)=\mathbf{1}[w\in A_v]/g_v`$ for the common uniform distribution. By §3.4 each layer gives $`P_j=(1-d_j)U_v+d_j P_{j-1}`$. Subtracting $`U_v`$ from both sides gives

$$
P_j - U_v = d_j (P_{j-1} - U_v).
$$

Each layer scales the difference from the same distribution $`U_v`$ by $`d_j`$. Multiplying the factors from $`a`$ through $`b`$ eliminates all intermediate layers, giving the **telescoping interval jump**:

$$
\boxed{P_b = (1 - \Pi_{a:b}) U_v + \Pi_{a:b} P_{a-1}}, \qquad \Pi_{a:b} = \prod_{j=a}^{b} d_j.
$$

**Computing the interval product.** A context of length $`j`$ has order $`j+1`$, so layers with $`j\ge7`$ share the singleton gate $`x=x_{8,\mathrm{rbin}(g_v),0}`$. Split the span into a head of at most six layers and a geometric tail. As in §2.5, $`n`$ here counts the tail layers. Take an empty product to be one:

$$
\Pi_{a:b}=\left(\prod_{j=a}^{\min(b,6)}d_j\right)x^n,\qquad n=\max(0,b-\max(a,7)+1).
$$

`Discounts::product` uses a short-span table or prefix products for the head. It looks up powers for $`n\le64`$ and uses `std::pow` to evaluate the full $`x^n`$ for longer tails. For example, 100 factors of $`0.99`$ give $`0.99^{100}\approx0.3660`$. The cutoff at 64 only selects the evaluation method. Base interval products use the actual length during calibration, scoring, next-token prediction, and replacement perturbation.

**Example of interval composition.** Predict `books` after `sits down and reads` at unbounded order. Keep the fixed absolute discount of $`1/2`$ and write $`p_j=P_j(8)`$. At length 1, §1.2 gives $`p_1=1/6+q_0/3`$. Lengths 2 and 3 form one span below the longest length, with successors `books` and `newspapers`. Thus $`g_v=2`$ and $`\Pi_{2:3}=(1/2)^2=1/4`$. At the longest length, 4, the continuation counts are `(2, 1)`, giving $`Z=3`$, $`S_D=1`$, $`\gamma_4=1/3`$, and $`R_4(8)=(2-1/2)/3=1/2`$. Substituting span by span gives

$$
\begin{aligned}
p_3 &= \Bigl(1 - \frac{1}{4}\Bigr) \cdot \frac{1}{2} + \frac{1}{4}\thinspace p_1 = \frac{3}{8} + \frac{1}{4}\thinspace p_1, \\
p_4 &= \frac{1}{2} + \frac{1}{3}\thinspace p_3 = \frac{23}{36} + \frac{1}{36}\thinspace q_0.
\end{aligned}
$$

With $`\varepsilon=10^{-4}`$, the probability of `books` rises from about `0.1905` after `reads` alone to about `0.6409`. Check the coefficient of the unigram base: a fixed **absolute discount** $`D(r)=1/2`$ for $`r\gt0`$ gives $`(1/3)(1/4)(1/3)=1/36`$.

For cache binning, §6 computes a separate reference value by fixing the **gate** at $`x=1/2`$. The three absolute discounts are then $`1/2,1,3/2`$. All four reference factors in this example equal $`1/2`$, giving $`b_{\mathrm{ref}}(h)=1/16`$.

## 4. Multi-order queries, complexity, and `ntp` / `gen`

### 4.1 Time and space complexity

**Resident index and workspace.** The stream length $`M`$ includes separators. Suffix automaton states and transitions occupy $`O(M)`$ space. The root transition table and unigram distributions add $`O(V)`$, so the **base index** occupies $`O(M+V)`$ space. Peak training memory also depends on build buffers, thread count, and each worker’s exclusion tables and document-prefix cache. The table breaks down the work by the structures visited.

| Operation | Complexity analysis |
| :--- | :--- |
| Build the suffix array and LCPs | Prefix doubling takes at most $`O(\log M)`$ rounds. Work per round depends on the unresolved buckets and the cost of sorting them. Subsequent scans yield the LCPs and compressed tree. |
| Construct forward edges | Group ranks by successor and merge destinations on virtual trees. Let $`S`$ count explicit nodes and $`H`$ be tree depth. On shallow trees, one LCA query follows $`O(H)`$ parent links. On deep trees, heavy-light decomposition takes $`O(\log S)`$ time per query. |
| Calibrate 408 gates | One leave-one-document-out pass accumulates attributions for both objectives (§2.5). Once the compressed base layers and cache steps at each position have been collected, forward and reverse work is linear in their total number. Each gate updates once after reduction. |
| Score a known token with the base model | Given a cursor and row statistics, binary searches for the target edge at $`s`$ explicit nodes of maximum degree $`D`$ take $`O(s\log(2+D))`$ time. Rare spans take constant additional time. A raw top row at finite order can cost an additional $`O(D)`$ if its edges must be scanned to count tiers. |
| Exclude a document | Each worker builds a temporary exclusion table for the nodes, edges, and positions touched by the document. Count the work of topological aggregation and of merging successor counts separately (§5). |

**How does chain length affect the cost?** Interval jumps combine eligible layers within a state. In a long run of one repeated token, extending a suffix by one token can shrink its end-position set every time. The number of states visited by a query can then grow linearly with context length. One pass fixes the number of scans; the work at each position still depends on the chain length.

### 4.2 Reuse of statistics across orders

At finite order $`n\ge2`$, separate out the layer of length $`n-1`$ if reached and evaluate it with raw counts. For the four-token prefix in §3.5, an order-four query stops at length 3. Lengths 2 and 3 could be combined at unbounded order. Now length 2 retains continuation counts `(1, 1)`, while length 3 uses raw counts `(3, 1)`.

In general, if the top layer matches state $`v`$, then $`L_{p(v)}\lt n-1\le L_v`$. The lengths in that interval share raw counts and hence the same $`Z`$ and tier sizes $`b_0,b_1,b_2`$. Using the discounts for this order and row gives

$$
S_D=b_0 d_1+b_1 d_2+b_2 d_{3+}.
$$

`raw_buckets` computes the three counts on demand. For rows that require a scan and have at least 16 in-vocabulary successors, the implementation caches $`b_0,b_2`$ and recovers $`b_1`$ by subtracting both from the degree. Changing orders then requires only the corresponding discounts. For LOO, reassign affected successors by their surviving counts, remove those with zero count, and select discounts using the new row total (§5.3).

**Coalescing queries.** `bits()` in total-cost mode, `train_bits()`, `bpb()`, and `train_bpb()` accept a sequence of orders. They evaluate duplicate orders once and return results in the requested order. If the longest document has $`L\ge1`$ tokens, the longest prediction prefix has length $`L-1`$. For $`n\gt L`$, the base model never reaches its raw-count row, and the cache can include every available depth.

In multi-order queries, `bits()` and `bpb()` merge these orders into unbounded order. `train_bits()` and `train_bpb()` share one cached total among the large finite orders. Unbounded order has a separate entry because it can use a different floating-point reduction path. For example, if the longest document has five tokens, `bits(docs, order=[2, 6, 2, 'inf'])` needs just the order-two and unbounded totals to return four entries.

### 4.3 Computing the full vocabulary distribution

To score a known token we need only its own edges. How can `ntp()` return all $`V`$ probabilities in one traversal? Expand the recursion in §1.2. For a base model with $`m`$ context layers, let $`A_j`$ be the factor by which all longer contexts scale the contribution of layer $`j`$:

$$
A_j=\prod_{i=j+1}^{m}\gamma_i,\qquad A_m=1,\qquad
P_m(w)=A_0 P_0(w)+\sum_{j=1}^{m} A_j R_j(w).
$$

All candidates share the $`A_j`$. Compute them from long contexts to short, write the scaled unigram distribution, then add $`A_j R_j(w)`$ along the outgoing edges of each row. Since $`A_{j-1}=\gamma_j A_j`$, layer $`j`$ contributes total mass $`A_j(1-\gamma_j)=A_j-A_{j-1}`$. Summing and adding $`A_0`$ gives exactly $`A_m=1`$. With the base gates fixed at $`x=1/2`$, $`A_0`$ is the reference backoff mass $`b_{\mathrm{ref}}(h)`$ in §6.

Given the prefix cursor, expanding the base distribution takes $`O(V+s+E_h)`$ work for $`s`$ compressed steps and $`E_h`$ enumerated edges. A standalone call to `ntp()` must also build the cursor. Enabling the cache adds the work of reading the entire prefix, computing the cache weights, and enumerating the supports of the local distributions.

Within a single call, `gen()` advances the cursor and optional document-prefix cache one token at a time. At each step, temperature $`\tau=0`$ selects the smallest ID among the maximizers. For $`\tau\gt0`$, the sampler draws in proportion to $`P(w)^{1/\tau}`$. The `seed` argument initializes the random number sequence.

## 5. Document-level leave-one-out

When scoring document 4, the count of `Zhou sits` must fall to zero while `reads newspapers` in document 5 must still count. Leave-one-document-out scoring fixes the vocabulary and gates and removes each document’s contribution to the base counts only while scoring that document. Calibration in §2 uses the same exclusion rule to accumulate attributions at the prior center. `train_bits(loo=1)` reports costs at the fitted gates. How can a single index serve every exclusion?

### 5.1 `endpos` subset invariance and topological aggregation

Let $`P_e`$ be the set of stream positions occupied by the $`L_e`$ tokens of document $`e`$, excluding both separators. Write $`E_e(s)`$ for the end positions of $`s`$ within this document. For any two strings $`s_1,s_2`$ of vocabulary tokens in the same state $`v`$, the equality $`E(s_1)=E(s_2)`$ implies

$$
E_e(s_1) = E(s_1) \cap P_e = E(s_2) \cap P_e = E_e(s_2).
$$

Strings in one state therefore occur equally often in this document and can still share raw counts after exclusion. For example, the middle three rows of the table in §3.1 all lose position 26 and retain 5, 12, and 19. Previously distinct states can become equivalent after exclusion. We can still evaluate them separately on the original index.

**Aggregating from longer to shorter contexts.** At each position in the document, record one occurrence at the longest matching nonroot explicit node, if any. Every suffix-link ancestor also has an occurrence there. Collect the visited nodes and their ancestors, count each node’s unprocessed children, and aggregate in topological order using Kahn’s algorithm:

1. Enqueue all nodes with no unprocessed children.
2. Pop a node. If it has a parent in the traversal, add its accumulated count to the parent. For finite-order raw rows also merge successor counts by token.
3. Decrement the parent’s unprocessed child count, if applicable. Enqueue the parent when the count reaches zero.

Each node leaves the queue once and each parent edge carries one total. For $`S_e`$ nodes the queue traversal aggregates occurrence totals in $`O(S_e)`$ time. Merging successor counts incurs additional work for the edge entries processed. `ExclTable` records the following statistics as needed:

| Notation | Meaning |
| :--- | :--- |
| $`c_e(s)`$ | Occurrences of $`s`$ in $`e`$. If this equals $`c(s)`$, the string vanishes after exclusion. |
| $`c_e(s w)`$ | Occurrences of $`s`$ followed immediately by $`w`$ in $`e`$. |
| $`\sum_{w\in\mathcal V}c_e(s w)`$ | Occurrences in $`e`$ with an in-vocabulary successor, excluding the document end. |

For `Pair2` and `Leaf`, compare one or two end positions with the document interval. To update $`P_{\mathrm{emp}}`$, subtract the document’s token frequencies from the numerators and $`L_e`$ from the denominator. Updating $`P_{\mathrm{cont}}`$ also requires determining which left neighbors disappear.

### 5.2 Conditions for removing a left neighbor

Raw counts subtract directly: $`c'(s)=c(s)-c_e(s)`$. A continuation count falls only when the **last joint occurrence** of a left neighbor and $`s`$ disappears. Let $`c_e(\mathrm{SEP}\thinspace s)`$ indicate whether $`s`$ is a prefix of $`e`$. Then

$$
\delta_e(s) = \sum_{u \in \mathcal V \cup \lbrace \mathrm{SEP} \rbrace} \mathbf{1}\bigl[c(u s) = c_e(u s) \gt 0\bigr], \qquad c^{\ast\prime}(s) = c^\ast(s) - \delta_e(s).
$$

The criterion depends on the kind of left neighbor and the frequency of the left extension. Each qualifying $`u`$ contributes just one to $`\delta_e(s)`$.

| Left neighbor $`u`$ | Condition for losing one distinct neighbor |
| :--- | :--- |
| Vocabulary token, $`c(u s)\ge 2`$ | Every occurrence of $`u s`$ lies in this document. Count the neighbor once however many occurrences are removed. |
| Vocabulary token, $`c(u s)=1`$ | The sole occurrence lies in this document, which can be checked by position. |
| Document separator | This document begins with $`s`$ and no other document does. |

For the first case, consider a corpus of `a b a b` and `c b`. Excluding the first document removes two occurrences of `a b` but only one left neighbor of `b`, namely `a`.

**Two outcomes in the example corpus.** Excluding document 4 leaves `reads newspapers` in document 5 but removes the only occurrence of `and reads newspapers`. The pair loses the left neighbor `and`, so its continuation count falls from 2 to 1. Now exclude document 1 instead. The raw count of `reads books` falls from 3 to 2, but `and reads books` still occurs in documents 2 and 3, so the continuation count stays at 1.

### 5.3 Leave-one-out counts and discount bins

**Bin selection.** The counts remaining after document exclusion determine the discount bins. Removing document 4 changes the two types of counts for `reads` as follows:

| Counts for `books`, `newspapers` | Before | After | Row-total bin |
| :--- | :--- | :--- | :--- |
| Raw top layer at order two | `(3, 2)` | `(3, 1)` | 5 → 4, moving from the second bin to the first |
| Continuation layer at unbounded order | `(1, 2)` | `(1, 1)` | 3 → 2, staying in the first bin |

In the raw row, `books` still has count 3, but the row total crosses a bin boundary. Its discount now comes from `base_params[0, 0, 2]` instead of `base_params[0, 1, 2]`. Let primes denote values after exclusion. Update $`Z'`$ and $`b_0',b_1',b_2'`$, then select discounts for the new bin:

$$
\gamma'=\frac{b_0' d_1'+b_1' d_2'+b_2' d_{3+}'}{Z'}\quad(Z'\gt0).
$$

An empty row still has $`\gamma'=1`$. Here the raw row has $`(b_0',b_1',b_2')=(1,0,1)`$ and $`Z'=4`$. The unigram continuation base loses two pairs: the separator followed by `Zhou`, and `Zhou` followed by `sits`. Its total falls from 14 to 12. `newspapers` retains one left neighbor, `reads`. Its order-two LOO probability at the end of document 4 is therefore $`(1-d_1'+(d_1'+d_{3+}')q)/4`$, with $`q=(1-\varepsilon)/12+\varepsilon/11`$. Check this against the per-token cost:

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
    costs = lm.bits([docs[3]], order=2, loo=1, token_wise=True)[0]
    assert np.isclose(-np.log2(p), costs[-1])
    print(f'{p:.6f}  {costs[-1]:.6f}')  # 0.180558  2.469467
```

**Document starts and duplicates.** Once a prefix uniquely identifies a training document by its beginning, every longer prefix of that document does too. `leaf_from` records the last index of the first such prefix. If none exists, the boundary can be treated as the document length. A duplicate or a longer document beginning with all of $`e`$ can supply the same start-of-document neighbor. A whole-document match also requires the end boundary. For example, when scoring document 1, `loo=1` excludes one copy. Document 2 still supplies the same initial pairs.

### 5.4 Overlap thresholds for external documents

`loo` accepts finite real values up to 1. Negative values use full training counts. For $`0\le\tau=\mathrm{loo}\le1`$, an exact whole-document match takes priority and excludes one copy. `train_bits()` knows the document index, so all nonnegative thresholds are equivalent. `delta_bits()` always uses leave-one-document-out scoring. For external queries, the coverage rule below applies only when there is no whole-document match.

Let the external query $`q`$ have length $`L\gt0`$. In this subsection number positions $`i`$ as $`1,\dots,L`$. At each position, find the longest nonempty suffix of the query prefix that occurs in training. If it occurs exactly once in the entire corpus, record its length $`\ell_i`$ and source document $`e_i`$. Skip all other positions. Shorter unique matches ending here lie inside this span and have the same source. If the longest match occurs more than once, every shorter suffix does too. Define the coverage of the query by document $`e`$ as

$$
r(q,e)=\frac{1}{L}\left\lvert\bigcup_{i:e_i=e}[i-\ell_i+1,i]\right\rvert.
$$

Count integer query positions in the union, counting overlaps once. Select the document of greatest coverage, breaking ties by training order. Exclude the entire source document using §§5.1–5.3 only if the maximum is positive and at least $`\tau`$. The sequence being scored is still $`q`$. Thus `loo=1` requires full coverage by a single source, but the spans can come from different passages in that source.

**Checking the boundary conditions.** The chain rule in §1.1 and normalization in §2.2 assume fixed training statistics. External exclusion selects a source using the entire query, so changing the final token can change the excluded document. When checking `ntp()` by enumerating candidate final tokens, use `bits(..., loo=-1)` to give every candidate the same full training counts.

For example, train on `[[0, 1, 2], [0, 1, 2], [1, 3, 4]]`. The third document uniquely covers both positions of `[3, 4]`, so it is excluded even at `loo=1`. In `[3, 0]` only `3` has a unique source: `loo=0.5` excludes the third document and `loo=0.51` retains all three. The query `[0, 1]` matches both duplicates, giving zero unique coverage and retaining all three even at `loo=0`.

## 6. Document-prefix cache (`cache`)

For both `reads` and `reads books reads`, the longest suffix matching the training corpus is `reads`. The unbounded-order base model therefore makes the same prediction for both. The second prefix offers an extra observation: `books` has already followed `reads` once in this document. The document-prefix cache (`cache=True`) uses such local patterns along with within-document token frequencies.

**Predict, then update.** The prediction for $`w_i`$ uses cache statistics from $`w_{0:i}`$ alone. Use the base distribution for the first token, update the counts after each observation, and reset them at the next document. Leave-one-document-out exclusion removes the training document’s contribution to the base counts. The cache can still use tokens already read in the query.

![The base model processes matching suffixes. The prefix cache then adjusts predictions using local frequencies and suffix matches.](assets/prefix_cache_flow_en.svg)

### 6.1 Hierarchical gated cache structure (324 parameters)

**Two kinds of local counts.** In this section $`d`$ denotes match depth and $`c_{i,d}(y)`$ is the local count of successor $`y`$ when predicting position $`i`$. Depth zero counts token frequencies within the document. At depth $`d\ge1`$, take the last $`d`$ tokens of the prefix as context and count only occurrences whose successor has already been observed. For $`0\le d\le i`$,

$$
c_{i,d}(y)=\sum_{a=d}^{i-1}\mathbf{1}[w_{a-d:a}=w_{i-d:i}]\thinspace\mathbf{1}[w_a=y].
$$

The upper limit $`i-1`$ excludes the token being predicted. At a fixed position and depth, abbreviate $`c(y)=c_{i,d}(y)`$ and write $`Z=\sum_y c(y)`$ for the row total and $`U=\sum_y\mathbf{1}[c(y)\gt0]`$ for the number of distinct successors. For `reads books reads`:

| Depth | Context | Observed successors and counts | $`Z`$ | $`U`$ |
| ---: | :--- | :--- | ---: | ---: |
| 0 | Empty | `reads` twice, `books` once | 3 | 2 |
| 1 | `reads` | `books` once | 1 | 1 |
| 2 | `books reads` | None | 0 | 0 |

**A reference backoff mass $`b_{\mathrm{ref}}`$ independent of the gates.** Higher-order cache queries select gates according to how heavily the base model relies on shorter contexts. To make the bins depend only on counts and query order, recompute $`A_0`$ from §4.3 along the same suffix chain with base gates fixed at $`x=1/2`$, so $`d_{k,b,a}=a/2`$. The base prediction itself still uses the fitted discounts. The reference factors are as follows:

- A nonempty explicit row contributes $`b_{\mathrm{fac}} = (b_0 + 2 b_1 + 3 b_2)/(2 Z) \le 1/2`$ (§2.2); an empty row contributes 1.
- Each implicit uniform span $`[a,b]`$ contributes $`2^{-L}`$ for its actual length $`L=b-a+1`$.

In exact arithmetic, the product satisfies $`b_{\mathrm{ref}}\in(0,1]`$. It equals one for an empty chain or a unigram query. A long product that underflows to zero still falls in `b7 = 6`. Given the query and counts, the bins stay fixed when we differentiate with respect to the gates. The table gives the seven suffix-stage bins `b7` and the four coarse bins `b4` used at the frequency stage of higher-order queries:

| `b7` | Range of $`b_{\mathrm{ref}}`$ | Collapsed `b4` |
| :---: | :--- | :---: |
| 0 | $`b_{\mathrm{ref}} \ge 0.15`$ | 0 |
| 1 | $`0.03 \le b_{\mathrm{ref}} \lt 0.15`$ | 1 |
| 2 | $`5 \times 10^{-3} \le b_{\mathrm{ref}} \lt 0.03`$ | 2 |
| 3 | $`5 \times 10^{-4} \le b_{\mathrm{ref}} \lt 5 \times 10^{-3}`$ | 3 |
| 4 | $`3 \times 10^{-5} \le b_{\mathrm{ref}} \lt 5 \times 10^{-4}`$ | 3 |
| 5 | $`10^{-6} \le b_{\mathrm{ref}} \lt 3 \times 10^{-5}`$ | 3 |
| 6 | $`b_{\mathrm{ref}} \lt 10^{-6}`$ | 3 |

**Two stages of interpolation.** Let $`p_{\mathrm{glob}}`$ be the base distribution. Return it directly for an empty prefix. Otherwise update it once using within-document frequencies. For orders two and above, including unbounded order, follow this with an update for each matching suffix segment and depth band, from shortest to longest. The query order limits suffix depth. Even a unigram query can use frequencies from the entire prefix.

#### Stage 1: Unigram prefix cache ($`d = 0`$)

Let $`Z_0=i`$ be the prefix length, $`U_0`$ the number of distinct tokens, and $`c_0(y)=c_{i,0}(y)`$ the prefix frequency of $`y`$. Set aside the first occurrence of each type. The remaining $`Z_0-U_0`$ occurrences are repeats. The excess-count ratio $`r_0=(Z_0-U_0)/(U_0+4)`$ determines one of six bins `u0_bin`:

- `u0_bin = 0` for $`Z_0=U_0`$, when no token has repeated;
- `u0_bin = 1..5` for $`Z_0\gt U_0`$, according to which of $`(0,1/4)`$, $`[1/4,1)`$, $`[1,4)`$, $`[4,16)`$, and $`[16,\infty)`$ contains $`r_0`$.

Normalizing the first occurrences gives a uniform distribution over observed types. Normalizing the repeats gives the excess-count distribution:

$$
q_{0,\mathrm{unif}}(y) = \frac{\mathbf{1}[c_0(y) \gt 0]}{U_0}, \qquad q_{0,\mathrm{exc}}(y) = \frac{\max(c_0(y) - 1,\thinspace 0)}{Z_0 - U_0}\quad (Z_0 \gt U_0).
$$

If a token has repeated, the inner gate $`\phi_0`$ determines the weight of the excess counts. Otherwise use the uniform distribution directly:

$$
q_{0,\mathrm{loc}}(y) = \begin{cases}
q_{0,\mathrm{unif}}(y), & Z_0 = U_0, \\
\phi_0\thinspace q_{0,\mathrm{exc}}(y) + (1 - \phi_0)\thinspace q_{0,\mathrm{unif}}(y), & Z_0 \gt U_0.
\end{cases}
$$

The outer gate $`\pi_0`$ then determines how much of the base probability to retain:

$$
p_{\mathrm{uni}}(y) = \pi_0\thinspace p_{\mathrm{glob}}(y) + (1 - \pi_0)\thinspace q_{0,\mathrm{loc}}(y).
$$

**Higher-order and independent unigram gates.**

- At orders two and above, including unbounded order, select $`\pi_0`$ from `pi0[4 × 6]` by `(b4, u0_bin)` (24 gates). When repeats occur, select $`\phi_0`$ from `phi0[5]` by `u0_bin - 1` (5 gates).
- At `order=1`, the input is $`P_{\mathrm{emp}}`$ and prediction ends at $`p_{\mathrm{uni}}`$. The unigram objective in §2.3 calibrates 11 dedicated gates: `pi0_u1[6]` (by `u0_bin`) and `phi0_u1[5]` (by `u0_bin - 1`).

#### Stage 2: Within-document suffix matches

Let $`L_i`$ be the length of the longest suffix of $`w_{0:i}`$ with a previously observed successor in this document, or zero if none exists. Unbounded order uses depths 1 through $`L_i`$; finite order $`n`$ uses depths 1 through $`\min(L_i,n-1)`$. After reading $`w_i`$, the new suffix of length $`d+1`$ has a previous occurrence exactly when $`w_i`$ has already followed the old context of length $`d`$. Thus $`L_0=0`$ and

$$
L_{i+1}=\max\bigl(\lbrace 0\rbrace\cup\lbrace d+1:0\le d\le L_i,\thinspace c_{i,d}(w_i)\gt 0\rbrace\bigr).
$$

**Which depths share a step?** A compressed prefix tree (Patricia trie) groups consecutive depths with identical historical match positions into a segment. The octave index $`b(d)=\lceil\log_2 d\rceil`$ partitions depths into bands $`[1,1],[2,2],[3,4],[5,8],[9,16],\ldots`$. Apply one interpolation for each nonempty intersection of a segment and a band, in increasing depth order. One step per intersection is part of the cache model’s definition. The base model’s interval jump in §3.5 preserves the full product of the individual layers.

Gates share parameters by $`\mathrm{ob}=\min(b(d),4)`$. For example, one segment spanning depths 9 through 100 contributes four updates, at 9–16, 17–32, 33–64, and 65–100. All four use `ob=4`.

The local counts $`(Z,U)`$ at each matched node select one of eight bins `zu_bin`:

- For $`U = 1`$ (`zu_bin = 0..3`): $`Z = 1`$, $`Z = 2`$, $`3 \le Z \le 5`$, and $`Z \ge 6`$;
- For $`U \ge 2`$ (`zu_bin = 4..7`): the four ranges of $`Z/U`$ are $`[1,3/2)`$, $`[3/2,3)`$, $`[3,8)`$, and $`[8,\infty)`$.

With one distinct successor, the local distribution assigns it all the mass. With several, the inner gate $`\psi_{\mathrm{rec}}`$ interpolates between a point mass on the most recent successor $`y_{\mathrm{last}}`$ and the empirical distribution $`q_{\mathrm{cnt}}(y)=c(y)/Z`$:

$$
q_{\mathrm{loc}}(y) = \begin{cases}
\mathbf{1}[c(y) \gt 0], & U = 1, \\
\psi_{\mathrm{rec}}\thinspace \mathbf{1}[y = y_{\mathrm{last}}] + (1 - \psi_{\mathrm{rec}})\thinspace \dfrac{c(y)}{Z}, & U \ge 2.
\end{cases}
$$

For $`U\ge2`$, the recency gate uses $`\min(\mathrm{ob},3)`$ to select one of four coarse depth bands (`1`, `2`, `3..4`, `5+`). The outer backoff gate $`\pi_{\mathrm{suf}}`$ is indexed by `(ob, b7, zu_bin)`. Here $`p`$ denotes the evolving predictive distribution, initialized to $`p_{\mathrm{uni}}`$:

$$
p(y) \leftarrow \pi_{\mathrm{suf}}\thinspace p(y) + (1 - \pi_{\mathrm{suf}})\thinspace q_{\mathrm{loc}}(y).
$$

After the last intersection, return $`P_{\mathrm{cache}}(y)=p(y)`$. With no matches, return $`p_{\mathrm{uni}}`$ directly.

**Unbounded-order limit with caching.** For a fixed nonempty prefix, take $`m`$ from §1.3 and $`L_i`$ from this section. Once $`n\ge\max(m+2,L_i+1)`$, both the base distribution and the reference backoff mass have stabilized, and the cache covers every available depth. Finite and unbounded order then use the same gates and interpolation steps, giving the same prediction.

#### 324-parameter layout reference

`lm.cache_params` returns 324 gate probabilities, each in $`[10^{-6},1-10^{-6}]`$. The last column gives offsets within a group. Add the start of the group’s range to obtain the local `cache_params` index. Add another 84 to obtain the global index in §2.3.

| Local index range | Symbol & shape | Count | Indexing & role |
| :--- | :--- | ---: | :--- |
| `0..23` | `pi0[4 × 6]` | 24 | `b4 * 6 + u0_bin`: frequency-stage backoff gate $`\pi_0`$ for higher-order queries |
| `24..28` | `phi0[5]` | 5 | `u0_bin - 1` ($`Z_0 \gt U_0`$): excess-count gate $`\phi_0`$ for higher-order queries |
| `29..308` | `pi_suf[5 × 7 × 8]` | 280 | `(ob * 7 + b7) * 8 + zu_bin`: suffix backoff gate $`\pi_{\mathrm{suf}}`$ |
| `309..312` | `psi_rec[4]` | 4 | `min(ob, 3)` ($`U \ge 2`$): suffix recency gate $`\psi_{\mathrm{rec}}`$ |
| `313..318` | `pi0_u1[6]` | 6 | `u0_bin`: independent `order=1` unigram backoff gate |
| `319..323` | `phi0_u1[5]` | 5 | `u0_bin - 1` ($`Z_0 \gt U_0`$): independent `order=1` excess-vs-uniform gate |
| **Total** | `cache_params` | **324** | **313 higher-order gates + 11 independent `order=1` gates** |

**Normalization check.** Each component sums to one over the vocabulary: $`q_{0,\mathrm{unif}}`$, $`q_{0,\mathrm{exc}}`$ when active, $`q_{\mathrm{cnt}}`$, and $`\mathbf{1}[y=y_{\mathrm{last}}]`$. The inner gates form normalized local distributions. The outer gates interpolate these with a strictly positive input distribution. Since every gate lies in $`(0,1)`$, the final distribution is both normalized and strictly positive.

### 6.2 Numerical example of prefix caching

Predict `books` after `reads books reads` at unbounded order. The longest corpus match is `reads`, with continuation counts `(1, 2)` and $`Z=3`$. Using the fixed absolute discount $`1/2`$ from §1.2 gives $`p_{\mathrm{glob}}(8)\approx0.1905`$. For binning, fixing the gate $`x=1/2`$ gives $`b_{\mathrm{ref}}=(1+2)/(2\times3)=1/2\ge0.15`$ (`b7 = 0`, `b4 = 0`). First calculate by hand with illustrative gates $`\pi_0=0.8`$, $`\phi_0=0.4`$, and $`\pi_{\mathrm{suf}}=0.6`$:

| Stage | Bins & local quantities | Probability of `books` |
| :--- | :--- | :--- |
| Unigram ($`d = 0`$) | $`Z_0 = 3,\thinspace U_0 = 2,\thinspace r_0 = 1/6`$ (`u0_bin = 1`); $`q_{0,\mathrm{unif}} = 1/2,\thinspace q_{0,\mathrm{exc}} = 0,\thinspace q_{0,\mathrm{loc}} = 0.3`$ | $`0.8 \times 0.1905 + 0.2 \times 0.3 \approx 0.2124`$ |
| Suffix `reads` ($`d = 1`$) | $`Z = 1,\thinspace U = 1`$ (`ob = 0, b7 = 0, zu_bin = 0`); $`q_{\mathrm{loc}} = 1`$ | $`0.6 \times 0.2124 + 0.4 \times 1 \approx 0.5274`$ |

Only `reads` has repeated, so `books` has zero mass in the excess-count distribution. Yet the only observed successor of `reads` is `books`, so the local suffix distribution assigns it probability one.

**Checking the fitted parameters.** Use the same five documents as in §2.5. The bins above select local indices `1`, `24`, and `29` in `lm.cache_params`. Starting from the fitted base probability, reconstruct the probability of `8` (`books`) after `[7, 8, 7]`:

```python
import numpy as np
from any_gram import AnyGram

docs = [[u, 4, 5, 6, 7, y] for u, y in [(0, 8), (0, 8), (1, 8), (2, 9)]]
docs.append([3, 10, 7, 9])
with AnyGram().fit(docs) as lm:
    prefix = [7, 8, 7]
    p_glob = lm.ntp(prefix)[8]
    cp = lm.cache_params
    # b_ref = 0.5 -> b7 = 0, b4 = 0; Z0 = 3, U0 = 2 -> u0_bin = 1
    pi0 = cp[0 * 6 + 1]
    phi0 = cp[24 + (1 - 1)]
    # d = 1 (ob = 0), b7 = 0, Z = 1, U = 1 (zu_bin = 0)
    pi_suf = cp[29 + (0 * 7 + 0) * 8 + 0]

    q0_loc = (1 - phi0) * (1 / 2)
    p_uni = pi0 * p_glob + (1 - pi0) * q0_loc
    p_final = pi_suf * p_uni + (1 - pi_suf) * 1.0
    assert abs(p_final - lm.ntp(prefix, cache=True)[8]) < 1e-12
    print(f'{p_glob:.7f}  {p_final:.7f}')  # 0.2162172  0.3932882
```

### 6.3 Joint calibration of cache gates

`fit()` accumulates attributions for both objectives in §2.3 in the same leave-one-document-out pass. After the first token, the unbounded-order path starts from the unigram continuation distribution and applies the base suffix chain, the local frequency update, and the matched cache suffix updates. The unigram path applies its own frequency update directly to the empirical unigram distribution. The two paths share prefix counts. Each reverse pass starts at the reciprocal of its own final probability.

**Propagating weights through the hierarchy.** For a target token, suppose the unbounded-order path has $`m`$ suffix-cache updates. Write $`\pi_s`$ for the outer gate at step $`s`$, with $`s=0`$ denoting the frequency stage. Let $`p_{\mathrm{in},s}`$ and $`q_s`$ be its input and local probabilities. Define

$$
W_s=\frac{1}{P_{\mathrm{cache}}}\prod_{r=s+1}^{m}\pi_r,\qquad
\frac{\partial\ln P_{\mathrm{cache}}}{\partial\pi_s}=W_s(p_{\mathrm{in},s}-q_s).
$$

The partial derivative here is for this use alone. An empty product is one. In the binary-gate formula of §2.5, the outer gate uses $`W_s`$. If an inner gate $`g_s`$ forms $`q_s=g_s u_s+(1-g_s)v_s`$, its derivative is

$$
\frac{\partial\ln P_{\mathrm{cache}}}{\partial g_s}
=W_s(1-\pi_s)(u_s-v_s).
$$

The inner gate therefore uses $`W_s(1-\pi_s)`$. At the frequency stage $`\phi_0`$ compares the excess-count and uniform distributions. At a suffix step $`\psi_{\mathrm{rec}}`$ compares the most recent successor and the empirical distribution. The weight passed to the preceding step is $`W_s\pi_s`$. For the base probability $`p_{\mathrm{glob}}`$ this gives

$$
\frac{\partial \ln P_{\mathrm{cache}}}{\partial p_{\mathrm{glob}}}
= \frac{\pi_0}{P_{\mathrm{cache}}} \prod_{s=1}^{m}\pi_s.
$$

This is $`W`$ in §2.5 for the last base row. If the target has yet to occur in the document, every local distribution assigns it zero probability and $`W=1/p_{\mathrm{glob}}`$. When the cache supplies positive mass, $`W\lt1/p_{\mathrm{glob}}`$, scaling down this token’s contribution to the base gradient.

**Numerical check.** With the illustrative gates in §6.2, $`P_{\mathrm{cache}}\approx0.5274`$. The weight passed back to the base model is $`0.6\times0.8/0.5274\approx0.9101`$. The derivative with respect to $`\phi_0`$ is $`0.6(1-0.8)(0-1/2)/P_{\mathrm{cache}}\approx-0.1138`$, so this token contributes only to $`\Delta\tilde A`$ for $`\phi_0`$. The suffix row has just one successor, leaving $`\psi_{\mathrm{rec}}`$ inactive.

After the pass, the 84 base gates and 313 higher-order cache gates update jointly, and the 11 unigram cache gates update independently. At query time, `cache=False` returns the base distribution and `cache=True` returns the interpolated distribution. To measure the effect of caching on one fitted model, vary only `cache`, holding tokenization, document boundaries, and query order fixed. See [Benchmarks](benchmarks_en.md).

## 7. Verification protocol & references

### Numerical verification

Sections 2.5, 5.3, and 6.2 reconstruct predictions from public parameters for the base model, leave-one-document-out scoring, and the document-prefix cache. To check two computational paths, first fix the corpus, vocabulary, query order, exclusion rule, and cache setting. The table lists checks and acceptance criteria from the [test suite](../tests/test_any_gram.py).

| Property | Procedure and acceptance criterion |
| :--- | :--- |
| Token scores and next-token probabilities | `test_ntp_exactness` enumerates candidate final tokens using full training counts and compares their costs with those computed from `ntp()` for both `cache=False` and `cache=True`. The maximum discrepancy must be at most $`10^{-12}`$ bits and the error in the probability sum at most $`10^{-13}`$. |
| Invariance to document order | `test_document_order_invariance` compares three permutations with the original order. The maximum absolute errors for the 84 base discounts, 324 cache gates, and held-out total bits must be less than $`10^{-13}`$, $`10^{-12}`$, and $`10^{-10}`$, respectively. |
| Tiny LOO probabilities | `test_tiny_loo_miss_keeps_base_and_cache_credit` uses the fitted parameters after a long run of misses to check for positive attributions to both base and cache backoff gates. |
| Independent mathematical check | `test_random_folds` uses a [pure Python reference](../tests/reference.py) to rebuild counts per fold and enumerate prefix match endpoints and octave bands. It checks token costs across orders using public parameters and independently recalibrates all 408 gates from the built-in initial values. Both maximum absolute errors must be below $`10^{-11}`$. |
| Full implicit span | `test_implicit_tail_full_length_and_geometric_credit` checks geometric-tail attributions, the `ntp()` probability ratio, and the token cost difference for a 128-token context. |
| One-pass calibration and persistence | `test_joint_training_and_save_after_replace` checks `train_bits()` against leave-one-out scoring after loading and compares a model saved immediately after `replace()` with a fresh fit on the edited corpus. |
| Unigram cache and fixed-gate perturbation | `test_order1_independent_cache_and_fixed_perturb` checks the 11 unigram cache gates and token probabilities, and compares a fixed-gate delta with a hand calculation. |
| Consistency of leave-one-out scores | `test_parameter_section_and_recalibration` compares `train_bits()`, `bits(docs, loo=1)`, and the sum of per-token costs with caching on and off. It also checks parameters and scores across a save/load cycle. |

These tolerances apply to the inputs and computational paths in the individual tests. To measure estimation error for a replacement perturbation, choose the frozen-gate or recalibrated reference from §2.4. See [Replacement perturbation](perturbation_en.md) and [Testing](../tests/README_en.md).

### References

1. Stanley F. Chen and Joshua Goodman. *An Empirical Study of Smoothing Techniques for Language Modeling*. Harvard University, Technical Report TR-10-98, 1998. (§§1–2: Interpolated Modified Kneser–Ney, continuation counts, and three-tier discounting)
2. A. Blumer, J. Blumer, D. Haussler, A. Ehrenfeucht, M. T. Chen, and J. Seiferas. *The Smallest Automaton Recognizing the Subwords of a Text*. Theoretical Computer Science 40, 1985, pp. 31–55. (§3: Suffix automaton `endpos` equivalence classes and reversed-suffix-tree duality)
3. Yee Whye Teh. [*A Hierarchical Bayesian Language Model Based On Pitman-Yor Processes*](https://aclanthology.org/P06-1124/). COLING–ACL 2006, pp. 985–992. (§1: Hierarchical Pitman–Yor predictive distribution and the one-table-per-type approximation)
