[Home](../README_en.md) · [Guide](guide_en.md) · **Algorithm** · [Perturbation](perturbation_en.md) · [Implementation](implementation_en.md) · [Benchmarks](benchmarks_en.md) · [Comparison](distinction_en.md) · [Changelog](CHANGELOG_en.md) · [Tests](../tests/README_en.md) &nbsp;|&nbsp; [中文](algorithm.md)

# Mathematical foundations of any-order language modeling

The base model in any-gram uses interpolated Modified Kneser–Ney (MKN) smoothing. Given a prefix, it starts from a unigram distribution and incorporates suffix statistics from shortest to longest to predict the next token. With `cache=True`, the document-prefix cache adjusts this distribution using frequencies and sequences observed earlier in the document.

This **hierarchical gated model** has 408 parameters. In one leave-one-document-out pass, `fit()` collects statistics for two objectives. The unbounded-order objective jointly calibrates 84 base and 313 higher-order cache gates. The unigram objective calibrates the remaining 11 cache gates. **One-pass stationary calibration** takes one projected fixed-point step from the prior modes using the stationarity equations. All query orders share the index and the calibrated parameters.

| Sections | Topics |
| :--- | :--- |
| [1. Interpolated backoff](#1-any-order-interpolated-backoff) · [2. Gated model & calibration](#2-hierarchical-gated-model-and-one-pass-stationary-calibration) | Conditional probabilities, interpolation, 408 gates, and the projected fixed-point step |
| [3. Suffix index](#3-linear-space-index--telescoping-interval-jumps) · [4. Queries](#4-multi-order-queries-complexity-and-ntp--gen) · [5. Exclusion](#5-document-level-leave-one-out) | State compression, multi-order queries, and document exclusion |
| [6. Prefix cache](#6-document-prefix-cache-cache) · [7. Checks and references](#7-verification-protocol--references) | Within-document frequencies, suffix matches, and numerical verification |

## 1. Any-order interpolated backoff

### 1.1 Conditional probabilities and prediction loss

We refer to a tokenizer output token simply as a "word". Let the vocabulary be $`\mathcal V = \lbrace 0, 1, \dots, V - 1 \rbrace`$ of size $`V`$, and write a document of length $`L`$ as $`w_0, \dots, w_{L-1}`$. When predicting $`w_t`$, we have observed $`t`$ preceding tokens, denoted $`h = w_{0:t}`$ (half-open slice). By the chain rule of probability,

$$
P(w_{0:L}) = \prod_{t=0}^{L-1} P(w_t \mid w_{0:t}).
$$

This product is the probability of the first $`L`$ tokens. To predict the end of a document too, include an end token in the sequence. Each document starts with an empty history.

Write $`h_j = w_{t-j:t}`$ for the last $`j`$ tokens, with $`h_0`$ empty. Distinguish three quantities: the **query order** $`n`$ sets the context limit, the **context length** $`j`$ counts the tokens used by the current layer, and the **order of the sequence** $`h_j y`$ including the candidate token $`y`$ is $`k=j+1`$. Even in a sixth-order query, a pair of history tokens followed by a candidate forms a trigram.

A token assigned probability $`p`$ costs $`-\log_2 p`$ bits. For example, $`p=1/4`$ costs two bits. When reporting bit costs, the implementation floors probabilities at $`10^{-300}`$ for the logarithm and clips small negative costs caused by rounding to zero. The total cost is

$$
\ell(P) = \max\Bigl(0,\thinspace -\log_2 \max\bigl(P,\thinspace 10^{-300}\bigr)\Bigr), \qquad \mathcal L = \sum_{d} \sum_{t=0}^{L_d - 1} \ell\bigl(P(w_{d,t} \mid w_{d,0:t})\bigr).
$$

Let $`N_{\mathrm{eval}}`$ count tokens in the evaluation set and $`N_{\mathrm{bytes}}`$ count bytes before tokenization. For positive denominators, perplexity (PPL) and bits per byte (BPB) are

$$
\mathrm{PPL} = 2^{\mathcal L / N_{\mathrm{eval}}}, \qquad \mathrm{BPB} = \frac{\mathcal L}{N_{\mathrm{bytes}}}.
$$

`ppl()` normalizes by token count, so compare perplexities under the same tokenization. `bpb()` and `train_bpb()` normalize by byte count and can compare different tokenizations of the same data. Lower values are better for both metrics.

#### Example corpus

The example corpus contains five documents, 11 distinct tokens, and 28 token occurrences. Spaces delimit tokens. Documents 1 and 2 have identical contents and count separately.

| Doc | Token sequence |
| :---: | :--- |
| 1 | `Wang sits down and reads books` |
| 2 | `Wang sits down and reads books` |
| 3 | `Li sits down and reads books` |
| 4 | `Zhou sits down and reads newspapers` |
| 5 | `Chen rarely reads newspapers` |

Let $`c(s)`$ count occurrences of a string $`s`$ within the training documents. After `reads`, `books` occurs three times and `newspapers` twice, giving relative frequencies $`3/5`$ and $`2/5`$. The only occurrence of `Chen` is followed by `rarely`. Applying the same estimate to `Chen reads newspapers` would assign zero probability to `reads`, even though this word occurs five times in training.

Smoothing assigns nonzero probability to unseen successors. The discount determines the mass removed from observed successors, and the lower-order distribution redistributes that mass over the vocabulary.

### 1.2 Raw counts, continuation counts, and interpolation

Interpolated MKN (Chen & Goodman, 1998) uses raw counts at the requested top order and continuation counts at backoff orders. For the context `reads`, the former count occurrences of `reads` followed by $`w`$; the latter count distinct left neighbors of that pair. The **continuation count** of a string $`s`$ is

$$
c^\ast(s) = \bigl|\lbrace u \in \mathcal V \cup \lbrace \mathrm{SEP} \rbrace : c(u s) \gt 0 \rbrace\bigr|.
$$

Here $`u s`$ prepends $`u`$ to $`s`$. Define $`c(\mathrm{SEP}\thinspace s)`$ as the number of documents starting with $`s`$. Document starts thus contribute a single kind of left neighbor, however many documents start with the same sequence. For the example corpus:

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

#### Unigram bases and the suffix chain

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

The final prediction is $`P_{m_h}`$. Only a layer that reaches the requested order uses raw counts. With fewer than $`n-1`$ words of history, every nonempty context uses continuation counts.

| Condition | Count $`r_y`$ | Discount group |
| :--- | :--- | :--- |
| Finite-order top level ($`j = n - 1`$) | Raw frequency $`c(h_j y)`$ | Order-$`n`$ binned discounts (§2.2) |
| All other layers (including all layers for `order='inf'`) | Continuation count $`c^\ast(h_j y)`$ | Order-$`(j + 1)`$ binned discounts (§2.2) |

**Example with fixed discounts.** The examples in §§1 and 3 set every positive count's discount to $`1/2`$ (the calibrated model uses the 84 discounts from §2). In the example corpus ($`V = 11`$), both `books` and `newspapers` follow only `reads`, so $`c^\ast(\text{books}) = c^\ast(\text{newspapers}) = 1`$; summing $`c^\ast`$ across all 11 words yields 14 (including document-start $`\mathrm{SEP}`$), giving

$$
q_0 = P_0(\text{books}) = P_0(\text{newspapers}) = (1 - \varepsilon)/14 + \varepsilon/11.
$$

When the history is just `reads`:

| Query order | Layer counts (`books`, `newspapers`) | Row total $`Z`$ | Backoff $`\gamma`$ | $`P(\text{books})`$ | $`P(\text{newspapers})`$ |
| :--- | :---: | ---: | :---: | :---: | :---: |
| Order 2 (raw top level) | `(3, 2)` | 5 | $`1/5`$ | $`1/2 + q_0 / 5`$ | $`3/10 + q_0 / 5`$ |
| Order 3+ (continuation layer) | `(1, 2)` | 3 | $`1/3`$ | $`1/6 + q_0 / 3`$ | $`1/2 + q_0 / 3`$ |

With only `reads` as context, an order-two query uses raw counts at the top layer, while an order-three query uses continuation counts at a backoff layer. With $`\varepsilon=10^{-4}`$, the respective probabilities of `books` are approximately **0.5143** and **0.1905**. Both queries assign positive probability to words other than `books` and `newspapers`.

#### Relation to the hierarchical Pitman–Yor process

[Teh (2006)](https://aclanthology.org/P06-1124/) derives Kneser–Ney continuation counting from a hierarchical Pitman–Yor process (HPYP). View each context $`h`$ as a restaurant where each observation of $`h w`$ is a customer ordering dish $`w`$, each table serves a single word, and opening a new table sends one request to the parent restaurant (shorter context). Letting $`t_w`$ be the number of tables serving $`w`$, $`T_\ast = \sum_w t_w`$ total tables, $`d \in [0, 1)`$ the discount, and $`\theta \gt -d`$ the concentration strength, we get

$$
P(w \mid h) = \frac{r_w - d \thinspace t_w + (\theta + d T_\ast) q(w)}{Z + \theta}.
$$

With one table per observed word type, $`t_w=\mathbf{1}[r_w\gt 0]`$. Each longer context $`u h`$ sends at most one observation of $`w`$ to $`h`$, regardless of how often $`u h w`$ occurs. Summing over left neighbors $`u`$ gives $`c^\ast(h w)`$. Setting $`\theta=0`$ gives the single-discount interpolated Kneser–Ney formula. The any-gram base keeps this counting rule and reparameterizes the per-tier discounts as probability gates for unified calibration (§2).

### 1.3 The unbounded-order limit

Fix a nonempty history $`h`$. Let $`m`$ be the length of its longest matching suffix with at least one in-vocabulary successor, or zero if no nonempty suffix qualifies. For $`j\gt m`$ the row acts as the identity. Once $`n-1\gt m`$, the only possible raw-count layer lies beyond all active rows. Every remaining layer uses the same continuation counts and discounts for all larger orders. The base prediction therefore reaches its limit at a finite order:

$$
P^{[n]}(y\mid h)=P^{[\infty]}(y\mid h)=P_m(y), \qquad n\ge m+2.
$$

Here $`P_m`$ denotes the result of starting at $`P_0`$ and applying $`m`$ continuation rows. For `reads`, $`m=1`$ and the prediction stabilizes at order three. For `reads books`, the final word occurs only at document ends, so $`m=0`$ and the prediction stabilizes at order two. An empty history uses $`P_{\mathrm{emp}}`$ at every order.

Section 3.5 derives the product over a full interval of backoff layers. Section 6 covers within-document suffix matches in the document-prefix cache.

## 2. Hierarchical Gated Model and One-Pass Stationary Calibration

The higher-order objective in `fit()` uses unbounded-order probabilities after the prefix cache has adjusted them. Finite-order and uncached queries reuse the resulting base discounts. This section describes the discount parameterization and leave-one-out objectives, derives the calibration step and examines the first-order error from freezing gates.

### 2.1 Discount estimation criterion

Suppose a row has only one observed successor $`x`$, seen once. Write $`q`$ for the shorter-context distribution and $`d_1`$ for the singleton discount. The previous section gives

$$
P(x)=1-d_1+d_1 q(x), \qquad P(y)=d_1 q(y)\quad (y\ne x).
$$

For the same context in a held-out document, a smaller $`d_1`$ reduces the loss if the successor is again $`x`$. A larger $`d_1`$ favors a different successor. A shared discount table pools the loss contributions of rows across held-out documents.

For comparison, classical Modified Kneser–Ney can estimate discounts from a histogram of counts. Write $`n_{k,r}`$ for the number of order-$`k`$ entries with count $`r`$. Where the denominators are nonzero, Chen and Goodman give the estimate

$$
Y_k=\frac{n_{k,1}}{n_{k,1}+2 n_{k,2}},\qquad
D_{k,r}=r-(r+1)Y_k\frac{n_{k,r+1}}{n_{k,r}}\quad(r=1,2,3).
$$

In particular, $`D_{k,1}=Y_k`$ approaches one when doubletons are rare relative to singletons. Leave-one-out fitting evaluates the cost of predicting other documents directly. Both approaches support interpolated backoff; they use different evidence to determine the discounts.

### 2.2 Unified hierarchical gating and base parameterization

**Interpolating the base and cache distributions.** Each base row in §1.2 adds direct mass $`R_y`$ to the lower-order distribution scaled by $`\gamma`$. With caching enabled, the base output initializes a sequence of updates. Each gate $`\pi_\ell`$ retains a fraction of the incoming distribution and assigns the remaining mass to a local distribution $`q_\ell`$:

$$
P_{\mathrm{out}}(y) = \pi_\ell P_{\mathrm{in}}(y) + (1 - \pi_\ell) q_\ell(y), \qquad 0 \lt \pi_\ell \lt 1.
$$

A local distribution may have support on just part of the vocabulary. The unigram base is strictly positive, each nonempty base row has positive backoff weight (proved below), and each cache step retains a positive fraction of its input. Thus in exact arithmetic the final prediction satisfies $`\sum_{y \in \mathcal V} P(y \mid h) = 1`$ and $`P(y \mid h) \gt 0`$. Two tables hold the 408 gates:

| Component | Public property | Shape and size | Returned values |
| :--- | :--- | :--- | :--- |
| Base | `base_params` | `(7, 4, 3)`, 84 values | Absolute discounts by order, row total and successor count |
| Document-prefix cache | `cache_params` | `(324,)`, 324 values | 313 higher-order gates and 11 independent unigram gates (§6) |

**Discount bins.** Rare contexts may have very few observations in other documents. The following three indices select the discount for a successor in a row. Observations in the same bin share a parameter. Array indices start at zero.

| Axis | Groups in array order | Selected by |
| :--- | :--- | :--- |
| Order | 2, 3, 4, 5, 6, 7, 8 or higher | Current layer order $`k=j+1`$ |
| Row total | 1–4, 5–32, 33–256, 257 and above | The total $`Z`$ for the counts used by the layer |
| Successor count | 1, 2, 3 and above | The positive count $`r_y`$ of this successor |

For instance, at order two, the top row for `reads` has total 5 and `books` has count 3, selecting `base_params[0, 1, 2]`. At unbounded order the same row uses continuation counts. Its total is 3 and `books` has count 1, selecting `base_params[0, 0, 0]`. During LOO, choose the bins after exclusion. Orders eight and above share discounts but retain matches of their own lengths.

Let $`r \in \lbrace 0, 1, 2 \rbrace`$ index the successor count tier $`a = r + 1 \in \lbrace 1, 2, 3 \rbrace`$ and $`b \in \lbrace 0, 1, 2, 3 \rbrace`$ index the row-total bin. To place all 408 parameters in the same probability domain $`(0, 1)`$, reparameterize each discount as a probability gate:

$$
x_{k,b,r} = \frac{d_{k,b,r+1}}{r + 1} \in \left[\frac{\eta}{r + 1},\thinspace 1 - \frac{\eta}{r + 1}\right], \qquad \eta = 10^{-4}.
$$

The public `lm.base_params` array returns the decoded absolute discounts $`d_{k,b,r+1} = (r + 1)\thinspace x_{k,b,r} \in [\eta,\thinspace r + 1 - \eta]`$. The 324 prefix-cache gates are bounded to $`[\epsilon_p,\thinspace 1 - \epsilon_p]`$ with $`\epsilon_p = 10^{-6}`$.

**Proposition (positive direct and backoff mass).** Let $`b_0,b_1,b_2`$ count the successors with counts of one, two and at least three in a nonempty row. The gate in bin $`r`$ is at most $`1-\eta/(r+1)\le 1-\eta/3`$. Since $`\sum_{r=0}^2 b_r(r+1)\le Z`$, the total discount satisfies

$$
0 \lt S = \sum_{r=0}^2 b_r(r+1)x_{k,b,r} \le (1-\eta/3)\sum_{r=0}^2 b_r(r+1) \le (1-\eta/3)Z.
$$

Hence $`0\lt\gamma=S/Z\lt1`$. Each observed successor has a count of at least $`r+1`$ in its bin and a discount of at most $`r+1-\eta`$, leaving direct mass $`R_y\ge\eta/Z\gt0`$. By the normalization identity in §1.2, the direct and backoff masses sum to one.

### 2.3 Joint leave-one-out objective and centered Beta prior

Flatten the 84 base gates in row-major order over `(7, 4, 3)` and append the 324 cache gates to form $`p \in \overline{\mathcal B} = \prod_{j=0}^{407} [\varepsilon_j, 1 - \varepsilon_j]`$. Use $`\varepsilon_j = \eta / (1 + (j \bmod 3))`$ for $`0\le j\lt84`$ and $`\varepsilon_j = 10^{-6}`$ for the remaining coordinates.

The built-in initialization table stores each coordinate as an unsigned 16-bit integer $`q_j\in\lbrace0,\dots,65535\rbrace`$. Projecting the midpoint of its quantization interval onto the allowed range gives

$$
c_j = \mathrm{clip}_{[\varepsilon_j,\thinspace 1 - \varepsilon_j]}\left(\frac{q_j + 0.5}{65536}\right).
$$

The value $`c_j`$ serves both as the starting coordinate for `fit()` and as the mode of the Beta prior below. [Offline meta-learning](../tools/README_en.md#differentiating-through-one-calibration-step) differentiates through the calibration step to minimize held-out prediction cost across tasks. See [Reproducing the built-in table](../tools/README_en.md#reproducing-the-built-in-table) for the tasks, starting table and checksums.

When predicting training document $`d`$, keep the vocabulary fixed and compute the base raw and continuation counts on all other documents (§5). The cache uses only the prefix $`w_{d,0:t}`$ already read in this document. Write $`P_n^{(-d)}`$ for the resulting order-$`n`$ distribution. Two disjoint sets of gates have separate leave-one-out objectives:

| Order $`n`$ | Global indices $`J_n`$ | Parameters and role |
| :--- | :--- | :--- |
| $`\infty`$ | $`\lbrace 0,\dots,396\rbrace`$ | **397 gates**: jointly calibrate 84 base discount gates and 313 higher-order cache gates. |
| $`1`$ | $`\lbrace 397,\dots,407\rbrace`$ | **11 gates**: independently calibrate the within-document unigram cache applied to $`P_{\mathrm{emp}}`$. |

For either group, the leave-one-out log-likelihood with a **centered Beta prior**, in natural log units, is

$$
\begin{aligned}
\mathcal L_{\mathrm{MAP}}^{[n]}(p)
&= \sum_{d=1}^{N_{\mathrm{doc}}} \sum_{t=0}^{L_d - 1} \ln P_n^{(-d)}\bigl(w_{d,t} \mid w_{d,0:t};\thinspace p\bigr) \\
&\quad + \kappa \sum_{j\in J_n} \Bigl[c_j \ln p_j + (1 - c_j) \ln(1 - p_j)\Bigr], \qquad \kappa = 2.
\end{aligned}
$$

Each prior is $`\mathrm{Beta}(1+\kappa c_j,\thinspace 1+\kappa(1-c_j))`$, with mode $`c_j`$ and total pseudocount $`\kappa=2`$. The first token uses the empirical unigram distribution after exclusion, so its probability is independent of the gates. Gradient accumulation can start at the second token in each document. Write $`\mathcal L_{\mathrm{MAP}}`$ for either objective below.

`train_bits()` reports prediction cost in bits for the requested query settings, using the convention in §1.1. The prior term enters only during calibration.

**Derivative of one row.** In an explicit base row $`P(y)=R_y+\gamma q(y)`$, put $`r_{\mathrm{hit}}=\min(r_y,3)-1`$, which is $`-1`$ on a miss. By §2.2, the backoff weight $`\gamma=S/Z`$ needs no clipping. Holding $`q(y)`$ fixed gives the partial derivative with respect to this occurrence of $`x_r`$:

$$
\frac{\partial P(y)}{\partial x_r} = \frac{r + 1}{Z}\Bigl(b_r q(y) - \mathbf{1}[r = r_{\mathrm{hit}}]\Bigr).
$$

For this occurrence of a gate, each subsequent base row transmits the derivative with factor $`\gamma`$, and each cache update with factor $`\pi_\ell`$. Multiply the derivative by the product of these factors and divide by the final probability to obtain this occurrence’s contribution to the log-likelihood gradient.

### 2.4 The envelope theorem and conditions for freezing parameters

Let $`s`$ denote a continuous perturbation and $`a`$ a scalar parameter. To compare changes in the optimum and the optimal loss, define

$$
J(a,s)=1+s+\tfrac12(a-s)^2.
$$

The optimum is $`a^\ast(s)=s`$. Starting at $`s=0`$, refitting increases the objective by $`s`$; freezing $`a=0`$ increases it by $`s+s^2/2`$. The parameters differ by $`s`$, yet the objectives differ by just $`s^2/2`$. The two curves on the right share a tangent at the origin.

![Left: discount groups from order two through eight and above. Right: objective changes with refitted and frozen parameters in a smooth example.](assets/loo_mle_envelope_en.svg)

More generally, let $`s`$ vary the data smoothly and let $`p^\ast(s)`$ be a differentiable path of local optima of the same objective $`J`$ with fixed box constraints. The chain rule gives

$$
\frac{\mathrm d}{\mathrm ds}J(p^\ast(s),s)
=\partial_s J(p^\ast(s),s) +
\nabla_p J(p^\ast(s),s)^\top\frac{\mathrm dp^\ast(s)}{\mathrm ds}.
$$

Interior coordinates have zero partial derivative by first-order optimality. Coordinates pinned to the same bound have zero parameter derivative. The last term therefore vanishes, so the frozen and refitted objectives have equal first derivatives. If both curves have bounded second derivatives locally, their difference is $`O(s^2)`$.

**Scope.** For calibration, $`J=-\mathcal L_{\mathrm{MAP}}`$. The single update used in practice generally leaves a stationarity residual. Along a differentiable parameter path, the first-order term omitted by freezing the parameters is exactly the inner product of the gradient and the parameter derivative above.

The evaluation objective in `train_bits()` differs from the calibration objective. Discrete replacements can also change count bins, cache buckets and match positions. The effects of recalibration and fast estimation can be measured separately; see [Replacement perturbation §2.2](perturbation_en.md#22-fixed-parameter-and-refitted-references).

### 2.5 From token gradients to a single projected fixed-point step

At each token position $`t`$, first treat occurrences of a shared gate in different layers as independent variables. Write $`W = \frac{1}{P_{\mathrm{final}}} \frac{\partial P_{\mathrm{final}}}{\partial P_{\mathrm{gate}}}`$ for the derivative of the final log probability with respect to the layer output. Decompose the derivative for each occurrence into two nonnegative attributions $`\Delta \tilde B_j,\thinspace \Delta \tilde A_j`$. Summing by parameter index then recovers the gradient for shared gates by the chain rule.

#### Per-token common-mass elimination (binary gates and explicit base rows)

For any binary convex gate $`P_{\mathrm{gate}}(g) = g\thinspace p_{\mathrm{true}} + (1 - g)\thinspace p_{\mathrm{false}}`$ (covering every prefix-cache gate and each order 2–7 head gate inside an implicit uniform span), extract the gate-invariant common mass $`m = \min(p_{\mathrm{true}}, p_{\mathrm{false}}) \ge 0`$ (**per-token common-mass elimination**):

$$
P_{\mathrm{gate}}(g) = m + g\thinspace (p_{\mathrm{true}} - m) + (1 - g)\thinspace (p_{\mathrm{false}} - m).
$$

At least one parenthesized term is identically zero, so each gate occurrence contributes exclusively to either $`\tilde B_j`$ or $`\tilde A_j`$:

$$
\Delta \tilde B_j = W\thinspace g \max\bigl(p_{\mathrm{true}} - p_{\mathrm{false}},\thinspace 0\bigr), \qquad \Delta \tilde A_j = W\thinspace (1 - g) \max\bigl(p_{\mathrm{false}} - p_{\mathrm{true}},\thinspace 0\bigr).
$$

Direct substitution verifies exact derivative preservation:

$$
\frac{\Delta \tilde B_j}{g} - \frac{\Delta \tilde A_j}{1 - g} = W\thinspace (p_{\mathrm{true}} - p_{\mathrm{false}}) = \frac{\partial \ln P_{\mathrm{final}}}{\partial g}.
$$

The derivative for an explicit base row in §2.3 admits the same decomposition into positive and negative parts. Set $`\delta_r=b_r P_{\mathrm{in}}-\mathbf{1}[r=r_{\mathrm{hit}}]`$. After removing the common mass, bin $`r`$ contributes

$$
\Delta\tilde B_r=W\frac{r+1}{Z}x_r\max(\delta_r,0),\qquad
\Delta\tilde A_r=W\frac{r+1}{Z}(1-x_r)\max(-\delta_r,0).
$$

A bin without a hit contributes only through backoff, so $`\delta_r\ge0`$. In the hit bin, the discount also reduces the target’s direct mass. Thus $`\delta_r=b_r P_{\mathrm{in}}-1`$ can have either sign.

#### Geometric tails and a local MM bound for implicit uniform spans

In an implicit uniform span (§3.5), let $`n`$ count the layers of order eight or higher. If $`n\ge 1`$, the whole tail shares the singleton gate $`x=x_{8,b,0}`$ and its output is

$$
f(x) = (1 - x^n)\thinspace u + x^n\thinspace p_a,
$$

Here $`u=\mathbf{1}[w\in A_v]/g_v`$ and $`p_a`$ is the probability entering the tail after any order 2–7 layers in the span. Vary only the shared variable within this tail. Fix its input and the outer affine map, so $`P_{\mathrm{final}}(x)=C+M f(x)`$ with constants $`C\ge 0`$, $`M\gt 0`$, and $`p_a`$. Write $`W_{\mathrm{cur}}=M/P_{\mathrm{final}}(x)`$. For this local problem, minorization–maximization (MM) uses a lower bound tangent to the log-likelihood at the current point:

$$
\ln\frac{P_{\mathrm{final}}(x')}{P_{\mathrm{final}}(x)}
\ge \Delta\tilde A\ln\frac{1-x'}{1-x}+\Delta\tilde B\ln\frac{x'}{x}.
$$

- **Case 1 ($`p_a \ge u`$):** $`P_{\mathrm{final}}(x') = (C + M u) + M(p_a - u)\thinspace (x')^n`$ is a sum of two nonnegative terms. Jensen's inequality gives $`\Delta \tilde A = 0`$ and $`\Delta \tilde B = W_{\mathrm{cur}}\thinspace n x^n (p_a - u)`$.
- **Case 2 ($`u \gt p_a`$):** Factoring $`1 - (x')^n = (1 - x') \sum_{k=0}^{n-1} (x')^k`$ into $`n`$ nonnegative monomials and applying Jensen's inequality yields the exact Beta-form minorizer attributions

$$
\Delta \tilde A = W_{\mathrm{cur}}\thinspace (1 - x^n)(u - p_a), \qquad \Delta \tilde B = W_{\mathrm{cur}}\thinspace G_n(x)(u - p_a),
$$

with the geometric-tail polynomial

$$
G_n(x) = (1 - x) \sum_{k=1}^{n-1} k\thinspace x^k = \sum_{k=1}^{n-1} (x^k - x^n) \ge 0.
$$

Since $`G_n(x) / x - (1 - x^n)/(1 - x) = -n x^{n-1}`$, the tangent derivative is exact:

$$
\frac{\Delta \tilde B}{x} - \frac{\Delta \tilde A}{1 - x} = -W_{\mathrm{cur}}\thinspace n x^{n-1}(u - p_a) = \frac{\partial \ln P_{\mathrm{final}}}{\partial x}.
$$

**Sharpness of the local bound.** In the limiting model $`P_{\mathrm{final}}(x')=1-(x')^n`$ ($`n\ge 2`$), suppose the Beta-form bound above with coefficients $`c_A,c_B`$ holds on all of $`(0,1)`$. Taking $`x'\to 1^-`$ gives $`c_A\ge 1`$, and tangency at $`x'=x`$ requires $`c_B/x-c_A/(1-x)=-n x^{n-1}/(1-x^n)`$. The geometric construction gives $`c_A=1`$ and $`c_B=G_n(x)/(1-x^n)`$. Increasing $`c_A`$ requires increasing $`c_B`$ as well. The new bound minus the original is then concave with maximum zero at $`x`$. Thus the geometric construction gives the pointwise largest bound in this family for this limiting model.

**Shared parameters and simultaneous updates.** The same $`x`$ may occur in an adjacent explicit row. Varying all its occurrences together can change the outer coefficient $`M`$ or the input $`p_a`$. Likewise, the common mass removed at a binary gate may depend on another gate. The local bounds give exact derivatives, but their sum need not be a joint MM bound.

For example, take two serial backoff gates, each with local hit probability one, and an input probability of $`1/4`$. Then $`P(g,h)=1-3gh/4`$. At $`g=h=1/2`$, each gate has $`\Delta\tilde A=3/13`$ and $`\Delta\tilde B=0`$. Moving both to $`g'=h'=3/4`$ gives an actual log increment $`\ln(37/52)`$ below the sum of the local bounds $`(6/13)\ln(1/2)`$.

#### Numerical evaluation on long backoff chains

For $`n\gt64`$, let $`q=(1-x)/x`$ and $`z=n\ln x`$. The following identities evaluate the two factors needed for geometric-tail attributions without a termwise sum or direct subtraction of nearly equal numbers:

$$
1-x^n=-\mathrm{expm1}(z),\qquad G_n(x)=-\frac{\mathrm{expm1}\bigl(z+\mathrm{log1p}(nq)\bigr)}{q}.
$$

**Backpropagation at tiny probabilities.** After many misses, the forward probability may round to zero in `double`, and its reciprocal can overflow even earlier. During higher-order calibration, work backward from the output. Whenever the current probability is below $`2^{-900}`$, bounds on the gates and integer counts imply a pure backoff at that layer. Since $`\ln(gP_{\mathrm{in}})=\ln g+\ln P_{\mathrm{in}}`$, record the contribution of the backoff factor and continue with the saved input probability:

- A cache backoff gate contributes $`\Delta\tilde B=1`$.
- Tier $`r`$ in an explicit base row contributes $`\Delta\tilde B_r=b_r(r+1)x_r/S`$.
- Each factor in an implicit span contributes one, so the shared tail gate contributes $`\Delta\tilde B=n`$.

All these terms have $`\Delta\tilde A=0`$. Once the probability reaches or exceeds the threshold, take its reciprocal and resume ordinary backpropagation. This retains the attributions even when the forward product underflows. The floor used to report bit costs in §1.1 applies only to scoring.

#### Gradient-induced projected fixed-point map

Sum the attributions by parameter over all documents, positions, and gate occurrences. Adding the prior term gives the exact gradient at the current point $`p`$:

$$
\frac{\partial \mathcal L_{\mathrm{MAP}}(p)}{\partial p_j} = \frac{\tilde B_j(p) + \kappa c_j}{p_j} - \frac{\tilde A_j(p) + \kappa(1 - c_j)}{1 - p_j}.
$$

Hold the attributions evaluated at $`p`$ fixed, replace the denominators by $`u`$ and $`1-u`$, and set the difference to zero. Denote the solution by $`T_j(p)`$. Projecting each coordinate onto its allowed interval defines the simultaneous update:

$$
\boxed{T_j^{\mathrm{clip}}(p) = \mathrm{clip}_{[\varepsilon_j,\thinspace 1-\varepsilon_j]}\left(\frac{\tilde B_j(p)+\kappa c_j}{\tilde A_j(p)+\tilde B_j(p)+\kappa}\right)},\qquad \kappa=2.
$$

If $`\tilde A_j=\tilde B_j=0`$, the map returns the prior center $`c_j`$. In general, before projection the displacement is a positive diagonal rescaling of the gradient:

$$
T_j(p)-p_j=\frac{p_j(1-p_j)}{\tilde A_j(p)+\tilde B_j(p)+\kappa}\thinspace \frac{\partial\mathcal L_{\mathrm{MAP}}(p)}{\partial p_j}.
$$

**Fixed points and stationarity.** Thus $`T^{\mathrm{clip}}(p)=p`$ holds exactly at the KKT stationary points of the box-constrained maximization problem: each partial derivative is zero in the interior, nonpositive at the lower bound, and nonnegative at the upper bound. Projection can only shorten or zero each coordinate displacement. If $`v=T^{\mathrm{clip}}(p)-p\ne 0`$, then $`\nabla\mathcal L_{\mathrm{MAP}}(p)^\top v\gt0`$. This ensures an increase for sufficiently small positive steps along that direction. A full simultaneous step carries no global monotonicity guarantee.

**One-pass stationary calibration.** For each objective, `fit()` applies one simultaneous update $`p^{\mathrm{new}}=T^{\mathrm{clip}}(c)`$. The gradient identity above applies at the starting point $`c`$. To assess stationarity after the update, recompute the attributions at the new parameters and inspect the projected residual $`T^{\mathrm{clip}}(p^{\mathrm{new}})-p^{\mathrm{new}}`$.

**Permutation invariance.** In exact arithmetic, permuting documents only reorders the summands, leaving the LOO objective, total attributions, and update invariant. Each thread accumulates token contributions in `double`, and the reduction across threads uses `long double`. Document order and thread scheduling can change the grouping of floating-point additions, so numerical checks use tolerances (§7).

**Numerical verification of calibrated discounts.** In the encoding of the five documents in §1, `7` denotes `reads`, `8` denotes `books`, and `9` denotes `newspapers`. This example reconstructs the row for `reads` from the calibrated base discounts and computes the conditional probability of `books`.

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

## 3. Linear-space index & telescoping interval jumps

A training stream of length $`M`$ has $`M(M+1)/2`$ nonempty substring intervals. Grouping contexts by their end-position sets allows all members of a group to share forward transitions, reducing index space to $`O(M)`$.

### 3.1 `endpos` equivalence classes

Assume that the training corpus contains at least one token. Use the reserved separator $`\mathrm{SEP}=V\notin\mathcal V`$ to concatenate the $`N_{\mathrm{doc}}`$ documents into a stream of length $`M=N+N_{\mathrm{doc}}+1`$. See [Implementation §2](implementation_en.md#2-index-structures-and-memory-layout) for the all-empty case.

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

Each equivalence class has two properties:
- **Contiguous lengths**: Every member of state $`v`$ is a suffix of its longest string (length $`L_v = \mathrm{len}[v]`$). Dropping leftmost tokens can only enlarge $`E(s)`$; letting $`p(v) = \mathrm{link}[v]`$ be the parent state where $`E(s)`$ strictly enlarges for the first time ($`L_0 = 0`$), state $`v`$ covers the exact contiguous length interval $`L_{p(v)} \lt j \le L_v`$.
- **Identical right extensions**: Appending $`w`$ selects positions in $`E(s)`$ followed by $`w`$ and shifts them by $`+1`$, depending solely on $`E(s)`$ and $`w`$.

The illustrated state covers lengths 2, 3, and 4. Dropping `and` adds end position 31, so the parent is `reads` (length 1). For $`M\ge 3`$, a standard suffix automaton has at most $`2M-1`$ states and $`3M-4`$ transitions. Strings with identical raw counts may still have different continuation counts (§3.4).

### 3.2 End-position sets and the reversed suffix tree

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

| State ID range | Representation | Source of statistics |
| :--- | :--- | :--- |
| $`[0,n_{\mathrm{hot}})`$ | `FlatNode24` | Root and regular explicit nodes, each using 24 bytes for a suffix link, row statistics, and edge information. |
| $`[n_{\mathrm{hot}},n_{\mathrm{states}})`$ | `ColdNode12` | Explicit nodes whose lengths, frequencies, successor statistics, and other fields fit the narrow encoding. |
| $`[n_{\mathrm{states}},B)`$ | `Pair2` | Two occurrences. Store both end positions and read neighbors from the stream. |
| $`[B,B+M)`$ | `Leaf` | One occurrence. Encode end position $`p`$ as $`B+p`$ and read $`T[p+1]`$ when a successor exists. |

Strings occurring at least three times use explicit nodes. In a 64-bit index, a hot `FlatNode` occupies 32 bytes and a cold `ColdNode16W` occupies 16. The training stream length determines whether a `Pair2` uses 8, 9, or 10 bytes. The vocabulary size and the range of destination IDs jointly determine whether edges use 5, 6, 7, or 8 bytes. See [Implementation](implementation_en.md) for details.

### 3.3 Forward transitions via Weiner links

A forward extension $`s\mapsto s w`$ corresponds to a left extension $`s^R\mapsto w s^R`$ in the reversed stream, known as a Weiner link. Suffix array ranks in the reversed stream determine the transition.

**Step 1: group ranks by successor.** Let the suffix at rank $`i`$ start at $`p=\mathrm{SA}_R[i]`$. Its forward end position is $`M-1-p`$. For $`p\gt 0`$, the forward successor is the token immediately before the reversed suffix:

$$
w=T[M-p]=T^R[p-1].
$$

This is the preceding-character operation of the Burrows–Wheeler transform (BWT), excluding $`p=0`$ to avoid wrapping around. Group ranks by $`w`$, preserving the order $`i_0\lt i_1\lt\cdots`$ within a bucket.

**Step 2: rank the left extensions.** Prepending $`w`$ to every suffix in a bucket preserves lexicographic order. Let $`B[w]`$ be the first rank of a suffix starting with $`w`$. Entry $`a`$ in the bucket, counted from zero, would ordinarily map to $`B[w]+a`$. One rank is reserved: the single-token suffix consisting of the final $`\mathrm{SEP}`$ cannot arise by prepending to a nonempty suffix. Writing its rank as $`r_{\mathrm{last}}`$ gives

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

For the three contexts in §3.1, the continuation count depends on the left neighbors of the extended string $`s w`$. Even with identical end positions, the length of the context determines the position of each left neighbor.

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

| Target | Computation of $`c^\ast(s w)`$ |
| :--- | :--- |
| Explicit node $`u`$ | If $`j+1=L_u`$, read `cstar[u]`. If $`j+1\lt L_u`$, the lemma applied to the destination gives 1. |
| `Pair2` | Read $`T[p-j-1]`$ at each of the two end positions $`p`$ and count the distinct left neighbors. |
| `Leaf` | A within-document string with a single occurrence has one left neighbor, possibly the separator. |

`reads newspapers` ends at positions 27 and 32. Positions 25 and 30 contain `and` and `rarely`, so this `Pair2` gives a continuation count of **2**. Both occurrences of `Wang` start a document, so they share a left neighbor and the count is **1**.

**Backoff from rare matches.** The cursor tracks three lengths: the longest match $`l`$, the longest match occurring at least twice $`l_2`$, and the longest occurring at least three times $`l_3`$. From long to short the chain traverses a unique span $`(l_2,l]`$, a two-occurrence span $`(l_3,l_2]`$, then explicit suffix links. The shorter matches advance with the cursor as shadow states.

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

**Computing the interval product.** A context of length $`j`$ has order $`j+1`$, so the layers from $`j=7`$ onward share the singleton gate $`x=x_{8,\mathrm{rbin}(g_v),0}`$. Split the interval into a head of at most six layers and a tail of actual length $`n`$, taking an empty product to be one:

$$
\Pi_{a:b}=\left(\prod_{j=a}^{\min(b,6)}d_j\right)x^n,\qquad n=\max(0,b-\max(a,7)+1).
$$

`Discounts::product` uses a short-span table and prefix products for the head. The tail power table covers $`n\le64`$; for longer tails `std::pow` evaluates the full $`x^n`$. For example, 100 factors of $`0.99`$ give $`0.99^{100}\approx0.3660`$. Base computations in calibration, scoring, next-token prediction, and perturbation all use the actual span length.

**Example of interval composition.** At unbounded order with fixed absolute discount $`1/2`$, let $`p_j = P_j(\text{books})`$. From §1.2, $`p_1 = 1/6 + q_0/3`$. Lengths 2 and 3 form one non-maximal interval with $`g_v = 2`$ (`books`, `newspapers`) and combined product $`\Pi_{2:3} = 1/4`$. Length 4 is maximal with continuation counts `(2, 1)`, $`Z = 3`$, $`S_D = 1`$, $`\gamma_4 = 1/3`$, and $`R_4(\text{books}) = 1/2`$:

$$
\begin{aligned}
p_3 &= \Bigl(1 - \frac{1}{4}\Bigr)\cdot \frac{1}{2} + \frac{1}{4}\thinspace p_1 = \frac{3}{8} + \frac{1}{4}\thinspace p_1, \\
p_4 &= \frac{1}{2} + \frac{1}{3}\thinspace p_3 = \frac{23}{36} + \frac{1}{36}\thinspace q_0.
\end{aligned}
$$

With $`\varepsilon = 10^{-4}`$, the probability of `books` rises from `0.1905` (after `reads` alone) to `0.6409`. The fixed absolute discount $`D(r)=1/2`$ for $`r\gt0`$ gives the unigram base a coefficient of $`(1/3)(1/4)(1/3)=1/36`$. For cache binning, §6 computes a separate reference backoff mass by fixing the gates at $`x=1/2`$. The three absolute discounts are then $`1/2,1,3/2`$. All four reference factors in this example equal $`1/2`$, giving $`b_{\mathrm{ref}}(h)=1/16`$.

## 4. Multi-order queries, complexity, and `ntp` / `gen`

### 4.1 Time and space complexity

Let $`M`$ be the stream length including separators and $`V`$ the vocabulary size. The number of suffix automaton states and transitions is $`O(M)`$. Root transitions and unigram distributions use $`O(V)`$ space. The **base index** therefore uses $`O(M+V)`$ space. Peak training memory also includes construction buffers and the per-thread exclusion tables and prefix caches used for calibration.

| Operation | Complexity analysis |
| :--- | :--- |
| Build the suffix array and LCPs | Prefix doubling takes at most $`O(\log M)`$ rounds, refining unresolved buckets in each round. Scans yield the LCPs and compressed tree. |
| Construct forward edges | Bucket the reversed suffixes and merge targets on virtual trees. On deep trees an LCA query takes $`O(\log S)`$ time for $`S`$ explicit nodes. |
| Calibrate all 408 gates | One document-level LOO pass (§2.5) visits the compressed base layers and prefix-cache path at each position to accumulate attributions for both objectives. After reduction, a closed-form step updates all gates together. |
| Score an observed token with the base | Probe the target edge at each visited explicit node and process a constant number of low-frequency spans. For $`s`$ nodes of maximum degree $`D`$, binary edge searches cost $`O(s\log(2+D))`$. Counting a finite-order top row for the first time costs up to an additional $`O(D)`$. |
| Exclude a document | Each worker also needs a temporary table sized according to the nodes and edges touched by the document (§5). |

### 4.2 Reuse of statistics across orders

All orders share the index and the calibrated gate table built by `fit()`. At finite order $`n\ge2`$, the top layer of length $`n-1`$ uses raw counts. Even when that length falls inside a compressed interval, the top layer has to be evaluated separately from the continuation layers.

When $`L_{p(v)}\lt n-1\le L_v`$, the top layer falls in the interval of node $`v`$. All lengths in this interval share the same raw counts. Let $`b_0,b_1,b_2`$ count successors seen once, twice, and at least three times, respectively. Then

$$
S_D=b_0 d_1+b_1 d_2+b_2 d_{3+}.
$$

`raw_buckets` computes these three counts on demand and retains them for rows with many outgoing edges. Changing orders then only requires substituting the appropriate discounts. For LOO, move each affected successor to its new count bucket after removing the document, then select discounts using the remaining row total. The other successors retain their contributions to the bucket counts even when the row total crosses a bin boundary.

`bits()`, `train_bits()`, `bpb()`, and `train_bpb()` accept an order sequence. Repeated orders are evaluated once and the results retain the requested order. If the longest document has $`L`$ tokens, a prediction can use at most $`L-1`$ preceding tokens. Orders $`n\gt L`$ never reach the raw-count layer. `bits()` and `bpb()` merge these orders into unbounded order. `train_bits()` and `train_bpb()` share one cache entry among these finite orders and keep unbounded order separate because the floating-point reduction order differs. For example, if the longest document has five tokens, `bits(docs, order=[2, 6, 2, 'inf'])` needs just the order-two and unbounded totals to return four entries.

### 4.3 Computing the full vocabulary distribution

For an observed token it suffices to look up its edges on the suffix chain. `ntp()` returns $`V`$ probabilities. To avoid traversing the same chain once per word, expand the recursion of §1. For a base prediction with $`m`$ layers, let $`A_j`$ be the mass passed down by the longer contexts:

$$
A_j=\prod_{i=j+1}^{m}\gamma_i,\qquad A_m=1,\qquad
P_m(w)=A_0 P_0(w)+\sum_{j=1}^{m} A_j R_j(w).
$$

All candidates share the $`A_j`$. Compute them from long contexts to short, write the scaled unigram distribution, then add $`A_j R_j(w)`$ along the outgoing edges of each active row. Given the prefix cursor, expanding the base takes $`O(V+s+E_h)`$ work for $`s`$ compressed steps and $`E_h`$ enumerated edges. Evaluated with all base gates fixed at $`x = 1/2`$, the quantity $`A_0`$ is precisely the reference backoff mass $`b_{\mathrm{ref}}(h)`$ from §§3.5 and 6.

`gen()` advances the cursor and optional prefix cache within a single call. After computing the next probability vector, temperature $`\tau=0`$ selects the smallest ID among the maximizers. Positive temperatures sample in proportion to $`P(w)^{1/\tau}`$. `seed` initializes the random number sequence.

## 5. Document-level leave-one-out

Document-level leave-one-out scoring fixes the vocabulary and calibrated gates. It removes the counts of each training document only while scoring that document. For example, `Zhou` occurs only in document 4. The count of `Zhou sits` falls to zero when scoring document 4 and includes its contribution again when scoring the other documents.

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

For `Pair2` and `Leaf`, compare one or two end positions with the document interval. For $`P_{\mathrm{emp}}`$, subtract the token frequencies in this document. For $`P_{\mathrm{cont}}`$, also determine which left neighbors disappear.

### 5.2 Conditions for removing a left neighbor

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

**Example of left-neighbor exclusion.** Removing document 4 (`Zhou sits down and reads newspapers`) leaves `reads newspapers` alive in document 5, but its extension `and reads newspapers` occurs only in document 4 (Case 2), so left neighbor `and` vanishes and $`c^\ast(\text{reads newspapers})`$ drops from 2 to 1. Conversely, removing document 1 (`Wang sits down and reads books`) lowers $`c(\text{reads books})`$ from 3 to 2, yet `and reads books` still survives in documents 2 and 3, so $`c^\ast(\text{reads books})`$ stays 1.

### 5.3 Leave-one-out counts and discount bins

**Bin selection.** The counts remaining after document exclusion determine the discount bins. Removing document 4 changes the two types of counts for `reads` as follows:

| Counts for `books`, `newspapers` | Before | After | Row-total bin |
| :--- | :--- | :--- | :--- |
| Raw top layer at order two | `(3, 2)` | `(3, 1)` | 5 → 4, moving from the second bin to the first |
| Continuation layer at unbounded order | `(1, 2)` | `(1, 1)` | 3 → 2, staying in the first bin |

The raw count of `books` is still three, but its discount changes with the row. If $`m_1',m_2',m_3'`$ count the successors in the updated categories, select discounts using the new total $`Z'`$ and compute

$$
\gamma'=\frac{m_1' d_1'+m_2' d_2'+m_3' d_{3+}'}{Z'}\quad(Z'\gt0).
$$

For an empty row take $`\gamma'=1`$. At the unigram continuation base, removing document 4 eliminates the document-start link to `Zhou` and the pair `Zhou sits`, so the total falls from 14 to 12. The word `newspapers` still has one left neighbor, `reads`. These counts and the calibrated discounts give the second-order LOO probability of the last token in document 4:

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

**Document starts and duplicates.** Once a prefix of $`e`$ uniquely identifies a training document by its beginning, every longer prefix does too. `leaf_from` records the last index of the first such prefix. If none exists, the boundary can be treated as the document length. A duplicate or a longer document starting with all of $`e`$ can supply the same start-of-document neighbor. `loo=1` excludes one copy for a whole-document match. Identifying that match also requires checking the end boundary.

### 5.4 Overlap thresholds for external documents

`loo` accepts finite numbers up to 1. Negative values use full training counts. For $`0\le \tau=\mathrm{loo}\le 1`$, an exact whole-document match takes priority and excludes one copy. `train_bits()` and `delta_bits()` score each model's own training corpus, so all nonnegative thresholds are equivalent there. For an external query with only a partial match, the threshold determines whether to exclude a source document.

Let $`q`$ be a nonempty query of length $`L`$ with no exact whole-document match. At each position $`i`$ (numbered from 1), find the longest suffix of the query prefix that occurs in training. If it occurs only once, its training position identifies a source document $`e_i`$. Write $`\ell_i`$ for the suffix length. All shorter unique matches ending at this position are contained in this span and have the same source. If the longest match occurs more than once, no shorter match ending here can be unique.

$$
r(q,e)=\frac{1}{L}\left\lvert\bigcup_{i:e_i=e}[i-\ell_i+1,i]\right\rvert.
$$

Intervals contain integer query positions. Select the earliest training document maximizing $`r(q,e)`$. Exclude it only when the maximum is positive and at least $`\tau`$. Exclusion removes the entire source document using §5.1–5.3, while prediction still follows $`q`$. In particular, at `loo=1`, spans from one source must cover all query positions. The spans can come from separate locations in that source.

The chain rule in §1.1 and normalization in §2.2 apply to fixed training counts. External exclusion selects a source using the entire query, so changing the final token can change the excluded document. When enumerating candidate final tokens to check `ntp()`, use `bits(..., loo=-1)` to keep the full training counts for every candidate.

For example, train on `[[0, 1, 2], [0, 1, 2], [1, 3, 4]]`. The third document uniquely covers both positions of `[3, 4]`, so it is excluded even at `loo=1`. In `[3, 0]` only `3` has a unique source: `loo=0.5` excludes the third document and `loo=0.51` retains all three. The query `[0, 1]` matches both duplicates, giving zero unique coverage and retaining all three even at `loo=0`.

## 6. Document-prefix cache (`cache`)

The document prefix cache (`cache=True`) adjusts the global prediction using word frequencies and sequences observed earlier in the current document. For the prefix `reads books reads`, the longest suffix matching the training corpus is `reads`. The cache also records one occurrence of `reads books` in this document.

**Predict, then update.** When predicting $`w_i`$, the cache contains only $`w_{0:i}`$ from the current document. Use the global distribution for the first token, update the counts after every observation, and reset at the next document. Excluding a training document affects global counts only. Tokens already read in the query remain available.

![The base model processes matching suffixes. The prefix cache then adjusts predictions using local frequencies and suffix matches.](assets/prefix_cache_flow_en.svg)

### 6.1 Hierarchical gated cache structure (324 parameters)

**Two kinds of counts.** Let $`d`$ denote match depth. Depth zero counts tokens in the current prefix. At depth $`d\ge 1`$, look for earlier occurrences of the last $`d`$ tokens in the same document, counting only those whose successor has already been observed. Let $`c(y)`$ count successor $`y`$, $`Z`$ count all successors, and $`U`$ count distinct successors. For `reads books reads`:

| Depth | Context | Observed successors and counts | $`Z`$ | $`U`$ |
| ---: | :--- | :--- | ---: | ---: |
| 0 | Empty | `reads` twice, `books` once | 3 | 2 |
| 1 | `reads` | `books` once | 1 | 1 |
| 2 | `books reads` | None | 0 | 0 |

**Parameter-independent reference backoff mass $`b_{\mathrm{ref}}`$.** The cache selects gates according to how strongly the base backs off. To make the bins depend only on counts and query order, compute a second value of $`A_0`$ from §4.3 along the same suffix chain, multiplying the backoff factors with all base gates fixed at $`x = 1/2`$ (so $`d_{k,b,a} = a/2`$). The base prediction itself uses the calibrated discounts.

- A nonempty explicit row contributes $`b_{\mathrm{fac}} = (b_0 + 2 b_1 + 3 b_2)/(2 Z) \le 1/2`$ (§2.2); an empty row contributes 1.
- Each implicit uniform span $`[a,b]`$ contributes $`2^{-L}`$ for its actual length $`L=b-a+1`$.

In exact arithmetic the product gives $`b_{\mathrm{ref}}\in(0,1]`$ (one for an empty chain or `order=1`). A long product that underflows to zero still falls in `b7 = 6`. For a given query and counts, the bin is independent of all gate values, so it stays fixed when differentiating with respect to the gates. The table gives the seven bins `b7` and the four coarse bins `b4` used in the unigram stage:

| `b7` | Range of $`b_{\mathrm{ref}}`$ | Collapsed `b4` |
| :---: | :--- | :---: |
| 0 | $`b_{\mathrm{ref}} \ge 0.15`$ | 0 |
| 1 | $`0.03 \le b_{\mathrm{ref}} \lt 0.15`$ | 1 |
| 2 | $`5 \times 10^{-3} \le b_{\mathrm{ref}} \lt 0.03`$ | 2 |
| 3 | $`5 \times 10^{-4} \le b_{\mathrm{ref}} \lt 5 \times 10^{-3}`$ | 3 |
| 4 | $`3 \times 10^{-5} \le b_{\mathrm{ref}} \lt 5 \times 10^{-4}`$ | 3 |
| 5 | $`10^{-6} \le b_{\mathrm{ref}} \lt 3 \times 10^{-5}`$ | 3 |
| 6 | $`b_{\mathrm{ref}} \lt 10^{-6}`$ | 3 |

**Two stages of interpolation.** Write $`p_{\mathrm{glob}}`$ for the base distribution from §1.2. Return it directly for an empty prefix. Otherwise, update it once using within-document token frequencies. For orders two and above, then apply updates for matching suffixes from short to long.

#### Stage 1: Unigram prefix cache ($`d = 0`$)

Let $`Z_0 = i`$ be the prefix length, $`U_0`$ the number of distinct tokens in $`w_{0:i}`$, and $`c_0(y)`$ the prefix count of token $`y`$. Partition the excess-count ratio $`r_0 = (Z_0 - U_0) / (U_0 + 4)`$ into 6 bins `u0_bin`:

- `u0_bin = 0` when $`Z_0 \le U_0`$ (no repeated token yet in the prefix);
- `u0_bin = 1..5` when $`Z_0 \gt U_0`$, using the ranges $`(0,1/4)`$, $`[1/4,1)`$, $`[1,4)`$, $`[4,16)`$, and $`[16,\infty)`$ for $`r_0`$, respectively.

Define the uniform-support distribution $`q_{0,\mathrm{unif}}`$ and excess-count distribution $`q_{0,\mathrm{exc}}`$, mixed by gates $`\phi_0`$ and $`\pi_0`$:

$$
q_{0,\mathrm{unif}}(y) = \frac{\mathbf{1}[c_0(y) \gt 0]}{U_0}, \qquad q_{0,\mathrm{exc}}(y) = \frac{\max(c_0(y) - 1,\thinspace 0)}{Z_0 - U_0}\quad (Z_0 \gt U_0),
$$

$$
q_{0,\mathrm{loc}}(y) = \begin{cases}
q_{0,\mathrm{unif}}(y), & Z_0 = U_0, \\
\phi_0\thinspace q_{0,\mathrm{exc}}(y) + (1 - \phi_0)\thinspace q_{0,\mathrm{unif}}(y), & Z_0 \gt U_0,
\end{cases}
$$

$$
p_{\mathrm{uni}}(y) = \pi_0\thinspace p_{\mathrm{glob}}(y) + (1 - \pi_0)\thinspace q_{0,\mathrm{loc}}(y).
$$

**Higher-order gates vs. independent `order=1` gates.**

- For `order >= 2` (including `order='inf'`): $`\pi_0`$ indexes `pi0[4 × 6]` (24 gates, by `(b4, u0_bin)`), and $`\phi_0`$ indexes `phi0[5]` (5 gates, by `u0_bin - 1` whenever $`Z_0 \gt U_0`$).
- For `order == 1`: no suffix stage runs and the incoming distribution is $`P_{\mathrm{emp}}`$ directly, so `order=1` uses 11 dedicated gates: `pi0_u1[6]` (by `u0_bin`) and `phi0_u1[5]` (by `u0_bin - 1`). In the same document-level LOO pass, `fit()` takes one projected fixed-point step (§2.5) for these 11 gates on their separate unigram LOO MAP objective.

#### Stage 2: Within-document suffix matches

Let $`L_i`$ be the length of the longest suffix of $`w_{0:i}`$ with a previously observed successor in this document, or zero if none exists. Unbounded queries use depths 1 through $`L_i`$; at finite order $`n`$ the last depth is $`\min(L_i,n-1)`$. Let $`c_{i,d}(y)`$ be the successor count at position $`i`$ and depth $`d`$, with $`c_{i,0}(y)`$ equal to the prefix frequency. After reading $`w_i`$, the suffix of length $`d+1`$ has a historical match exactly when $`w_i`$ previously followed the context of length $`d`$. Thus $`L_0=0`$ and

$$
L_{i+1}=\max\bigl(\lbrace 0\rbrace\cup\lbrace d+1:0\le d\le L_i,\thinspace c_{i,d}(w_i)\gt 0\rbrace\bigr).
$$

A Patricia trie groups consecutive depths with the same set of historical match positions into a single segment. The octave index $`b(d)=\lceil\log_2 d\rceil`$ partitions positive depths into $`[1,1],[2,2],[3,4],[5,8],[9,16],\ldots`$. Each nonempty intersection of a segment and an octave interval contributes one gating step, in increasing depth order. Parameters are shared by $`\mathrm{ob}=\min(b,4)`$. For example, a single segment spanning depths 9 through 100 contributes four updates, at 9–16, 17–32, 33–64, and 65–100, all with `ob=4`.

Classify the node's local counts $`(Z, U)`$ into 8 bins `zu_bin`:

- For $`U = 1`$ (`zu_bin = 0..3`): $`Z = 1`$, $`Z = 2`$, $`3 \le Z \le 5`$, and $`Z \ge 6`$;
- For $`U \ge 2`$ (`zu_bin = 4..7`): $`Z / U \lt 3/2`$, $`[3/2, 3)`$, $`[3, 8)`$, and $`\ge 8`$.

The local suffix distribution $`q_{\mathrm{loc}}(y)`$ mixes the most recent successor $`y_{\mathrm{last}}`$ with the empirical count ratio $`q_{\mathrm{cnt}}(y) = c(y) / Z`$:

$$
q_{\mathrm{loc}}(y) = \begin{cases}
\mathbf{1}[c(y) \gt 0], & U = 1, \\
\psi_{\mathrm{rec}}\thinspace \mathbf{1}[y = y_{\mathrm{last}}] + (1 - \psi_{\mathrm{rec}})\thinspace \dfrac{c(y)}{Z}, & U \ge 2,
\end{cases}
$$

where the recency gate $`\psi_{\mathrm{rec}}`$ activates when $`U \ge 2`$ and indexes 4 coarse depth bands via $`\min(\mathrm{ob}, 3)`$ (`1`, `2`, `3..4`, `5+`). Starting with $`p=p_{\mathrm{uni}}`$, each octave step applies a convex update with backoff gate $`\pi_{\mathrm{suf}}`$ (indexed by `(ob, b7, zu_bin)`):

$$
p(y) \leftarrow \pi_{\mathrm{suf}}\thinspace p(y) + (1 - \pi_{\mathrm{suf}})\thinspace q_{\mathrm{loc}}(y).
$$

After the last matched octave step, return $`P_{\mathrm{cache}}(y)=p(y)`$. With no matching suffix, return $`p_{\mathrm{uni}}`$ directly.

#### 324-parameter layout reference

`lm.cache_params` returns 324 probability gates, each bounded in $`[10^{-6},\thinspace 1 - 10^{-6}]`$:

| Local index range | Symbol & shape | Count | Indexing & role |
| :--- | :--- | ---: | :--- |
| `0..23` | `pi0[4 × 6]` | 24 | `b4 * 6 + u0_bin`: higher-order unigram backoff gate $`\pi_0`$ |
| `24..28` | `phi0[5]` | 5 | `u0_bin - 1` ($`Z_0 \gt U_0`$): higher-order unigram excess-vs-uniform gate $`\phi_0`$ |
| `29..308` | `pi_suf[5 × 7 × 8]` | 280 | `(ob * 7 + b7) * 8 + zu_bin`: suffix backoff gate $`\pi_{\mathrm{suf}}`$ |
| `309..312` | `psi_rec[4]` | 4 | `min(ob, 3)` ($`U \ge 2`$): suffix recency gate $`\psi_{\mathrm{rec}}`$ |
| `313..318` | `pi0_u1[6]` | 6 | `u0_bin`: independent `order=1` unigram backoff gate |
| `319..323` | `phi0_u1[5]` | 5 | `u0_bin - 1` ($`Z_0 \gt U_0`$): independent `order=1` excess-vs-uniform gate |
| **Total** | `cache_params` | **324** | **313 higher-order gates + 11 independent `order=1` gates** |

**Exact normalization.** Each component ($`q_{0,\mathrm{unif}}`$, $`q_{0,\mathrm{exc}}`$, $`q_{\mathrm{cnt}}`$, and $`\mathbf{1}[y = y_{\mathrm{last}}]`$) sums to 1 over $`\mathcal V`$, and every gate lies strictly in $`(0, 1)`$, so every serial step is a strict convex combination preserving normalization and positivity.

### 6.2 Numerical example of prefix caching

Predict `books` after `reads books reads` at unbounded order. The longest corpus match is `reads`, with continuation counts `(1, 2)` and $`Z = 3`$. The fixed absolute discount of $`1/2`$ in §1.2 gives $`p_{\mathrm{glob}}(\text{books}) \approx 0.1905`$. For cache binning, fixing $`x=1/2`$ gives $`b_{\mathrm{ref}} = (1 + 2)/(2 \times 3) = 1/2 \ge 0.15`$ (`b7 = 0`, `b4 = 0`). With illustrative gates $`\pi_0 = 0.8`$, $`\phi_0 = 0.4`$, and $`\pi_{\mathrm{suf}} = 0.6`$:

| Stage | Bins & local quantities | Probability of `books` |
| :--- | :--- | :--- |
| Unigram ($`d = 0`$) | $`Z_0 = 3,\thinspace U_0 = 2,\thinspace r_0 = 1/6`$ (`u0_bin = 1`); $`q_{0,\mathrm{unif}} = 1/2,\thinspace q_{0,\mathrm{exc}} = 0,\thinspace q_{0,\mathrm{loc}} = 0.3`$ | $`0.8 \times 0.1905 + 0.2 \times 0.3 \approx 0.2124`$ |
| Suffix `reads` ($`d = 1`$) | $`Z = 1,\thinspace U = 1`$ (`ob = 0, b7 = 0, zu_bin = 0`); $`q_{\mathrm{loc}} = 1`$ | $`0.6 \times 0.2124 + 0.4 \times 1 \approx 0.5274`$ |

**Example with calibrated parameters.** On the five documents of §2.5, reconstruct the exact cached probability of `8` (`books`) after `[7, 8, 7]` from `lm.cache_params`:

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

`fit()` accumulates attributions for both objectives in §2.3 in the same leave-one-document-out pass. At each position after the first token, the unbounded-order path starts from the continuation base, applies the base suffix chain, and then applies the unigram cache and matched suffix updates. The order-one path applies its own unigram cache directly to the empirical unigram distribution. Both paths share prefix counts but accumulate attributions using their own final probabilities.

Suppose the unbounded-order path has $`m`$ suffix-cache steps with backoff gates $`\pi_s`$. For the target token with base probability $`p_{\mathrm{glob}}`$, the weight passed back to the base is exactly

$$
\frac{\partial \ln P_{\mathrm{cache}}}{\partial p_{\mathrm{glob}}}
= \frac{\pi_0}{P_{\mathrm{cache}}} \prod_{s=1}^{m}\pi_s.
$$

This is $`W`$ from §2.5 for the last base row. With no matching suffix, the empty product is 1. If the target has yet to occur in the document, every local distribution assigns it zero probability, so $`W=1/p_{\mathrm{glob}}`$. If the cache contributes positive mass to the target, then $`W\lt1/p_{\mathrm{glob}}`$, reducing the contribution of this token to the base gradient.

After the pass, the 84 base gates and 313 higher-order cache gates update jointly, and the 11 unigram cache gates update independently. At query time, `cache=False` returns the base distribution and `cache=True` returns the interpolated distribution. To measure the effect of caching on one fitted model, vary only `cache`, holding tokenization, document boundaries, and query order fixed. See [Benchmarks](benchmarks_en.md).

## 7. Verification protocol & references

### Numerical verification

The examples in §§2, 5, and 6 reconstruct predictions for the base model, document exclusion, and prefix caching from public gate parameters. Use the [test suite](../tests/test_any_gram.py) to check the following properties:

| Property | Procedure and acceptance criterion |
| :--- | :--- |
| Token scores and next-token probabilities | `test_ntp_exactness` runs with `cache=False` and `cache=True`. Enumerate the vocabulary and compare each final token cost with the cost computed from `ntp()`. Allow at most $`10^{-12}`$ bits of discrepancy and $`10^{-13}`$ error in the sum of probabilities. |
| Invariance to document order | `test_document_order_invariance` compares three permutations with the original order. The maximum absolute errors for the 84 base discounts, 324 cache gates, and held-out total bits must be less than $`10^{-13}`$, $`10^{-12}`$, and $`10^{-10}`$, respectively. |
| Tiny LOO probabilities | `test_tiny_loo_miss_keeps_base_and_cache_credit` checks that base and cache backoff gates both receive positive attributions after many misses. |
| Full implicit span | `test_implicit_tail_full_length_and_geometric_credit` checks geometric-tail attributions, the `ntp` probability ratio, and the token cost difference for a 128-token context. |
| One-pass calibration and persistence | `test_joint_training_and_save_after_replace` checks `train_bits()` against leave-one-out scoring after loading and compares a model saved immediately after `replace()` with a fresh fit on the edited corpus. |
| Independent `order=1` cache gates and fast perturbation | `test_order1_independent_cache_and_fast_perturb` verifies the 11 independent `order=1` cache gates and their analytical perturbation path. |
| Consistency of leave-one-out scores | `test_parameter_section_and_recalibration` compares `train_bits()`, `bits(docs, loo=1)`, and the sum of per-token costs with caching on and off. It also checks parameters and scores across a save/load cycle. |

These checks compare different paths through the same model. Editing the corpus and recalibrating introduces a different comparison; see [Perturbation](perturbation_en.md) and [Testing](../tests/README_en.md).

### References

1. Stanley F. Chen and Joshua Goodman. *An Empirical Study of Smoothing Techniques for Language Modeling*. Harvard University, Technical Report TR-10-98, 1998. (§§1–2: Interpolated Modified Kneser–Ney, continuation counts, and three-tier discounting)
2. A. Blumer, J. Blumer, D. Haussler, A. Ehrenfeucht, M. T. Chen, and J. Seiferas. *The Smallest Automaton Recognizing the Subwords of a Text*. Theoretical Computer Science 40, 1985, pp. 31–55. (§3: Suffix automaton `endpos` equivalence classes and reversed-suffix-tree duality)
3. Yee Whye Teh. [*A Hierarchical Bayesian Language Model Based On Pitman-Yor Processes*](https://aclanthology.org/P06-1124/). COLING–ACL 2006, pp. 985–992. (§1: Hierarchical Pitman–Yor predictive distribution and the one-table-per-type approximation)
