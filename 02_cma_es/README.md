# 2. CMA-ES and the pullback Fisher operator

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/timmurk/hessian-optimization-principles-llm/blob/main/02_cma_es/cma_es.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmurk/hessian-optimization-principles-llm/blob/main/02_cma_es/cma_es.ipynb)

Notebook: [`cma_es.ipynb`](cma_es.ipynb).

**CMA-ES** is a derivative-free optimiser. It samples candidates from a Gaussian $\mathcal N(m, \sigma^2 C)$ and
adapts $C$ from the ranks of their values. On a convex quadratic, $C$ becomes proportional to the inverse Hessian.

Around a point, the Hessian of the KL of the prediction is exactly the pullback Fisher operator $K_l$ from
[experiment 1](../01_pullback_fisher). So a method that never sees a gradient should end up estimating $K_l^{-1}$.
This notebook asks three questions:

1. Does CMA-ES learn $K_l$ by itself?
2. Does starting it from $C_0 = K_l^{-1}$ save evaluations?
3. Does either help on tasks without a useful gradient? Two tasks are tried: changing the model's answer with the
   smallest KL, and choosing bit widths for quantization.

**Run shown here**
- Model: `Qwen/Qwen2.5-0.5B`, fp32, on Kaggle T4 x2, preset `default`.
- Layers 5, 12 and 18; search subspaces of dimension 16; population 16.
- About 55 minutes in total: 15 min for sections 2–3, 12 min for section 4, 21 min for section 5.

## Setup

**Cheap evaluations.** The search moves only the hidden state of the last position, $h_l + Uw$, inside a subspace $U$.
Earlier positions cannot see the last one, so their keys and values are computed once. Each evaluation then costs
one token through the remaining blocks, and all candidates of all running CMA-ES instances go through in one batch.
The notebook checks this fast path against the full model: the largest logit difference over all start layers is
$2 \cdot 10^{-5}$, for logits up to 16.5.

**How well $C$ matches a Hessian $H$.** The measure is the condition number of $C^{1/2} H C^{1/2}$:
- it is 1 when $C \propto H^{-1}$;
- it is $\mathrm{cond}(H)$ when $C = I$.

**Positive control.** An exact quadratic of the same dimension, whose Hessian eigenvalues span $10^4$, with the same
stopping rule. CMA-ES takes log10 cond from **4.0 to 1.32** in 6,064 evaluations. This is what "CMA-ES has learned
the Hessian" looks like at this dimension and stopping point.

## Does CMA-ES find $K$?

**Problems.**
- For each context and layer, $U$ holds the top 16 eigenvectors of $K_l$.
- A hidden target $w^{\ast}$ is placed at a KL distance of $10^{-3}$ … $1$. Every eigen-direction carries the same share
  of that distance.
- CMA-ES minimises $f(w) = \mathrm{KL}(q^{\ast}  \Vert   p(h_l + Uw))$ with $q^{\ast} = p(h_l + Uw^{\ast})$, from $w = 0$ until
  $f \le 10^{-4} f(0)$.

At the minimum, the Hessian is exactly $H^{\ast} = U^\top K_l(h_l + Uw^{\ast}) U$. Its counterpart at the start is
$H_0 = U^\top K_l(h_l) U$.

In total: 6 contexts × 3 layers × 4 distances × 4 starts × 2 seeds = 576 runs, and every run reached the target.

![Learning K](figures/learning_K.png)

*Left:* $\log_{10}\mathrm{cond}(C^{1/2}H^{\ast}C^{1/2})$ along the run, start $C = I$, median and interquartile range; dashed line:
the positive control.

*Middle:* the same at the start, and at the end measured against $H^{\ast}$ and against $H_0$.

*Right:* one problem, the curvature CMA-ES has learned along each eigenvector of $H^{\ast}$, against its eigenvalue.

Start $C = I$, median [95% CI] over contexts and seeds:

| layer | KL distance | at the start | end, vs $H^{\ast}$ | end, vs $H_0$ |
|---|---|---|---|---|
| 5 | 1e-3 | 2.21 [1.99, 2.43] | 1.35 [1.29, 1.49] | 1.37 [1.31, 1.70] |
| 5 | 1 | 2.62 [2.38, 2.99] | 1.71 [1.57, 1.99] | 2.34 [2.22, 2.95] |
| 12 | 1e-3 | 2.13 [1.79, 2.37] | 1.33 [1.21, 1.46] | 1.34 [1.20, 1.43] |
| 12 | 1 | 2.41 [1.53, 2.51] | 1.57 [1.15, 1.65] | 2.07 [1.76, 2.34] |
| 18 | 1e-3 | 2.05 [1.85, 2.16] | 1.38 [1.20, 1.42] | 1.37 [1.22, 1.44] |
| 18 | 1 | 2.41 [1.92, 2.79] | 1.55 [1.24, 1.67] | 1.92 [1.52, 1.98] |

(The notebook prints all four distances.)

What this shows:
- **CMA-ES ends where it ends on an exact quadratic.** Its covariance comes out as close to $K^{-1}$ as it gets on
  the positive control: log10 cond 1.33–1.71 at the end, against 1.32 for the control.
- **What it learns is $K$ at the target.** At small distances, $K$ at the target and $K$ at the start are the same
  thing. At a distance of 1, $C$ matches $K(w^{\ast})$ better than $K(h_l)$: the difference in log10 cond is
  −0.55 [−0.68, −0.41]. The search learns the curvature of the place it converges to, as the theory says.
- **The learned spectrum is compressed.** In the example on the right it is ordered like the eigenvalues of $H^{\ast}$,
  but flatter: at this stopping point CMA-ES has absorbed only part of the spread.

The pre-declared criterion for H1 was that more than half of the starting log condition is removed. It fails, at
0.35 [0.34, 0.36]. The top-16 spectrum of $K$ spans only about two orders of magnitude, so the start is already low,
while the floor CMA-ES reaches is the same as on the quadratic. In hindsight, comparing with the control's end level
would have been the better criterion. The verdict is left as computed.

## Starting from $K^{-1}$

The same runs, compared by the number of evaluations to reach the target:

![Warm start](figures/warm_start.png)

| start | evaluations vs start $I$ (paired, 144 runs per start) |
|---|---|
| $K^{-1}$ | **−21.7%** [−25.9, −17.2], fewer on 78% of problems |
| PCA of hidden states | +55.0% [+50.2, +60.2] |
| $K$ (the wrong way round) | +141.9% [+133.4, +150.3] |

The gain from $K^{-1}$ depends on how far the target is:

| KL distance | 1e-3 | 1e-2 | 1e-1 | 1 |
|---|---|---|---|---|
| start $I$ | 1,901 | 1,882 | 1,998 | 2,332 |
| start $K^{-1}$ | 1,117 | 1,224 | 1,588 | 2,886 |

The gain is −41% near the start and becomes a loss at a distance of 1. This is the same boundary as in
experiment 1: $K$ taken at the starting point describes the landscape up to a KL of about $10^{-2}$ – $10^{-1}$, and
no further. The covariance of hidden states (PCA) is a worse prior than no prior at all.

## Changing the answer with the smallest KL

**Task.** Move $h_l$ so that the model's second choice becomes its top token, keeping the rest of the distribution
as close as possible (the KL of the prediction). There is no useful gradient for "argmax changed".

**Methods,** all in 16-dimensional subspaces:
- **gradient step:** a line search along the gradient of the margin;
- **K step:** the smallest-KL step under the quadratic model, $-H_0^{-1}\nabla m$, with the same line search;
- **CMA-ES** for 4,000 evaluations: in the top-$K$ subspace from $C_0 = I$ and from $C_0 = K^{-1}$, and from
  $C_0 = I$ in a PCA subspace and in a random one.

24 contexts × 3 layers.

![Answer flip](figures/answer_flip.png)

Exact KL at the flip, paired over the problems where both methods succeeded:

| comparison | all layers | layer 5 | layer 12 | layer 18 |
|---|---|---|---|---|
| K step vs gradient step | **−39.7%** [−49.1, −29.9] | −52.9% | −47.2% | −13.8% |
| CMA, $K^{-1}$ start, vs K step | −0.5% [−1.2, +0.3] | +0.5% | −0.5% | −1.4% [−2.3, −0.5] |
| CMA, $K^{-1}$ start, vs $I$ start | +0.0% [−0.6, +0.7] | — | — | — |
| CMA top-$K$ vs PCA subspace | **−17.3%** [−20.2, −14.4] | −15.2% | −16.1% | −20.5% |
| CMA top-$K$ vs random subspace | **−16.9%** [−20.2, −13.7] | −14.6% | −15.0% | −21.0% |

Success rates are 96–100% for every method.

What this shows:
- **The subspace matters most.** Searching along the top eigenvectors of $K$ gives a 17% smaller KL than the other
  subspaces, at the same budget.
- **Within that subspace, the analytic K step is already as good as 4,000 CMA-ES evaluations.** CMA-ES finds only
  1.4% more, on layer 18.
- **The metric matters most early in the network.** The K step beats the plain gradient step by 53% on layer 5 and by
  14% on layer 18.

## Bit widths for quantization

**Allocations.** There are 48 units, the attention and the MLP of each block. Weights are rounded RTN at 2–8 bits.
Four allocations are compared at an average of 3 and 4 bits per weight:
- **uniform;**
- **separable:** greedy, from the KL of one unit alone at 3 bits, assuming an error $\propto 4^{-b}$;
- **CMA-ES from each of the two,** for 100 generations.

**Data.** Calibration uses WikiText-2 *train*, and the scores below are on 250 held-out *test* windows.

![Bit allocation](figures/bit_allocation.png)

| bits | uniform | separable | CMA from uniform | CMA from separable | fp16 |
|---|---|---|---|---|---|
| 3 | **108.9** | 656.9 | 108.9 | 193.9 | 21.0 |
| 4 | 26.24 | **26.00** | 26.24 | **26.00** | 21.0 |

(held-out perplexity)

This part is a negative result, kept as it is:
- **3 bits.** The separable model sends many units to 2 bits. Rounding to 2 bits is far more destructive than
  $4^{-b}$ predicts, so this allocation is six times worse than uniform. CMA-ES started from it cuts the held-out KL by a
  third (−34.1% [−35.1, −33.1]) but stays worse than uniform.
- **CMA from uniform** did not find a single better feasible allocation in 100 generations.
- **4 bits.** The separable allocation is slightly better than uniform (KL −4.6% [−5.9, −3.4]), and CMA-ES adds
  nothing.

Bit allocation needs real sensitivity scores and a search that keeps the budget exactly. These are the subject of
`04_mixed_precision`.

## Hypotheses (fixed before the run)

| | hypothesis | verdict |
|---|---|---|
| H1 | From $C = I$, CMA-ES removes more than half of log cond, and at the largest distance ends closer to $K(w^{\ast})$ than to $K(h_l)$ | not supported: the second half holds, the first fails (0.35, see above) |
| H2 | $K^{-1}$ start needs fewer evaluations than $I$; $K$ start needs more | **supported** |
| H3 | The top-$K$ subspace beats PCA and random subspaces in the flip task | **supported** |
| H4 | On the deepest layer the K step is as good as CMA-ES; on the earliest, CMA-ES is better | not supported: no difference on layer 5, CMA-ES 1.4% better on layer 18 |
| H5 | CMA-ES from the separable allocation lowers held-out KL | supported at 3 bits, not at 4 bits |

## Reproduce

Kaggle, **GPU T4 x2** (section 5 uses the second GPU), **Internet on**, **Save & Run All**. Optional environment
variables:

| variable | values | default |
|---|---|---|
| `CMA_PRESET` | `default` (~1 h), `large` (~3 h), `smoke` | `default` |
| `CMA_MODEL` | a model with LLaMA-style blocks and no sliding window (Qwen2/3, LLaMA, Mistral, SmolLM) | `Qwen/Qwen2.5-0.5B` |
