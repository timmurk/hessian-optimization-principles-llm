# 1. The pullback Fisher operator

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/timmurk/hessian-optimization-principles-llm/blob/main/01_pullback_fisher/pullback_fisher.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmurk/hessian-optimization-principles-llm/blob/main/01_pullback_fisher/pullback_fisher.ipynb)

Notebook: [`pullback_fisher.ipynb`](pullback_fisher.ipynb). Everything is written from scratch in PyTorch: a forward
pass that can restart from any layer, the matrix-free operator, the spectrum, the token scores and the comparisons.

**Run shown here**
- Model: `Qwen/Qwen2.5-0.5B` (24 blocks, hidden size 896), fp32, on one Kaggle T4, preset `default`.
- Prompts: 17 in total. One sentence is used for the illustrations (the Eiffel Tower, whose next token is " Paris"
  with p = 0.991). The other 16 are random 64-token windows of WikiText-2 *test*. Each prompt predicts the token
  that follows it.
- Intervals are 95% bootstrap intervals over prompts.

## The operator

Let $f$ be everything after layer $l$, with logits $z = f(h)$. Then $K_l v = J^\top F(p) J v$ is computed in three
steps:
1. `jvp` gives $u = Jv$;
2. the softmax Fisher acts as $F(p)u = p \odot u - p (p^\top u)$;
3. a `vjp` pulls the result back.

`quad(v)` needs the `jvp` alone, since $v^\top K v = u^\top F(p) u$.

## How far does $\tfrac12 v^\top K v$ predict the KL?

The check uses six layers and two kinds of direction:
- five random directions;
- the gradient direction $J^\top(e_y - p)$.

Each direction is scaled so that the predicted KL hits a target between $10^{-6}$ and $1$. The plot shows the ratio
exact / predicted, as a median over prompts with its interval shaded. A value of 1 means the quadratic form is exact.

![KL check](figures/kl_check.png)

Largest target at which the whole interval lies inside [0.8, 1.25]:

| layer | 0 | 5 | 9 | 14 | 18 | 23 |
|---|---|---|---|---|---|---|
| random directions | 1e-3 | 1e-3 | 1e-2 | 1e-2 | 1e-2 | 1e-2 |
| gradient direction | 1e-3 | 1e-2 | 1e-2 | 1e-2 | 1e-2 | 1e-1 |

**Beyond that range the two kinds of direction diverge, and the gap is widest on early layers.**
- Along random directions the exact KL is *larger* than predicted: higher-order terms add to it. At a predicted
  KL of 1 it is 5.3 times the prediction on layer 0 and 1.09 on layer 23.
- Along the gradient direction the exact KL is *smaller*, because the softmax saturates: 0.38 of the prediction on
  layer 0.

The fewer blocks remain after the layer, the larger the region where the quadratic form holds.

**The KL at $v = 0$ is about $10^{-17}$.** This is the numerical floor. It requires normalising the reference
distribution in float64, as the notebook does. A float32 softmax over the 152k-token vocabulary leaves a floor of
about $10^{-5}$, which shows up as a fake plateau on the left of this plot.

## Spectrum and effective rank

- **Top eigenvalues:** the 16 largest come from subspace iteration.
- **Traces:** $\mathrm{tr} K$ and $\mathrm{tr} K^2$ come from Hutch++. It is exact on the top-16 subspace and uses
  Hutchinson's estimator on the rest.
- **Effective rank:** $r_\mathrm{eff} = (\mathrm{tr} K)^2/\mathrm{tr} K^2$.

![Spectrum](figures/spectrum.png)

| layer | 0 | 5 | 9 | 14 | 18 | 23 |
|---|---|---|---|---|---|---|
| $r_\mathrm{eff}$, median [95% CI] | 5.1 [3.2, 9.5] | 4.4 [2.4, 10.5] | 4.6 [4.1, 12.3] | 5.0 [4.1, 22.3] | 9.0 [5.2, 46.3] | 16.6 [5.6, 65.5] |
| share of $\mathrm{tr} K$ in the top 16 | 0.91 | 0.92 | 0.91 | 0.90 | 0.81 | 0.66 |

The state has about 39k numbers, yet the prediction depends on a handful of directions. Only near the output does
the rank grow.

## Observable vs prediction-null directions

At layer 12, compare steps of equal norm: inside the span of the top-16 eigenvectors, orthogonal to it, and fully
random. The common norm is chosen so that steps inside the span change the prediction by a KL of about $10^{-3}$,
where the quadratic form has just been checked. All KLs are exact. On each prompt, the median KL inside is divided by
the median KL outside.

![Anisotropy](figures/anisotropy.png)

- KL inside / outside: geometric mean **34,464 [22,910, 57,195]** over the 17 prompts.
- Range over prompts: 10,292 to 892,813.

## Which earlier tokens the prediction reads from

The curvature on token $s$ is $\kappa_{l,s} = \mathbb E_{y\sim p} \Vert  P_s J_l^\top (e_y - p) \Vert ^2$, where $P_s$ keeps
only position $s$. It is estimated in two parts:
- the 16 most likely labels are summed exactly;
- the rest of the probability mass is sampled.

Left: the example sentence, log10 share of $\kappa$ per token and layer. Right: the share on the predicting
position (the last one) and on the first token, as a median over prompts.

![Token curvature](figures/token_curvature.png)

- **Predicting position.** Its share of the curvature grows from **0.30** [0.05, 0.39] at layer 0 to **0.93**
  [0.91, 0.97] at layer 22.
- **Example sentence.** Until about layer 20, a large part of the curvature sits on "Eiffel" and on the words just
  before the prediction ("over the city of").
- **First token.** It carries almost none of this curvature (≤ 0.01 on every layer).

## Pruning token updates with κ

At layer 12, the block's update is kept only for some tokens; the others pass through unchanged. Three rankings
decide which tokens to skip:
- lowest $\kappa$;
- lowest attention weight received;
- random.

The damage is the KL of the next-token prediction.

![Pruning](figures/pruning.png)

| tokens skipped | κ vs attention weight | κ vs random |
|---|---|---|
| 10% | −85.1% [−92.7, −70.5], κ lower on 94% | −99.6% [−99.8, −99.1] |
| 30% | −73.0% [−85.0, −50.3], κ lower on 88% | −98.7% [−99.1, −98.1] |
| 50% | −71.6% [−84.3, −51.9], κ lower on 88% | −97.2% [−98.3, −95.3] |

## A bridge to quantization

Quantizing a weight matrix to 4 bits (RTN, groups of 128) changes its block's output by $\delta$. Two predicted
damages are compared against the exact KL of the prediction:
- $\tfrac12 \delta^\top K_{l+1} \delta$, with $K$ taken at the next block;
- the plain squared error $\Vert \delta\Vert ^2$.

![Quantization bridge](figures/quantization_bridge.png)

Spearman correlation with the exact KL over all 168 matrices (24 blocks × 7):

| score | Spearman |
|---|---|
| ½ δᵀKδ | **0.997** [0.994, 0.999] |
| ‖δ‖² | 0.704 [0.605, 0.778] |

The heat map shows the predicted damage per matrix. `down_proj` of block 2 and the MLP of the last block stand out.

## Three small models

The model comparison uses the first two prompts at three relative depths. It measures:
- the effective rank of $K$;
- the inside / outside KL ratio at the middle layer.

![Model comparison](figures/model_comparison.png)

| model | $r_\mathrm{eff}$ range | KL inside / outside |
|---|---|---|
| Qwen2.5-0.5B | 3.2 – 11.4 | 24,788 [17,413, 35,286] |
| SmolLM2-360M | 4.6 – 8.2 | 23,953 [18,108, 31,684] |
| Qwen3-0.6B-Base | 3.5 – 13.0 | 24,818 [24,506, 25,134] |

The three architectures have the same picture: a low-rank operator, and a gap of four orders of magnitude between
observable and null directions. With two prompts per model, this is a sanity check, not a measurement.

## Reproduce

Kaggle, **GPU T4 x2**, **Internet on**, **Save & Run All**. Optional environment variables:

| variable | values | default |
|---|---|---|
| `DEMO_PRESET` | `default`, `large`, `smoke` | `default` |
| `DEMO_MODEL` | any LLaMA-style model id | `Qwen/Qwen2.5-0.5B` |
| `DEMO_COMPARE` | comma-separated model ids for the comparison | `Qwen/Qwen2.5-0.5B,HuggingFaceTB/SmolLM2-360M,Qwen/Qwen3-0.6B-Base` |
