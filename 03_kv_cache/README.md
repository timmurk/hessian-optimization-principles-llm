# 3. What in the KV cache does the model actually need?

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/timmurk/hessian-optimization-principles-llm/blob/main/03_kv_cache/kv_cache.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmurk/hessian-optimization-principles-llm/blob/main/03_kv_cache/kv_cache.ipynb)

Notebook: [`kv_cache.ipynb`](kv_cache.ipynb).

During generation a transformer keeps the keys and values of every past token, in every layer and head. For long
contexts this KV cache outgrows the model. It can be shrunk in three ways:
- fewer tokens (**eviction**);
- fewer bits per number (**quantization**);
- fewer numbers per token (**low rank**).

**The operator, taken with respect to the cache.** Here the pullback Fisher operator of
[experiment 1](../01_pullback_fisher) is taken with respect to the **cache** $c$, with $g(c)$ the logits of the
tokens that follow it:

```math
K_\text{cache} = J_c^\top F(p)\, J_c, \qquad \mathrm{KL}\big(p \,\|\, p(c+\delta)\big) \approx \tfrac12\,\delta^\top K_\text{cache}\,\delta .
```

It says which tokens, heads and directions of the cache the future predictions can see, and predicts the damage of
any small change to the cache. Every variant below is judged by one number: the exact KL between the next-token
distributions with the full and with the compressed cache.

**Run shown here: an exploratory run without intervals**
- Model: `Qwen/Qwen2.5-0.5B` in fp32 on one Kaggle T4. It has 24 layers and 2 KV heads of dimension 64, so the
  cache takes 6,144 numbers per token, 5.5M for the context.
- Documents: each has a context of 896 tokens (the cache that is compressed), a window of 32 tokens (which
  SnapKV-style rules look at), and a continuation of 128 tokens on which the KL is measured.
- Sample: 2 calibration documents (WikiText-2 *train*), 4 evaluation documents (*test*) and 8 pass keys.

With 4 documents and no confidence intervals, read the numbers as a map of where the differences are, not as a
benchmark. A version with bootstrap intervals over 24–48 documents is the next run.

## Where the curvature sits

The share of $K_\text{cache}$ on each cache entry, $\kappa = \mathbb E_y \Vert P J_c^\top (e_y - p) \Vert^2$, is
estimated for every entry at once from one backward pass with sampled labels.

![Curvature map](figures/curvature_map.png)

- **Keys vs values.** Values carry **87%** of the curvature, keys 13%.
- **By layer.** Four layers carry two thirds of it: layer 0 (25%), 11 (16%), 16 (14%) and 9 (13%).

## Curvature vs attention

![Curvature vs attention](figures/curvature_vs_attention.png)

- **The first token.** It is the attention sink: it receives 34.6% of the attention and carries **68.9%** of the
  curvature. Dropping it is catastrophic, which is what StreamingLLM found empirically.
- **The other tokens.** For them, attention and curvature are only weakly related: Spearman 0.29 over all entries.
  The curvature is spiky, with single tokens far above their neighbours.

## How many directions of the cache matter?

![Effective rank of the cache operator](figures/cache_rank.png)

| predictions | 1 | 4 | 16 | 64 | 128 |
|---|---|---|---|---|---|
| effective rank of $K_\text{cache}$ | 1.7 | 17.4 | 15.7 | 52.6 | 88.6 |
| share of the trace in the top 32 directions | 99% | 84% | 75% | 55% | 45% |

One prediction depends on one or two directions of 5.5M numbers. The rank grows with the number of predictions the
cache serves, roughly in proportion, and stays tiny next to the size of the cache.

## Eviction

Every rule keeps a fraction of the context tokens, separately in every layer and KV head.

![Eviction](figures/eviction.png)

KL to the full cache, mean over the 4 evaluation documents:

| rule | 5% kept | 10% | 20% | 35% | 50% |
|---|---|---|---|---|---|
| random | 4.89 | 4.86 | 4.35 | 2.58 | 2.14 |
| recent window | 4.26 | 4.71 | 4.65 | 4.81 | 4.90 |
| StreamingLLM | 0.319 | 0.235 | 0.150 | 0.120 | 0.066 |
| **H2O** | **0.201** | **0.163** | **0.080** | **0.036** | **0.019** |
| SnapKV | 0.293 | 0.228 | 0.151 | 0.087 | 0.055 |
| Fisher κ, from the window | 0.257 | 0.195 | 0.164 | 0.135 | 0.095 |
| Fisher κ, tempered T = 2 | 0.243 | 0.193 | 0.147 | 0.095 | 0.073 |
| Fisher κ, oracle (uses the continuation) | 0.128 | 0.087 | 0.059 | 0.021 | 0.015 |

**H2O is the best practical rule.**

**The curvature of the actual future predictions (the oracle) is about twice as good as H2O.** So the curvature
is the right thing to keep. Estimated from a short window, though, it does not beat accumulated attention.

**Pass-key retrieval.** A number is hidden in ~900 tokens of filler and asked for at the end; full cache: 8 of 8.

| rule | 5% kept | 10% | 20% |
|---|---|---|---|
| SnapKV | 0/8 | **8/8** | **8/8** |
| StreamingLLM, recent window | 0/8 | 0/8 | 1/8 |
| H2O, random | 0/8 | 0/8 | 0/8 |
| all Fisher κ rules, tempered included | 0/8 | 0/8 | 0/8 |

SnapKV wins here because it keeps what the question attends to. The Fisher scores fail outright, for a reason built
into them: when a prediction is confident, $p$ is nearly one-hot and $F(p) = \mathrm{diag}(p) - pp^\top$ nearly zero.
So a token the prediction relies on completely can still have a tiny curvature. Tempering the distribution did not
recover any pass key here.

## Quantization

Two asymmetric quantizers:
- **per-token**: one group per token and head;
- **KIVI-style**: keys per channel in groups of 32 tokens, values per token.

**Mixed precision.** Every (layer, KV head, K or V) unit gets 2 or 4 bits, 3 on average. Units are ranked either by
the predicted damage $\tfrac12\delta^\top K\delta$ ("Fisher mixed") or by $\Vert\delta\Vert^2$ ("delta mixed"). The
allocation is fitted on the calibration documents and scored on the evaluation documents.

![Quantization](figures/quant_sensitivity.png)

| quantization | 2 bits | 3 bits | 4 bits |
|---|---|---|---|
| per-token | 2.96 | 1.16 | 0.656 |
| KIVI-style | 0.121 | 0.0253 | 0.0045 |
| delta mixed, 3 bits on average | — | 0.0420 | — |
| **Fisher mixed, 3 bits on average** | — | **0.0158** | — |

- **The score is accurate.** For the noise of one unit, $\tfrac12\delta^\top K\delta$ ranks the exact damage with
  Spearman **0.973**; $\Vert\delta\Vert^2$ reaches 0.207.
- **Fisher allocation beats uniform.** At the same 3-bit budget it gives a 38% lower KL than uniform KIVI-style.
  Allocating by $\Vert\delta\Vert^2$ is *worse* than uniform.
- **Where the bits go.** The Fisher allocation gives 4 bits to 29 of 48 key heads and 19 of 48 value heads.
- **Bit splits.** Keys need more bits than values: K4V2 gives 0.040, K2V4 0.082.

## Low rank

Each head's keys and values are 64-dimensional. Storing $r$ coefficients per token keeps $r/64$ of that memory.
- **PCA** keeps the top directions of the data.
- **Fisher-weighted** projection minimises the predicted damage $\sum_s e_s^\top G e_s$ of the reconstruction
  error, with $G$ the per-head matrix of prediction gradients. It keeps the top eigenvectors of $G^{1/2} C G^{1/2}$.

![Low rank](figures/low_rank.png)

| rank (of 64) | 8 | 16 | 32 |
|---|---|---|---|
| PCA, keys and values | 0.648 | 0.450 | 0.235 |
| Fisher-weighted | **0.495** | **0.413** | **0.184** |

**The predictions use few directions of each head.** The effective rank of $G$ is 2.6 for key heads and 19.3 for
value heads. Hence a variant that projects only the keys and quantizes the values:

![Keys at low rank](figures/keys_low_rank.png)

| keys only, rank | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| PCA | 0.607 | 0.560 | 0.478 | 0.297 |
| Fisher-weighted | **0.481** | **0.393** | **0.325** | **0.250** |

**Fisher-weighted projections beat PCA at every rank.** But low rank as a whole is far behind quantization at equal
memory. Keys at rank 8 with 2-bit values keep 12.5% of the cache at KL 0.38, while KIVI-style 2 bits keeps the same
12.5% at KL 0.12.

## All variants on one plot

![Memory trade-off](figures/memory_tradeoff.png)

**Quantization dominates at every memory budget.** Fisher-allocated mixed precision is the best point at 3 bits.
Among the eviction rules, H2O is the best. Low-rank variants lie above both.

## Summary of this run

- **The geometry is real.** The predictions see very few directions of the cache. The curvature sits in the values,
  in a few layers and in the attention sink.
- **Small changes are predicted, large ones are not.**
  - For quantization noise, $\tfrac12\delta^\top K\delta$ ranks the damage almost perfectly, and allocating bits by
    it beats uniform KIVI-style quantization.
  - Eviction is not a small change. There the oracle curvature is the best rule, but estimated from a short window it
    loses to H2O.
  - On retrieval, confident predictions make the Fisher score vanish.
- **Low rank.** Fisher-weighted projections beat PCA, but low rank loses to quantization in this model.

## Reproduce

Kaggle, **GPU T4** (one is used), **Internet on**, **Save & Run All**. The model is set by `KV_MODEL`; the sizes of
context, window and continuation by `KV_SIZES` (default `896,32,128`). LLaMA-style models without sliding-window
attention are supported; Gemma-2/3 are not.
