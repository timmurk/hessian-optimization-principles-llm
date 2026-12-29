# 7. Fisher-weighted GPTQ

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/timmurk/hessian-optimization-principles-llm/blob/main/07_fisher_gptq/fisher_gptq.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmurk/hessian-optimization-principles-llm/blob/main/07_fisher_gptq/fisher_gptq.ipynb)

Notebook: [`fisher_gptq.ipynb`](fisher_gptq.ipynb).

GPTQ quantizes a linear layer $Z = WX$ so that its output on calibration inputs changes as little as possible:

```math
\min_{\widehat W}\ \sum_n \big\Vert(\widehat W - W)\, x_n\big\Vert^2 = \mathrm{tr}\big(\Delta W\, H\, \Delta W^\top\big), \qquad H = \sum_n x_n x_n^\top .
```

Here every token and every output channel counts the same. The model's prediction does not see them the same way. The
pullback Fisher operator ([experiment 1](../01_pullback_fisher)) says how much the prediction sees a change of a layer
output, and that varies over orders of magnitude across tokens and directions. This experiment weights GPTQ's Hessian
by it, so that the quantization error lands where the prediction does not look.

**Prior work.** Weighting GPTQ by gradients of the end loss is the idea of **GuidedQuant** (Kim et al., ICML 2025). It
uses the *empirical* Fisher (gradients of the loss of the calibration text) averaged over groups of output channels.
The notebook implements that construction and the one that follows from the paper: gradients with labels **sampled from
the model itself**. Their second moment is exactly the pullback Fisher, so the objective becomes the KL to the
full-precision model rather than the loss of the text.

## Variants

All use the same GPTQ solver, groups of 128 inputs and damping; only the Hessian differs. $g_n$ is the gradient of
$\log p(y)$ with respect to the layer's output at token $n$.

| variant | Hessian of a linear layer |
|---|---|
| **RTN** | none (round to nearest) |
| **GPTQ** | $\sum_n x_n x_n^\top$ |
| **κ-GPTQ** | $\sum_n w_n x_n x_n^\top$, with $w_n$ the expected $\Vert g_n\Vert^2$ for labels sampled from the model |
| **κ-GPTQ, shuffled** | the same weights, permuted over the tokens of each window (control) |
| **K-GPTQ, channel groups** | one Hessian per group of output channels, weighted by the sampled-label Fisher of that group |
| **GuidedQuant-style** | as the previous one, but with gradients of the true next tokens (empirical Fisher) |

**Run shown here**
- Model: `Qwen/Qwen2.5-0.5B` in fp32 on one Kaggle T4, preset `default`. All 168 linear layers are quantized (358M
  weights) at 4 and 3 bits.
- Calibration: 64 windows of 512 tokens from WikiText-2 *train*. There were 2 sampled label vectors per window and
  4 channel groups.
- Evaluation: 146 windows of 1024 tokens from WikiText-2 *test*, 73 from C4 validation, and 500 LAMBADA passages.
- Intervals are 95% bootstrap intervals over windows, and comparisons are paired.

The solver was checked on a random layer: GPTQ halves the Hessian-weighted error of RTN (ratio 0.49 at 4 bits, 0.53 at
3 bits).

## Where the prediction looks

![Token weights](figures/token_weights.png)

The κ weights are very uneven.
- The **effective share of tokens** has a median of 0.18 over layers, down to 0.002. That means a few tokens carry most
  of the weight.
- Along one window the weight of a token varies over eight orders of magnitude. The variation is largest in the last
  block.
- The first (attention-sink) token is not what dominates: its median share is 0.3%.

## Perplexity

![Perplexity](figures/perplexity.png)

| configuration | WikiText-2 ppl | C4 ppl | LAMBADA |
|---|---|---|---|
| fp32 | 14.20 | 21.82 | 51.8% |
| RTN, 4 bits | 16.96 | 26.03 | 36.4% |
| GPTQ, 4 bits | 15.39 | 24.37 | 42.2% |
| κ-GPTQ, 4 bits | 15.25 | **24.06** | 42.4% |
| κ-GPTQ shuffled, 4 bits | 15.51 | 24.58 | 41.0% |
| K-GPTQ channel groups, 4 bits | 15.24 | 24.15 | 42.8% |
| GuidedQuant-style, 4 bits | **15.22** | 24.09 | **45.2%** |
| RTN, 3 bits | 54.10 | 73.36 | 14.6% |
| GPTQ, 3 bits | 22.93 | 39.12 | 27.8% |
| κ-GPTQ, 3 bits | 22.02 | 39.43 | 28.0% |
| κ-GPTQ shuffled, 3 bits | 24.08 | 41.21 | 22.8% |
| K-GPTQ channel groups, 3 bits | **21.89** | **38.21** | 28.0% |
| GuidedQuant-style, 3 bits | 22.25 | 39.04 | **29.2%** |

Paired change of perplexity against plain GPTQ (negative is better):

![Paired change vs GPTQ](figures/paired_vs_gptq.png)

| comparison | 4 bits, WikiText-2 | 4 bits, C4 | 3 bits, WikiText-2 | 3 bits, C4 |
|---|---|---|---|---|
| κ-GPTQ vs GPTQ | −0.90% [−1.18, −0.61] | −1.26% [−1.73, −0.83] | −3.98% [−4.73, −3.22] | +0.79% [−0.14, +1.73] |
| K-GPTQ channel groups vs GPTQ | −0.99% [−1.26, −0.71] | −0.91% [−1.31, −0.50] | **−4.55%** [−5.21, −3.85] | **−2.31%** [−3.27, −1.33] |
| GuidedQuant-style vs GPTQ | −1.11% [−1.36, −0.85] | −1.16% [−1.69, −0.67] | −2.96% [−3.74, −2.18] | −0.21% [−1.24, +0.90] |
| K-GPTQ vs GuidedQuant-style | +0.12% [−0.11, +0.36] | +0.26% [−0.16, +0.71] | −1.63% [−2.26, −0.99] | −2.11% [−3.09, −1.14] |
| κ-GPTQ vs shuffled weights | −1.65% [−1.95, −1.37] | −2.09% [−2.48, −1.73] | −8.55% [−9.21, −7.86] | −4.31% [−5.36, −3.19] |

- **Every Fisher-weighted variant beats plain GPTQ at 4 bits** on both sets, by about 1%. That closes 9–14% of what
  GPTQ leaves between 4 bits and fp32. Among the three, the differences are within the intervals.
- **At 3 bits, the sampled-label Fisher with channel groups (K-GPTQ) is the only variant better than GPTQ on both
  sets:** −4.6% on WikiText-2 and −2.3% on C4. It also beats the GuidedQuant-style variant on both sets. So at
  3 bits, which labels the Fisher is computed with matters: the model's own predictions give a better objective than
  the true text.
- **Token weights alone (κ-GPTQ)** help on WikiText-2 at 3 bits but not on C4. The channel groups are what make the
  gain transfer.
- **The control works.** Shuffling the same weights over tokens makes GPTQ *worse* (+0.8% at 4 bits, +5% at 3 bits
  against GPTQ). The gain comes from which tokens get the weight, not from reweighting as such.
- **LAMBADA** shows no clear difference between GPTQ and any weighted variant (intervals of ±3–4 points over 500
  passages). The GuidedQuant-style variant has the highest accuracy at both bit widths, +3.0 points [−0.2, +6.2] at
  4 bits, but its interval includes zero.

## Hypotheses

Pre-declared in the notebook. "Lowest bit width" is 3 bits.

| | hypothesis | result |
|---|---|---|
| H1 | GPTQ beats RTN at every bit width (sanity check) | **supported**: −9.3% / −6.4% at 4 bits, −58% / −47% at 3 bits |
| H2 | K-GPTQ with channel groups beats GPTQ at 3 bits on both sets | **supported**: −4.55% / −2.31% |
| H3 | κ-GPTQ beats GPTQ at 3 bits on both sets | **not supported**: −3.98% on WikiText-2, +0.79% (no clear difference) on C4 |
| H4 | κ-GPTQ beats its own weights shuffled over tokens at 3 bits | **supported**: −8.55% / −4.31% |
| H5 | K-GPTQ is at least as good as the GuidedQuant-style variant at 3 bits | **supported**, and better: −1.63% / −2.11% |
| H6 | the gain of K-GPTQ over GPTQ is larger at 3 bits than at 4 bits | **supported**: −4.55% / −2.31% against −0.99% / −0.91% |

## Scope

- **One small model.** The quantization is weight-only, with groups of 128, and the Hessians come from full-precision
  activations. Sequential GPTQ (each block calibrated on the outputs of already quantized blocks), act-order and other
  bit widths can change the size of the differences.
- **Coarse channel groups.** The channel-group variants average the Fisher over 4 groups of output channels, as
  GuidedQuant does. Finer groups are closer to the full objective and cost more Hessians.
- **What the intervals cover.** They describe the variation of the evaluation text, not of the calibration set or of
  other models.

## Reproduce

Kaggle, **GPU T4**, **Internet on**, **Save & Run All**. In the run shown, the gradients took 1 minute and
quantizing every layer with every variant 37 minutes; evaluation comes on top. Optional environment variables:

| variable | values | default |
|---|---|---|
| `FG_PRESET` | `default`, `large`, `smoke` | `default` |
| `FG_MODEL` | a causal LM with LLaMA-style blocks | `Qwen/Qwen2.5-0.5B` |
| `FG_TEXT` | local text file for offline calibration | download |
