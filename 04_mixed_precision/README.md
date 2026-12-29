# 4. Which weights can be stored in 4 bits?

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/timmurk/hessian-optimization-principles-llm/blob/main/04_mixed_precision/mixed_precision.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmurk/hessian-optimization-principles-llm/blob/main/04_mixed_precision/mixed_precision.ipynb)

Notebook: [`mixed_precision.ipynb`](mixed_precision.ipynb).

Rounding every weight matrix of a model to 4 bits saves memory and costs quality. With a few extra bits on average
(4.5 bits per weight, say), some matrices can stay in 8 bits. The question is which ones.

**The score.** Quantizing a matrix of block $l$ changes the block's output by $\delta$. To second order, the next-token
distribution then changes by

```math
\Delta\mathrm{KL} \approx \tfrac12\, \delta^\top K_{l+1}\, \delta ,
```

with $K_{l+1}$ the pullback Fisher operator of [experiment 1](../01_pullback_fisher). One forward-mode `jvp` gives
this number for any $\delta$. The notebook scores every matrix with it, spends the extra bits by several rules, and
measures held-out perplexity.

**Run shown here**
- Model: `Qwen/Qwen2.5-0.5B` in fp32 on one Kaggle T4, preset `default`.
- Quantization: round-to-nearest (RTN), symmetric, groups of 128 inputs.
- Units: matrices that inference engines fuse share one bit width. That makes four units per block: `qkv`, `o`,
  `gate_up`, `down`; 96 units and 358M quantized weights in total. Embeddings, norms and the output head stay in full
  precision.
- Calibration: 24 windows of 512 tokens from WikiText-2 *train*, 16 scored positions each.
- Evaluation: 146 windows of 1024 tokens from WikiText-2 *test* and 73 from C4 validation.

## Does the score predict the real damage?

Each point is one unit rounded to 4 bits alone, with everything else in full precision. The score is set against the
exact KL of the prediction after running the rest of the network.

![Score vs exact damage](figures/score_vs_exact.png)

| score | Spearman with the exact KL, 96 units |
|---|---|
| ½ δᵀKδ | **0.996** [0.985, 0.999] |
| ‖δ‖² | 0.628 [0.464, 0.762] |

- **Accuracy.** The predicted and exact KL agree in value too, not only in rank: the median ratio is 0.996.
- **Calibration size.** A single calibration window already ranks the units with Spearman 0.98–0.997.
- **Where the damage is.** The heat map (right) shows it is largest in `down` of block 2 and in the MLP of the last
  block, and smallest in `o`.

## Spending the budget

All units start at 4 bits; moving one to 8 bits costs 4 bits × its size. The rules differ only in the order of
upgrades, which go on while the average stays within 4.5 bits:
- **geom:** largest predicted gain per weight, $(\text{pred}_4 - \text{pred}_8)/n$;
- **delta:** the same with $\Vert\delta\Vert^2$;
- **edge:** first and last blocks first.

![Bit plans](figures/bit_plans.png)

**geom keeps 35 units in 8 bits and delta 16, for the same budget.** The reason is that geom ranks gain per weight.
The `qkv` units are small (grouped-query attention has few key/value heads) yet sensitive, so geom spends the budget
on nearly all of them. It never spends any on `gate_up`, the largest unit. The other two rules make different
choices:
- **delta** upgrades whole late blocks;
- **edge** upgrades the first and last blocks.

**The plans are stable** when the calibration windows are resampled. The 8-bit set of geom overlaps with the
resampled ones by 0.83–0.94 (Jaccard), that of delta by 1.00.

## Perplexity at 4.5 bits per weight

![Perplexity](figures/perplexity.png)

| plan | WikiText-2 ppl | gap closed | C4 ppl | gap closed |
|---|---|---|---|---|
| fp32 | 14.20 | — | 21.82 | — |
| uniform 4 bits | 19.60 | 0% | 30.65 | 0% |
| **geom** | **16.54** | **56.6%** [55.5, 57.7] | **25.17** | **62.0%** [59.7, 63.8] |
| delta | 17.24 | 43.7% [42.7, 44.7] | 26.41 | 48.0% [46.0, 49.7] |
| edge | 18.27 | 24.6% [23.7, 25.4] | 28.38 | 25.7% [24.2, 27.1] |
| uniform 8 bits | 14.21 | — | 21.85 | — |

"Gap closed" is the share of the perplexity gap between uniform 4 bits and fp32 that the extra half bit recovers.

Pre-declared comparisons, paired over the same windows:

| comparison | WikiText-2 | C4 |
|---|---|---|
| geom vs delta | **−4.05%** [−4.34, −3.74] | **−4.68%** [−5.13, −4.22] |
| geom vs edge | −9.46% [−9.91, −9.01] | −11.28% [−12.05, −10.58] |
| delta vs edge | −5.64% [−5.96, −5.32] | −6.93% [−7.47, −6.39] |
| geom vs uniform 4 bits | −15.58% [−16.07, −15.10] | −17.86% [−18.63, −17.06] |

**geom beats delta on both datasets and on every calibration resample:** −3.8 to −4.7%, each interval below zero.
**The gap closed hardly depends on the calibration text:** 55.8–56.5% on WikiText-2 and 61.2–62.0% on C4 across
the resamples.

## The whole trade-off curve

The scores serve every budget, so a sweep costs only the evaluations (WikiText-2).

![Budget sweep](figures/budget_sweep.png)

| bits per weight | geom | delta | edge |
|---|---|---|---|
| 4.25 | **17.31** | 17.62 | 19.09 |
| 4.5 | **16.54** | 17.24 | 18.27 |
| 5.0 | **15.84** | 16.19 | 16.95 |
| 6.0 | 15.07 | 15.11 | 15.73 |

geom has the lowest perplexity at every budget. The lead over delta is largest at 4.5 bits and almost gone at 6 bits,
when most units are in 8 bits anyway.

## Scope

- **One model, round-to-nearest only.** GPTQ reduces the error of every rule, and the differences between rules can
  shrink or change with it. In earlier GPTQ runs on an H100, geom was the best rule on 4 of 5 models, closing about
  34–40% of the gap.
- **What the intervals cover.** Intervals over windows describe the variation of the evaluation text, and the
  calibration resamples that of the calibration text. Neither covers other models or other quantization formats.

## Reproduce

Kaggle, **GPU T4** (one is used), **Internet on**, **Save & Run All**. Optional environment variables:

| variable | values | default |
|---|---|---|
| `GQ_PRESET` | `default` (~1 h), `large` (~2 h), `smoke` | `default` |
| `GQ_MODEL` | a causal LM with LLaMA-style blocks | `Qwen/Qwen2.5-0.5B` |
| `GQ_BUDGET` | average bits per weight for sections 6–8 | `4.5` |
| `GQ_EVAL_LEN` | evaluation window length | `1024` |
