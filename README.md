# Hessian optimization principles in LLMs

Experiments on the second-order geometry of language-model predictions. They accompany the paper
*Predictive Geometry of Hidden Trajectories in Transformers* (Mudarisov, Burtsev, Petrova, State; NeurIPS 2026):
[arXiv](https://arxiv.org/abs/2609.37717) · [OpenReview](https://openreview.net/forum?id=2abHWd81WV) ·
[code of the paper](https://github.com/timmurk/Predictive-Geometry-of-Hidden-Trajectories-in-Transformers).

Move a hidden state $h_l$ at layer $l$ by a small vector $v$. To second order, the next-token distribution changes by

```math
\mathrm{KL}\big(p \,\|\, p(h_l + v)\big) \approx \tfrac12\, v^\top K_l\, v, \qquad K_l = J_l^\top F(p)\, J_l ,
```

where:

- $J_l$ is the Jacobian of everything after layer $l$;
- $F(p) = \mathrm{diag}(p) - pp^\top$ is the Fisher information of the softmax.

$K_l$ is the **pullback Fisher operator**. It is the Hessian of the KL at the current point and the Gauss-Newton part
of the Hessian of the cross-entropy. It tells which directions of the hidden state the prediction can see, and how
strongly. It is never built as a matrix: everything here only needs products $K_l v$, i.e. one `torch.func.jvp` and one
`vjp`.

This repository asks where that Hessian is useful in practice. Uses so far: probing, pruning, quantization,
derivative-free search, KV-cache compression, GPTQ quantization, distillation and the analysis of RL post-training. Each directory is one experiment with a
self-contained notebook and a README that shows the figures of a finished run.

## Experiments

| # | Directory | Question | Status |
|---|---|---|---|
| 1 | [`01_pullback_fisher`](01_pullback_fisher) | How good is $\tfrac12 v^\top K v$ as a KL predictor, how low is the rank of $K$, which tokens the prediction reads from, and can $K$ rank token updates and quantization errors? | results |
| 2 | [`02_cma_es`](02_cma_es) | Does CMA-ES, which estimates an inverse Hessian from samples alone, rediscover $K$? Does starting it from $K^{-1}$ help? | results |
| 3 | [`03_kv_cache`](03_kv_cache) | What the predictions need from the KV cache: Fisher-weighted eviction, quantization and low rank, against StreamingLLM, H2O, SnapKV and KIVI | exploratory results (4 documents, no intervals) |
| 4 | [`04_mixed_precision`](04_mixed_precision) | Which weight matrices to keep in 8 bits: bit allocation by $\tfrac12\delta^\top K\delta$ against simpler rules, across budgets | results (RTN, one model) |
| 5 | [`05_distillation`](05_distillation) | Forward, reverse and skew KL for distilling small students; later with per-token curvature weights | first run: training failed, being fixed |
| 6 | [`06_rl_geometry`](06_rl_geometry) | Where RL and SFT checkpoints move the hidden states relative to what the prediction sees, and whether that explains RL's Razor | results (5 public checkpoints; 5 more pending a rerun) |
| 7 | [`07_fisher_gptq`](07_fisher_gptq) | GPTQ with a Hessian weighted by the pullback Fisher (token- and channel-weighted), against plain GPTQ and a GuidedQuant-style empirical Fisher | results (one model, 4 and 3 bits) |

## Results so far

All on `Qwen/Qwen2.5-0.5B` (experiment 6: checkpoints of that size) on a Kaggle T4, with 95% bootstrap intervals
over prompts.

**Experiment 1**
- **Accuracy of the quadratic form.** It matches the exact KL within ±25% up to a predicted KL of $10^{-3}$ on layer 0,
  and up to $10^{-2}$ on layers 9–18.
- **Low rank.** The effective rank of $K_l$ is about 5 on layers 0–14 and rises to 17 on the last layer, against a
  state of ~39k numbers.
- **Anisotropy.** At equal norm, a step inside the top-16 eigenvectors changes the prediction $3.4 \cdot 10^4$ times
  more than a step orthogonal to them.
- **Quantization.** For 4-bit rounding of 168 weight matrices, $\tfrac12\delta^\top K\delta$ ranks the real damage
  with Spearman 0.997. The squared error $\Vert \delta\Vert ^2$ reaches 0.70.

**Experiment 2**
- **What CMA-ES learns.** Starting from $C = I$, CMA-ES makes its covariance markedly more like $K^{-1}$. At the
  point where it stops, the curvature it has not yet absorbed is at the level reached on an exact quadratic
  (log10 condition ≈ 1.3–1.6).
- **Warm start.** Starting from $K^{-1}$ saves 22% of the evaluations; starting from $K$ itself costs 142% more.
- **Changing the model's answer.** Searching in the top eigenvectors of $K$ finds a change of the top token with a
  17% smaller KL than PCA or random subspaces. The analytic step in the metric $K$ is as good as CMA-ES.

**Experiment 3** (exploratory, 4 documents)
- **Where the curvature is.** One prediction depends on 1–2 directions of the 5.5M numbers in the cache. Values carry
  87% of the curvature, and the attention sink alone 69%.
- **Quantization.** Allocating 2 or 4 bits per head by $\tfrac12\delta^\top K\delta$ (Spearman 0.97 with the
  exact damage) gives a 38% lower KL than uniform 3-bit KIVI.
- **Eviction.** The curvature of the future predictions is twice as good as H2O, but estimated from a short window it
  loses to H2O. On pass-key retrieval it fails completely, where SnapKV succeeds.

**Experiment 4**
- **Accuracy of the score.** Rounding one unit to 4 bits, $\tfrac12\delta^\top K\delta$ predicts the exact KL with
  Spearman 0.996 over 96 units; $\Vert\delta\Vert^2$ reaches 0.63.
- **Bit allocation.** At 4.5 bits per weight, allocating by this score closes 57% (WikiText-2) and 62% (C4) of the
  perplexity gap between 4 bits and fp32. The $\Vert\delta\Vert^2$ rule closes 44% and 48%. It wins at every
  budget from 4.25 to 6 bits and on every calibration resample.

**Experiment 5**
- **Toy problem.** On a two-mode teacher, the six losses split into the textbook mass-covering and mode-seeking
  behaviour.
- **First distillation run.** Distilling Qwen2.5-1.5B into Qwen2.5-0.5B made the student *worse* with every loss
  (GSM8K 30% → 3–24%). The distillation term did not decrease during training, so the training setup is at fault,
  not the losses. The run is kept as it is, and the fix is next.

**Experiment 6** (public checkpoints, not matched for accuracy)
- **Visible shifts.** On late layers every tuned model moves the hidden state along directions the base's prediction
  sees: 3–26 times more than a random direction of the same norm. The two GRPO models move it the most.
- **RL's Razor.** In a reproduction of RL's Razor, GRPO reaches a higher GSM8K accuracy than SFT (42% vs 36%) with the
  same output change on the task and a 9.5 times smaller KL on general text.
- **Prediction of the output change.** At the input of the last block, $\tfrac12\Delta h^\top K\Delta h$ ranks the
  exact KL to the base with Spearman 0.86–0.99, over seven orders of magnitude.

**Experiment 7**
- **4 bits.** Weighting GPTQ's Hessian by the Fisher lowers perplexity by about 1% on WikiText-2 and C4 for every
  weighted variant.
- **3 bits.** Only the sampled-label Fisher with channel groups beats plain GPTQ on both sets: −4.6% and −2.3%. It
  also beats a GuidedQuant-style empirical Fisher by about 2%.
- **Control.** The same token weights shuffled over tokens make GPTQ worse, so the gain comes from which tokens are
  weighted.

## Shared protocol

- **Models.** Small open models (up to ~1B parameters) that fit a 16 GB GPU in fp32. The default is
  `Qwen/Qwen2.5-0.5B`; SmolLM2, Qwen3 and Llama-3.2 also work.
- **Data.** Contexts are random windows of the WikiText-2 *test* split. Anything that is fitted is fitted on separate
  data.
- **Statistics.** Methods are compared **paired** on the same problems, as the mean log-ratio with a 95% bootstrap
  interval. A method is called better only when the whole interval is on its side. Success rates come with Wilson
  intervals.
- **Hypotheses** are written in the notebook before the run. Every verdict and number is printed by code from that
  run; no text cell states a result.
- **Precision.** Exact KLs are computed in float64. A float32 softmax over a 150k-token vocabulary is not normalised
  precisely enough for KLs below $10^{-5}$.

## Running

Every notebook is self-contained: all code is inside, and nothing is imported from this repository.

On **Kaggle**:
1. Upload the notebook.
2. Set **Accelerator → GPU T4 x2** and **Internet → On**.
3. Run **Save Version → Save & Run All**.

The `default` preset takes about an hour. A larger `large` preset and a `smoke` preset (which only checks that the
code runs) are selected with an environment variable named in each notebook.

**Locally:**

```bash
pip install -r requirements.txt
jupyter lab
```

Each experiment's README has **Open in Kaggle** and **Open in Colab** buttons. The notebooks were written for Kaggle's
two T4 GPUs; on Colab, with one GPU, the teacher and the student of experiment 5 share it, which needs more memory.

## Citation

If you use these experiments, please cite the paper:

```bibtex
@inproceedings{mudarisov2026predictive,
  title     = {Predictive Geometry of Hidden Trajectories in Transformers},
  author    = {Mudarisov, Timur and Burtsev, Mikhail and Petrova, Tatiana and State, Radu},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
