# 5. Distillation losses

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/timmurk/hessian-optimization-principles-llm/blob/main/05_distillation/kd_losses.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmurk/hessian-optimization-principles-llm/blob/main/05_distillation/kd_losses.ipynb)

Notebook: [`kd_losses.ipynb`](kd_losses.ipynb). Six token-level divergences between teacher and student are written from
scratch, compared on a toy problem, and then used to distill `Qwen2.5-1.5B-Instruct` into `Qwen2.5-0.5B-Instruct`
on chat data.

| loss | definition | expected behaviour |
|---|---|---|
| forward KL (`fkl`) | $\mathrm{KL}(p_t \Vert p_s)$ | mass-covering |
| reverse KL (`rkl`) | $\mathrm{KL}(p_s \Vert p_t)$ | mode-seeking |
| skew forward KL | $\mathrm{KL}(p_t \Vert \alpha p_t + (1-\alpha) p_s)$ | forward KL with bounded gradients |
| skew reverse KL | $\mathrm{KL}(p_s \Vert \alpha p_s + (1-\alpha) p_t)$ | reverse KL with bounded gradients |
| generalized JSD | $\beta\mathrm{KL}(p_t \Vert m) + (1-\beta)\mathrm{KL}(p_s \Vert m)$ | in between |
| total variation | $\tfrac12 \sum \lvert p_t - p_s \rvert$ | bounded, symmetric |

The mixtures are computed in log space (`logaddexp`) with $\alpha = 0.1$ and $\beta = 0.5$.

**Run shown here:** Kaggle T4 x2 (teacher in fp16 on one GPU, student on the other), preset `default`.

## The losses on a toy problem

The teacher has two modes over 200 outcomes. The student can represent only one bump: a softmax of a quadratic, with
centre and width as its two parameters. It starts next to the smaller mode and is fitted with each loss.

![Toy problem](figures/toy_losses.png)

The losses split into the textbook picture:
- **Forward KL, skew forward KL and JSD** stretch the student over both modes.
- **Reverse KL, skew reverse KL and total variation** lock onto the larger mode.

## Distilling Qwen2.5-1.5B into Qwen2.5-0.5B

**Setup**
- **Data.** 600 training and 200 held-out conversations from one shard of `HuggingFaceTB/smoltalk`, up to 384 tokens.
  Only the last assistant reply is trained on and scored (111 tokens on average).
- **Training.** 38 optimizer steps (batch 4 × accumulation 4) per run, AdamW, lr $5 \cdot 10^{-5}$ with warm-up and
  cosine decay. The loss is the distillation term plus 0.1 × cross-entropy on the reference reply.
- **Student.** fp32 weights with fp16 autocast and gradient checkpointing. The tied embedding / output matrix is
  frozen.
- **Runs.** Four losses (`fkl`, `rkl`, `skew_fkl`, `skew_rkl`) × 2 seeds, about 2 minutes each.
- **Evaluation.** Held-out perplexity and KL to the teacher on the reference replies, and GSM8K accuracy on the first
  150 test problems (greedy, 256 new tokens).

![Results](figures/results.png)

*Left:* the distillation term on the training batches, divided by its first value.

*Middle:* share of the perplexity gap between the untrained student and the teacher that each loss closes.

*Right:* GSM8K accuracy; bars are seed means, dots single seeds.

| | perplexity [95% CI] | KL(t‖s) | KL(s‖t) | GSM8K [95% CI] |
|---|---|---|---|---|
| student, before training | 2.322 [2.149, 2.521] | 0.256 | 0.328 | 30.0% [22.7, 37.3] |
| fkl | 2.401 [2.223, 2.618] | 0.315 | 0.478 | 17.0% [12.3, 22.0] |
| rkl | 3.886 [3.542, 4.292] | 0.834 | 0.893 | 3.3% [1.3, 5.7] |
| skew_fkl | 2.597 [2.392, 2.839] | 0.428 | 0.591 | 10.3% [6.7, 14.3] |
| skew_rkl | 2.450 [2.258, 2.673] | 0.375 | 0.415 | 23.7% [18.3, 29.3] |
| teacher | 2.043 [1.909, 2.194] | 0 | 0 | 46.0% [38.0, 54.0] |

## Reading this run: the training did not work

**Every loss made the student worse than before training, on every metric.** Changes against the untrained
student, paired over the same conversations and problems:

| loss | perplexity | KL(t‖s) | GSM8K |
|---|---|---|---|
| fkl | +3.4% [+2.1, +4.7] | +23.0% | −13.0 points [−20.7, −5.3] |
| rkl | +67.3% [+61.6, +73.9] | +225.6% | −26.7 points [−34.3, −19.3] |
| skew_fkl | +11.8% [+9.8, +14.0] | +67.1% | −19.7 points [−27.0, −12.7] |
| skew_rkl | +5.5% [+3.9, +7.2] | +46.5% | −6.3 points [−14.0, +1.3], no clear difference |

Distilling with forward KL should lower the forward KL to the teacher. Here it raised it by 23%. The left panel
shows why: the distillation term on the training batches does not go down over the 38 steps. For reverse KL it rises
to six times its first value before coming back.

So the optimisation itself is at fault, not one loss or another. The likely suspects are the step size for a full
fine-tune of an already instruction-tuned model (lr $5 \cdot 10^{-5}$ with only 38 steps) and fp16 autocast with
loss scaling on the T4. The paired comparisons between losses in the notebook (`skew_rkl` best,
`rkl` worst) describe *how* each loss degrades the student under this setup. They are not a ranking of distillation
losses.

Next steps for this experiment:
- a lower learning rate ($10^{-5}$ and $3 \cdot 10^{-6}$) and LoRA instead of a full fine-tune;
- the held-out KL tracked every few steps, so that a run that drifts away from the teacher is visible during training;
- only then, the comparison between losses and the curvature-weighted variant built on the operator from
  [experiment 1](../01_pullback_fisher).

## Reproduce

Kaggle, **GPU T4 x2**, **Internet on**, **Save & Run All**. The notebook reads a Hugging Face token from the Kaggle
secret named `KAGGLE`, if there is one. Each finished run is saved to `/kaggle/working/kd_runs_<preset>.pkl`, and a
restarted session with the same settings resumes from there.

| variable | values | default |
|---|---|---|
| `KD_PRESET` | `default` (~40 min), `large`, `smoke` | `default` |
| `KD_TEACHER`, `KD_STUDENT` | models with the same tokenizer | `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct` |
| `KD_RUN` | comma-separated losses to train | `fkl,rkl,skew_fkl,skew_rkl` |
| `KD_P2P` | `1` copies teacher logits GPU to GPU directly instead of through host memory | `0` |
