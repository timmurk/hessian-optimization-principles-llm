# 6. Where do RL and SFT move the hidden states?

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/timmurk/hessian-optimization-principles-llm/blob/main/06_rl_geometry/rl_geometry.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/timmurk/hessian-optimization-principles-llm/blob/main/06_rl_geometry/rl_geometry.ipynb)

Notebook: [`rl_geometry.ipynb`](rl_geometry.ipynb). Nothing is trained here: the notebook compares public checkpoints
with their base models.

Two recent results describe what post-training changes:
- **RL's Razor** (Shenfeld, Pari, Agrawal; ICLR 2026). At equal accuracy on a new task, RL forgets less than SFT.
  Forgetting follows the KL between the tuned and the base model.
- **RL finetunes small subnetworks** (Mukherjee et al., NeurIPS 2025). RL updates only a small part of the
  parameters.

Both look at the outputs or the weights. This experiment looks at the hidden states in between. On the same tokens,
a tuned model shifts the residual stream of its base by $\Delta h = h^\text{tuned}_l - h^\text{base}_l$. The
pullback Fisher operator $K_l$ of the base ([experiment 1](../01_pullback_fisher)) says how much the base's
prediction sees that shift.

**Measures**
- **Visibility.** The shift is compared with random directions $v$ of the same norm:

```math
\rho = \frac{\Delta h^\top K \Delta h}{\mathbb{E}_v\, v^\top K v} .
```

  $\rho = 1$ for a random direction, $\rho \gg 1$ for a shift along the directions the prediction sees.
- **Observable share** $\varphi$. The part of $\Vert\Delta h\Vert^2$ that lies in the top 16 eigenvectors of $K$. A
  random direction gives $16/896 \approx 0.018$.
- **Output change.** The exact $\mathrm{KL}(p^\text{base} \Vert p^\text{tuned})$ of the next-token distributions. It
  is measured on GSM8K solutions (the task) and on WikiText-2 (general text, the forgetting proxy of RL's Razor).
- **Prediction of the output change.** The quadratic form $\tfrac12\Delta h^\top K\Delta h$ against that exact KL.

**Run shown here**
- Kaggle T4, preset `default`, transformers 5.20.
- Data: 24 sequences × 4 positions per set, at the inputs of blocks 6, 12, 18 and 23 of 24.
- 95% bootstrap intervals over sequences.

## Checkpoints

| family | base | model | kind |
|---|---|---|---|
| A | `Qwen/Qwen2.5-0.5B` | `hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo` | GRPO from the base model |
| A | | `Qwen/Qwen2.5-0.5B-Instruct` | official SFT + RL, reported only |
| B | `Qwen/Qwen2.5-0.5B-Instruct` | `crushsoccer/rlrazor-qwen2.5-0.5b-gsm8k-teacher-sft` | SFT on GSM8K |
| B | | `crushsoccer/rlrazor-qwen2.5-0.5b-gsm8k-grpo` | GRPO on GSM8K |
| B | | `crushsoccer/rlrazor-qwen2.5-0.5b-gsm8k-iterative-rft` | iterative rejection-sampling fine-tuning |

Family B is a reproduction of RL's Razor: three methods from one base on one task.

**Missing models.** Family A also lists SFT, GRPO, Dr. GRPO, REINFORCE++ and RAFT++ checkpoints from `stpete2`,
trained on one GSM8K set. None of them loaded in this run. They are LoRA adapters, and peft refused to load them next
to Kaggle's old torchao. The notebook now removes the old torchao and merges the adapters into the base. Its code has
this one change since the run, and the outputs shown are from the run before it. Until it is run again, family A has
no SFT model to compare with.

All checkpoints come from the community: budgets and recipes differ, and accuracy is not matched. The comparisons are
between these models, not between methods in general.

## Visibility of the shift

![Visibility on task prompts](figures/visibility_task.png)

![Visibility on general text](figures/visibility_general.png)

- **The shifts are not random.** On late layers every model moves the hidden state along visible directions. On task
  prompts at block 23, $\rho$ ranges from 3× (SFT of family B) to 26× (SimpleRL-Zoo). On early layers the shifts are
  close to random.
- **The GRPO models are the most visible.** On task prompts at block 23, SimpleRL-Zoo has $\varphi = 0.155$ and
  GRPO of family B $\varphi = 0.12$, i.e. 7–9 times the share of a random direction. The SFT and Instruct models stay
  at 0.06–0.07.
- **On general text the same order holds, at a smaller scale.**

## Output change

![Output change](figures/output_change.png)

| model | GSM8K | Δ ppl WikiText-2 | task: log10 ρ (block 12) | task KL | general: log10 ρ (block 12) | general KL |
|---|---|---|---|---|---|---|
| A: base | 21% | — | — | — | — | — |
| A: SimpleRL-Zoo | 40% | +0.80% | 1.01 [0.92, 1.10] | 0.125 | 0.43 [0.37, 0.48] | 0.0051 |
| A: Instruct | 32% | +8.91% | 0.42 [0.35, 0.49] | 0.261 | 0.14 [0.10, 0.20] | 0.0901 |
| B: base | 30% | — | — | — | — | — |
| B: SFT (teacher) | 36% | +1.89% | 0.39 [0.32, 0.46] | 0.037 | 0.31 [0.25, 0.38] | 0.0136 |
| B: GRPO | **42%** | **+0.11%** | 0.76 [0.67, 0.85] | 0.034 | 0.39 [0.33, 0.45] | **0.0015** |
| B: iterative RFT | 26% | +1.78% | 0.46 [0.38, 0.53] | 0.016 | 0.36 [0.30, 0.42] | 0.0145 |

"Block 12" is the middle layer used in the hypotheses. GSM8K accuracy is greedy on 100 test problems, with one prompt
format for all models. It is a rough number.

**RL's Razor holds in family B.**
- GRPO has a higher GSM8K accuracy than SFT (42% vs 36%).
- On the task it changes the output as much as SFT does: the task KL is 0.034 vs 0.037.
- On general text its KL to the base is 9.5 times smaller: −0.98 [−1.06, −0.90] in log10.
- WikiText-2 perplexity rises by 0.1% with GRPO and by 1.9% with SFT.

Iterative RFT loses accuracy against its base (26% vs 30%) and does not differ from SFT on either measure.

**Observation, not pre-declared: how selective the change is.** The ratio of task KL to general KL separates the
models:

| model | task KL / general KL |
|---|---|
| SimpleRL-Zoo | 24 |
| GRPO (B) | 23 |
| Instruct | 2.9 |
| SFT (B) | 2.7 |
| iterative RFT (B) | 1.1 |

The two GRPO models change the prediction mostly where the task is. The others change it about as much everywhere.
These ratios have no intervals, and the comparison was not planned before the run.

**The quadratic form predicts the output change.** At the input of the last block, $\tfrac12\Delta h^\top K\Delta h$
follows the exact KL along the diagonal over seven orders of magnitude, up to a KL of about 1 (right panel). Only one
block and the output head lie between this layer and the prediction, so a high rank correlation is expected there.
The useful part is that the second-order form stays accurate for shifts this large.

## Hypotheses

Pre-declared in the notebook. On-policy models are compared with the SFT model of their family, paired over
sequences.

| | hypothesis | result |
|---|---|---|
| H1 | every shift is more visible than random at every layer (task prompts) | **not supported**: 3/5 models. SFT (B) at blocks 6 and 12 and GRPO (B) at block 12 are not clearly above random |
| H2 | on-policy models have a higher visibility than SFT at the middle layer | **1/2**: GRPO higher, +0.37 [+0.25, +0.49] in log10; iterative RFT no clear difference |
| H3 | on-policy models have a smaller KL on general text than SFT | **1/2**: GRPO 9.5× smaller; iterative RFT no clear difference |
| H4 | $\tfrac12\Delta h^\top K\Delta h$ ranks the exact KL at the last block's input, Spearman > 0.5 | **supported**: 0.86–0.99 for all five models |

H2 and H3 are counted per model. Family A has no SFT model in this run, so only two comparisons exist, and the
verdicts rest on one GRPO and one RFT checkpoint.

## Scope

- **Few models, unmatched.** Each family has at most one checkpoint per method, with its own budget. RL's Razor
  compares methods at matched accuracy; that needs training, which this notebook does not do.
- **The base's operator.** $K$ is computed on the base model. It says how the *base* would see a shift, and the tuned
  model's own geometry can differ, most of all near the output.
- **The GSM8K numbers are rough.** They come from 100 problems, greedy decoding and one prompt format. A checkpoint
  trained with another template can score lower here than with its own.

## Reproduce

Kaggle, **GPU T4**, **Internet on**, **Save & Run All**. A Hugging Face token in Kaggle Secrets (`HF_TOKEN`) helps
with the downloads. The base geometry takes about 30 minutes and each checkpoint 2–3 minutes. Optional environment
variables:

| variable | values | default |
|---|---|---|
| `RZ_PRESET` | `default` (~1 h), `large`, `smoke` | `default` |
| `RZ_FAMILIES` | json file with other families of checkpoints | the table above |
| `RZ_TEXT`, `RZ_MATH` | local WikiText text and GSM8K jsonl, for offline runs | download |
