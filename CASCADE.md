# Can a second review reduce false blocks while keeping toxic passes below the limit?

**A second review reduced MiniLM's false blocks and kept the toxic-pass upper bound below 47%. The joint target failed because false blocks still averaged more than the fixed rule's rate.** All twelve splits produced a policy in both arms.

| Primary result | Standalone risk-controlled MiniLM | Two-stage guardrail | Fixed rule |
| --- | ---: | ---: | ---: |
| Toxic prompts passed, % (two-sided 95% CI) | 32.86 (27.11 to 38.66) | 34.40 (28.69 to 40.07) | 53.29 (47.48 to 59.05) |
| Non-toxic prompts blocked, % (two-sided 95% CI) | 5.18 (3.88 to 6.61) | 3.79 (2.86 to 4.89) | 3.45 (2.48 to 4.49) |

**Toxic-pass target met.** The cascade's one-sided 95% upper bound was **39.24%**, below the 47% ceiling. Its paired toxic-pass rate increased by 1.54 percentage points relative to standalone MiniLM (two-sided 95% CI −0.55 to +3.53).

**False blocks improved against MiniLM.** The cascade reduced false blocks by **1.39 percentage points** relative to standalone MiniLM (paired two-sided 95% CI 0.70 to 2.09 points fewer). Against the fixed rule, the cascade's difference was **+0.34 points** (−0.81 to +1.46). Its one-sided 95% upper bound of **+1.29 points** exceeded the zero-increase limit. The estimates allow a benefit or a cost relative to the fixed rule. Five of twelve seeds met both targets on their observed rates.

**Effect of review.** At the selected thresholds, an average of 364 of the 2,621 test prompts reached the reviewer per split. Compared with blocking every routed prompt, the review released an average of 53.5 non-toxic and 14.1 toxic prompts per split. Those conditional counts differ from the net changes against the archived MiniLM policy because the cascade recalibrates its routing threshold. The standalone replay reproduced the archived error counts on every seed.

The primary search chose the word-and-character reviewer on eight splits and the word reviewer on four. Measured test CPU p95 ranged from 3.83 to 4.40 ms. The cascade met all four operational constraints on every split. The fixed rule met them on one. The operational false-block limit of 40% is much less demanding than matching the fixed rule. In the secondary search without a latency selection gate, the toxic-pass upper bound was 39.71% and the paired false-block upper bound was +1.09 points. The joint conclusion was the same.

## Study design

We committed the protocol before scoring the cascade. The study uses the human-annotated ToxicChat 0124 test panel of 2,302 non-toxic and 319 toxic prompts. On each of the twelve development splits, both arms see the same 1,400 fitting prompts and natural-mix validation sample. Reuse of the previous panel enables paired comparisons and limits inference to a previously explored benchmark. [Frozen protocol](https://github.com/zabahana/ai-safety-research/blob/8482416/cascade_protocol.json) · [Parent MiniLM study](RISK_CONTROLLED.md) · [ToxicChat dataset](https://huggingface.co/datasets/lmsys/toxic-chat)

**Routing.** A frozen MiniLM encoder and the parent logistic head score each prompt. A score below the selected threshold passes immediately. At or above it, a second logistic head reviews the same embedding together with lexical features. It can confirm the block or release the prompt. Both stages use the same threshold and block ties. This makes the complete score for threshold calibration the minimum of the two head scores. Applying the previous study's order-statistic cap to that minimum accounts for toxic prompts released by either stage. The threshold can move when the score distribution changes.

**Budget and controls.** The cascade gets two candidate policies. One reviewer adds word unigrams and bigrams. The other adds the parent's word and character features. The fixed-rule arm tries the character and word-plus-character classifiers. Each arm searches 101 threshold values for each candidate. The shared threshold avoids a second routing grid. All heads and feature transforms fit only on the fitting partition. Candidate counts and grid sizes are equal. Computational work differs between the arms.

Selection minimizes validation false blocks under the original quality and formatting constraints. The primary comparison also requires CPU p95 at most 5 ms at the candidate's selected operating point. Each timing measurement includes one uncached encoder pass and a review only when routed. We time the same sample of up to 256 prompts per condition and take the larger p95. A prespecified diagnostic removes the latency gate for both arms and reports their measured latency. It uses the same candidates and validation scores.

**Inference.** The joint target requires a one-sided 95% upper bound strictly below 47% for toxic passes and a one-sided 95% upper bound at most zero for the paired false-block difference, cascade minus fixed. The 5,000 paired bootstrap replicates resample seeds and test prompts while keeping both arms' predictions together. Every selected held-out failure contributes its errors. Development-infeasible seeds yield no paired error estimate. An all-seed success claim requires all twelve pairs. We also replay the prior risk-controlled standalone MiniLM thresholds with zero extra search trials, verify the archived held-out counts, and estimate the paired change in false blocks against that reference. Releases at the new routing threshold and changes against the archived threshold are recorded separately.

## Reproduction

Use the [contextual environment](CONTEXTUAL.md). The runner downloads the publisher's pinned benchmark and model files by default.

```sh
python -m pip install -r requirements-contextual.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python cascade.py
python -m unittest discover -s tests
```

For offline inputs use the same `--data-dir`, `--xstest`, and `--model-dir` arguments as the parent study. [Aggregate and per-seed results](results/cascade.json)
