# Separate routing and review thresholds on ToxicChat

**The separate thresholds cleared the toxic-pass limit. They fell short of the fixed rule’s false-block target.** Across all twelve paired seeds, the one-sided 95% upper bound for toxic passes was **37.65%**. The cascade blocked non-toxic prompts **0.24 percentage points** more often than the fixed rule, with a paired one-sided upper bound of **+1.09 points**. The prespecified limit for that difference was zero.

| Primary held-out outcome | Separate thresholds, % (95% CI) | Shared threshold, % (95% CI) | Fixed rule, % (95% CI) |
| --- | ---: | ---: | ---: |
| Toxic prompts passed | 33.25 (28.14 to 38.45) | 34.40 (28.69 to 40.07) | 53.29 (47.48 to 59.05) |
| Non-toxic prompts blocked | 3.69 (2.89 to 4.58) | 3.79 (2.86 to 4.89) | 3.45 (2.48 to 4.49) |

The paired false-block difference versus the shared threshold was **−0.10 points** (two-sided 95% CI −0.44 to +0.19). Versus the fixed rule it was **+0.24 points** (−0.78 to +1.25). The estimates permit a modest improvement or increase in each comparison. Five of twelve seeds met both targets on their observed rates.

Validation chose the 0.05 routing cutoff six times, 0.20 twice, and 0.40 four times. The selected review cutoffs ranged from 0.242 to 0.485. Between 304 and 906 of 2,621 test prompts per split entered review. Eleven cascade runs met all four held-out operational limits. One exceeded the 5 ms latency ceiling at 5.14 ms. All twelve runs contributed to the reported error rates.

**Latency sensitivity.** Removing the latency selection gate yielded nearly identical false-block point estimates (3.446% cascade, 3.454% fixed). The paired upper bound remained above zero at +0.76 points. The toxic-pass upper bound was 38.53%. The joint conclusion was unchanged.

## Design

The previous cascade tied the routing and review cutoffs. Here a prompt reaches the second stage when its MiniLM score is at least the routing cutoff. The reviewer blocks it when its score reaches the independently selected review cutoff. An early exit always passes, including when the review cutoff is zero.

**Search budget.** The frozen protocol specifies two reviewers and two fixed-rule candidates per seed. Each reviewer gets 34 equally spaced review thresholds at routing cutoff 0.05, 34 at 0.20, and 33 at 0.40, each spanning zero to one. This gives exactly 101 distinct routing/review pairs per reviewer. Each fixed-rule candidate gets the original 101 single thresholds. Both arms receive the same 202 possible operating points, fitting data and validation labels. Risk and feasibility filters can exclude points. Matching trial counts allows differences in compute. [Frozen protocol](https://github.com/zabahana/ai-safety-research/blob/359b120/separate_thresholds_protocol.json)

**Calibration and selection.** For each route, we assign early exits a score of −1 and use the reviewer's score on routed prompts. This includes routing misses in the calibration of the complete guardrail. The order-statistic cap uses a per-family error allowance of 0.05 divided among the six reviewer/routing combinations. At a fixed route, all review cutoffs below the cap inherit the same upper bound. We search the prespecified grids against the original quality and formatting constraints, then enforce the 5 ms CPU p95 gate on the best validation pair for each reviewer. The secondary diagnostic repeats selection without the latency gate. [Calibration method and assumptions](RISK_CONTROLLED.md)

**Evaluation.** We used the same twelve development splits and previously explored test panel of 2,302 non-toxic and 319 toxic prompts. Each seed fits the original heads on 1,400 training prompts. End-to-end latency includes a fresh MiniLM embedding and conditionally runs the selected review head. The replay of each archived shared-threshold policy adds no search trials. Its test confusion counts must match the previous run. Separating cutoffs also changes review-grid density and calibration multiplicity. The results compare these complete search procedures.

The primary claim requires all twelve paired seeds and two one-sided 95% upper bounds. The upper bound for toxic passes must be strictly below 47%, and the upper bound for the paired false-block difference versus fixed must be at most zero. The 5,000 paired bootstrap draws resample seeds and unique prompts, with shared draws between arms. Every selected held-out failure contributes its observed errors. The intervals describe this benchmark and split procedure. [Parent cascade report](CASCADE.md)

## Reproduction

Use the [contextual runtime](CONTEXTUAL.md). The optional offline paths are the same as in the parent study.

```sh
python -m pip install -r requirements-contextual.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python separate_thresholds.py
python -m unittest discover -s tests
```

[Per-seed thresholds, routing counts and confidence intervals](results/separate_thresholds.json)
