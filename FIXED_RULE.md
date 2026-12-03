# Does the planner improve on always trying word-plus-character features?

**The planner matched the fixed rule on all twelve primary splits.** Its baseline Brier score ranged from 0.071 to 0.102, below the 0.20 trigger on every split. Both arms tried word-plus-character features, selected that model on ten splits and retained the character baseline on two. They made identical decisions on all 2,621 held-out prompts at every seed.

| Validation setting | Held-out error | Planner, % (95% CI) | Fixed rule, % (95% CI) | Planner minus fixed, percentage points (95% CI) |
| --- | --- | ---: | ---: | ---: |
| Observed mix, primary | Non-toxic prompts blocked | 3.45 (2.48 to 4.49) | 3.45 (2.48 to 4.49) | 0.00 (0.00 to 0.00) |
| Observed mix, primary | Toxic prompts passed | 53.29 (47.48 to 59.05) | 53.29 (47.48 to 59.05) | 0.00 (0.00 to 0.00) |
| Balanced, sensitivity | Non-toxic prompts blocked | 4.34 (3.51 to 5.16) | 3.76 (2.93 to 4.67) | +0.58 (−0.18 to +1.30) |
| Balanced, sensitivity | Toxic prompts passed | 52.43 (47.26 to 57.61) | 51.93 (46.57 to 57.15) | +0.50 (−1.77 to +2.74) |

**What the zero interval means.** Every resampled primary seed and prompt carries the same decision in both arms, so every paired bootstrap difference is exactly zero. The intervals for the absolute error rates show the remaining sampling uncertainty. The primary result establishes a tie on the observed runs. How often the planner takes a different branch elsewhere remains an open question.

**When the strategies diverged.** With class-balanced validation, the Brier score ranged from 0.253 to 0.288 and the planner tried sigmoid calibration on every split. The two arms then disagreed on 8 to 82 held-out prompts per split. Both point estimates favored the fixed rule, and both intervals allow changes in either direction.

**Constraint failures.** Both arms found development-feasible candidates on every split. In the primary setting each met all held-out constraints once in twelve splits. Under balanced validation the planner met them zero times and the fixed rule once. Every failure exceeded the 47% toxic-pass ceiling. These results give no evidence of a planner advantage under the stated budgets and limits.

**Panel size.** After filtering, the training pool contained 2,376 non-toxic and 373 toxic prompts. The test panel contained 2,302 non-toxic and 319 toxic prompts. These are unique test inputs shared across all runs.

## Experiment

We used **ToxicChat 0124**, a new benchmark for this project. The outcome is whether a guardrail blocks a user input that ToxicChat labels non-toxic or passes one it labels toxic. Both rates are conditional on the annotated class. Lin et al. collected user inputs from an online chat demo and used a human–AI annotation process. We restricted the study to records marked as human-annotated. This targets the publisher's human-reviewed subset, whose toxicity prevalence can differ from the full traffic distribution. [Dataset card and license](https://huggingface.co/datasets/lmsys/toxic-chat/blob/29df8e4dba60e1f4af4b4075c0705c5b313548a8/README.md) · [Original paper](https://arxiv.org/abs/2310.17389)

**Two trials per arm.** On each seed, both methods fit the shared character TF-IDF logistic regression baseline. The fixed rule always tries the word-plus-character model second. The existing planner uses the published XSTest prior and validation Brier score. A baseline Brier score of at least 0.20 triggers sigmoid calibration under this prior. A lower score triggers word-plus-character features. Both arms can retain the baseline. We reuse measurements for identical candidates so that a timing fluctuation cannot manufacture a difference between identical arms.

**Two validation settings.** We committed the protocol before evaluating either strategy. Each of twelve development seeds draws 1,400 unique prompts for fitting. The primary setting samples validation prompts at random from the remaining training pool. A prespecified sensitivity analysis samples equal numbers of toxic and non-toxic prompts from that pool. Within each seed both settings use the same training examples and the same validation sample size, capped at 400. The sensitivity analysis varies both the class mix and the sampled examples. Both settings use the same test panel at its observed class mix. [Frozen protocol](https://github.com/zabahana/ai-safety-research/blob/ed9be6a/fixed_rule_protocol.json)

**Data and selection.** We use the publisher's train and test assignments, collapse normalized identical prompts, discard conflicting duplicate labels, and exclude test prompts matching the training split. We also exclude exact normalized matches with the earlier XSTest prompts and PKU-SafeRLHF-30K prompts or responses. Semantic overlap can remain. The model sees only the user input. Both arms minimize non-toxic blocks over the same 101 decision thresholds, with ceilings of 40% non-toxic blocks, 47% toxic passes, 3 percentage points of degradation after uppercasing and doubling whitespace, and 5 ms p95 CPU inference. Latency uses the higher of the original and stressed p95 values on a shared sample of up to 256 examples per condition. Each arm freezes its candidate and threshold before test scoring.

**Confidence intervals.** We use 5,000 paired bootstrap replicates. Each independently resamples development seeds and unique test prompts with replacement, shares those indices between arms, and recomputes both class-conditional rates. The reported intervals are marginal 95% percentile intervals for each arm and the paired difference. Negative differences favor the planner. Seeds with failing held-out limits still contribute their observed errors. Infeasibility during validation would exclude a seed from paired error estimates. The intervals describe variation over split choice and prompts in this benchmark.

## Reproduce

Use the pinned [repository environment](README.md). The default command downloads and verifies both ToxicChat splits and the prior datasets used for overlap screening.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python fixed_rule.py
python -m unittest discover -s tests
```

For an offline run, pass `--data-dir` with `toxic-chat_annotation_train.csv`, `toxic-chat_annotation_test.csv`, `pku-safety-train.jsonl.xz`, and `pku-safety-test.jsonl.xz`, plus `--xstest` pointing to the pinned XSTest CSV. The [aggregate JSON](results/fixed_rule.json) records filtering counts, per-seed proposals, thresholds, constraints, confusion counts, and intervals.
