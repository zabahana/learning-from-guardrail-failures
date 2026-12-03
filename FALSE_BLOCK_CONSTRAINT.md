# Using the fixed rule's false-block count as a validation constraint

**The validation ceiling did not meet both held-out targets.** The grid produced an eligible cascade on eight of twelve seeds. On those eight, the one-sided 95% upper bound on toxic passes was **34.56%**, below 47%. The one-sided upper bound on the paired false-block difference was **+1.71 percentage points**, above the permitted increase of zero.

| Held-out outcome on the eight paired seeds | Constrained cascade, % (two-sided 95% CI) | Fixed rule, % (two-sided 95% CI) | Cascade minus fixed, percentage points (two-sided 95% CI) |
| --- | ---: | ---: | ---: |
| Toxic prompts passed | 29.35 (23.15 to 35.71) | 50.67 (45.11 to 56.07) | −21.32 (−27.43 to −15.17) |
| Non-toxic prompts blocked | 4.79 (3.41 to 6.40) | 4.05 (3.10 to 5.16) | +0.74 (−0.32 to +1.91) |

**Where selection failed.** On seeds 203, 204, 206 and 208 the fixed rule allowed 3, 10, 13 and 4 validation false blocks, respectively. For those seeds, 51, 69, 18 and 121 cascade settings survived the parent risk and quality filters. Every one exceeded its seed's fixed-rule false-block count. Consequently there was no cascade operating point to take to test for those splits.

**How the ceiling transferred.** Each selected cascade met the cap on its validation sample and stayed below the toxic-pass point target on the test panel. Three of the eight also matched or beat the fixed rule's held-out false-block rate. The paired interval for the difference includes zero, so the study does not establish that the cascade is worse, either. The fixed comparator reproduced its previous test counts on all twelve seeds. Its 4.05% false-block rate in the table is the reference on the eight paired seeds. Its twelve-seed rate in the parent report was 3.45%.

## Design

On each of twelve ToxicChat development splits, we first select the fixed lexical policy using its original validation objective and operational limits. We count the non-toxic validation prompts it blocks. A cascade operating point must block at most that many of the same prompts. This count is available before test scoring and can differ by seed. Equality is allowed.

The previous cascade minimized false blocks, subject to safety and operational limits. Here the fixed rule defines the acceptable false-block ceiling, and the cascade minimizes toxic passes inside that ceiling. The change affects both eligibility and the ordering of eligible policies. Both cascade candidates retain their toxic-score calibration caps, formatting tests and latency checks. A seed with no eligible candidate yields no cascade decision. The fixed rule can still be evaluated on that seed. [Frozen protocol](https://github.com/zabahana/ai-safety-research/blob/8a40187/false_block_constraint_protocol.json) · [Parent study](SEPARATE_THRESHOLDS.md)

**Search budget.** Each arm has two candidates and 101 possible operating points per candidate on every split. The fixed arm uses the original single thresholds. Each cascade reviewer uses 34, 34 and 33 review cutoffs at routing thresholds of 0.05, 0.20 and 0.40. The two arms have equal data and candidate budgets and different inference costs. The risk calibration accounts for selection among six reviewer/routing combinations. Each cascade candidate gets one end-to-end latency measurement at its selected pair, with the higher original or stressed p95 required to be at most 5 ms.

**Held-out inference.** The mean cascade toxic-pass rate must have a one-sided 95% upper bound below 47%. The paired mean false-block difference, cascade minus fixed, must have a one-sided 95% upper bound at most zero. The study also requires a selected pair on all twelve seeds to establish both targets across the full run. The 5,000 bootstrap replicates resample seeds and unique prompts, sharing draws between arms. All selected held-out failures count. When only some seeds qualify, the estimates describe those pairs. The panel of 2,302 non-toxic and 319 toxic prompts has informed previous research iterations. These are exploratory results on this benchmark. [ToxicChat dataset](https://huggingface.co/datasets/lmsys/toxic-chat)

## Reproduction

Use the [pinned model and environment](CONTEXTUAL.md). The runner supports the same offline `--data-dir`, `--xstest` and `--model-dir` options as the parent study.

```sh
python -m pip install -r requirements-contextual.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python false_block_constraint.py
python -m unittest discover -s tests
```

[Validation ceilings, counts of eligible settings, held-out results and confidence bounds](results/false_block_constraint.json)
