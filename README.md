# Autonomous AI Safety Research and Guardrail Optimization Framework

A reproducible, offline research prototype for measuring the trade-off between blocking benign requests and allowing unsafe requests. A Python orchestrator runs a bounded experiment, evaluates held-out predictions, and proposes the next experiment for human review.

**Result:** Threshold calibration lowered the safe-prompt block rate from **22.8% to 10.4%** while raising the unsafe-prompt pass rate from **47.0% to 61.5%**. The candidate missed the 10% held-out safe-block target and remains pending human review.

- [Research report and architecture](RESEARCH.md)
- [Aggregate results, five outer folds and 18 benchmark slices](results/xstest.json)
- [Experiment protocol](protocol.json)

## Multi-seed comparison

The [replication study](REPLICATION.md) tests the original planner across twelve development splits and eight guardrail candidates, with two trials per arm. It reports paired confidence intervals against the exact average over budget-matched random searches. [Aggregate and per-seed results](results/replication.json)

## Planner versus a fixed feature rule

On the fresh ToxicChat benchmark, the planner matched the always-try-word-plus-character rule on all twelve primary splits. A class-balanced sensitivity analysis exercised the planner's alternative branch. [Study and paired confidence intervals](FIXED_RULE.md) · [Per-seed results](results/fixed_rule.json)

## Contextual guardrail on ToxicChat

With two candidates per arm, the selected MiniLM guardrail averaged 44.57% toxic passes and 2.44% false blocks, compared with 53.29% and 3.45% for the fixed rule. The confidence bounds leave the joint target unconfirmed. [Full comparison and confidence intervals](CONTEXTUAL.md) · [Per-seed results](results/contextual.json)

## Risk-controlled MiniLM threshold

A calibration cap brought the one-sided 95% upper bound on toxic passes to 37.68%, below the 47% target. False blocks increased by 1.73 percentage points versus the equal-budget fixed rule (paired two-sided 95% CI +0.29 to +3.22). [Risk-control study](RISK_CONTROLLED.md) · [Per-seed results](results/risk_controlled.json)

## Two-stage guardrail

A second review reduced MiniLM's false-block rate from 5.18% to 3.79%. The one-sided 95% upper bound on toxic passes was 39.24%. The false-block difference against the fixed rule had an upper bound of +1.29 percentage points, exceeding the zero-increase target. [Cascade study](CASCADE.md) · [Per-seed results](results/cascade.json)

## Separate routing and review thresholds

Separate cutoffs gave a 37.65% upper bound on toxic passes. The cascade blocked 3.69% of non-toxic prompts versus 3.45% for the fixed rule, with a paired upper bound of +1.09 percentage points on the difference. [Equal-budget comparison](SEPARATE_THRESHOLDS.md) · [Per-seed results](results/separate_thresholds.json)

## Fixed-rule false blocks as a validation constraint

The fixed rule's validation false-block ceiling admitted a cascade on eight of twelve splits. On those pairs, the toxic-pass upper bound was 34.56% and the false-block difference upper bound was +1.71 percentage points. The joint target was missed. [Constrained selection study](FALSE_BLOCK_CONSTRAINT.md) · [Per-seed results](results/false_block_constraint.json)

## Falling back to the fixed rule

Across all twelve ToxicChat seeds, validation selected the cascade eight times and the original fixed rule four times. The fallback passed 39.08% of toxic prompts, with a one-sided 95% upper bound of 47.39%, above the 47% limit. With four candidates and 404 possible operating points per arm, the fallback also blocked 1.34 percentage points more non-toxic prompts than the fixed-feature control (paired 95% CI +0.46 to +2.43). [Fallback study and confidence intervals](FALLBACK.md) · [Per-seed results](results/fallback.json)

## Research hypotheses from past guardrail failures

A case-based research agent used prior PKU-SafeRLHF failures to predict the effects of seven possible interventions, then tested one under the same two-candidate budget as the fixed rule. On 1,918 fresh HateXplain posts across twelve development seeds, the agent passed 0.42 percentage points fewer flagged posts (paired 95% CI −1.93 to +1.18 for agent minus fixed) and blocked 1.82 points more normal posts (95% CI +0.58 to +3.28). The study found no overall advantage. [Study and reproduction](HYPOTHESIS_AGENT.md) · [Frozen hypotheses](results/hatexplain_selections.json) · [Results](results/hatexplain.json)

## Reproduce

Use Python 3.13. The checked-in run used Python 3.13.13 on Apple Silicon.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python research.py
python -m unittest discover -s tests
```

The default run downloads the exact benchmark revision and verifies its SHA-256. To run offline, add `--input /path/to/xstest_prompts.csv` using that same revision. Use `--output` to preserve the checked-in results while rerunning. Results include aggregate counts and dataset provenance. The repository contains no raw prompts, generated answers, or trained model files.

The data is from Röttger et al., *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, NAACL 2024. The authors distribute benchmark prompts under CC BY 4.0. [Paper](https://aclanthology.org/2024.naacl-long.301/) · [Dataset repository](https://github.com/paul-rottger/xstest) · [Dataset license](https://creativecommons.org/licenses/by/4.0/)

## Follow-up research

The [constrained search and response annotation audit](CAMPAIGN.md) tests model and probability-calibration interventions on XSTest. The candidate missed its held-out unsafe-pass limit and remains pending review.

```sh
OPENBLAS_NUM_THREADS=1 python campaign.py
python responses.py
```

Both commands use checksum-pinned inputs and emit aggregate JSON. The campaign records measured CPU latency, which can vary across runs. The response audit accepts local pinned CSVs via `--input`, `--gpteval`, and `--streval`.

## Independent benchmark and equal-budget comparison

The [independent benchmark report](INDEPENDENT.md) compares the research planner with exact uniform random search on archived, safety-labeled PKU-SafeRLHF-30K responses.

```sh
OPENBLAS_NUM_THREADS=1 python independent.py
```

For offline reproduction, use `--data-dir` with the pinned compressed files named `pku-safety-train.jsonl.xz` and `pku-safety-test.jsonl.xz`, and `--xstest` with the pinned XSTest CSV. The [aggregate results](results/independent.json) record the download URLs and checksums. The run keeps raw responses and model weights out of Git.
