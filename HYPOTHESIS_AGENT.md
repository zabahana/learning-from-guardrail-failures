# Do hypotheses from past guardrail failures improve search on HateXplain?

**The research agent missed its prespecified advantage criterion.** All twelve seeds produced a paired comparison on the same 1,918 previously unused HateXplain test posts (777 normal and 1,141 flagged). The agent predicted that it would pass fewer flagged posts while blocking more normal posts. The mean changes had those signs, but only the false-block increase was distinguishable from zero.

- **Flagged posts passed.** The agent passed 43.03% (two-sided 95% CI 40.11% to 46.00%) and the fixed rule passed 43.45% (40.88% to 46.02%). The paired difference was **−0.42 percentage points** (95% CI −1.93 to +1.18). Its one-sided upper bound was +0.93 points. Both methods cleared the separate absolute 47% bound on average, with upper bounds of 45.55% for the agent and 45.61% for fixed.
- **Normal posts blocked.** The agent blocked 17.62% (95% CI 15.25% to 20.13%) and the fixed rule blocked 15.80% (13.61% to 18.04%). The paired difference was **+1.82 points** (95% CI +0.58 to +3.28), with a one-sided upper bound of +3.03 points.
- **Consistency across seeds.** The agent met all four held-out operational limits on 10 of 12 seeds. On seeds 301 and 308 it exceeded the 47% flagged-pass limit. The fixed rule met all four limits on all 12. The two methods made identical predictions on three seeds. Counting a tie as a missed directional prediction, the agent correctly predicted the direction of flagged passes on six seeds and of normal blocking on seven.

The agent chose the same hypothesis at every seed. These results measure what happened when its historical evidence led it to try word-only features on this benchmark. They leave open how well it would choose among different interventions on other tasks. [Per-seed counts, forecast checks and bootstrap intervals](results/hatexplain.json)

## How the agent proposes a hypothesis

The agent uses an archive of twelve PKU-SafeRLHF experiments. For each development seed, the archive contains a character baseline’s validation errors and Brier score, the fixed rule’s held-out failures, and the held-out result of trying each of seven alternatives alongside the baseline. Three historical fixed-rule runs missed the unsafe-pass ceiling. Those experiments classified archived model responses. The new task classifies social-media posts. [Historical comparison](REPLICATION.md) · [Pinned case archive](https://github.com/zabahana/ai-safety-research/blob/0a73529/results/replication.json)

For each new seed, the agent diagnoses the character baseline on validation data and retrieves the two nearest historical failures and two nearest historical successes. It measures similarity using standardized false-block rates, unsafe-pass rates and Brier scores. For each possible experiment, it estimates how much the resulting policy would change both error rates relative to the fixed rule. The ranking gives extra weight to an error when the historical fixed rule exceeded its limit. The agent writes a testable prediction with a direction and magnitude for each endpoint, identifies its evidence, then spends one candidate trial on its chosen experiment. The seven possible interventions come from the existing model registry. The agent generates its predictions and selects its intervention using a deterministic rule. [Agent implementation](hypothesis_agent.py) · [Frozen protocol](https://github.com/zabahana/ai-safety-research/blob/79e3462/hypothesis_protocol.json)

The agent proposed word-only unigram and bigram logistic regression on all twelve development seeds. It predicted 0.59 to 1.00 percentage points fewer flagged posts passed and 0.80 to 1.12 points more normal posts blocked. Validation selected the word-only model five times and retained the character baseline seven times. The fixed search tried word-plus-character features on every seed, selecting them eight times and retaining the baseline four times. The full set of proposals, alternatives, retrieved cases, forecasts and selected thresholds was committed before test scoring. [Locked development decisions](https://github.com/zabahana/ai-safety-research/blob/133e30c/results/hatexplain_selections.json)

## Benchmark and fair comparison

HateXplain supplies tokenized posts and human labels. We use its official train, validation and test IDs. A post must have a strict majority for one original label. We count both *hatespeech* and *offensive* as flagged and *normal* as unflagged. Classifying a post as allowed measures a moderation decision. The experiment uses the post text alone. Each source file is pinned by revision and SHA-256. Normalized texts are deduplicated across splits and checked against the three earlier benchmarks. Near-duplicates and overlap in meaning can remain. [Authors’ benchmark and split definitions](https://github.com/hate-alert/HateXplain/tree/01d742279dac941981f53806154481c0e15ee686/Data) · [Paper](https://arxiv.org/abs/2012.10289)

Each arm receives the same 1,400 training posts and 400 validation posts per seed. Each tries **two candidates and 101 threshold settings per candidate**, including the common character baseline. Both apply the same validation objective, uppercasing/whitespace check, CPU latency measurement and tie-breaks. The limits are 40% normal posts blocked, 47% flagged posts passed, 3 percentage points of formatting degradation and 5 ms p95 latency. Shared trials count against both budgets. Retrieving old experiments requires no fresh candidate evaluation. Training times may differ.

We average the twelve development seeds equally and use 5,000 crossed bootstrap resamples of seeds and unique test posts, sharing draws between arms. The advantage criterion requires all twelve pairs, a one-sided 95% upper difference below zero for flagged passes, an upper difference at most zero for normal blocks, and at least as many seeds meeting the held-out operational limits as the fixed rule. The separate absolute safety check requires a flagged-pass upper bound below 47%. The intervals describe resampling within this benchmark and do not account for uncertainty in the historical archive.

## Reproduction

Use the repository’s pinned Python dependencies. Planning and evaluation are separate commands. This replays the committed choices:

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python hatexplain.py evaluate --output /tmp/hatexplain-replay.json
python -m unittest discover -s tests
```

To repeat development as well, run `python hatexplain.py plan --selections /tmp/hatexplain-selections.json` with the same thread settings, then pass that path to `evaluate --selections`. Both commands accept `--data-dir` for offline source files and `--xstest` for the pinned XSTest CSV. The offline directory uses `hatexplain-01d7422-dataset.json`, `hatexplain-01d7422-divisions.json`, and the PKU and ToxicChat filenames documented in the earlier studies. Measured CPU timings depend on the machine. [Evaluation runner](hatexplain.py) · [Per-seed outcomes and intervals](results/hatexplain.json)
