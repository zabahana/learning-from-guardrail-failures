# Learning from Guardrail Failures Under a Fixed Search Budget

**Zelalem Abahana** · Doctor of Engineering Candidate at Penn State University · [Correspondence](mailto:zga5029@psu.edu)

[Paper (PDF)](https://zabahana.github.io/papers/guardrail-search.pdf) · [LaTeX source](paper/arxiv/main.tex) · [arXiv submission materials](paper/arxiv-submission.md) · [Publication page](https://zabahana.github.io/) · [Citation](CITATION.cff)

When a researcher can try only one alternative to a baseline guardrail, do past failures help choose a better experiment? This repository accompanies a working paper testing that question. A case-based agent retrieves earlier PKU-SafeRLHF experiments, predicts how each of seven interventions would change two error rates, and spends its second model trial on one proposal. Its comparator always tries word-plus-character features alongside the same character baseline.

## Primary result

On 1,918 previously unused HateXplain posts, both search policies evaluated two candidates at 101 thresholds per candidate on each of twelve development splits. The agent proposed word-only features on every split. It predicted fewer flagged posts would pass and more normal posts would be blocked. The increase in normal blocking was measurable. The effect on flagged passes remained uncertain.

| Held-out outcome | Research agent | Fixed rule | Agent minus fixed, percentage points (paired 95% CI) |
| --- | ---: | ---: | ---: |
| Normal posts blocked | 17.62% | 15.80% | +1.82 (+0.58 to +3.28) |
| Flagged posts passed | 43.03% | 43.45% | −0.42 (−1.93 to +1.18) |

Both policies scored the same 777 normal and 1,141 flagged posts. The intervals use 5,000 paired bootstrap draws over development seeds and unique posts. The agent met all four operational limits on ten splits and the fixed rule on twelve. [Study report](studies/HYPOTHESIS_AGENT.md) · [Per-seed outcomes](results/hatexplain.json)

## Research artifacts

| Artifact | What it records |
| --- | --- |
| [Case-based research agent](hypothesis_agent.py) | Retrieval of historical failures and successes, forecasts for seven interventions, and the proposal ranking |
| [Frozen protocol](https://github.com/zabahana/learning-from-guardrail-failures/blob/79e3462/hypothesis_protocol.json) | Search budget, selection rule, endpoints, and criteria for an advantage |
| [Locked proposals](https://github.com/zabahana/learning-from-guardrail-failures/blob/133e30c/results/hatexplain_selections.json) | Evidence, predictions, and thresholds committed before test scoring |
| [Evaluation](hatexplain.py) and [results archive](results/) | Benchmark filtering, held-out decisions summarized by seed, and confidence intervals |

## Supporting studies

- **XSTest.** Threshold calibration exposed the trade-off between blocking safe prompts and passing unsafe ones. A separate audit compared refusal labels on archived responses. [Calibration study](studies/RESEARCH.md) · [Response audit](studies/CAMPAIGN.md)
- **PKU-SafeRLHF-30K.** An earlier planner blocked fewer safe responses than equal-budget random search. The twelve-seed replication supplied the historical cases for the HateXplain study. [Initial comparison](studies/INDEPENDENT.md) · [Replication](studies/REPLICATION.md)
- **ToxicChat.** The earlier planner matched a fixed feature rule. Later studies examined frozen MiniLM embeddings, calibration, and two-stage review on the same test panel. [Fixed-rule control](studies/FIXED_RULE.md) · [Contextual model](studies/CONTEXTUAL.md) · [Risk-controlled threshold](studies/RISK_CONTROLLED.md) · [Two-stage review](studies/CASCADE.md)
- **ToxicChat threshold selection.** Separate routing thresholds, a validation false-block ceiling, and fallback to the fixed rule tested whether lower toxic-pass rates could coexist with false-block parity. [Separate thresholds](studies/SEPARATE_THRESHOLDS.md) · [Validation ceiling](studies/FALSE_BLOCK_CONSTRAINT.md) · [All-seed fallback](studies/FALLBACK.md)

The benchmark authors distribute the source data. The protocols pin the revisions and checksums used in the experiments. [XSTest](https://github.com/paul-rottger/xstest) · [PKU-SafeRLHF-30K](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-30K) · [ToxicChat](https://huggingface.co/datasets/lmsys/toxic-chat) · [HateXplain](https://github.com/hate-alert/HateXplain)
