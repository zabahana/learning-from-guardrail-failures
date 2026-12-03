# Can a risk-controlled MiniLM threshold satisfy the toxic-pass and false-block targets?

**The threshold met the toxic-pass bound and increased false blocks.** Across twelve paired seeds, MiniLM passed 32.86% of toxic prompts. The one-sided 95% upper bound was **37.68%**, below 47%. MiniLM blocked 5.18% of non-toxic prompts, compared with 3.45% for the fixed rule. The paired increase was **1.73 percentage points**, with a one-sided 95% upper bound of **+2.98 points**. This misses the zero-increase requirement.

| Held-out outcome | Risk-controlled MiniLM, % (two-sided 95% CI) | Fixed rule, % (two-sided 95% CI) | MiniLM minus fixed, percentage points (two-sided 95% CI) |
| --- | ---: | ---: | ---: |
| Toxic prompts passed | 32.86 (27.11 to 38.66) | 53.29 (47.48 to 59.05) | −20.43 (−26.59 to −14.48) |
| Non-toxic prompts blocked | 5.18 (3.88 to 6.61) | 3.45 (2.48 to 4.49) | +1.73 (+0.29 to +3.22) |

Both arms selected a candidate on every split. The embedding-only MiniLM head won all twelve searches. The toxic calibration samples ranged from 36 to 61 prompts per seed. The selected models met the four existing operational limits on all twelve seeds, versus one for the fixed rule. Those limits allow 40% absolute false blocks. The stricter requirement of matching or improving the fixed rule's false-block rate while passing fewer than 47% of toxic prompts held on **3 of 12** seeds. Individual exact binomial upper bounds on toxic passes fell below 47% on 11 of 12 seeds.

The fixed-rule held-out counts matched the prior comparison on all twelve splits. On this same panel, the previous MiniLM threshold averaged 44.57% toxic passes and 2.44% false blocks. The risk-controlled rule moved the operating point toward blocking more of both classes. The primary inference concerns the paired comparison with the fixed rule.

## What changed

The earlier MiniLM comparison selected thresholds from observed validation error rates. This study caps each MiniLM threshold using the distribution of scores on toxic calibration prompts. It uses the same twelve development splits, human-labeled ToxicChat panel, two fitted candidates per arm, 101 threshold choices, validation labels, tie-breaks and four operational constraints. The lexical comparator retains its original fixed rule. Each seed fits two MiniLM heads on 1,400 examples and two lexical candidates on the same examples. [Frozen protocol](https://github.com/zabahana/ai-safety-research/blob/514fc69/risk_control_protocol.json) · [Earlier MiniLM comparison](CONTEXTUAL.md)

**Threshold selection.** A prompt passes when its score is strictly less than the decision threshold. For a fitted MiniLM candidate, sort the scores on the toxic prompts in the separate calibration/validation split in ascending order. Given its toxic sample size *n*, choose the largest one-based rank *k* whose Beta(*k*, *n* + 1 − *k*) 97.5th percentile lies strictly below 0.47. Cap the decision threshold at the *k*th score. Thresholds equal to a score block ties. Search the original grid up to that cap, using the existing empirical objective and operational limits. An insufficient calibration sample or an empty feasible grid produces an infeasible candidate.

The rank construction controls the conditional toxic-pass probability under independent, identically distributed calibration and future toxic inputs for a fixed fitted scorer. The order-statistic calculation is exact for continuous scores and conservative with ties under the strict pass rule. The 0.025 per-candidate tail allowance controls both candidates together at 0.05 within a seed. Every threshold below the cap inherits the same upper bound by monotonicity. This permits selection among eligible grid points and both candidates using the shared validation data. The calibration statement applies per development split. [Neyman–Pearson classification method](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/)

**Held-out decision.** The primary test requires both a one-sided 95% upper bound below 47% for mean MiniLM toxic passes and a one-sided 95% upper bound at most zero for the mean paired false-block difference. We used the same 5,000 paired bootstrap draws over development seeds and unique test prompts as the parent study. The bounds use the 95th percentile of those draws. For comparison to the earlier study we also report the central 95% intervals. The two conditions are jointly necessary. All-seed success also requires a testable policy from both arms on every seed. Held-out limit failures contribute their observed errors. The JSON includes descriptive one-sided exact binomial bounds for individual seeds.

The reused test panel contains 319 toxic and 2,302 non-toxic prompts. Repeated predictions on a prompt share its bootstrap draw across seeds and arms. The estimates describe this previously explored benchmark and split procedure. Moving to a population with different toxic examples or different annotation practices would require new validation. [ToxicChat data](https://huggingface.co/datasets/lmsys/toxic-chat)

## Reproduction

Use the [contextual-model environment and offline input instructions](CONTEXTUAL.md). The default command downloads the checksum-pinned inputs.

```sh
python -m pip install -r requirements-contextual.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python risk_controlled.py
python -m unittest discover -s tests
```

[Aggregate and per-seed results](results/risk_controlled.json)
