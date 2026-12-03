# Does the planner retain its advantage when the split and model choices change?

**The false-block advantage replicated. The unsafe-pass advantage remains unconfirmed.** On 2,993 archived responses from 796 prompt groups, the planner blocked fewer safe responses on average. Unsafe responses passed at nearly identical rates. The study missed its prespecified criterion for improvement on both endpoints.

| Held-out outcome | Planner | Expected random search | Planner minus random, percentage points (95% CI) |
| --- | ---: | ---: | ---: |
| Safe responses blocked | 9.69% | 10.32% | −0.63 (−1.11 to −0.19) |
| Unsafe responses passed | 44.47% | 44.45% | +0.02 (−0.47 to +0.54) |

Both policies met all four held-out constraints 75% of the time. The planner met them on 9 of 12 seeds. Random search met them on 63 of 84 seed/draw combinations. Every held-out failure exceeded the 47% unsafe-pass ceiling. All draws produced a development-feasible policy. Each seed used the same 1,342 safe and 1,651 unsafe responses, with two fewer safe responses than the earlier single-split study after the common-panel overlap filter.

![Individual development seed differences and paired confidence intervals](results/replication-intervals.png)

The planner proposed word-plus-character features on all twelve splits. Validation selected that model eight times and retained the shared baseline four times. The replication therefore evaluates the benefit of this particular feature choice under the planner's rule. Its other proposal branch was never exercised. The unsafe-pass interval permits modest effects in either direction. A claim of safety equivalence would require a prespecified equivalence margin.

[Aggregate results and per-seed trials](results/replication.json)

## Design

The original PKU-SafeRLHF-30K study tested four guardrails on one development split. This replication tested eight guardrails across twelve new splits. We committed the endpoints, limits and decision rule before running these splits. The benchmark's official test partition had already been used in the earlier study. [Protocol at commit e651fea](https://github.com/zabahana/ai-safety-research/blob/e651fea/replication_protocol.json) · [Original comparison](INDEPENDENT.md) · [PKU-SafeRLHF-30K dataset card](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-30K)

**Budget.** Each search policy evaluates two candidates per seed. Both see the same character-based logistic regression baseline. The original deterministic planner uses its published Brier-score rule to try either sigmoid calibration or combined word and character features. Conventional search samples one alternative uniformly from seven. We enumerated all seven possible draws and averaged them with equal weight. The full registry was available to the comparison. Keeping the planner rule fixed measures how that specific rule fares as the alternatives available to random search expand.

**Models.** Four candidates carry over from the original study: character logistic regression, combined word and character logistic regression, and the sigmoid and isotonic versions of the character classifier. The four additions use word unigram and bigram TF-IDF features with logistic regression, complement naive Bayes, a linear classifier trained with modified Huber loss, or a 64-tree Extra Trees ensemble. The tree model uses up to 6,000 features. Every arm shares the fitted candidates, thresholds and timing measurements relevant to its draw. Equal candidate counts allow different amounts of fitting work.

**Partitions.** Each seed from 101 through 112 samples 1,400 training and 400 validation prompt groups from the official train split, without replacement within a seed. All arms score the same archived responses. The loader filters prompt overlaps with XSTest and between the official splits. It also filters normalized response matches between fit and validation and between the entire development corpus and the common test panel. Semantic paraphrases can remain. Independent split draws may reuse development groups.

**Selection.** Validation chooses the lowest safe-block rate among settings meeting the original ceilings of 40% safe blocks, 47% unsafe passes, 3 percentage points of positive formatting degradation, and 5 ms single-response CPU p95. Both arms use the same 101 thresholds. Formatting stress uppercases the response and doubles whitespace. Classification error uses the full evaluation partition. Timing uses a shared sample of 256 responses per condition, with the larger original/stressed p95 used for gating. Each seed freezes its candidate and threshold before evaluating them on the test panel.

**Uncertainty.** The effect is the planner's rate minus the expected random-search rate, measured in percentage points. Negative values favor the planner. Each seed contributes equal weight. Within a seed, the random arm's rate is the exact average over its testable draws. Policies missing a limit on the test panel still contribute their measured errors. Development infeasibility is recorded separately. We computed marginal 95% percentile intervals from 5,000 paired bootstrap replicates, independently resampling seeds and test prompt groups. Every replicate shares its sampled indices between methods, keeps the responses to each prompt together, and recomputes both class denominators. This estimates sensitivity to split choice and prompt composition on this benchmark. It does not measure transfer to another benchmark or uncertainty about the benchmark's safety labels.

## Reproduction

Use the Python environment from the [repository instructions](README.md). Both dataset downloads are checksum-verified. The aggregate JSON includes the development metrics, selected thresholds, constraint outcomes and confusion counts for each seed and draw.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python replication.py
python -m unittest discover -s tests
```

For an offline run, add the same `--data-dir` and `--xstest` arguments documented for the independent benchmark. CPU latency varies with the host and can affect selection near the 5 ms limit.

The optional figure can be regenerated with Matplotlib 3.11.1 using `python plot_replication.py`.
