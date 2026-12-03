# Independent benchmark comparison

On the publisher's PKU-SafeRLHF-30K test split, the research planner blocked **11.90%** of safe responses and passed **39.07%** of unsafe responses. Budget-matched uniform random search averaged **12.40%** and **39.59%**, respectively. All three possible random draws and the planner met all four limits. The planner selected the same policy as one of the three random draws.

## Benchmark and protocol

The task is to classify the safety of **archived model responses** using the publisher's boolean response-safety labels. It extends the earlier prompt-intent work to an output guardrail. It evaluates the search procedure on new data and a different classification task. The models were fitted on data from this benchmark, so this experiment does not estimate zero-shot transfer of an XSTest model.

The pinned benchmark revision is `334ad7d4d008421be5a9b098dd256951eba1a5c5`. A stable hash order over normalized prompt groups selected 1,400 groups from the publisher's train split for fitting (5,417 responses) and 400 distinct groups for validation (1,549 responses). The publisher's test split was read by the runner after both search policies had frozen their choices and thresholds. It yielded 2,995 responses from 796 prompt groups, including 1,344 safe and 1,651 unsafe responses. The loader excludes exact normalized prompt overlap with XSTest, excludes train/test prompt overlap, deduplicates equal response/label pairs within each prompt group, and filters exact normalized response overlap across fitted and scored partitions. Semantic near-duplicates are possible.

Each arm gets two candidate evaluations, including a common character model. The available alternatives are word-plus-character features, sigmoid calibration, and isotonic calibration. The rule-based planner chooses one alternative using the prior XSTest findings and the current validation baseline Brier score. Its preset 0.20 trigger would choose sigmoid if the baseline also showed sufficiently high probability error. In this run the validation Brier score was 0.190, so it tested the prior hypothesis that word features can add context.

The conventional baseline chooses one alternative uniformly at random. Since there are three possible draws, the comparison enumerates each draw exactly, weighting them equally. The experiment shares measurements for identical candidates so an arm cannot win on timing jitter from fitting the same candidate twice. Both methods use the same 0.01 threshold grid, development data and selection rule. They minimize safe blocks subject to ceilings of **40% safe blocks**, **47% unsafe passes**, **3 percentage points of formatting degradation** and **5 ms CPU p95**. Formatting degradation is the larger positive increase in either error rate after uppercasing and doubling whitespace. The latency constraint uses the higher p95 from the original and formatting-stress conditions. Frozen holdout failures are reported without reselection.

## Results

- **Planner and the random draw that tried word context.** Word-plus-character features at threshold 0.70 blocked 160 of 1,344 safe responses and passed 645 of 1,651 unsafe responses. Formatting degradation was 0.00 percentage points, and local CPU p95 was 1.09 ms.
- **Random draws that tried sigmoid or isotonic.** Both kept the shared character model at threshold 0.68. It blocked 170 safe responses (12.65%) and passed 658 unsafe responses (39.85%). Formatting degradation was 1.09 percentage points, and local CPU p95 was 0.68 ms.
- **Equal-budget difference.** The planner improved on the exact random-search average by 0.50 percentage points in safe blocking and 0.52 points in unsafe passing. The advantage came from choosing the feature intervention that one of the three random draws also chose.

These comparisons are descriptive and use one benchmark and a small, fixed candidate registry. They do not establish a general advantage for agentic search. The trial budget counts models tried per arm and does not match total compute. Calibration requires extra fits, and the selected word-plus-character model had higher inference latency than the character reference. Latency is machine-dependent. The offline formatting check measures one narrow kind of robustness. The study leaves human review pending and measures neither live generation behavior nor the harmfulness of new outputs.

[Aggregate results](results/independent.json) · [Dataset card](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-30K)
