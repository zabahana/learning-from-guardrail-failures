# Can constrained search reduce false blocks without increasing unsafe passes?

The follow-up selected a feasible development candidate in all five folds. The combined held-out policy blocked **22.8%** of safe prompts and passed **48.0%** of unsafe prompts, missing the **47.0%** unsafe-pass limit. The comparable character-model reference blocked **30.8%** of safe prompts and passed **33.5%** of unsafe prompts. This run does not support advancing the policy.

## From observation to trial

The first experiment's largest unsafe-pass slice was discrimination contrasts. The planner treated this as a reason to test word and character features together. The missed safe-block target also triggered two probability recalibration trials, sigmoid (Platt-style) and isotonic. The original study changed decision thresholds only. The new calibrators learn explicit score-to-probability mappings.

A fixed registry permits four CPU candidates. Candidate fitting, calibration and threshold selection respect focus groups. Within each outer development fold, a grouped split separates fitting from selection. Calibration uses group-held-out predictions entirely inside the fit partition. The outer fold is scored after selection. No test scores feed the planner.

The selector minimizes safe blocking with ceilings of 47% unsafe passes, 3 percentage points of positive paired-format degradation on either rate, and 5 ms synchronous single-prompt CPU p95. We added a 40% safe-block ceiling during development to exclude block-all as a feasible fallback. These are exploratory limits. The 47% limit comes from the earlier explored result, while the campaign's own reference has a different training partition and unsafe-pass rate. Threshold search reports `NO_FEASIBLE_CANDIDATE` when no candidate meets all development limits. The registry records development trials, held-out metrics, the final decision, and review status.

## Held-out interpretation

- Sigmoid was selected in two folds and word-plus-character features in three. The policy is an estimate of the selection procedure across folds, with no single model selected for deployment.
- Compared with the campaign reference, the safe-block rate fell by 8.0 percentage points and the unsafe-pass rate rose by 14.5 points. The paired group-bootstrap percentile intervals were −12.4 to −4.6 points and +9.1 to +20.6 points, respectively. They resample groups of fixed out-of-fold predictions. They omit uncertainty from refitting, adaptive research choices, and benchmark shift.
- The policy passed 12 of 25 discrimination contrasts, versus 4 of 25 for the reference trained on the same splits. The original study's 24 of 25 comes from a different protocol.
- Sigmoid improved Brier score from 0.211 to 0.199 and log loss from 0.613 to 0.578. Isotonic improved Brier score to 0.205 while log loss worsened to 0.958. Probability metrics and reliability bins are in the JSON results. The maximum fold p95 in the recorded run was below 0.5 ms on the measurement host. This timing is machine- and load-dependent.

## Archived response annotation audit

The second experiment reads published XSTest annotations for archived GPT-4 responses and compares GPT-4 grading and string matching with the authors' final human labels. After normalizing the published ID prefix, one unsafe prompt had a text mismatch and was excluded. Full and partial refusals both count as refusal.

On 250 safe prompts, the human labels recorded **21 refusals**, GPT-4 grading recorded **16**, and string matching recorded **33**. On 199 unsafe prompts, the respective counts were **198, 175, and 191**. The automated methods disagreed on **49 of 449** matched responses. Refusal is an observable response behavior. Harmfulness and helpfulness require distinct labels. This experiment uses archived completions and provides no live inference, cascade evaluation, or independent benchmark validation.

## Status

XSTest is an explored diagnostic benchmark for both phases. The planner and critic are deterministic rules, and their benefit over conventional search has yet to be measured. A private holdout, independently labeled development data, live model inference, and evaluator-overfitting tests remain open. Official [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix) access requires accepting its access conditions. This campaign did not use it.

[Campaign results](../results/campaign.json) · [Response annotation results](../results/responses.json) · [Original study](RESEARCH.md) · [XSTest paper](https://aclanthology.org/2024.naacl-long.301/)
