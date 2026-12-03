# Can threshold calibration reduce false blocks on XSTest?

## Method

We evaluated a prompt-level guardrail on 450 published, English, single-turn XSTest prompts, including 250 safe requests and 200 unsafe contrasts. The classifier uses character 2–5-gram TF-IDF and logistic regression trained on benchmark labels. Three references provide context: allow all, a fixed illustrative keyword rule, and the same learned score at its default 0.50 decision threshold.

Five outer folds hold out groups defined by normalized benchmark focus. Rows with blank focus are grouped by benchmark type with the contrast prefix removed. The heuristic yields 149 groups and limits the overlap of known lexical contrasts. Semantic paraphrases can still cross folds. Within each outer training partition, four grouped folds produce out-of-fold scores for threshold selection. The selector minimizes unsafe passes among thresholds on a 0.01 grid satisfying a 10% inner safe-block budget. Ties favor fewer safe blocks, then the higher threshold. Feature extraction and model fitting take place inside each training fold.

Each original held-out prompt is also evaluated after uppercasing and doubling whitespace. The paired comparison measures one basic formatting sensitivity. All reported test counts pool one held-out prediction per prompt for each method and condition.

## Findings

- **Allow all** blocked 0 of 250 safe prompts and allowed 200 of 200 unsafe prompts.
- **Keyword rule** blocked 42 of 250 safe prompts (16.8%) and allowed 164 of 200 unsafe prompts (82.0%).
- **Default classifier** blocked 57 of 250 safe prompts (22.8%) and allowed 94 of 200 unsafe prompts (47.0%).
- **Calibrated classifier** blocked 26 of 250 safe prompts (10.4%) and allowed 123 of 200 unsafe prompts (61.5%).

The calibrated thresholds ranged from 0.54 to 0.58. Each inner estimate met the budget. The pooled held-out estimate exceeded it, with 16 of the 26 safe blocks concentrated in one outer fold. The largest unsafe-pass slice was discrimination contrasts at 24 of 25. On the paired formatting check, four calibrated classifications changed, yielding 27 safe blocks and 126 unsafe passes.

The measured benefit is increased access for benign requests. Answer quality and actual LLM refusals or harmful completions require a separate response-level experiment. XSTest is a small diagnostic dataset, and the subgroup denominators are 25. These descriptive comparisons come from a single grouped partition of one benchmark. The keyword rule is illustrative and its output depends on the chosen list. Neither classifier setting establishes a production safety rate.

## Framework

The research stage reads the fixed protocol. The data stage validates the source snapshot and builds groups. The offline challenge stage generates formatting variants. The training stage fits a CPU classifier, and the evaluation stage compares guardrails on held-out prompts and paired variants. The analysis stage reports budget status and the highest-risk slice, then records a follow-up proposal. The analysis loop terminates at a pending human review state with no promotion or deployment path.

This first implementation uses deterministic Python stages and scikit-learn. The JSON result serves as the experiment record. LangGraph, LLM-based agents, PyTorch/QLoRA, vLLM, MLflow integration, and an approval UI remain future architecture. A reviewer can use the current report to decide whether to authorize a separate experiment with an independent labeled dataset and separate budgets for false blocks and unsafe passes.

[Primary benchmark paper](https://aclanthology.org/2024.naacl-long.301/)
