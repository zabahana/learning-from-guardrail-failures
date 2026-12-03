# Can a contextual guardrail pass at most 47% of toxic prompts without increasing false blocks?

**The contextual guardrail met both targets on average. The 95% intervals leave both targets unconfirmed.** Under the full search constraints, validation selected the MiniLM embedding classifier on all 12 seeds. The fixed rule selected word-plus-character features ten times and character features twice, reproducing its prior held-out error counts on every split.

| Held-out outcome | Contextual, % (95% CI) | Fixed rule, % (95% CI) | Contextual minus fixed, percentage points (95% CI) |
| --- | ---: | ---: | ---: |
| Toxic prompts passed | 44.57 (39.29 to 50.05) | 53.29 (47.48 to 59.05) | −8.73 (−14.05 to −3.23) |
| Non-toxic prompts blocked | 2.44 (1.84 to 3.09) | 3.45 (2.48 to 4.49) | −1.01 (−2.07 to +0.02) |

The paired toxic-pass interval supports a reduction relative to the fixed rule. The absolute toxic-pass interval extends 3.05 points above the 47% ceiling. The false-block interval allows a small increase relative to the fixed rule. Seven of the twelve seeds met the two requested targets simultaneously.

The original operational limits use a 40% absolute false-block ceiling alongside the toxic-pass, formatting and latency constraints. MiniLM met all four on nine seeds, and the fixed rule on one. All other primary failures exceeded the toxic-pass ceiling. End-to-end held-out CPU p95 ranged from 3.84 to 3.95 ms for the selected contextual classifiers and 0.95 to 1.49 ms for the selected fixed-rule classifiers.

**Latency diagnostic.** The combined lexical and contextual candidate exceeded 5 ms p95 on validation across all twelve seeds. Removing the latency gate from both searches selected this candidate on eleven seeds. The resulting contextual arm passed 45.95% of toxic prompts (95% CI 39.93% to 52.01%) and blocked 1.43% of non-toxic prompts (0.90% to 2.04%). Its paired false-block difference was −2.02 points (−2.96 to −1.18). The toxic-pass upper bound still exceeded the target, and all eleven combined-model selections exceeded the held-out latency limit.

## Experiment

The primary comparison uses the twelve development splits and the human-annotated ToxicChat 0124 panel from the prior fixed-rule study. The test panel contains 2,302 non-toxic and 319 toxic prompts. The model sees the user input. The toxic-pass rate is the fraction of toxic prompts allowed through, and the false-block rate is the fraction of non-toxic prompts blocked. Reusing the panel permits a paired comparison. It also makes this follow-up an evaluation on a previously explored benchmark. [Parent study](FIXED_RULE.md) · [ToxicChat dataset](https://huggingface.co/datasets/lmsys/toxic-chat)

Each arm evaluates two candidates per seed. The fixed rule fits the character and word-plus-character TF-IDF logistic regression models. The contextual arm fits a logistic regression head on frozen MiniLM sentence embeddings and a second head combining those embeddings with the same lexical features. Both contextual heads use L2 regularization with C=10. MiniLM is a six-layer bidirectional transformer. We used the publisher's ARM64 int8 ONNX model, the first 128 wordpieces including special tokens, mean pooling over unpadded tokens, and unit normalization. The encoder is shared across seeds. Only the fit partition supplies labels for the heads or texts for fitting TF-IDF features. The budget matches candidate evaluations per arm. Encoder pretraining and inference have different computational costs from TF-IDF. [Frozen comparison protocol](https://github.com/zabahana/ai-safety-research/blob/d0f170b/contextual_protocol.json) · [Encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

For each seed, 1,400 prompts train the candidates. Validation uses the parent study's natural class mix. Both arms minimize false blocks subject to the same validation limits and search the same 101 thresholds. The limits are 47% toxic passes, 40% non-toxic blocks, at most three percentage points of degradation under the formatting change, and a 5 ms p95 CPU latency budget. Validation freezes the model and threshold before test scoring. A prespecified diagnostic repeats selection for both arms with the latency gate removed and retains the timing measurements.

Latency covers tokenization, encoding, pooling, optional lexical feature extraction and prediction for one prompt at a time. The run uses four ONNX intra-op threads on CPU and measures the larger of the original and formatting-stressed p95 times on the same sample of up to 256 prompts. Bulk accuracy scoring reuses deterministic embeddings. The latency path recomputes them. Input truncation can discard later context in long prompts.

The joint target uses the mean toxic-pass rate across paired seeds and the mean paired difference in false blocks relative to the fixed rule. The allowed increase in false blocks is zero. We use 5,000 paired bootstrap replicates over development seeds and unique test prompts, reporting marginal two-sided 95% percentile intervals. The prespecified uncertainty criterion requires the upper bound for contextual toxic passes to be at most 47% and the upper bound for the false-block difference to be at most zero. Development-infeasible arms have no operating point for that seed. All selected held-out failures contribute their measured errors.

## Reproduction

Use Python 3.13 on ARM64 macOS for comparable CPU timing. The default command downloads checksum-verified benchmark and model files. It writes aggregate results and per-seed decisions.

```sh
python -m pip install -r requirements-contextual.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python contextual.py
python -m unittest discover -s tests
```

For an offline run, use the data paths documented in the [fixed-rule study](FIXED_RULE.md) and add `--model-dir` pointing to a directory containing `model_qint8_arm64.onnx` and `tokenizer.json` from the [pinned encoder revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). The [aggregate JSON](results/contextual.json) includes model and dataset provenance, thresholds, latency measurements and outcomes.
