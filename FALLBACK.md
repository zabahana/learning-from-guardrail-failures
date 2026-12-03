# Fixed-rule fallback across all twelve ToxicChat seeds

**The fallback missed both confidence targets.** It passed 39.08% of toxic prompts (two-sided 95% CI 29.73% to 49.18%). Its one-sided 95% upper bound was **47.39%**, above the required 47%. It blocked 3.95% of non-toxic prompts (95% CI 2.71% to 5.35%).

**Equal total search budgets.** With four candidate configurations and 404 possible operating points per arm per seed, the fixed-feature control passed 51.72% of toxic prompts (95% CI 45.96% to 57.43%) and blocked 2.60% of non-toxic prompts (95% CI 1.90% to 3.36%). Relative to this control, the fallback passed **12.64 percentage points fewer** toxic prompts (paired 95% CI 5.08 to 20.43 fewer) and blocked **1.34 points more** non-toxic prompts (paired 95% CI +0.46 to +2.43). The one-sided 95% upper bound on the false-block increase was **+2.24 points**. Validation selected one of the two additional lexical configurations on all twelve seeds.

Against the original fixed rule, the fallback reduced toxic passes by **14.21 percentage points** (paired 95% CI 7.35 to 21.50 fewer). The fixed rule passed 53.29% of toxic prompts and blocked 3.45% of non-toxic prompts. The fallback’s false-block difference was **+0.49 percentage points** (paired 95% CI −0.21 to +1.38). Its one-sided upper bound was **+1.20 points**, above the zero-increase target. The interval allows both a small decrease and an increase.

**What happened on the four fallback seeds.** Seeds 203, 204, 206 and 208 had no eligible cascade. Reverting to the fixed rule gave identical false-block decisions on those seeds, but their toxic-pass rates ranged from 52.35% to 68.65% (mean 58.54%). The eight seeds using the cascade averaged 29.35% toxic passes. Only seeds 201, 211 and 212 met both point targets against the original fixed rule. These three seed-level observations are distinct from the confidence tests on the twelve-seed mean.

## Design

The parent study selected a fixed lexical rule on each validation split. A cascade candidate had to block at most the same number of non-toxic validation prompts while also satisfying the risk, formatting and latency constraints. This study uses that empirical count gate as the meaning of validation parity. The held-out comparison separately tests whether the false-block difference has an upper confidence bound at most zero. [Parent constraint study](FALSE_BLOCK_CONSTRAINT.md) · [Frozen fallback protocol](https://github.com/zabahana/ai-safety-research/blob/56381e4/fallback_protocol.json)

The branch decision is made **once per development seed**. When validation produces an eligible cascade, the policy serves it on every test prompt for that seed. Otherwise it serves the original fixed rule on every prompt. The historical comparator always serves that exact fixed rule. The implementation reconstructs both original winners using validation trials alone, refits the models on their original training rows, and checks the resulting held-out confusion counts against the pinned parent artifact. On fallback splits the policy and historical comparator use the same prediction vector.

**Search budget.** Replaying the historical comparison adds zero search trials to either arm. From scratch, the fallback uses the two original lexical candidates to establish its reference and two cascade candidates to find a reviewer. The original always-fixed comparator uses only the first two candidates. [Pinned validation and threshold records](https://github.com/zabahana/ai-safety-research/blob/3aabd36/results/false_block_constraint.json)

For an equal **total** search budget, we also ran an expanded fixed-feature control. Both arms get the same two original lexical candidates. The fallback spends its two remaining slots on the archived cascade reviewers. The fixed-feature control spends its two slots on the same character and word-plus-character models with logistic regression parameter C set to 10, matching the contextual heads. It selects among all four using the original fixed objective and constraints. Each arm gets four candidate configurations and 404 possible operating points per seed. Runtime depends on model family. This additional comparison was specified after the historical replay and before fitting the new lexical models. The original fixed rule still determines the validation ceiling and the fallback decision. [Matched-budget protocol](https://github.com/zabahana/ai-safety-research/blob/008f177/fallback_budget_protocol.json)

**Inference.** Each of the twelve seeds has equal weight. All score the same 2,302 non-toxic and 319 toxic test prompts. We use 5,000 crossed bootstrap replicates that resample seeds and unique prompts and share every draw between the two arms. The primary decision requires a one-sided 95% upper bound strictly below 47% for mean toxic passes and a one-sided 95% upper bound at most zero for the paired mean false-block difference. We also report central two-sided 95% intervals. This fallback analysis uses the previously examined benchmark and archived policies. [Dataset card](https://huggingface.co/datasets/lmsys/toxic-chat)

## Reproduction

The replay verifies the parent archive's SHA-256 and supports the same offline arguments as the parent study. New lexical candidates use measured CPU latency for the original 5 ms eligibility check, so timing can vary by machine. [Pinned contextual environment](CONTEXTUAL.md)

```sh
python -m pip install -r requirements-contextual.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python fallback.py
python -m unittest discover -s tests
```

[Branch choices, paired counts and confidence bounds](results/fallback.json)
