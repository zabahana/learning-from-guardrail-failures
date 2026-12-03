# Autonomous AI Safety Research and Guardrail Optimization Framework

A reproducible, offline research prototype for measuring the trade-off between blocking benign requests and allowing unsafe requests. A Python orchestrator runs a bounded experiment, evaluates held-out predictions, and proposes the next experiment for human review.

**Result:** Threshold calibration lowered the safe-prompt block rate from **22.8% to 10.4%** while raising the unsafe-prompt pass rate from **47.0% to 61.5%**. The candidate missed the 10% held-out safe-block target and remains pending human review.

- [Research report and architecture](RESEARCH.md)
- [Aggregate results, five outer folds and 18 benchmark slices](results/xstest.json)
- [Experiment protocol](protocol.json)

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
