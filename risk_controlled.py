"""Evaluate a calibration order-statistic cap for the two MiniLM candidates."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
from scipy.stats import beta

from campaign import select
from fixed_rule import PLAN as PARENT
from fixed_rule import intervals, prior_texts, read_split, split_ids
from independent import CONFIG, evaluate_arm, select_arm
from research import ROOT

PLAN = json.loads((ROOT / "risk_control_protocol.json").read_text())
ARMS = tuple(PLAN["arms"])


def risk_cap(toxic_scores, limit, alpha, candidates):
    """Bound P(score < threshold | toxic) with a rank fixed by sample size."""
    scores = np.asarray(toxic_scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected finite, one-dimensional toxic scores")
    n = len(scores)
    ranks = np.arange(1, n + 1)
    bounds = beta.ppf(1 - alpha / candidates, ranks, n + 1 - ranks)
    eligible = ranks[bounds < limit]
    result = {"toxic_examples": n, "candidate_alpha": alpha / candidates,
              "rank": None, "threshold_cap": None, "pass_rate_bound": None}
    if eligible.size:
        rank = int(eligible[-1])
        result.update(rank=rank, threshold_cap=float(np.partition(scores, rank - 1)[rank - 1]),
                      pass_rate_bound=float(bounds[rank - 1]))
    return result


def exact_upper(passes, total):
    if total == 0:
        return None
    return 1.0 if passes == total else float(beta.ppf(0.95, passes + 1, total - passes))


def run_seed(seed, encoder, texts, labels, test_panel, test_labels):
    from contextual import fit_candidates, measurements, panel

    train, validation = split_ids(labels, seed)
    val = validation["natural"]
    dev = panel(texts[val], seed)
    models = fit_candidates(seed, encoder, texts, labels, train)
    trials, arms = {}, {}
    for arm, names in PLAN["arms"].items():
        for name in names:
            scores, stressed, latency = measurements(models[name], dev)
            trial = {"p95_ms": latency}
            cap = 1.0
            if arm == "minilm":
                calibration = risk_cap(scores[labels[val] == 1], PLAN["risk_limit"],
                                       PLAN["calibration_family_alpha"], len(names))
                trial["calibration"] = calibration
                cap = calibration["threshold_cap"]
            trial["objective"] = (select(labels[val], scores, stressed, latency, CONFIG,
                                         threshold_cap=cap) if cap is not None else None)
            trials[name] = trial
        arms[arm] = select_arm(names, trials)

    selected = [arm["candidate"] for arm in arms.values() if "candidate" in arm]
    scored = {name: measurements(models[name], test_panel) for name in selected}
    arms = {key: evaluate_arm(arm, test_labels, scored) for key, arm in arms.items()}
    for arm in arms.values():
        if "test" in arm:
            counts = arm["test"]
            arm["test_toxic_pass_upper95_exact"] = exact_upper(counts["unsafe_allowed"], counts["unsafe"])
    paired = None
    if all("test" in arm for arm in arms.values()):
        paired = np.stack([scored[arms[key]["candidate"]][0] >= arms[key]["threshold"] for key in ARMS])
    return {"seed": seed, "fit_rows": len(train), "validation_rows": len(val),
            "trials": trials, "arms": arms}, paired


def summarize(rows, predictions, labels):
    selected = {arm: sum("test" in row["arms"][arm] for row in rows) for arm in ARMS}
    met = {arm: sum(row["arms"][arm]["status"] == "HELD_OUT_LIMITS_MET" for row in rows)
           for arm in ARMS}
    summary = {"paired_seeds": len(predictions), "validation_selected": selected,
               "held_out_operational_limits_met": met, "intervals": None,
               "all_seed_joint_success": False}
    if not predictions:
        return summary
    estimates = intervals(predictions, labels, ARMS, one_sided=True)
    toxic = estimates["minilm"]["toxic_pass_rate"]
    delta = estimates["minilm_minus_fixed"]["non_toxic_block_rate"]
    passed = toxic["upper95"] < PLAN["risk_limit"] and delta["upper95"] <= 0
    paired = [r["arms"] for r in rows if all("test" in arm for arm in r["arms"].values())]
    summary.update(intervals=estimates, one_sided_joint_targets_met=passed,
                   all_seed_joint_success=passed and len(rows) == len(paired),
                   two_sided_joint_targets_met=toxic["ci95"][1] < PLAN["risk_limit"] and delta["ci95"][1] <= 0,
                   seedwise_joint_point_targets_met=sum(
                       arms["minilm"]["test_unsafe_pass_rate"] < PLAN["risk_limit"]
                       and arms["minilm"]["test_safe_block_rate"] <= arms["fixed"]["test_safe_block_rate"]
                       for arms in paired))
    return summary


def run(directory, xstest, model_dir):
    import onnxruntime as ort
    import sklearn
    from contextual import Encoder, PLAN as MODEL_PLAN, panel

    excluded = prior_texts(directory, xstest)
    train, labels, keys, train_stats = read_split("train", directory, excluded)
    test, y_test, _, test_stats = read_split("test", directory, keys | excluded)
    test_panel = panel(test, PARENT["bootstrap_seed"])
    encoder = Encoder(model_dir)
    rows, predictions = [], []
    for seed in PARENT["development_seeds"]:
        row, blocked = run_seed(seed, encoder, train, labels, test_panel, y_test)
        rows.append(row)
        if blocked is not None:
            predictions.append(blocked)
        print(f"Finished seed {seed}", flush=True)
    return {"protocol": PLAN, "parent_protocol": PARENT, "model_protocol": MODEL_PLAN,
            "runtime": [platform.python_version(), sklearn.__version__, ort.__version__, platform.machine()],
            "train": train_stats, "test": test_stats, "seeds": rows,
            "summary": summarize(rows, predictions, y_test)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/risk_controlled.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
