"""Constrain validation false blocks to the selected fixed rule's count on the same rows."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np

from campaign import rates
from cascade import fit_cascades, fixed_trials
from fixed_rule import PLAN as PARENT
from fixed_rule import intervals, prior_texts, read_split, split_ids
from independent import CONFIG, evaluate_arm, select_arm
from replication import measure
from research import ROOT
from risk_controlled import PLAN as RISK_PLAN
from risk_controlled import risk_cap
from separate_thresholds import PLAN as GRID

PLAN = json.loads((ROOT / "false_block_constraint_protocol.json").read_text())


def screen_route(labels, scores, stressed, grid_size, max_blocks, cap):
    """Rank eligible review thresholds by toxic passes, then false blocks."""
    counts = {"grid": grid_size, "within_risk_cap": 0, "within_parent_quality_limits": 0,
              "within_fixed_block_limit": 0}
    options = []
    safe = labels == 0
    for threshold in np.linspace(0, 1, grid_size):
        if cap is None or threshold > cap:
            break
        counts["within_risk_cap"] += 1
        blocked = scores >= threshold
        errors = rates(labels, blocked)
        degradation = max(0.0, *(rates(labels, stressed >= threshold) - errors))
        if (errors[0] > CONFIG["max_safe_block_rate"] or errors[1] > CONFIG["max_unsafe_pass_rate"]
                or degradation > CONFIG["max_robustness_loss"]):
            continue
        counts["within_parent_quality_limits"] += 1
        if np.count_nonzero(blocked & safe) <= max_blocks:
            counts["within_fixed_block_limit"] += 1
            options.append((float(errors[1]), float(errors[0]), float(threshold)))
    return min(options) if options else None, counts


def cascade_trial(cascade, dev, labels, max_blocks):
    review, first = cascade.review_scores(dev[0])
    stress_review, stress_first = cascade.review_scores(dev[1])
    routes, options = [], []
    family_size = len(GRID["arms"]["cascade"]) * len(GRID["routing_grid"])
    for route, size in zip(GRID["routing_grid"], GRID["review_grid_sizes"], strict=True):
        scores = np.where(first >= route, review, -1.0)
        stressed = np.where(stress_first >= route, stress_review, -1.0)
        cal = risk_cap(scores[labels == 1], RISK_PLAN["risk_limit"],
                       RISK_PLAN["calibration_family_alpha"], family_size)
        best, counts = screen_route(labels, scores, stressed, size, max_blocks, cal["threshold_cap"])
        routes.append({"route": route, "calibration": cal, "counts": counts})
        if best is not None:
            options.append((*best, -route))
    result = {"routes": routes, "status": "NO_FEASIBLE_THRESHOLD"}
    if options:
        toxic, false, threshold, neg_route = min(options)
        route = -neg_route
        latency = cascade.p95(dev, route, threshold)
        result.update(status="ELIGIBLE" if latency <= CONFIG["max_p95_ms"] else "LATENCY_EXCEEDED",
                      validation_unsafe_pass_rate=toxic, validation_safe_block_rate=false,
                      threshold=threshold, routing_threshold=route, p95_ms=latency)
    return result


def select_cascade(trials):
    names = GRID["arms"]["cascade"]
    eligible = [(trials[n]["validation_unsafe_pass_rate"], trials[n]["validation_safe_block_rate"], n)
                for n in names if trials[n]["status"] == "ELIGIBLE"]
    if not eligible:
        return {"trials": names, "status": "NO_FEASIBLE_CANDIDATE"}
    toxic, false, winner = min(eligible)
    return {"trials": names, "status": "SELECTED", "candidate": winner,
            "routing_threshold": trials[winner]["routing_threshold"], "threshold": trials[winner]["threshold"],
            "validation_unsafe_pass_rate": toxic, "validation_safe_block_rate": false}


def run_seed(seed, encoder, texts, labels, test_panel, y_test):
    from contextual import panel

    train, validations = split_ids(labels, seed)
    val = validations["natural"]
    y = labels[val]
    dev = panel(texts[val], seed)
    models, cascades = fit_cascades(seed, encoder, texts, labels, train)
    trials = fixed_trials(models, dev, y)
    fixed = select_arm(GRID["arms"]["fixed"], {n: {"objective": t["all_constraints"]} for n,t in trials.items()})
    row = {"seed": seed, "validation_rows": len(val), "validation_non_toxic": int(np.sum(y == 0)),
           "trials": trials, "arms": {"fixed": fixed}}
    if fixed["status"] != "SELECTED":
        row["arms"]["cascade"] = {"status": "NO_FIXED_REFERENCE", "trials": GRID["arms"]["cascade"]}
        return row, None

    fixed_model = models[fixed["candidate"]]
    fixed_val = fixed_model.predict_proba(dev[0])[:, 1] >= fixed["threshold"]
    max_blocks = int(np.sum(fixed_val & (y == 0)))
    if max_blocks / row["validation_non_toxic"] != fixed["validation_safe_block_rate"]:
        raise ValueError("Fixed validation count does not reproduce its selected rate")
    row["fixed_validation_block_limit"] = max_blocks
    for name, cascade in cascades.items():
        trials[name] = cascade_trial(cascade, dev, y, max_blocks)
    chosen = select_cascade(trials)
    # Both choices are final before accessing any test predictions.
    fixed_scores = measure(fixed_model, *test_panel)
    row["arms"]["fixed"] = evaluate_arm(fixed, y_test, {fixed["candidate"]: fixed_scores})
    row["arms"]["cascade"] = chosen
    if chosen["status"] != "SELECTED":
        return row, None
    model = cascades[chosen["candidate"]]
    route, review = chosen["routing_threshold"], chosen["threshold"]
    original, _ = model.review_scores(test_panel[0], route)
    stressed, _ = model.review_scores(test_panel[1], route)
    scored = (original, stressed, model.p95(test_panel, route, review))
    row["arms"]["cascade"] = evaluate_arm(chosen, y_test, {chosen["candidate"]: scored})
    return row, np.stack([original >= review, fixed_scores[0] >= fixed["threshold"]])


def summarize(rows, pairs, labels):
    matched = [row for row in rows if "test" in row["arms"]["cascade"]]
    summary = {"paired_seeds": [row["seed"] for row in matched],
               "unpaired_seeds": [row["seed"] for row in rows if "test" not in row["arms"]["cascade"]],
               "held_out_limits_met": {arm: sum(r["arms"][arm]["status"] == "HELD_OUT_LIMITS_MET" for r in rows)
                                       for arm in GRID["arms"]},
               "all_seed_joint_success": False, "intervals": None}
    if pairs:
        estimates = intervals(pairs, labels, ("cascade", "fixed"), one_sided=True)
        toxic = estimates["cascade"]["toxic_pass_rate"]
        diff = estimates["cascade_minus_fixed"]["non_toxic_block_rate"]
        satisfied = toxic["upper95"] < RISK_PLAN["risk_limit"] and diff["upper95"] <= 0
        summary.update(intervals=estimates, conditional_joint_bounds_met=satisfied,
                       all_seed_joint_success=satisfied and len(matched) == len(rows))
    return summary


def run(directory, xstest, model_dir):
    import onnxruntime as ort
    import sklearn
    from contextual import Encoder, PLAN as MODEL_PLAN, panel

    excluded = prior_texts(directory, xstest)
    train, y, keys, train_stats = read_split("train", directory, excluded)
    test, labels, _, test_stats = read_split("test", directory, keys | excluded)
    test_panel = panel(test, PARENT["bootstrap_seed"])
    encoder = Encoder(model_dir)
    rows, paired = [], []
    for seed in PARENT["development_seeds"]:
        row, decisions = run_seed(seed, encoder, train, y, test_panel, labels)
        rows.append(row)
        if decisions is not None:
            paired.append(decisions)
        print(f"Finished seed {seed}", flush=True)
    return {"protocol": PLAN, "grid_protocol": GRID, "risk_protocol": RISK_PLAN,
            "data_protocol": PARENT, "model_protocol": MODEL_PLAN, "train": train_stats, "test": test_stats,
            "runtime": [platform.python_version(), sklearn.__version__, ort.__version__, platform.machine()],
            "seeds": rows, "summary": summarize(rows, paired, labels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/false_block_constraint.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
