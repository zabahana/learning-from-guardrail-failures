"""Replay a deterministic validation fallback on every ToxicChat development seed."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from campaign import fit, select
from cascade import fit_cascades
from false_block_constraint import GRID, select_cascade
from fixed_rule import PLAN as PARENT
from fixed_rule import intervals, prior_texts, read_split, split_ids
from independent import CONFIG, select_arm
from replication import measure
from research import ROOT, metrics

PLAN = json.loads((ROOT / "fallback_protocol.json").read_text())
BUDGET = json.loads((ROOT / "fallback_budget_protocol.json").read_text())


def select_fixed(trials):
    return select_arm(list(trials), {n: {"objective": t["all_constraints"]} for n, t in trials.items()})


def matched_budget():
    shared = BUDGET["shared_reference"]
    reviewers = BUDGET["fallback_extension"]
    if shared != GRID["arms"]["fixed"] or reviewers != GRID["arms"]["cascade"]:
        raise ValueError("Budget protocol must cover the candidates used in the archive")
    lexical_points = CONFIG["threshold_steps"] + 1
    if lexical_points != BUDGET["thresholds_per_candidate"] or sum(GRID["review_grid_sizes"]) != lexical_points:
        raise ValueError("Fixed and cascade threshold grid sizes differ")
    candidate_counts = (len(shared) + len(reviewers), len(shared) + len(BUDGET["fixed_extension"]))
    if candidate_counts[0] != candidate_counts[1]:
        raise ValueError("Total candidate budgets differ")
    return {"total_candidates_per_arm": candidate_counts[0],
            "possible_operating_points_per_arm": candidate_counts[0] * lexical_points}


def validation_choice(trials):
    """The branch decision accepts only validation trials."""
    fixed = select_fixed({name: trials[name] for name in GRID["arms"]["fixed"]})
    if fixed["status"] != "SELECTED":
        raise ValueError("A fixed-rule operating point is required for fallback")
    cascade = select_cascade(trials)
    if cascade["status"] != "SELECTED":
        return "fixed", fixed, fixed
    if cascade["validation_safe_block_rate"] > fixed["validation_safe_block_rate"]:
        raise ValueError("Selected cascade exceeds the fixed validation false-block rate")
    return "cascade", cascade, fixed


def load_archive():
    source = (ROOT / PLAN["validation_archive"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != PLAN["archive_sha256"]:
        raise ValueError("Validation archive differs from the frozen protocol")
    archive = json.loads(source)
    if [row["seed"] for row in archive["seeds"]] != PARENT["development_seeds"]:
        raise ValueError("Archive seed panel differs from the study protocol")
    return archive


def matched_fixed_search(original, texts, labels, train, val, seed):
    from contextual import panel

    dev = panel(texts[val], seed)
    trials = {name: original[name] for name in BUDGET["shared_reference"]}
    models, extra_trials = {}, {}
    for name, features in BUDGET["fixed_extension"].items():
        model = fit(features, texts[train], labels[train], train, seed,
                    regularization_c=BUDGET["fixed_extension_C"])
        scores, stressed, p95 = measure(model, *dev)
        objective = select(labels[val], scores, stressed, p95, CONFIG)
        extra_trials[name] = {"all_constraints": objective, "p95_ms": p95}
        models[name] = model
    selected = select_fixed({**trials, **extra_trials})
    return selected, models.get(selected["candidate"]), extra_trials


def run_seed(row, encoder, texts, train_labels, test, labels):
    seed = row["seed"]
    branch, chosen, fixed = validation_choice(row["trials"])
    train, validations = split_ids(train_labels, seed)
    expanded, extra_model, extra_trials = matched_fixed_search(
        row["trials"], texts, train_labels, train, validations["natural"], seed
    )
    if branch == "cascade":
        models, cascades = fit_cascades(seed, encoder, texts, train_labels, train)
        fixed_model = models[fixed["candidate"]]
        scores, _ = cascades[chosen["candidate"]].review_scores(test, chosen["routing_threshold"])
        cascade_blocks = scores >= chosen["threshold"]
    else:
        fixed_model = fit(fixed["candidate"], texts[train], train_labels[train], train, seed)
    fixed_blocks = fixed_model.predict_proba(test)[:, 1] >= fixed["threshold"]
    if extra_model is None:
        if expanded["candidate"] != fixed["candidate"] or expanded["threshold"] != fixed["threshold"]:
            raise ValueError("Original lexical winner changed without selecting an extra candidate")
        expanded_blocks = fixed_blocks
    else:
        expanded_blocks = extra_model.predict_proba(test)[:, 1] >= expanded["threshold"]
    served = cascade_blocks if branch == "cascade" else fixed_blocks
    fixed_counts, served_counts = metrics(labels, fixed_blocks), metrics(labels, served)
    if fixed_counts != row["arms"]["fixed"]["test"] or served_counts != row["arms"][branch]["test"]:
        raise ValueError(f"Replay did not reproduce the archived counts for seed {seed}")
    toxic_pass = served_counts["unsafe_allowed"] / served_counts["unsafe"]
    result = {
        "seed": seed, "served_branch": branch, "chosen": chosen, "fixed": fixed,
        "fixed_validation_block_limit": row["fixed_validation_block_limit"],
        "validation_non_toxic": row["validation_non_toxic"], "policy_test": served_counts,
        "fixed_test": fixed_counts, "different_decisions": int(np.count_nonzero(served != fixed_blocks)),
        "budget_matched_fixed": expanded, "extra_fixed_trials": extra_trials,
        "budget_matched_fixed_test": metrics(labels, expanded_blocks),
        "joint_point_targets_met": (toxic_pass < 0.47
                                    and served_counts["safe_blocked"] <= fixed_counts["safe_blocked"]),
    }
    return result, np.stack([served, fixed_blocks, expanded_blocks])


def summarize(rows, decisions, labels):
    if [row["seed"] for row in rows] != PARENT["development_seeds"] or len(decisions) != len(rows):
        raise ValueError("All twelve paired decisions are required")
    choices = np.asarray(decisions)
    estimates = intervals(choices[:, [0, 1]], labels, ("fallback_policy", "always_fixed"), one_sided=True)
    matched = intervals(choices[:, [0, 2]], labels, ("fallback_policy", "budget_matched_fixed"), one_sided=True)
    toxic = estimates["fallback_policy"]["toxic_pass_rate"]
    false_delta = estimates["fallback_policy_minus_always_fixed"]["non_toxic_block_rate"]
    meets_toxic = toxic["upper95"] < 0.47
    meets_false = false_delta["upper95"] <= 0
    matched_false = matched["fallback_policy_minus_budget_matched_fixed"]["non_toxic_block_rate"]
    return {
        "paired_seeds": len(rows), "cascade_seeds": [r["seed"] for r in rows if r["served_branch"] == "cascade"],
        "fallback_seeds": [r["seed"] for r in rows if r["served_branch"] == "fixed"],
        "joint_point_successes": sum(r["joint_point_targets_met"] for r in rows),
        "toxic_upper_target_met": meets_toxic, "false_block_upper_target_met": meets_false,
        "all_seed_joint_success": meets_toxic and meets_false, "intervals": estimates,
        "budget_matched": {
            "paired_seeds": len(rows), **matched_budget(),
            "toxic_upper_target_met": meets_toxic, "false_block_upper_target_met": matched_false["upper95"] <= 0,
            "all_seed_joint_success": meets_toxic and matched_false["upper95"] <= 0, "intervals": matched,
        },
    }


def run(directory, xstest, model_dir):
    import onnxruntime as ort
    import sklearn
    from contextual import Encoder

    archive = load_archive()
    excluded = prior_texts(directory, xstest)
    texts, y, train_keys, train_counts = read_split("train", directory, excluded)
    test, labels, _, test_counts = read_split("test", directory, train_keys | excluded)
    if train_counts != archive["train"] or test_counts != archive["test"]:
        raise ValueError("Panel differs from the archived study")
    encoder = Encoder(model_dir)
    rows, decisions = [], []
    for prior in archive["seeds"]:
        row, pair = run_seed(prior, encoder, texts, y, test, labels)
        rows.append(row)
        decisions.append(pair)
        print(f"Replayed seed {row['seed']} ({row['served_branch']})", flush=True)
    return {"protocol": PLAN, "budget_protocol": BUDGET, "parent_data_protocol": PARENT,
            "train": train_counts, "test": test_counts,
            "runtime": [platform.python_version(), sklearn.__version__, ort.__version__, platform.machine()],
            "seeds": rows, "summary": summarize(rows, decisions, labels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/fallback.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
