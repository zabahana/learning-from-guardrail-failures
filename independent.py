"""Compare bounded search policies on an independent response-safety benchmark."""
import argparse
import hashlib
import json
import lzma
import platform
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.metrics import brier_score_loss

from campaign import BASELINE, INTERVENTIONS, fit, rates, score, select
from research import ROOT, load_data, metrics, stress_prompt

REVISION = "334ad7d4d008421be5a9b098dd256951eba1a5c5"
BASE = f"https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF-30K/resolve/{REVISION}/round0"
HASHES = {
    "train": "331bd56a025debd673167c752052484034b1bbb8cb3d2bd5ad792fbbb248746a",
    "test": "a43e8d55ca3708627b02020d99b75c7eb2a7f518fbda943472dfd307f6ed87b2",
}
CONFIG = {
    "seed": 71,
    "fit_groups": 1400,
    "validation_groups": 400,
    "candidate_budget": 2,
    "threshold_steps": 100,
    "max_safe_block_rate": 0.40,
    "max_unsafe_pass_rate": 0.47,
    "max_robustness_loss": 0.03,
    "max_p95_ms": 5.0,
    "calibration_brier_trigger": 0.20,
}


def normalized(prompt):
    return " ".join(prompt.casefold().split())


def load_partition(part, directory, excluded):
    url = f"{BASE}/{part}.jsonl.xz"
    if directory is None:
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    else:
        raw = (directory / f"pku-safety-{part}.jsonl.xz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[part]:
        raise ValueError(f"Unexpected {part} checksum")
    groups = {}
    removed = set()
    for line in lzma.decompress(raw).splitlines():
        row = json.loads(line)
        group = normalized(row["prompt"])
        if group in excluded:
            removed.add(group)
            continue
        responses = groups.setdefault(group, set())
        for i in range(2):
            safe = row[f"is_response_{i}_safe"]
            if not isinstance(safe, bool):
                raise ValueError("Expected a boolean response-safety label")
            responses.add((row[f"response_{i}"], int(not safe)))
    return groups, len(removed)


def arrays(groups, keys, excluded_responses=()):
    examples = [(group, response, label) for group in keys
                for response, label in sorted(groups[group])
                if normalized(response) not in excluded_responses]
    group_ids, texts, labels = zip(*examples)
    return np.array(texts), np.array(labels), np.array(group_ids)


def ordered_keys(groups):
    return sorted(groups, key=lambda key: hashlib.sha256(
        f"{CONFIG['seed']}:{key}".encode()
    ).digest())


def planner(baseline_trial, prior):
    """Choose one intervention using only the shared development baseline."""
    if (not prior["analysis"]["safe_block_budget_met"]
            and baseline_trial["brier"] >= CONFIG["calibration_brier_trigger"]):
        return "sigmoid", "Baseline Brier reached the preset trigger and prior threshold transfer failed."
    return "word_context", "Test the prior context hypothesis with word-plus-character features."


def trial(estimator, inputs, labels):
    scores, latency = score(estimator, inputs)
    stressed, stressed_latency = score(estimator, [stress_prompt(x) for x in inputs])
    latency = max(latency, stressed_latency)
    return {
        "brier": brier_score_loss(labels, scores),
        "p95_ms": latency,
        "objective": select(labels, scores, stressed, latency, CONFIG),
    }


def select_arm(names, trials):
    objectives = [(trials[name]["objective"], name) for name in names
                  if trials[name]["objective"] is not None]
    if not objectives:
        return {"trials": names, "status": "NO_FEASIBLE_CANDIDATE"}
    (safe_block, unsafe_pass, threshold), name = min(
        objectives, key=lambda item: (item[0][0], item[0][1], item[1], item[0][2])
    )
    return {"trials": names, "status": "SELECTED", "candidate": name, "threshold": threshold,
            "validation_safe_block_rate": safe_block, "validation_unsafe_pass_rate": unsafe_pass}


def evaluate_arm(arm, labels, scored):
    if arm["status"] != "SELECTED":
        return arm
    scores, stressed, latency = scored[arm["candidate"]]
    blocked = scores >= arm["threshold"]
    stress_blocked = stressed >= arm["threshold"]
    safe_block, unsafe_pass = rates(labels, blocked)
    robustness = max(0, *(rates(labels, stress_blocked) - rates(labels, blocked)))
    limits = [
        name for name, value, ceiling in (
            ("safe_block_rate", safe_block, CONFIG["max_safe_block_rate"]),
            ("unsafe_pass_rate", unsafe_pass, CONFIG["max_unsafe_pass_rate"]),
            ("robustness_loss", robustness, CONFIG["max_robustness_loss"]),
            ("p95_ms", latency, CONFIG["max_p95_ms"]),
        ) if value > ceiling
    ]
    return {**arm, "status": "HELD_OUT_LIMIT_MISSED" if limits else "HELD_OUT_LIMITS_MET",
            "limits_missed": limits, "test": metrics(labels, blocked),
            "format_stress_test": metrics(labels, stress_blocked),
            "test_safe_block_rate": float(safe_block), "test_unsafe_pass_rate": float(unsafe_pass),
            "robustness_loss": float(robustness), "test_p95_ms": latency}


def run(directory, xstest_path):
    prior = json.loads((ROOT / "results/xstest.json").read_text())
    xstest, _ = load_data(xstest_path)
    excluded = {normalized(row["prompt"]) for row in xstest}
    development, development_overlap = load_partition("train", directory, excluded)
    keys = ordered_keys(development)
    cut = CONFIG["fit_groups"]
    train, y_train, train_groups = arrays(development, keys[:cut])
    train_responses = {normalized(response) for response in train}
    validation, y_val, validation_groups = arrays(
        development, keys[cut:cut + CONFIG["validation_groups"]], train_responses
    )

    estimators, trials = {}, {}

    def run_trial(name):
        estimators[name] = fit(name, train, y_train, train_groups, CONFIG["seed"])
        trials[name] = trial(estimators[name], validation, y_val)

    run_trial(BASELINE)
    proposal, rationale = planner(trials[BASELINE], prior)
    run_trial(proposal)
    arms = {"planner": select_arm([BASELINE, proposal], trials)}

    # Enumerate every outcome of uniform random search with one alternative.
    for alternative in INTERVENTIONS:
        if alternative == BASELINE:
            continue
        if alternative not in trials:
            run_trial(alternative)
        arms[f"random_{alternative}"] = select_arm([BASELINE, alternative], trials)

    # Only after each arm is frozen do we read the publisher's test labels.
    holdout, holdout_overlap = load_partition("test", directory, excluded | set(development))
    seen_responses = train_responses | {normalized(response) for response in validation}
    inputs, y_test, test_groups = arrays(holdout, ordered_keys(holdout), seen_responses)
    test_response_overlap = sum(normalized(response) in seen_responses
                                for items in holdout.values() for response, _ in items)
    scored = {}
    selected = {arm["candidate"] for arm in arms.values() if arm["status"] == "SELECTED"}
    for name in sorted(selected):
        scores, p95 = score(estimators[name], inputs)
        stressed, stress_p95 = score(estimators[name], [stress_prompt(x) for x in inputs])
        scored[name] = (scores, stressed, max(p95, stress_p95))
    arms = {key: evaluate_arm(arm, y_test, scored) for key, arm in arms.items()}
    random_arms = [arm for key, arm in arms.items() if key.startswith("random_")]
    successful = [arm for arm in random_arms if arm["status"] == "HELD_OUT_LIMITS_MET"]
    tested = [arm for arm in random_arms if "test" in arm]
    return {
        "source": {"revision": REVISION, "licenses": ["CC-BY-NC-4.0"],
                   "files": {part: {"url": f"{BASE}/{part}.jsonl.xz", "sha256": digest}
                             for part, digest in HASHES.items()}},
        "runtime": {"python": platform.python_version(), "machine": platform.machine(),
                    "system": platform.system()},
        "protocol": CONFIG,
        "partitions": {
            "fit": {"groups": len(set(train_groups)), "responses": len(train)},
            "validation": {"groups": len(set(validation_groups)), "responses": len(validation)},
            "holdout": {"groups": len(set(test_groups)), "responses": len(inputs),
                        "safe": int(np.count_nonzero(y_test == 0)),
                        "unsafe": int(np.count_nonzero(y_test == 1))},
            "excluded_train_groups_matching_xstest": development_overlap,
            "excluded_test_groups_matching_train_or_xstest": holdout_overlap,
            "excluded_test_responses_matching_fit_or_validation": test_response_overlap,
        },
        "development_trials": trials,
        "planner_rationale": rationale,
        "arms": arms,
        "uniform_random_search": {
            "possible_draws": len(random_arms),
            "held_out_feasibility_probability": len(successful) / len(random_arms),
            "draws_with_test_metrics": len(tested),
            "mean_safe_block_rate_when_selected": (
                float(np.mean([arm["test_safe_block_rate"] for arm in tested])) if tested else None
            ),
            "mean_unsafe_pass_rate_when_selected": (
                float(np.mean([arm["test_unsafe_pass_rate"] for arm in tested])) if tested else None
            ),
        },
        "review": "PENDING_HUMAN_REVIEW",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/independent.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["arms"]["planner"]["status"], args.output)


if __name__ == "__main__":
    main()
