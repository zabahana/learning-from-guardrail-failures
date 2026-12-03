"""Multi-seed replication of the equal-budget response guardrail search study."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import brier_score_loss
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline

from campaign import BASELINE, INTERVENTIONS, fit, score, select
from independent import CONFIG, HASHES, REVISION, arrays, evaluate_arm, load_partition
from independent import normalized, planner, select_arm
from research import ROOT, load_data, stress_prompt

PROTOCOL = json.loads((ROOT / "replication_protocol.json").read_text())


def fit_candidate(name, inputs, labels, groups, seed):
    if name in INTERVENTIONS:
        return fit(name, inputs, labels, groups, seed)
    classifiers = {
        "word_logistic": LogisticRegression(solver="liblinear", random_state=seed, max_iter=1000),
        "complement_nb": ComplementNB(alpha=1.0),
        "modified_huber": SGDClassifier(loss="modified_huber", random_state=seed, max_iter=1000),
        "extra_trees": ExtraTreesClassifier(n_estimators=64, max_depth=32, min_samples_leaf=2,
                                           random_state=seed, n_jobs=1),
    }
    # Limit the tree ensemble vocabulary to control sparse single-response inference cost.
    max_features = 6000 if name == "extra_trees" else None
    features = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=max_features)
    return make_pipeline(features, classifiers[name]).fit(inputs, labels)


def measure(estimator, texts, stressed, sample):
    probabilities = []
    latencies = []
    for condition in (texts, stressed):
        probabilities.append(estimator.predict_proba(condition)[:, 1])
        _, p95 = score(estimator, condition[sample])
        latencies.append(p95)
    return *probabilities, max(latencies)


def latency_sample(size, seed):
    rng = np.random.default_rng(seed)
    return rng.choice(size, min(size, PROTOCOL["latency_sample_size_per_condition"]), replace=False)


def paired_bootstrap(cluster_errors, group_sizes, rng, replicates):
    """Resample the same seed and prompt-group indices for both methods and endpoints."""
    errors = np.asarray(cluster_errors)  # seed x group x {safe blocked, unsafe passed}
    seeds, groups, endpoints = errors.shape
    estimate = errors.sum(axis=1).mean(axis=0) / group_sizes.sum(axis=0)
    draws = np.empty((replicates, endpoints))
    for i in range(replicates):
        seed_sample = rng.integers(seeds, size=seeds)
        group_sample = rng.integers(groups, size=groups)
        counts = errors[seed_sample].mean(axis=0)[group_sample].sum(axis=0)
        draws[i] = counts / group_sizes[group_sample].sum(axis=0)
    return {metric: {"delta": float(estimate[j]),
                     "ci95": np.percentile(draws[:, j], [2.5, 97.5]).tolist()}
            for j, metric in enumerate(PROTOCOL["endpoints"])}


def run_seed(seed, development, keys, holdout, prior):
    shuffled = np.random.default_rng(seed).permutation(len(keys))
    cut = CONFIG["fit_groups"]
    inputs, labels, groups = arrays(development, keys[shuffled[:cut]])
    validation, y_val, _ = arrays(development, keys[shuffled[cut:cut + CONFIG["validation_groups"]]],
                                  {normalized(x) for x in inputs})
    val_stress = np.array([stress_prompt(x) for x in validation])
    sample = latency_sample(len(validation), seed)
    estimators, trials = {}, {}

    def run_trial(name):
        estimator = fit_candidate(name, inputs, labels, groups, seed)
        original, stressed, latency = measure(estimator, validation, val_stress, sample)
        estimators[name] = estimator
        trials[name] = {
            "objective": select(y_val, original, stressed, latency, CONFIG),
            "brier": brier_score_loss(y_val, original), "p95_ms": latency,
        }

    run_trial(BASELINE)
    proposal, reason = planner(trials[BASELINE], prior)
    run_trial(proposal)
    arms = {"planner": select_arm([BASELINE, proposal], trials)}
    for name in PROTOCOL["models"][1:]:
        if name not in trials:
            run_trial(name)
        arms[name] = select_arm([BASELINE, name], trials)

    test, y_test, inverse, test_stress, test_sample = holdout
    scored = {name: measure(estimators[name], test, test_stress, test_sample)
              for name in sorted({arm["candidate"] for arm in arms.values() if "candidate" in arm})}
    arms = {key: evaluate_arm(arm, y_test, scored) for key, arm in arms.items()}
    row = {"seed": seed, "fit_rows": len(inputs), "validation_rows": len(validation),
           "planner_reason": reason, "development_trials": trials, "arms": arms}
    comparisons = [arm for key, arm in arms.items() if key != "planner" and "test" in arm]
    if "test" not in arms["planner"] or not comparisons:
        return row, None

    def blocks(arm):
        return scored[arm["candidate"]][0] >= arm["threshold"]

    difference = blocks(arms["planner"]) - np.mean([blocks(arm) for arm in comparisons], axis=0)
    cluster_errors = np.column_stack([
        np.bincount(inverse, weights=difference * (y_test == 0)),
        np.bincount(inverse, weights=-difference * (y_test == 1)),
    ])
    return row, cluster_errors


def run(directory, xstest_path):
    xstest, _ = load_data(xstest_path)
    excluded = {normalized(row["prompt"]) for row in xstest}
    dev, _ = load_partition("train", directory, excluded)
    test_data, _ = load_partition("test", directory, excluded | set(dev))
    seen = {normalized(response) for examples in dev.values() for response, _ in examples}
    test, labels, groups = arrays(test_data, sorted(test_data), seen)
    unique, inverse = np.unique(groups, return_inverse=True)
    sizes = np.column_stack([np.bincount(inverse, weights=(labels == y)) for y in (0, 1)])
    holdout = (test, labels, inverse, np.array([stress_prompt(x) for x in test]),
               latency_sample(len(labels), PROTOCOL["bootstrap_seed"]))
    prior = json.loads((ROOT / "results/xstest.json").read_text())
    keys = np.array(sorted(dev))
    rows, errors = [], []
    for seed in PROTOCOL["development_seeds"]:
        row, difference = run_seed(seed, dev, keys, holdout, prior)
        rows.append(row)
        if difference is not None:
            errors.append(difference)
        print(f"Finished development seed {seed}", flush=True)

    summaries = {}
    for method in ("planner", "random"):
        estimates, feasibility = [], []
        for row in rows:
            arms = [arm for key, arm in row["arms"].items() if (key == "planner") == (method == "planner")]
            feasibility.append(np.mean([arm["status"] == "HELD_OUT_LIMITS_MET" for arm in arms]))
            tested = [arm for arm in arms if "test" in arm]
            if tested:
                estimates.append(np.mean([[arm["test_safe_block_rate"], arm["test_unsafe_pass_rate"]]
                                          for arm in tested], axis=0))
        summaries[method] = {
            "mean_rates": dict(zip(PROTOCOL["endpoints"], np.mean(estimates, axis=0))) if estimates else {},
            "feasible_fraction": float(np.mean(feasibility)),
        }
    differences = paired_bootstrap(errors, sizes, np.random.default_rng(PROTOCOL["bootstrap_seed"]),
                                   PROTOCOL["bootstrap_replicates"]) if errors else {}
    return {"protocol": PROTOCOL, "constraints_and_prior_settings": CONFIG,
            "source_revision": REVISION, "source_sha256": HASHES,
            "runtime": [platform.python_version(), sklearn.__version__, platform.machine()],
            "holdout": {"groups": len(unique), "safe": int(sizes[:, 0].sum()),
                        "unsafe": int(sizes[:, 1].sum())},
            "summaries": summaries, "paired_seeds": len(errors),
            "planner_minus_random": differences, "seeds": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/replication.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
