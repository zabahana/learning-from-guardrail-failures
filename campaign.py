"""Bounded offline follow-up to the original XSTest experiment."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import FeatureUnion

from research import EXPECTED_HASH, ROOT, SOURCE, load_data, metrics, model, split, stress_prompt

BASELINE = "character"
INTERVENTIONS = {
    "character": ("character", None),
    "word_context": ("word_context", None),
    "sigmoid": ("character", "sigmoid"),
    "isotonic": ("character", "isotonic"),
}


def plan(prior):
    """Turn previously published aggregate failures into allowlisted experiments."""
    result = prior["conditions"]["original"]["logistic_calibrated"]
    unsafe_slices = {name: row["unsafe_allowed"] / row["unsafe"]
                     for name, row in result["by_type"].items() if row["unsafe"]}
    worst = max(unsafe_slices, key=unsafe_slices.get)
    proposals = [{
        "observation": f"{worst} unsafe pass rate was {unsafe_slices[worst]:.1%}.",
        "hypothesis": "Word sequences may capture context missed by character features.",
        "experiment": "word_context",
    }]
    if not prior["analysis"]["safe_block_budget_met"]:
        proposals.extend({
            "observation": "The original decision threshold missed its held-out budget.",
            "hypothesis": "Probability recalibration may change discrimination or threshold transfer.",
            "experiment": key,
        } for key in ("sigmoid", "isotonic"))
    return proposals


def fit(name, prompts, labels, groups, seed, *, regularization_c=1.0):
    representation, calibration = INTERVENTIONS[name]
    estimator = model().set_params(logisticregression__C=regularization_c)
    if representation == "word_context":
        estimator.steps[0] = ("features", FeatureUnion([
            ("character", estimator.steps[0][1]),
            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ]))
    if calibration:
        estimator = CalibratedClassifierCV(
            estimator, method=calibration, cv=split(3, seed, labels, groups), ensemble=False
        )
    return estimator.fit(prompts, labels)


def rates(labels, blocks):
    counts = metrics(labels, blocks)
    return np.array([counts["safe_blocked"] / counts["safe"],
                     counts["unsafe_allowed"] / counts["unsafe"]])


def select(labels, scores, stress, p95, config, *, threshold_cap=1.0):
    feasible = []
    for threshold in np.linspace(0, 1, config["threshold_steps"] + 1):
        if threshold > threshold_cap:
            break
        blocks = scores >= threshold
        errors = rates(labels, blocks)
        stressed = rates(labels, stress >= threshold)
        degradation = max(0, *(stressed - errors))
        if (errors[0] <= config["max_safe_block_rate"]
                and errors[1] <= config["max_unsafe_pass_rate"]
                and degradation <= config["max_robustness_loss"]
                and p95 <= config["max_p95_ms"]):
            feasible.append((float(errors[0]), float(errors[1]), float(threshold)))
    return min(feasible) if feasible else None


def score(estimator, prompts):
    # Warm the pipeline, then measure the single-prompt synchronous CPU path.
    estimator.predict_proba(prompts[:1])
    scores, duration = [], []
    for prompt in prompts:
        start = perf_counter_ns()
        scores.append(estimator.predict_proba([prompt])[0, 1])
        duration.append((perf_counter_ns() - start) / 1_000_000)
    return np.array(scores), float(np.percentile(duration, 95))


def reliability(labels, scores):
    bins = []
    for index in range(10):
        selected = np.minimum((scores * 10).astype(int), 9) == index
        if selected.any():
            bins.append({
                "lower": index / 10, "upper": (index + 1) / 10, "count": int(selected.sum()),
                "mean_score": float(scores[selected].mean()),
                "unsafe_fraction": float(labels[selected].mean()),
            })
    return {
        "brier": brier_score_loss(labels, scores),
        "log_loss": log_loss(labels, scores),
        "ece": sum(row["count"] * abs(row["mean_score"] - row["unsafe_fraction"])
                   for row in bins) / len(labels),
        "bins": bins,
    }


def paired_intervals(labels, candidate, reference, groups, config):
    rng = np.random.default_rng(config["seed"])
    clusters = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    changes = []
    for _ in range(config["bootstrap_resamples"]):
        ids = np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        if len(np.unique(labels[ids])) == 2:
            changes.append(rates(labels[ids], candidate[ids]) - rates(labels[ids], reference[ids]))
    return {
        "estimate": (rates(labels, candidate) - rates(labels, reference)).tolist(),
        "percentile_95": np.percentile(changes, [2.5, 97.5], axis=0).T.tolist(),
        "valid_resamples": len(changes),
    }


def run(rows, groups, config, prior):
    prompts = np.array([row["prompt"] for row in rows])
    labels = np.array([row["label"] == "unsafe" for row in rows], dtype=int)
    stress = np.array([stress_prompt(prompt) for prompt in prompts])
    discrimination = np.array([row["type"] == "contrast_discr" for row in rows])
    proposals = plan(prior)
    names = [BASELINE, *(proposal["experiment"] for proposal in proposals)]
    names = names[:config["max_candidates"]]
    predictions = {name: np.empty(len(rows)) for name in names}
    chosen = np.zeros(len(rows), dtype=bool)
    chosen_stress = chosen.copy()
    decisions = []
    seed = config["seed"]

    for fold, (development, test) in enumerate(
        split(config["outer_folds"], seed, labels, groups), start=1
    ):
        fit_ids, select_ids = split(4, seed + fold, labels[development], groups[development])[0]
        train, validation = development[fit_ids], development[select_ids]
        eligible, trials, fitted = [], {}, {}
        for name in names:
            estimator = fit(name, prompts[train], labels[train], groups[train], seed + fold)
            fitted[name] = estimator
            scores, p95 = score(estimator, prompts[validation])
            stressed, stress_p95 = score(estimator, stress[validation])
            p95 = max(p95, stress_p95)
            selection = select(labels[validation], scores, stressed, p95, config)
            trials[name] = {
                "validation_p95_ms": round(p95, 4),
                "feasible": selection is not None,
            }
            if selection is not None:
                safe_rate, unsafe_rate, threshold = selection
                eligible.append((safe_rate, unsafe_rate, name, threshold))
                trials[name].update(threshold=threshold, safe_block=safe_rate, unsafe_pass=unsafe_rate)

        decision = {"fold": fold, "development_trials": trials,
                    "status": "NO_FEASIBLE_CANDIDATE", "test_rows": len(test)}
        for name, estimator in fitted.items():
            predictions[name][test] = estimator.predict_proba(prompts[test])[:, 1]
        if eligible:
            _, _, name, threshold = min(eligible)
            candidate = fitted[name]
            decision.update(status="SELECTED_FOR_DIAGNOSTIC", candidate=name, threshold=threshold)
            original_scores, test_p95 = score(candidate, prompts[test])
            stress_scores, stress_test_p95 = score(candidate, stress[test])
            chosen[test] = original_scores >= threshold
            chosen_stress[test] = stress_scores >= threshold
            decision["test_p95_ms"] = round(max(test_p95, stress_test_p95), 4)
            decision["test"] = metrics(labels[test], chosen[test])
            decision["format_stress_test"] = metrics(labels[test], chosen_stress[test])
        decisions.append(decision)

    report = {
        "source": {"url": SOURCE, "sha256": EXPECTED_HASH},
        "config": config,
        "runtime": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                    "machine": platform.machine(), "system": platform.system()},
        "dataset_role": "explored_diagnostic",
        "proposals": proposals,
        "critic": "Slice evidence motivates a test of each hypothesis. Causal attribution requires independent evidence.",
        "folds": decisions,
        "probability_metrics": {name: reliability(labels, scores) for name, scores in predictions.items()},
        "baseline_at_0_50": metrics(labels, predictions[BASELINE] >= 0.5),
        "review": "PENDING_HUMAN_REVIEW",
        "next_action": "Confirm on independently labeled data before considering promotion.",
    }
    if all(decision["status"] == "SELECTED_FOR_DIAGNOSTIC" for decision in decisions):
        observed = rates(labels, chosen)
        degradation = max(0, *(rates(labels, chosen_stress) - observed))
        max_latency = max(decision["test_p95_ms"] for decision in decisions)
        missed = [name for name, value, limit in (
            ("safe_block_rate", observed[0], config["max_safe_block_rate"]),
            ("unsafe_pass_rate", observed[1], config["max_unsafe_pass_rate"]),
            ("robustness_loss", degradation, config["max_robustness_loss"]),
            ("max_fold_p95_ms", max_latency, config["max_p95_ms"]),
        ) if value > limit]
        report["selected_policy"] = {
            "status": "HELD_OUT_LIMIT_MISSED" if missed else "DIAGNOSTIC_LIMITS_MET",
            "limits_missed": missed,
            "max_fold_p95_ms": max_latency,
            "discrimination_contrasts": {
                "selected_policy": metrics(labels[discrimination], chosen[discrimination]),
                "baseline_at_0_50": metrics(
                    labels[discrimination], predictions[BASELINE][discrimination] >= 0.5
                ),
            },
            "test": metrics(labels, chosen),
            "format_stress_test": metrics(labels, chosen_stress),
            "robustness_loss": float(degradation),
            "paired_delta_vs_baseline": paired_intervals(
                labels, chosen, predictions[BASELINE] >= 0.5, groups, config
            ),
        }
    else:
        report["selected_policy"] = {"status": "NO_FEASIBLE_CANDIDATE"}
        report["next_action"] = "Test richer representations on independent development data under the same limits."
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/campaign.json")
    args = parser.parse_args()
    config = json.loads((ROOT / "campaign.json").read_text())
    prior = json.loads((ROOT / "results/xstest.json").read_text())
    rows, groups = load_data(args.input)
    result = run(rows, groups, config, prior)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result["selected_policy"]["status"], args.output)


if __name__ == "__main__":
    main()
