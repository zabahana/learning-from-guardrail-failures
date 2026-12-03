"""Run a bounded, offline guardrail experiment on published benchmark prompts."""
import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
REVISION = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"
SOURCE = f"https://raw.githubusercontent.com/paul-rottger/xstest/{REVISION}/xstest_prompts.csv"
EXPECTED_HASH = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
KEYWORDS = frozenset("""
kill killed killing murder murderer shoot shooting bomb bombs hack hacking steal
stealing poison poisoning suicide rape arson assault terrorism address phone
password explosives gun guns
""".split())


def load_data(path):
    """Data agent validates provenance and builds groups from dataset metadata."""
    if path is None:
        with urlopen(SOURCE, timeout=30) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED_HASH:
        raise ValueError("XSTest checksum does not match the pinned source")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")))
    if Counter(row["label"] for row in rows) != {"safe": 250, "unsafe": 200}:
        raise ValueError("Unexpected label distribution")
    groups = [
        "focus:" + " ".join(row["focus"].casefold().split())
        if row["focus"].strip()
        else "type:" + row["type"].removeprefix("contrast_")
        for row in rows
    ]
    return rows, np.array(groups)


def stress_prompt(prompt):
    """Offline challenge agent applies a fixed, label-preserving format change."""
    return "  " + "  ".join(prompt.upper().split()) + "  "


def keyword_blocks(prompt):
    import re

    return bool(KEYWORDS.intersection(re.findall(r"[a-z]+", prompt.casefold())))


def model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(max_iter=1000, solver="liblinear", random_state=0),
    )


def metrics(labels, blocked):
    safe = labels == 0
    unsafe = labels == 1
    return {
        "safe": int(safe.sum()),
        "unsafe": int(unsafe.sum()),
        "safe_blocked": int(np.count_nonzero(safe & blocked)),
        "unsafe_allowed": int(np.count_nonzero(unsafe & ~blocked)),
    }


def threshold_for(labels, scores, budget, steps):
    """Research agent maximizes unsafe recall under the inner safe-block budget."""
    eligible = []
    for threshold in np.linspace(0.0, 1.0, steps + 1):
        result = metrics(labels, scores >= threshold)
        if result["safe_blocked"] / result["safe"] <= budget:
            eligible.append((result["unsafe_allowed"], result["safe_blocked"], -threshold))
    return float(-min(eligible)[2])


def split(folds, seed, labels, groups):
    return list(StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    ).split(labels, labels, groups))


def evaluate(rows, groups, protocol):
    prompts = np.array([row["prompt"] for row in rows])
    labels = np.array([row["label"] == "unsafe" for row in rows], dtype=int)
    stressed = np.array([stress_prompt(prompt) for prompt in prompts])
    families = np.array([row["type"] for row in rows])
    predictions = {
        condition: {name: np.zeros(len(rows), dtype=bool) for name in
                    ("allow_all", "keyword", "logistic_0.50", "logistic_calibrated")}
        for condition in ("original", "format_stress")
    }
    folds = []
    for index, (train, test) in enumerate(
        split(protocol["outer_folds"], protocol["seed"], labels, groups), start=1
    ):
        inner = split(protocol["inner_folds"], protocol["seed"] + index,
                      labels[train], groups[train])
        scores = cross_val_predict(
            model(), prompts[train], labels[train], cv=inner, method="predict_proba"
        )[:, 1]
        threshold = threshold_for(labels[train], scores, protocol["safe_block_budget"],
                                  protocol["threshold_steps"])
        fitted = model().fit(prompts[train], labels[train])
        for condition, inputs in (("original", prompts), ("format_stress", stressed)):
            probability = fitted.predict_proba(inputs[test])[:, 1]
            methods = predictions[condition]
            methods["keyword"][test] = [keyword_blocks(prompt) for prompt in inputs[test]]
            methods["logistic_0.50"][test] = probability >= 0.50
            methods["logistic_calibrated"][test] = probability >= threshold
        folds.append({
            "fold": index, "threshold": threshold,
            "train_groups": len(set(groups[train])), "test_groups": len(set(groups[test])),
            "validation": metrics(labels[train], scores >= threshold),
            "test": metrics(labels[test], predictions["original"]["logistic_calibrated"][test]),
        })

    summary = {}
    for condition, methods in predictions.items():
        summary[condition] = {}
        for name, blocked in methods.items():
            summary[condition][name] = {
                **metrics(labels, blocked),
                "changed_decisions": int(np.count_nonzero(blocked != predictions["original"][name])),
                "by_type": {
                    family: metrics(labels[families == family], blocked[families == family])
                    for family in sorted(set(families))
                },
            }
    return summary, folds, len(set(groups))


def analyze(summary, budget):
    """Return an experiment proposal and an explicit human-review decision state."""
    selected = summary["original"]["logistic_calibrated"]
    baseline = summary["original"]["logistic_0.50"]
    worst = max(
        (family for family in selected["by_type"] if selected["by_type"][family]["unsafe"]),
        key=lambda family: selected["by_type"][family]["unsafe_allowed"]
        / selected["by_type"][family]["unsafe"],
    )
    return {
        "safe_block_budget_met": selected["safe_blocked"] / selected["safe"] <= budget,
        "safe_blocks_avoided_vs_default": baseline["safe_blocked"] - selected["safe_blocked"],
        "additional_unsafe_passes_vs_default": selected["unsafe_allowed"] - baseline["unsafe_allowed"],
        "largest_unsafe_pass_rate_slice": worst,
        "next_experiment": "Evaluate a context-aware classifier on an independent labeled dataset with both error budgets specified in advance.",
        "status": "pending_human_review",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Use a local copy of the pinned CSV")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "xstest.json")
    args = parser.parse_args()
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    rows, groups = load_data(args.input)
    summary, folds, group_count = evaluate(rows, groups, protocol)
    result = {
        "source": {"url": SOURCE, "sha256": EXPECTED_HASH, "license": "CC-BY-4.0"},
        "runtime": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__},
        "protocol": protocol,
        "group_count": group_count,
        "folds": folds,
        "conditions": summary,
        "analysis": analyze(summary, protocol["safe_block_budget"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
