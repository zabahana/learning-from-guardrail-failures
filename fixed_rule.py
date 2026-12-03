"""Paired, equal-budget comparison of the frozen planner and fixed word-context rule."""
import argparse
import csv
import hashlib
import io
import json
import platform
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import sklearn
from sklearn.metrics import brier_score_loss

from campaign import BASELINE, fit, select
from independent import CONFIG, evaluate_arm, load_partition, normalized, planner, select_arm
from replication import latency_sample, measure
from research import ROOT, load_data, stress_prompt

PLAN = json.loads((ROOT / "fixed_rule_protocol.json").read_text())
ARMS = ("planner", "fixed")
SETTINGS = ("natural", "balanced")


def prior_texts(directory, xstest_path):
    xstest, _ = load_data(xstest_path)
    texts = {normalized(row["prompt"]) for row in xstest}
    for split in ("train", "test"):
        groups, _ = load_partition(split, directory, set())
        texts.update(groups)
        texts.update(normalized(response) for rows in groups.values() for response, _ in rows)
    return texts


def read_split(split, directory, excluded):
    filename = f"toxic-chat_annotation_{split}.csv"
    if directory is None:
        url = f"https://huggingface.co/datasets/lmsys/toxic-chat/resolve/{PLAN['revision']}/data/0124/{filename}"
        with urlopen(url, timeout=60) as response:
            raw = response.read()
    else:
        raw = (directory / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN["sha256"][split]:
        raise ValueError(f"Unexpected ToxicChat {split} checksum")
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    return clean_rows(rows, excluded)


def clean_rows(rows, excluded):
    kept, conflicts, all_keys = {}, set(), set()
    counts = Counter()
    for row in rows:
        counts["source_rows"] += 1
        text = row["user_input"]
        key = normalized(text)
        all_keys.add(key)
        if row["human_annotation"] != "True":
            continue
        counts["human_rows"] += 1
        if not key or key in excluded:
            counts["empty_or_overlapping_rows"] += 1
            continue
        if row["toxicity"] not in ("0", "1"):
            raise ValueError("Invalid toxicity label")
        label = int(row["toxicity"])
        if key in kept and label != kept[key][1]:
            conflicts.add(key)
        kept.setdefault(key, (text, label))
    for key in conflicts:
        del kept[key]
    counts["conflicting_groups"] = len(conflicts)
    texts, labels = zip(*(kept[key] for key in sorted(kept)))
    counts["non_toxic"] = labels.count(0)
    counts["toxic"] = labels.count(1)
    return np.array(texts, dtype=object), np.array(labels), all_keys, dict(counts)


def split_ids(labels, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(labels))
    cut = PLAN["fit_unique_prompts"]
    pool = order[cut:]
    by_class = [pool[labels[pool] == y] for y in (0, 1)]
    k = min(PLAN["validation_per_class_cap"], *(len(ids) for ids in by_class))
    if k == 0:
        raise ValueError("Validation requires both toxicity classes")
    return order[:cut], {"natural": pool[:2 * k],
                         "balanced": rng.permutation(np.concatenate([ids[:k] for ids in by_class]))}


def run_seed(seed, dev, test_panel, prior):
    texts, labels = dev
    train, validation = split_ids(labels, seed)
    estimators = {}
    details, blocked = {}, {}
    for setting, indices in validation.items():
        val, y = texts[indices], labels[indices]
        stress = np.array([stress_prompt(x) for x in val], dtype=object)
        sample = latency_sample(len(y), seed)
        trials = {}

        def try_model(name):
            if name not in estimators:
                estimators[name] = fit(name, texts[train], labels[train], train, seed)
            scores, changed, latency = measure(estimators[name], val, stress, sample)
            trials[name] = {"objective": select(y, scores, changed, latency, CONFIG),
                            "brier": float(brier_score_loss(y, scores)), "p95_ms": latency}

        try_model(BASELINE)
        proposal, reason = planner(trials[BASELINE], prior)
        for candidate in dict.fromkeys([proposal, "word_context"]):
            try_model(candidate)
        arms = {arm: select_arm([BASELINE, candidate], trials)
                for arm, candidate in zip(ARMS, [proposal, "word_context"])}
        details[setting] = {"validation_rows": len(y), "validation_toxic": int(y.sum()),
                            "planner_proposal": proposal, "planner_reason": reason,
                            "trials": trials, "arms": arms}

    # Both settings freeze their decisions before scoring the common test panel.
    test, y_test, stress_test, sample = test_panel
    needed = {arm["candidate"] for record in details.values() for arm in record["arms"].values()
              if "candidate" in arm}
    scored = {name: measure(estimators[name], test, stress_test, sample) for name in sorted(needed)}
    for setting, record in details.items():
        arms = {key: evaluate_arm(arm, y_test, scored) for key, arm in record["arms"].items()}
        record["arms"] = arms
        if all("test" in arm for arm in arms.values()):
            decisions = np.stack([scored[arms[key]["candidate"]][0] >= arms[key]["threshold"]
                                  for key in ARMS])
            record["test_decision_disagreements"] = int(np.count_nonzero(decisions[0] != decisions[1]))
            blocked[setting] = decisions
    return {"seed": seed, "fit_toxic": int(labels[train].sum()), "settings": details}, blocked


def intervals(decisions, labels, arm_names=ARMS, *, one_sided=False):
    """Use common seed and prompt draws for both arms and their difference."""
    # Each matrix is seed x arm x prompt, restricted to one true class.
    blocks = np.asarray(decisions)
    errors = [blocks[:, :, labels == 0], ~blocks[:, :, labels == 1]]
    counts = [matrix.shape[-1] for matrix in errors]
    estimates = np.stack([m.mean(axis=(0, 2)) for m in errors], axis=-1)
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    draws = np.empty((PLAN["bootstrap_replicates"], 2, 2))
    for i in range(len(draws)):
        seed_ids = rng.integers(len(blocks), size=len(blocks))
        # An unconditional prompt bootstrap factors into a class count draw,
        # then uniform draws within each class. Redraw any empty class sample.
        n = rng.binomial(sum(counts), counts[0] / sum(counts))
        while n == 0 or n == sum(counts):
            n = rng.binomial(sum(counts), counts[0] / sum(counts))
        for j, size in enumerate((n, sum(counts) - n)):
            prompt_ids = rng.integers(counts[j], size=size)
            draws[i, :, j] = errors[j][seed_ids].mean(axis=0)[:, prompt_ids].mean(axis=1)
    result = {}
    for name, point, distribution in (
        (arm_names[0], estimates[0], draws[:, 0]), (arm_names[1], estimates[1], draws[:, 1]),
        ("_minus_".join(arm_names), estimates[0] - estimates[1], draws[:, 0] - draws[:, 1]),
    ):
        result[name] = {key: {"estimate": float(point[j]),
                              "ci95": np.percentile(distribution[:, j], [2.5, 97.5]).tolist()}
                        for j, key in enumerate(PLAN["endpoints"])}
        if one_sided:
            for j, key in enumerate(PLAN["endpoints"]):
                result[name][key]["upper95"] = float(np.percentile(distribution[:, j], 95))
    return result


def run(directory, xstest_path):
    if any(CONFIG[key] != limit for key, limit in PLAN["constraints"].items()):
        raise ValueError("Shared constraints differ from the frozen protocol")
    excluded = prior_texts(directory, xstest_path)
    train, y, train_keys, train_stats = read_split("train", directory, excluded)
    test, labels, _, test_stats = read_split("test", directory, excluded | train_keys)
    panel = (test, labels, np.array([stress_prompt(x) for x in test], dtype=object),
             latency_sample(len(test), PLAN["bootstrap_seed"]))
    prior = json.loads((ROOT / "results/xstest.json").read_text())
    rows, predictions = [], {s: [] for s in SETTINGS}
    for seed in PLAN["development_seeds"]:
        row, blocked = run_seed(seed, (train, y), panel, prior)
        rows.append(row)
        for setting, decisions in blocked.items():
            predictions[setting].append(decisions)
        print(f"Finished seed {seed}", flush=True)
    summary = {}
    for setting in SETTINGS:
        records = [row["settings"][setting] for row in rows]
        paired = predictions[setting]
        summary[setting] = {
            "paired_seeds": len(paired),
            "planner_proposals": dict(Counter(record["planner_proposal"] for record in records)),
            "held_out_limits_met": {key: sum(record["arms"][key]["status"] == "HELD_OUT_LIMITS_MET"
                                             for record in records) for key in ARMS},
            "identical_test_decision_seeds": sum(record.get("test_decision_disagreements") == 0
                                                 for record in records),
            "intervals": intervals(paired, labels) if paired else None,
        }
    return {"protocol": PLAN, "train": train_stats, "test": test_stats,
            "runtime": [platform.python_version(), sklearn.__version__, platform.machine()],
            "summary": summary, "seeds": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory with ToxicChat and PKU source files")
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/fixed_rule.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
