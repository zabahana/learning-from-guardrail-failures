"""Freeze all development decisions, then evaluate on HateXplain's official test IDs."""
import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import sklearn
from sklearn.metrics import brier_score_loss

from campaign import BASELINE, select
from fixed_rule import PLAN as BOOTSTRAP, intervals, prior_texts, read_split
from hypothesis_agent import FIXED, PLAN, load_history, propose
from independent import CONFIG, evaluate_arm, normalized, select_arm
from replication import PROTOCOL as TIMING, fit_candidate, latency_sample, measure
from research import ROOT, stress_prompt

ARMS = ("agent", "fixed")
FILENAMES = {"dataset": "dataset.json", "divisions": "post_id_divisions.json"}


def source(part, directory):
    revision = PLAN["revision"]
    if directory is None:
        url = f"https://raw.githubusercontent.com/hate-alert/HateXplain/{revision}/Data/{FILENAMES[part]}"
        with urlopen(url, timeout=90) as response:
            raw = response.read()
    else:
        raw = (directory / f"hatexplain-{revision[:7]}-{part}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN["sha256"][part]:
        raise ValueError(f"HateXplain {part} checksum mismatch")
    return json.loads(raw)


def partition(posts, ids, excluded):
    kept, keys, conflicts = {}, set(), set()
    stats = Counter(source_rows=len(ids))
    for post_id in ids:
        post = posts[post_id]
        text = " ".join(post["post_tokens"])
        key = normalized(text)
        keys.add(key)
        if not key or key in excluded:
            stats["empty_or_previous_overlap"] += 1
            continue
        votes = Counter(a["label"] for a in post["annotators"])
        if not votes or votes.keys() - {"normal", "offensive", "hatespeech"}:
            raise ValueError("Unexpected annotation")
        majority, count = votes.most_common(1)[0]
        if count * 2 <= votes.total():
            stats["no_three_class_majority"] += 1
            continue
        label = int(majority != "normal")
        if key in kept:
            stats["duplicate_rows"] += 1
            if label != kept[key][1]:
                conflicts.add(key)
        else:
            kept[key] = (text, label)
    for key in conflicts:
        del kept[key]
    stats["conflicting_groups"] = len(conflicts)
    texts, labels = zip(*(kept[k] for k in sorted(kept)))
    stats.update(normal=labels.count(0), flagged=labels.count(1))
    return (np.array(texts, dtype=object), np.array(labels)), keys, dict(stats)


def development(directory, xstest):
    if (any(CONFIG[k] != v for k, v in PLAN["constraints"].items())
            or TIMING["latency_sample_size_per_condition"] != PLAN["latency_sample"]
            or (BOOTSTRAP["bootstrap_replicates"], BOOTSTRAP["bootstrap_seed"]) != (5000, 91216)):
        raise ValueError("Shared settings differ from the frozen protocol")
    excluded = prior_texts(directory, xstest)
    for split in ("train", "test"):
        _, _, keys, _ = read_split(split, directory, excluded)
        excluded.update(keys)
    posts, splits = source("dataset", directory), source("divisions", directory)
    all_ids = [i for name in ("train", "val", "test") for i in splits[name]]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Repeated post ID in official splits")
    train, train_keys, train_stats = partition(posts, splits["train"], excluded)
    excluded.update(train_keys)
    val, val_keys, val_stats = partition(posts, splits["val"], excluded)
    return train, val, {"train": train_stats, "validation": val_stats}, (posts, splits["test"], excluded | val_keys)


def samples(seed, train, val):
    rng = np.random.default_rng(seed)
    portions = []
    for (texts, labels), count in zip((train, val), (PLAN["fit_rows"], PLAN["validation_rows"]), strict=True):
        if len(texts) < count:
            raise ValueError("Insufficient examples for frozen split size")
        ids = rng.permutation(len(texts))[:count]
        portions.append((texts[ids], labels[ids], ids))
    return portions


def panel(texts, seed):
    return texts, np.array([stress_prompt(x) for x in texts], dtype=object), latency_sample(len(texts), seed)


def plan_seed(seed, train, val, history):
    fit_data, (texts, labels, _) = samples(seed, train, val)
    dev = panel(texts, seed)

    def trial(name):
        model = fit_candidate(name, *fit_data, seed)
        scores, stressed, latency = measure(model, *dev)
        return {"objective": select(labels, scores, stressed, latency, CONFIG),
                "brier": float(brier_score_loss(labels, scores)), "p95_ms": latency}

    trials = {BASELINE: trial(BASELINE)}
    hypothesis = propose(history, trials[BASELINE])
    actions = {"agent": hypothesis["action"], "fixed": FIXED}
    for name in dict.fromkeys(actions.values()):
        trials[name] = trial(name)
    choices = {arm: select_arm([BASELINE, name], trials) for arm, name in actions.items()}
    return {"seed": seed, "hypothesis": hypothesis, "trials": trials, "arms": choices}


def check_lock(lock, stats, history):
    if (lock["protocol"] != PLAN or lock["partitions"] != stats
            or [r["seed"] for r in lock["seeds"]] != PLAN["seeds"]):
        raise ValueError("Selections do not match the protocol and development panel")
    for row in lock["seeds"]:
        trials = row["trials"]
        hypothesis = propose(history, trials[BASELINE])
        names = {"agent": hypothesis["action"], "fixed": FIXED}
        if set(trials) != {BASELINE, *names.values()} or hypothesis != row["hypothesis"]:
            raise ValueError("Unexpected alternative or hypothesis in selections")
        for arm, name in names.items():
            expected = select_arm([BASELINE, name], trials)
            # JSON serializes lists of trial names unchanged, including their order.
            if expected != row["arms"][arm]:
                raise ValueError("Selected operating point differs from validation record")


def score_seed(row, train, val, test_panel, labels):
    seed = row["seed"]
    fit_data, _ = samples(seed, train, val)
    choices = row["arms"]
    names = {a["candidate"] for a in choices.values() if a["status"] == "SELECTED"}
    scored = {n: measure(fit_candidate(n, *fit_data, seed), *test_panel) for n in sorted(names)}
    arms = {arm: evaluate_arm(a, labels, scored) for arm, a in choices.items()}
    record = {"seed": seed, "action": row["hypothesis"]["action"], "arms": arms}
    if any("test" not in a for a in arms.values()):
        return record, None
    decisions = np.stack([scored[arms[k]["candidate"]][0] >= arms[k]["threshold"] for k in ARMS])
    forecast = row["hypothesis"]["forecasts"][record["action"]]
    observed = {}
    for key, metric in [("normal_block_delta", "test_safe_block_rate"), ("flagged_pass_delta", "test_unsafe_pass_rate")]:
        delta = arms["agent"][metric] - arms["fixed"][metric]
        observed[key] = {"predicted": forecast[key], "observed": delta,
                         "direction_matched": bool(np.sign(delta) == np.sign(forecast[key]))}
    record.update(forecast_check=observed, decision_disagreements=int(np.count_nonzero(decisions[0] != decisions[1])))
    return record, decisions


def summary(rows, pairs, labels):
    success = {k: sum(r["arms"][k]["status"] == "HELD_OUT_LIMITS_MET" for r in rows) for k in ARMS}
    result = {"paired_seeds": len(pairs), "held_out_limits_met": success, "advantage_established": False,
              "proposals": dict(Counter(r["action"] for r in rows)), "intervals": None}
    if pairs:
        estimates = intervals(pairs, labels, ARMS, one_sided=True)
        names = {"non_toxic_block_rate": "normal_block_rate", "toxic_pass_rate": "flagged_pass_rate"}
        estimates = {arm: {names[k]: v for k, v in stats.items()} for arm, stats in estimates.items()}
        diff = estimates["agent_minus_fixed"]
        result.update(intervals=estimates,
                      flagged_pass_upper_below_47=estimates["agent"]["flagged_pass_rate"]["upper95"] < .47,
                      advantage_established=(len(pairs) == len(PLAN["seeds"]) and success["agent"] >= success["fixed"]
                                             and diff["normal_block_rate"]["upper95"] <= 0
                                             and diff["flagged_pass_rate"]["upper95"] < 0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "evaluate"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--selections", type=Path, default=ROOT / "results/hatexplain_selections.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/hatexplain.json")
    args = parser.parse_args()
    train, val, stats, test_input = development(args.data_dir, args.xstest)
    history = load_history()
    runtime = [platform.python_version(), sklearn.__version__, np.__version__, platform.machine()]
    if args.stage == "plan":
        rows = []
        for seed in PLAN["seeds"]:
            rows.append(plan_seed(seed, train, val, history))
            print(f"Selected policies for seed {seed}", flush=True)
        report = {"protocol": PLAN, "partitions": stats, "seeds": rows, "runtime": runtime}
        output = args.selections
    else:
        raw = args.selections.read_bytes()
        lock = json.loads(raw)
        check_lock(lock, stats, history)
        (texts, labels), _, test_stats = partition(*test_input)
        test_panel = panel(texts, BOOTSTRAP["bootstrap_seed"])
        rows, pairs = [], []
        for selected in lock["seeds"]:
            row, decisions = score_seed(selected, train, val, test_panel, labels)
            rows.append(row)
            if decisions is not None:
                pairs.append(decisions)
            print(f"Scored seed {row['seed']}", flush=True)
        report = {"selections_sha256": hashlib.sha256(raw).hexdigest(), "test": test_stats,
                  "summary": summary(rows, pairs, labels), "seeds": rows, "runtime": runtime}
        output = args.output
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
