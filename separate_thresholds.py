"""Compare independent routing and review cutoffs on a fixed validation search budget."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np

from campaign import select
from cascade import MODES, fit_cascades, fixed_trials, summarize, transitions
from fixed_rule import PLAN as PARENT
from fixed_rule import prior_texts, read_split, split_ids
from independent import CONFIG, evaluate_arm, select_arm
from replication import measure
from research import ROOT, metrics
from risk_controlled import PLAN as RISK_PLAN
from risk_controlled import risk_cap

PLAN = json.loads((ROOT / "separate_thresholds_protocol.json").read_text())


def choose_pair(labels, original, stressed):
    """Cap the nested review grid separately at each prespecified route."""
    review, first = original
    stress_review, stress_first = stressed
    routes = PLAN["routing_grid"]
    family_size = len(PLAN["arms"]["cascade"]) * len(routes)
    options, records = [], []
    for route, count in zip(routes, PLAN["review_grid_sizes"], strict=True):
        effective = np.where(first >= route, review, -1.0)
        stress_effective = np.where(stress_first >= route, stress_review, -1.0)
        cap = risk_cap(effective[labels == 1], RISK_PLAN["risk_limit"],
                       RISK_PLAN["calibration_family_alpha"], family_size)
        objective = None
        if cap["threshold_cap"] is not None:
            config = {**CONFIG, "threshold_steps": count - 1}
            objective = select(labels, effective, stress_effective, 0.0, config,
                               threshold_cap=cap["threshold_cap"])
        if objective is not None:
            options.append((*objective, -route))
        records.append({"routing_threshold": route, "grid_size": count, "calibration": cap,
                        "objective": objective})
    if not options:
        return None, None, records
    safe_block, toxic_pass, review_threshold, neg_route = min(options)
    return (safe_block, toxic_pass, review_threshold), -neg_route, records


def run_seed(seed, encoder, texts, labels, test_panel, y_test, prior):
    from contextual import panel

    train, validations = split_ids(labels, seed)
    val = validations["natural"]
    dev = panel(texts[val], seed)
    models, cascades = fit_cascades(seed, encoder, texts, labels, train)
    trials = fixed_trials(models, dev, labels[val])
    for name, cascade in cascades.items():
        objective, route, frontier = choose_pair(labels[val], cascade.review_scores(dev[0]),
                                                 cascade.review_scores(dev[1]))
        p95 = cascade.p95(dev, route, objective[2]) if objective is not None else None
        trials[name] = {"routing_threshold": route, "routes": frontier, "latency_diagnostic": objective,
                        "p95_ms": p95, "all_constraints": objective if p95 is not None and p95 <= CONFIG["max_p95_ms"] else None}

    arms = {}
    for mode in MODES:
        objectives = {name: {"objective": record[mode]} for name, record in trials.items()}
        arms[mode] = {arm: select_arm(names, objectives) for arm, names in PLAN["arms"].items()}

    scored, routed = {}, {}
    for pair in arms.values():
        for arm in pair.values():
            name = arm.get("candidate")
            if name is None or name in scored:
                continue
            if name in cascades:
                route = trials[name]["routing_threshold"]
                review = arm["threshold"]
                scores, first = cascades[name].review_scores(test_panel[0], route)
                stressed, _ = cascades[name].review_scores(test_panel[1], route)
                scored[name] = (scores, stressed, cascades[name].p95(test_panel, route, review))
                routed[name] = first >= route
            else:
                scored[name] = measure(models[name], *test_panel)

    pairs = {}
    for mode, pair in arms.items():
        old = prior["arms"][mode]["cascade"]
        old_scores, _ = cascades[old["candidate"]].scores(test_panel[0], old["threshold"])
        replay = old_scores >= old["threshold"]
        if metrics(y_test, replay) != old["test"]:
            raise ValueError("Shared-threshold replay differs from the archived counts")
        evaluated = {key: evaluate_arm(arm, y_test, scored) for key, arm in pair.items()}
        arms[mode] = evaluated
        arm = evaluated["cascade"]
        if "test" not in arm:
            continue
        name = arm["candidate"]
        blocked = scored[name][0] >= arm["threshold"]
        arm.update(routing_threshold=trials[name]["routing_threshold"], review_threshold=arm["threshold"],
                   routed_to_review=int(routed[name].sum()), stage_two=transitions(routed[name], blocked, y_test),
                   versus_shared=transitions(replay, blocked, y_test), shared_reference_test=old["test"])
        fixed = evaluated["fixed"]
        if "test" in fixed:
            fixed_blocks = scored[fixed["candidate"]][0] >= fixed["threshold"]
            pairs[mode] = np.stack([blocked, fixed_blocks, replay])
    return {"seed": seed, "validation_rows": len(val), "trials": trials, "arms": arms}, pairs


def run(directory, xstest, model_dir):
    import onnxruntime as ort
    import sklearn
    from contextual import Encoder, PLAN as MODEL_PLAN, panel

    excluded = prior_texts(directory, xstest)
    train, y, keys, train_stats = read_split("train", directory, excluded)
    test, labels, _, test_stats = read_split("test", directory, keys | excluded)
    test_panel = panel(test, PARENT["bootstrap_seed"])
    encoder = Encoder(model_dir)
    archive = json.loads((ROOT / "results/cascade.json").read_text())
    prior = {row["seed"]: row for row in archive["seeds"]}
    rows, predictions = [], {mode: [] for mode in MODES}
    for seed in PARENT["development_seeds"]:
        row, paired = run_seed(seed, encoder, train, y, test_panel, labels, prior[seed])
        rows.append(row)
        for mode, blocks in paired.items():
            predictions[mode].append(blocks)
        print(f"Finished seed {seed}", flush=True)
    return {"protocol": PLAN, "parent_protocol": PARENT, "risk_protocol": RISK_PLAN,
            "model_protocol": MODEL_PLAN, "train": train_stats, "test": test_stats,
            "runtime": [platform.python_version(), sklearn.__version__, ort.__version__, platform.machine()],
            "seeds": rows, "summary": {mode: summarize(rows, predictions[mode], labels, mode, "shared")
                                       for mode in MODES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/separate_thresholds.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
