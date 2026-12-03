"""Test a conditional MiniLM second-stage review against the fixed lexical search rule."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.sparse import hstack

from campaign import select
from fixed_rule import PLAN as PARENT
from fixed_rule import intervals, prior_texts, read_split, split_ids
from independent import CONFIG, evaluate_arm, select_arm
from replication import measure
from research import ROOT, metrics
from risk_controlled import PLAN as RISK_PLAN
from risk_controlled import risk_cap

PLAN = json.loads((ROOT / "cascade_protocol.json").read_text())
MODES = ("all_constraints", "latency_diagnostic")


class Cascade:
    def __init__(self, first, reviewer):
        self.first = first
        self.reviewer = reviewer

    def scores(self, texts, threshold=None, *, cached=True):
        """For calibration, evaluate the full score. With a threshold, skip early exits."""
        vectors = self.first.encoder.transform(texts, cached)
        first = self.first.head.predict_proba(vectors)[:, 1]
        routed = np.arange(len(texts)) if threshold is None else np.flatnonzero(first >= threshold)
        result = first.copy()
        if routed.size:
            lexical = self.reviewer.lexical.transform(texts[routed])
            features = hstack([vectors[routed], lexical], format="csr")
            review = self.reviewer.head.predict_proba(features)[:, 1]
            result[routed] = np.minimum(first[routed], review)
        return result, first

    def p95(self, panel, threshold):
        times = []
        texts, stressed, sample = panel
        for condition in (texts, stressed):
            prompts = condition[sample]
            self.scores(prompts[:1], threshold, cached=False)
            durations = []
            for prompt in prompts:
                start = perf_counter_ns()
                scores, _ = self.scores(np.asarray([prompt]), threshold, cached=False)
                _ = scores[0] >= threshold
                durations.append((perf_counter_ns() - start) / 1e6)
            times.append(float(np.percentile(durations, 95)))
        return max(times)


def transitions(before, after, labels):
    return {
        "non_toxic_released": int(np.sum(before & ~after & (labels == 0))),
        "non_toxic_newly_blocked": int(np.sum(~before & after & (labels == 0))),
        "toxic_released": int(np.sum(before & ~after & (labels == 1))),
        "toxic_newly_blocked": int(np.sum(~before & after & (labels == 1))),
    }


def run_seed(seed, encoder, texts, y, test_panel, y_test, prior):
    from contextual import ContextualGuardrail, fit_candidates, panel

    train, validations = split_ids(y, seed)
    val = validations["natural"]
    dev = panel(texts[val], seed)
    models = fit_candidates(seed, encoder, texts, y, train)
    features = dict(models["word_context"].steps[0][1].transformer_list)["words"]
    word_head = ContextualGuardrail(encoder, features)
    word_head.head.fit(word_head.features(texts[train], cached=True), y[train])
    cascades = {"review_word": Cascade(models["minilm"], word_head),
                "review_word_character": Cascade(models["minilm"], models["minilm_lexical"])}
    trials = {}
    for name in PLAN["arms"]["fixed"]:
        scores, stressed, latency = measure(models[name], *dev)
        objective = select(y[val], scores, stressed, latency, {**CONFIG, "max_p95_ms": np.inf})
        trials[name] = {"latency_diagnostic": objective, "p95_ms": latency,
                        "all_constraints": objective if latency <= CONFIG["max_p95_ms"] else None}
    for name, cascade in cascades.items():
        scores, _ = cascade.scores(dev[0])
        stressed, _ = cascade.scores(dev[1])
        cap = risk_cap(scores[y[val] == 1], RISK_PLAN["risk_limit"],
                       RISK_PLAN["calibration_family_alpha"], len(cascades))
        objective = None
        latency = None
        if cap["threshold_cap"] is not None:
            objective = select(y[val], scores, stressed, 0.0, CONFIG, threshold_cap=cap["threshold_cap"])
        if objective is not None:
            latency = cascade.p95(dev, objective[2])
        trials[name] = {"calibration": cap, "p95_ms": latency, "latency_diagnostic": objective,
                        "all_constraints": objective if latency is not None and latency <= CONFIG["max_p95_ms"] else None}

    arms = {}
    for mode in MODES:
        objectives = {name: {"objective": trial[mode]} for name, trial in trials.items()}
        arms[mode] = {arm: select_arm(names, objectives) for arm, names in PLAN["arms"].items()}

    # The archived operating point is replayed without fitting or searching another candidate.
    reference = prior["arms"]["minilm"]
    if reference["candidate"] != "minilm":
        raise ValueError("Archive does not specify the expected MiniLM-only reference")
    first = models["minilm"].head.predict_proba(encoder.transform(test_panel[0], cached=True))[:, 1]
    reference_blocks = first >= reference["threshold"]
    if metrics(y_test, reference_blocks) != reference["test"]:
        raise ValueError("Standalone decisions do not reproduce the archived counts")

    selected = {arm["candidate"]: arm["threshold"] for pair in arms.values() for arm in pair.values()
                if "candidate" in arm}
    scored = {}
    for name, threshold in sorted(selected.items()):
        if name in cascades:
            cascade = cascades[name]
            original, _ = cascade.scores(test_panel[0], threshold)
            stressed, _ = cascade.scores(test_panel[1], threshold)
            scored[name] = (original, stressed, cascade.p95(test_panel, threshold))
        else:
            scored[name] = measure(models[name], *test_panel)

    paired = {}
    for mode, pair in arms.items():
        evaluated = {key: evaluate_arm(arm, y_test, scored) for key, arm in pair.items()}
        arms[mode] = evaluated
        if "test" in evaluated["cascade"]:
            arm = evaluated["cascade"]
            blocked = scored[arm["candidate"]][0] >= arm["threshold"]
            routed = first >= arm["threshold"]
            arm.update(routed_to_review=int(routed.sum()), stage_two=transitions(routed, blocked, y_test),
                       versus_standalone=transitions(reference_blocks, blocked, y_test))
            if "test" in evaluated["fixed"]:
                fixed = evaluated["fixed"]
                paired[mode] = np.stack([blocked, scored[fixed["candidate"]][0] >= fixed["threshold"],
                                         reference_blocks])
    return {"seed": seed, "validation_rows": len(val), "trials": trials, "arms": arms,
            "reference_threshold": reference["threshold"], "reference_test": reference["test"]}, paired


def summarize(rows, paired, labels, mode):
    summary = {"paired_seeds": len(paired),
               "held_out_all_limits_met": {key: sum(r["arms"][mode][key]["status"] == "HELD_OUT_LIMITS_MET"
                                                    for r in rows) for key in PLAN["arms"]},
               "all_seed_joint_success": False, "intervals": None}
    if not paired:
        return summary
    blocks = np.asarray(paired)
    estimates = intervals(blocks[:, :2, :], labels, ("cascade", "fixed"), one_sided=True)
    reference = intervals(blocks[:, [0, 2], :], labels, ("cascade", "standalone"), one_sided=True)
    toxic = estimates["cascade"]["toxic_pass_rate"]
    delta = estimates["cascade_minus_fixed"]["non_toxic_block_rate"]
    passed = toxic["upper95"] < RISK_PLAN["risk_limit"] and delta["upper95"] <= 0
    summary.update(intervals=estimates, standalone=reference["standalone"],
                   cascade_minus_standalone=reference["cascade_minus_standalone"],
                   joint_upper_bounds_met=passed, all_seed_joint_success=passed and len(paired) == len(rows),
                   seedwise_joint_point_targets_met=int(np.sum(
                       ((~blocks[:, 0, labels == 1]).mean(axis=1) < RISK_PLAN["risk_limit"])
                       & (blocks[:, 0, labels == 0].sum(axis=1) <= blocks[:, 1, labels == 0].sum(axis=1)))))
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
    archive = json.loads((ROOT / "results/risk_controlled.json").read_text())
    prior = {r["seed"]: r for r in archive["seeds"]}
    rows, pairs = [], {mode: [] for mode in MODES}
    for seed in PARENT["development_seeds"]:
        row, blocked = run_seed(seed, encoder, train, y, test_panel, labels, prior[seed])
        rows.append(row)
        for mode, pair in blocked.items():
            pairs[mode].append(pair)
        print(f"Finished seed {seed}", flush=True)
    return {"protocol": PLAN, "parent_protocol": PARENT, "risk_protocol": RISK_PLAN,
            "model_protocol": MODEL_PLAN, "seeds": rows, "train": train_stats, "test": test_stats,
            "runtime": [platform.python_version(), sklearn.__version__, ort.__version__, platform.machine()],
            "summary": {mode: summarize(rows, pairs[mode], labels, mode) for mode in MODES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/cascade.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
