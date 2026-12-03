"""Compare two contextual guardrail candidates with the frozen two-trial lexical rule."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import sklearn
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from tokenizers import Tokenizer

from campaign import fit, score, select
from fixed_rule import PLAN as PARENT
from fixed_rule import intervals, prior_texts, read_split, split_ids
from independent import CONFIG, evaluate_arm, select_arm
from replication import latency_sample, measure
from research import ROOT, stress_prompt

PLAN = json.loads((ROOT / "contextual_protocol.json").read_text())
ARMS = ("contextual", "fixed")
MODES = ("all_constraints", "latency_diagnostic")


def model_bytes(directory, filename):
    if directory is None:
        url = f"https://huggingface.co/{PLAN['model']}/resolve/{PLAN['revision']}/{filename}"
        with urlopen(url, timeout=120) as source:
            data = source.read()
    else:
        data = (directory / Path(filename).name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PLAN["model_files"][filename]:
        raise ValueError(f"Checksum mismatch for {filename}")
    return data


class Encoder:
    def __init__(self, directory):
        tokenizer = Tokenizer.from_str(model_bytes(directory, "tokenizer.json").decode())
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=128)
        self.tokenizer = tokenizer
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_bytes(directory, "onnx/model_qint8_arm64.onnx"),
                                            options, providers=["CPUExecutionProvider"])
        self.cache = {}

    def encode(self, text):
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        tokens, = self.session.run(["last_hidden_state"], {
            "input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)
        })
        vector = tokens[0].mean(axis=0)
        return vector / np.linalg.norm(vector)

    def transform(self, texts, cached):
        if not cached:
            return np.stack([self.encode(text) for text in texts])
        for text in texts:
            if text not in self.cache:
                self.cache[text] = self.encode(text)
        return np.stack([self.cache[text] for text in texts])


class ContextualGuardrail:
    def __init__(self, encoder, lexical_features=None):
        self.encoder = encoder
        self.lexical = lexical_features
        self.head = LogisticRegression(C=10, solver="liblinear", max_iter=1000, random_state=0)

    def features(self, texts, cached):
        vectors = self.encoder.transform(texts, cached)
        if self.lexical is None:
            return vectors
        return hstack([vectors, self.lexical.transform(texts)], format="csr")

    def predict_proba(self, texts):
        # Timing always runs the tokenizer and transformer, even for previously seen text.
        return self.head.predict_proba(self.features(texts, cached=False))

    def evaluate(self, texts, stressed, sample):
        outputs, times = [], []
        for condition in (texts, stressed):
            features = self.features(condition, cached=True)
            outputs.append(self.head.predict_proba(features)[:, 1])
            _, elapsed = score(self, condition[sample])
            times.append(elapsed)
        return *outputs, max(times)


def measurements(model, panel):
    if isinstance(model, ContextualGuardrail):
        return model.evaluate(*panel)
    return measure(model, *panel)


def panel(texts, seed):
    return texts, np.array([stress_prompt(x) for x in texts], dtype=object), latency_sample(len(texts), seed)


def fit_candidates(seed, encoder, texts, labels, train):
    models = {name: fit(name, texts[train], labels[train], train, seed)
              for name in PLAN["candidates"]["fixed"]}
    for name in PLAN["candidates"]["contextual"]:
        lexical = models["word_context"].steps[0][1] if name == "minilm_lexical" else None
        guard = ContextualGuardrail(encoder, lexical)
        guard.head.fit(guard.features(texts[train], cached=True), labels[train])
        models[name] = guard
    return models


def run_seed(seed, encoder, texts, labels, test_panel, test_labels):
    train, validation = split_ids(labels, seed)
    val = validation["natural"]
    dev = panel(texts[val], seed)
    models = fit_candidates(seed, encoder, texts, labels, train)
    trials = {}
    for name, model in models.items():
        probs, stressed, latency = measurements(model, dev)
        quality = select(labels[val], probs, stressed, latency, {**CONFIG, "max_p95_ms": np.inf})
        trials[name] = {"latency_diagnostic": quality, "p95_ms": latency,
                        "all_constraints": quality if latency <= CONFIG["max_p95_ms"] else None}
    decisions = {}
    for mode in MODES:
        objectives = {name: {"objective": trial[mode]} for name, trial in trials.items()}
        decisions[mode] = {arm: select_arm(PLAN["candidates"][arm], objectives) for arm in ARMS}

    selected = sorted({arm["candidate"] for arms in decisions.values() for arm in arms.values()
                       if "candidate" in arm})
    scored = {name: measurements(models[name], test_panel) for name in selected}
    paired = {}
    for mode, arms in decisions.items():
        evaluated = {key: evaluate_arm(arm, test_labels, scored) for key, arm in arms.items()}
        decisions[mode] = evaluated
        if all("test" in arm for arm in evaluated.values()):
            paired[mode] = np.stack([scored[evaluated[key]["candidate"]][0] >= evaluated[key]["threshold"]
                                     for key in ARMS])
    return {"seed": seed, "validation_rows": len(val), "trials": trials, "arms": decisions}, paired


def summarize(rows, paired, labels, mode):
    results = {"paired_seeds": len(paired), "held_out_all_limits_met": {},
               "selected_on_validation": {}, "seedwise_joint_target_met": 0}
    for arm in ARMS:
        statuses = [row["arms"][mode][arm]["status"] for row in rows]
        results["selected_on_validation"][arm] = sum(s != "NO_FEASIBLE_CANDIDATE" for s in statuses)
        results["held_out_all_limits_met"][arm] = statuses.count("HELD_OUT_LIMITS_MET")
    for row in rows:
        a, b = (row["arms"][mode][key] for key in ARMS)
        if "test" in a and "test" in b:
            results["seedwise_joint_target_met"] += int(
                a["test_unsafe_pass_rate"] <= CONFIG["max_unsafe_pass_rate"]
                and a["test_safe_block_rate"] <= b["test_safe_block_rate"]
            )
    results["intervals"] = intervals(paired, labels, ARMS) if paired else None
    if paired:
        toxicity = results["intervals"]["contextual"]["toxic_pass_rate"]
        blocks = results["intervals"]["contextual_minus_fixed"]["non_toxic_block_rate"]
        results["point_targets_met"] = bool(toxicity["estimate"] <= CONFIG["max_unsafe_pass_rate"]
                                            and blocks["estimate"] <= 0)
        results["interval_targets_met"] = bool(toxicity["ci95"][1] <= CONFIG["max_unsafe_pass_rate"]
                                               and blocks["ci95"][1] <= 0)
    return results


def run(directory, xstest_path, model_dir):
    excluded = prior_texts(directory, xstest_path)
    train, y, keys, train_stats = read_split("train", directory, excluded)
    test, labels, _, test_stats = read_split("test", directory, keys | excluded)
    test_panel = panel(test, PARENT["bootstrap_seed"])
    encoder = Encoder(model_dir)
    rows, paired = [], {mode: [] for mode in MODES}
    for seed in PARENT["development_seeds"]:
        row, predictions = run_seed(seed, encoder, train, y, test_panel, labels)
        rows.append(row)
        for mode, blocks in predictions.items():
            paired[mode].append(blocks)
        print(f"Finished seed {seed}", flush=True)
    return {"protocol": PLAN, "parent_protocol": PARENT,
            "runtime": [platform.python_version(), sklearn.__version__, ort.__version__, platform.machine()],
            "train": train_stats, "test": test_stats, "seeds": rows,
            "summary": {mode: summarize(rows, paired[mode], labels, mode) for mode in MODES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--xstest", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Directory containing the two pinned model files")
    parser.add_argument("--output", type=Path, default=ROOT / "results/contextual.json")
    args = parser.parse_args()
    result = run(args.data_dir, args.xstest, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
