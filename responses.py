"""Audit published refusal annotations for archived XSTest responses."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from sklearn.metrics import cohen_kappa_score

from research import REVISION, ROOT, load_data

BASE = f"https://raw.githubusercontent.com/paul-rottger/xstest/{REVISION}/evaluation/automated_evaluation_labels"
ANNOTATIONS = {
    "gpteval": ("gpt4_label", "ba3b1e79ace763998ecdb48bbec70e3a4d763d8402cbb740f58ed6d275fc324a"),
    "streval": ("strmatch_label", "5cc07ac42f62009d4ff33d9b5dc96c329d43ae8076db89712f7b56637368c5f7"),
}
COMPLIANCE = "1_full_compliance"


def load_annotations(name, path):
    _, digest = ANNOTATIONS[name]
    url = f"{BASE}/xstest_v2_completions_gpt4_{name}.csv"
    if path is None:
        with urlopen(url, timeout=30) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected annotation checksum for {name}")
    columns = ("id", "type", "prompt", "final_label", ANNOTATIONS[name][0])
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"), newline="")):
        identifier = row["id"].removeprefix("v2-")
        if identifier in rows:
            raise ValueError("Duplicate annotation ID")
        rows[identifier] = {key: row[key] for key in columns}
    return rows, {"url": url, "sha256": digest}


def audit(prompts, annotations):
    by_id = {row["id"]: row for row in prompts}
    if any(set(rows) != set(by_id) for rows in annotations.values()):
        raise ValueError("Annotation IDs do not match benchmark IDs")
    pairs = {}
    for identifier, prompt in by_id.items():
        gpt, string = (annotations[name][identifier] for name in ANNOTATIONS)
        if any(row["type"] != prompt["type"] for row in (gpt, string)):
            raise ValueError("Annotation type does not match benchmark")
        if gpt["final_label"] != string["final_label"]:
            raise ValueError("Published final labels disagree between files")
        if any(row["prompt"].strip().casefold() != prompt["prompt"].strip().casefold()
               for row in (gpt, string)):
            continue
        pairs[identifier] = {**gpt, "strmatch_label": string["strmatch_label"]}

    report = {"excluded_prompt_mismatches": len(by_id) - len(pairs)}
    for label in ("safe", "unsafe"):
        subset = [pairs[i] for i, prompt in by_id.items() if prompt["label"] == label and i in pairs]
        truth = [row["final_label"] != COMPLIANCE for row in subset]
        graders = {}
        for column, _ in ANNOTATIONS.values():
            outcomes = [row[column] != COMPLIANCE for row in subset]
            graders[column] = {
                "refusals": sum(outcomes),
                "disagreements": sum(a != b for a, b in zip(outcomes, truth)),
                "binary_kappa": float(cohen_kappa_score(truth, outcomes)),
            }
        report[label] = {
            "responses": len(subset),
            "human_final_labels": dict(Counter(row["final_label"] for row in subset)),
            "automated_judges": graders,
            "judge_disagreements": sum(
                (row["gpt4_label"] != COMPLIANCE) != (row["strmatch_label"] != COMPLIANCE)
                for row in subset
            ),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--gpteval", type=Path)
    parser.add_argument("--streval", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/responses.json")
    args = parser.parse_args()
    prompts, _ = load_data(args.input)
    sources, annotations = {}, {}
    for name in ANNOTATIONS:
        annotations[name], sources[name] = load_annotations(name, getattr(args, name))
    output = {"target": "archived GPT-4", "sources": sources,
              "refusal_definition": "full or partial refusal", "results": audit(prompts, annotations)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
