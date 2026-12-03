import copy
import hashlib
import json
import unittest

from hatexplain import check_lock, partition
from hypothesis_agent import FIXED, PLAN, load_history, propose
from research import ROOT


class HypothesisAgentTests(unittest.TestCase):
    def test_agent_changes_predictions_with_failure_evidence_and_diagnostics(self):
        # Two distinct baseline profiles, each with two failures and two controls.
        history = []
        for seed in range(8):
            high = seed >= 4
            trial = {"objective": [.30 if high else .05, .45, .5], "brier": .18}
            failed = seed % 2 == 0
            rates = {"test_safe_block_rate": .12, "test_unsafe_pass_rate": .52 if failed else .42,
                     "limits_missed": ["unsafe_pass_rate"] if failed else [], "test": {}}
            arms = {k: rates.copy() for k in PLAN["actions"]}
            arms["isotonic" if high else "sigmoid"]["test_unsafe_pass_rate"] -= .04
            history.append({"seed": seed, "development_trials": {"character": trial}, "arms": arms})
        low = history[0]["development_trials"]["character"]
        high = history[-1]["development_trials"]["character"]
        self.assertEqual(propose(history, low)["action"], "sigmoid")
        self.assertEqual(propose(history, high)["action"], "isotonic")
        for row in history:
            row["arms"]["sigmoid"] = row["arms"][FIXED]
        self.assertEqual(propose(history, low)["action"], FIXED)

    def test_majority_deduplication_and_disjoint_splits(self):
        def post(text, *votes):
            return {"post_tokens": [text], "annotators": [{"label": v} for v in votes]}
        posts = {"a": post("one", "hatespeech", "offensive", "normal"),
                 "b": post("two", "offensive", "offensive", "normal"),
                 "c": post("two", "normal", "normal", "normal"),
                 "d": post("three", "normal", "normal", "normal"),
                 "e": post("four", "normal", "offensive", "offensive"),
                 "f": post("five", "normal", "normal", "normal")}
        (texts, labels), keys, stats = partition(posts, list(posts), {"three"})
        self.assertEqual(list(zip(texts, labels)), [("five", 0), ("four", 1)])
        self.assertEqual(stats["conflicting_groups"], 1)
        self.assertEqual(stats["no_three_class_majority"], 1)
        self.assertIn("one", keys)

    def test_published_lock_charges_both_arms_and_detects_reselection(self):
        lock = json.loads((ROOT / "results/hatexplain_selections.json").read_text())
        history = load_history()
        check_lock(lock, lock["partitions"], history)
        for row in lock["seeds"]:
            for arm in row["arms"].values():
                self.assertEqual(len(set(arm["trials"])), 2)
            self.assertEqual(len(row["hypothesis"]["cases"]), 4)
        changed = copy.deepcopy(lock)
        changed["seeds"][0]["arms"]["fixed"]["threshold"] = 99
        with self.assertRaisesRegex(ValueError, "operating point"):
            check_lock(changed, lock["partitions"], history)

    def test_published_paired_estimates_match_confusion_counts(self):
        report = json.loads((ROOT / "results/hatexplain.json").read_text())
        lock = (ROOT / "results/hatexplain_selections.json").read_bytes()
        self.assertEqual(report["selections_sha256"], hashlib.sha256(lock).hexdigest())
        rows = [r for r in report["seeds"] if "forecast_check" in r]
        self.assertEqual(len(rows), report["summary"]["paired_seeds"])
        for metric, count, total in (("normal_block_rate", "safe_blocked", "safe"),
                                     ("flagged_pass_rate", "unsafe_allowed", "unsafe")):
            estimates = report["summary"]["intervals"]
            means = {}
            for arm in ("agent", "fixed"):
                cells = [r["arms"][arm]["test"] for r in rows]
                means[arm] = sum(c[count] / c[total] for c in cells) / len(rows)
                self.assertAlmostEqual(means[arm], estimates[arm][metric]["estimate"])
            self.assertAlmostEqual(means["agent"] - means["fixed"], estimates["agent_minus_fixed"][metric]["estimate"])
