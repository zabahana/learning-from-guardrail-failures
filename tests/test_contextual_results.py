"""Validate the recorded equal-budget comparison without loading transformer weights."""
import json
import unittest

import numpy as np

from research import ROOT


class ContextualResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((ROOT / "results/contextual.json").read_text())
        cls.prior = json.loads((ROOT / "results/fixed_rule.json").read_text())

    def test_budget_and_sample_match_fixed_rule(self):
        self.assertEqual(self.result["test"], self.prior["test"])
        self.assertEqual(self.result["train"], self.prior["train"])
        self.assertEqual([s["seed"] for s in self.result["seeds"]],
                         [s["seed"] for s in self.prior["seeds"]])
        for seed in self.result["seeds"]:
            for arms in seed["arms"].values():
                for key, arm in arms.items():
                    self.assertEqual(arm["trials"], self.result["protocol"]["candidates"][key])
                    self.assertEqual(len(set(arm["trials"])), 2)
                    if "candidate" in arm:
                        self.assertIn(arm["candidate"], arm["trials"])

    def test_latency_gate_and_paired_effects(self):
        for seed in self.result["seeds"]:
            for trial in seed["trials"].values():
                if trial["p95_ms"] > 5.0:
                    self.assertIsNone(trial["all_constraints"])
                else:
                    self.assertEqual(trial["all_constraints"], trial["latency_diagnostic"])
        for mode, summary in self.result["summary"].items():
            pairs = [seed["arms"][mode] for seed in self.result["seeds"]
                     if all("test" in arm for arm in seed["arms"][mode].values())]
            self.assertEqual(len(pairs), summary["paired_seeds"])
            if not pairs:
                self.assertIsNone(summary["intervals"])
                continue
            for field, metric in [("test_safe_block_rate", "non_toxic_block_rate"),
                                  ("test_unsafe_pass_rate", "toxic_pass_rate")]:
                deltas = [pair["contextual"][field] - pair["fixed"][field] for pair in pairs]
                actual = summary["intervals"]["contextual_minus_fixed"][metric]["estimate"]
                self.assertAlmostEqual(actual, np.mean(deltas))
