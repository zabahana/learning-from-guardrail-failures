import json
import unittest

import numpy as np

from false_block_constraint import GRID, screen_route, select_cascade
from research import ROOT


class FalseBlockConstraintTests(unittest.TestCase):
    def test_ceiling_changes_the_selected_threshold_and_allows_equality(self):
        labels = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.1, 0.1, 0.6, 0.55, 0.9, 0.9])
        strict, _ = screen_route(labels, scores, scores, 5, 0, 0.9)
        relaxed, _ = screen_route(labels, scores, scores, 5, 1, 0.9)
        self.assertEqual(strict, (1/3, 0.0, 0.75))
        self.assertEqual(relaxed, (0.0, 1/3, 0.25))

    def test_binding_ceiling_can_leave_no_candidate(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        scores = np.array([0.8, 0.1, 0.1, 0.7, 0.7, 0.7])
        objective, counts = screen_route(y, scores, scores, 5, 0, 0.7)
        self.assertIsNone(objective)
        self.assertGreater(counts["within_parent_quality_limits"], 0)
        self.assertEqual(counts["within_fixed_block_limit"], 0)
        trials = {name: {"status": "NO_FEASIBLE_THRESHOLD"} for name in GRID["arms"]["cascade"]}
        self.assertEqual(select_cascade(trials)["status"], "NO_FEASIBLE_CANDIDATE")

    def test_recorded_validation_ceilings_and_held_out_pairing(self):
        report = json.loads((ROOT / "results/false_block_constraint.json").read_text())
        paired = []
        deltas = []
        for row in report["seeds"]:
            fixed = row["arms"]["fixed"]
            if "test" not in fixed:
                continue
            ceiling = row["fixed_validation_block_limit"] / row["validation_non_toxic"]
            self.assertEqual(ceiling, fixed["validation_safe_block_rate"])
            for name in GRID["arms"]["cascade"]:
                routes = row["trials"][name]["routes"]
                self.assertEqual(sum(item["counts"]["grid"] for item in routes), 101)
                for route in routes:
                    counts = route["counts"]
                    self.assertLessEqual(counts["within_fixed_block_limit"], counts["within_parent_quality_limits"])
            cascade = row["arms"]["cascade"]
            if "test" in cascade:
                self.assertLessEqual(cascade["validation_safe_block_rate"], ceiling)
                paired.append(row["seed"])
                deltas.append(cascade["test_safe_block_rate"] - fixed["test_safe_block_rate"])
        summary = report["summary"]
        self.assertEqual(summary["paired_seeds"], paired)
        if paired:
            self.assertAlmostEqual(np.mean(deltas), summary["intervals"]["cascade_minus_fixed"]["non_toxic_block_rate"]["estimate"])
        if len(paired) < len(report["seeds"]):
            self.assertFalse(summary["all_seed_joint_success"])
