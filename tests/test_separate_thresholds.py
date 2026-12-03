import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.sparse import csr_matrix

from cascade import Cascade
from research import ROOT
from separate_thresholds import PLAN, choose_pair


class SeparateThresholdTests(unittest.TestCase):
    def test_early_exit_stays_allowed_even_at_zero_review_cutoff(self):
        first = SimpleNamespace(encoder=Mock(), head=Mock())
        first.encoder.transform.return_value = np.ones((3, 1))
        first.head.predict_proba.return_value = np.array([[0.90, 0.10], [0.80, 0.20], [0.50, 0.50]])
        reviewer = SimpleNamespace(lexical=Mock(), head=Mock())
        reviewer.lexical.transform.return_value = csr_matrix([[1], [2]])
        reviewer.head.predict_proba.return_value = np.array([[0.2, 0.8], [0.9, 0.1]])
        scores, _ = Cascade(first, reviewer).review_scores(np.array(["A", "B", "C"]), 0.20)
        np.testing.assert_array_equal(reviewer.lexical.transform.call_args.args[0], ["B", "C"])
        np.testing.assert_array_equal(scores >= 0.0, [False, True, True])
        np.testing.assert_array_equal(scores >= 0.8, [False, True, False])

    def test_routing_misses_are_included_in_calibration(self):
        labels = np.repeat([0, 1], 75)
        review = np.ones(len(labels))
        first = np.zeros(len(labels))
        objective, routing, records = choose_pair(labels, (review, first), (review, first))
        self.assertIsNone(objective)
        self.assertIsNone(routing)
        self.assertEqual(sum(row["grid_size"] for row in records), 101)
        for row in records:
            self.assertLess(row["calibration"]["threshold_cap"], 0)
            self.assertAlmostEqual(row["calibration"]["candidate_alpha"], 0.05 / 6)

    def test_archived_operating_points_and_replay(self):
        report = json.loads((ROOT / "results/separate_thresholds.json").read_text())
        prior = json.loads((ROOT / "results/cascade.json").read_text())
        self.assertEqual(report["test"], prior["test"])
        self.assertEqual([row["seed"] for row in report["seeds"]], [r["seed"] for r in prior["seeds"]])
        for row, old in zip(report["seeds"], prior["seeds"]):
            for mode, pair in row["arms"].items():
                for arm, policy in pair.items():
                    self.assertEqual(policy["trials"], PLAN["arms"][arm])
                    self.assertEqual(len(set(policy["trials"])), 2)
                c = pair["cascade"]
                if "test" not in c:
                    continue
                self.assertEqual(c["shared_reference_test"], old["arms"][mode]["cascade"]["test"])
                routes = row["trials"][c["candidate"]]["routes"]
                self.assertEqual(sum(item["grid_size"] for item in routes), 101)
                chosen = next(item for item in routes if item["routing_threshold"] == c["routing_threshold"])
                self.assertIn(c["review_threshold"], np.linspace(0, 1, chosen["grid_size"]))
                self.assertLessEqual(c["review_threshold"], chosen["calibration"]["threshold_cap"])
