import unittest

import numpy as np
from scipy.stats import binom

from campaign import select
from independent import CONFIG
from risk_controlled import exact_upper, risk_cap


class RiskControlTests(unittest.TestCase):
    def test_rank_is_largest_passing_exact_binomial_tail(self):
        n = 50
        data = np.linspace(0.1, 0.9, n)[::-1]
        result = risk_cap(data, 0.47, 0.05, 2)
        k = result["rank"]
        self.assertLess(binom.cdf(k - 1, n, 0.47), 0.025)
        self.assertGreaterEqual(binom.cdf(k, n, 0.47), 0.025)
        self.assertEqual(result["threshold_cap"], sorted(data)[k - 1])
        self.assertLess(result["pass_rate_bound"], 0.47)

    def test_empty_or_too_small_calibration_is_infeasible(self):
        for scores in ([], [0.4, 0.6]):
            self.assertIsNone(risk_cap(scores, 0.47, 0.05, 2)["threshold_cap"])

    def test_ties_block_and_grid_never_rounds_up(self):
        scores = np.array([0.032, 0.034, 0.12, 0.455, 0.455, 0.60])
        labels = np.array([0, 0, 0, 1, 1, 1])
        cap = risk_cap(np.repeat(0.455, 50), 0.47, 0.05, 2)["threshold_cap"]
        self.assertEqual(cap, 0.455)
        self.assertFalse(np.any(scores[labels == 1] < cap))
        config = {**CONFIG, "threshold_steps": 10}
        # Force the classifier to block some safe examples below the cap.
        scores = np.array([0.39, 0.399, 0.405, 0.80, 0.90, 0.99])
        objective = select(labels, scores, scores, 1.0, config, threshold_cap=cap)
        self.assertAlmostEqual(objective[2], 0.4)
        self.assertGreater(select(labels, scores, scores, 1.0, config)[2], cap)

    def test_exact_upper_bound_endpoints(self):
        self.assertIsNone(exact_upper(0, 0))
        self.assertEqual(exact_upper(30, 30), 1.0)
        self.assertAlmostEqual(exact_upper(0, 30), 1 - 0.05 ** (1 / 30))

    def test_recorded_search_respects_caps_and_equal_budgets(self):
        import json
        from research import ROOT

        report = json.loads((ROOT / "results/risk_controlled.json").read_text())
        for run in report["seeds"]:
            for arm, result in run["arms"].items():
                self.assertEqual(result["trials"], report["protocol"]["arms"][arm])
                self.assertEqual(len(set(result["trials"])), 2)
            for name in report["protocol"]["arms"]["minilm"]:
                trial = run["trials"][name]
                if trial["objective"] is not None:
                    self.assertLessEqual(trial["objective"][2], trial["calibration"]["threshold_cap"])
                    self.assertLess(trial["calibration"]["pass_rate_bound"], report["protocol"]["risk_limit"])
