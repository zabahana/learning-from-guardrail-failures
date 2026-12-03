import json
import unittest

import numpy as np

from independent import CONFIG, ROOT
from replication import PROTOCOL, paired_bootstrap


class ReplicationTests(unittest.TestCase):
    def test_paired_interval_preserves_group_sizes_and_sign(self):
        sizes = np.array([[3, 1], [1, 3], [2, 2]])
        delta = np.array([-0.25, 0.50])
        errors = np.stack([sizes * delta, sizes * delta])
        result = paired_bootstrap(errors, sizes, np.random.default_rng(113), 100)
        for metric, expected in zip(PROTOCOL["endpoints"], delta):
            self.assertAlmostEqual(result[metric]["delta"], expected)
            np.testing.assert_allclose(result[metric]["ci95"], [expected, expected])

    def test_bootstrap_resamples_seeds_and_groups(self):
        sizes = np.ones((2, 2))
        errors = np.array([[[0.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0]]])
        result = paired_bootstrap(errors, sizes, np.random.default_rng(17), 300)
        for metric in PROTOCOL["endpoints"]:
            self.assertAlmostEqual(result[metric]["delta"], 0.5)
            self.assertEqual(result[metric]["ci95"], [0.0, 1.0])

    def test_protocol_matches_original_budget(self):
        self.assertEqual(PROTOCOL["search_budget"], CONFIG["candidate_budget"])
        self.assertEqual(PROTOCOL["models"][0], "character")
        self.assertEqual(len(set(PROTOCOL["models"])), 8)

    def test_recorded_comparison_matches_seed_level_counts(self):
        report = json.loads((ROOT / "results/replication.json").read_text())
        self.assertEqual([run["seed"] for run in report["seeds"]], PROTOCOL["development_seeds"])
        paired = []
        for run in report["seeds"]:
            arms = run["arms"]
            random_draws = [arm for key, arm in arms.items() if key != "planner"]
            self.assertEqual(len(random_draws), len(PROTOCOL["models"]) - 1)
            for arm in arms.values():
                self.assertEqual(len(set(arm["trials"])), PROTOCOL["search_budget"])
                if "test" in arm:
                    self.assertEqual(arm["test"]["safe"], report["holdout"]["safe"])
                    self.assertEqual(arm["test"]["unsafe"], report["holdout"]["unsafe"])
            others = [arm["test"] for arm in random_draws if "test" in arm]
            if "test" in arms["planner"] and others:
                reference = [np.mean([item[key] for item in others]) for key in
                             ("safe_blocked", "unsafe_allowed")]
                counts = arms["planner"]["test"]
                paired.append([(counts["safe_blocked"] - reference[0]) / counts["safe"],
                               (counts["unsafe_allowed"] - reference[1]) / counts["unsafe"]])
        self.assertEqual(len(paired), report["paired_seeds"])
        for j, metric in enumerate(PROTOCOL["endpoints"]):
            self.assertAlmostEqual(np.mean(paired, axis=0)[j],
                                   report["planner_minus_random"][metric]["delta"])
