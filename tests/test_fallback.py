import json
import unittest

import numpy as np

from fallback import BUDGET, GRID, load_archive, matched_budget, select_fixed, summarize, validation_choice
from research import ROOT


class FallbackTests(unittest.TestCase):
    def test_choice_depends_only_on_validation(self):
        records = load_archive()["seeds"]
        for row in records:
            branch, chosen, fixed = validation_choice(row["trials"])
            archive = row["arms"]
            self.assertEqual(fixed["candidate"], archive["fixed"]["candidate"])
            self.assertEqual(fixed["threshold"], archive["fixed"]["threshold"])
            if archive["cascade"]["status"] == "NO_FEASIBLE_CANDIDATE":
                self.assertEqual(branch, "fixed")
                self.assertEqual(chosen, fixed)
            else:
                self.assertEqual(branch, "cascade")
                self.assertEqual(chosen["candidate"], archive[branch]["candidate"])
                self.assertEqual(chosen["threshold"], archive[branch]["threshold"])
                self.assertEqual(chosen["routing_threshold"], archive[branch]["routing_threshold"])

    def test_missing_fixed_reference_fails(self):
        trials = {name: {"all_constraints": None} for name in GRID["arms"]["fixed"]}
        with self.assertRaisesRegex(ValueError, "fixed-rule"):
            validation_choice(trials)

    def test_partial_panel_fails(self):
        with self.assertRaisesRegex(ValueError, "twelve"):
            summarize([], [], np.array([0, 1]))

    def test_aggregate_uses_all_seeds_and_identical_fallback_predictions(self):
        report = json.loads((ROOT / "results/fallback.json").read_text())
        archive = load_archive()
        rows = report["seeds"]
        self.assertEqual([r["seed"] for r in rows], [r["seed"] for r in archive["seeds"]])
        for r, old in zip(rows, archive["seeds"], strict=True):
            self.assertEqual(r["fixed_test"], old["arms"]["fixed"]["test"])
            self.assertEqual(r["policy_test"], old["arms"][r["served_branch"]]["test"])
            if r["served_branch"] == "fixed":
                self.assertEqual(r["different_decisions"], 0)
        self.assertEqual(report["summary"]["paired_seeds"], 12)
        for metric, error, denom in [("toxic_pass_rate", "unsafe_allowed", "unsafe"),
                                     ("non_toxic_block_rate", "safe_blocked", "safe")]:
            def rate(r, key):
                return r[key][error] / r[key][denom]
            delta = np.mean([rate(r, "policy_test") - rate(r, "fixed_test") for r in rows])
            self.assertAlmostEqual(report["summary"]["intervals"]["fallback_policy_minus_always_fixed"][metric]["estimate"],
                                   delta)

    def test_matched_control_has_equal_search_and_replays_winners(self):
        report = json.loads((ROOT / "results/fallback.json").read_text())
        summary = report["summary"]["budget_matched"]
        self.assertEqual(matched_budget(), {"total_candidates_per_arm": 4, "possible_operating_points_per_arm": 404})
        self.assertEqual(summary["paired_seeds"], 12)
        for key, value in matched_budget().items():
            self.assertEqual(summary[key], value)
        deltas = []
        for row, old in zip(report["seeds"], load_archive()["seeds"], strict=True):
            trials = {name: old["trials"][name] for name in BUDGET["shared_reference"]}
            self.assertEqual(set(row["extra_fixed_trials"]), set(BUDGET["fixed_extension"]))
            winner = select_fixed({**trials, **row["extra_fixed_trials"]})
            self.assertEqual(winner, row["budget_matched_fixed"])
            control = row["budget_matched_fixed_test"]
            if winner["candidate"] in BUDGET["shared_reference"]:
                self.assertEqual(control, row["fixed_test"])
            deltas.append((row["policy_test"]["safe_blocked"] - control["safe_blocked"]) / control["safe"])
        rates = summary["intervals"]["fallback_policy_minus_budget_matched_fixed"]["non_toxic_block_rate"]
        self.assertAlmostEqual(rates["estimate"], np.mean(deltas))
        self.assertEqual(summary["intervals"]["fallback_policy"], report["summary"]["intervals"]["fallback_policy"])
