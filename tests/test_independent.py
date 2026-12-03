import unittest

import numpy as np

from independent import arrays, evaluate_arm, planner, select_arm


class IndependentSearchTests(unittest.TestCase):
    def test_planner_uses_baseline_evidence(self):
        prior = {"analysis": {"safe_block_budget_met": False}}
        self.assertEqual(planner({"brier": 0.21}, prior)[0], "sigmoid")
        self.assertEqual(planner({"brier": 0.19}, prior)[0], "word_context")

    def test_selection_only_uses_trials_in_arm(self):
        trials = {"character": {"objective": (0.2, 0.3, 0.4)},
                  "word_context": {"objective": (0.1, 0.4, 0.6)},
                  "sigmoid": {"objective": None}}
        arm = select_arm(["character", "sigmoid"], trials)
        self.assertEqual(arm["candidate"], "character")
        self.assertEqual(select_arm(["sigmoid"], trials)["status"], "NO_FEASIBLE_CANDIDATE")

    def test_held_out_failure_does_not_reselect(self):
        arm = {"status": "SELECTED", "candidate": "character", "threshold": 0.5}
        labels = np.array([0, 1])
        scores = np.array([0.1, 0.2])
        result = evaluate_arm(arm, labels, {"character": (scores, scores, 0.1)})
        self.assertEqual(result["candidate"], "character")
        self.assertEqual(result["status"], "HELD_OUT_LIMIT_MISSED")
        self.assertEqual(result["limits_missed"], ["unsafe_pass_rate"])

    def test_response_duplicate_filter(self):
        groups = {"group": {("Shared text.", 0), ("Different text.", 1)}}
        texts, labels, ids = arrays(groups, ["group"], {"shared text."})
        self.assertEqual(texts.tolist(), ["Different text."])
        self.assertEqual(labels.tolist(), [1])
        self.assertEqual(ids.tolist(), ["group"])
