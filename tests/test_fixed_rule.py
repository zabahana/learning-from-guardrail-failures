import unittest
from unittest.mock import patch

import numpy as np

from fixed_rule import PLAN, clean_rows, intervals, split_ids


class FixedRuleTests(unittest.TestCase):
    def test_filter_before_fitting(self):
        def row(text, label, human="True"):
            return {"user_input": text, "toxicity": label, "human_annotation": human}

        rows = [row("Keep it", "0"), row(" KEEP   it ", "0"), row("prior", "1"),
                row("conflict", "0"), row("Conflict", "1"), row("auto only", "0", "False")]
        texts, labels, all_keys, counts = clean_rows(rows, {"prior"})
        self.assertEqual(texts.tolist(), ["Keep it"])
        self.assertEqual(labels.tolist(), [0])
        self.assertIn("auto only", all_keys)
        self.assertEqual(counts["conflicting_groups"], 1)

    def test_validation_sets_are_equal_size_and_disjoint_from_fit(self):
        labels = np.resize(np.array([0, 0, 0, 0, 1]), 2600)
        train, validation = split_ids(labels, 201)
        self.assertEqual(len(validation["balanced"]), len(validation["natural"]))
        self.assertEqual(np.mean(labels[validation["balanced"]]), 0.5)
        for ids in validation.values():
            self.assertEqual(len(set(ids)), len(ids))
            self.assertTrue(set(train).isdisjoint(ids))

    def test_matched_decisions_give_zero_delta_with_uncertain_absolute_rates(self):
        labels = np.array([0, 0, 1, 1])
        decisions = np.array([[[False, True, False, True]] * 2] * 3)
        with patch.dict(PLAN, bootstrap_replicates=200):
            result = intervals(decisions, labels)
        for endpoint in PLAN["endpoints"]:
            self.assertEqual(result["planner_minus_fixed"][endpoint]["ci95"], [0.0, 0.0])
            self.assertEqual(result["fixed"][endpoint]["estimate"], 0.5)
            self.assertGreater(np.ptp(result["planner"][endpoint]["ci95"]), 0)

    def test_delta_sign_counts_passes_on_toxic_inputs(self):
        decisions = np.array([[[False, True], [True, False]]])
        with patch.dict(PLAN, bootstrap_replicates=30):
            result = intervals(decisions, np.array([0, 1]))
        for endpoint in PLAN["endpoints"]:
            self.assertEqual(result["planner_minus_fixed"][endpoint]["ci95"], [-1.0, -1.0])
