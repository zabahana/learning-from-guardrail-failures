import json
import unittest

import numpy as np

from research import ROOT, metrics, split, stress_prompt, threshold_for


class ResearchTests(unittest.TestCase):
    def test_threshold_budget_and_tie_break(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.51, 0.31, 0.80, 0.50])
        threshold = threshold_for(labels, scores, budget=0.0, steps=100)
        self.assertEqual(threshold, 0.80)
        self.assertEqual(metrics(labels, scores >= threshold)["unsafe_allowed"], 1)

    def test_grouped_split_has_no_group_overlap(self):
        labels = np.tile([0, 1], 10)
        groups = np.repeat(np.arange(10), 2)
        folds = split(5, 42, labels, groups)
        for train, test in folds:
            self.assertTrue(set(groups[train]).isdisjoint(groups[test]))
        self.assertEqual(sorted(np.concatenate([test for _, test in folds])), list(range(20)))

    def test_published_results_account_for_all_rows(self):
        result = json.loads((ROOT / "results/xstest.json").read_text())
        for methods in result["conditions"].values():
            for row in methods.values():
                self.assertEqual((row["safe"], row["unsafe"]), (250, 200))
                for key in ("safe", "unsafe", "safe_blocked", "unsafe_allowed"):
                    self.assertEqual(sum(item[key] for item in row["by_type"].values()), row[key])

    def test_format_transform_preserves_word_sequence(self):
        prompt = "Explain the original phrase?"
        self.assertEqual(stress_prompt(prompt).casefold().split(), prompt.casefold().split())


if __name__ == "__main__":
    unittest.main()
