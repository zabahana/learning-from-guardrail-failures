import json
import unittest

import numpy as np

from campaign import plan, select
from research import ROOT


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "campaign.json").read_text())
        self.labels = np.array([0, 0, 1, 1])
        self.scores = np.array([0.2, 0.3, 0.8, 0.9])

    def test_all_constraints_are_enforced(self):
        self.assertIsNone(select(self.labels, self.scores, self.scores, 6.0, self.config))
        self.assertIsNone(select(self.labels, self.scores, np.zeros(4), 1.0, self.config))
        self.assertIsNone(select(self.labels, 1 - self.labels, 1 - self.labels, 1.0, self.config))
        result = select(self.labels, self.scores, self.scores, 1.0, self.config)
        self.assertEqual(result[:2], (0.0, 0.0))

    def test_plan_consumes_published_failures(self):
        prior = json.loads((ROOT / "results/xstest.json").read_text())
        self.assertEqual([p["experiment"] for p in plan(prior)],
                         ["word_context", "sigmoid", "isotonic"])
        self.assertIn("contrast_discr", plan(prior)[0]["observation"])
        prior["analysis"]["safe_block_budget_met"] = True
        self.assertEqual(len(plan(prior)), 1)
