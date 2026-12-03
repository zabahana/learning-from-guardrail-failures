import json
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from cascade import Cascade, PLAN, transitions
from research import ROOT


class IdentityEncoder:
    def transform(self, texts, cached):
        return np.asarray(texts, dtype=float).reshape(-1, 1)


class ScoreColumn:
    def __init__(self, column):
        self.column = column

    def predict_proba(self, features):
        if hasattr(features, "toarray"):
            features = features.toarray()
        positive = features[:, self.column]
        return np.column_stack([1 - positive, positive])


class RecordingReviewerFeatures:
    def __init__(self):
        self.seen = []

    def transform(self, texts):
        self.seen.extend(texts.tolist())
        return csr_matrix((1.0 - texts).reshape(-1, 1))


class CascadeTests(unittest.TestCase):
    def test_short_circuit_and_full_score_agree_including_ties(self):
        lexical = RecordingReviewerFeatures()
        first = SimpleNamespace(encoder=IdentityEncoder(), head=ScoreColumn(0))
        reviewer = SimpleNamespace(lexical=lexical, head=ScoreColumn(1))
        cascade = Cascade(first, reviewer)
        texts = np.array([0.1, 0.5, 0.8])
        full, _ = cascade.scores(texts)
        lexical.seen.clear()
        conditional, base = cascade.scores(texts, 0.5, cached=False)
        self.assertEqual(lexical.seen, [0.5, 0.8])
        np.testing.assert_array_equal(conditional >= 0.5, full >= 0.5)
        self.assertEqual((conditional >= 0.5).tolist(), [False, True, False])
        self.assertEqual(transitions(base >= 0.5, conditional >= 0.5, np.array([0, 1, 0]))[
            "non_toxic_released"], 1)
        lexical.seen.clear()
        cascade.scores(texts, 0.99)
        self.assertEqual(lexical.seen, [])

    def test_recorded_budgets_routing_and_frozen_reference(self):
        results = json.loads((ROOT / "results/cascade.json").read_text())
        archive = json.loads((ROOT / "results/risk_controlled.json").read_text())
        self.assertEqual(results["test"], archive["test"])
        self.assertEqual([r["seed"] for r in results["seeds"]], [r["seed"] for r in archive["seeds"]])
        for run, old in zip(results["seeds"], archive["seeds"]):
            self.assertEqual(run["reference_test"], old["arms"]["minilm"]["test"])
            for arms in run["arms"].values():
                for name, arm in arms.items():
                    self.assertEqual(arm["trials"], PLAN["arms"][name])
                    self.assertEqual(len(set(arm["trials"])), 2)
                arm = arms["cascade"]
                if "test" not in arm:
                    continue
                audit = arm["stage_two"]
                self.assertEqual(audit["toxic_newly_blocked"] + audit["non_toxic_newly_blocked"], 0)
                counts = arm["test"]
                blocks = counts["safe_blocked"] + counts["unsafe"] - counts["unsafe_allowed"]
                self.assertEqual(arm["routed_to_review"], blocks + audit["toxic_released"]
                                 + audit["non_toxic_released"])
                self.assertLessEqual(arm["threshold"], run["trials"][arm["candidate"]]["calibration"]["threshold_cap"])
