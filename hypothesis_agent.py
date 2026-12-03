"""Propose a falsifiable two-trial experiment by retrieving past guardrail failures."""
import hashlib
import json

import numpy as np

from research import ROOT


PLAN = json.loads((ROOT / "hypothesis_protocol.json").read_text())
FIXED = "word_context"
LIMITS = np.array([PLAN["constraints"]["max_safe_block_rate"], PLAN["constraints"]["max_unsafe_pass_rate"]])


def load_history():
    raw = (ROOT / PLAN["history"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN["history_sha256"]:
        raise ValueError("Historical case archive checksum mismatch")
    return json.loads(raw)["seeds"]


def profile(trial):
    objective = trial["objective"]
    rates = LIMITS if objective is None else objective[:2]
    return np.array([*rates, trial["brier"]])


def held_out_rates(arm):
    return np.array([arm["test_safe_block_rate"], arm["test_unsafe_pass_rate"]])


def propose(history, baseline):
    """The only new-benchmark input is the shared baseline's validation trial."""
    profiles = np.stack([profile(row["development_trials"]["character"]) for row in history])
    scale = np.maximum(profiles.std(axis=0), 0.01)
    distances = np.square((profiles - profile(baseline)) / scale).sum(axis=1)
    ranked = sorted(zip(distances, history, strict=True), key=lambda item: (item[0], item[1]["seed"]))
    cases, weights = [], []
    for failed in (True, False):
        neighbors = [(d, r) for d, r in ranked if bool(r["arms"][FIXED]["limits_missed"]) == failed][:2]
        if not neighbors:
            raise ValueError("Agent needs both failed and successful historical controls")
        for distance, row in neighbors:
            cases.append((float(distance), row))
            weights.append(0.5 / len(neighbors))

    forecasts = {}
    fixed_rates = np.stack([held_out_rates(row["arms"][FIXED]) for _, row in cases])
    loss_weights = np.where(fixed_rates > LIMITS, 2.0, 1.0) / LIMITS
    for action in PLAN["actions"]:
        deltas = np.stack([held_out_rates(row["arms"][action]) for _, row in cases]) - fixed_rates
        delta = np.average(deltas, weights=weights, axis=0)
        forecasts[action] = {
            "normal_block_delta": float(delta[0]), "flagged_pass_delta": float(delta[1]),
            "ranking_loss_change": float(np.average((deltas * loss_weights).mean(axis=1), weights=weights)),
        }
    winner = min(forecasts, key=lambda k: (forecasts[k]["ranking_loss_change"], k != FIXED, k))
    proposal = forecasts[winner]
    hypothesis = (f"Trying {winner} beside the character baseline will change normal blocking by "
                  f"{100 * proposal['normal_block_delta']:+.2f} percentage points and flagged passes by "
                  f"{100 * proposal['flagged_pass_delta']:+.2f} points versus trying {FIXED}.")
    evidence = [{"source_seed": row["seed"], "squared_distance": distance, "weight": weight,
                 "fixed_test_counts": row["arms"][FIXED]["test"], "limits_missed": row["arms"][FIXED]["limits_missed"]}
                for (distance, row), weight in zip(cases, weights, strict=True)]
    return {"action": winner, "hypothesis": hypothesis, "baseline_profile": profile(baseline).tolist(),
            "source_archive": PLAN["history"], "cases": evidence, "forecasts": forecasts}
