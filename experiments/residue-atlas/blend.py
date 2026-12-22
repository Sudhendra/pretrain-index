"""Exploratory late fusion selected on the validation split, before test scoring."""

import numpy as np


def combine(linear, hybrid, hybrid_weight, window):
    """A convex mixture, optionally averaged over a short window within one chain."""
    if not 0 <= hybrid_weight <= 1 or window not in (1, 3, 5, 9):
        raise ValueError("invalid blend settings")
    scores = (1 - hybrid_weight) * linear + hybrid_weight * hybrid
    if window == 1:
        return scores
    weights = np.ones(window)
    return np.convolve(scores, weights, "same") / np.convolve(
        np.ones_like(scores), weights, "same"
    )


def choose(val, predictions, metric):
    if not val or any(r["split"] != "val" for r in val):
        raise ValueError("fusion requires validation rows only")
    linear = predictions["linear"]
    hybrid = predictions["hybrid"]
    best = {}
    for window in (1, 3, 5, 9):
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            values = {
                r["pdb"]: combine(linear[r["pdb"]], hybrid[r["pdb"]], alpha, window)
                for r in val
            }
            score = metric(val, values)
            key = (
                "smooth_linear"
                if alpha == 0
                else "smooth_hybrid"
                if alpha == 1
                else "blend"
            )
            if key not in best or best[key]["val_ap"] < score:
                best[key] = dict(hybrid_weight=alpha, window=window, val_ap=score)
    return best
