"""CAFA weighted F-max (information-accretion weighted).

This mirrors the official CAFA evaluation closely enough for local CV:
  * precision is averaged only over proteins that have >=1 prediction at t
  * recall is averaged over all proteins that have >=1 true annotation
  * each term f contributes its information-accretion weight ia(f)
Set ia to all-ones to get the plain (unweighted) F-max.

Operates on dense arrays for a single aspect:
  y_true  : [N, V] binary  (already DAG-propagated)
  y_score : [N, V] float in [0,1] (already DAG-propagated)
  ia      : [V]    float weights
"""
import numpy as np


def weighted_fmax(y_true, y_score, ia=None, thresholds=None, return_curve=False):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    V = y_true.shape[1]
    if ia is None:
        ia = np.ones(V, dtype=np.float64)
    ia = np.asarray(ia, dtype=np.float64)
    if thresholds is None:
        thresholds = np.round(np.arange(0.01, 1.0, 0.01), 2)

    w_true = y_true * ia                       # [N, V]
    t_w = w_true.sum(axis=1)                    # weighted size of each true set
    n_truth = int((t_w > 0).sum())              # proteins with annotations (recall denom)
    if n_truth == 0:
        return (0.0, 0.0, []) if return_curve else 0.0

    best_f, best_t = 0.0, 0.0
    curve = []
    for t in thresholds:
        pred = (y_score >= t)
        pp_w = (pred * ia).sum(axis=1)          # weighted size of predicted set
        tp_w = (pred * w_true).sum(axis=1)      # weighted intersection

        has_pred = pp_w > 0
        m = int(has_pred.sum())
        if m == 0:
            curve.append((float(t), 0.0, 0.0, 0.0))
            continue

        pr = (tp_w[has_pred] / pp_w[has_pred]).sum() / m
        rc = (tp_w[t_w > 0] / t_w[t_w > 0]).sum() / n_truth
        f = 0.0 if (pr + rc) == 0 else 2 * pr * rc / (pr + rc)
        curve.append((float(t), float(pr), float(rc), float(f)))
        if f > best_f:
            best_f, best_t = f, float(t)

    if return_curve:
        return best_f, best_t, curve
    return best_f
