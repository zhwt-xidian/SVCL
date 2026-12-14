"""Tie-aware open-set metrics and reference-distance groups."""
import numpy as np


BINS = 5


def metrics(pred, score, yt):
    """Tie-aware OSCR and AUROC; first len(yt) entries are known test pixels."""
    n = len(yt)
    pred, score = np.asarray(pred), np.asarray(score)
    if n == 0 or len(score) <= n or len(pred) != len(score) or not np.isfinite(score).all():
        raise ValueError("Both known and out-of-legend test pixels are required")
    correct = pred[:n] == yt
    order = np.argsort(-score, kind="stable")
    s = score[order]
    last = np.r_[s[1:] != s[:-1], True]
    known = np.r_[np.ones(n), np.zeros(len(score) - n)]
    ccr = np.cumsum(np.r_[correct, np.zeros(len(score) - n)][order]) / n
    tpr = np.cumsum(known[order]) / n
    fpr = np.cumsum(1 - known[order]) / (len(score) - n)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return {
        "known_oa": float(correct.mean()),
        "auroc": float(trap(np.r_[0, tpr[last]], np.r_[0, fpr[last]])),
        "oscr": float(trap(np.r_[0, ccr[last]], np.r_[0, fpr[last]])),
    }


def spectral_angle(cube, query, refs):
    flat = cube.reshape(-1, cube.shape[-1])
    def unit(ids):
        x = np.nan_to_num(flat[ids].astype(np.float64), nan=0., posinf=0., neginf=0.)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    r = unit(refs)
    out = np.empty(len(query))
    for start in range(0, len(query), 8192):
        cos = unit(query[start:start + 8192]) @ r.T
        out[start:start + 8192] = np.degrees(np.arccos(np.clip(cos.max(1), -1, 1)))
    return out


def rank_bins(values):
    order = np.argsort(values, kind='stable')
    bins = np.empty(len(values), dtype=np.int64)
    bins[order] = np.minimum((np.arange(len(values)) * BINS) // len(values), BINS - 1)
    return bins


def exact_fpr_acceptance(score, known_count, target):
    """Expected known acceptance at a point on the empirical FPR curve.

    A tied score group is crossed together at a fraction determined solely by
    its out-of-legend count. At an exact FPR, include any intervening groups
    that consume no additional out-of-legend budget.
    """
    known, outside = score[:known_count], score[known_count:]
    if not len(outside) or not 0 < target < 1:
        raise ValueError("The operating point needs outside scores and 0 < target < 1.")
    budget = target * len(outside)
    index = len(outside) - 1 - min(int(budget), len(outside) - 1)
    cutoff = np.partition(outside, index)[index]
    above = np.count_nonzero(outside > cutoff)
    tied = np.count_nonzero(outside == cutoff)
    fraction = (budget - above) / tied
    if not -1e-12 <= fraction <= 1 + 1e-12:
        raise ValueError(f"Invalid interpolation fraction {fraction}.")
    fraction = min(1.0, max(0.0, fraction))
    acceptance = (known > cutoff).astype(np.float64)
    acceptance[known == cutoff] = fraction
    audit = dict(acceptance_cutoff=float(cutoff), outside_above=int(above),
                 outside_tied=int(tied), acceptance_fraction_at_cutoff=float(fraction),
                 achieved_fpr=float((above + fraction * tied) / len(outside)))
    return acceptance, audit
