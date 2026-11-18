"""
evaluation/metrics.py - Metrics used by every benchmark script.

All functions are plain NumPy so results do not depend on a particular
scikit-learn version. Conventions:

* Frame-level AUROC is computed on the concatenation of all test frames of a
  dataset ("micro"), which is the protocol used by the UCSD Ped and CUHK Avenue
  literature. A macro average over clips that contain both classes is reported
  as a secondary number.
* Pixel-wise AUROC / AP score every pixel of every frame against the official
  mask. This is NOT the 40%-overlap "pixel-level criterion" of Mahadevan et
  al.; the two must not be compared.
* Event-level metrics count alerts, which is what an operator experiences.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


def roc_curve(gt: Sequence[int], scores: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (fpr, tpr, auc). AUC is NaN when only one class is present."""
    gt = np.asarray(gt, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(gt.sum())
    n_neg = int(gt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), float("nan")

    order = np.argsort(-scores, kind="mergesort")
    gt_s, sc_s = gt[order], scores[order]
    thr_idx = np.r_[np.where(np.diff(sc_s))[0], gt_s.size - 1]
    tps = np.cumsum(gt_s)[thr_idx]
    fps = (1 + thr_idx) - tps
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    return fpr, tpr, _trapz(tpr, fpr)


def pr_curve(gt: Sequence[int], scores: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (recall, precision, average_precision). AP is NaN for one-class input."""
    gt = np.asarray(gt, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(gt.sum())
    if n_pos == 0 or n_pos == gt.size:
        return np.array([0.0, 1.0]), np.array([1.0, 1.0]), float("nan")

    order = np.argsort(-scores, kind="mergesort")
    gt_s, sc_s = gt[order], scores[order]
    thr_idx = np.r_[np.where(np.diff(sc_s))[0], gt_s.size - 1]
    tps = np.cumsum(gt_s)[thr_idx]
    fps = (1 + thr_idx) - tps
    rec = tps / n_pos
    prec = tps / np.maximum(tps + fps, 1)
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    return np.r_[0.0, rec], np.r_[1.0, prec], ap


def equal_error_rate(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """EER: the point on the ROC curve where FPR equals the miss rate."""
    fnr = 1.0 - tpr
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def bootstrap_auc_ci(
    gt: Sequence[int],
    scores: Sequence[float],
    clip_ids: Sequence[int],
    n_boot: int = 1000,
    seed: int = 0,
) -> Tuple[float, float]:
    """95% confidence interval of the micro AUROC, resampling whole clips.

    Frames inside a clip are strongly correlated, so the clip (not the frame)
    is the resampling unit.
    """
    gt = np.asarray(gt)
    scores = np.asarray(scores)
    clip_ids = np.asarray(clip_ids)
    uniq = np.unique(clip_ids)
    idx_by_clip = {c: np.where(clip_ids == c)[0] for c in uniq}
    rng = np.random.RandomState(seed)
    vals: List[float] = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_clip[c] for c in pick])
        auc = roc_curve(gt[idx], scores[idx])[2]
        if not np.isnan(auc):
            vals.append(auc)
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_auc_delta(
    gt: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    clip_ids: Sequence[int],
    n_boot: int = 1000,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """AUROC(a) - AUROC(b) with a 95% interval; both methods see the same resampled clips."""
    gt = np.asarray(gt)
    a = np.asarray(scores_a)
    b = np.asarray(scores_b)
    clip_ids = np.asarray(clip_ids)
    uniq = np.unique(clip_ids)
    idx_by_clip = {c: np.where(clip_ids == c)[0] for c in uniq}
    rng = np.random.RandomState(seed)
    deltas: List[float] = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([idx_by_clip[c] for c in pick])
        da = roc_curve(gt[idx], a[idx])[2]
        db = roc_curve(gt[idx], b[idx])[2]
        if not (np.isnan(da) or np.isnan(db)):
            deltas.append(da - db)
    point = roc_curve(gt, a)[2] - roc_curve(gt, b)[2]
    return float(point), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


class PixelHistogram:
    """Streaming pixel-wise ROC / PR accumulator with fixed score bins.

    Scores must lie in [0, 1]. Memory is constant regardless of pixel count.
    """

    def __init__(self, n_bins: int = 1000):
        self.n_bins = int(n_bins)
        self.pos = np.zeros(self.n_bins + 1, dtype=np.int64)
        self.neg = np.zeros(self.n_bins + 1, dtype=np.int64)

    def update(self, score_map: np.ndarray, gt_mask: np.ndarray) -> None:
        q = np.clip((np.asarray(score_map, dtype=np.float32) * self.n_bins).astype(np.int32), 0, self.n_bins).ravel()
        m = (np.asarray(gt_mask) > 0).ravel()
        self.pos += np.bincount(q[m], minlength=self.n_bins + 1)
        self.neg += np.bincount(q[~m], minlength=self.n_bins + 1)

    def compute(self) -> Dict[str, float]:
        n_pos, n_neg = int(self.pos.sum()), int(self.neg.sum())
        if n_pos == 0 or n_neg == 0:
            return {"pixel_auroc": float("nan"), "pixel_ap": float("nan"), "n_pos_px": n_pos, "n_neg_px": n_neg}
        tp = np.cumsum(self.pos[::-1])
        fp = np.cumsum(self.neg[::-1])
        tpr = np.r_[0.0, tp / n_pos]
        fpr = np.r_[0.0, fp / n_neg]
        rec = tp / n_pos
        prec = tp / np.maximum(tp + fp, 1)
        ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
        return {
            "pixel_auroc": round(_trapz(tpr, fpr), 4),
            "pixel_ap": round(ap, 4),
            "n_pos_px": n_pos,
            "n_neg_px": n_neg,
        }


def gt_events(gt: Sequence[int]) -> List[Tuple[int, int]]:
    """Contiguous runs of anomalous frames as inclusive (start, end) index pairs."""
    gt = np.asarray(gt, dtype=np.int64)
    events: List[Tuple[int, int]] = []
    start = None
    for i, v in enumerate(gt):
        if v and start is None:
            start = i
        elif not v and start is not None:
            events.append((start, i - 1))
            start = None
    if start is not None:
        events.append((start, gt.size - 1))
    return events


def event_metrics(gt: Sequence[int], alert_frames: Sequence[int]) -> Dict[str, float]:
    """Operator-facing alert statistics for one clip.

    An event counts as detected when at least one alert fires inside it. An
    alert that fires on a frame labelled normal is a false alert.
    """
    gt = np.asarray(gt, dtype=np.int64)
    events = gt_events(gt)
    alerts = sorted(int(a) for a in alert_frames)
    detected = 0
    delays: List[int] = []
    for s, e in events:
        inside = [a for a in alerts if s <= a <= e]
        if inside:
            detected += 1
            delays.append(inside[0] - s)
    false_alerts = sum(1 for a in alerts if gt[a] == 0)
    return {
        "n_events": len(events),
        "events_detected": detected,
        "false_alerts": false_alerts,
        "n_alerts": len(alerts),
        "n_normal_frames": int((gt == 0).sum()),
        "delays": delays,
    }
