"""
evaluation/configs.py - Every method and ablation variant that the benchmark evaluates.

The deployed system (core/config.py defaults) is `AVSA` below. Its
hyperparameters were fixed before UCSD Ped1 and the full CUHK Avenue test set
were ever run, so those two benchmarks are held out; UCSD Ped2 was used during
development and is reported as such.

Calibration modes
  online : the first 20 frames of the test clip itself set the kinetic baseline
           (what the live system does on an unseen camera).
  train  : the baseline is the median / MAD of the kinetic index over the
           dataset's official *training* split. No test frame or label is used.
"""
from __future__ import annotations

from typing import Dict, List

FULL = dict(
    type="avsa", epi=True, ent=True, oc_ekd=True, mad=True, peer=True, sem=True,
    fusion="noisy_or", calibration="online", sustain=5,
)


def _v(**overrides) -> dict:
    cfg = dict(FULL)
    cfg.update(overrides)
    return cfg


# Classical training-free baselines computed from the same frames.
BASELINES: Dict[str, dict] = {
    "MOG2 foreground ratio": dict(type="mog2"),
    "Farneback Q75": dict(type="farneback_q75"),
    "Farneback P99": dict(type="farneback_p99"),
}

MAIN: Dict[str, dict] = {
    "Linear fusion (v1)": _v(epi=False, ent=False, oc_ekd=False, mad=False, peer=False, sem=False, fusion="linear"),
    "AVSA motion-only": _v(sem=False),
    "AVSA": _v(),
    "AVSA motion-only (train-calibrated)": _v(sem=False, calibration="train"),
    "AVSA (train-calibrated)": _v(calibration="train"),
}

# Leave-one-out ablations of the deployed configuration.
ABLATIONS: Dict[str, dict] = {
    "w/o OC-EKD": _v(oc_ekd=False),
    "w/o MoL reliability": _v(epi=False),
    "w/o spatial-peer z": _v(peer=False),
    "w/o median-MAD": _v(mad=False),
    "w/o directional entropy": _v(ent=False),
    "w/o semantic prior": _v(sem=False),
    "w/o Noisy-OR (linear)": _v(fusion="linear"),
    # Post-hoc reduced variant: the modules that the ablation shows do not help are removed.
    "AVSA-core (no OC-EKD, no MoL)": _v(oc_ekd=False, epi=False),
}

# Persistence sweep for the event-level operating point (K=5 is the deployed value).
PERSISTENCE: Dict[str, dict] = {f"K={k}": _v(sustain=k) for k in (1, 3, 8)}


def all_methods(include_ablations: bool = True) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    out.update(BASELINES)
    out.update(MAIN)
    if include_ablations:
        out.update(ABLATIONS)
        out.update(PERSISTENCE)
    return out


MAIN_TABLE_ORDER: List[str] = list(BASELINES) + list(MAIN)
ABLATION_ORDER: List[str] = ["AVSA"] + list(ABLATIONS)
