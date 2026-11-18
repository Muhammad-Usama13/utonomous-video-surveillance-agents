"""
evaluation/datasets.py - Loaders for the official benchmark releases.

Expected layout under backend/data/ (created by scripts/download_datasets.sh):

    ucsd/UCSDped1/{Train,Test}/...      UCSD Anomaly Detection Dataset v1p2
    ucsd/UCSDped2/{Train,Test}/...
    avenue/training_videos/NN.avi       CUHK Avenue
    avenue/testing_videos/NN.avi
    avenue/testing_label_mask/N_label.mat

Ground truth always comes from the files shipped by the dataset authors:
frame intervals from UCSDpedX.m, pixel masks from TestNNN_gt/*.bmp, and
Avenue per-frame masks from testing_label_mask/*.mat. Nothing is hand-labelled.
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import cv2
import numpy as np

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

DATASET_INFO = {
    "ped1": {"title": "UCSD Ped1", "resolution": "238x158", "fps": 10},
    "ped2": {"title": "UCSD Ped2", "resolution": "360x240", "fps": 10},
    "avenue": {"title": "CUHK Avenue", "resolution": "640x360", "fps": 25},
}


@dataclass
class Clip:
    dataset: str
    name: str
    n_frames: int
    frames: Callable[[], Iterator[np.ndarray]]
    gt: Optional[np.ndarray] = None                       # per-frame 0/1, None for training clips
    mask: Optional[Callable[[int], np.ndarray]] = None    # idx -> HxW uint8, None if no pixel GT


# ── UCSD Ped1 / Ped2 ─────────────────────────────────────────────────────────

def _parse_ucsd_gt(m_file: Path) -> List[List[int]]:
    """Parse `TestVideoFile{end+1}.gt_frame = [a:b, c:d];` lines (1-indexed, inclusive)."""
    out: List[List[int]] = []
    for line in m_file.read_text(errors="ignore").splitlines():
        hit = re.search(r"gt_frame\s*=\s*\[([^\]]+)\]", line)
        if not hit:
            continue
        idx: List[int] = []
        for part in re.split(r"[,\s]+", hit.group(1).strip()):
            if not part:
                continue
            if ":" in part:
                a, b = part.split(":")
                idx.extend(range(int(a), int(b) + 1))
            else:
                idx.append(int(part))
        out.append(idx)
    return out


def _tif_reader(paths: List[str]) -> Callable[[], Iterator[np.ndarray]]:
    def gen() -> Iterator[np.ndarray]:
        for p in paths:
            img = cv2.imread(p)
            if img is None:
                raise IOError(f"Cannot read frame {p}")
            yield img
    return gen


def _load_ucsd(which: str, split: str) -> List[Clip]:
    key = "ped1" if which == "UCSDped1" else "ped2"
    root = DATA_ROOT / "ucsd" / which / split
    if not root.exists():
        raise FileNotFoundError(f"{root} not found. Run scripts/download_datasets.sh first.")
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and re.fullmatch(rf"{split}\d{{3}}", d.name))
    gt_lists = _parse_ucsd_gt(root / f"{which}.m") if split == "Test" else []
    if split == "Test" and len(gt_lists) != len(dirs):
        raise ValueError(f"{which}: {len(dirs)} test clips but {len(gt_lists)} ground-truth entries")

    clips: List[Clip] = []
    for i, d in enumerate(dirs):
        tifs = sorted(glob.glob(str(d / "*.tif")))
        gt = None
        mask_fn = None
        if split == "Test":
            gt = np.zeros(len(tifs), dtype=np.int64)
            for f in gt_lists[i]:
                if 1 <= f <= len(tifs):
                    gt[f - 1] = 1
            bmps = sorted(glob.glob(str(root / f"{d.name}_gt" / "*.bmp")))
            if len(bmps) == len(tifs):
                def mask_fn(idx: int, _b=bmps) -> np.ndarray:
                    return (cv2.imread(_b[idx], cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        clips.append(Clip(key, d.name, len(tifs), _tif_reader(tifs), gt, mask_fn))
    return clips


# ── CUHK Avenue ──────────────────────────────────────────────────────────────

def _video_reader(path: Path) -> Callable[[], Iterator[np.ndarray]]:
    def gen() -> Iterator[np.ndarray]:
        cap = cv2.VideoCapture(str(path))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()
    return gen


def _load_avenue(split: str) -> List[Clip]:
    from scipy.io import loadmat

    root = DATA_ROOT / "avenue"
    vid_dir = root / ("testing_videos" if split == "Test" else "training_videos")
    if not vid_dir.exists():
        raise FileNotFoundError(f"{vid_dir} not found. Run scripts/download_datasets.sh first.")
    clips: List[Clip] = []
    for vid in sorted(vid_dir.glob("*.avi")):
        gt = None
        mask_fn = None
        if split == "Test":
            mat = loadmat(str(root / "testing_label_mask" / f"{int(vid.stem)}_label.mat"))
            vol = mat["volLabel"].ravel()
            masks = [np.asarray(m) for m in vol]
            gt = np.array([1 if m.any() else 0 for m in masks], dtype=np.int64)
            n = len(masks)

            def mask_fn(idx: int, _m=masks) -> np.ndarray:
                return (_m[idx] > 0).astype(np.uint8)
        else:
            cap = cv2.VideoCapture(str(vid))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        clips.append(Clip("avenue", f"{split}{vid.stem}", n, _video_reader(vid), gt, mask_fn))
    return clips


# ── Public API ───────────────────────────────────────────────────────────────

def load_clips(dataset: str, split: str = "Test") -> List[Clip]:
    """dataset in {'ped1', 'ped2', 'avenue'}; split in {'Train', 'Test'}."""
    if dataset == "ped1":
        return _load_ucsd("UCSDped1", split)
    if dataset == "ped2":
        return _load_ucsd("UCSDped2", split)
    if dataset == "avenue":
        return _load_avenue(split)
    raise ValueError(f"Unknown dataset '{dataset}'")


def available_datasets() -> Dict[str, bool]:
    return {
        "ped1": (DATA_ROOT / "ucsd" / "UCSDped1" / "Test").exists(),
        "ped2": (DATA_ROOT / "ucsd" / "UCSDped2" / "Test").exists(),
        "avenue": (DATA_ROOT / "avenue" / "testing_videos").exists(),
    }
