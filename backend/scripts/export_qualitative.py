"""
scripts/export_qualitative.py - Save the frames shown in the paper's qualitative figure.

For each chosen (dataset, clip, frame) the deployed AVSA configuration is run
from the start of the clip up to that frame, and the input frame, detections,
flow magnitude, anomaly map and official mask are written to
results/qualitative/<dataset>_<clip>_<frame>.npz.

Usage (from backend/):  python scripts/export_qualitative.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from agents.motion_agent import MotionAgent, MotionResult  # noqa: E402
from agents.vision_agent import VisionAgent  # noqa: E402
from evaluation.configs import MAIN  # noqa: E402
from evaluation.datasets import load_clips  # noqa: E402
from scripts.run_benchmarks import FlowExtractor, MethodState, set_seed  # noqa: E402

# (dataset, clip, frame index). Chosen as one typical detection per dataset plus one failure case.
SAMPLES = [
    ("ped2", "Test004", 105),
    ("ped1", "Test003", 110),
    ("avenue", "Test03", 315),
    ("ped2", "Test012", 135),
]
OUT = BACKEND / "results" / "qualitative"


def main() -> None:
    set_seed()
    OUT.mkdir(parents=True, exist_ok=True)
    vision = VisionAgent()
    flow_ex = FlowExtractor()
    for dataset, clip_name, target in SAMPLES:
        clip = next(c for c in load_clips(dataset, "Test") if c.name == clip_name)
        flow_ex.reset()
        motion = MotionAgent(force_farneback=True)
        state = MethodState("AVSA", MAIN["AVSA"], None)
        for idx, frame in enumerate(clip.frames()):
            det = vision.detect(frame, idx, annotate=False)
            raft = flow_ex(frame)
            mr = MotionResult(frame_idx=idx, backend="sea_raft") if raft is None else motion._compute_result(
                raft[0], idx, "sea_raft", sigma_mol=raft[1], compute_vis=False)
            br = state.behavior.analyse(det, mr, idx)
            rr = state.reasoning.evaluate(det, mr, br, idx, baseline_mean=state.behavior._baseline_mean,
                                          baseline_std=state.behavior._baseline_std)
            if idx == target:
                boxes = np.array([d.bbox + [d.class_id, d.confidence] for d in det.detections], dtype=np.float32).reshape(-1, 6)
                np.savez_compressed(
                    OUT / f"{dataset}_{clip_name}_{target}.npz",
                    frame_rgb=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    flow_mag=mr.magnitude_map,
                    anomaly_map=br.anomaly_map,
                    gt_mask=clip.mask(idx) if clip.mask is not None else np.zeros(frame.shape[:2], dtype=np.uint8),
                    boxes=boxes,
                    threat_score=rr.threat_score,
                    gt_label=int(clip.gt[idx]),
                )
                print(f"  {dataset}/{clip_name} frame {target}: score={rr.threat_score:.3f} gt={int(clip.gt[idx])} dets={len(det.detections)}")
                break


if __name__ == "__main__":
    main()
