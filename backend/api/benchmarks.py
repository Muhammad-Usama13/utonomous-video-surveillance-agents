"""
api/benchmarks.py - Read-only access to the published benchmark results, plus
tools that let a user check them:

  GET  /api/benchmarks                          all result files, as produced by scripts/run_benchmarks.py
  GET  /api/benchmarks/{dataset}/clips/{clip}   per-frame scores and ground truth for one test clip
  GET  /api/benchmarks/{dataset}/verify         recompute every metric from the stored per-frame scores
  POST /api/benchmarks/{dataset}/clips/{clip}/rerun   run the models again on one clip and compare
  GET  /api/benchmarks/jobs/{job_id}            progress / result of a rerun
  POST /api/benchmarks/{dataset}/clips/{clip}/live    open the clip in the live analysis player
  GET  /api/benchmarks/reports                  language-model reports and verifier outcomes

Nothing in this module contains a result value; every number is read from
backend/results/ or recomputed.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException

from core.config import settings
from evaluation import metrics as M
from evaluation.datasets import DATASET_INFO, available_datasets, load_clips

router = APIRouter(prefix="/api/benchmarks", tags=["benchmarks"])

RESULTS = Path(__file__).resolve().parent.parent / "results"
_JOBS: Dict[str, dict] = {}
_start_live_session: Optional[Callable] = None


def register_live_session_starter(fn: Callable) -> None:
    """main.py injects the coroutine that creates a session and starts the pipeline."""
    global _start_live_session
    _start_live_session = fn


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _check_dataset(dataset: str) -> None:
    if dataset not in DATASET_INFO:
        raise HTTPException(404, f"Unknown dataset '{dataset}'")


def _load_scores(dataset: str):
    path = RESULTS / "scores" / f"{dataset}.npz"
    if not path.exists():
        raise HTTPException(404, f"No stored scores for '{dataset}'. Run scripts/run_benchmarks.py first.")
    return np.load(path, allow_pickle=False)


@router.get("")
async def list_benchmarks():
    datasets = {}
    for key in DATASET_INFO:
        main = _read_json(RESULTS / "benchmarks" / f"{key}.json")
        if main is None:
            continue
        datasets[key] = {
            "k1": main,
            "k3": _read_json(RESULTS / "benchmarks" / f"{key}_k3.json"),
        }
    robustness = {}
    rob_dir = RESULTS / "robustness"
    if rob_dir.exists():
        for f in sorted(rob_dir.glob("*.json")):
            data = _read_json(f)
            if data:
                robustness[f.stem] = {
                    "dataset": data["dataset"],
                    "perturbation": data["perturbation"],
                    "mean_flow_reliability": data.get("mean_flow_reliability"),
                    "methods": {n: {"micro_auroc": m["micro_auroc"], "micro_auroc_ci95": m["micro_auroc_ci95"]} for n, m in data["methods"].items()},
                }
    return {
        "datasets": datasets,
        "robustness": robustness,
        "report_audit": _read_json(RESULTS / "report_audit" / "summary.json"),
        "data_available": available_datasets(),
        "deployed_settings": {
            "frame_skip": settings.FRAME_SKIP,
            "sustain_frames": settings.SUSTAIN_PERSISTENCE_FRAMES,
            "detector": settings.YOLO_MODEL,
            "detector_confidence": settings.CONFIDENCE_THRESHOLD,
            "flow_max_width": settings.FLOW_MAX_WIDTH,
            "fusion": settings.FUSION_MODE,
        },
    }


@router.get("/reports")
async def list_reports(limit: int = 300):
    reports = _read_json(RESULTS / "report_audit" / "reports.json") or []
    return [
        {
            "dataset": r["dataset"], "clip": r["clip"], "frame": r["frame"],
            "gt_anomalous": r["gt_anomalous"], "context": r["context"], "report": r["report"],
            "verifier_pass": r["verifier_pass"], "violations": r["violations"],
            "independent_count_error": r.get("independent_count_error", False),
        }
        for r in reports[:limit]
    ]


@router.get("/jobs/{job_id}")
async def job_status(job_id: str):
    job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job")
    return job


@router.get("/{dataset}/clips/{clip}")
async def clip_scores(dataset: str, clip: str):
    _check_dataset(dataset)
    data = _load_scores(dataset)
    names = [str(n) for n in data["clip_names"]]
    if clip not in names:
        raise HTTPException(404, f"Unknown clip '{clip}'")
    sel = data["clip_index"] == names.index(clip)
    gt = data["gt"][sel].astype(int)
    methods = {}
    for key in data.files:
        if key.startswith("scores::"):
            sc = data[key][sel]
            auc = M.roc_curve(gt, sc)[2]
            methods[key[8:]] = {
                "scores": [round(float(x), 4) for x in sc],
                "auroc": None if np.isnan(auc) else round(float(auc), 4),
            }
    return {"dataset": dataset, "clip": clip, "gt": gt.tolist(), "events": M.gt_events(gt), "methods": methods}


@router.get("/{dataset}/verify")
async def verify_dataset(dataset: str):
    """Recompute AUROC / AP from the stored per-frame scores and compare with the published JSON."""
    _check_dataset(dataset)
    published = _read_json(RESULTS / "benchmarks" / f"{dataset}.json")
    if published is None:
        raise HTTPException(404, f"No published results for '{dataset}'")
    data = _load_scores(dataset)
    gt = data["gt"].astype(int)
    rows = []
    for name, pub in published["methods"].items():
        key = f"scores::{name}"
        if key not in data.files:
            continue
        sc = data[key]
        auc = M.roc_curve(gt, sc)[2]
        ap = M.pr_curve(gt, sc)[2]
        rows.append({
            "method": name,
            "published_auroc": pub["micro_auroc"],
            "recomputed_auroc": round(float(auc), 4),
            "published_ap": pub["average_precision"],
            "recomputed_ap": round(float(ap), 4),
            "match": abs(auc - pub["micro_auroc"]) < 5e-4 and abs(ap - pub["average_precision"]) < 5e-4,
        })
    return {
        "dataset": dataset,
        "frames": int(gt.size),
        "anomalous_frames": int(gt.sum()),
        "all_match": all(r["match"] for r in rows),
        "rows": rows,
    }


# ── Re-running a clip through the models ─────────────────────────────────────

def _rerun_clip_blocking(job: dict, dataset: str, clip_name: str) -> None:
    from evaluation.configs import MAIN
    from scripts.run_benchmarks import FlowExtractor, MethodState, set_seed
    from agents.motion_agent import MotionAgent, MotionResult
    from agents.vision_agent import VisionAgent

    try:
        set_seed()
        clip = next(c for c in load_clips(dataset, "Test") if c.name == clip_name)
        vision = VisionAgent(model_size=settings.YOLO_MODEL)
        flow_ex = FlowExtractor()
        motion = MotionAgent(force_farneback=True)
        state = MethodState("AVSA", MAIN["AVSA"], None)
        scores = []
        for idx, frame in enumerate(clip.frames()):
            det = vision.detect(frame, idx, annotate=False)
            raft = flow_ex(frame)
            if raft is None:
                mr = MotionResult(frame_idx=idx, backend="sea_raft")
            else:
                mr = motion._compute_result(raft[0], idx, "sea_raft", sigma_mol=raft[1], compute_vis=False)
            br = state.behavior.analyse(det, mr, idx)
            rr = state.reasoning.evaluate(det, mr, br, idx, baseline_mean=state.behavior._baseline_mean,
                                          baseline_std=state.behavior._baseline_std)
            scores.append(float(rr.threat_score))
            job["progress"] = round((idx + 1) / max(clip.n_frames, 1), 3)

        fresh = np.asarray(scores, dtype=np.float64)
        gt = clip.gt[: fresh.size]
        auc = M.roc_curve(gt, fresh)[2]
        stored = _load_scores(dataset)
        names = [str(n) for n in stored["clip_names"]]
        sel = stored["clip_index"] == names.index(clip_name)
        old = stored["scores::AVSA"][sel].astype(np.float64)
        old_auc = M.roc_curve(gt, old)[2]
        same_len = old.size == fresh.size
        max_diff = float(np.max(np.abs(old - fresh))) if same_len else None
        mean_diff = float(np.mean(np.abs(old - fresh))) if same_len else None
        auc_gap = abs(auc - old_auc) if not (np.isnan(auc) or np.isnan(old_auc)) else 0.0
        job.update(
            status="done", progress=1.0,
            result={
                "frames": int(fresh.size),
                "rerun_scores": [round(float(x), 4) for x in fresh],
                "rerun_auroc": None if np.isnan(auc) else round(float(auc), 4),
                "published_auroc": None if np.isnan(old_auc) else round(float(old_auc), 4),
                "max_abs_score_difference": None if max_diff is None else round(max_diff, 4),
                "mean_abs_score_difference": None if mean_diff is None else round(mean_diff, 4),
                # The detector runs in half precision, so confidences move slightly between runs.
                "reproduced": same_len and mean_diff < 0.01 and auc_gap < 0.01,
            },
        )
    except Exception as e:  # surfaced to the UI
        job.update(status="error", error=str(e))


@router.post("/{dataset}/clips/{clip}/rerun")
async def rerun_clip(dataset: str, clip: str):
    _check_dataset(dataset)
    if not available_datasets().get(dataset):
        raise HTTPException(400, f"Dataset '{dataset}' is not on disk. Run scripts/download_datasets.sh.")
    if any(j["status"] == "running" for j in _JOBS.values()):
        raise HTTPException(409, "Another re-run is in progress.")
    job_id = uuid.uuid4().hex[:12]
    job = {"job_id": job_id, "dataset": dataset, "clip": clip, "status": "running", "progress": 0.0}
    _JOBS[job_id] = job
    asyncio.get_event_loop().run_in_executor(None, _rerun_clip_blocking, job, dataset, clip)
    return job


# ── Opening a benchmark clip in the live player ──────────────────────────────

def _clip_to_mp4(dataset: str, clip_name: str, dst: Path) -> None:
    clip = next((c for c in load_clips(dataset, "Test") if c.name == clip_name), None)
    if clip is None:
        raise FileNotFoundError(clip_name)
    fps = DATASET_INFO[dataset]["fps"]
    raw = dst.with_suffix(".raw.mp4")
    writer = None
    for frame in clip.frames():
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(frame)
    if writer is not None:
        writer.release()
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", "-loglevel", "error", str(dst)],
            check=True, timeout=300,
        )
        raw.unlink(missing_ok=True)
    else:
        raw.rename(dst)


@router.post("/{dataset}/clips/{clip}/live")
async def open_clip_live(dataset: str, clip: str):
    _check_dataset(dataset)
    if not available_datasets().get(dataset):
        raise HTTPException(400, f"Dataset '{dataset}' is not on disk. Run scripts/download_datasets.sh.")
    if _start_live_session is None:
        raise HTTPException(503, "Live sessions are not available.")
    session_id = str(uuid.uuid4())
    name = f"{DATASET_INFO[dataset]['title']} {clip}"
    dst = Path(settings.UPLOAD_DIR) / f"{session_id}_{dataset}_{clip}.mp4"
    try:
        await asyncio.get_event_loop().run_in_executor(None, _clip_to_mp4, dataset, clip, dst)
    except FileNotFoundError:
        raise HTTPException(404, f"Unknown clip '{clip}'")
    await _start_live_session(session_id, dst, name)
    return {"session_id": session_id, "video_name": name}
