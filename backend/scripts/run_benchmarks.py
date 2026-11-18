"""
scripts/run_benchmarks.py - Reproduce every benchmark number reported in the paper.

For each dataset the script streams every test clip once through YOLOv8m and
SEA-RAFT, and feeds the raw detections and flow to every method / ablation
variant in evaluation/configs.py. Nothing is cached in RAM beyond one frame,
so the full CUHK Avenue test set runs on a 16 GB laptop.

Usage (from backend/):
    python scripts/run_benchmarks.py --datasets ped2 ped1 avenue
    python scripts/run_benchmarks.py --datasets ped2 --stride 3 --no-ablations
    python scripts/run_benchmarks.py --datasets ped2 --perturb gaussian_noise_s25

Outputs (backend/results/):
    benchmarks/<dataset>[_k<stride>].json   metrics for every method
    scores/<dataset>[_k<stride>].npz        per-frame scores + ground truth
    incidents/<dataset>.json                telemetry of every alert raised by AVSA
    robustness/<dataset>_<perturbation>.json
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from agents.behavior_agent import BehaviorAgent  # noqa: E402
from agents.motion_agent import MotionAgent, MotionResult  # noqa: E402
from agents.reasoning_agent import ReasoningAgent  # noqa: E402
from agents.report_agent import ReportAgent  # noqa: E402
from agents.vision_agent import VisionAgent  # noqa: E402
from evaluation import metrics as M  # noqa: E402
from evaluation.configs import all_methods  # noqa: E402
from evaluation.datasets import DATASET_INFO, Clip, load_clips  # noqa: E402

RESULTS = BACKEND / "results"
SEED = 0


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timestamp(frame_idx: int, fps: float) -> str:
    sec = int(frame_idx / fps)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


# ── Raw perception (shared by all methods) ───────────────────────────────────

class FlowExtractor:
    """SEA-RAFT forward pass returning flow and the Mixture-of-Laplace std at frame resolution."""

    def __init__(self):
        self.agent = MotionAgent()          # deployed defaults (iters, flow_max_width)
        if self.agent._backend != "sea_raft":
            raise RuntimeError("SEA-RAFT weights not available; benchmarks require the SEA-RAFT backend.")
        self.prev = None

    def reset(self) -> None:
        self.prev = None

    def __call__(self, frame: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        a = self.agent
        h, w = frame.shape[:2]
        ih, iw = a._infer_dimensions(h, w)
        tensor = a._frame_to_tensor(frame, ih, iw)
        if self.prev is None:
            self.prev = tensor
            return None
        with torch.no_grad():
            out = a._model(self.prev, tensor, iters=a.iters, test_mode=True)
        self.prev = tensor
        flow = out["final"].cpu().float().squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)
        sigma, _ = a.compute_mol_uncertainty(out["info"][-1], var_min=a.var_min, var_max=a.var_max, tau_unc=a.tau_unc)
        if flow.shape[:2] != (h, w):
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= w / float(iw)
            flow[..., 1] *= h / float(ih)
            sigma = cv2.resize(sigma, (w, h), interpolation=cv2.INTER_LINEAR)
        return flow, sigma


def farneback(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    ).astype(np.float32)


# ── Synthetic image degradations (robustness study only) ─────────────────────

PERTURBATIONS = ("gaussian_noise_s10", "gaussian_noise_s25", "low_light_035", "camera_jitter_3px")


def perturb_frame(kind: str, frame: np.ndarray, idx: int, rng: np.random.RandomState) -> np.ndarray:
    if kind.startswith("gaussian_noise_s"):
        sigma = float(kind.rsplit("s", 1)[1])
        return np.clip(frame.astype(np.float32) + rng.normal(0.0, sigma, frame.shape), 0, 255).astype(np.uint8)
    if kind == "low_light_035":
        return np.clip(frame.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    if kind == "camera_jitter_3px":
        dx, dy = rng.uniform(-3.0, 3.0, size=2)
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(frame, mat, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
    raise ValueError(f"Unknown perturbation '{kind}'")


# ── Per-method state ─────────────────────────────────────────────────────────

class MethodState:
    def __init__(self, name: str, cfg: dict, baseline: Optional[Tuple[float, float]]):
        self.name, self.cfg = name, cfg
        self.scores: List[float] = []
        self.alerts: List[int] = []
        if cfg["type"] == "avsa":
            self.behavior = BehaviorAgent(
                sustain_frames=cfg["sustain"],
                enable_online_adaptation=True,
                enable_oc_ekd=cfg["oc_ekd"],
                enable_robust_mad=cfg["mad"],
                enable_spatial_peer=cfg["peer"],
                use_ood_trigger=cfg["sem"],
            )
            self.reasoning = ReasoningAgent(fusion_mode=cfg["fusion"], use_entropy=cfg["ent"], use_semantic=cfg["sem"])
            if baseline is not None:
                self.behavior.set_reference_baseline(*baseline)


def train_baseline_key(cfg: dict) -> str:
    return f"epi={int(cfg['epi'])},oc={int(cfg['oc_ekd'])}"


def robust_stats(vals: np.ndarray, use_mad: bool) -> Tuple[float, float]:
    if vals.size == 0:
        return 2.5, 1.0
    if use_mad:
        med = float(np.median(vals))
        return med, max(1.4826 * float(np.median(np.abs(vals - med))), 1.0)
    return float(np.mean(vals)), max(float(np.std(vals)), 1.0)


# ── Training-split calibration ───────────────────────────────────────────────

def calibrate_on_train(dataset: str, vision: VisionAgent, flow_ex: FlowExtractor, stride: int, max_frames_per_clip: int) -> Dict[str, List[float]]:
    """Kinetic index of normal training frames for each (MoL, OC-EKD) combination."""
    vals: Dict[str, List[float]] = {f"epi={e},oc={o}": [] for e in (0, 1) for o in (0, 1)}
    clips = load_clips(dataset, "Train")
    t0 = time.time()
    for clip in clips:
        flow_ex.reset()
        motion = {e: MotionAgent(use_epistemic_damping=bool(e), use_flow_entropy=False, force_farneback=True) for e in (0, 1)}
        beh = {(e, o): BehaviorAgent(enable_oc_ekd=bool(o)) for e in (0, 1) for o in (0, 1)}
        used = 0
        for idx, frame in enumerate(clip.frames()):
            if idx % stride != 0:
                continue
            if used >= max_frames_per_clip:
                break
            used += 1
            out = flow_ex(frame)
            if out is None:
                continue
            det = vision.detect(frame, idx, annotate=False)
            flow, sigma = out
            for e in (0, 1):
                mr = motion[e]._compute_result(flow, idx, "sea_raft", sigma_mol=sigma, compute_vis=False)
                for o in (0, 1):
                    e_t = beh[(e, o)]._extract_kinetics(det, mr)[0]
                    if e_t > 0:
                        vals[f"epi={e},oc={o}"].append(float(e_t))
    n = len(next(iter(vals.values())))
    print(f"  [calibration] {dataset}: {len(clips)} training clips, {n} frames, {time.time() - t0:.0f}s")
    return vals


# ── Test-split evaluation ────────────────────────────────────────────────────

def evaluate_dataset(dataset: str, vision: VisionAgent, flow_ex: FlowExtractor, stride: int, include_ablations: bool,
                     train_frames: int, limit_clips: Optional[int], perturb: Optional[str] = None,
                     only: Optional[List[str]] = None) -> dict:
    info = DATASET_INFO[dataset]
    methods = all_methods(include_ablations)
    if only:
        methods = {n: c for n, c in methods.items() if n in only}
    if perturb:
        # Degraded test frames are never paired with a clean training baseline.
        methods = {n: c for n, c in methods.items() if c.get("calibration") != "train"}
    rng = np.random.RandomState(SEED)
    print(f"\n=== {info['title']}  (stride k={stride}, {len(methods)} methods) ===")

    try:
        train_vals = calibrate_on_train(dataset, vision, flow_ex, stride, train_frames) if not perturb else {}
    except FileNotFoundError as e:
        print(f"  [calibration] training split missing ({e}); skipping train-calibrated methods")
        train_vals = {}
        methods = {n: c for n, c in methods.items() if c.get("calibration") != "train"}
    train_stats = {
        key: {"robust": robust_stats(np.asarray(v, dtype=np.float32), True), "n": len(v)} for key, v in train_vals.items()
    }

    clips = load_clips(dataset, "Test")
    if limit_clips:
        clips = clips[:limit_clips]

    per_method = {name: {"scores": [], "gt": [], "clip": [], "per_clip": {}, "events": [], "px": M.PixelHistogram()} for name in methods}
    timings = {"vision_ms": [], "flow_ms": [], "postproc_ms": []}
    incidents: List[dict] = []
    reliability_vals: List[float] = []
    build_ctx = ReportAgent._build_context
    t_start = time.time()

    for ci, clip in enumerate(clips):
        flow_ex.reset()
        mog2 = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25, detectShadows=False)
        prev_gray = None
        motion_agents = {(e, n): MotionAgent(use_epistemic_damping=e, use_flow_entropy=n, force_farneback=True)
                         for e in (True, False) for n in (True, False)}
        states: Dict[str, MethodState] = {}
        for name, cfg in methods.items():
            base = None
            if cfg.get("calibration") == "train":
                base = robust_stats(np.asarray(train_vals[train_baseline_key(cfg)], dtype=np.float32), cfg["mad"])
            states[name] = MethodState(name, cfg, base)

        gt_eval: List[int] = []
        for idx, frame in enumerate(clip.frames()):
            if idx % stride != 0:
                continue
            gt_eval.append(int(clip.gt[idx]))
            mask = clip.mask(idx) if clip.mask is not None else None
            if perturb:
                frame = perturb_frame(perturb, frame, idx, rng)

            _sync(); t0 = time.perf_counter()
            det = vision.detect(frame, idx, annotate=False)
            _sync(); t1 = time.perf_counter()
            raft = flow_ex(frame)
            _sync(); t2 = time.perf_counter()

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            fb_mag = None
            if prev_gray is not None:
                fb = farneback(prev_gray, gray)
                fb_mag = cv2.cartToPolar(fb[..., 0], fb[..., 1])[0]
            prev_gray = gray
            fg = mog2.apply(frame) > 0

            mres: Dict[Tuple[bool, bool], MotionResult] = {}
            motion_ms = 0.0
            if raft is not None:
                tm0 = time.perf_counter()
                mres[(True, True)] = motion_agents[(True, True)]._compute_result(raft[0], idx, "sea_raft", sigma_mol=raft[1], compute_vis=False)
                motion_ms = (time.perf_counter() - tm0) * 1000.0
            for name, st in states.items():
                cfg = st.cfg
                amap = None
                if cfg["type"] == "mog2":
                    score = float(fg.mean())
                    amap = cv2.GaussianBlur(fg.astype(np.float32), (0, 0), sigmaX=5.0)
                elif cfg["type"] in ("farneback_q75", "farneback_p99"):
                    if fb_mag is None:
                        score = 0.0
                        amap = np.zeros(gray.shape, dtype=np.float32)
                    else:
                        if cfg["type"] == "farneback_q75":
                            valid = fb_mag[fb_mag > 0.5]
                            score = float(np.percentile(valid, 75)) if valid.size else 0.0
                        else:
                            score = float(np.percentile(fb_mag, 99))
                        amap = np.clip(fb_mag / 10.0, 0.0, 1.0)
                else:
                    tp0 = time.perf_counter()
                    key = (cfg["epi"], cfg["ent"])
                    if raft is None:
                        mr = MotionResult(frame_idx=idx, backend="sea_raft")
                    else:
                        if key not in mres:
                            mres[key] = motion_agents[key]._compute_result(raft[0], idx, "sea_raft", sigma_mol=raft[1], compute_vis=False)
                        mr = mres[key]
                    br = st.behavior.analyse(det, mr, idx)
                    rr = st.reasoning.evaluate(det, mr, br, idx, baseline_mean=st.behavior._baseline_mean, baseline_std=st.behavior._baseline_std)
                    score = float(rr.threat_score)
                    amap = br.anomaly_map
                    if rr.should_report:
                        st.alerts.append(len(gt_eval) - 1)
                    if name == "AVSA":
                        timings["postproc_ms"].append((time.perf_counter() - tp0) * 1000.0 + motion_ms)
                        if raft is not None:
                            reliability_vals.append(float(mr.mean_epistemic_reliability))
                        if rr.should_report:
                            ctx = build_ctx(None, _timestamp(idx, info["fps"]), det, mr, br, rr)
                            incidents.append({
                                "dataset": dataset, "clip": clip.name, "frame": idx,
                                "gt_anomalous": int(clip.gt[idx]), "context": ctx,
                            })
                st.scores.append(score)
                if mask is not None and amap is not None:
                    per_method[name]["px"].update(amap, mask)

            if raft is not None:
                timings["vision_ms"].append((t1 - t0) * 1000.0)
                timings["flow_ms"].append((t2 - t1) * 1000.0)

        gt_arr = np.asarray(gt_eval, dtype=np.int64)
        for name, st in states.items():
            pm = per_method[name]
            sc = np.asarray(st.scores, dtype=np.float64)
            pm["scores"].append(sc)
            pm["gt"].append(gt_arr)
            pm["clip"].append(np.full(gt_arr.size, ci, dtype=np.int64))
            auc = M.roc_curve(gt_arr, sc)[2]
            pm["per_clip"][clip.name] = {"frames": int(gt_arr.size), "anomalous_frames": int(gt_arr.sum()),
                                         "auroc": None if np.isnan(auc) else round(auc, 4)}
            if st.cfg["type"] == "avsa":
                pm["events"].append(M.event_metrics(gt_arr, st.alerts))
        done = sum(c.n_frames for c in clips[: ci + 1])
        print(f"  [{ci + 1:2d}/{len(clips)}] {clip.name}: {gt_arr.size} frames ({time.time() - t_start:.0f}s elapsed, {done} total)")

    # ── Aggregate ──
    out_methods = {}
    npz = {}
    for name, pm in per_method.items():
        sc = np.concatenate(pm["scores"])
        gt = np.concatenate(pm["gt"])
        cl = np.concatenate(pm["clip"])
        fpr, tpr, auc = M.roc_curve(gt, sc)
        rec, prec, ap = M.pr_curve(gt, sc)
        lo, hi = M.bootstrap_auc_ci(gt, sc, cl)
        clip_aucs = [v["auroc"] for v in pm["per_clip"].values() if v["auroc"] is not None]
        res = {
            "config": methods[name],
            "micro_auroc": round(auc, 4),
            "micro_auroc_ci95": [round(lo, 4), round(hi, 4)],
            "macro_auroc": round(float(np.mean(clip_aucs)), 4) if clip_aucs else None,
            "macro_clips": len(clip_aucs),
            "average_precision": round(ap, 4),
            "eer": round(M.equal_error_rate(fpr, tpr), 4),
            "per_clip": pm["per_clip"],
        }
        px = pm["px"].compute()
        if px["n_pos_px"] > 0:
            res["pixel"] = px
        if pm["events"]:
            ev = pm["events"]
            n_events = sum(e["n_events"] for e in ev)
            detected = sum(e["events_detected"] for e in ev)
            false_alerts = sum(e["false_alerts"] for e in ev)
            normal = sum(e["n_normal_frames"] for e in ev)
            delays = [d for e in ev for d in e["delays"]]
            res["events"] = {
                "n_events": n_events,
                "events_detected": detected,
                "event_recall": round(detected / n_events, 4) if n_events else None,
                "n_alerts": sum(e["n_alerts"] for e in ev),
                "false_alerts": false_alerts,
                "false_alerts_per_1k_normal_frames": round(1000.0 * false_alerts / normal, 3) if normal else None,
                "median_delay_frames": float(np.median(delays)) if delays else None,
            }
        # Thin ROC for plotting
        keep = np.unique(np.linspace(0, fpr.size - 1, 200).astype(int))
        res["roc"] = {"fpr": [round(float(x), 4) for x in fpr[keep]], "tpr": [round(float(x), 4) for x in tpr[keep]]}
        out_methods[name] = res
        npz[f"scores::{name}"] = sc.astype(np.float32)
    npz["gt"] = np.concatenate(per_method[next(iter(per_method))]["gt"]).astype(np.int8)
    npz["clip_index"] = np.concatenate(per_method[next(iter(per_method))]["clip"]).astype(np.int16)
    npz["clip_names"] = np.array([c.name for c in clips])

    gt_all = npz["gt"]
    summary = {
        "dataset": dataset,
        "title": info["title"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stride": stride,
        "perturbation": perturb,
        "seed": SEED,
        "resolution": info["resolution"],
        "n_clips": len(clips),
        "n_frames": int(gt_all.size),
        "n_anomalous_frames": int(gt_all.sum()),
        "anomalous_fraction": round(float(gt_all.mean()), 4),
        "n_clips_with_pixel_gt": sum(1 for c in clips if c.mask is not None),
        "training_calibration": train_stats,
        "latency_ms": {
            k: {"mean": round(float(np.mean(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)} for k, v in timings.items() if v
        },
        "mean_flow_reliability": round(float(np.mean(reliability_vals)), 4) if reliability_vals else None,
        "environment": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
        },
        "methods": out_methods,
    }
    lat = summary["latency_ms"]
    if {"vision_ms", "flow_ms", "postproc_ms"} <= set(lat):
        total = lat["vision_ms"]["mean"] + lat["flow_ms"]["mean"] + lat["postproc_ms"]["mean"]
        summary["latency_ms"]["total_mean"] = round(total, 2)
        summary["latency_ms"]["frames_per_second"] = round(1000.0 / total, 2)

    if perturb:
        for r in out_methods.values():
            r.pop("roc", None)
            r.pop("per_clip", None)
        (RESULTS / "robustness").mkdir(parents=True, exist_ok=True)
        with open(RESULTS / "robustness" / f"{dataset}_{perturb}.json", "w") as f:
            json.dump(summary, f, indent=1)
        return summary

    suffix = "" if stride == 1 else f"_k{stride}"
    (RESULTS / "benchmarks").mkdir(parents=True, exist_ok=True)
    (RESULTS / "scores").mkdir(parents=True, exist_ok=True)
    (RESULTS / "incidents").mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "benchmarks" / f"{dataset}{suffix}.json", "w") as f:
        json.dump(summary, f, indent=1)
    np.savez_compressed(RESULTS / "scores" / f"{dataset}{suffix}.npz", **npz)
    if stride == 1:
        with open(RESULTS / "incidents" / f"{dataset}.json", "w") as f:
            json.dump(incidents, f, indent=1)

    for name in out_methods:
        r = out_methods[name]
        px = f"  px-AUROC={r['pixel']['pixel_auroc']:.4f} px-AP={r['pixel']['pixel_ap']:.4f}" if "pixel" in r else ""
        print(f"  {name:38s} AUROC={r['micro_auroc']:.4f} [{r['micro_auroc_ci95'][0]:.3f},{r['micro_auroc_ci95'][1]:.3f}] AP={r['average_precision']:.4f}{px}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["ped2", "ped1", "avenue"], choices=["ped1", "ped2", "avenue"])
    ap.add_argument("--stride", type=int, default=1, help="evaluate every k-th frame (flow is computed between evaluated frames)")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--train-frames", type=int, default=300, help="max training frames per clip used for calibration")
    ap.add_argument("--limit-clips", type=int, default=None, help="debug: only the first N test clips")
    ap.add_argument("--perturb", choices=PERTURBATIONS, default=None, help="robustness study: degrade every test frame")
    ap.add_argument("--only", nargs="+", default=None, help="evaluate only these method names")
    args = ap.parse_args()

    set_seed()
    vision = VisionAgent()
    flow_ex = FlowExtractor()
    for ds in args.datasets:
        evaluate_dataset(ds, vision, flow_ex, args.stride, not args.no_ablations, args.train_frames, args.limit_clips, args.perturb, args.only)


if __name__ == "__main__":
    main()
