"""
agents/behavior_agent.py - Kinetic anomaly scoring and rule-based behaviour events.

For every processed frame the agent
  1. pools optical-flow magnitude per detected object (OC-EKD) and over the
     unboxed remainder of the frame, giving a frame kinetic index e_t;
  2. converts e_t to a z-score against a robust (median / MAD) baseline that is
     either self-calibrated on the first frames of the stream or supplied from
     a training split, and against the other objects in the same frame
     (spatial-peer z);
  3. raises a behaviour event only after its condition has held for
     `sustain_frames` consecutive processed frames, with a refractory window;
  4. builds a dense anomaly map A_t(x, y) for localisation.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import cv2
import numpy as np

from agents.vision_agent import VisionResult, OOD_PEDESTRIAN_ZONE_IDS
from agents.motion_agent import MotionResult


SEVERITY_MAP = {
    "crowd_panic":                "critical",
    "fight_or_aggression":        "high",
    "anomalous_object_intrusion": "high",
    "kinetic_outlier":            "high",
    "overcrowding":               "medium",
    "crowd_gathering":            "medium",
    "suspicious_loitering":       "low",
    "normal":                     "low",
}


@dataclass
class BehaviorResult:
    frame_idx: int
    behaviors: List[str] = field(default_factory=list)
    severity: str = "low"
    confidence: float = 0.0
    is_anomaly: bool = False
    details: dict = field(default_factory=dict)
    # AVSA v2 telemetry & dense pixel-level localization
    kinetic_index: float = 0.0
    temporal_z: float = 0.0
    spatial_peer_z: float = 0.0
    kinetic_z: float = 0.0
    object_kinetics: List[float] = field(default_factory=list)
    residual_kinetic: float = 0.0
    anomaly_map: Optional[np.ndarray] = None


class BehaviorAgent:
    """
    Adaptive behavior & spatial-kinetic anomaly analyser (AVSA v2).

    Enhancements over v1:
      1. Perspective-Normalized Object-Conditioned Kinetic Disentanglement (OC-EKD):
         Separately pools damped flow inside each bounding box normalized by pinhole
         height factor (h_ref / max(h_i, eta_min * H)), preventing crowd dilution of
         solitary fast intruders, plus residual unboxed motion Q_0.90.
      2. 50%-Breakdown Robust Median-MAD Temporal Baseline + Huber-Clamped EMA.
      3. Zero-Warmup Spatial-Peer Kinetic Z-Score when N >= 3 co-occurring objects
         exist in the same frame (catches frame-1 cold-start intruders).
      4. Semantic OOD Intrusion Detection (bicycle, motorcycle, skateboard, vehicle
         in pedestrian zones) and Dense Pixel-Level Anomaly Map A_t(x, y).
    """

    BASELINE_FRAMES        = 20
    SUSTAIN_FRAMES         = 5
    SIGMA_MIN              = 1.0

    # People thresholds
    OVERCROWD_THRESHOLD    = 18   # Raised from 10 to avoid false positives on normal walkways
    CROWD_PANIC_MIN        = 4
    GATHER_MIN             = 4
    GATHER_MAX             = 9

    # Motion multipliers (x sigma above baseline mu)
    PANIC_STD_MULT         = 2.5
    FIGHT_STD_MULT         = 3.0
    OUTLIER_STD_MULT       = 2.2
    GATHER_STD_MULT        = 0.5

    def __init__(
        self,
        sustain_frames: int = 5,
        baseline_frames: int = 20,
        enable_online_adaptation: bool = False,
        adaptation_gamma: float = 0.05,
        sigma_min: float = 1.0,
        enable_oc_ekd: bool = True,
        enable_robust_mad: bool = True,
        enable_spatial_peer: bool = True,
        use_ood_trigger: bool = True,
        h_ref_ratio: float = 0.25,
        eta_min: float = 0.08,
        huber_delta: float = 2.5,
    ):
        self.sustain_frames           = int(sustain_frames)
        self.baseline_frames          = int(baseline_frames)
        self.enable_online_adaptation = bool(enable_online_adaptation)
        self.adaptation_gamma         = float(adaptation_gamma)
        self.sigma_min                = float(sigma_min)
        self.enable_oc_ekd            = bool(enable_oc_ekd)
        self.enable_robust_mad        = bool(enable_robust_mad)
        self.enable_spatial_peer      = bool(enable_spatial_peer)
        self.use_ood_trigger          = bool(use_ood_trigger)
        self.h_ref_ratio              = float(h_ref_ratio)
        self.eta_min                  = float(eta_min)
        self.huber_delta              = float(huber_delta)

        self._counters: Dict[str, int] = {
            "overcrowding":               0,
            "crowd_gathering":            0,
            "crowd_panic":                0,
            "fight_or_aggression":        0,
            "suspicious_loitering":       0,
            "anomalous_object_intrusion": 0,
            "kinetic_outlier":            0,
        }
        self._fired:   Dict[str, int] = {}
        self._baseline_samples: list  = []
        self._baseline_mean:  float   = 2.5
        self._baseline_std:   float   = 1.0
        self._baseline_ready: bool    = False
        self._scene_median_h: Optional[float] = None
        self._DEDUP_FRAMES            = 60

    def reset(self):
        for k in self._counters:
            self._counters[k] = 0
        self._fired.clear()
        self._baseline_samples.clear()
        self._baseline_mean  = 2.5
        self._baseline_std   = 1.0
        self._baseline_ready = False
        self._scene_median_h = None

    def set_reference_baseline(self, mean: float, std: float):
        """Initialize non-leaky scene nominal baseline externally (skips cold warmup)."""
        self._baseline_mean = float(mean)
        self._baseline_std = max(float(std), self.sigma_min)
        self._baseline_ready = True

    # ── Baseline ──────────────────────────────────────────────────────────

    def _update_baseline(self, flow_index: float, is_anomaly: bool = False):
        if flow_index <= 0.0:
            return
        if not self._baseline_ready:
            self._baseline_samples.append(flow_index)
            if len(self._baseline_samples) >= self.baseline_frames:
                arr = np.array(self._baseline_samples, dtype=np.float32)
                if self.enable_robust_mad:
                    med = float(np.median(arr))
                    mad = float(np.median(np.abs(arr - med)))
                    self._baseline_mean = med
                    self._baseline_std  = max(1.4826 * mad, self.sigma_min)
                else:
                    self._baseline_mean = float(np.mean(arr))
                    self._baseline_std  = max(float(np.std(arr)), self.sigma_min)
                self._baseline_ready = True
                print(
                    f"[BehaviorAgent] Baseline calibrated (T={len(arr)}, mad={self.enable_robust_mad}): "
                    f"mu_0={self._baseline_mean:.4f} px, sigma_0={self._baseline_std:.4f} px"
                )
        elif self.enable_online_adaptation and not is_anomaly:
            # Huber-clamped EMA prevents residual extreme spikes from drifting baseline
            diff = float(flow_index - self._baseline_mean)
            max_step = self.huber_delta * max(self._baseline_std, self.sigma_min)
            clamped = float(np.clip(diff, -max_step, max_step))
            self._baseline_mean += self.adaptation_gamma * clamped

    def _thr(self, mult: float) -> float:
        return self._baseline_mean + mult * self._baseline_std

    def _tick(self, name: str, condition: bool, frame_idx: int) -> bool:
        """Increment counter if condition met, reset if not (Eq. 8 in paper).
        Returns True when counter reaches sustain_frames AND dedup refractory window allows."""
        if condition:
            self._counters[name] += 1
        else:
            self._counters[name] = 0

        if self._counters[name] >= self.sustain_frames:
            last = self._fired.get(name, -9999)
            if (frame_idx - last) >= self._DEDUP_FRAMES:
                self._counters[name] = 0   # reset accumulator upon firing
                self._fired[name] = frame_idx
                return True
        return False

    def _extract_kinetics(
        self,
        vision: VisionResult,
        motion: MotionResult,
    ) -> tuple[float, list[float], float, Optional[np.ndarray]]:
        """Extract scene-relative Perspective-Normalized OC-EKD speeds & corrected flow map."""
        mag_map = getattr(motion, "damped_magnitude_map", None)
        if mag_map is None:
            mag_map = getattr(motion, "magnitude_map", None)

        q_t = float(getattr(motion, "flow_kinetic_index", motion.mean_magnitude))
        if mag_map is None or not self.enable_oc_ekd:
            return q_t, [], 0.0, mag_map

        h, w = mag_map.shape[:2]
        eps = 0.5

        # Collect reliable bounding boxes (filtering narrow sliver/edge false fragments)
        reliable = []
        for det in vision.detections:
            if det.confidence < 0.40:
                continue
            x1, y1, x2, y2 = det.bbox
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            bh, bw = y2 - y1, x2 - x1
            if bh < 14 or bw < 10 or (bh * bw) < 150:
                continue
            reliable.append((det, x1, y1, x2, y2, bh))

        if reliable:
            cur_med_h = float(np.median([r[5] for r in reliable]))
            if self._scene_median_h is None:
                self._scene_median_h = cur_med_h
            else:
                self._scene_median_h = 0.9 * self._scene_median_h + 0.1 * cur_med_h
        h_ref = self._scene_median_h if self._scene_median_h is not None else self.h_ref_ratio * float(h)

        obj_kinetics: list[float] = []
        fg_mask = np.zeros((h, w), dtype=bool)
        persp_mag = mag_map.copy()

        for _, x1, y1, x2, y2, bh in reliable:
            fg_mask[y1:y2, x1:x2] = True
            # Bounded square-root perspective compensation around scene-native median height
            persp_scale = float(np.clip(np.sqrt(h_ref / max(float(bh), 14.0)), 0.75, 1.35))
            persp_mag[y1:y2, x1:x2] = np.maximum(
                persp_mag[y1:y2, x1:x2], mag_map[y1:y2, x1:x2] * persp_scale
            )

            roi = mag_map[y1:y2, x1:x2]
            active = roi[roi > eps]
            if active.size >= 8:
                q_obj = float(np.percentile(active, 75))
                obj_kinetics.append(round(q_obj * persp_scale, 4))
            else:
                obj_kinetics.append(0.0)

        res_pixels = mag_map[(~fg_mask) & (mag_map > eps)]
        e_res = float(np.percentile(res_pixels, 75)) if res_pixels.size >= 32 else 0.0
        e_obj = max(obj_kinetics) if obj_kinetics else 0.0

        if obj_kinetics or e_res > 0.0:
            e_t = max(e_obj, e_res, q_t)
        else:
            e_t = q_t

        return float(e_t), obj_kinetics, float(e_res), persp_mag

    def _compute_spatial_peer_z(self, obj_kinetics: list[float]) -> tuple[float, float, float]:
        """Zero-warmup intra-frame Spatial-Peer MAD outlier Z-score for N >= 4 reliable peers."""
        if not self.enable_spatial_peer or len(obj_kinetics) < 4:
            return 0.0, 0.0, max(self.sigma_min * 1.5, 1.0)
        arr = np.asarray(obj_kinetics, dtype=np.float32)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        # Anchor scale to absorb natural walking gait heterogeneity across pedestrians
        sigma_peer = max(1.4826 * mad, 1.5 * self.sigma_min, 0.35 * med)
        raw_z = (float(np.max(arr)) - med) / sigma_peer
        z_peer = max(0.0, raw_z - 1.5)
        return float(z_peer), med, float(sigma_peer)

    def _build_anomaly_map(
        self,
        vision: VisionResult,
        motion: MotionResult,
        persp_mag: Optional[np.ndarray],
        peer_med: float,
        peer_sigma: float,
        has_peers: bool,
    ) -> Optional[np.ndarray]:
        """Construct dense pixel-level anomaly localization map A_t(x,y) in [0, 1]."""
        if persp_mag is None:
            return None

        h, w = persp_mag.shape[:2]
        mu_ref = self._baseline_mean if self._baseline_ready else peer_med
        sig_ref = self._baseline_std if self._baseline_ready else peer_sigma
        if has_peers and mu_ref > 0.0:
            mu_eff = min(mu_ref, peer_med)
            sig_eff = min(sig_ref, peer_sigma)
        elif has_peers:
            mu_eff, sig_eff = peer_med, peer_sigma
        else:
            mu_eff, sig_eff = mu_ref, sig_ref

        e_kin = np.clip((persp_mag - mu_eff) / (3.0 * max(sig_eff, 0.5)), 0.0, 1.0).astype(np.float32)

        ent_map = getattr(motion, "entropy_map", None)
        if ent_map is not None and ent_map.shape == (h, w):
            e_ent = np.where(persp_mag > 0.5, ent_map, 0.0).astype(np.float32)
        else:
            e_ent = np.zeros((h, w), dtype=np.float32)

        e_sem = np.zeros((h, w), dtype=np.float32)
        if self.use_ood_trigger:
            for det in vision.detections:
                if det.class_id in OOD_PEDESTRIAN_ZONE_IDS:
                    x1, y1, x2, y2 = det.bbox
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(w, int(x2)), min(h, int(y2))
                    if x2 > x1 and y2 > y1:
                        e_sem[y1:y2, x1:x2] = np.maximum(e_sem[y1:y2, x1:x2], float(det.confidence))

        # Pixelwise Noisy-OR evidence fusion consistent with ReasoningAgent
        surv = (1.0 - 0.85 * e_kin) * (1.0 - 0.35 * e_ent) * (1.0 - 0.75 * e_sem)
        anom = np.clip(1.0 - surv, 0.0, 1.0).astype(np.float32)
        anom = cv2.GaussianBlur(anom, (0, 0), sigmaX=3.0, sigmaY=3.0)
        return np.clip(anom, 0.0, 1.0).astype(np.float32)

    # ── Main ──────────────────────────────────────────────────────────────

    def analyse(self, vision: VisionResult, motion: MotionResult, frame_idx: int) -> BehaviorResult:
        e_t, obj_kinetics, e_res, persp_mag = self._extract_kinetics(vision, motion)
        q_t = float(getattr(motion, "flow_kinetic_index", motion.mean_magnitude))
        max_mag = motion.max_magnitude
        sudden = motion.sudden_motion
        p = vision.person_count

        if not self._baseline_ready:
            self._update_baseline(e_t, is_anomaly=False)

        temporal_z = max(0.0, (e_t - self._baseline_mean) / max(self._baseline_std, self.sigma_min))
        spatial_peer_z, peer_med, peer_sigma = self._compute_spatial_peer_z(obj_kinetics)
        kinetic_z = max(temporal_z, spatial_peer_z) if self.enable_spatial_peer else temporal_z

        gather_thr = self._thr(self.GATHER_STD_MULT)
        panic_thr  = self._thr(self.PANIC_STD_MULT)
        fight_thr  = self._thr(self.FIGHT_STD_MULT)

        detected: List[str] = []
        details:  dict      = {}

        # 1. Overcrowding
        if self._tick("overcrowding", p >= self.OVERCROWD_THRESHOLD, frame_idx):
            detected.append("overcrowding")
            details["overcrowding"] = {"persons": p, "threshold": self.OVERCROWD_THRESHOLD}

        # 2. Crowd gathering: 4-9 people moving at low kinetic index
        if self._tick("crowd_gathering", self.GATHER_MIN <= p <= self.GATHER_MAX and e_t < gather_thr, frame_idx):
            detected.append("crowd_gathering")
            details["crowd_gathering"] = {"persons": p, "motion": round(e_t, 4), "thr": round(gather_thr, 4)}

        # 3. Crowd panic
        if self._tick("crowd_panic", p >= self.CROWD_PANIC_MIN and (e_t >= panic_thr or kinetic_z >= self.PANIC_STD_MULT) and sudden, frame_idx):
            detected.append("crowd_panic")
            details["crowd_panic"] = {"persons": p, "motion": round(e_t, 4), "z": round(kinetic_z, 3)}

        # 4. Physical fight/aggression
        if self._tick("fight_or_aggression", p >= 2 and sudden and (max_mag >= fight_thr or kinetic_z >= self.FIGHT_STD_MULT), frame_idx):
            detected.append("fight_or_aggression")
            details["fight"] = {"max_mag": round(max_mag, 4), "z": round(kinetic_z, 3)}

        # 5. Semantic OOD object intrusion (vehicles / bicycles / skateboards in pedestrian zone)
        ood_count = int(getattr(vision, "ood_object_count", 0))
        if self._tick("anomalous_object_intrusion", self.use_ood_trigger and ood_count > 0, frame_idx):
            ood_labels = [d.label for d in getattr(vision, "ood_detections", [])]
            detected.append("anomalous_object_intrusion")
            details["ood_intrusion"] = {"count": ood_count, "labels": ood_labels}

        # 6. Kinetic outlier (e.g., running or speeding intruder regardless of class label)
        if self._tick("kinetic_outlier", kinetic_z >= self.OUTLIER_STD_MULT, frame_idx):
            detected.append("kinetic_outlier")
            details["kinetic_outlier"] = {"kinetic_z": round(kinetic_z, 3), "e_t": round(e_t, 4)}

        # 7. Suspicious loitering: solitary person nearly motionless
        loiter_thr = max(0.2, self._baseline_mean * 0.5)
        if self._tick("suspicious_loitering", p == 1 and q_t <= loiter_thr, frame_idx):
            detected.append("suspicious_loitering")
            details["loiter"] = {"frames": self.sustain_frames}

        if not detected:
            detected = ["normal"]

        is_anomaly = any(b != "normal" for b in detected)

        # Online baseline adaptation guarded against both flagged anomalies and unflagged kinetic spikes
        if self._baseline_ready and self.enable_online_adaptation:
            self._update_baseline(e_t, is_anomaly=is_anomaly or (kinetic_z >= 1.8) or (ood_count > 0))

        severity = max(
            (SEVERITY_MAP.get(b, "low") for b in detected),
            key=lambda s: ["low", "medium", "high", "critical"].index(s),
            default="low",
        )

        n_det = sum(1 for b in detected if b != "normal")
        confidence = min(0.96, 0.45 + 0.15 * n_det + 0.05 * min(kinetic_z, 3.0))

        anomaly_map = self._build_anomaly_map(
            vision=vision,
            motion=motion,
            persp_mag=persp_mag,
            peer_med=peer_med,
            peer_sigma=peer_sigma,
            has_peers=(self.enable_spatial_peer and len(obj_kinetics) >= 4),
        )

        return BehaviorResult(
            frame_idx=frame_idx,
            behaviors=detected,
            severity=severity,
            confidence=round(confidence, 3),
            is_anomaly=is_anomaly,
            details=details,
            kinetic_index=round(e_t, 4),
            temporal_z=round(temporal_z, 4),
            spatial_peer_z=round(spatial_peer_z, 4),
            kinetic_z=round(kinetic_z, 4),
            object_kinetics=obj_kinetics,
            residual_kinetic=round(e_res, 4),
            anomaly_map=anomaly_map,
        )