"""
agents/reasoning_agent.py - Probabilistic Noisy-OR Threat Reasoning and Incident Deduplication.
Supports both AVSA v2 Principled Noisy-OR evidence fusion:
    S_threat(t) = 1 - prod_{e in {kin, ent, sem}} (1 - gamma_e * E_e(t))
and AVSA v1 Canonical Linear Convex Combination (for ablation comparison):
    S_threat(t) = w_p * D_t + w_m * M_t + w_u * U_t
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import numpy as np

from agents.vision_agent import VisionResult, OOD_PEDESTRIAN_ZONE_IDS
from agents.motion_agent import MotionResult
from agents.behavior_agent import BehaviorResult


@dataclass
class ReasoningResult:
    frame_idx: int
    threat_score: float = 0.0
    person_density_score: float = 0.0     # D_t \in [0, 1]
    motion_deviation_score: float = 0.0   # M_t \in [0, 1] (kinetic evidence E_kin in v2)
    optical_certainty_score: float = 0.0  # U_t \in [0, 1]
    kinetic_evidence: float = 0.0         # E_kin \in [0, 1]
    entropy_evidence: float = 0.0         # E_ent \in [0, 1]
    semantic_evidence: float = 0.0        # E_sem \in [0, 1]
    fusion_mode: str = "noisy_or"
    classified_event: str = "normal"
    severity: str = "low"
    confidence: float = 0.0
    reasoning_notes: List[str] = field(default_factory=list)
    should_report: bool = False
    anomaly_map: Optional[np.ndarray] = None


class ReasoningAgent:
    """
    Synthesizes kinetic, directional-entropy, and semantic OOD hazards into a bounded
    probabilistic threat score S_t in [0, 1].
    """

    N_MAX: float = 10.0  # reference saturation person count for v1 linear density

    def __init__(
        self,
        weight_person: float = 0.3,
        weight_motion: float = 0.5,
        weight_uncertainty: float = 0.2,
        dedup_frames: int = 60,
        fusion_mode: str = "noisy_or",
        gamma_kin: float = 0.85,
        gamma_ent: float = 0.35,
        gamma_sem: float = 0.75,
        use_entropy: bool = True,
        use_semantic: bool = True,
    ):
        total_w = weight_person + weight_motion + weight_uncertainty
        if total_w <= 0:
            total_w = 1.0
        # Normalized weights kept for AVSA v1 linear compatibility and invariants
        self.w_p = weight_person / total_w
        self.w_m = weight_motion / total_w
        self.w_u = weight_uncertainty / total_w
        self.dedup_frames = int(dedup_frames)
        self.fusion_mode = fusion_mode
        self.gamma_kin = float(np.clip(gamma_kin, 0.0, 1.0))
        self.gamma_ent = float(np.clip(gamma_ent, 0.0, 1.0))
        self.gamma_sem = float(np.clip(gamma_sem, 0.0, 1.0))
        self.use_entropy = bool(use_entropy)
        self.use_semantic = bool(use_semantic)
        self._last_reported: Dict[str, int] = {}

    def reset(self):
        self._last_reported.clear()

    def evaluate(
        self,
        vision: VisionResult,
        motion: MotionResult,
        behavior: BehaviorResult,
        frame_idx: int,
        baseline_mean: Optional[float] = None,
        baseline_std: Optional[float] = None,
    ) -> ReasoningResult:
        # 1. Optical certainty score U_t in [0, 1]
        mean_unc = float(getattr(motion, "mean_uncertainty", 0.0))
        u_t = float(np.clip(1.0 - mean_unc, 0.0, 1.0))

        # 2. Spatial crowd density D_t (retained for v1 linear ablation & context)
        p_count = float(vision.person_count)
        d_t = float(np.clip(p_count / self.N_MAX, 0.0, 1.0))

        # 3. Kinetic excess M_t / E_kin in [0, 1]
        beh_kin_z = float(getattr(behavior, "kinetic_z", 0.0))
        q_t = float(getattr(motion, "flow_kinetic_index", motion.mean_magnitude))
        mu_0 = float(baseline_mean if baseline_mean is not None else 2.5)
        sigma_0 = float(max(baseline_std if baseline_std is not None else 1.0, 0.5))

        if beh_kin_z > 0.0:
            z_eff = beh_kin_z
        else:
            z_eff = max(0.0, (q_t - mu_0) / sigma_0)

        m_t = float(np.clip(z_eff / 3.0, 0.0, 1.0))
        # Modulate kinetic evidence by epistemic certainty so noisy low-confidence fields decay
        e_kin = float(np.clip(m_t * u_t, 0.0, 1.0))

        # 4. Directional entropy evidence E_ent in [0, 1]
        raw_ent = float(getattr(motion, "flow_entropy", 0.0))
        e_ent = float(np.clip(raw_ent * u_t, 0.0, 1.0)) if self.use_entropy else 0.0

        # 5. Semantic OOD intrusion evidence E_sem in [0, 1]
        e_sem = 0.0
        if self.use_semantic:
            max_ood = float(getattr(vision, "max_ood_confidence", 0.0))
            if max_ood <= 0.0 and getattr(vision, "detections", None):
                max_ood = max(
                    (d.confidence for d in vision.detections if d.class_id in OOD_PEDESTRIAN_ZONE_IDS),
                    default=0.0,
                )
            e_sem = float(np.clip(max_ood, 0.0, 1.0))

        # 6. Evidence fusion
        if self.fusion_mode == "linear":
            # Canonical AVSA v1 linear convex combination
            m_v1 = float(np.clip((q_t - mu_0) / (3.0 * sigma_0), 0.0, 1.0))
            s_threat = float(np.clip(
                self.w_p * d_t + self.w_m * m_v1 + self.w_u * u_t,
                0.0, 1.0,
            ))
            m_out = m_v1
        else:
            # Principled AVSA v2 Noisy-OR gate: S = 0 iff all hazards equal 0
            surv = (
                (1.0 - self.gamma_kin * e_kin)
                * (1.0 - self.gamma_ent * e_ent)
                * (1.0 - self.gamma_sem * e_sem)
            )
            s_threat = float(np.clip(1.0 - surv, 0.0, 1.0))
            m_out = e_kin

        # Primary behavior classification
        non_normal = [b for b in behavior.behaviors if b != "normal"]
        primary = non_normal[0] if non_normal else "normal"

        # Severity mapping from continuous threat score
        if s_threat >= 0.75:
            severity = "critical"
        elif s_threat >= 0.55:
            severity = "high"
        elif s_threat >= 0.35:
            severity = "medium"
        else:
            severity = "low"

        # Deduplication refractory window
        last = self._last_reported.get(primary, -9999)
        too_soon = (frame_idx - last) < self.dedup_frames

        should_report = (
            (behavior.is_anomaly or s_threat >= 0.65)
            and primary != "normal"
            and not too_soon
        )

        if should_report:
            self._last_reported[primary] = frame_idx

        confidence = round(float(np.clip(0.5 * s_threat + 0.5 * behavior.confidence, 0.1, 0.99)), 3)

        if self.fusion_mode == "linear":
            notes = [
                f"D_t={d_t:.2f} (w={self.w_p:.2f})",
                f"M_t={m_out:.2f} (w={self.w_m:.2f})",
                f"U_t={u_t:.2f} (w={self.w_u:.2f})",
                f"S_threat={s_threat:.3f}",
            ]
        else:
            notes = [
                f"E_kin={e_kin:.2f} (g={self.gamma_kin:.2f})",
                f"E_ent={e_ent:.2f} (g={self.gamma_ent:.2f})",
                f"E_sem={e_sem:.2f} (g={self.gamma_sem:.2f})",
                f"U_t={u_t:.2f}",
                f"S_threat={s_threat:.3f}",
            ]

        return ReasoningResult(
            frame_idx=frame_idx,
            threat_score=round(s_threat, 4),
            person_density_score=round(d_t, 4),
            motion_deviation_score=round(m_out, 4),
            optical_certainty_score=round(u_t, 4),
            kinetic_evidence=round(e_kin, 4),
            entropy_evidence=round(e_ent, 4),
            semantic_evidence=round(e_sem, 4),
            fusion_mode=self.fusion_mode,
            classified_event=primary,
            severity=severity,
            confidence=confidence,
            reasoning_notes=notes,
            should_report=should_report,
            anomaly_map=getattr(behavior, "anomaly_map", None),
        )