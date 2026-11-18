"""
agents/report_agent.py – Converts structured findings into natural-language reports via Gemini.

Improvement over doc: also provides a structured JSON payload alongside
prose so the frontend can render rich incident cards, not just text.
Falls back to a template-based report if Gemini is unavailable.
"""
from __future__ import annotations
import json
import re
from typing import Optional, List, Tuple

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

from core.config import settings
from agents.vision_agent import VisionResult
from agents.motion_agent import MotionResult
from agents.behavior_agent import BehaviorResult
from agents.reasoning_agent import ReasoningResult


_GEMINI_CONFIGURED = False

# High-risk hazard terms that must NEVER appear unless directly grounded in detections/behaviors
_UNGROUNDED_HAZARD_TERMS = {
    "fire", "flames", "smoke", "explosion", "gun", "firearm", "weapon",
    "knife", "shooting", "arson", "blood", "collision", "crash",
}


def _ensure_gemini():
    global _GEMINI_CONFIGURED
    if _GEMINI_CONFIGURED or not GEMINI_AVAILABLE or not settings.GEMINI_API_KEY:
        return
    genai.configure(api_key=settings.GEMINI_API_KEY)
    _GEMINI_CONFIGURED = True


class ReportAgent:
    """
    Generates a human-readable incident report for a confirmed anomaly and validates
    output faithfulness via symbolic grounding verification.
    """

    MODEL = "gemini-2.5-flash"

    def __init__(self, verify_grounding: bool = True):
        _ensure_gemini()
        self._model = None
        self.verify_grounding_enabled = bool(verify_grounding)
        self.last_verification: dict = {"verified": True, "violations": [], "repaired": False}
        if GEMINI_AVAILABLE and settings.GEMINI_API_KEY:
            try:
                self._model = genai.GenerativeModel(self.MODEL)
            except Exception as e:
                print(f"[ReportAgent] Gemini init failed: {e}")

    # ── Public API ────────────────────────────────────────────────────────

    def generate(
        self,
        timestamp: str,
        vision: VisionResult,
        motion: MotionResult,
        behavior: BehaviorResult,
        reasoning: ReasoningResult,
    ) -> str:
        context = self._build_context(timestamp, vision, motion, behavior, reasoning)
        if self._model:
            raw_text = self._gemini_report(context)
        else:
            raw_text = self._template_report(context, reasoning)

        if self.verify_grounding_enabled:
            is_valid, violations = self.verify_grounding(raw_text, context)
            if not is_valid:
                repaired_text = self._template_report(context, reasoning)
                self.last_verification = {
                    "verified": False,
                    "violations": violations,
                    "repaired": True,
                }
                return repaired_text
            self.last_verification = {"verified": True, "violations": [], "repaired": False}
        return raw_text

    # ── Symbolic Grounding Verifier ───────────────────────────────────────

    @staticmethod
    def verify_grounding(text: str, ctx: dict) -> Tuple[bool, List[str]]:
        """Check structured factual consistency between generated report and telemetry."""
        violations: List[str] = []
        lower = text.lower()
        allowed_context = " ".join([
            str(ctx.get("classified_event", "")),
            " ".join(str(b) for b in ctx.get("behaviors", [])),
            " ".join(str(lbl) for lbl in ctx.get("ood_labels", [])),
        ]).lower()

        # 1. Timestamp check: any HH:MM:SS in text must match ctx["timestamp"]
        expected_ts = str(ctx.get("timestamp", ""))
        found_ts = re.findall(r"\b\d{2}:\d{2}:\d{2}\b", text)
        for ts in found_ts:
            if expected_ts and ts != expected_ts:
                violations.append(f"timestamp_mismatch:{ts}!={expected_ts}")

        # 2. Person-count check: reject contradicted explicit "<N> person" claims
        expected_p = int(ctx.get("persons_detected", 0))
        for m in re.findall(r"\b(\d+)\s+person", lower):
            if int(m) != expected_p:
                violations.append(f"person_count_mismatch:{m}!={expected_p}")

        # 3. Ungrounded hazard claims (preventing LLM hallucination of guns/fire/etc.)
        for term in _UNGROUNDED_HAZARD_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", lower) and term not in allowed_context:
                violations.append(f"ungrounded_hazard_term:{term}")

        # 4. Event-label grounding: report must reference at least one active event keyword
        ev_tokens = [tok for tok in ctx.get("classified_event", "").lower().split("_") if len(tok) > 2]
        if ev_tokens and not any(tok in lower for tok in ev_tokens):
            violations.append(f"missing_event_reference:{ctx.get('classified_event')}")

        return (len(violations) == 0), violations

    # ── Internals ─────────────────────────────────────────────────────────

    def _build_context(self, timestamp, vision, motion, behavior, reasoning) -> dict:
        ood_labels = [d.label for d in getattr(vision, "ood_detections", [])]
        return {
            "timestamp": timestamp,
            "persons_detected": vision.person_count,
            "vehicles_detected": vision.vehicle_count,
            "ood_labels": sorted(set(ood_labels)),
            "mean_motion": getattr(behavior, "kinetic_index", motion.mean_magnitude),
            "flow_kinetic_index": motion.flow_kinetic_index,
            "kinetic_z": getattr(behavior, "kinetic_z", 0.0),
            "flow_entropy": getattr(motion, "flow_entropy", 0.0),
            "epistemic_reliability": getattr(motion, "mean_epistemic_reliability", 1.0),
            "sudden_motion": motion.sudden_motion,
            "dominant_direction": motion.dominant_direction,
            "behaviors": behavior.behaviors,
            "severity": reasoning.severity if reasoning else behavior.severity,
            "classified_event": reasoning.classified_event,
            "threat_score": reasoning.threat_score,
            "reasoning_notes": reasoning.reasoning_notes,
        }

    @staticmethod
    def build_prompt(ctx: dict) -> str:
        """The exact prompt sent to the language model for one confirmed incident."""
        return f"""You are a security AI assistant writing a concise incident report.
Given the following verified surveillance telemetry JSON, write a factual 2-3 sentence
incident description in plain English. Do NOT invent ungrounded objects, weapons, fire,
counts, or timestamps not explicitly present in the JSON.

Data:
{json.dumps(ctx, indent=2)}

Write only the incident description, no headers, no bullet points.
"""

    def _gemini_report(self, ctx: dict) -> str:
        try:
            response = self._model.generate_content(self.build_prompt(ctx))
            return response.text.strip()
        except Exception as e:
            print(f"[ReportAgent] Gemini error: {e}")
            return self._template_report(ctx, None)

    def _template_report(self, ctx: dict, reasoning: Optional[ReasoningResult]) -> str:
        ev = ctx["classified_event"].replace("_", " ").title()
        ts = ctx["timestamp"]
        p  = ctx["persons_detected"]
        m  = ctx["mean_motion"]
        z  = ctx.get("kinetic_z", 0.0)
        dir_ = ctx["dominant_direction"]
        sev = ctx["severity"].upper()
        ood = ctx.get("ood_labels", [])
        ood_clause = f" Non-pedestrian object(s) detected: {', '.join(ood)}." if ood else ""

        return (
            f"[{sev}] At {ts}, a '{ev}' event was detected. "
            f"{p} person(s) observed with kinetic index {m:.2f} px (z={z:.2f}) "
            f"moving predominantly {dir_}.{ood_clause} "
            f"Immediate review by security personnel is recommended."
        )
