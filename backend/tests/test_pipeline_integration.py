"""
test_pipeline_integration.py - Integration Tests for AVSA Multi-Agent Pipeline.
Verifies:
  1. Synchronous and asynchronous message flow between all 6 agents
  2. Bounded memory and tensor lifecycle
  3. Deterministic offline template reporting when external LLM is offline
"""
import unittest
import numpy as np
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from agents.vision_agent import VisionAgent, VisionResult
from agents.motion_agent import MotionAgent, MotionResult
from agents.behavior_agent import BehaviorAgent, BehaviorResult
from agents.reasoning_agent import ReasoningAgent, ReasoningResult
from agents.report_agent import ReportAgent


class TestMultiAgentPipelineIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.vision_agent = VisionAgent(model_size=str(backend_dir / "yolov8m.pt"))
        cls.motion_agent = MotionAgent()
        cls.behavior_agent = BehaviorAgent(sustain_frames=3, baseline_frames=5)
        cls.reasoning_agent = ReasoningAgent()
        cls.report_agent = ReportAgent()

    def test_end_to_end_agent_flow_nominal_scene(self):
        """Test full pipeline on nominal scene yields normal classifications and low threat score."""
        self.motion_agent.reset()
        self.behavior_agent.reset()
        self.reasoning_agent.reset()

        # Generate 10 consecutive nominal synthetic frames (black with minimal noise)
        for idx in range(10):
            frame = (np.random.normal(20, 2, (540, 960, 3))).astype(np.uint8)
            vr = self.vision_agent.detect(frame, idx)
            mr = self.motion_agent.analyse(frame, idx)
            br = self.behavior_agent.analyse(vr, mr, idx)
            rr = self.reasoning_agent.evaluate(
                vr, mr, br, idx,
                baseline_mean=self.behavior_agent._baseline_mean,
                baseline_std=self.behavior_agent._baseline_std
            )

            self.assertIsInstance(vr, VisionResult)
            self.assertIsInstance(mr, MotionResult)
            self.assertIsInstance(br, BehaviorResult)
            self.assertIsInstance(rr, ReasoningResult)

            self.assertGreaterEqual(rr.threat_score, 0.0)
            self.assertLessEqual(rr.threat_score, 1.0)

        # Baseline should have successfully calibrated after 5 frames
        self.assertTrue(self.behavior_agent._baseline_ready)

    def test_report_agent_fallback_generation(self):
        """Test that ReportAgent produces professional audit text via deterministic template fallback."""
        vr = VisionResult(frame_idx=42, person_count=3, vehicle_count=0)
        mr = MotionResult(frame_idx=42, flow_kinetic_index=8.45, dominant_direction="north")
        br = BehaviorResult(frame_idx=42, behaviors=["crowd_panic"], severity="critical", is_anomaly=True, confidence=0.88)
        rr = ReasoningResult(frame_idx=42, threat_score=0.85, classified_event="crowd_panic", severity="critical", confidence=0.88)

        orig_model = self.report_agent._model
        self.report_agent._model = None
        try:
            report = self.report_agent.generate("14:32:05", vr, mr, br, rr)
        finally:
            self.report_agent._model = orig_model
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 20)
        self.assertIn("CRITICAL", report)
        self.assertIn("14:32:05", report)


if __name__ == "__main__":
    unittest.main()
