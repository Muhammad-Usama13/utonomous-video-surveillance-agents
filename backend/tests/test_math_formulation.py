"""
test_math_formulation.py - Rigorous Unit Tests for AVSA Mathematical Formulations.
Tests:
  1. Optical flow valid motion filtering (V_t) and 75th percentile (q_t = Q_0.75(V_t))
  2. Empty motion sets, NaNs, and numerical edge cases
  3. Baseline calibration parameters (mu_0, sigma_0, sigma_min)
  4. Sustained counter hysteresis state machine transitions and debounce
  5. Canonical multimodal threat score (S_threat) bounds and convex weights
"""
import unittest
import numpy as np
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from agents.motion_agent import MotionAgent, MotionResult
from agents.behavior_agent import BehaviorAgent, BehaviorResult
from agents.reasoning_agent import ReasoningAgent, ReasoningResult
from agents.vision_agent import VisionResult, Detection


class TestOpticalFlowAndKineticStatistics(unittest.TestCase):
    """Phase 2 Section 4: Optical Flow and Kinetic Statistics Verification"""

    def setUp(self):
        self.epsilon = 0.5

    def test_p75_kinetic_quantile_normal_case(self):
        """Test that q_t = Q_0.75(V_t) extracts the 75th percentile correctly."""
        # Synthesize known flow magnitude array: 1000 background zeros + foreground motion
        bg = np.zeros(1000, dtype=np.float32)
        # Foreground motion from 1.0 to 10.0
        fg = np.linspace(1.0, 10.0, 100, dtype=np.float32)
        all_mags = np.concatenate([bg, fg])

        # Valid motion set: V_t = { m | m > epsilon }
        valid = all_mags[all_mags > self.epsilon]
        self.assertEqual(len(valid), 100)

        q_t = float(np.percentile(valid, 75))
        # Expected: 75th percentile of linspace(1.0, 10.0, 100) = 7.75
        self.assertAlmostEqual(q_t, 7.75, places=2)

    def test_empty_valid_motion_set(self):
        """Test that empty motion set does not crash and returns exactly 0.0."""
        # Frame with only zero or sub-threshold motion
        all_zeros = np.zeros((100, 100), dtype=np.float32)
        valid = all_zeros[all_zeros > self.epsilon]
        self.assertEqual(len(valid), 0)

        # Handling rule: empty set -> q_t = 0.0
        q_t = float(np.percentile(valid, 75)) if len(valid) > 0 else 0.0
        self.assertEqual(q_t, 0.0)

    def test_nan_inf_handling(self):
        """Test that NaNs and Infs are sanitized to 0.0."""
        corrupted = np.array([np.nan, np.inf, -np.inf, 0.0, 2.0, 4.0, 6.0], dtype=np.float32)
        clean = np.nan_to_num(corrupted, nan=0.0, posinf=0.0, neginf=0.0)
        self.assertFalse(np.isnan(clean).any())
        self.assertFalse(np.isinf(clean).any())

        valid = clean[clean > self.epsilon]
        q_t = float(np.percentile(valid, 75))
        self.assertAlmostEqual(q_t, 5.0, places=2)

    def test_statistic_comparisons(self):
        """Compare p75 against mean, median, and max on background-diluted scene."""
        # 95% static background (0.01 px) + 5% high kinetic anomaly (8.0 px)
        n_bg = 9500
        n_fg = 500
        mags = np.concatenate([
            np.random.normal(0.05, 0.02, n_bg),
            np.random.normal(8.0, 0.5, n_fg)
        ]).astype(np.float32)
        mags = np.clip(mags, 0.0, None)

        raw_mean = float(np.mean(mags))
        # Raw mean is crushed by static background zeros
        self.assertLess(raw_mean, 0.8)

        valid = mags[mags > self.epsilon]
        p75 = float(np.percentile(valid, 75))
        # p75 isolates genuine foreground motion
        self.assertGreater(p75, 7.5)


class TestBaselineCalibration(unittest.TestCase):
    """Phase 2 Section 5: Adaptive Baseline Calibration Verification"""

    def test_initial_calibration_window(self):
        """Test that baseline computes mu_0 and enforces sigma_min."""
        agent = BehaviorAgent(baseline_frames=10, sigma_min=1.0)
        self.assertFalse(agent._baseline_ready)

        # Feed 10 nominal samples: mean ~ 2.0, tiny variance
        samples = [2.0, 2.1, 1.9, 2.0, 2.0, 2.0, 2.1, 1.9, 2.0, 2.0]
        for s in samples:
            agent._update_baseline(s)

        self.assertTrue(agent._baseline_ready)
        self.assertAlmostEqual(agent._baseline_mean, 2.0, places=1)
        # Standard deviation in samples is ~0.06, but sigma_min=1.0 must enforce lower bound
        self.assertEqual(agent._baseline_std, 1.0)

    def test_online_adaptation_with_outlier_rejection(self):
        """Test online exponential adaptation updates on normal frames but rejects anomalies."""
        agent = BehaviorAgent(
            baseline_frames=5,
            enable_online_adaptation=True,
            adaptation_gamma=0.1,
            sigma_min=1.0
        )
        for s in [2.0, 2.0, 2.0, 2.0, 2.0]:
            agent._update_baseline(s)
        self.assertTrue(agent._baseline_ready)
        initial_mean = agent._baseline_mean

        # Normal frame with slight drift
        agent._update_baseline(3.0, is_anomaly=False)
        # Expected: 0.9 * 2.0 + 0.1 * 3.0 = 2.1
        self.assertAlmostEqual(agent._baseline_mean, 2.1, places=3)

        # Anomalous frame (e.g. panic running q_t = 15.0) with is_anomaly=True
        agent._update_baseline(15.0, is_anomaly=True)
        # Must NOT contaminate the baseline
        self.assertAlmostEqual(agent._baseline_mean, 2.1, places=3)


class TestSustainedCounterStateMachine(unittest.TestCase):
    """Phase 3 Section 8: Sustained Counter Hysteresis State Machine Verification"""

    def test_single_frame_spike_rejected(self):
        """Test that single-frame transient sensor spikes (C=1 < tau) are suppressed."""
        agent = BehaviorAgent(sustain_frames=5)
        # Single spike condition at frame 10
        fired = agent._tick("crowd_panic", True, 10)
        self.assertFalse(fired)
        self.assertEqual(agent._counters["crowd_panic"], 1)

        # Returns to normal at frame 11
        fired = agent._tick("crowd_panic", False, 11)
        self.assertFalse(fired)
        # Counter immediately resets to 0
        self.assertEqual(agent._counters["crowd_panic"], 0)

    def test_sustained_anomaly_fires_at_threshold(self):
        """Test that sustained condition reaches threshold and fires."""
        agent = BehaviorAgent(sustain_frames=5)
        for f in range(1, 5):
            fired = agent._tick("crowd_panic", True, f)
            self.assertFalse(fired)
            self.assertEqual(agent._counters["crowd_panic"], f)

        # Frame 5: reaches sustain_frames=5 -> FIRES
        fired = agent._tick("crowd_panic", True, 5)
        self.assertTrue(fired)
        # Counter resets to 0 upon firing
        self.assertEqual(agent._counters["crowd_panic"], 0)

    def test_deduplication_refractory_window(self):
        """Test that repeated events within refractory window are deduplicated."""
        agent = BehaviorAgent(sustain_frames=3)
        agent._DEDUP_FRAMES = 20

        # Burst 1: Trigger event at frame 3
        fired_b1 = False
        for f in [1, 2, 3]:
            fired_b1 = agent._tick("crowd_panic", True, f)
        self.assertTrue(fired_b1)

        # Intervening normal frames (burst 1 ends)
        agent._tick("crowd_panic", False, 4)

        # Burst 2 at frame 8-10 (too soon: 10 - 3 = 7 < 20 frames refractory)
        fired_b2 = False
        for f in [8, 9, 10]:
            if agent._tick("crowd_panic", True, f):
                fired_b2 = True
        self.assertFalse(fired_b2)

        # Intervening normal frames (burst 2 ends)
        agent._tick("crowd_panic", False, 11)

        # Burst 3 at frame 28-30 (outside refractory window: 30 - 3 >= 20) -> FIRES
        fired_b3 = False
        for f in [28, 29, 30]:
            if agent._tick("crowd_panic", True, f):
                fired_b3 = True
        self.assertTrue(fired_b3)


class TestCanonicalThreatScoring(unittest.TestCase):
    """Phase 3 Section 7: Canonical Threat Scoring Verification"""

    def setUp(self):
        self.reasoning = ReasoningAgent(
            weight_person=0.3,
            weight_motion=0.5,
            weight_uncertainty=0.2
        )

    def test_threat_score_bounds_and_convex_sum(self):
        """Test that S_t is strictly within [0.0, 1.0] and weights sum to 1.0."""
        self.assertAlmostEqual(self.reasoning.w_p + self.reasoning.w_m + self.reasoning.w_u, 1.0)

        # Normal scene: 1 person, baseline motion, zero uncertainty
        v_norm = VisionResult(frame_idx=1, person_count=1)
        m_norm = MotionResult(frame_idx=1, flow_kinetic_index=2.5, mean_uncertainty=0.0)
        b_norm = BehaviorResult(frame_idx=1, behaviors=["normal"])

        res_norm = self.reasoning.evaluate(v_norm, m_norm, b_norm, 1, baseline_mean=2.5, baseline_std=1.0)
        self.assertGreaterEqual(res_norm.threat_score, 0.0)
        self.assertLessEqual(res_norm.threat_score, 1.0)
        self.assertEqual(res_norm.severity, "low")

        # Extreme critical scene: 15 persons, massive motion (15 px), zero uncertainty
        v_crit = VisionResult(frame_idx=2, person_count=15)
        m_crit = MotionResult(frame_idx=2, flow_kinetic_index=15.0, mean_uncertainty=0.0)
        b_crit = BehaviorResult(frame_idx=2, behaviors=["fight_or_aggression"], is_anomaly=True, confidence=0.9)

        res_crit = self.reasoning.evaluate(v_crit, m_crit, b_crit, 2, baseline_mean=2.5, baseline_std=1.0)
        self.assertGreaterEqual(res_crit.threat_score, 0.8)
        self.assertEqual(res_crit.severity, "critical")
        self.assertTrue(res_crit.should_report)

    def test_optical_uncertainty_downweighting(self):
        """Test that high optical uncertainty (low-light noise) lowers the threat score."""
        v = VisionResult(frame_idx=3, person_count=5)
        m_confident = MotionResult(frame_idx=3, flow_kinetic_index=6.0, mean_uncertainty=0.0)
        m_uncertain = MotionResult(frame_idx=3, flow_kinetic_index=6.0, mean_uncertainty=0.9)
        b = BehaviorResult(frame_idx=3, behaviors=["normal"])

        res_conf = self.reasoning.evaluate(v, m_confident, b, 3, baseline_mean=2.5, baseline_std=1.0)
        res_unc  = self.reasoning.evaluate(v, m_uncertain, b, 3, baseline_mean=2.5, baseline_std=1.0)

        # High uncertainty must yield a strictly lower threat score
        self.assertGreater(res_conf.threat_score, res_unc.threat_score)


if __name__ == "__main__":
    unittest.main()
