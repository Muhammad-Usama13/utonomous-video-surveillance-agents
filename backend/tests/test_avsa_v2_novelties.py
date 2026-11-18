"""
test_avsa_v2_novelties.py - Rigorous Unit Tests for AVSA v2 Algorithmic Novelties.
Verifies:
  1. Mixture-of-Laplace predictive uncertainty sigma_MoL and epistemic reliability R_t
  2. Aspect-preserving SEA-RAFT inference sizing and flow displacement scaling
  3. 8-bin directional flow entropy H_theta(x, y) separation (uniform vs chaotic flow)
  4. Perspective-normalized Object-Conditioned Kinetic Disentanglement (OC-EKD)
  5. Zero-warmup Spatial-Peer Z-score on cold-start frame 1 crowd+cyclist scenes
  6. 50%-breakdown Median-MAD vs Mean-Std contamination resistance
  7. Noisy-OR probabilistic fusion zero-null property & pixel anomaly_map localization
  8. Symbolic ReportAgent grounding verification and hallucination repair
"""
import unittest
import numpy as np
import sys
from pathlib import Path

backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

from agents.vision_agent import VisionResult, Detection
from agents.motion_agent import MotionAgent, MotionResult
from agents.behavior_agent import BehaviorAgent
from agents.reasoning_agent import ReasoningAgent
from agents.report_agent import ReportAgent


class TestMixtureOfLaplaceAndEntropy(unittest.TestCase):

    def test_mol_baseline_irreducible_variance(self):
        """When log_b == 0 everywhere, sigma_MoL == sqrt(2) and R_t == 1.0."""
        info = np.zeros((4, 32, 32), dtype=np.float32)
        info[0] = 2.0
        info[1] = -1.0  # unbalanced mixture logits should still yield sqrt(2) when b1=b2=1
        sigma, rel = MotionAgent.compute_mol_uncertainty(info, var_min=0.0, var_max=10.0, tau_unc=8.0)
        self.assertTrue(np.allclose(sigma, np.sqrt(2.0), atol=1e-5))
        self.assertTrue(np.allclose(rel, 1.0, atol=1e-5))

    def test_mol_excess_uncertainty_damping(self):
        """Larger Laplace log-scales must yield analytical sigma_MoL and strictly decay R_t."""
        info = np.zeros((4, 8, 8), dtype=np.float32)
        info[0] = 0.0  # equal softmax weights pi1=pi2=0.5
        info[1] = 0.0
        info[2] = 2.0  # b1 = exp(2)
        info[3] = 2.0  # b2 = exp(2)
        expected_sigma = np.sqrt(2.0) * np.exp(2.0)
        expected_rel = np.exp(-(expected_sigma - np.sqrt(2.0)) / 8.0)

        sigma, rel = MotionAgent.compute_mol_uncertainty(info, var_min=0.0, var_max=10.0, tau_unc=8.0)
        self.assertTrue(np.allclose(sigma, expected_sigma, atol=1e-4))
        self.assertTrue(np.allclose(rel, expected_rel, atol=1e-4))
        self.assertLess(float(np.mean(rel)), 0.4)

    def test_infer_dimensions_preserves_aspect_divisible_by_8(self):
        agent = MotionAgent(flow_max_width=640, force_farneback=True)
        self.assertEqual(agent._infer_dimensions(240, 360), (240, 360))
        self.assertEqual(agent._infer_dimensions(360, 640), (360, 640))
        ih, iw = agent._infer_dimensions(1080, 1920)
        self.assertEqual((ih, iw), (360, 640))
        self.assertEqual(ih % 8, 0)
        self.assertEqual(iw % 8, 0)

    def test_directional_flow_entropy_uniform_vs_chaotic(self):
        agent = MotionAgent(force_farneback=True)
        h, w = 128, 128

        # Pure uniform rightward flow -> directional entropy near 0
        flow_uniform = np.zeros((h, w, 2), dtype=np.float32)
        flow_uniform[..., 0] = 3.0
        mag_u = np.full((h, w), 3.0, dtype=np.float32)
        ent_u, scalar_u = agent._compute_directional_entropy(flow_uniform, mag_u)
        self.assertLess(scalar_u, 0.05)

        # Equal mixture across all 8 angular directions in each neighborhood -> high entropy
        flow_chaos = np.zeros((h, w, 2), dtype=np.float32)
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        for y in range(h):
            for x in range(w):
                a = angles[(y * 3 + x) % 8]
                flow_chaos[y, x, 0] = 3.0 * np.cos(a)
                flow_chaos[y, x, 1] = 3.0 * np.sin(a)
        mag_c = np.full((h, w), 3.0, dtype=np.float32)
        ent_c, scalar_c = agent._compute_directional_entropy(flow_chaos, mag_c)
        self.assertGreater(scalar_c, 0.85)


    def test_velocity_conditioned_mol_preserves_fast_motion(self):
        """High sigma_MoL from rapid motion is spared when excess <= lambda_vel * |F|,
        whereas stationary speckle with identical sigma_MoL is attenuated."""
        ma = MotionAgent(use_epistemic_damping=True, use_flow_entropy=False, tau_unc=4.0, lambda_vel=0.25, force_farneback=True)
        h, w = 32, 32
        sigma = np.full((h, w), 3.5, dtype=np.float32)  # moderate aleatoric blur

        # Fast coherent region (10 px/frame): sqrt(2) + 0.25*10 = 3.91 > 3.5 -> R_t == 1.0
        flow_fast = np.zeros((h, w, 2), dtype=np.float32)
        flow_fast[..., 0] = 10.0
        res_fast = ma._compute_result(flow_fast, 1, "sea_raft", sigma_mol=sigma, compute_vis=False)
        self.assertGreater(res_fast.mean_epistemic_reliability, 0.99)

        # Slow noisy speckle (1.0 px/frame): sqrt(2) + 0.25*1.0 = 1.66 < 3.5 -> damped R_t < 0.70
        flow_slow = np.zeros((h, w, 2), dtype=np.float32)
        flow_slow[..., 0] = 1.0
        res_slow = ma._compute_result(flow_slow, 2, "sea_raft", sigma_mol=sigma, compute_vis=False)
        self.assertLess(res_slow.mean_epistemic_reliability, 0.70)


class TestOCEKDAndRobustNormalization(unittest.TestCase):

    def test_perspective_normalization_invariance(self):
        """Scene-relative bounded square-root normalization compresses near/far apparent pixel discrepancy."""
        h, w = 240, 360
        mag = np.zeros((h, w), dtype=np.float32)
        # Near person bbox height 120 px moving at 6.0 px; far person bbox height 30 px moving at 1.5 px
        mag[60:180, 30:70] = 6.0
        mag[20:50, 200:220] = 1.5

        vr = VisionResult(
            frame_idx=1,
            person_count=2,
            frame_shape=(h, w),
            detections=[
                Detection("person", 0, 0.9, [30, 60, 70, 180], [50, 120], 40 * 120),
                Detection("person", 0, 0.9, [200, 20, 220, 50], [210, 35], 20 * 30),
            ],
        )
        mr = MotionResult(frame_idx=1, flow_kinetic_index=4.0, damped_magnitude_map=mag)
        beh = BehaviorAgent(enable_oc_ekd=True)
        e_t, obj_k, e_res, _ = beh._extract_kinetics(vr, mr)
        self.assertEqual(len(obj_k), 2)
        # Raw near=6.0 -> damped down below 5.0; raw far=1.5 -> boosted above 2.0
        self.assertLess(obj_k[0], 5.0)
        self.assertGreater(obj_k[1], 2.0)
        self.assertLess(obj_k[0] / obj_k[1], 4.0)  # raw ratio was 4.0x
        self.assertGreaterEqual(e_t, max(obj_k))

    def test_spatial_peer_catches_cold_start_cyclist_in_crowd(self):
        """Frame-1 cold start: 8 slow walkers + 1 fast cyclist -> OC-EKD & Spatial-Peer spike."""
        h, w = 240, 360
        mag = np.full((h, w), 0.1, dtype=np.float32)
        dets = []
        # 8 pedestrians height 60 px moving at 1.5 px
        for i in range(8):
            x1 = 10 + i * 35
            mag[100:160, x1:x1 + 20] = 1.5
            dets.append(Detection("person", 0, 0.85, [x1, 100, x1 + 20, 160], [x1 + 10, 130], 1200))
        # 1 bicycle height 60 px moving at 5.5 px
        mag[165:225, 290:330] = 5.5
        dets.append(Detection("bicycle", 1, 0.88, [290, 165, 330, 225], [310, 195], 2400))

        # Global Q_0.75 is crushed toward 1.5 px by the 8 walkers!
        valid = mag[mag > 0.5]
        q_global = float(np.percentile(valid, 75))
        self.assertLess(q_global, 2.0)

        vr = VisionResult(
            frame_idx=1,
            person_count=8,
            vehicle_count=1,
            ood_object_count=1,
            max_ood_confidence=0.88,
            ood_detections=[dets[-1]],
            frame_shape=(h, w),
            detections=dets,
        )
        mr = MotionResult(
            frame_idx=1,
            flow_kinetic_index=q_global,
            mean_magnitude=q_global,
            damped_magnitude_map=mag,
        )
        beh = BehaviorAgent(baseline_frames=20, enable_oc_ekd=True, enable_spatial_peer=True)
        br = beh.analyse(vr, mr, frame_idx=1)

        self.assertAlmostEqual(br.kinetic_index, 5.5, places=2)
        self.assertGreater(br.spatial_peer_z, 1.0)
        self.assertIsNotNone(br.anomaly_map)
        self.assertGreater(float(np.max(br.anomaly_map[165:225, 290:330])), 0.7)

    def test_median_mad_resists_40_percent_contamination(self):
        """Median-MAD tolerates up to 40% outlier contamination without shifting mu_0."""
        samples = [2.0] * 12 + [18.0] * 8  # 40% extreme outliers!

        mad_agent = BehaviorAgent(baseline_frames=20, enable_robust_mad=True, sigma_min=1.0)
        mean_agent = BehaviorAgent(baseline_frames=20, enable_robust_mad=False, sigma_min=1.0)
        for s in samples:
            mad_agent._update_baseline(s)
            mean_agent._update_baseline(s)

        self.assertAlmostEqual(mad_agent._baseline_mean, 2.0, places=4)
        self.assertEqual(mad_agent._baseline_std, 1.0)
        self.assertGreater(mean_agent._baseline_mean, 8.0)


class TestNoisyORAndGrounding(unittest.TestCase):

    def test_noisy_or_zero_null_and_monotone(self):
        """Noisy-OR yields exactly 0.0 when all hazards are zero regardless of crowd size."""
        ra = ReasoningAgent(fusion_mode="noisy_or")
        v0 = VisionResult(frame_idx=1, person_count=0)
        v15 = VisionResult(frame_idx=2, person_count=15)
        m_calm = MotionResult(frame_idx=1, flow_kinetic_index=2.0, mean_uncertainty=0.0, flow_entropy=0.0)

        beh = BehaviorAgent(enable_oc_ekd=False)
        b_calm = beh.analyse(v15, m_calm, 1)
        r0 = ra.evaluate(v0, m_calm, b_calm, 1, baseline_mean=2.0, baseline_std=1.0)
        r15 = ra.evaluate(v15, m_calm, b_calm, 2, baseline_mean=2.0, baseline_std=1.0)

        self.assertEqual(r0.threat_score, 0.0)
        self.assertEqual(r15.threat_score, 0.0)

        # Adding OOD detection raises threat score strictly
        v_ood = VisionResult(frame_idx=3, person_count=2, ood_object_count=1, max_ood_confidence=0.8)
        r_ood = ra.evaluate(v_ood, m_calm, b_calm, 3, baseline_mean=2.0, baseline_std=1.0)
        self.assertAlmostEqual(r_ood.threat_score, 0.75 * 0.8, places=4)

    def test_report_grounding_verifier_catches_hallucinations(self):
        ctx = {
            "timestamp": "00:01:12",
            "persons_detected": 4,
            "ood_labels": ["bicycle"],
            "classified_event": "anomalous_object_intrusion",
            "behaviors": ["anomalous_object_intrusion"],
        }
        good = (
            "[HIGH] At 00:01:12, an anomalous object intrusion involving 4 person(s) "
            "and a bicycle was detected."
        )
        ok, errs = ReportAgent.verify_grounding(good, ctx)
        self.assertTrue(ok, f"Unexpected violations: {errs}")

        hallucinated = (
            "[HIGH] At 00:09:99, 12 persons fled from a firearm and fire outbreak "
            "during an anomalous object intrusion."
        )
        ok_bad, errs_bad = ReportAgent.verify_grounding(hallucinated, ctx)
        self.assertFalse(ok_bad)
        self.assertGreaterEqual(len(errs_bad), 3)


if __name__ == "__main__":
    unittest.main()

