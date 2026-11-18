"""Unit tests for evaluation/metrics.py (the functions the benchmark scripts actually use)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation import metrics as M  # noqa: E402


class TestRocAndPr(unittest.TestCase):
    def test_perfect_and_inverted_ranking(self):
        gt = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(M.roc_curve(gt, [0.1, 0.2, 0.8, 0.9])[2], 1.0)
        self.assertAlmostEqual(M.roc_curve(gt, [0.9, 0.8, 0.2, 0.1])[2], 0.0)
        self.assertAlmostEqual(M.pr_curve(gt, [0.1, 0.2, 0.8, 0.9])[2], 1.0)

    def test_known_value(self):
        # Classic example: AUROC = 0.75
        gt = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(M.roc_curve(gt, [0.1, 0.4, 0.35, 0.8])[2], 0.75)
        # AP for the same example = 0.8333...
        self.assertAlmostEqual(M.pr_curve(gt, [0.1, 0.4, 0.35, 0.8])[2], 0.8333333, places=5)

    def test_ties_give_chance(self):
        gt = np.array([0, 1, 0, 1, 1, 0])
        self.assertAlmostEqual(M.roc_curve(gt, np.ones(6))[2], 0.5)

    def test_single_class_is_undefined_not_half(self):
        self.assertTrue(np.isnan(M.roc_curve(np.ones(5, dtype=int), np.arange(5))[2]))
        self.assertTrue(np.isnan(M.pr_curve(np.zeros(5, dtype=int), np.arange(5))[2]))

    def test_matches_rank_statistic(self):
        rng = np.random.RandomState(0)
        gt = rng.randint(0, 2, 400)
        sc = rng.rand(400) + 0.3 * gt
        pos, neg = sc[gt == 1], sc[gt == 0]
        mann_whitney = np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :])
        self.assertAlmostEqual(M.roc_curve(gt, sc)[2], mann_whitney, places=10)

    def test_equal_error_rate(self):
        gt = np.array([0, 0, 1, 1])
        fpr, tpr, _ = M.roc_curve(gt, [0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(M.equal_error_rate(fpr, tpr), 0.0)

    def test_bootstrap_interval_contains_point_estimate(self):
        rng = np.random.RandomState(1)
        gt = rng.randint(0, 2, 600)
        sc = rng.rand(600) + 0.5 * gt
        clips = np.repeat(np.arange(12), 50)
        lo, hi = M.bootstrap_auc_ci(gt, sc, clips, n_boot=200)
        auc = M.roc_curve(gt, sc)[2]
        self.assertLessEqual(lo, auc)
        self.assertGreaterEqual(hi, auc)


class TestPixelHistogram(unittest.TestCase):
    def test_matches_exact_auroc(self):
        rng = np.random.RandomState(2)
        mask = (rng.rand(40, 60) > 0.9).astype(np.uint8)
        score = np.clip(rng.rand(40, 60) * 0.6 + 0.4 * mask, 0, 1).astype(np.float32)
        hist = M.PixelHistogram(n_bins=10000)
        hist.update(score, mask)
        exact = M.roc_curve(mask.ravel(), score.ravel())[2]
        self.assertAlmostEqual(hist.compute()["pixel_auroc"], exact, places=3)

    def test_no_positive_pixels(self):
        hist = M.PixelHistogram()
        hist.update(np.zeros((4, 4), dtype=np.float32), np.zeros((4, 4), dtype=np.uint8))
        self.assertTrue(np.isnan(hist.compute()["pixel_auroc"]))


class TestEvents(unittest.TestCase):
    def test_event_segmentation(self):
        self.assertEqual(M.gt_events([0, 1, 1, 0, 0, 1]), [(1, 2), (5, 5)])
        self.assertEqual(M.gt_events([0, 0, 0]), [])

    def test_alert_accounting(self):
        gt = [0, 0, 1, 1, 1, 0, 0, 1, 1, 0]
        res = M.event_metrics(gt, alert_frames=[1, 4, 6])
        self.assertEqual(res["n_events"], 2)
        self.assertEqual(res["events_detected"], 1)
        self.assertEqual(res["false_alerts"], 2)
        self.assertEqual(res["delays"], [2])
        self.assertEqual(res["n_normal_frames"], 5)


if __name__ == "__main__":
    unittest.main()
