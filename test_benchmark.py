"""Tests of score cutoffs, time direction and partition isolation."""
from unittest import TestCase

import numpy as np
import pandas as pd

import benchmark as b
import wdt


class BenchmarkChecks(TestCase):
    def setUp(self):
        self.d = wdt.split(wdt.example_data())

    def test_rotations_keep_sessions_separate(self):
        cases = list(b.rotations(self.d))
        self.assertEqual(len(set((t, v) for t, v, _ in cases)), 12)
        for t, v, x in cases:
            self.assertNotEqual(t, v)
            self.assertEqual(set(x.group.iloc[x.train]), set(wdt.GROUPS) - {t, v})
            self.assertEqual(set(x.group.iloc[x.valid]), {v})
            self.assertEqual(set(x.group.iloc[x.test]), {t})

    def test_overlap_rejected(self):
        self.d.valid = self.d.train.copy()
        with self.assertRaisesRegex(ValueError, "overlap"):
            b.comparisons(self.d)

    def test_no_future_or_previous_group(self):
        d = self.d
        original = b.trailing_features(d)
        d.X.loc[d.test[10]:, "tank_1"] = 100000
        d.X.loc[d.valid, "size"] = 100000
        d.X.loc[d.valid, "tank_1"] = -100000
        modified = b.trailing_features(d)
        pd.testing.assert_frame_equal(original.iloc[d.test[:10]], modified.iloc[d.test[:10]])

    def test_unknown_field_rejected(self):
        self.d.X["target"] = self.d.y
        with self.assertRaises(ValueError):
            b.designs(self.d)

    def test_test_labels_do_not_change_cutoff_or_predictions(self):
        d = self.d
        X = b.designs(d)["window"]
        def fit():
            return b.fit_candidate(X, d.y, d.train, d.valid, "Forest", "window")
        first = fit()
        d.y.iloc[d.test] = 1 - d.y.iloc[d.test]
        second = fit()
        self.assertEqual(first.threshold, second.threshold)
        np.testing.assert_array_equal(first.score(X.iloc[d.test]), second.score(X.iloc[d.test]))

    def test_cutoff_and_baseline(self):
        y = np.array([0, 1, 0, 1, 0])
        p = np.array([0.1, 0.7, 0.2, 0.9, 0.2])
        cut = b.threshold_for_balance(y, p)
        self.assertEqual(cut, 0.7)
        self.assertEqual(b.metrics(y, p, cut)["balanced_acc"], 1.0)
        normal = b.metrics(y, np.zeros(5), 0.5)
        self.assertEqual(normal["recall"], 0.0)
        self.assertEqual(normal["balanced_acc"], 0.5)
        self.assertEqual(normal["accuracy"], 0.6)
