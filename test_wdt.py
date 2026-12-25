"""Run with python -m unittest -v from the repository root."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np
import wdt


class DetectionChecks(unittest.TestCase):
    def setUp(self):
        self.frame = wdt.example_data()
        self.split = wdt.split(self.frame)

    def test_no_answers_in_inputs(self):
        f = self.frame.assign(binary_attack=1, binary_label=1, target=1, attack=1, label=1)
        f["physical_label_n"] = 1 - f["physical_label_n"]
        pd.testing.assert_frame_equal(wdt.features(f), self.split.X)

    def test_wrong_codes_rejected(self):
        for bad in [np.nan, 2, -1]:
            f = self.frame.copy()
            f.loc[0, "network_label_n"] = bad
            with self.assertRaises(ValueError):
                wdt.targets(f)

    def test_group_separation(self):
        d = self.split
        groups = [set(d.group.iloc[ix]) for ix in (d.train, d.valid, d.test)]
        self.assertEqual(groups, [{"Attack1","Attack2","Normal"},{"Attack3"},{"Attack4"}])

    def test_local_formats(self):
        with TemporaryDirectory() as folder:
            for session, part in self.frame.groupby("session_id"):
                part.drop(columns="session_id").to_csv(Path(folder)/(session + ".csv"), index=False)
            d = wdt.split(wdt.read_local(folder))
            self.assertEqual(len(d.test), len(self.split.test))
            self.frame.to_csv(Path(folder)/"CyberPhysical.csv", index=False)
            d = wdt.split(wdt.read_local(folder))
            self.assertEqual(len(d.X), len(self.frame))

    def test_legacy_header_with_session_id(self):
        with TemporaryDirectory() as folder:
            names = ["Label_n" if c.endswith("_label_n") else "Label" if c.endswith("_label")
                     else "Time" if c in ("time", "time_1") else c for c in wdt.ORIGINAL]
            names[-2:] = [" label_n", " label"]
            row = pd.DataFrame([range(len(names))], columns=names)
            row.insert(4, "session_id", "Attack1")
            row.to_csv(Path(folder)/"CyberPhysical.csv", index=False)
            loaded = wdt.read_local(folder)
            self.assertEqual(loaded.session_id.iloc[0], "Attack1")
            self.assertEqual(loaded.physical_label_n.iloc[0], wdt.ORIGINAL.index("physical_label_n"))
            self.assertEqual(loaded.network_label_n.iloc[0], wdt.ORIGINAL.index("network_label_n"))

    def test_session_mismatch_rejected(self):
        with TemporaryDirectory() as folder:
            self.frame.to_csv(Path(folder)/"Attack1.csv", index=False)
            with self.assertRaisesRegex(ValueError, "disagree"):
                wdt.read_local(folder)

    def test_test_labels_cannot_change_outputs(self):
        d = self.split
        a = wdt.train(d, "rf")
        d.y.iloc[d.test] = 1 - d.y.iloc[d.test]
        b = wdt.train(d, "rf")
        self.assertEqual(a.threshold, b.threshold)
        pd.testing.assert_frame_equal(a.alerts(d.X.iloc[d.test]), b.alerts(d.X.iloc[d.test]))

    def test_transform_fit_on_train_only(self):
        d = self.split
        d.X.loc[d.test, "flow_sensor_1"] = 1000000
        fit = wdt.train(d, "rf")
        field = fit.base[0].transformers_[0][2].index("flow_sensor_1")
        impute = fit.base[0].named_transformers_["num"].steps[0][1]
        self.assertAlmostEqual(impute.statistics_[field], d.X.iloc[d.train]["flow_sensor_1"].median())

    def test_held_out_scores_are_continuous(self):
        d = self.split
        fit = wdt.train(d, "rf")
        p = fit.score(d.X.iloc[d.test])
        self.assertEqual(len(p), len(d.test))
        self.assertTrue(np.any((p > 0) & (p < 1)))


if __name__ == "__main__":
    unittest.main()
