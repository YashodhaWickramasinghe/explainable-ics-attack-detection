import unittest
import pandas as pd
from align_recordings import align_seconds


class AlignmentChecks(unittest.TestCase):
    def setUp(self):
        f = pd.DataFrame({"session_id": ["A", "A"],
                          "time": pd.date_range("2024-01-01", periods=2, freq="s", tz="UTC")})
        self.a = f.assign(tank_1=[1, 2])
        self.b = f.assign(size=[80, 90])
        self.c = f.assign(tcp_pkt_no=[6, 2])

    def test_join_uses_time(self):
        out = align_seconds(self.a, self.b.iloc[::-1], self.c)
        self.assertEqual(out["size"].tolist(), [80, 90])

    def test_duplicate_key_rejected(self):
        with self.assertRaises(ValueError):
            align_seconds(pd.concat([self.a, self.a]), self.b, self.c)

    def test_no_silent_drop(self):
        with self.assertRaises(ValueError):
            align_seconds(self.a, self.b.iloc[:1], self.c)

    def test_unconfirmed_timezone_rejected(self):
        self.a["time"] = self.a.time.dt.tz_localize(None)
        with self.assertRaises(ValueError):
            align_seconds(self.a, self.b, self.c)


class BlockChecks(unittest.TestCase):
    def test_inferred_blocks_are_isolated(self):
        from wdt import recording_blocks, GROUPS
        times = ["2021-04-09 18:23:00", "2021-04-19 15:37:00", "2021-04-09 11:31:00",
                 "2021-04-09 19:42:00", "2022-02-21 14:45:00"]
        frame = pd.DataFrame({"time": times, "time_1": times})
        self.assertEqual(recording_blocks(frame).tolist(), GROUPS)
        frame.loc[0, ["time", "time_1"]] = "2024-02-20 00:00:00"
        with self.assertRaises(ValueError):
            recording_blocks(frame)
