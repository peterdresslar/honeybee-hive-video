import json
import unittest

import numpy as np

from hive_video.resequence.adjacency import cross_distances, describe_join


class AdjacencyTests(unittest.TestCase):
    def test_each_cell_matches_scalar_absolute_differences(self) -> None:
        end = np.arange(30, dtype=np.uint8).reshape(10, 3)
        start = 255 - end
        expected = [
            [sum(abs(int(p) - int(q)) for p, q in zip(a, b, strict=True)) / 3 for b in start]
            for a in reversed(end)
        ]
        np.testing.assert_array_equal(cross_distances(end, start), expected)
        result = describe_join(end, start)
        self.assertEqual(result["matrix"], expected)
        self.assertEqual(result["corner"], expected[0][0])
        self.assertEqual(result["lag10"], sum(expected[9 - j][j] for j in range(10)) / 10)
        self.assertEqual(result["mean"], np.mean(expected))
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_known_omissions_on_uniform_motion(self) -> None:
        frames = np.arange(0, 60, 2, dtype=np.uint8)[:, None]
        for gap in range(9):
            with self.subTest(gap=gap):
                result = describe_join(frames[:10], frames[10 + gap : 20 + gap])
                self.assertEqual(result["corner"], 2 * (gap + 1))
                self.assertEqual(result["lag10"], 2 * (gap + 10))
                self.assertEqual(result["rise"], 28)
                self.assertEqual(result["gap_estimate_frames"], gap)

    def test_unreliable_estimates_are_withheld(self) -> None:
        ramp = np.arange(0, 20, 2, dtype=np.uint8)[:, None]
        flat = np.zeros_like(ramp)
        oscillating = ramp.copy()
        oscillating[1::2] += 4
        for name, a, b in [
            ("flat", flat, flat),
            ("zero rise", ramp, ramp),
            ("negative rise", ramp + 4, ramp + 2),
            ("nonmonotone calibration", oscillating, oscillating + 30),
            ("below calibration", ramp, ramp + 19),
            ("above calibration", ramp, ramp + 100),
            ("between two lags", ramp, ramp + 21),
        ]:
            with self.subTest(name=name):
                result = describe_join(a, b)
                self.assertIsNone(result["gap_estimate_frames"])
                json.dumps(result, allow_nan=False)

    def test_invalid_windows_are_rejected(self) -> None:
        valid = np.zeros((10, 3), dtype=np.uint8)
        for bad in (
            valid.tolist(),
            valid.astype(np.float32),
            valid[0],
            valid[:9],
            valid[:, :0],
            valid[:, :1],
            valid[:, :, None],
        ):
            with self.subTest(shape=np.shape(bad)):
                with self.assertRaises(ValueError):
                    cross_distances(bad, valid)
                with self.assertRaises(ValueError):
                    describe_join(valid, bad)
