"""Fitting a clock to made-up windows, and numbering frames with it."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hive_video.resequence import frame_clock
from hive_video.resequence.diagnostics.auto_qc_segment_joins import (
    input_fingerprint,
    sha256_file,
)

RATE, FIRST_C, STEP_AT = 0.99899, 1000.4, 150_000


def true_clock(images: np.ndarray, step: float) -> np.ndarray:
    """Clock frame of each image, for a camera that lost images just before STEP_AT."""
    return np.floor(FIRST_C + RATE * images + step * RATE * (images >= STEP_AT)).astype(int)


class FitTests(unittest.TestCase):
    def fit(self, step: float) -> dict:
        windows = np.arange(3, 260_000, 250)
        clock = true_clock(windows, step)
        clock[[40, 300, 301, 700]] += [35, -80, 60, 7]  # windows that matched the wrong place
        fit = frame_clock.fit_clock(windows, clock)
        images = np.arange(260_000)
        exact = true_clock(images, step)
        before = np.flatnonzero(np.diff(exact) == 0)
        near_step = np.abs(before - STEP_AT) < 500
        watched = before[~near_step][::12]
        for part in fit["stretches"][1:]:
            part["first"] = STEP_AT  # the clock stage finds the image itself, from the video
        frame_clock.sharpen(fit, watched, exact[watched])
        # A leap may land one image early or late, so a few images beside leaps are off by one.
        off = np.floor(frame_clock.clock_at(fit, images)) - exact
        self.assertLessEqual(np.abs(off).max(), 1)
        self.assertLess(np.count_nonzero(off), 20)
        self.assertTrue(np.isin(np.flatnonzero(off), [before, before + 1, before + 2]).all())
        self.assertAlmostEqual(fit["rate"], RATE, delta=3e-8)
        return fit

    def test_steady_recording_has_one_stretch(self):
        self.assertEqual(len(self.fit(0)["stretches"]), 1)

    def test_lost_images_are_counted(self):
        for lost in (1, 2, 90):
            with self.subTest(lost=lost):
                fit = self.fit(lost)
                self.assertEqual(len(fit["stretches"]), 2)
                self.assertEqual(frame_clock.missing_images(fit, 1), lost)

    def test_a_step_is_searched_for_past_windows_that_matched_nothing(self):
        windows = np.arange(3, 260_000, 250)
        clock = true_clock(windows, 2)
        k = int(np.searchsorted(windows, STEP_AT))
        clock[k - 2 : k + 3] += [31, -7, 55, 12, -90]  # five bad windows around the pause
        (_, after) = frame_clock.fit_clock(windows, clock)["stretches"]
        self.assertEqual(after["between"], (windows[k - 3], windows[k + 3]))

    def test_repeated_images_make_the_clock_run_backwards(self):
        fit = self.fit(-3)
        self.assertEqual(frame_clock.missing_images(fit, 1), -3)
        with self.assertRaisesRegex(ValueError, "backwards at image 150000"):
            frame_clock.number_frames(np.arange(260_000), fit)

    def test_too_little_evidence_is_refused(self):
        with self.assertRaisesRegex(ValueError, "at least 20 windows"):
            frame_clock.fit_clock(np.arange(19) * 250, np.arange(19) * 250)
        fit = {"rate": RATE, "stretches": [{"first": 0, "c": FIRST_C}]}
        with self.assertRaisesRegex(ValueError, "at least 8 watched leaps"):
            frame_clock.sharpen(fit, np.arange(7), np.arange(7))


class NumberingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        midnight = frame_clock.CLOCK_FRAMES_PER_DAY
        # Two images lost after the third, and midnight between the fourth and fifth.
        self.fit = {
            "rate": 0.999,
            "stretches": [{"first": 0, "c": midnight - 5.5}, {"first": 3, "c": midnight - 3.502}],
        }
        self.source = np.array([7, 8, 9, 2, 3, 4])

    def test_black_frames_fill_the_gap_and_the_day_changes_at_midnight(self):
        source, clock = frame_clock.number_frames(self.source, self.fit)
        self.assertEqual(source.tolist(), [7, 8, 9, -1, -1, 2, 3, 4])
        np.testing.assert_allclose(np.diff(clock[2:6]), 0.999, atol=1e-9)
        path = self.root / "frame_clock.csv"
        frame_clock.write_frame_clock(path, source, clock, first_day=4)
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(list(rows[0]), frame_clock.FRAME_CLOCK_FIELDS)
        self.assertEqual([row["output_frame_idx"] for row in rows], [str(i) for i in range(8)])
        self.assertEqual(
            [row["source_frame_idx"] for row in rows], ["7", "8", "9", "", "", "2", "3", "4"]
        )
        self.assertEqual([row["blank"] for row in rows], list("00011000"))
        self.assertEqual(
            [(row["tracking_day"], row["tracking_frame"]) for row in rows],
            [("4", str(259_194 + i)) for i in range(6)] + [("5", "0"), ("5", "1")],
        )
        self.assertEqual(rows[0]["clock_time"], "2019-06-09T23:59:58.166")
        self.assertEqual(rows[6]["clock_time"], "2019-06-10T00:00:00.164")

    def test_a_clock_is_only_read_for_the_video_and_order_it_confirms(self):
        video, table = self.root / "video.mp4", self.root / "frame_clock.csv"
        video.write_bytes(b"a video")
        numbered = frame_clock.number_frames(self.source, self.fit)
        frame_clock.write_frame_clock(table, *numbered, first_day=4)
        report = {
            "decision": "confirmed",
            "reasons": [],
            "inputs": {"video": input_fingerprint(video, hash_contents=False)},
            "frame_clock": {"file": table.name, "sha256": sha256_file(table)},
        }
        path = self.root / "clock.json"

        def read(**changes):
            path.write_text(json.dumps({**report, **changes}))
            return frame_clock.read_frame_clock(path, video)

        self.assertEqual(len(read()), 8)
        with self.assertRaisesRegex(ValueError, "did not confirm.*piece 3 is misplaced"):
            read(decision="not_confirmed", reasons=["piece 3 is misplaced"])
        table.write_text(table.read_text().replace("23:59:58.166", "23:59:58.167"))
        with self.assertRaisesRegex(ValueError, "changed since the clock stage"):
            read()
        video.write_bytes(b"another video")
        with self.assertRaisesRegex(ValueError, "made for another video"):
            read()


if __name__ == "__main__":
    unittest.main()
