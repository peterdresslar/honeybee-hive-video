"""The clock stage on a made-up hive: tagged bees, a shuffled video, a pause and a midnight."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import h5py
import numpy as np

from hive_video.resequence import tracking_clock
from hive_video.resequence.frame_clock import CLOCK_FRAMES_PER_DAY

COUNT, PIECE, PAUSE_AT, LOST = 7000, 1000, 4300, 2
# A leap every 103.7 images. Windows 250 apart then see the clock at every phase, and 28 of them
# are enough to predict each leap. The recording starts 20 minutes before midnight.
RATE, FIRST_C = 1 - 1 / 103.7, 86_400 * 3 - 3600 + 1.3
ORDER = [3, 0, 5, 1, 6, 2, 4]  # which piece of the raw file plays 1st, 2nd, ...
BEES, WIDTH, HEIGHT = 40, 320, 240
NAME = "start04__20190609_234000_side1_top.mp4"


def make_hive(root: Path) -> dict:
    """Write a raw video and two days of tracking. Return the truth about both."""
    rng = np.random.default_rng(4)
    # Bees walk in straight lines and turn around at the edges, also while the camera pauses.
    instants = np.arange(COUNT) + LOST * (np.arange(COUNT) >= PAUSE_AT)
    room = np.array([WIDTH - 40, HEIGHT - 40])
    start, step = rng.uniform(0, 2, (BEES, 2)) * room, rng.uniform(-9, 9, (BEES, 2))
    path = np.abs((start + instants[:, None, None] * step + room) % (2 * room) - room) + 20
    clock = np.floor(FIRST_C + RATE * instants).astype(int)

    source = np.concatenate([np.arange(PIECE) + PIECE * raw for raw in ORDER])
    writer = cv2.VideoWriter(str(root / NAME), cv2.VideoWriter_fourcc(*"mp4v"), 25, (WIDTH, HEIGHT))
    for image in np.argsort(source):
        picture = np.full((HEIGHT, WIDTH, 3), 50, np.uint8)
        for x, y in np.rint(path[image]).astype(int).tolist():
            cv2.circle(picture, (x, y), 9, (20, 20, 20), -1)
            cv2.circle(picture, (x, y), 5, (250, 250, 250), -1)
        writer.write(picture)
    writer.release()

    # The tracking has one row per bee and clock frame, in pixels twice as fine as the video.
    tracked = np.flatnonzero(np.diff(clock, prepend=-1))
    frame, bee = np.repeat(clock[tracked], BEES), np.tile(np.arange(BEES), len(tracked))
    xy = np.rint(path[tracked].reshape(-1, 2) * 2).astype(int)
    camera = np.ones(len(frame), int)
    other = rng.integers(0, 600, xy.shape)  # bees seen by the camera on side 0
    frame, bee = np.tile(frame, 2), np.tile(bee, 2)
    xy, camera = np.vstack([xy, other]), np.r_[camera, camera * 0]
    for day in (4, 5):
        mine = frame // CLOCK_FRAMES_PER_DAY == day - 4
        rows = [np.full(mine.sum(), day), frame[mine] % CLOCK_FRAMES_PER_DAY, bee[mine]]
        rows += [xy[mine, 0], xy[mine, 1], camera[mine]]
        with h5py.File(root / f"beetrajectories_{day:03d}.hdf", "w") as handle:
            table = handle.create_group("df")
            table.attrs["nblocks"] = 2
            table["axis1"] = np.arange(mine.sum())
            table["block0_items"] = np.array([b"theta"])
            table["block0_values"] = np.zeros((mine.sum(), 1))
            table["block1_items"] = np.array(
                [b"daynum", b"framenum", b"uid", b"x", b"y", b"camera"]
            )
            table["block1_values"] = np.column_stack(rows).astype(np.int64)
    return {"source": source, "clock": clock}


class ClockStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory())).resolve()
        cls.truth = make_hive(cls.root)
        ranges = "".join(
            f"{i},{cls.root / NAME},{i * PIECE},{(i + 1) * PIECE - 1},{PIECE}\n"
            for i in range(COUNT // PIECE)
        )
        (cls.root / "segments.csv").write_text(
            "segment_id,source_video,start_frame_idx,end_frame_idx,duration_frames\n" + ranges
        )

    def run_stage(self, order: list[int], name: str) -> tuple[dict, Path]:
        table = self.root / f"{name}.csv"
        table.write_text(
            "order,segment_id\n" + "".join(f"{i},{piece}\n" for i, piece in enumerate(order))
        )
        out = self.root / name
        argv = ["--video", str(self.root / NAME), "--segments", str(self.root / "segments.csv")]
        argv += ["--order-csv", str(table), "--tracks", str(self.root), "--out-dir", str(out)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tracking_clock.main([*argv, "--workers", "4"]), 0)
        return json.loads((out / "clock.json").read_text()), out

    def test_right_order_is_confirmed_and_every_frame_numbered(self):
        report, out = self.run_stage(ORDER, "right")
        self.assertEqual((report["decision"], report["reasons"]), ("confirmed", []))
        self.assertEqual(report["pieces_confirmed"], 7)
        self.assertEqual(report["pieces_placed_by_tracking_alone"], 7)
        # This tolerance is 12 ms over the whole hive. Leaps are seen to within one image.
        self.assertAlmostEqual(report["formula"]["rate"], RATE, delta=5e-6)
        (gap,) = report["gaps"]
        self.assertEqual(gap["black_frames"], LOST)
        self.assertEqual(gap["bees_tracked_there"], [0, 0])
        with (out / "frame_clock.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), COUNT + LOST)
        blank = [i for i, row in enumerate(rows) if row["blank"] == "1"]
        self.assertEqual(blank[1] - blank[0], 1)
        self.assertAlmostEqual(blank[0], PAUSE_AT, delta=2)
        images = [row for row in rows if row["blank"] == "0"]
        self.assertEqual(
            [int(row["source_frame_idx"]) for row in images], self.truth["source"].tolist()
        )
        clock = [
            (int(row["tracking_day"]) - 4) * CLOCK_FRAMES_PER_DAY + int(row["tracking_frame"])
            for row in images
        ]
        # Each leap and the pause may land one or two images early or late, nothing else may differ.
        off, leaps = np.array(clock) - self.truth["clock"], np.diff(self.truth["clock"]) == 0
        self.assertLessEqual(np.count_nonzero(off), leaps.sum() + 2 * LOST)
        wrong, turns = np.flatnonzero(off), np.r_[np.flatnonzero(leaps) + 1, PAUSE_AT]
        self.assertLessEqual(np.abs(wrong[:, None] - turns).min(1).max(initial=0), 2)
        self.assertEqual(rows[-1]["clock_time"][:16], "2019-06-10T00:18")
        for name in ("offset.png", "overlay.png", "pieces.csv", "windows.csv"):
            self.assertGreater((out / name).stat().st_size, 0)

    def test_two_swapped_pieces_are_found_and_the_order_gets_no_clock(self):
        wrong = [*ORDER[:2], ORDER[4], ORDER[3], ORDER[2], *ORDER[5:]]
        report, out = self.run_stage(wrong, "wrong")
        self.assertEqual(report["decision"], "not_confirmed")
        self.assertIn("2 of 7 pieces", report["reasons"][0])
        self.assertIsNone(report["frame_clock"])
        self.assertFalse((out / "frame_clock.csv").exists())
        with (out / "pieces.csv").open(newline="") as handle:
            pieces = list(csv.DictReader(handle))
        self.assertEqual([row["confirmed"] for row in pieces], list("1101011"))
        # Tracking alone says how far each piece is from where it belongs.
        moved = [round(int(row["clock_difference"]) / RATE / PIECE) for row in pieces]
        self.assertEqual(moved, [0, 0, 2, 0, -2, 0, 0])


class JudgeTests(unittest.TestCase):
    PIECES = [(0, 999), (1000, 1999), (2000, 2999)]

    def judge(
        self, off: list, black_frames: int = 2, moved: tuple = (1, 0, -2), sparse: tuple = ()
    ) -> tuple[list[bool], list[str]]:
        gap = {"before_image": 1500, "black_frames": black_frames}
        off_by = dict(zip(range(0, 3000, 250), off, strict=True))
        counted = {i for i, value in off_by.items() if value is not None and i not in sparse}
        return tracking_clock.judge(self.PIECES, list(moved), off_by, counted, [gap])

    def test_windows_beside_leaps_and_one_bad_window_per_piece_are_allowed(self):
        off = [1, 0, 0, 0, 0, -44, 0, 0, None, 0, 0, -1]
        self.assertEqual(self.judge(off), ([True, True, True], []))

    def test_a_piece_with_two_bad_windows_is_not_confirmed(self):
        confirmed, reasons = self.judge([0, 0, 0, 0, None, None, None, None, 5, 0, 0, 6])
        self.assertEqual(confirmed, [True, True, False])
        self.assertIn("1 of 3 pieces", reasons[0])

    def test_windows_with_few_moving_bees_do_not_count(self):
        off = [0, 0, 0, 0, -44, 30, 7, -5, 0, 0, 0, 0]
        self.assertEqual(self.judge(off, sparse=(1000, 1250, 1500, 1750)), ([True] * 3, []))

    def test_a_piece_found_elsewhere_is_not_confirmed_however_quiet_the_hive(self):
        quiet = tuple(range(0, 3000, 250))
        for moved in ((0, 4, 0), (0, -1800, 0)):
            with self.subTest(moved=moved):
                confirmed, _ = self.judge([0] * 12, moved=moved, sparse=quiet)
                self.assertEqual(confirmed, [True, False, True])

    def test_a_pause_too_close_to_an_end_to_fit_is_reported(self):
        confirmed, reasons = self.judge([0] * 10 + [1, 1])
        self.assertEqual(confirmed, [True] * 3)
        self.assertRegex(reasons[0], r"last two windows are both \+1 .*near the end")
        self.assertRegex(self.judge([-2, -2] + [0] * 10)[1][1], "near the start")

    def test_a_clock_that_runs_backwards_is_not_confirmed(self):
        self.assertIn("runs backwards at image 1500", self.judge([0] * 12, -3)[1][0])


class InputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.video = self.root / NAME

    def read_map(self, source: list, count: int):
        path = self.root / "map.csv"
        path.write_text(
            "output_frame_idx,source_frame_idx\n"
            + "".join(f"{i},{raw}\n" for i, raw in enumerate(source))
        )
        args = SimpleNamespace(frame_map=path, segments=None, order_csv=None)
        return tracking_clock.read_order(args, self.video, count)

    def test_last_raw_frame_goes_back_into_an_older_map(self):
        source, restored = self.read_map([4, 5, 6, 0, 1, 2, 3], 8)
        self.assertEqual(source.tolist(), [4, 5, 6, 7, 0, 1, 2, 3])
        self.assertEqual(restored, [7])

    def test_other_incomplete_maps_are_refused(self):
        for source, message in (
            ([4, 5, 6, 0, 1, 3], "each of the 7 raw frames"),
            ([4, 5, 6, 0, 1, 1, 3], "6 different frames"),
            ([4, 5, "", 6, 0, 1, 2, 3], "already has black frames"),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, message):
                self.read_map(source, 7)

    def test_only_top_cameras_with_archive_names_have_tracking(self):
        start, side = tracking_clock.recording_of(self.video)
        self.assertEqual((start.isoformat(), side), ("2019-06-09T23:40:00", 1))
        for name in ("start04__20190609_175013_side0_bottom.mp4", "resequenced.mp4"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "top-camera"):
                tracking_clock.recording_of(Path(name))

    def test_missing_days_are_named_with_the_command_that_fetches_them(self):
        start, _ = tracking_clock.recording_of(self.video)
        (self.root / "beetrajectories_004.hdf").touch()
        self.assertEqual(list(tracking_clock.tracking_files(self.root, start, 3000)), [4])
        with self.assertRaisesRegex(FileNotFoundError, "day 5.*fetch-tracking 5 --out-dir"):
            tracking_clock.tracking_files(self.root, start, COUNT)
        with self.assertRaisesRegex(ValueError, "starts on 2019-06-05"):
            tracking_clock.tracking_files(self.root, start.replace(year=2018), COUNT)

    def test_clock_frames_outside_the_loaded_days_hold_no_bees(self):
        edges = np.array([0, 2, 5, 9])  # three clock frames with 2, 3 and 4 bees
        rows = tracking_clock.first_rows(edges, np.arange(-3, 7))
        self.assertEqual(np.diff(rows).tolist(), [0, 0, 0, 2, 3, 4, 0, 0, 0])

    def test_an_existing_results_folder_is_refused(self):
        self.video.touch()
        with mock.patch.multiple(
            tracking_clock,
            require_input_file=lambda path, label: path,
            probe=lambda video: ((320, 240), 8, 25.0),
            tracking_files=lambda *args: {4: self.root},
        ):
            path = self.root / "map.csv"
            path.write_text(
                "output_frame_idx,source_frame_idx\n" + "".join(f"{i},{i}\n" for i in range(8))
            )
            args = SimpleNamespace(
                video=self.video, frame_map=path, tracks=self.root, out_dir=self.root, workers=1
            )
            with self.assertRaisesRegex(FileExistsError, "new folder"):
                tracking_clock.run(args)

    def test_runs_are_cut_every_ten_minutes_without_a_short_rest(self):
        source = np.r_[np.arange(5000, 9000), np.arange(1900)]
        pieces = tracking_clock.split_runs(source)
        self.assertEqual(pieces, [(0, 1799), (1800, 3599), (3600, 3999), (4000, 5899)])
        windows = tracking_clock.plan_windows(source, pieces, np.arange(0, 9000, 12))
        self.assertTrue(all(source[window] % 12 == 0 for window in windows))
        self.assertTrue(all(any(a <= w <= b - 5 for w in windows) for a, b in pieces))


if __name__ == "__main__":
    unittest.main()
