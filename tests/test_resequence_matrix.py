"""End-to-end invariants for the experimental 2019 matrix profile."""

import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from hive_video.resequence import build_segments_from_jumps as build
from hive_video.resequence import cli, workflow
from hive_video.resequence.diagnostics import auto_qc_segment_joins as qc


class CandidateTests(unittest.TestCase):
    def test_irregular_piece_resets_cadence_and_veto_is_preserved(self):
        # A partial piece followed by three blocks, then a near-multiple.
        self.assertEqual(build.interior_cuts([1757, 7157], 10757, 1800, {3557}), [5357])
        with self.assertRaises(ValueError):
            build.interior_cuts([], 3600, 0, set())

    def test_start03_side1_boundaries(self):
        expected = [14399, 32357, 61157, 152957, 224957, 230357, 237557]
        # Source cut coordinates shift by 42 at the 1,758-frame piece.
        boundaries = list(range(1799, 28800, 1800)) + list(range(30557, 250157, 1800))
        known = sorted(set(boundaries) - set(expected))
        self.assertEqual(len(known), 131)
        self.assertEqual(build.interior_cuts(known, 250158, 1800, set()), expected)

    def test_candidate_audit_and_no_rejected_cuts_reintroduced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cuts = root / "review.csv"
            output = root / "segments.csv"
            cuts.write_text("keep,prev_frame_idx\n0,1799\n1,5399\n")
            with (
                patch.object(build, "probe_video", return_value=(9000, 25, 360)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                build.main(
                    [
                        str(root / "raw.mp4"),
                        "--out",
                        str(output),
                        "--input-kind",
                        "cut-review",
                        "--jumps",
                        str(cuts),
                        "--piece-frames",
                        "1800",
                    ]
                )
            self.assertEqual(
                json.loads(output.with_suffix(".metadata.json").read_text())[
                    "added_cut_prev_frames"
                ],
                [3599, 7199],
            )
            with output.open() as stream:
                self.assertEqual(
                    [int(r["end_frame_idx"]) for r in csv.DictReader(stream)],
                    [3599, 5399, 7199, 8999],
                )

    def test_short_or_incomplete_source_stops_before_solving(self):
        info = qc.detector.VideoInfo(2, 2, 25, 1)
        for count, received in [(9, 9), (12, 11), (12, 13)]:
            piece = qc.Segment(0, None, 0, count - 1, count)
            with (
                self.subTest(count=count, received=received),
                patch.object(qc.detector, "stream_gray_frames", return_value=[bytes(4)] * received),
                self.assertRaises(ValueError),
            ):
                qc.boundary_windows(Path("source"), {0: piece}, info, 2, 2, 0, 0)

    def test_flat_even_when_direct_distance_is_unique_requires_review(self):
        windows = {i: np.full((10, 2), i * 50, dtype=np.uint8) for i in range(3)}
        starts = {0: windows[2], 1: windows[0], 2: windows[1]}
        pieces = {i: qc.Segment(i, None, 20 * i, 20 * i + 19, 20) for i in windows}
        frames = {
            20 * i + j: f.tobytes()
            for i in pieces
            for j, f in enumerate(np.vstack((starts[i], windows[i])))
        }
        direct = qc.score_joins(
            pieces,
            [0, 1, 2],
            frames,
            qc.DetectorMetadata(2, 1, 2, 1),
            60,
            15,
            2,
            True,
            all_source_frames=True,
        )
        self.assertTrue(all(s.decision == "auto_pass" for s in direct))
        checked, details = qc.review_adjacency(direct, starts, windows, 2, True)
        self.assertEqual(checked[-1].possible_successor_count, 2)
        self.assertTrue(all("nonpositive_distance_rise" in s.reasons for s in checked))
        self.assertTrue(all(d["gap_estimate_frames"] is None for d in details))

    def test_competing_predecessor_alone_can_flag_a_join(self):
        ends = {i: np.arange(i, i + 10, dtype=np.uint8).reshape(10, 1) for i in (0, 1, 2)}
        starts = {
            i: np.arange(k, k + 10, dtype=np.uint8).reshape(10, 1)
            for i, k in enumerate((100, 10, 45))
        }
        pieces = {i: qc.Segment(i, None, 20 * i, 20 * i + 19, 20) for i in ends}
        frames = {
            20 * i + j: f.tobytes()
            for i in pieces
            for j, f in enumerate(np.vstack((starts[i], ends[i])))
        }
        direct = qc.score_joins(
            pieces,
            [0, 1, 2],
            frames,
            qc.DetectorMetadata(1, 1, 2, 1),
            60,
            15,
            2,
            True,
            all_source_frames=True,
        )
        self.assertEqual(direct[0].decision, "auto_pass")
        checked, _ = qc.review_adjacency(direct, starts, ends, 2, True)
        self.assertIn("predecessor_margin_below_min", checked[0].reasons)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Local FFmpeg required")
class MatrixWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.video = self.root / "source.mp4"
        self.out = self.root / "v2"

    def run_fixture(self, order):
        # Shuffled ramps with nonzero MAD. No external recordings or approvals.
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (96, 64))
        self.assertTrue(writer.isOpened())
        try:
            levels = np.cumsum([1, 2, 3, 2] * 25)
            for k in order:
                for level in levels[k * 25 : k * 25 + 25]:
                    writer.write(np.full((64, 96, 3), 25 + level, dtype=np.uint8))
        finally:
            writer.release()
        return workflow.run_resequence(self.video, self.out, profile="edmond-2019-v2")

    def test_complete_reordered_video(self):
        run = self.run_fixture([2, 0, 3, 1])
        self.assertEqual(run["status"], "complete")
        self.assertIn("scipy", run["software"]["packages"])
        with (self.out / "order/global_order.csv").open() as stream:
            self.assertEqual([int(r["segment_id"]) for r in csv.DictReader(stream)], [1, 3, 0, 2])
        with (self.out / "output/resequenced.archival.frame_mapping.csv").open() as stream:
            self.assertEqual(
                [int(r["source_frame_idx"]) for r in csv.DictReader(stream)],
                [k * 25 + j for k in [1, 3, 0, 2] for j in range(25)],
            )
        report = json.loads((self.out / "review/auto_qc.summary.json").read_text())
        self.assertEqual(len(report["adjacency"]), 3)
        self.assertTrue(all(x["rise"] > 0 for x in report["adjacency"]))
        self.assertTrue(report["settings"]["all_source_frames"])
        with (self.out / "review/auto_qc.join_scores.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for summary, row in zip(report["adjacency"], rows, strict=True):
            self.assertEqual(float(row["rise"]), summary["rise"])
            self.assertEqual(int(row["predecessor_rank"]), 1)
            self.assertIn("gap_estimate_frames", row)
        wrong = run["commands"]["render"].copy()
        wrong.remove("--all-source-frames")
        with self.assertRaisesRegex(ValueError, "endpoint policy"):
            cli.main(wrong)

    def test_ambiguous_input_stops_and_binds_review(self):
        run = self.run_fixture([2, 0, 2, 1])
        self.assertEqual(run["status"], "manual_review_required")
        self.assertFalse((self.out / "output").exists())
        self.assertTrue(Path(run["review_video"]).is_file())
        order = self.out / "order/global_order.csv"
        content = order.read_bytes()
        order.write_bytes(content + b"\n")
        with self.assertRaisesRegex(ValueError, "stale"):
            workflow.approve_resequence(self.out, reviewer="test", note="fixture only")
        order.write_bytes(content)
        result = workflow.approve_resequence(self.out, reviewer="test", note="fixture only")
        self.assertEqual(result["status"], "complete")
