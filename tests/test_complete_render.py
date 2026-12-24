"""Frame coverage and decoder invariants for the opt-in full-source renderer."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from hive_video.resequence import reassemble_video_from_segments as renderer


class CompleteRenderTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.video = self.root / "source.mp4"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 64))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(6):
                writer.write(np.full((64, 64, 3), 30 + 40 * i, dtype=np.uint8))
        finally:
            writer.release()
        self.segments = self.root / "segments.csv"
        self.segments.write_text(
            "segment_id,source_video,start_frame_idx,end_frame_idx,duration_frames\n"
            f"0,{self.video},0,1,2\n1,{self.video},2,3,2\n2,{self.video},4,5,2\n"
        )
        edges = self.root / "ranked.csv"
        edges.write_text("rank_for_from_segment,from_segment_id,to_segment_id,mean_abs_diff\n")
        order = self.root / "order.csv"
        # The final raw frame belongs in the middle of playback.
        order.write_text("order,segment_id\n0,0\n1,2\n2,1\n")
        self.out = self.root / "out.mp4"
        self.argv = [
            "--segments",
            str(self.segments),
            "--ranked-edges",
            str(edges),
            "--order-csv",
            str(order),
            "--require-complete-order",
            "--out",
            str(self.out),
            "--scale-width",
            "64",
            "--caption-height",
            "40",
            "--segment-chunk-size",
            "1",
            "--safeword-file",
            str(self.root / "STOP"),
            "--all-source-frames",
        ]

    def test_reordered_chunks_preserve_every_ordinal_and_pixel_sequence(self):
        self.assertEqual(renderer.main(self.argv), 0)
        expected = [0, 1, 4, 5, 2, 3]
        with self.out.with_suffix(".frame_mapping.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["output_frame_idx"]) for row in rows], list(range(6)))
        self.assertEqual([int(row["source_frame_idx"]) for row in rows], expected)
        metadata = json.loads(self.out.with_suffix(".metadata.json").read_text())
        self.assertTrue(metadata["all_source_frames"])
        cap = cv2.VideoCapture(str(self.out))
        try:
            for i in expected:
                ok, frame = cap.read()
                self.assertTrue(ok)
                # Two MP4 encodes change flat fields slightly. The tolerance
                # is smaller than half the 40-level spacing between frames.
                self.assertAlmostEqual(float(frame[-32:].mean()), 30 + 40 * i, delta=15)
            self.assertFalse(cap.read()[0])
        finally:
            cap.release()

    def test_partition_must_cover_exactly_the_reported_frames(self):
        original = self.segments.read_text()
        for replacement, message in (
            (",4,4,1", "coverage"),
            (",3,5,3", "overlap"),
            (",5,5,1", "gap"),
            (",4,6,3", "coverage"),
        ):
            with self.subTest(replacement=replacement):
                self.segments.write_text(original.replace(",4,5,2", replacement))
                with self.assertRaisesRegex(ValueError, message):
                    renderer.main(self.argv)
        self.assertFalse(self.out.exists())

    def test_rejects_partial_order_and_overwrite(self):
        for extra in (["--order-start", "1"], ["--max-segments", "2"], ["--overwrite"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    renderer.parse_args(self.argv + extra)

    def test_stale_parts_are_never_reused(self):
        stale = self.root / "out_parts" / "part_0000.frame_mapping.csv"
        stale.parent.mkdir()
        stale.write_text("previous order")
        with self.assertRaises(FileExistsError):
            renderer.main(self.argv)
        self.assertEqual(stale.read_text(), "previous order")
        self.assertFalse(self.out.exists())

    def test_unreadable_terminal_frame_stops_render(self):
        original = cv2.VideoCapture

        def open_video(path):
            capture = original(path)
            if path != str(self.video):
                return capture

            def read():
                if capture.get(cv2.CAP_PROP_POS_FRAMES) == 5:
                    return False, None
                return capture.read()

            broken = mock.Mock(wraps=capture)
            broken.read.side_effect = read
            return broken

        with (
            mock.patch.object(cv2, "VideoCapture", side_effect=open_video),
            self.assertRaisesRegex(RuntimeError, "read source frame 5"),
        ):
            renderer.main(self.argv)
        self.assertFalse(self.out.exists())

    def test_successful_read_at_wrong_position_stops_render(self):
        original = cv2.VideoCapture

        def open_video(path):
            capture = original(path)
            if path != str(self.video):
                return capture
            broken = mock.Mock(wraps=capture)
            # Pretend to seek but stay at the preceding chunk's next frame.
            broken.set.return_value = True
            return broken

        with (
            mock.patch.object(cv2, "VideoCapture", side_effect=open_video),
            self.assertRaisesRegex(RuntimeError, "decoder position 5, got 3"),
        ):
            renderer.main(self.argv)
        self.assertFalse(self.out.exists())

    def test_same_length_wrong_map_fails(self):
        mapping = self.root / "mapping.csv"
        mapping.write_text("output_frame_idx,segment_id,source_frame_idx\n0,0,0\n1,0,0\n")
        with self.assertRaisesRegex(ValueError, "expected segment 0, source frame 1"):
            renderer.verify_complete_mapping(
                mapping, {0: {"start_frame_idx": 0, "end_frame_idx": 1}}, [{"segment_id": 0}]
            )
