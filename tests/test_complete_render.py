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

from hive_video.resequence import frame_clock
from hive_video.resequence import reassemble_video_from_segments as renderer
from hive_video.resequence.diagnostics.auto_qc_segment_joins import (
    input_fingerprint,
    sha256_file,
)


class CompleteRenderTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.video = self.root / "start04__20190609_175013_side0_top.mp4"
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

    def test_plain_captions_pad_every_number(self):
        with mock.patch.object(renderer, "draw_caption", wraps=renderer.draw_caption) as draw:
            self.assertEqual(renderer.main(self.argv), 0)
        captions = [call.args[1] for call in draw.call_args_list]
        self.assertEqual(
            captions[2],
            "current_frame=000002 current=000:00.080 source_frame=000004 source=000:00.160 "
            "segment=002 order=001 source_order=001",
        )
        self.assertEqual({len(caption) for caption in captions}, {len(captions[2])})

    def write_clock(self, source=(0, 1, 4, 5, 2, 3), decision="confirmed") -> Path:
        """A clock with two images lost before raw frame 5, which plays fourth."""
        fit = {"rate": 0.999, "stretches": [{"first": 0, "c": 242_990.2}, {"first": 3, "c": 0}]}
        fit["stretches"][1]["c"] = fit["stretches"][0]["c"] + 2 * fit["rate"]
        table = self.root / "frame_clock.csv"
        numbered = frame_clock.number_frames(np.array(source), fit)
        frame_clock.write_frame_clock(table, *numbered, first_day=4)
        report = {
            "decision": decision,
            "reasons": [] if decision == "confirmed" else ["1 of 3 pieces do not match"],
            "inputs": {"video": input_fingerprint(self.video, hash_contents=False)},
            "images": len(source),
            "formula": {
                "clock_zero": "2019-06-09T00:00:00",
                "rate": fit["rate"],
                "stretches": [{"first_image": s["first"], "c": s["c"]} for s in fit["stretches"]],
            },
            "frame_clock": {"file": table.name, "sha256": sha256_file(table)},
        }
        path = self.root / "clock.json"
        path.write_text(json.dumps(report))
        return path

    def test_clock_adds_black_frames_times_and_map_columns(self):
        clock = str(self.write_clock())
        captions = []
        draw = renderer.draw_caption

        def record(frame, caption, *style):
            captions.append(caption)
            return draw(frame, caption, *style)

        with mock.patch.object(renderer, "draw_caption", side_effect=record):
            self.assertEqual(renderer.main([*self.argv, "--clock", clock]), 0)
        with self.out.with_suffix(".frame_mapping.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(
            list(rows[0]), [*renderer.MAPPING_FIELDS, *frame_clock.CLOCK_FIELDS]
        )
        self.assertEqual([row["source_frame_idx"] for row in rows], ["0", "1", "4", "", "", *"523"])
        self.assertEqual([row["segment_id"] for row in rows], ["0", "0", "2", "", "", "2", "1", "1"])
        self.assertEqual([row["output_frame_idx"] for row in rows], [str(i) for i in range(8)])
        self.assertEqual(
            [int(row["tracking_frame"]) for row in rows], [242_990 + i for i in range(8)]
        )
        metadata = json.loads(self.out.with_suffix(".metadata.json").read_text())
        self.assertEqual((metadata["output_frame_count"], metadata["black_frame_count"]), (8, 2))
        self.assertEqual(
            captions[2:5],
            [
                "2019-06-09 22:29:57.3   tracking 242992   frame 000002   raw 000004   segment 002",
                "2019-06-09 22:29:57.7   tracking 242993   frame 000003   image missing",
                "2019-06-09 22:29:58.0   tracking 242994   frame 000004   image missing",
            ],
        )
        cap = cv2.VideoCapture(str(self.out))
        try:
            brightness = []
            while (item := cap.read())[0]:
                brightness.append(float(item[1][-32:].mean()))
        finally:
            cap.release()
        self.assertEqual(len(brightness), 8)
        for value, raw in zip(brightness, [0, 1, 4, None, None, 5, 2, 3], strict=True):
            self.assertAlmostEqual(value, 0 if raw is None else 30 + 40 * raw, delta=15)

    def write_other_clock(self, images: int, c: float, name="_side1_") -> Path:
        """A steady clock for the other side of the recording."""
        folder = self.root / f"other{images}"
        folder.mkdir(exist_ok=True)
        video = folder / self.video.name.replace("_side0_", name)
        video.write_bytes(b"the other side")
        fit = {"rate": 0.999, "stretches": [{"first": 0, "c": c}]}
        table = folder / "frame_clock.csv"
        frame_clock.write_frame_clock(
            table, *frame_clock.number_frames(np.arange(images), fit), first_day=4
        )
        report = {
            "decision": "confirmed",
            "reasons": [],
            "inputs": {"video": input_fingerprint(video, hash_contents=False)},
            "frame_clock": {"file": table.name, "sha256": sha256_file(table)},
            "images": images,
            "formula": {
                "clock_zero": "2019-06-09T00:00:00",
                "rate": 0.999,
                "stretches": [{"first_image": 0, "c": c}],
            },
        }
        path = folder / "clock.json"
        path.write_text(json.dumps(report))
        return path

    def test_shorter_side_ends_with_black_frames(self):
        """This side has 8 frames with its gap. The other has 10 and starts 0.16 s later."""
        other = self.write_other_clock(10, 242_990.68)
        argv = [*self.argv, "--clock", str(self.write_clock()), "--other-clock", str(other)]
        with mock.patch.object(renderer, "draw_caption", wraps=renderer.draw_caption) as draw:
            self.assertEqual(renderer.main(argv), 0)
        captions = [call.args[1] for call in draw.call_args_list]
        self.assertEqual(
            captions[-2:],
            [
                "2019-06-09 22:29:59.3   tracking 242998   frame 000008   recording ended",
                "2019-06-09 22:29:59.7   tracking 242999   frame 000009   recording ended",
            ],
        )
        with self.out.with_suffix(".frame_mapping.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["blank"] for row in rows], list("0001100011"))
        self.assertEqual([row["source_frame_idx"] for row in rows[-2:]], ["", ""])
        metadata = json.loads(self.out.with_suffix(".metadata.json").read_text())
        self.assertEqual((metadata["output_frame_count"], metadata["black_frame_count"]), (10, 4))
        self.assertEqual(metadata["black_frames_at_end"], 2)
        self.assertEqual(renderer.video_frame_count(self.out), 10)

    def test_longer_side_stays_as_it_is(self):
        other = self.write_other_clock(7, 242_990.68)
        argv = [*self.argv, "--clock", str(self.write_clock()), "--other-clock", str(other)]
        self.assertEqual(renderer.main(argv), 0)
        self.assertEqual(renderer.video_frame_count(self.out), 8)

    def test_sides_that_show_different_moments_are_refused(self):
        clock = str(self.write_clock())
        for other, message in (
            (self.write_other_clock(10, 242_991.68), "0.49 s apart at the start"),
            (self.write_other_clock(9, 242_990.68, "_side0_"), "two sides of one recording"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                renderer.main([*self.argv, "--clock", clock, "--other-clock", str(other)])
            self.assertFalse(self.out.exists())

    def test_a_clock_must_confirm_exactly_this_render(self):
        for clock, message in (
            (lambda: self.write_clock(decision="not_confirmed"), "1 of 3 pieces do not match"),
            (lambda: self.write_clock(source=(0, 1, 2, 3, 4, 5)), "different order of frames"),
            (lambda: self.write_clock(source=(0, 1, 4, 5, 2)), "different order of frames"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                renderer.main([*self.argv, "--clock", str(clock())])
            self.assertFalse(self.out.exists())
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit):
                renderer.parse_args([*self.argv[:-1], "--clock", "clock.json"])
        self.assertIn("--clock requires --all-source-frames", stderr.getvalue())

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
