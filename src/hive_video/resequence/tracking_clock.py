"""Check a resequenced recording against the bee tracking, and number its frames (HV-R006).

The published 2019 tracking (Zenodo record 7298798) says where every tagged bee was at each clock
frame, three per second. This stage finds the tags in short windows of video and asks which clock
frame puts the tracked bees on top of them. It never looks at how segments were joined, so it checks
their order independently of the join scores.

It works on the original files of the top cameras. "Image" means a camera image in playback order,
counted from zero without black frames.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import multiprocessing
import os
import subprocess
import tempfile
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from hive_video._binaries import resolve_binary
from hive_video.download import FILENAME_RE

from . import frame_clock
from .diagnostics.auto_qc_segment_joins import (
    input_fingerprint,
    load_complete_order,
    load_segments,
    require_input_file,
    sha256_file,
    write_json_atomically,
)
from .frame_clock import (
    CLOCK_FRAMES_PER_DAY,
    CLOCK_FRAMES_PER_SECOND,
    FEWEST_LEAPS,
    TRACKING_DAY_0,
    clock_at,
)

METHOD_NAME, METHOD_VERSION = "bee_tracking_clock", "1.1"
WINDOW, STRIDE = 6, 250  # images per window, and between window starts
PIECE = 1800  # images checked together: ten minutes, the archive's shuffled unit
SHORTEST_PIECE = 250  # a shorter rest joins the piece before it
SEARCH = (-450, 120)  # clock frames to try around three images per second
CAP = 15  # px, bees further than this from any tag all count the same
HIT = 5  # px, a bee this close to a tag counts as matched
CLEAR = 2  # px, a clear match beats every other offset by more than this
MOVING = 40  # sightings of moving bees a window needs to count for or against a piece
PLACE_STEP = 3  # clock frames between the places tried when a piece is searched for
TOP_VIEW = 3100  # tracking px, the top cameras see y up to about 3,020
LEAPS_TO_WATCH = 20

Size = tuple[int, int]  # width, height in px
Tags = dict[int, list[np.ndarray]]  # first image of a window: (tags, 2) pixel centres per image


def default_workers() -> int:
    """Every core given to this job, or all but four of an ordinary computer."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return max(1, (os.cpu_count() or 1) - 4)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hive-video resequence clock",
        description=(
            "Check the segment order against the published 2019 bee tracking and give every frame "
            "its tracking frame and time. Give the order as --segments and --order-csv, or as the "
            "--frame-map of an earlier render. Needs the hive-video[tracking] extra."
        ),
    )
    parser.add_argument(
        "--video", type=Path, required=True, help="Camera original, named as in the archive."
    )
    parser.add_argument("--segments", type=Path)
    parser.add_argument("--order-csv", type=Path)
    parser.add_argument("--frame-map", type=Path)
    parser.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help="Folder with beetrajectories_NNN.hdf for each day, see the fetch-tracking stage.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="New folder for the results.")
    parser.add_argument("--workers", type=int, default=default_workers())
    args = parser.parse_args(argv)
    if (args.segments is None) != (args.order_csv is None):
        parser.error("--segments and --order-csv go together")
    if (args.segments is None) == (args.frame_map is None):
        parser.error("give either --segments with --order-csv, or --frame-map")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


# --- Order of the images


def recording_of(video: Path) -> tuple[dt.datetime, int]:
    """Local start time and side, from the archive's file name."""
    match = FILENAME_RE.match(video.name)
    if match is None or match["panel"] != "top" or match["side"] not in "01":
        raise ValueError(
            "Expected a top-camera original named as in the archive, such as "
            f"start04__20190609_175013_side0_top.mp4, got {video.name}"
        )
    return dt.datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S"), int(match["side"])


def read_order(args: argparse.Namespace, video: Path, count: int) -> tuple[np.ndarray, list[int]]:
    """Raw frame of each image, and any raw frame that had to be put back into an older map."""
    restored: list[int] = []
    if args.frame_map is None:
        segments = load_segments(require_input_file(args.segments, "Segments CSV"), video)
        order = load_complete_order(require_input_file(args.order_csv, "Order CSV"), segments)
        ranges = [(segments[i].start_frame_idx, segments[i].end_frame_idx + 1) for i in order]
        source = np.concatenate([np.arange(first, stop) for first, stop in ranges])
    else:
        with require_input_file(args.frame_map, "Frame map").open(newline="") as handle:
            rows = [(r["output_frame_idx"], r["source_frame_idx"]) for r in csv.DictReader(handle)]
        if any(not raw for _, raw in rows):
            raise ValueError(
                f"{args.frame_map} already has black frames. Give the map without them"
            )
        pairs = np.array(rows, dtype=int).reshape(-1, 2)
        if not np.array_equal(pairs[:, 0], np.arange(len(pairs))):
            raise ValueError(f"Output frames must count 0, 1, 2, ... in {args.frame_map}")
        source = pairs[:, 1]
        if len(source) == count - 1 and count - 1 not in source and count - 2 in source:
            # Profile edmond-2019-v1 leaves out the last raw frame. It belongs after the one before.
            source = np.insert(source, np.flatnonzero(source == count - 2)[0] + 1, count - 1)
            restored = [count - 1]
    if not np.array_equal(np.sort(source), np.arange(count)):
        raise ValueError(
            f"The order must hold each of the {count} raw frames of {video.name} once. It has "
            f"{len(source)} entries and {len(np.unique(source))} different frames"
        )
    return source, restored


def split_runs(source: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) image of each run that is continuous in the raw file, cut every ten minutes."""
    joins = np.flatnonzero(np.diff(source) != 1) + 1
    pieces = []
    for start, stop in pairwise([0, *joins.tolist(), len(source)]):
        cuts = list(range(start, stop, PIECE))
        if len(cuts) > 1 and stop - cuts[-1] < SHORTEST_PIECE:
            cuts.pop()
        pieces += [(a, b - 1) for a, b in pairwise([*cuts, stop])]
    return pieces


def plan_windows(source: np.ndarray, pieces: list[tuple[int, int]], keys: np.ndarray) -> list[int]:
    """One window every STRIDE images of each piece, starting on a keyframe if there is one."""
    is_key, starts = np.isin(source, keys), []
    for first, last in pieces:
        for left in range(first, last - WINDOW + 2, STRIDE):
            options = np.arange(left, min(left + STRIDE, last - WINDOW + 2))
            on_key = options[is_key[options]]
            starts.append(int(on_key[0] if len(on_key) else options[0]))
    return starts


# --- Tags in the video

ANGLES = np.deg2rad(np.arange(0, 360, 30))
RIM = [(round(7.6 * np.cos(a)), round(7.6 * np.sin(a))) for a in ANGLES]
_Y, _X = np.mgrid[-5:6, -5:6]
DISC = (np.hypot(_X, _Y) <= 4.8).astype(np.float32)
DISC /= DISC.sum()
RING = np.zeros((17, 17), np.float32)
for _dx, _dy in RIM:
    RING[8 + _dy, 8 + _dx] += 1 / len(RIM)


def find_tags(image: np.ndarray) -> np.ndarray:
    """Centres of bee tags in a grey image: white discs about 10 px wide with a dark rim."""
    margin, (height, width) = 10, image.shape
    smooth = cv2.GaussianBlur(image, (3, 3), 0)
    core = cv2.filter2D(smooth, cv2.CV_32F, DISC)
    contrast = core - cv2.filter2D(smooth, cv2.CV_32F, RING)
    contrast[:margin] = contrast[-margin:] = 0
    contrast[:, :margin] = contrast[:, -margin:] = 0
    spot = np.flatnonzero(contrast > 45)
    limit, pixel = core.ravel()[spot] - 45, smooth.ravel()
    dark = sum((pixel[spot + dy * width + dx] < limit).astype(int) for dx, dy in RIM)
    spot = spot[dark >= 11]  # at least 11 of the 12 points on the rim are dark
    score = np.zeros(height * width, np.float32)
    score[spot] = contrast.ravel()[spot]
    highest = cv2.dilate(score.reshape(height, width), np.ones((11, 11), np.uint8)).ravel()
    spot = spot[score[spot] == highest[spot]]
    return np.c_[spot % width, spot // width].astype(np.int16)


def probe(video: Path) -> tuple[Size, int, float]:
    capture = cv2.VideoCapture(str(video))
    try:
        width, height, count, fps = (
            capture.get(k)
            for k in (
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FRAME_COUNT,
                cv2.CAP_PROP_FPS,
            )
        )
    finally:
        capture.release()
    if count < 1 or fps <= 0:
        raise ValueError(f"Cannot read {video}")
    return (int(width), int(height)), int(count), fps


def keyframes(video: Path) -> np.ndarray:
    """Raw frames that decode on their own, from the MP4 index. Windows that start there read fast."""
    with video.open("rb") as handle:
        while header := handle.read(8):
            size, used = int.from_bytes(header[:4], "big"), 8
            if size == 1:
                size, used = int.from_bytes(handle.read(8), "big"), 16
            if header[4:] == b"moov":
                index = handle.read(size - used)
                at = index.find(b"stss") + 8
                if at < 8:
                    break
                count = int.from_bytes(index[at : at + 4], "big")
                return np.frombuffer(index, ">u4", count, at + 4).astype(int) - 1
            handle.seek(size - used, os.SEEK_CUR)
    return np.array([], int)


def read_frames(
    first: int, count: int, video: str, size: Size, fps: float, ffmpeg: str
) -> np.ndarray:
    """Decode ``count`` consecutive raw frames in grey, as an array (count, height, width)."""
    command = [ffmpeg, "-nostdin", "-v", "error", "-threads", "2", "-ss", f"{first / fps:.6f}"]
    command += ["-i", video, "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip()[-2000:]
        raise RuntimeError(f"Cannot decode raw frames from {first} of {video}: {reason}")
    frames = np.frombuffer(result.stdout, np.uint8).reshape(-1, size[1], size[0])
    if len(frames) != count:
        raise RuntimeError(
            f"Expected {count} raw frames from {first}, decoded {len(frames)}: {video}"
        )
    return frames


def _start_worker() -> None:
    cv2.setNumThreads(1)


def _window_tags(job: tuple) -> tuple[int, list[np.ndarray]]:
    image, first, count, reader = job
    return image, [find_tags(frame) for frame in read_frames(first, count, *reader)]


def collect_tags(jobs: list[tuple[int, int, int]], reader: tuple, pool: Any) -> Tags:
    """Tags for each (first image, its raw frame, number of images)."""
    found = dict(pool.imap_unordered(_window_tags, [(*job, reader) for job in jobs]))
    return dict(sorted(found.items()))


def collect_spans(
    spans: list[tuple[int, int]], source: np.ndarray, reader: tuple, pool: Any, longest: int = 60
) -> Tags:
    """Tags of every image in each (first, last) span. Spans may overlap and may cross joins."""
    wanted = np.unique(np.concatenate([np.arange(first, last + 1) for first, last in spans]))
    raw = source[wanted]
    breaks = np.flatnonzero((np.diff(wanted) != 1) | (np.diff(raw) != 1)) + 1
    jobs = [
        (int(wanted[k]), int(raw[k]), min(longest, b - k))
        for a, b in pairwise([0, *breaks.tolist(), len(wanted)])
        for k in range(a, b, longest)
    ]
    found = collect_tags(jobs, reader, pool)
    tags = {image + k: t for image, window in found.items() for k, t in enumerate(window)}
    return {first: [tags[i] for i in range(first, last + 1)] for first, last in spans}


# --- Tracking


def tracking_files(folder: Path, start: dt.datetime, images: int) -> dict[int, Path]:
    """The day files that cover a recording."""
    if start < TRACKING_DAY_0:
        raise ValueError(f"The 2019 tracking starts on {TRACKING_DAY_0.date()}, not on {start}")
    end = start + dt.timedelta(seconds=images / CLOCK_FRAMES_PER_SECOND)
    days = range((start - TRACKING_DAY_0).days, (end - TRACKING_DAY_0).days + 1)
    files = {day: folder / f"beetrajectories_{day:03d}.hdf" for day in days}
    if missing := [str(day) for day, path in files.items() if not path.is_file()]:
        raise FileNotFoundError(
            f"No tracking in {folder} for day {' and '.join(missing)}. Fetch it with: "
            f"hive-video resequence fetch-tracking {' '.join(missing)} --out-dir {folder}"
        )
    return files


def _read_day(job: tuple[Path, int, int], rows: int = 4_000_000) -> tuple[np.ndarray, ...]:
    """One day's positions in one side's top view, sorted by clock frame.

    Returns the clock frame, bee and position (x, y in tracking px) of each detection, and whether
    the bee was moving: more than 8 tracking px per clock frame, a few mm per second.
    """
    path, day, side = job
    parts = []
    with h5py.File(path, "r") as handle:
        table, where = handle["df"], {}  # a pandas table: columns of one type share a block
        for block in range(int(table.attrs["nblocks"])):
            for position, name in enumerate(table[f"block{block}_items"][:]):
                where[name.decode()] = (f"block{block}_values", position)
        names = ("daynum", "framenum", "uid", "x", "y", "camera")
        if missing := [name for name in names if name not in where]:
            raise ValueError(f"{path} has no column {missing}")
        for first in range(0, len(table["axis1"]), rows):
            blocks = {b: table[b][first : first + rows] for b in {where[n][0] for n in names}}
            column = {name: blocks[where[name][0]][:, where[name][1]] for name in names}
            if (column["daynum"] != day).any():
                raise ValueError(f"{path} holds rows from a day other than {day}")
            keep = (column["camera"] == side) & (column["y"] < TOP_VIEW)
            position = np.c_[column["x"][keep], column["y"][keep]].astype(np.float32)
            identity = (column[name][keep].astype(np.int32) for name in ("framenum", "uid"))
            parts.append((*identity, position))
    frame, bee, xy = (np.concatenate(part) for part in zip(*parts, strict=True))
    by_bee = np.lexsort((frame, bee))
    frame, bee, xy = frame[by_bee], bee[by_bee], xy[by_bee]
    gap, step = np.diff(frame), np.hypot(*np.diff(xy, axis=0).T)
    pace = np.where((np.diff(bee) == 0) & (gap > 0) & (gap <= 3), step / np.maximum(gap, 1), 0)
    moving = np.maximum(np.r_[0, pace], np.r_[pace, 0]) > 8
    by_time = np.argsort(frame, kind="stable")
    return frame[by_time], bee[by_time], xy[by_time], moving[by_time]


def load_tracks(files: dict[int, Path], side: int, pool: Any) -> dict[str, Any]:
    """Positions sorted by clock value, counted from midnight at the start of the first day."""
    days = pool.map(_read_day, [(path, day, side) for day, path in files.items()], chunksize=1)
    parts = [(part[0] + i * CLOCK_FRAMES_PER_DAY, *part[1:]) for i, part in enumerate(days)]
    frame, bee, xy, moving = (np.concatenate(part) for part in zip(*parts, strict=True))
    length = len(files) * CLOCK_FRAMES_PER_DAY
    return {"frame": frame, "bee": bee, "xy": xy, "moving": moving, "length": length}


def bees_at(tracks: dict[str, Any], clock: int) -> tuple[np.ndarray, np.ndarray]:
    """Tracked positions and bee numbers at one clock frame."""
    # With another integer type searchsorted would first copy the whole column.
    wanted = np.array((clock, clock + 1), tracks["frame"].dtype)
    first, stop = np.searchsorted(tracks["frame"], wanted)
    return tracks["xy"][first:stop], tracks["bee"][first:stop]


def to_pixels(view: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Tracking positions in video pixels. ``view`` is a 2 x 3 matrix: scale and shift."""
    return xy @ view[:, :2].T + view[:, 2]


def first_view(tags: Tags, tracks: dict[str, Any], start: int) -> tuple[np.ndarray, int]:
    """Shift between tracking and video by voting, given the half scale and a rough start."""
    early, best = [i for i in tags if i < 6000][:8], (0, 0, 0, 0, 0)
    for offset in range(-90, 91, 3):
        votes = np.zeros((100, 100), int)
        for image in early:
            for k in (0, WINDOW - 1):
                xy, _ = bees_at(tracks, start + image + k + offset)
                d = (tags[image][k][:, None] - xy[None] / 2 + 200).reshape(-1, 2) // 4
                d = d[((d >= 0) & (d < 100)).all(1)].astype(int)
                votes += np.bincount(d[:, 0] * 100 + d[:, 1], minlength=10_000).reshape(100, 100)
        pooled = votes[:-1, :-1] + votes[1:, :-1] + votes[:-1, 1:] + votes[1:, 1:]
        if pooled.max() > best[0]:
            i, j = np.unravel_index(pooled.argmax(), pooled.shape)
            background = int(np.sort(votes.ravel())[-40])
            best = (pooled.max(), offset, (i + 1) * 4 - 200, (j + 1) * 4 - 200, background)
    votes, offset, dx, dy, background = best
    if not votes or votes < 3 * background:
        raise ValueError(
            "Could not line up the tracking with the start of the video. Check the first segments "
            "of the order, and that the files are the 2019 tracking (the 2018 files share its names)"
        )
    return np.array([[0.5, 0, dx], [0, 0.5, dy]]), offset


def refine_view(
    view: np.ndarray, tags: Tags, tracks: dict[str, Any], clock: dict[int, int]
) -> np.ndarray:
    """Least-squares fit of tracking positions to the tags they already sit near."""
    for reach in (8, 4, 4):
        tracked, seen = [], []
        for image, value in clock.items():
            xy, _ = bees_at(tracks, value)
            if len(xy) and len(tags[image][0]):
                gap = to_pixels(view, xy)[:, None] - tags[image][0][None]
                distance = np.hypot(gap[..., 0], gap[..., 1])
                near = distance.min(1) < reach
                tracked.append(xy[near])
                seen.append(tags[image][0][distance.argmin(1)[near]])
        a, b = np.vstack(tracked), np.vstack(seen)
        view = np.linalg.lstsq(np.c_[a, np.ones(len(a))], b, rcond=None)[0].T
    return view


# --- Matching, in the worker processes

_SHARED: dict[str, Any] = {}


def share(tracks: dict[str, Any], view: np.ndarray, size: Size, folder: Path) -> str:
    """Save tracked positions as pixel numbers, so workers can look them up in a distance map.

    Groups: all bees, moving bees, and all bees at every third clock frame. ``*_start`` gives the
    first row of each clock frame in ``*_pixel``.
    """
    folder.mkdir()
    pixel = np.rint(to_pixels(view, tracks["xy"])).astype(np.int32)
    (width, height), (x, y) = size, pixel.T
    inside = (x >= 12) & (x < width - 12) & (y >= 12) & (y < height - 12)
    groups = {
        "all": (inside, 1),
        "moving": (inside & tracks["moving"], 1),
        "third": (inside & (tracks["frame"] % 3 == 0), 3),
    }
    for name, (keep, step) in groups.items():
        np.save(folder / f"{name}_pixel.npy", y[keep] * width + x[keep])
        edges = np.arange(0, tracks["length"] + 1, step, dtype=tracks["frame"].dtype)
        np.save(folder / f"{name}_start.npy", np.searchsorted(tracks["frame"][keep], edges))
    np.save(folder / "size.npy", size)
    return str(folder)


def _shared(folder: str) -> dict[str, Any]:
    """The arrays saved by share(), opened once per worker."""
    if _SHARED.get("folder") != folder:
        _SHARED.clear()
        _SHARED.update({p.stem: np.load(p, mmap_mode="r") for p in Path(folder).glob("*.npy")})
        _SHARED["folder"] = folder
    return _SHARED


def distance_map(tags: np.ndarray, size: Size) -> np.ndarray:
    """Distance from every pixel to the nearest tag, capped."""
    image = np.full((int(size[1]), int(size[0])), 255, np.uint8)
    image[tags[:, 1], tags[:, 0]] = 0
    return np.minimum(cv2.distanceTransform(image, cv2.DIST_L2, 5), CAP).ravel()


def first_rows(edges: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """First row of each clock frame. Clock frames outside the loaded days have no rows."""
    return np.asarray(edges[np.clip(clock, 0, len(edges) - 1)])


def distances(near: np.ndarray, clock: int, group: str, shared: dict[str, Any]) -> np.ndarray:
    """Distance to the nearest tag of each bee tracked at one clock frame."""
    first, stop = first_rows(shared[f"{group}_start"], np.array([clock, clock + 1]))
    return near[shared[f"{group}_pixel"][first:stop]]


def sum_per_frame(values: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Sum of ``values`` for each clock frame, given where each frame's rows start."""
    running = np.r_[0, np.cumsum(values, dtype=np.float64)]
    return running[start[1:] - start[0]] - running[start[:-1] - start[0]]


def _offset(job: tuple) -> dict[str, Any] | None:
    """The offset that puts moving bees closest to tags in one window, or None without bees."""
    folder, tags, expected = job
    shared, (low, high) = _shared(folder), SEARCH
    total, bees = np.zeros(high - low + 1), np.zeros(high - low + 1)
    maps = [distance_map(found, shared["size"]) for found in tags]
    for k, near in enumerate(maps):
        clock = expected + k + np.arange(low, high + 2)
        start = first_rows(shared["moving_start"], clock)
        total += sum_per_frame(near[shared["moving_pixel"][start[0] : start[-1]]], start)
        bees += np.diff(start)
    cost = np.where(bees >= 20, total / np.maximum(bees, 1), np.inf)
    i = int(cost.argmin())
    if not np.isfinite(cost[i]):
        return None
    d = [distances(near, expected + k + low + i, "all", shared) for k, near in enumerate(maps)]
    d = np.concatenate(d)
    return {
        "offset": low + i,
        "distance": float(cost[i]),
        "rival": float(cost[np.abs(np.arange(len(cost)) - i) >= 3].min()),
        "moving": int(bees[i]),
        "matched": float((d <= HIT).mean()),
        "bees": len(d) / len(tags),
    }


def _change(job: tuple) -> tuple[int, int, int]:
    """Where the clock switches from ``old`` to ``new``, two lists with one clock frame per image.

    Returns the first image on the new clock, and the range of answers that fit about as well.
    """
    folder, first, tags, old, new = job
    shared, cost = _shared(folder), np.zeros((2, len(tags)))
    for k, found in enumerate(tags):
        near = distance_map(found, shared["size"])
        for row, clock in enumerate((old, new)):
            d = distances(near, int(clock[k]), "moving", shared)
            cost[row, k] = d.mean() if len(d) else 10  # no bees there counts as a poor match
    total = np.r_[0, np.cumsum(cost[0])] + cost[1].sum() - np.r_[0, np.cumsum(cost[1])]
    good = np.flatnonzero(total <= total.min() + 3)
    best = np.flatnonzero(total == total.min())[-1]
    return first + int(best), first + int(good[0]), first + int(good[-1])


def _place(job: tuple) -> tuple[int, float, float]:
    """Best match of a few images anywhere in the loaded days, in steps of three clock frames.

    Images come as (lag, tags), with lags divisible by three. Returns the clock frame of lag 0, its
    share of matched bees, and the best share more than five minutes away.
    """
    folder, images = job
    shared = _shared(folder)
    start = np.asarray(shared["third_start"])
    steps = len(start) - 1
    hits, seen = np.zeros(steps), np.zeros(steps)
    for lag, tags in images:
        near = distance_map(tags, shared["size"])[shared["third_pixel"]] <= HIT
        hits[: steps - lag // 3] += sum_per_frame(near, start)[lag // 3 :]
        seen[: steps - lag // 3] += np.diff(start)[lag // 3 :]
    matched = np.where(seen >= 10 * len(images), hits / np.maximum(seen, 1), 0)
    i = int(matched.argmax())
    elsewhere = matched[np.abs(np.arange(steps) - i) > 300].max()
    return 3 * i, float(matched[i]), float(elsewhere)


# --- The steps of the measurement


def images_to_place(windows: list[int], tags: Tags, rate: float) -> list[tuple[int, np.ndarray]]:
    """One image from each window, as (clock frames since the first window, tags).

    Each is the first image of its window at which that lag divides by three, as _place needs.
    """
    chosen = []
    for window in windows:
        lags = [round(rate * (window + k - windows[0])) for k in range(WINDOW)]
        k = next(k for k, lag in enumerate(lags) if lag % 3 == 0)
        chosen.append((lags[k], tags[window][k]))
    return chosen


def watch_leaps(
    fit: dict[str, Any], source: np.ndarray, reader: tuple, folder: str, pool: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Watch a sample of leaps happen, at least four per stretch.

    They pin the clock down far better than the windows do. Returns the last image before each leap
    and the clock frame that it shares with the next one. A leap that does not happen near the place
    the formula gives is left out.
    """
    count = len(source)
    clock = np.floor(clock_at(fit, np.arange(count))).astype(int)
    leaps, chosen = np.flatnonzero(np.diff(clock) == 0) + 1, []
    for a, b in pairwise([*(s["first"] for s in fit["stretches"]), count]):
        low, high = a + 400 * (a > 0) + 45, b - 400 * (b < count) - 45
        usable = leaps[(leaps >= low) & (leaps < high)]
        if len(usable):
            k = min(len(usable), max(4, round(LEAPS_TO_WATCH * len(usable) / len(leaps))))
            chosen += usable[np.linspace(0, len(usable) - 1, k).astype(int)].tolist()
    if not chosen:
        return np.array([], int), np.array([], int)
    spans = collect_spans([(leap - 45, leap + 44) for leap in chosen], source, reader, pool)
    shared_frame = {a: int(clock[a + 44]) for a in spans}
    jobs = [
        (
            folder,
            a,
            tags,
            shared_frame[a] + np.arange(-44, 46),
            shared_frame[a] + np.arange(-45, 45),
        )
        for a, tags in spans.items()
    ]
    before, value = [], []
    for (_, a, *_), (first, low, high) in zip(
        jobs, pool.map(_change, jobs, chunksize=1), strict=True
    ):
        if a + 5 < low and high < a + 85:
            before.append(first - 1)
            value.append(shared_frame[a] + first - a - 45)
    return np.array(before), np.array(value)


def locate_steps(
    fit: dict[str, Any], source: np.ndarray, reader: tuple, folder: str, pool: Any
) -> list[tuple[int, int]]:
    """Move the start of each stretch to the image where the clock steps. Returns the ranges.

    A leap can fall in the same span, so this compares whole clocks and not single offsets.
    """
    parts, count = fit["stretches"], len(source)
    if len(parts) == 1:
        return []
    between = [part["between"] for part in parts[1:]]
    spans = [(max(0, left - 80), min(count - 1, right + 80)) for left, right in between]
    tags = collect_spans(spans, source, reader, pool)
    jobs = []
    for k, (a, b) in enumerate(spans):
        clocks = (np.floor(clock_at(fit, np.arange(a, b + 1), k + i)).astype(int) for i in (0, 1))
        jobs.append((folder, a, tags[a], *clocks))
    located = pool.map(_change, jobs, chunksize=1)
    for part, (first, _, _) in zip(parts[1:], located, strict=True):
        part["first"] = first
    return [(low, high) for _, low, high in located]


def describe_gaps(
    fit: dict[str, Any],
    ranges: list[tuple[int, int]],
    source: np.ndarray,
    tracks: dict[str, Any],
    first_day: int,
) -> list[dict[str, Any]]:
    """Where the clock steps, and by how much."""
    gaps = []
    for k, could_be in enumerate(ranges, start=1):
        first = fit["stretches"][k]["first"]
        before, after = clock_at(fit, np.array([first - 1, first]))
        skipped = list(range(int(before) + 1, int(after)))
        gaps.append(
            {
                "before_image": first,
                "could_be": list(could_be),
                "source_frames": [int(source[first - 1]), int(source[first])],
                "time": frame_clock.clock_time(after, first_day),
                "clock_frames": round(float(after - before) - fit["rate"], 3),
                "black_frames": frame_clock.missing_images(fit, k),
                "skipped_clock_values": skipped,
                "bees_tracked_there": [len(bees_at(tracks, value)[0]) for value in skipped],
            }
        )
    return gaps


def judge(
    pieces: list[tuple[int, int]],
    moved: list[int],
    off_by: dict[int, int | None],
    counted: set[int],
    gaps: list[dict[str, Any]],
) -> tuple[list[bool], list[str]]:
    """Decide for each piece whether the tracking confirms its place, and give reasons if not.

    ``moved`` says how far from the formula the search of all loaded days puts each piece, and
    ``off_by`` how far each window is, both in clock frames. A piece must be found where it is. One
    of its ``counted`` windows may be more than a frame off. The others match at random when few
    bees move, as at night, and say nothing. If the two windows at either end agree on another
    offset, the camera paused too close to the end for the fit to place it.
    """
    confirmed = []
    for (first, last), distance in zip(pieces, moved, strict=True):
        bad = sum(abs(off_by[i]) > 1 for i in counted if first <= i <= last)
        confirmed.append(abs(distance) <= PLACE_STEP and bad <= 1)
    reasons, off = [], list(off_by.values())
    if wrong := confirmed.count(False):
        reasons.append(f"{wrong} of {len(pieces)} pieces do not match the tracking where they are")
    for end, pair in (("first", off[:2]), ("last", off[-2:])):
        if pair[0] and pair[0] == pair[1]:
            reasons.append(
                f"the {end} two windows are both {pair[0]:+d} clock frames off, so the camera "
                f"paused near the {'start' if end == 'first' else 'end'} of the recording"
            )
    for gap in gaps:
        if gap["black_frames"] < 0:
            reasons.append(
                f"the clock runs backwards at image {gap['before_image']}: images there are "
                "repeated or out of place"
            )
    return confirmed, reasons


# --- Results


def draw_figure(
    path: Path,
    title: str,
    middle: np.ndarray,
    offset: np.ndarray,
    near: np.ndarray,
    fit: dict[str, Any],
    start: int,
    pieces: list[tuple[int, int]],
) -> None:
    """Measured offset of every window against the fitted clock."""
    soft, grid, blue, red = "#666666", "#e4e4e4", "#257de0", "#dc3c3d"
    first_c, images = fit["stretches"][0]["c"], np.arange(pieces[-1][1] + 1)

    def hours(image: Any) -> np.ndarray:
        return np.asarray(image) / CLOCK_FRAMES_PER_SECOND / 3600

    left = offset - (first_c - start - 0.5 + (fit["rate"] - 1) * middle)
    figure = Figure(figsize=(11, 7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    top, low = figure.subplots(2, 1, sharex=True)
    line = clock_at(fit, images) - start - images - 0.5
    top.plot(hours(images), line, color=soft, lw=1.5, dashes=(6, 4))
    top.scatter(hours(middle), offset, s=12, color=blue, linewidths=0, zorder=3)
    top.set_ylabel("Clock frame minus image number", color=soft)
    top.set_title(title, loc="left", fontsize=12)
    limits = (left[near].min() - 1.2, left[near].max() + 1.2) if near.any() else (-2, 2)
    low.scatter(hours(middle[near]), left[near], s=12, color=blue, linewidths=0, zorder=3)
    if not near.all():
        off = np.clip(left[~near], *limits)
        low.scatter(hours(middle[~near]), off, s=36, marker="x", color=red, zorder=4)
        text = f"x  {(~near).sum()} windows out of step"
        low.annotate(text, (1, 1.02), xycoords="axes fraction", ha="right")
    for before, after in pairwise(fit["stretches"]):
        text = f"step of {after['c'] - before['c']:+.2f}"
        at = (hours(after["first"]) - 0.15, after["c"] - first_c)
        low.annotate(text, at, ha="right", va="center")
    joins = [first for first, _ in pieces[1:]]
    low.plot(hours(joins), np.full(len(joins), limits[0] + 0.15), "|", color=soft, ms=6, mew=0.8)
    low.set_ylim(limits)
    low.set_ylabel("The same, without the steady drift", color=soft)
    low.set_xlabel("Hours of video. Ticks along the bottom separate the pieces", color=soft)
    for axes in (top, low):
        axes.spines[["top", "right"]].set_visible(False)
        axes.spines[["bottom", "left"]].set_color(grid)
        axes.tick_params(colors=soft)
        axes.grid(axis="y", color=grid, lw=1)
        axes.set_axisbelow(True)
    figure.savefig(path, dpi=130)


def draw_overlay(
    path: Path, image: np.ndarray, view: np.ndarray, xy: np.ndarray, bees: np.ndarray
) -> None:
    """One image with a circle and the bee's number at each tracked position."""
    picture = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    green, font = (60, 255, 60), cv2.FONT_HERSHEY_SIMPLEX
    places = np.rint(to_pixels(view, xy)).astype(int).tolist()
    for (x, y), bee in zip(places, bees.tolist(), strict=True):
        cv2.circle(picture, (x, y), 13, green, 2)
        cv2.putText(picture, str(bee), (x + 14, y - 8), font, 0.4, green, 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), picture):
        raise RuntimeError(f"Could not write {path}")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Measure the clock, check the order and write the results. Returns the report."""
    began = time.monotonic()

    def say(text: str) -> None:
        print(f"{time.monotonic() - began:4.0f} s  {text}", flush=True)

    video = require_input_file(args.video, "Source video")
    recording_start, side = recording_of(video)
    size, raw_count, fps = probe(video)
    source, restored = read_order(args, video, raw_count)
    count, pieces, images = len(source), split_runs(source), np.arange(len(source))
    if short := [first for first, last in pieces if last - first + 1 < WINDOW]:
        raise ValueError(f"Too few images to check in the pieces that start at images {short}")
    files = tracking_files(args.tracks.expanduser().resolve(), recording_start, count)
    out = args.out_dir.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new folder for the results: {out}")
    first_day = min(files)
    midnight = TRACKING_DAY_0 + dt.timedelta(days=first_day)
    start = int((recording_start - midnight).total_seconds()) * CLOCK_FRAMES_PER_SECOND
    reader = (str(video), size, fps, resolve_binary("ffmpeg"))
    windows = plan_windows(source, pieces, keyframes(video))
    say(f"{count:,} images, {len(pieces)} pieces, {len(windows)} windows, tracking days {[*files]}")

    context = multiprocessing.get_context("spawn")  # a fork can hang once OpenCV has threads
    with (
        tempfile.TemporaryDirectory() as scratch,
        context.Pool(args.workers, _start_worker) as pool,
    ):
        tags = collect_tags([(i, int(source[i]), WINDOW) for i in windows], reader, pool)
        say("found the tags, reading the tracking")
        tracks = load_tracks(files, side, pool)
        view, offset = first_view(tags, tracks, start)
        early = {i: start + i + offset for i in tags if i < 3000}
        view = refine_view(view, tags, tracks, early)
        folder = share(tracks, view, size, Path(scratch) / "first")
        say("lined up the tracking with the video, measuring every window")

        jobs = [(folder, window, start + i) for i, window in tags.items()]
        found = dict(zip(tags, pool.map(_offset, jobs, chunksize=4), strict=True))
        clear = [i for i, r in found.items() if r and r["rival"] - r["distance"] > CLEAR]
        middle = np.array(clear, dtype=int) + WINDOW // 2
        measured = np.array([found[i]["offset"] for i in clear], dtype=int)
        fit = frame_clock.fit_clock(middle, start + middle + measured)
        now = {i: int(clock_at(fit, i + WINDOW // 2)) - WINDOW // 2 for i in tags}
        view = refine_view(view, tags, tracks, now)
        folder = share(tracks, view, size, Path(scratch) / "second")
        say("fitted the clock, watching it frame by frame")

        watched, shared_frame = watch_leaps(fit, source, reader, folder, pool)
        if len(watched) >= FEWEST_LEAPS:
            frame_clock.sharpen(fit, watched, shared_frame)
        gaps = describe_gaps(
            fit, locate_steps(fit, source, reader, folder, pool), source, tracks, first_day
        )

        say("placing every piece by tracking alone")
        inside = [[i for i in tags if first <= i <= last][-4:] for first, last in pieces]
        jobs = [(folder, images_to_place(group, tags, fit["rate"])) for group in inside]
        placed = pool.map(_place, jobs, chunksize=1)

    clock = np.floor(clock_at(fit, images)).astype(int)
    expected = {i: int(clock[i + WINDOW // 2]) - start - i - WINDOW // 2 for i in tags}
    off_by = {i: r["offset"] - expected[i] if r else None for i, r in found.items()}
    counted = {i for i in clear if found[i]["moving"] >= MOVING}
    moved = [
        value - int(clock[group[0]]) for group, (value, _, _) in zip(inside, placed, strict=True)
    ]
    confirmed, reasons = judge(pieces, moved, off_by, counted, gaps)
    if len(watched) < FEWEST_LEAPS:
        reasons.append(
            f"only {len(watched)} times did two images share a tracking frame where the formula "
            f"says so, and {FEWEST_LEAPS} are needed to fix the clock"
        )
    leaps = np.flatnonzero(np.diff(clock) == 0) + 1
    checked = [
        {
            "piece": k,
            "first_image": first,
            "last_image": last,
            "first_source_frame": int(source[first]),
            "last_source_frame": int(source[last]),
            "confirmed": int(good),
            "checked_image": group[0],
            "time_in_this_order": frame_clock.clock_time(clock[group[0]], first_day),
            "time_by_tracking_alone": frame_clock.clock_time(value, first_day),
            "clock_difference": moved[k],
            "matched_share": round(share_here, 3),
            "best_elsewhere": round(share_elsewhere, 3),
        }
        for k, ((first, last), good, group, (value, share_here, share_elsewhere)) in enumerate(
            zip(pieces, confirmed, inside, placed, strict=True)
        )
    ]
    out.mkdir(parents=True)
    write_rows(out / "pieces.csv", checked)
    write_rows(
        out / "windows.csv",
        [
            {
                "image": i,
                "offset": r["offset"] if r else "",
                "offset_from_formula": expected[i],
                "distance_px": round(r["distance"], 2) if r else "",
                "next_best_px": round(r["rival"], 2) if r else "",
                "moving_bees": r["moving"] if r else 0,
                "counted": int(i in counted),
                "matched_share": round(r["matched"], 3) if r else "",
                "bees_per_image": round(r["bees"], 1) if r else "",
            }
            for i, r in found.items()
        ],
    )
    frame_clock_file = None
    if not reasons:
        path = out / "frame_clock.csv"
        frame_clock.write_frame_clock(path, *frame_clock.number_frames(source, fit), first_day)
        frame_clock_file = {"file": path.name, "sha256": sha256_file(path)}
    order = (
        {"frame_map": args.frame_map}
        if args.frame_map
        else {"segments": args.segments, "order_csv": args.order_csv}
    )
    sharp = len(watched) >= FEWEST_LEAPS
    distance = [abs(off) for off in off_by.values() if off is not None]
    report = {
        "method": METHOD_NAME,
        "method_version": METHOD_VERSION,
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "decision": "not_confirmed" if reasons else "confirmed",
        "reasons": reasons,
        "inputs": {
            "video": input_fingerprint(video, hash_contents=False),
            **{
                name: input_fingerprint(path.expanduser().resolve()) for name, path in order.items()
            },
            "tracking": [input_fingerprint(path) for path in files.values()],
        },
        "frame_clock": frame_clock_file,
        "formula": {
            "clock_value": "floor(c + rate * n), image n counted without black frames",
            "clock_zero": midnight.isoformat(),
            "clock_frames_per_second": CLOCK_FRAMES_PER_SECOND,
            "rate": fit["rate"],
            "stretches": [{"first_image": s["first"], "c": s["c"]} for s in fit["stretches"]],
            "largest_error_ms_at_watched_leaps": (
                round(fit["largest_error"] / CLOCK_FRAMES_PER_SECOND * 1000, 2) if sharp else None
            ),
        },
        "gaps": gaps,
        "restored_source_frames": restored,
        "images": count,
        "black_frames": sum(max(0, gap["black_frames"]) for gap in gaps),
        "first_image_time": frame_clock.clock_time(clock_at(fit, 0), first_day),
        "last_image_time": frame_clock.clock_time(clock_at(fit, count - 1), first_day),
        "milliseconds_per_image": 1000 / CLOCK_FRAMES_PER_SECOND * fit["rate"],
        "images_per_leap": 1 / (1 - fit["rate"]),
        "images_per_leap_error": fit["rate_error"] / (1 - fit["rate"]) ** 2 if sharp else None,
        "leaps": len(leaps),
        "leaps_watched": len(watched),
        "windows": len(windows),
        "windows_with_a_clear_match": len(clear),
        "windows_counted": len(counted),
        "windows_counted_off_the_formula": sum(abs(off_by[i]) > 1 for i in counted),
        "windows_matching_exactly": sum(d == 0 for d in distance),
        "windows_within_one_frame": sum(d <= 1 for d in distance),
        "pieces": len(pieces),
        "pieces_confirmed": sum(confirmed),
        "pieces_placed_by_tracking_alone": sum(
            abs(row["clock_difference"]) <= PLACE_STEP for row in checked
        ),
        "median_matched_share": float(np.median([r["matched"] for r in found.values() if r])),
        "median_bees_per_image": float(np.median([r["bees"] for r in found.values() if r])),
        "tracking_to_video_pixels": view.tolist(),
        "elapsed_wall_seconds": round(time.monotonic() - began, 1),
    }
    here = np.array([i for i, r in found.items() if r])
    near = np.array([abs(off_by[i]) <= 1 for i in here])
    offsets = np.array([found[i]["offset"] for i in here], float)
    title = f"{video.stem}: tracking clock against video"
    draw_figure(out / "offset.png", title, here + WINDOW // 2, offsets, near, fit, start, pieces)
    shown = windows[len(windows) // 2]
    picture = read_frames(int(source[shown]), 1, *reader)[0]
    draw_overlay(out / "overlay.png", picture, view, *bees_at(tracks, int(clock[shown])))
    write_json_atomically(out / "clock.json", report)
    return report


def summarize(report: dict[str, Any], out_dir: Path) -> None:
    print(
        f"{report['pieces_confirmed']} of {report['pieces']} pieces match the tracking where they "
        f"are, and tracking alone puts {report['pieces_placed_by_tracking_alone']} there"
    )
    print(
        f"{report['windows_matching_exactly']} of {report['windows']} windows match the formula "
        f"exactly, {report['windows_within_one_frame']} within one frame. Of the "
        f"{report['windows_counted']} with enough moving bees and a clear match, "
        f"{report['windows_counted_off_the_formula']} do not"
    )
    print(
        f"{report['milliseconds_per_image']:.4f} ms per image, so {report['leaps']} images share a "
        f"tracking frame with the one before, one in {report['images_per_leap']:.2f}"
    )
    for gap in report["gaps"]:
        print(
            f"step of {gap['clock_frames']:+.3f} clock frames before image "
            f"{gap['before_image']:,} at {gap['time']}: {gap['black_frames']} black frames"
        )
    print(f"decision: {report['decision']}")
    for reason in report["reasons"]:
        print(f"  {reason}")
    print(f"results: {out_dir}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summarize(run(args), args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
