"""Fit a steady camera clock to the bee tracking, and number every frame with it (HV-R006).

The 2019 tracking counts clock frames from local midnight, three per second. A camera that keeps
steady time took image n at clock frame floor(c + rate * n). Wherever images are missing from the
recording c steps up, so a recording has one rate and one c for each stretch between steps.

Image n counts camera images in playback order from zero. Output frames count black frames too.
Clock values count from midnight at the start of the recording's first tracking day and keep
counting past the next midnight.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .diagnostics.auto_qc_segment_joins import input_fingerprint, sha256_file

CLOCK_FRAMES_PER_SECOND = 3
CLOCK_FRAMES_PER_DAY = 86_400 * CLOCK_FRAMES_PER_SECOND
FEWEST_LEAPS = 8  # watched frame by frame, to fix the rate and phase of the clock
TRACKING_DAY_0 = dt.datetime(2019, 6, 5)  # local time, as in the archive's file names

CLOCK_FIELDS = ["tracking_day", "tracking_frame", "clock_time", "blank"]
FRAME_CLOCK_FIELDS = ["output_frame_idx", "source_frame_idx", *CLOCK_FIELDS]


def rough_rate(frames: np.ndarray, clock: np.ndarray) -> float:
    """Median slope over pairs of windows a sixteenth to a quarter of the recording apart.

    A few bad windows and steps in the clock hardly move it.
    """
    i, j = np.triu_indices(len(frames), 1)
    gap, span = frames[j] - frames[i], frames[-1] - frames[0]
    use = (gap > span / 16) & (gap < span / 4)
    return float(np.median((clock[j] - clock[i])[use] / gap[use]))


def steady_levels(low: np.ndarray, price: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Explain the windows with as few values of c as possible.

    ``low`` has shape (rates, windows) and holds clock - rate * frame. While the clock is steady a
    whole row lies in (c - 1, c] for one c. A window inside that range scores 1 and every change of
    c costs ``price``, so a few bad windows cannot create a step. A step needs at least four windows
    after it to be found, or before it at the start. The candidates for c are the values of ``low``
    themselves. Returns the best score for each rate and, for the first rate, the c chosen at each
    window.
    """
    rates, windows = low.shape
    score = np.zeros((rates, windows))  # best score so far that ends on each candidate c
    came_from, stay = [], np.arange(windows)
    for i in range(windows):
        best = score.argmax(1)
        change = score[np.arange(rates), best] - price
        came_from.append(np.where(score[0] < change[0], best[0], stay))
        fits = (low - 1 < low[:, i : i + 1]) & (low[:, i : i + 1] <= low)
        score = np.maximum(score, change[:, None]) + fits
    path = [int(score[0].argmax())]
    for step in came_from[:0:-1]:
        path.append(int(step[path[-1]]))
    return score.max(1), low[0, path[::-1]]


def fit_clock(frames: np.ndarray, clock: np.ndarray) -> dict[str, Any]:
    """One rate, and one c per stretch, that agree exactly with the most windows.

    ``frames`` are image numbers in increasing order and ``clock`` the clock frame measured at each.
    The step into a stretch lies ``between`` two windows: the last that agrees with the stretch
    before, and the first that agrees with this one.
    """
    if len(frames) < 20:
        raise ValueError(f"Expected at least 20 windows with a clear match, got {len(frames)}")
    span = frames[-1] - frames[0]
    rate = rough_rate(frames, clock)
    # Each pass searches 20 steps either way. The last step moves the far end by 0.001 clock frames.
    for step in (0.25 / span, 0.0125 / span, 0.00125 / span):
        rates = rate + np.arange(-20, 21) * step
        score, _ = steady_levels(clock - np.multiply.outer(rates, frames))
        rate = float(rates[score == score.max()].mean())
    low = clock - rate * frames
    _, level = steady_levels(low[None])
    good = (level - 1 < low) & (low <= level)
    stretches = []
    for k in np.r_[0, np.nonzero(np.diff(level))[0] + 1]:
        mine = low[good & (level == level[k])]
        middle = (mine.max() + mine.min() + 1) / 2
        part = {"first": int(frames[k]) if k else 0, "c": float(middle)}
        if k:
            left, right = np.flatnonzero(good[:k])[-1], k + np.flatnonzero(good[k:])[0]
            part["between"] = (int(frames[left]), int(frames[right]))
        stretches.append(part)
    return {"rate": rate, "stretches": stretches}


def stretch_of(fit: dict[str, Any], frames: np.ndarray) -> np.ndarray:
    """Index of the stretch that holds each image."""
    return np.searchsorted([s["first"] for s in fit["stretches"]], frames, side="right") - 1


def clock_at(fit: dict[str, Any], frames: np.ndarray, stretch: int | None = None) -> np.ndarray:
    """Clock value of each image before rounding down, or as if it belonged to one ``stretch``."""
    frames, c = np.asarray(frames), np.array([s["c"] for s in fit["stretches"]])
    return c[stretch_of(fit, frames) if stretch is None else stretch] + fit["rate"] * frames


def sharpen(fit: dict[str, Any], frames: np.ndarray, clock: np.ndarray) -> None:
    """Refit the rate and every c by least squares to leaps that were watched frame by frame.

    A leap is an image that shares its clock frame with the one before, because the camera runs
    slightly faster than the clock. Each one is given as the last image before it and that shared
    clock frame. There, c + rate * n has only just passed a whole number.
    """
    if len(frames) < FEWEST_LEAPS:
        raise ValueError(f"Expected at least {FEWEST_LEAPS} watched leaps, got {len(frames)}")
    stretch, old = stretch_of(fit, frames), fit["rate"]
    value = clock + (1 - old) / 2
    centre = {
        s: (frames[stretch == s].mean(), value[stretch == s].mean()) for s in np.unique(stretch)
    }
    x0, y0 = (np.array([centre[s][axis] for s in stretch]) for axis in (0, 1))
    spread = float(((frames - x0) ** 2).sum())
    rate = float(((frames - x0) * (value - y0)).sum() / spread)
    left = value - y0 - rate * (frames - x0)
    for s, part in enumerate(fit["stretches"]):
        if s in centre:
            part["c"] = float(centre[s][1] - rate * centre[s][0])
        else:
            part["c"] += (old - rate) * part["first"]
    freedom = max(1, len(frames) - len(centre) - 1)
    fit["rate"] = rate
    fit["rate_error"] = float(np.sqrt((left**2).sum() / freedom / spread))
    fit["largest_error"] = float(np.abs(left).max())


def missing_images(fit: dict[str, Any], stretch: int) -> int:
    """Camera intervals skipped just before a stretch. Negative when the clock runs backwards."""
    before, after = (fit["stretches"][s]["c"] for s in (stretch - 1, stretch))
    return round((after - before) / fit["rate"])


def number_frames(source: np.ndarray, fit: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Source frame and clock value of every output frame, with a black frame for each lost image.

    ``source`` holds the raw frame of each image in playback order. A black frame has source -1, and
    several in a row are spread evenly over the gap.
    """
    clock = clock_at(fit, np.arange(len(source)))
    sources, clocks, start = [], [], 0
    for k, part in enumerate(fit["stretches"][1:], start=1):
        first, blanks = part["first"], missing_images(fit, k)
        if blanks < 0:
            raise ValueError(f"The clock runs backwards at image {first}")
        sources += [source[start:first], np.full(blanks, -1)]
        clocks += [
            clock[start:first],
            np.linspace(clock[first - 1], clock[first], blanks + 2)[1:-1],
        ]
        start = first
    return np.concatenate([*sources, source[start:]]), np.concatenate([*clocks, clock[start:]])


def clock_time(clock: float, first_day: int) -> str:
    """Local date and time of a clock value, cut to milliseconds."""
    moment = dt.timedelta(
        days=first_day, milliseconds=math.floor(clock * 1000 / CLOCK_FRAMES_PER_SECOND)
    )
    return (TRACKING_DAY_0 + moment).isoformat(timespec="milliseconds")


def clock_row(index: int, raw: int, value: float, first_day: int) -> list[Any]:
    """One row of the frame clock. A black frame has ``raw`` -1 and no source frame."""
    day, frame = divmod(math.floor(value), CLOCK_FRAMES_PER_DAY)
    blank = raw < 0
    time = clock_time(value, first_day)
    return [index, "" if blank else raw, first_day + day, frame, time, int(blank)]


def write_frame_clock(path: Path, source: np.ndarray, clock: np.ndarray, first_day: int) -> None:
    """Write one row per output frame. ``tracking_frame`` starts again at zero every midnight."""
    partial = path.with_suffix(f"{path.suffix}.partial")
    with partial.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(FRAME_CLOCK_FIELDS)
        for index, (raw, value) in enumerate(zip(source.tolist(), clock.tolist(), strict=True)):
            writer.writerow(clock_row(index, raw, value, first_day))
    partial.replace(path)


def read_frame_clock(report_path: Path, video: Path) -> list[dict[str, str]]:
    """Rows of a confirmed frame clock, after checking that it was made for this video."""
    report = json.loads(report_path.read_text())
    if report["decision"] != "confirmed":
        raise ValueError(f"Tracking did not confirm this order: {'; '.join(report['reasons'])}")
    if report["inputs"]["video"] != input_fingerprint(video, hash_contents=False):
        raise ValueError(f"{report_path} was made for another video, or {video} has changed since")
    path = report_path.parent / report["frame_clock"]["file"]
    if sha256_file(path) != report["frame_clock"]["sha256"]:
        raise ValueError(f"{path} has changed since the clock stage wrote it")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle, strict=True))
    if not rows or list(rows[0]) != FRAME_CLOCK_FIELDS:
        raise ValueError(f"Expected columns {FRAME_CLOCK_FIELDS} in {path}")
    return rows


def _ends(report: dict[str, Any]) -> tuple[float, float]:
    """Clock values of the first and last image, counted from day 0."""
    formula, zero = report["formula"], dt.datetime.fromisoformat(report["formula"]["clock_zero"])
    first, last = formula["stretches"][0], formula["stretches"][-1]
    start = (zero - TRACKING_DAY_0).days * CLOCK_FRAMES_PER_DAY
    return start + first["c"], start + last["c"] + formula["rate"] * (report["images"] - 1)


def end_rows(
    report_path: Path, rows: list[dict[str, str]], other_path: Path
) -> list[dict[str, str]]:
    """Black frames that bring this side to the length of the other side of the recording.

    The two cameras take turns, so one of them can stop an image earlier. Frame n must show the same
    moment on both sides, to within one image, at the start and at the end. ``rows`` come from
    ``read_frame_clock``. Returns no rows for the longer side.
    """
    report, other = (json.loads(p.read_text()) for p in (report_path, other_path))
    names = [Path(r["inputs"]["video"]["path"]).name for r in (report, other)]
    if names[0] == names[1] or len({n.replace("_side1_", "_side0_") for n in names}) != 1:
        raise ValueError(f"Expected the two sides of one recording, got {' and '.join(names)}")
    other_rows = read_frame_clock(other_path, Path(other["inputs"]["video"]["path"]))
    count = len(other_rows) - len(rows)
    rate, other_rate = report["formula"]["rate"], other["formula"]["rate"]
    (start, end), (other_start, other_end) = _ends(report), _ends(other)
    # Extend the shorter side before comparing the ends.
    apart = other_end - end - (count * rate if count > 0 else count * other_rate)
    for where, difference in (("start", other_start - start), ("end", apart)):
        if abs(difference) >= 1:
            raise ValueError(
                f"The two sides are {abs(difference) / CLOCK_FRAMES_PER_SECOND:.2f} s apart at the "
                f"{where}, more than one image, so equal frame numbers would not show one moment"
            )
    return [
        {
            field: str(value)
            for field, value in zip(
                FRAME_CLOCK_FIELDS, clock_row(len(rows) + k, -1, end + rate * (k + 1), 0), strict=True
            )
        }
        for k in range(count)
    ]
