"""Raw grayscale boundary measurements for the experimental 2019 profile."""

from __future__ import annotations

import numpy as np


def cross_distances(end: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Compare chronological uint8 windows of shape (10, pixels).

    Result [i, j] is the mean absolute grayscale difference in intensity levels
    between the frame i steps before the end and j steps after the start.
    The corner [0, 0] is the direct join. No frames are padded or dropped.
    """
    for name, window in (("end", end), ("start", start)):
        if not isinstance(window, np.ndarray) or window.dtype != np.uint8:
            raise ValueError(f"{name} window must be a uint8 NumPy array")
        if window.ndim != 2 or window.shape[0] != 10 or window.shape[1] == 0:
            raise ValueError(f"Expected {name} shape (10, pixels), got {window.shape}")
    if end.shape != start.shape:
        raise ValueError(f"Window shapes differ: {end.shape} and {start.shape}")

    # Widen before subtracting to avoid unsigned wraparound. Reuse the buffer
    # because this operation is repeated for every directed candidate.
    delta = np.subtract(end[::-1, None, :], start[None, :, :], dtype=np.int16)
    np.abs(delta, out=delta)
    return delta.mean(axis=2)


def _estimate_gap(end: np.ndarray, start: np.ndarray, corner: float) -> int | None:
    """Map a corner to the nearest calibrated lag minus one, without extrapolation."""
    windows = np.stack((end, start)).astype(np.int16)
    curve = np.array([np.abs(windows[:, lag:] - windows[:, :-lag]).mean() for lag in range(1, 10)])
    if np.any(np.diff(curve) <= 0) or not curve[0] <= corner <= curve[-1]:
        return None
    residuals = np.abs(curve - corner)
    closest = np.flatnonzero(np.isclose(residuals, residuals.min(), rtol=1e-12, atol=1e-12))
    # Index zero corresponds to lag one, i.e. consecutive source frames.
    return int(closest[0]) if len(closest) == 1 else None


def describe_join(end: np.ndarray, start: np.ndarray) -> dict:
    """Summarize a boundary for QC. The gap estimate never alters the frame map."""
    distances = cross_distances(end, start)
    lags = 1 + np.indices(distances.shape).sum(axis=0)
    rise = float(distances[lags >= 16].mean() - distances[lags <= 4].mean())
    corner = float(distances[0, 0])
    return {
        "matrix": distances.tolist(),
        "corner": corner,
        "lag10": float(distances[lags == 10].mean()),
        "mean": float(distances.mean()),
        "rise": rise,
        "gap_estimate_frames": _estimate_gap(end, start, corner) if rise > 0 else None,
    }
