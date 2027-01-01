"""Local unattended orchestration for versioned resequencing profiles."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from . import cli

PROFILE = "edmond-2019-v1"
MATRIX_PROFILE = "edmond-2019-v2"
PROFILES = (PROFILE, MATRIX_PROFILE)


def order_filename(profile: str) -> str:
    if profile not in PROFILES:
        raise ValueError(f"Expected profile in {PROFILES}, got {profile!r}")
    return "global_order.csv" if profile == MATRIX_PROFILE else "greedy_order.csv"


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _checkout_identity(package_dir: Path) -> dict:
    checkout = package_dir.parent.parent
    lock = checkout / "uv.lock"
    identity = {"git_revision": None, "git_dirty": None, "lockfile_sha256": None}
    if (checkout / ".git").exists():
        identity["git_revision"] = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        identity["git_dirty"] = bool(
            subprocess.check_output(
                ["git", "-C", str(checkout), "status", "--porcelain"], text=True
            ).strip()
        )
        if lock.is_file():
            identity["lockfile_sha256"] = file_sha256(lock)
    return identity


def _write_manifest(root: Path, manifest: dict) -> None:
    manifest["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    partial = root / "run.json.partial"
    partial.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    partial.replace(root / "run.json")


def _stage(command: list[str], log_path: Path) -> None:
    print(f"Resequencing: {command[0]}", flush=True)
    with (
        log_path.open("a") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        print(json.dumps(command), flush=True)
        outcome = cli.main(command)
    if outcome != 0:
        raise RuntimeError(f"Resequencing {command[0]} returned {outcome}; see {log_path}")


def _commands(
    video: Path, root: Path, profile: str, tracks: Path | None = None
) -> dict[str, list[str]]:
    """Pin the stage settings, including the source-ordinal policy, in the run manifest."""
    matrix = profile == MATRIX_PROFILE
    qc, order, review = root / "qc", root / "order", root / "review"
    segments = str(root / "segments/segments.csv")
    order_csv, edges = str(order / order_filename(profile)), str(order / "ranked_edges.csv")
    clock = root / "clock"
    return {
        "detect": [
            "detect",
            str(video),
            "--out",
            str(qc),
            "--sample-width",
            "128",
            "--mad-z",
            "12",
            "--top-n",
            "400",
            "--threshold-mode",
            "mad",
            *(["--source-ordinals"] if matrix else []),
        ],
        "summarize": [
            "summarize",
            "--candidates",
            str(qc / "candidates.csv"),
            "--out",
            str(qc / "jump_events.csv"),
            "--fps",
            "25",
            "--max-gap-frames",
            "1",
            "--sort-by",
            "avg_diff",
        ],
        "prepare-cuts": [
            "prepare-cuts",
            "--events",
            str(qc / "jump_events.csv"),
            "--out",
            str(qc / "cut_review.proposed.csv"),
            *(["--allow-empty"] if matrix else []),
        ],
        "build-segments": [
            "build-segments",
            str(video),
            "--jumps",
            str(qc / "cut_review.proposed.csv"),
            "--input-kind",
            "cut-review",
            "--count-frames",
            *(["--piece-frames", "1800"] if matrix else []),
            "--out",
            segments,
        ],
        "order": [
            "order",
            "--segments",
            segments,
            "--out",
            str(order),
            "--window-frames",
            "10",
            "--sample-width",
            "96",
            "--signature",
            "cross" if matrix else "trajectory",
            "--top-k",
            "0" if matrix else "10",
            *(["--solver-time-limit-s", "120"] if matrix else []),
        ],
        "qc": [
            "qc",
            str(video),
            "--segments",
            segments,
            "--order-csv",
            order_csv,
            "--detector-metadata",
            str(qc / "metadata.json"),
            "--out-dir",
            str(review),
            "--max-robust-z",
            "15",
            *(["--all-source-frames"] if matrix else []),
            "--min-margin-ratio",
            "2",
        ],
        **(
            {
                "clock": [
                    "clock",
                    "--video",
                    str(video),
                    "--segments",
                    segments,
                    "--order-csv",
                    order_csv,
                    "--tracks",
                    str(tracks),
                    "--out-dir",
                    str(clock),
                ]
            }
            if tracks
            else {}
        ),
        "review": [
            "review",
            str(video),
            "--segments",
            segments,
            "--ranked-edges",
            edges,
            "--order-csv",
            order_csv,
            "--join-filter-csv",
            str(review / "auto_qc.flagged_joins.csv"),
            "--out",
            str(review / "qc_roll_flagged_joins.mp4"),
            "--seconds-each-side",
            "2",
            "--fps",
            "25",
            "--scale-width",
            "824",
            "--caption-mode",
            "pillow",
        ],
        "render": [
            "render",
            "--video",
            str(video),
            "--qc-summary",
            str(review / "auto_qc.summary.json"),
            "--detector-metadata",
            str(qc / "metadata.json"),
            "--segments",
            segments,
            "--ranked-edges",
            edges,
            "--order-csv",
            order_csv,
            *(["--all-source-frames"] if matrix else []),
            *(["--clock", str(clock / "clock.json")] if tracks else []),
            "--require-complete-order",
            "--out",
            str(root / "output/resequenced.archival.mp4"),
            "--fps",
            "25",
            "--scale-width",
            "824",
            "--safeword-file",
            str(root / "STOP"),
        ],
        "compress": [
            "compress",
            str(root / "output/resequenced.archival.mp4"),
            "--out",
            str(root / "output/resequenced.mp4"),
            "--quality",
            "low",
            "--preset",
            "medium",
            "--threads",
            "1",
        ],
    }


def _validate_qc(root: Path, video: Path, profile: str) -> str:
    from .diagnostics.auto_qc_segment_joins import validate_summary_inputs

    summary = root / "review/auto_qc.summary.json"
    valid, message = validate_summary_inputs(
        summary,
        video,
        root / "segments/segments.csv",
        root / "order" / order_filename(profile),
        root / "qc/metadata.json",
    )
    if not valid:
        raise ValueError(message)
    report = json.loads(summary.read_text())
    if report.get("settings", {}).get("all_source_frames", False) is not (
        profile == MATRIX_PROFILE
    ):
        raise ValueError("QC endpoint policy does not match the requested profile")
    decision = report["decision"]
    if decision not in {"auto_pass", "manual_review_required"}:
        raise ValueError(f"Unexpected auto-QC decision: {decision!r}")
    return decision


def _check_clock(root: Path) -> None:
    report = json.loads((root / "clock/clock.json").read_text())
    if report["decision"] != "confirmed":
        raise ValueError(
            f"Tracking did not confirm the order: {'; '.join(report['reasons'])}. "
            f"See {root / 'clock/pieces.csv'}. A new run without tracks renders without the clock"
        )


def _artifacts(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): file_sha256(path)
        for folder in ("qc", "segments", "order", "review", "clock", "output")
        for path in sorted((root / folder).rglob("*"))
        if path.is_file()
    }


def _check_source(manifest: dict) -> None:
    from .diagnostics.auto_qc_segment_joins import input_fingerprint

    source = manifest["source"]
    if input_fingerprint(Path(source["path"]), hash_contents=False) != source:
        raise ValueError(f"Source video changed during the run: {source['path']}")


def _other_clock(manifest: dict, other_side: Path | None) -> Path | None:
    if other_side is None:
        return None
    if not manifest.get("tracks"):
        raise ValueError("Matching the other side needs a run with tracks")
    other = Path(other_side).expanduser().resolve()
    _check_clock(other)
    return other / "clock/clock.json"


def _render(
    root: Path, manifest: dict, approval: Path | None = None, other_clock: Path | None = None
) -> dict:
    _check_source(manifest)
    command = list(manifest["commands"]["render"])
    if other_clock is not None:
        command += ["--other-clock", str(other_clock)]
    if approval is not None:
        command += ["--qc-approval", str(approval)]
    _stage(command, root / "stages.log")
    _check_source(manifest)
    _stage(manifest["commands"]["compress"], root / "stages.log")
    _check_source(manifest)
    output = root / "output/resequenced.mp4"
    if not output.is_file() or not output.stat().st_size:
        raise RuntimeError(f"Renderer completed without a nonempty video: {output}")
    manifest.update(status="complete", video=str(output))
    manifest["artifacts"] = _artifacts(root)
    _write_manifest(root, manifest)
    print(f"Resequencing complete: {output}")
    return manifest


def _record_failure(root: Path, manifest: dict, error: BaseException) -> None:
    manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
    _write_manifest(root, manifest)
    error.add_note(f"Resequencing artifacts and stage log: {root}")


def run_resequence(
    video: Path,
    out_dir: Path,
    *,
    profile: str,
    tracks: Path | None = None,
    hold: bool = False,
) -> dict:
    """Run to a validated render or a manual-review stop, in a new directory.

    Select ``edmond-2019-v2`` for matrix scoring or ``edmond-2019-v1`` for the original pilot.
    ``tracks`` is a folder with the published bee tracking. With it, the order must also match the
    tracked bees, and the render gets clock times and a black frame for each image the camera
    skipped (HV-R006). It needs ``edmond-2019-v2``.
    ``hold`` stops with status ``ready_to_render`` before the render. Once both sides of a recording
    are there, ``render_run`` gives them the same length.
    Returns a run manifest with ``status``, ``video`` and ``review_video`` paths.
    A manual-review stop is a normal return; computation failures raise.
    Source cuts remain unreviewed, even if joins pass or are manually approved.
    """
    from hive_video._binaries import setup_ffmpeg
    from hive_video.fragment import _frame_rate, _probe

    from .diagnostics.auto_qc_segment_joins import input_fingerprint

    if profile not in PROFILES:
        raise ValueError(f"Expected profile in {PROFILES}, got {profile!r}")
    if tracks is not None and profile != MATRIX_PROFILE:
        raise ValueError(f"Tracking needs profile {MATRIX_PROFILE}, got {profile}")
    video, root = Path(video).expanduser().resolve(), Path(out_dir).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Source video does not exist: {video}")
    if root.exists():
        raise FileExistsError(f"Choose a new resequencing output directory: {root}")
    binaries = setup_ffmpeg()
    probe = _probe(video, binaries["ffprobe"]["path"])
    if _frame_rate(probe, video) != 25:
        raise ValueError(f"Profile {profile} requires 25 fps input: {video}")
    packages = ["hive-video", "numpy", "opencv-python", "pillow"]
    if profile == MATRIX_PROFILE:
        packages.append("scipy")
    if tracks is not None:
        from .tracking_clock import recording_of, tracking_files

        # Hours of detection come first, so look for the tracking files now.
        tracks = Path(tracks).expanduser().resolve()
        tracking_files(tracks, recording_of(video)[0], int(probe["nb_frames"]))
        packages += ["h5py", "matplotlib"]
    commands = _commands(video, root, profile, tracks)
    package_dir = Path(__file__).resolve().parents[1]
    manifest = {
        "schema_version": 1,
        "profile": profile,
        "status": "running",
        "cut_review_status": "unreviewed_pilot",
        "join_qc_decision": None,
        "run_dir": str(root),
        "source": input_fingerprint(video, hash_contents=False),
        "source_probe": probe,
        "tracks": None if tracks is None else str(tracks),
        "commands": commands,
        "video": None,
        "review_video": None,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            **_checkout_identity(package_dir),
            "python": sys.version,
            "executable": sys.executable,
            "packages": {name: version(name) for name in packages},
            "source_sha256": {
                str(p.relative_to(package_dir)): file_sha256(p)
                for p in sorted(package_dir.rglob("*.py"))
            },
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "threads": {
                name: os.environ.get(name)
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
            },
        },
        "binaries": binaries,
        "randomness": "none",
        "remote_artifacts": None,
    }
    root.mkdir(parents=True, exist_ok=False)
    _write_manifest(root, manifest)
    try:
        for stage in ("detect", "summarize", "prepare-cuts", "build-segments", "order", "qc"):
            _check_source(manifest)
            _stage(commands[stage], root / "stages.log")
        _check_source(manifest)
        decision = _validate_qc(root, video, profile)
        manifest["join_qc_decision"] = decision
        if tracks is not None:
            _stage(commands["clock"], root / "stages.log")
            _check_source(manifest)
            _check_clock(root)
        if decision == "auto_pass" and hold:
            manifest.update(status="ready_to_render", artifacts=_artifacts(root))
            _write_manifest(root, manifest)
            print(f"Ready to render: {root}")
            return manifest
        if decision == "auto_pass":
            return _render(root, manifest)
        _stage(commands["review"], root / "stages.log")
        _check_source(manifest)
        from .diagnostics.approve_manual_join_qc import artifact_fingerprint, review_artifact_paths

        for path in review_artifact_paths(root / "review/auto_qc.summary.json").values():
            artifact_fingerprint(path)
        review_video = root / "review/qc_roll_flagged_joins.mp4"
        manifest.update(status="manual_review_required", review_video=str(review_video))
        manifest["artifacts"] = _artifacts(root)
        _write_manifest(root, manifest)
        print(f"Manual review required. Watch: {review_video}")
        return manifest
    except (Exception, KeyboardInterrupt) as error:
        _record_failure(root, manifest, error)
        raise


def _load_run(root: Path, status: str, decision: str) -> dict:
    """Manifest of a run that stopped before its render, if nothing has changed since."""
    manifest = json.loads((root / "run.json").read_text())
    if manifest["status"] != status:
        raise ValueError(f"Expected {status}; got {manifest['status']!r}")
    video = Path(manifest["source"]["path"])
    _check_source(manifest)
    tracks = Path(manifest["tracks"]) if manifest.get("tracks") else None
    if manifest["commands"] != _commands(video, root, manifest["profile"], tracks):
        raise ValueError(f"Run settings or location changed: {root}")
    if manifest["artifacts"] != _artifacts(root):
        raise ValueError(f"Run artifacts changed; the saved results are stale: {root}")
    if _validate_qc(root, video, manifest["profile"]) != decision:
        raise ValueError(f"The current QC report no longer says {decision}")
    if (root / "output").exists():
        raise FileExistsError(f"Unexpected rendering output already exists: {root / 'output'}")
    return manifest


def render_run(out_dir: Path, *, other_side: Path | None = None) -> dict:
    """Render a run that was held before its render.

    ``other_side`` is the run folder of the recording's other side, after its clock stage. If that
    side is longer, black frames at the end bring this one to the same length.
    """
    root = Path(out_dir).expanduser().resolve()
    manifest = _load_run(root, "ready_to_render", "auto_pass")
    other_clock = _other_clock(manifest, other_side)
    try:
        return _render(root, manifest, other_clock=other_clock)
    except (Exception, KeyboardInterrupt) as error:
        _record_failure(root, manifest, error)
        raise


def approve_resequence(
    out_dir: Path, *, reviewer: str, note: str, other_side: Path | None = None
) -> dict:
    """After watching every flagged join, record approval and finish the render.

    This approves the unchanged joins only. A bad join needs correction through
    the staged tools; this function neither edits nor recalculates an order.
    ``other_side`` is as in ``render_run``.
    """
    from .diagnostics.approve_manual_join_qc import create_approval

    if not reviewer.strip() or not note.strip():
        raise ValueError("Supply a nonempty reviewer and note describing your join review")
    root = Path(out_dir).expanduser().resolve()
    manifest = _load_run(root, "manual_review_required", "manual_review_required")
    other_clock = _other_clock(manifest, other_side)
    approval = root / "review/manual_approval.json"
    try:
        create_approval(root / "review/auto_qc.summary.json", approval, reviewer, note)
        return _render(root, manifest, approval, other_clock)
    except (Exception, KeyboardInterrupt) as error:
        _record_failure(root, manifest, error)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hive-video resequence")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser(
        "run", help="Resequence automatically, stopping for flagged join review."
    )
    run.add_argument("--video", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--profile", choices=PROFILES, required=True)
    run.add_argument(
        "--tracks",
        type=Path,
        help="Folder with the bee tracking, to check the order and add clock times.",
    )
    run.add_argument(
        "--hold",
        action="store_true",
        help="Stop before the render, so that both sides can get the same length.",
    )
    held = subparsers.add_parser("render-run", help="Render a run that was held.")
    held.add_argument("--out-dir", type=Path, required=True)
    finish = subparsers.add_parser(
        "finish", help="Approve the reviewed joins and finish rendering."
    )
    finish.add_argument("--out-dir", type=Path, required=True)
    finish.add_argument("--reviewer", required=True)
    finish.add_argument("--note", required=True)
    for command in (held, finish):
        command.add_argument(
            "--other-side",
            type=Path,
            help="Run folder of the other side. Adds black frames if that side is longer.",
        )
    args = parser.parse_args(argv)
    if args.command == "run":
        run_resequence(
            args.video, args.out_dir, profile=args.profile, tracks=args.tracks, hold=args.hold
        )
    elif args.command == "render-run":
        render_run(args.out_dir, other_side=args.other_side)
    else:
        approve_resequence(
            args.out_dir, reviewer=args.reviewer, note=args.note, other_side=args.other_side
        )
    return 0
