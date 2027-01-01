"""Download single days of the published 2019 bee tracking (Zenodo record 7298798).

Zenodo stores twenty days per zip file, up to 29 GB each. This reads the zip's list of files, then
downloads only the days asked for and checks each against the size and CRC-32 kept in the zip.

Day 0 is 5 June 2019. A recording that starts in the evening of day N needs days N and N + 1. The
2018 tracking (record 6045860) has the same file names for other days. Never mix the two.
"""

from __future__ import annotations

import argparse
import io
import itertools
import ssl
import struct
import time
import urllib.error
import zipfile
import zlib
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hive_video.download import _http_get, build_ssl_context

RECORD = 7298798
DAYS_PER_ZIP, LAST_DAY = 20, 114
PIECE = 16 * 2**20  # bytes per request


def zip_url(day: int) -> str:
    """Address of the zip file that holds a day."""
    if not 0 <= day <= LAST_DAY:
        raise ValueError(f"Expected a tracking day from 0 to {LAST_DAY}, got {day}")
    first = day // DAYS_PER_ZIP * DAYS_PER_ZIP
    last = min(first + DAYS_PER_ZIP - 1, LAST_DAY)
    name = f"trajectories_{first:03d}-{last:03d}.zip"
    return f"https://zenodo.org/api/records/{RECORD}/files/{name}/content"


class RemoteZip(io.RawIOBase):
    """Just enough of a seekable file for zipfile to read the list of members."""

    def __init__(self, url: str, context: ssl.SSLContext) -> None:
        self.url, self.context, self.position = url, context, 0
        with _http_get(url, 60, {"Range": "bytes=0-0"}, context) as reply:
            self.size = int(reply.headers["Content-Range"].rpartition("/")[2])

    def fetch(self, first: int, count: int) -> bytes:
        """``count`` bytes from ``first``, trying again after a dropped connection."""
        header = {"Range": f"bytes={first}-{first + count - 1}"}
        for wait in (5, 10, 20, 40, 80, None):
            try:
                with _http_get(self.url, 120, header, self.context) as reply:
                    data = reply.read() if reply.status == 206 else b""
                if len(data) != count:
                    raise OSError(f"Expected {count} bytes from {first}, received {len(data)}")
                return data
            except OSError as error:
                refused = isinstance(error, urllib.error.HTTPError) and error.code < 500
                if wait is None or (refused and error.code != 429):
                    raise
                time.sleep(wait)

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def read(self, count: int = -1) -> bytes:
        stop = self.size if count < 0 else min(self.size, self.position + count)
        data = self.fetch(self.position, stop - self.position) if stop > self.position else b""
        self.position += len(data)
        return data


def fetch_day(
    day: int,
    out_dir: Path,
    context: ssl.SSLContext,
    *,
    connections: int = 6,
    report: Callable[[str], None] = print,
) -> Path:
    """Download and verify one day. A complete copy that is already there is checked and kept."""
    name = f"beetrajectories_{day:03d}.hdf"
    target = out_dir / name
    remote = RemoteZip(zip_url(day), context)
    member = next(
        (m for m in zipfile.ZipFile(remote).infolist() if m.filename.endswith(name)), None
    )
    if member is None or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"Cannot read {name} in {remote.url}")
    if target.exists():
        crc = 0
        with target.open("rb") as handle:
            while piece := handle.read(PIECE):
                crc = zlib.crc32(piece, crc)
        if (target.stat().st_size, crc) != (member.file_size, member.CRC):
            raise FileExistsError(
                f"{target} is not the 2019 tracking of day {day}. The 2018 files have the same "
                "names. Move it away, or choose another folder"
            )
        report(f"{name}: already here and verified")
        return target

    remote.seek(member.header_offset)
    name_length, extra_length = struct.unpack("<HH", remote.read(30)[26:30])
    start = member.header_offset + 30 + name_length + extra_length
    report(f"{name}: downloading {member.compress_size / 1e9:.2f} GB")
    out_dir.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".hdf.partial")
    crc, size, began, unzip = 0, 0, time.monotonic(), zlib.decompressobj(-zlib.MAX_WBITS)
    offsets = iter(range(0, member.compress_size, PIECE))
    with ThreadPoolExecutor(connections) as pool, partial.open("wb") as sink:

        def ask(offset: int):
            count = min(PIECE, member.compress_size - offset)
            return pool.submit(remote.fetch, start + offset, count)

        waiting = deque(map(ask, itertools.islice(offsets, 2 * connections)))
        done = 0
        while waiting:
            packed = waiting.popleft().result()
            waiting.extend(map(ask, itertools.islice(offsets, 1)))
            data = (
                packed if member.compress_type == zipfile.ZIP_STORED else unzip.decompress(packed)
            )
            sink.write(data)
            crc, size, done = zlib.crc32(data, crc), size + len(data), done + len(packed)
            if done // PIECE % 10 == 0:
                speed = done / 1e6 / (time.monotonic() - began)
                report(f"{name}: {done / member.compress_size:.0%} at {speed:.0f} MB/s")
    if (size, crc) != (member.file_size, member.CRC):
        raise RuntimeError(f"Size or checksum does not match, see {partial}")
    partial.replace(target)
    report(f"{name}: verified, {size / 1e9:.2f} GB")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hive-video resequence fetch-tracking",
        description=(
            "Download days of the published 2019 bee tracking from Zenodo, over 1 GB each. Day 0 "
            "is 5 June 2019. A recording from the evening of day N needs days N and N + 1."
        ),
    )
    parser.add_argument("days", type=int, nargs="+", help=f"Tracking days, 0 to {LAST_DAY}.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--connections", type=int, default=6)
    parser.add_argument("--ca-bundle", type=Path, help="Extra trusted certificates (PEM).")
    args = parser.parse_args(argv)
    if args.connections < 1:
        parser.error("--connections must be at least 1")
    for day in args.days:
        zip_url(day)  # refuse a wrong day before any download
    context, _ = build_ssl_context(args.ca_bundle)
    for day in args.days:
        fetch_day(day, args.out_dir.expanduser().resolve(), context, connections=args.connections)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
