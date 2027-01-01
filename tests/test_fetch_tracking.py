"""Fetching single days out of a remote zip, against a zip in memory."""

import contextlib
import io
import re
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from hive_video.resequence import fetch_tracking


class FetchTrackingTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "tracks"
        self.day_4 = bytes(range(256)) * 400
        self.day_5 = b"tracked bees " * 9000
        self.failures = 0
        self.requests = []
        self.archive = self.make_zip()
        self.enterContext(mock.patch.object(fetch_tracking, "_http_get", self.http_get))
        self.enterContext(mock.patch.object(fetch_tracking, "PIECE", 1000))
        self.enterContext(mock.patch.object(fetch_tracking.time, "sleep"))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def make_zip(self) -> bytes:
        memory = io.BytesIO()
        with zipfile.ZipFile(memory, "w") as archive:
            archive.writestr("t/beetrajectories_004.hdf", self.day_4, zipfile.ZIP_DEFLATED)
            archive.writestr("t/beetrajectories_005.hdf", self.day_5, zipfile.ZIP_STORED)
        return memory.getvalue()

    @contextlib.contextmanager
    def http_get(self, url, timeout, headers, context):
        first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", headers["Range"]).groups())
        self.requests.append(url)
        if self.failures:
            self.failures -= 1
            raise ConnectionResetError("dropped")
        yield mock.Mock(
            status=206,
            headers={"Content-Range": f"bytes {first}-{last}/{len(self.archive)}"},
            read=lambda: self.archive[first : last + 1],
        )

    def fetch(self, *days):
        return fetch_tracking.main([*map(str, days), "--out-dir", str(self.out)])

    def test_compressed_and_stored_days_arrive_intact(self):
        self.fetch(4, 5)
        self.assertEqual((self.out / "beetrajectories_004.hdf").read_bytes(), self.day_4)
        self.assertEqual((self.out / "beetrajectories_005.hdf").read_bytes(), self.day_5)
        self.assertEqual(len(list(self.out.iterdir())), 2)
        self.assertIn("/7298798/files/trajectories_000-019.zip/", self.requests[0])

    def test_dropped_connections_are_tried_again(self):
        remote = fetch_tracking.RemoteZip("https://example.org/a.zip", None)
        self.failures = 3
        self.assertEqual(remote.fetch(0, 4), self.archive[:4])
        self.failures = 6
        with self.assertRaises(ConnectionResetError):
            remote.fetch(0, 4)

    def test_a_complete_copy_is_kept_and_another_file_is_not_replaced(self):
        self.fetch(5)
        self.requests.clear()
        self.fetch(5)
        self.assertLess(len(self.requests), 6)  # only the list of files
        path = self.out / "beetrajectories_005.hdf"
        path.write_bytes(b"the 2018 file of the same name")
        with self.assertRaisesRegex(FileExistsError, "not the 2019 tracking"):
            self.fetch(5)
        self.assertEqual(path.read_bytes(), b"the 2018 file of the same name")

    def test_damaged_data_never_gets_the_final_name(self):
        at = self.archive.index(self.day_5[:50])
        self.archive = self.archive[:at] + b"X" + self.archive[at + 1 :]
        with self.assertRaisesRegex(RuntimeError, "checksum"):
            self.fetch(5)
        self.assertFalse((self.out / "beetrajectories_005.hdf").exists())

    def test_days_outside_the_experiment_are_refused_before_any_request(self):
        with self.assertRaisesRegex(ValueError, "0 to 114"):
            self.fetch(4, 115)
        self.assertEqual(self.requests, [])
        self.assertTrue(fetch_tracking.zip_url(114).endswith("trajectories_100-114.zip/content"))


if __name__ == "__main__":
    unittest.main()
