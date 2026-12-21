#!/usr/bin/env python3
"""Polite, resumable downloader for the Edmond honey bee video dataset
(doi:10.17617/3.LLWRWR), one recording day at a time.

  python3 edmond_fetch.py 38 39 40          # specific days
  python3 edmond_fetch.py 38-45             # a range
  python3 edmond_fetch.py 38-45 --dry-run   # show what would be fetched
  python3 edmond_fetch.py 38 --pattern _bottom.mp4

At most --parallel files (default 2) are in flight at once, days are done
strictly in order, and there is a pause between days. Finished files are
MD5-checked against Edmond's own checksums and marked with a .ok file, so
re-running the same command skips what is done and resumes what is partial.
Python 3.6+, standard library only; needs wget on PATH.
"""
import argparse, hashlib, json, os, subprocess, sys, time, urllib.request

BASE = "https://edmond.mpg.de"
DOI = "doi:10.17617/3.LLWRWR"
UA = "edmond-fetch/1.0 (ASU research use; sequential, max 2 connections)"


def file_list():
    url = "{}/api/datasets/:persistentId/versions/:latest/files?persistentId={}".format(BASE, DOI)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode())["data"]
    return [(d["dataFile"]["id"], d["dataFile"]["filename"],
             d["dataFile"]["filesize"], d["dataFile"].get("md5")) for d in data]


def parse_days(args):
    days = []
    for a in args:
        if "-" in a:
            lo, hi = a.split("-")
            days += range(int(lo), int(hi) + 1)
        else:
            days.append(int(a))
    return days


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("days", nargs="+", help="day numbers or ranges, e.g. 38 40-45")
    p.add_argument("--pattern", default="_top.mp4", help="filename suffix to fetch")
    p.add_argument("--dest", default=".", help="output directory")
    p.add_argument("--parallel", type=int, default=2, choices=[1, 2])
    p.add_argument("--pause", type=int, default=60, help="seconds to wait between days")
    p.add_argument("--limit-rate", default=None, help="per-file cap passed to wget, e.g. 20m")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    os.makedirs(a.dest, exist_ok=True)
    files = file_list()
    failed = []

    for n, day in enumerate(parse_days(a.days)):
        prefix = "start{:02d}__".format(day)
        todo = [f for f in files if f[1].startswith(prefix) and f[1].endswith(a.pattern)]
        if not todo:
            log("day {:02d}: no files match".format(day))
            continue
        todo = [f for f in todo if not os.path.exists(os.path.join(a.dest, f[1] + ".ok"))]
        if not todo:
            log("day {:02d}: already complete, skipping".format(day))
            continue
        gb = sum(f[2] for f in todo) / 1e9
        log("day {:02d}: {} file(s), {:.1f} GB".format(day, len(todo), gb))
        for f in todo:
            log("   {}  ({:.1f} GB)".format(f[1], f[2] / 1e9))
        if a.dry_run:
            continue
        free = os.statvfs(a.dest)
        if free.f_bavail * free.f_frsize < sum(f[2] for f in todo):
            log("not enough free space in {} for this day; stopping".format(a.dest))
            break
        if n:
            time.sleep(a.pause)

        for i in range(0, len(todo), a.parallel):
            batch = todo[i:i + a.parallel]
            procs = []
            for fid, name, size, md5 in batch:
                cmd = ["wget", "-c", "-nv", "--tries=10", "--waitretry=60",
                       "--user-agent", UA, "-O", os.path.join(a.dest, name),
                       "{}/api/access/datafile/{}".format(BASE, fid)]
                if a.limit_rate:
                    cmd.insert(1, "--limit-rate=" + a.limit_rate)
                procs.append(subprocess.Popen(cmd))
            codes = [pr.wait() for pr in procs]
            for (fid, name, size, md5), code in zip(batch, codes):
                path = os.path.join(a.dest, name)
                if code != 0:
                    log("FAILED (wget exit {}): {}".format(code, name))
                    failed.append(name)
                elif os.path.getsize(path) != size:
                    log("SIZE MISMATCH, partial kept for resume: {}".format(name))
                    failed.append(name)
                elif md5 and md5sum(path) != md5:
                    log("MD5 MISMATCH: {}".format(name))
                    failed.append(name)
                else:
                    open(path + ".ok", "w").close()
                    log("ok: {}".format(name))
        if failed:
            log("stopping after a failure; re-run the same command to resume")
            break

    if failed:
        sys.exit(1)
    log("done")


if __name__ == "__main__":
    main()