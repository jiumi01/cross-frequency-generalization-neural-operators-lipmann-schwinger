"""Catalogue the training/evaluation caches by checksum.

The caches under ``data/`` are not archived.  All 22 cache directories occupy
37.3 GB in uncompressed form (34.7 GiB): the 17 training corpora account for
15.6 GB and the five evaluation caches for 21.7 GB.  The 660 ``.npz`` chunk
files catalogued here total 26.5 GB; the remaining 10.8 GB are uncompressed
``.npy`` arrays in the four cross-grid caches.  The caches are
produced by a seeded generator, so a third party can rebuild them -- but
only if they can tell whether their rebuild is bit-identical to ours.  This
script writes the missing evidence: for every cache directory, the md5 of each
chunk file, the file count, the byte count and one digest over the sorted
(name, size, md5) list.

The output is small enough to archive, and ``results/cache_checksums.json`` is
cited by the Data Availability statement.

Usage:  python code/cache_checksums.py [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results", "cache_checksums.json")


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def scan():
    out = {}
    for name in sorted(os.listdir(DATA)):
        d = os.path.join(DATA, name)
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
        if not files:
            continue
        rows = [[f, os.path.getsize(os.path.join(d, f)),
                 md5(os.path.join(d, f))] for f in files]
        agg = hashlib.md5()
        for f, size, dig in rows:
            agg.update(("%s %d %s\n" % (f, size, dig)).encode())
        out[name] = {
            "chunks": len(rows),
            "bytes": sum(r[1] for r in rows),
            "digest": agg.hexdigest(),
            "chunk_md5": {f: dig for f, _, dig in rows},
        }
        print("[cache] %-22s %3d chunks  %8.1f MB  %s"
              % (name, len(rows), out[name]["bytes"] / 1048576.0,
                 agg.hexdigest()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="compare against the archived catalogue instead of writing it")
    args = ap.parse_args()
    cur = scan()
    if args.verify:
        if not os.path.exists(OUT):
            print("[cache] no catalogue at %s" % OUT)
            return 1
        with open(OUT, encoding="utf-8") as fh:
            old = json.load(fh)
        bad = [k for k in old if k not in cur or old[k]["digest"] != cur[k]["digest"]]
        bad += [k for k in cur if k not in old]
        if bad:
            print("[cache] MISMATCH: %s" % ", ".join(sorted(bad)))
            return 1
        print("[cache] all %d caches match the archived catalogue" % len(cur))
        return 0
    payload = {
        "generated_by": "code/cache_checksums.py",
        "note": ("md5 of every chunk file under data/<cache>/; `digest` is the md5 "
                 "of the sorted 'name size md5' listing. A bit-identical rebuild "
                 "reproduces `digest`."),
        "caches": cur,
    }
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("[cache] wrote %s (%d caches)" % (OUT, len(cur)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
