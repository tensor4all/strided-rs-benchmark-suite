#!/usr/bin/env python3
"""Verify the link series recorded by build.py.

Checks that logs/binaries.sha256 matches the binaries on disk, that links.tsv
records linkA and linkB with different sha256 values and both address mod 64
values, and that the recorded symbol addresses differ mod 64.
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path


def main():
    work_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    bin_root = work_root / "slot" / "bin"
    logs = work_root / "logs"

    binaries = {}
    for line in (logs / "binaries.sha256").read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        binaries[name.strip()] = digest.strip()
    for name, digest in binaries.items():
        path = bin_root / name
        if not path.is_file():
            raise SystemExit(f"CHECK_LINK_SERIES_FAIL missing binary {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"CHECK_LINK_SERIES_FAIL sha256 mismatch for {name}: {actual} != {digest}")

    with (logs / "links.tsv").open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    by_link = {row["link"]: row for row in rows}
    for required in ("before", "linkA", "linkB"):
        if required not in by_link:
            raise SystemExit(f"CHECK_LINK_SERIES_FAIL missing link row {required}")
    a = by_link["linkA"]
    b = by_link["linkB"]
    if a["sha256"] == b["sha256"]:
        raise SystemExit("CHECK_LINK_SERIES_FAIL linkA and linkB have the same sha256")
    if not a.get("address_mod64") or not b.get("address_mod64"):
        raise SystemExit("CHECK_LINK_SERIES_FAIL address_mod64 missing")
    if a["address_mod64"] == b["address_mod64"]:
        raise SystemExit("CHECK_LINK_SERIES_FAIL linkA and linkB have the same address mod 64")
    for row in (a, b):
        if binaries.get(row["binary"]) != row["sha256"]:
            raise SystemExit(f"CHECK_LINK_SERIES_FAIL links.tsv sha256 mismatch for {row['binary']}")
    print(
        "CHECK_LINK_SERIES_OK "
        f"before={by_link['before']['sha256']} "
        f"linkA={a['sha256']} mod64={a['address_mod64']} "
        f"linkB={b['sha256']} mod64={b['address_mod64']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
