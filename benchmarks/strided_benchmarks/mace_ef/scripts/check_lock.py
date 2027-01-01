#!/usr/bin/env python3
"""Same dependency versions on both sides: check_lock.py ADAPTER.lock LLMLIP.lock"""
import sys
import tomllib


def packages(path):
    with open(path, "rb") as f:
        return {(p["name"], p["version"]) for p in tomllib.load(f)["package"]}


ours, theirs = map(packages, sys.argv[1:])
known = {name for name, _ in theirs}
drift = sorted(p for p in ours - theirs if p[0] in known)
if drift:
    sys.exit(f"locked differently from llmlip.rs: {drift}")
print(f"{len(ours & theirs)} dependencies locked as in llmlip.rs")
