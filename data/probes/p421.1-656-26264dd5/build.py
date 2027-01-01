#!/usr/bin/env python3
"""Build the p421.1 LayerNorm input-VJP probe for:
  before = main 6bc1d7bce7c52a3918ca756a35c4e09f0a197b51
  after  = PR strided-rs#656 head 26264dd5d65f06505ab6a83eb0457888b5fde028
  pre646 = pre-#646 base 2df7b354f918a6d0755ef8bd548b14d68927eb92
All three are baseline builds (RUSTFLAGS="") of the same harness.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

BEFORE_SHA = "6bc1d7bce7c52a3918ca756a35c4e09f0a197b51"
AFTER_SHA = "26264dd5d65f06505ab6a83eb0457888b5fde028"
PRE646_SHA = "2df7b354f918a6d0755ef8bd548b14d68927eb92"
TAGS = (
    ("before", BEFORE_SHA),
    ("after", AFTER_SHA),
    ("pre646", PRE646_SHA),
)


def run(cmd, *, env=None, capture=True):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    res = subprocess.run(cmd, env=env, capture_output=capture, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed ({res.returncode}): {cmd}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
    return res.stdout


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_env(target: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:" + env.get("PATH", "")
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env["RUSTFLAGS"] = ""
    env["CARGO_TARGET_DIR"] = str(target)
    env["CARGO_BUILD_JOBS"] = os.environ.get("CARGO_BUILD_JOBS", "16")
    return env


def prepare_checkout(work_root: Path, tag: str, sha: str) -> Path:
    slot_root = work_root / "slot"
    src_dir = slot_root / f"strided-rs-{tag}"
    bundle = work_root / "strided-rs.bundle"
    if not (src_dir / ".git").is_dir():
        run(["git", "clone", "--no-hardlinks", str(bundle), str(src_dir)])
    run(
        [
            "git",
            "-C",
            str(src_dir),
            "fetch",
            str(bundle),
            "+refs/heads/*:refs/remotes/bundle/*",
        ]
    )
    run(["git", "-C", str(src_dir), "checkout", "--detach", sha])
    actual = run(["git", "-C", str(src_dir), "rev-parse", "HEAD"]).strip()
    if actual != sha:
        raise RuntimeError(f"{tag}: expected {sha}, got {actual}")
    dirty = run(
        ["git", "-C", str(src_dir), "status", "--porcelain", "--untracked-files=no"]
    ).strip()
    if dirty:
        raise RuntimeError(f"{tag}: working tree is dirty:\n{dirty}")
    print(f"strided_rs_sha[{tag}]: {actual} (clean)", flush=True)
    return src_dir


def prepare_harness(work_root: Path, tag: str) -> Path:
    slot_root = work_root / "slot"
    harness = slot_root / f"harness-{tag}"
    if harness.exists():
        shutil.rmtree(harness)
    shutil.copytree(work_root / "harness_template", harness)
    cargo_toml = harness / "Cargo.toml"
    text = cargo_toml.read_text().replace("../strided-rs/", f"../strided-rs-{tag}/")
    cargo_toml.write_text(text)
    for line in text.splitlines():
        if line.startswith("strided-"):
            print(line, flush=True)
    return harness


def build_binary(work_root: Path, tag: str) -> Path:
    slot_root = work_root / "slot"
    harness = slot_root / f"harness-{tag}"
    target = slot_root / f"target-{tag}"
    env = build_env(target)
    cmd = [
        "cargo",
        "build",
        "--release",
        "--manifest-path",
        str(harness / "Cargo.toml"),
    ]
    run(cmd, env=env, capture=False)
    exe = target / "release" / "norm_vjp_probe"
    if not exe.is_file():
        raise RuntimeError(f"build did not produce {exe}")
    return exe


def main():
    work_root = Path.cwd()
    slot_root = work_root / "slot"
    bin_root = slot_root / "bin"
    logs = work_root / "logs"
    bin_root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    for tag, sha in TAGS:
        prepare_checkout(work_root, tag, sha)
        prepare_harness(work_root, tag)

    binaries = {}
    for tag, sha in TAGS:
        exe = build_binary(work_root, tag)
        dest = bin_root / f"norm_vjp_probe-{tag}"
        shutil.copy2(exe, dest)
        dest.chmod(0o755)
        binaries[tag] = dest
        print(f"built norm_vjp_probe-{tag} sha={sha} -> {dest}", flush=True)

    lists = {}
    for tag, _ in TAGS:
        lists[tag] = run([str(binaries[tag]), "--list-cells"])
    if lists["before"] != lists["after"] or lists["before"] != lists["pre646"]:
        raise RuntimeError("cell list differs between binaries")
    (logs / "cells.tsv").write_text(lists["after"])
    if not lists["after"].strip():
        raise RuntimeError("empty cell list")

    lines = []
    rev_lines = ["tag\tstrided_rs_sha\tbinary\tsha256"]
    for tag, sha in TAGS:
        p = binaries[tag]
        digest = sha256(p)
        lines.append(f"{digest}  {p.name}")
        rev_lines.append(f"{tag}\t{sha}\t{p.name}\t{digest}")
    (logs / "binaries.sha256").write_text("\n".join(lines) + "\n")
    (logs / "revisions.tsv").write_text("\n".join(rev_lines) + "\n")
    print(
        "BUILD_OK "
        + " ".join(f"{tag}={sha256(binaries[tag])}" for tag, _ in TAGS),
        flush=True,
    )


if __name__ == "__main__":
    main()
