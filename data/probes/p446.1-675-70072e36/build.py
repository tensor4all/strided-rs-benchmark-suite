#!/usr/bin/env python3
"""Build the p446.1 four-input probe for:
  before = bfd4f4421c8212a2e14bd40154015401ac4afd71 (strided-rs main / PR #675 base)
  after  = 70072e3654cf5ea117228ce078217a1c2d112c7b (strided-rs#675 / #672 head)
Both are baseline builds (RUSTFLAGS="") of the same harness, -j4.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

BEFORE_SHA = "bfd4f4421c8212a2e14bd40154015401ac4afd71"
AFTER_SHA = "70072e3654cf5ea117228ce078217a1c2d112c7b"
TAGS = ("before", "after")
EXPECTED = {"before": BEFORE_SHA, "after": AFTER_SHA}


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
    env["CARGO_BUILD_JOBS"] = os.environ.get("CARGO_BUILD_JOBS", "4")
    return env


def prepare_checkout(work_root: Path) -> dict[str, str]:
    slot_root = work_root / "slot"
    bundle = work_root / "strided-rs.bundle"
    base = slot_root / "strided-rs-base"
    if not (base / ".git").is_dir():
        run(["git", "clone", "--no-hardlinks", str(bundle), str(base)])
    run(
        [
            "git",
            "-C",
            str(base),
            "fetch",
            str(bundle),
            "+refs/heads/*:refs/remotes/bundle/*",
        ]
    )
    before_sha = run(["git", "-C", str(base), "rev-parse", "refs/remotes/bundle/main"]).strip()
    if before_sha != BEFORE_SHA:
        raise RuntimeError(f"before: expected {BEFORE_SHA}, got {before_sha}")
    after_sha = run(["git", "-C", str(base), "rev-parse", f"{AFTER_SHA}^{{commit}}"]).strip()
    if after_sha != AFTER_SHA:
        raise RuntimeError(f"after: expected {AFTER_SHA}, got {after_sha}")
    shas = {"before": before_sha, "after": after_sha}
    for tag in TAGS:
        sha = shas[tag]
        src_dir = slot_root / f"strided-rs-{tag}"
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
    return shas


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
    exe = target / "release" / "four_inputs_probe"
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

    shas = prepare_checkout(work_root)
    for tag in TAGS:
        prepare_harness(work_root, tag)

    binaries = {}
    for tag in TAGS:
        exe = build_binary(work_root, tag)
        dest = bin_root / f"four_inputs_probe-{tag}"
        shutil.copy2(exe, dest)
        dest.chmod(0o755)
        binaries[tag] = dest
        print(f"built four_inputs_probe-{tag} sha={shas[tag]} -> {dest}", flush=True)

    lists = {}
    for tag in TAGS:
        lists[tag] = run([str(binaries[tag]), "--list-cells"])
    if lists["before"] != lists["after"]:
        raise RuntimeError("cell list differs between binaries")
    (logs / "cells.tsv").write_text(lists["after"])
    if not lists["after"].strip():
        raise RuntimeError("empty cell list")

    lines = []
    rev_lines = ["tag\tstrided_rs_sha\tbinary\tsha256"]
    for tag in TAGS:
        sha = shas[tag]
        p = binaries[tag]
        digest = sha256(p)
        lines.append(f"{digest}  {p.name}")
        rev_lines.append(f"{tag}\t{sha}\t{p.name}\t{digest}")
    (logs / "binaries.sha256").write_text("\n".join(lines) + "\n")
    (logs / "revisions.tsv").write_text("\n".join(rev_lines) + "\n")
    print(
        "BUILD_OK "
        + " ".join(f"{tag}={shas[tag]}:{sha256(binaries[tag])}" for tag in TAGS),
        flush=True,
    )


if __name__ == "__main__":
    main()
