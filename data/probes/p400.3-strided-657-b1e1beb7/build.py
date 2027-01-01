#!/usr/bin/env python3
"""Build the p400.3 norm probe for BEFORE 57da104e and AFTER b1e1beb7.

Both revisions are built as baseline builds (no `-C target-cpu`) with the
harness `new-api` feature, because 57da104e already carries the five new
reduction functions.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

BEFORE_SHA = "57da104e8bbe549342012520f620c89cdf3948c4"
AFTER_SHA = "b1e1beb714fe8050aecf329adc1a41bb8be4af4b"


def run(cmd, *, env=None, cwd=None, capture=True):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    res = subprocess.run(cmd, env=env, cwd=cwd, capture_output=capture, text=True)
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
    run(["git", "-C", str(src_dir), "fetch", str(bundle), "+refs/heads/*:refs/remotes/bundle/*"])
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
        if line.startswith("strided-basic"):
            print(line, flush=True)
    return harness


def build_binary(work_root: Path, tag: str, features: str | None) -> Path:
    slot_root = work_root / "slot"
    harness = slot_root / f"harness-{tag}"
    target = slot_root / f"target-{tag}"
    env = build_env(target)
    cmd = ["cargo", "build", "--release", "--manifest-path", str(harness / "Cargo.toml")]
    if features:
        cmd += ["--features", features]
    run(cmd, env=env, capture=False)
    exe = target / "release" / "norm_probe"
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

    prepare_checkout(work_root, "before", BEFORE_SHA)
    prepare_checkout(work_root, "after", AFTER_SHA)

    prepare_harness(work_root, "before")
    prepare_harness(work_root, "after")

    before_exe = build_binary(work_root, "before", "new-api")
    before_bin = bin_root / "norm_probe-before"
    shutil.copy2(before_exe, before_bin)
    before_bin.chmod(0o755)

    after_exe = build_binary(work_root, "after", "new-api")
    after_bin = bin_root / "norm_probe-after"
    shutil.copy2(after_exe, after_bin)
    after_bin.chmod(0o755)

    existing_before = run([str(before_bin), "--list-existing-cells"])
    existing_after = run([str(after_bin), "--list-existing-cells"])
    if existing_before != existing_after:
        raise RuntimeError("existing-cell list differs between before and after binaries")
    pairs = run([str(after_bin), "--list-pairs"])
    paths = run([str(after_bin), "--list-paths"])
    (logs / "existing-cells.tsv").write_text(existing_before)
    (logs / "pairs.tsv").write_text(pairs)
    (logs / "paths.tsv").write_text(paths)
    if not pairs.splitlines() or not existing_before.splitlines():
        raise RuntimeError("empty cell lists")

    lines = []
    for p in sorted(bin_root.iterdir()):
        if p.is_file():
            lines.append(f"{sha256(p)}  {p.name}")
    (logs / "binaries.sha256").write_text("\n".join(lines) + "\n")

    print(
        f"BUILD_OK before={BEFORE_SHA} after={AFTER_SHA} "
        f"before_sha256={sha256(before_bin)} after_sha256={sha256(after_bin)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
