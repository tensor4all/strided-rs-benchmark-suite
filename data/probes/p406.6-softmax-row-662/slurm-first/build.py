#!/usr/bin/env python3
"""p406.6 build: reuse the p399.1 0.19.6 binary and build main at #662 merge."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

BEFORE_SHA = "e444120b872dba2a186de3bb5553e3d48f83e8ce"
AFTER_SHA = "6bc1d7bce7c52a3918ca756a35c4e09f0a197b51"
BEFORE_BIN_SHA256 = "43a697f597df1834e7a3630a7707f0f747e04b05621a5f62dff96e0a70c4d25a"


def run(cmd, *, env=None, cwd=None, stdout_path=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    if stdout_path is not None:
        with open(stdout_path, "w") as out:
            res = subprocess.run(cmd, env=env, cwd=cwd, stdout=out, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"command failed ({res.returncode}): {cmd}\nstderr:\n{res.stderr}")
        return Path(stdout_path).read_text()
    res = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {cmd}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")
    return res.stdout


def build_after(work_root: Path):
    slot_root = work_root / "slot"
    bin_root = slot_root / "bin"
    logs = work_root / "logs"
    src_dir = slot_root / "strided-rs-after"
    bin_root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    before_bin = bin_root / "softmax_extra-before"
    if not before_bin.is_file():
        raise RuntimeError(f"missing reused 0.19.6 binary: {before_bin}")
    h = hashlib.sha256(before_bin.read_bytes()).hexdigest()
    if h != BEFORE_BIN_SHA256:
        raise RuntimeError(f"0.19.6 binary sha256 {h} != expected {BEFORE_BIN_SHA256}")
    print(f"reused softmax_extra-before sha256={h} (0.19.6 {BEFORE_SHA})", flush=True)

    if not (src_dir / ".git").is_dir():
        raise RuntimeError(f"missing source checkout: {src_dir}")
    run(["git", "-C", str(src_dir), "checkout", "--detach", AFTER_SHA])
    actual = run(["git", "-C", str(src_dir), "rev-parse", "HEAD"]).strip()
    if actual != AFTER_SHA:
        raise RuntimeError(f"after: expected {AFTER_SHA}, got {actual}")
    dirty = run(["git", "-C", str(src_dir), "status", "--porcelain", "--untracked-files=no"]).strip()
    if dirty:
        raise RuntimeError(f"after: working tree is dirty:\n{dirty}")
    print(f"strided_rs_sha[after]: {actual} (clean)", flush=True)

    env = dict(os.environ)
    env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:" + env.get("PATH", "")
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env["RUSTFLAGS"] = "-C target-cpu=znver5"
    env["CARGO_TARGET_DIR"] = str(slot_root / "target-after")
    env["CARGO_BUILD_JOBS"] = os.environ.get("CARGO_BUILD_JOBS", "8")

    extra_dir = slot_root / "softmax_extra-after"
    if extra_dir.exists():
        shutil.rmtree(extra_dir)
    shutil.copytree(work_root / "softmax_extra_template", extra_dir)
    cargo_toml = extra_dir / "Cargo.toml"
    text = cargo_toml.read_text().replace("../strided-rs/", str(src_dir) + "/")
    cargo_toml.write_text(text)
    build_json = logs / "cargo-softmax_extra-after.json"
    run(["cargo", "build", "--release", "--features", "parallel",
         "--manifest-path", str(cargo_toml), "--message-format=json-render-diagnostics"],
        env=env, stdout_path=build_json)
    src_bin = Path(env["CARGO_TARGET_DIR"]) / "release" / "softmax_extra"
    dst = bin_root / "softmax_extra-after"
    shutil.copy2(src_bin, dst)
    dst.chmod(0o755)
    print(f"built softmax_extra-after -> {dst}", flush=True)

    lines = []
    for p in sorted(bin_root.iterdir()):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}")
    (logs / "binaries.sha256").write_text("\n".join(lines) + "\n")


def main():
    work_root = Path(__file__).resolve().parent
    build_after(work_root)
    print(f"BUILD_OK before={BEFORE_SHA} after={AFTER_SHA}", flush=True)


if __name__ == "__main__":
    main()
