#!/usr/bin/env python3
"""p406.6 batched-repeat build: build batched softmax_extra for both before (0.19.6) and after (#662)."""
from __future__ import annotations
import argparse
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

BEFORE_SHA = "e444120b872dba2a186de3bb5553e3d48f83e8ce"
AFTER_SHA = "6bc1d7bce7c52a3918ca756a35c4e09f0a197b51"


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


def build_side(work_root: Path, tag: str, sha: str):
    slot_root = work_root / "slot"
    bin_root = slot_root / "bin"
    logs = work_root / "logs"
    src_dir = slot_root / f"strided-rs-{tag}"
    bin_root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    if not (src_dir / ".git").is_dir():
        raise RuntimeError(f"missing source checkout: {src_dir}")
    run(["git", "-C", str(src_dir), "checkout", "--detach", sha])
    actual = run(["git", "-C", str(src_dir), "rev-parse", "HEAD"]).strip()
    if actual != sha:
        raise RuntimeError(f"{tag}: expected {sha}, got {actual}")
    dirty = run(["git", "-C", str(src_dir), "status", "--porcelain", "--untracked-files=no"]).strip()
    if dirty:
        raise RuntimeError(f"{tag}: working tree is dirty:\n{dirty}")
    print(f"strided_rs_sha[{tag}]: {actual} (clean)", flush=True)

    env = dict(os.environ)
    env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:" + env.get("PATH", "")
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env["RUSTFLAGS"] = "-C target-cpu=znver5"
    env["CARGO_TARGET_DIR"] = str(slot_root / f"target-{tag}")
    env["CARGO_BUILD_JOBS"] = os.environ.get("CARGO_BUILD_JOBS", "8")

    extra_dir = slot_root / f"softmax_extra-{tag}"
    if extra_dir.exists():
        shutil.rmtree(extra_dir)
    shutil.copytree(work_root / "softmax_extra_template", extra_dir)
    cargo_toml = extra_dir / "Cargo.toml"
    text = cargo_toml.read_text().replace("../strided-rs/", str(src_dir) + "/")
    cargo_toml.write_text(text)

    build_json = logs / f"cargo-softmax_extra-{tag}.json"
    run(
        [
            "cargo",
            "build",
            "--release",
            "--features",
            "parallel",
            "--manifest-path",
            str(cargo_toml),
            "--message-format=json-render-diagnostics",
        ],
        env=env,
        stdout_path=build_json,
    )
    src_bin = Path(env["CARGO_TARGET_DIR"]) / "release" / "softmax_extra"
    dst = bin_root / f"softmax_extra-{tag}"
    shutil.copy2(src_bin, dst)
    dst.chmod(0o755)
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"built softmax_extra-{tag} -> {dst} sha256={h}", flush=True)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", required=True)
    args = ap.parse_args()
    work_root = Path(args.work_root)

    h_before = build_side(work_root, "before", BEFORE_SHA)
    h_after = build_side(work_root, "after", AFTER_SHA)

    lines = [
        f"{h_after}  softmax_extra-after",
        f"{h_before}  softmax_extra-before",
    ]
    (work_root / "logs" / "binaries.sha256").write_text("\n".join(lines) + "\n")
    print(f"BUILD_OK before={BEFORE_SHA} after={AFTER_SHA}", flush=True)


if __name__ == "__main__":
    main()
