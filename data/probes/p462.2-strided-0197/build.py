#!/usr/bin/env python3
"""Build the existing harness binaries for before/after strided-rs revisions."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

BEFORE_SHA = "e444120b872dba2a186de3bb5553e3d48f83e8ce"
AFTER_SHA = "86d8b55671434c1f324b79ba8053e3b4c8dec4bf"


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


def build_rev(work_root: Path, tag: str, sha: str):
    slot_root = work_root / "slot"
    bin_root = slot_root / "bin"
    logs = work_root / "logs"
    src_dir = slot_root / f"strided-rs-{tag}"
    bundle = work_root / "strided-rs.bundle"
    bin_root.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    if not (src_dir / ".git").is_dir():
        run(["git", "clone", "--no-hardlinks", str(bundle), str(src_dir)])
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

    # Built-in strided-nn benches (existing harnesses).
    nn_json = logs / f"cargo-nn-{tag}.json"
    run([
        "cargo", "build", "--release", "--manifest-path", str(src_dir / "Cargo.toml"),
        "-p", "strided-nn", "--bench", "row_families", "--bench", "norm_silu",
        "--bench", "softmax_axis", "--message-format=json-render-diagnostics",
    ], env=env, stdout_path=nn_json)
    wanted = {"row_families", "norm_silu", "softmax_axis"}
    found = {}
    for line in nn_json.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-artifact":
            continue
        target = msg.get("target") or {}
        name = target.get("name")
        exe = msg.get("executable")
        if name in wanted and exe:
            found[name] = Path(exe)
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"{tag}: missing bench binaries: {sorted(missing)}")
    for name, exe in found.items():
        dst = bin_root / f"{name}-{tag}"
        shutil.copy2(exe, dst)
        dst.chmod(0o755)
        print(f"built {name}-{tag} -> {dst}", flush=True)

    # softmax_extra harness (reused verbatim from p382.1-strided649-softmax).
    extra_dir = slot_root / f"softmax_extra-{tag}"
    if extra_dir.exists():
        shutil.rmtree(extra_dir)
    shutil.copytree(work_root / "softmax_extra_template", extra_dir)
    cargo_toml = extra_dir / "Cargo.toml"
    text = cargo_toml.read_text().replace("../strided-rs/", str(src_dir) + "/")
    cargo_toml.write_text(text)
    run(["cargo", "build", "--release", "--features", "parallel",
         "--manifest-path", str(cargo_toml)], env=env)
    dst = bin_root / f"softmax_extra-{tag}"
    shutil.copy2(Path(env["CARGO_TARGET_DIR"]) / "release" / "softmax_extra", dst)
    dst.chmod(0o755)
    print(f"built softmax_extra-{tag} -> {dst}", flush=True)

    # row_probe harness (committed p383.1 probe harness).
    probe_dir = slot_root / f"row_probe-{tag}"
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    shutil.copytree(work_root / "row_probe_template", probe_dir)
    cargo_toml = probe_dir / "Cargo.toml"
    text = cargo_toml.read_text().replace("../strided-rs/", str(src_dir) + "/")
    cargo_toml.write_text(text)
    run(["cargo", "build", "--release", "--manifest-path", str(cargo_toml)], env=env)
    dst = bin_root / f"row_probe-{tag}"
    shutil.copy2(Path(env["CARGO_TARGET_DIR"]) / "release" / "row_probe", dst)
    dst.chmod(0o755)
    print(f"built row_probe-{tag} -> {dst}", flush=True)


def main():
    work_root = Path(__file__).resolve().parent
    build_rev(work_root, "before", BEFORE_SHA)
    build_rev(work_root, "after", AFTER_SHA)
    bin_root = work_root / "slot" / "bin"
    lines = []
    for p in sorted(bin_root.iterdir()):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}")
    (work_root / "logs" / "binaries.sha256").write_text("\n".join(lines) + "\n")
    print(f"BUILD_OK before={BEFORE_SHA} after={AFTER_SHA}", flush=True)


if __name__ == "__main__":
    main()
