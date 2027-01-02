#!/usr/bin/env python3
"""Build the norm probe for the BEFORE and AFTER strided-rs revisions."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

BEFORE_SHA = "05e1942ea5cf83d552a81499f5bfec75841e7a39"
AFTER_SHA = "5e8ecc222a3e8468f9c8ac9c3d61624cc7293cf3"


def run(cmd, *, env=None, cwd=None, capture=True):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    res = subprocess.run(
        cmd, env=env, cwd=cwd, capture_output=capture, text=True
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed ({res.returncode}): {cmd}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )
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

    env = dict(os.environ)
    env["PATH"] = f"{os.path.expanduser('~')}/.cargo/bin:" + env.get("PATH", "")
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    env["RUSTFLAGS"] = "-C target-cpu=znver5"
    env["CARGO_TARGET_DIR"] = str(slot_root / f"target-{tag}")
    env["CARGO_BUILD_JOBS"] = os.environ.get("CARGO_BUILD_JOBS", "8")

    cmd = ["cargo", "build", "--release", "--manifest-path", str(cargo_toml)]
    if tag == "after":
        cmd += ["--features", "new-api"]
    run(cmd, env=env, capture=False)

    exe = Path(env["CARGO_TARGET_DIR"]) / "release" / "norm_probe"
    dst = bin_root / f"norm_probe-{tag}"
    shutil.copy2(exe, dst)
    dst.chmod(0o755)
    print(f"built norm_probe-{tag} -> {dst}", flush=True)


def main():
    work_root = Path(__file__).resolve().parent
    build_rev(work_root, "before", BEFORE_SHA)
    build_rev(work_root, "after", AFTER_SHA)
    bin_root = work_root / "slot" / "bin"
    logs = work_root / "logs"
    existing_before = run([str(bin_root / "norm_probe-before"), "--list-existing-cells"])
    existing_after = run([str(bin_root / "norm_probe-after"), "--list-existing-cells"])
    if existing_before != existing_after:
        raise RuntimeError("existing-cell list differs between before and after binaries")
    pairs = run([str(bin_root / "norm_probe-after"), "--list-pairs"])
    (logs / "existing-cells.tsv").write_text(existing_before)
    (logs / "pairs.tsv").write_text(pairs)
    n_pairs = len(pairs.splitlines())
    n_existing = len(existing_before.splitlines())
    if n_pairs == 0 or n_existing == 0:
        raise RuntimeError(f"empty cell lists: pairs={n_pairs} existing={n_existing}")
    lines = []
    for p in sorted(bin_root.iterdir()):
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}")
    (logs / "binaries.sha256").write_text("\n".join(lines) + "\n")
    print(
        f"BUILD_OK before={BEFORE_SHA} after={AFTER_SHA} pairs={n_pairs} existing={n_existing}",
        flush=True,
    )


if __name__ == "__main__":
    main()
