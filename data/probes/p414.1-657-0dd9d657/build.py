#!/usr/bin/env python3
"""Build the p414.1 norm probe for BEFORE 57da104e and AFTER 0dd9d657.

Both revisions are built as baseline builds (no `-C target-cpu`) with the
harness `new-api` feature, because 57da104e already carries the five new
reduction functions. The AFTER head is linked twice so the f64 axis-0 cells
are checked for code-placement sensitivity; the second binary uses a different
final function alignment and is verified to have a different sha256 and a
different address mod 64 for the AVX-512 f64 BlueAcc sweep symbol.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

BEFORE_SHA = "57da104e8bbe549342012520f620c89cdf3948c4"
AFTER_SHA = "0dd9d6579f5a540de566cb5a2d15b96009dee746"
SYMBOL_MARKERS = (
    "pulp::x86::v4::V4",
    "SweepRun<strided_basic::norm_reduce::BlueAcc<false>, f64,",
)
LINKB_LLVM_VARIANTS = [
    ["-C", "llvm-args=-align-all-functions=6"],
    ["-C", "llvm-args=-align-all-functions=5"],
    ["-C", "llvm-args=-align-all-functions=4"],
    ["-C", "llvm-args=-align-all-functions=3"],
    ["-C", "llvm-args=-align-all-functions=2"],
    ["-C", "llvm-args=-align-all-functions=1"],
]
LINKB_PAD_SIZES = [1, 17, 64, 257, 1024]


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


def find_symbol(binary: Path) -> tuple[str, int, int]:
    out = run(["nm", "-C", "--defined-only", str(binary)])
    matches = []
    for line in out.splitlines():
        if all(marker in line for marker in SYMBOL_MARKERS):
            parts = line.split(None, 2)
            if len(parts) == 3 and re.fullmatch(r"[0-9a-fA-F]+", parts[0]):
                matches.append((int(parts[0], 16), parts[2]))
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one sweep symbol in {binary}, got {len(matches)}:\n"
            + "\n".join(f"  {a:#x} {s}" for a, s in matches)
        )
    addr, symbol = matches[0]
    return symbol, addr, addr % 64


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


def build_binary(work_root: Path, tag: str, features: str | None, extra_args=None) -> Path:
    slot_root = work_root / "slot"
    harness = slot_root / f"harness-{tag}"
    target = slot_root / f"target-{tag}"
    env = build_env(target)
    if extra_args:
        cmd = ["cargo", "rustc", "--release"]
        if features:
            cmd += ["--features", features]
        cmd += ["--manifest-path", str(harness / "Cargo.toml"), "--", *extra_args]
    else:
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

    # BEFORE: base revision 57da104e, with the new-api harness feature.
    before_exe = build_binary(work_root, "before", "new-api")
    before_bin = bin_root / "norm_probe-before"
    shutil.copy2(before_exe, before_bin)
    before_bin.chmod(0o755)
    print(f"built norm_probe-before -> {before_bin}", flush=True)

    # AFTER link A: baseline build with the new API.
    after_exe = build_binary(work_root, "after", "new-api")
    link_a = bin_root / "norm_probe-after-linkA"
    shutil.copy2(after_exe, link_a)
    link_a.chmod(0o755)
    sym_a, addr_a, mod_a = find_symbol(link_a)
    sha_a = sha256(link_a)
    print(f"linkA: sha256={sha_a} mod64={mod_a} addr={addr_a:#x} symbol={sym_a}", flush=True)

    # AFTER link B: same revision and harness, different final alignment/link.
    link_b = bin_root / "norm_probe-after-linkB"
    chosen = None
    sym_b = None
    addr_b = None
    mod_b = None
    sha_b = None
    harness_after = slot_root / "harness-after"
    original_main = (harness_after / "src" / "main.rs").read_text()

    def try_candidate(label, builder):
        nonlocal chosen, sym_b, addr_b, mod_b, sha_b
        try:
            after_exe = builder()
        except Exception as exc:
            print(f"linkB candidate {label}: build failed: {exc}", flush=True)
            return False
        shutil.copy2(after_exe, link_b)
        link_b.chmod(0o755)
        sym_b, addr_b, mod_b = find_symbol(link_b)
        sha_b = sha256(link_b)
        print(
            f"linkB candidate {label}: sha256={sha_b} mod64={mod_b} addr={addr_b:#x}",
            flush=True,
        )
        if sha_b != sha_a and mod_b != mod_a:
            chosen = label
            return True
        return False

    for variant in LINKB_LLVM_VARIANTS:
        if try_candidate(f"llvm:{variant}", lambda v=variant: build_binary(work_root, "after", "new-api", v)):
            break
    if chosen is None:
        for pad_n in LINKB_PAD_SIZES:
            (harness_after / "src" / "main.rs").write_text(original_main)
            main_path = harness_after / "src" / "main.rs"
            text = main_path.read_text()
            old = "fn main() {\n    let Some(args) = parse_args() else {"
            new = "fn main() {\n    let _ = p414_link_pad(core::hint::black_box(1));\n    let Some(args) = parse_args() else {"
            if old not in text:
                raise RuntimeError("could not inject link pad call")
            text = text.replace(old, new, 1)
            nops = "\n".join("    core::arch::asm!(\"nop\", options(nostack, preserves_flags));" for _ in range(pad_n))
            text += (
                "\n#[no_mangle]\n#[inline(never)]\npub extern \"C\" fn p414_link_pad(x: u64) -> u64 {\n"
                "    let y = core::hint::black_box(x);\n"
                f"{nops}\n"
                "    core::hint::black_box(y)\n}\n"
            )
            main_path.write_text(text)
            if try_candidate(f"pad:{pad_n}", lambda: build_binary(work_root, "after", "new-api")):
                break
        (harness_after / "src" / "main.rs").write_text(original_main)
    if chosen is None or sym_b is None or addr_b is None or mod_b is None or sha_b is None:
        raise RuntimeError("could not produce a differently linked AFTER binary with a different symbol address mod 64")
    print(f"linkB: variant={chosen} sha256={sha_b} mod64={mod_b} addr={addr_b:#x} symbol={sym_b}", flush=True)

    existing_before = run([str(before_bin), "--list-existing-cells"])
    existing_after = run([str(link_a), "--list-existing-cells"])
    if existing_before != existing_after:
        raise RuntimeError("existing-cell list differs between before and after binaries")
    pairs = run([str(link_a), "--list-pairs"])
    paths = run([str(link_a), "--list-paths"])
    (logs / "existing-cells.tsv").write_text(existing_before)
    (logs / "pairs.tsv").write_text(pairs)
    (logs / "paths.tsv").write_text(paths)
    n_pairs = len(pairs.splitlines())
    n_existing = len(existing_before.splitlines())
    if n_pairs == 0 or n_existing == 0:
        raise RuntimeError(f"empty cell lists: pairs={n_pairs} existing={n_existing}")

    lines = []
    for p in sorted(bin_root.iterdir()):
        if p.is_file():
            lines.append(f"{sha256(p)}  {p.name}")
    (logs / "binaries.sha256").write_text("\n".join(lines) + "\n")

    link_lines = [
        "link\tbinary\tsha256\tsymbol\taddress\taddress_mod64",
        f"before\tnorm_probe-before\t{sha256(before_bin)}\t-\t-\t-",
        f"linkA\tnorm_probe-after-linkA\t{sha_a}\t{sym_a}\t{addr_a:#x}\t{mod_a}",
        f"linkB\tnorm_probe-after-linkB\t{sha_b}\t{sym_b}\t{addr_b:#x}\t{mod_b}",
    ]
    (logs / "links.tsv").write_text("\n".join(link_lines) + "\n")

    check_script = work_root / "check_link_series.py"
    if check_script.is_file():
        run([sys.executable, str(check_script), str(work_root)], capture=False)

    print(
        f"BUILD_OK before={BEFORE_SHA} after={AFTER_SHA} pairs={n_pairs} existing={n_existing} "
        f"linkA_sha={sha_a} linkA_mod64={mod_a} linkB_sha={sha_b} linkB_mod64={mod_b}",
        flush=True,
    )


if __name__ == "__main__":
    main()
