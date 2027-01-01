# strided-rs#671 (#666) evo2 four-input rows at eec452ed (p436.1)

Measurement for `tensor4all/strided-rs#671` (four-input operations on the
default-on lane path, closes `#666`) at head
`eec452ed9ecfe9a18c61d42ebfc424a36b10c5ba`, BEFORE strided-rs main at build
time (resolved from the staged bundle; `d6a342ef139df8344d6fa24e82c9b9a56310942b`
at staging).

The four-input bench is serial (`Everything is serial` in
`strided-multilinear/benches/four_inputs.rs`), and the PR's Count Before You
Time table is one pinned core, so the measurement is 1 thread only.

## Cells

Exact names and sizes from `strided-multilinear/benches/four_inputs.rs` at
`eec452ed`:

- `cubic/f32` (367 terms, `NODES=128`, `CHANNELS=128`)
- `distance/direct/f32` (86 paths, `EDGES=128*46`)
- `arity-4/dense-128/{f32,f64}` (u=128, 32 paths, 16 segments, batch 64)
- `arity-4/dense-8/{f32,f64}` (u=8, 32 paths)
- `arity-4/unit-lane/{f32,f64}` (u=1, 32 paths)
- `arity-4/splat-128/{f32,f64}` (u=128, 32 paths, input 0 splat)
- `arity-4/packed-128/{f32,f64}` (u=128, lane step 2, 32 paths)
- `arity-4/packed-sparse/{f32,f64}` (u=128, 64 segments, lane step 2,
  1 path; the gated scalar control)

## Protocol

- BEFORE = strided-rs main at build time, resolved from the staged bundle and
  recorded as a full 40-hex in `logs/revisions.tsv`.
- AFTER = `eec452ed9ecfe9a18c61d42ebfc424a36b10c5ba`.
- Both built from source as baseline builds (`RUSTFLAGS=""`, release, thin LTO,
  `codegen-units = 1`); binaries are not committed, their sha256s are in
  `logs/revisions.tsv` and `logs/binaries.sha256`.
- ABBA, 3 rounds per cell, `reps=11`, `min_block_ms=50`, 1 thread pinned to CPU
  0, watched CPUs 0-7, observer pinned to CPUs 8-15.
- Bitwise check: main's four-input operations take the scalar loop
  (`lanes = !op_inputs.is_empty() && op_inputs.len() <= 3`), so BEFORE's output
  hash is the scalar-loop reference. `results/bitwise.tsv` records the per-arm
  hashes and whether AFTER equals it.
- Rehearsal on evo ran all 14 cells through both binaries (dryrun, 56 rows) and
  every cell matched BEFORE/AFTER bitwise.

## Status

Submitted to evo2 as `A-p436.1-671-eec452ed-build` and
`A-p436.1-671-eec452ed-cells1`; results are harvested from
`~/work/p436.1-671-eec452ed/` on evo2 and recorded here in a later turn.
