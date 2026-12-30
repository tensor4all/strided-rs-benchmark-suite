# strided-rs#652 row-kernel probe (EVO-X2)

Before/after measurement of `tensor4all/strided-rs#652` (Closes #643): long-row
thread fan-out in `strided-nn` row kernels (`softmax_row_forward`,
`norm_row_forward`). Results and the table are in [`REPORT.md`](REPORT.md).

- BEFORE: `79ba247842c3c0d406064de8a0067ab41d6cfde8`
- AFTER: `21df2d6b284fb2620a50813c71208d29dab5288d`

The probe is a standalone crate (`harness/`) linked against a local
`strided-rs` checkout at each revision. One Slurm job per thread count (1, 4,
16) runs every cell at that thread count, alternating the before/after
binaries ABBA over three rounds. The build job builds both revisions and runs
a real dry-run measurement of one long-row and one short-row cell before the
thread jobs may start (`afterok`). Results live in `~/work/p383.1-strided652/`
on evo2; scratch checkouts and `CARGO_TARGET_DIR` live under
`~/projects/workers/evo2-w7/p383.1-strided652/`.
