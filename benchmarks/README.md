# Benchmarks

Benchmark results are grouped by what is being measured.

## Strided Benchmarks

Kernel-level benchmarks. Each page compares a credible naive baseline against
the relevant `strided-rs` path, and includes HPTT only for directly matching
cases:

- [Permutation kernels](strided_benchmarks/permute/README.md): JSON-defined
  patterns comparing naive, `strided_perm`, HPTT-compatible transpose cases,
  Julia Base, and Strided.jl.
- [Transpose-scale kernels](strided_benchmarks/transpose_scale/README.md): raw
  pointer naive loops, `copy_transpose_scale_into`, `map_into`, and
  `strided_perm::copy_into` where applicable.
- [Fused elementwise kernels](strided_benchmarks/fused_elementwise/README.md):
  per-op reused buffers versus `fused_elementwise_into` static DAG
  specializations and interpreter fallback.
- [MACE layer-1 CG A/B](strided_benchmarks/mace_layer1_ab/README.md):
  `strided-multilinear` versus llmlip.rs on the MACE-MP-0b3 `conv_tp` forward
  and VJP at f32/f64, 1T/4T and 128/1024 atoms.
- [MACE layer-1 replay and full EF](strided_benchmarks/mace_ef/README.md): captured
  production tensors of the second interaction, and the full energy/force call
  against PyTorch f64; llmlip.rs alone so far.

## Campaign Recording

The fused-softmax suite is also a campaign-toolkit campaign (`benchmarks/campaign.yaml`,
`benchmarks/suites/softmax.yaml`, `scripts/record_run.py`); see the top-level README for the
recording and `compare_runs` commands.

## Result Policy

- Keep benchmark setup and allocation outside timed regions unless the page says
  otherwise.
- Record the `strided-rs` git hash beside measured results.
- Do not publish HPTT rows unless the case is directly comparable and checked
  for correctness.
- Run thread-count variants sequentially.
