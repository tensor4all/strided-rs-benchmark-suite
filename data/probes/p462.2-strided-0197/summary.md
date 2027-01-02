# p462.2 summary (AFTER/BEFORE, >1 slower)

Gate: no cell slower than 3 % except the LayerNorm input VJP cells of (A).

Full per-cell table: `summary.tsv` and `README.md`.

- 1T: 104 cells; 42 cells > 1.03 (31 exempt LayerNorm input VJP, 11 gate failures).
- 8T: 40 cells; 5 cells > 1.03 (0 exempt LayerNorm input VJP, 5 gate failures).

## Gate failures (not exempt, ratio > 1.03)

| Threads | Scope | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |
|---:|---|---|---:|---:|---:|---:|
| 1T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3354.000 | 3914.000 | 1.1670 | +16.70% |
| 8T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3425.000 | 3997.000 | 1.1670 | +16.70% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 42000.000 | 45000.000 | 1.0714 | +7.14% |
| 1T | C | `row_probe/f32_softmax_long_1048576` | 489798.328 | 520754.724 | 1.0632 | +6.32% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3356.500 | 3568.500 | 1.0632 | +6.32% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3428.000 | 3639.500 | 1.0617 | +6.17% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 500000.000 | 530000.000 | 1.0600 | +6.00% |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7912.000 | 8387.000 | 1.0600 | +6.00% |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7779.000 | 8236.000 | 1.0587 | +5.87% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 43000.000 | 45500.000 | 1.0581 | +5.81% |
| 1T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 502500.000 | 531000.000 | 1.0567 | +5.67% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 504500.000 | 532500.000 | 1.0555 | +5.55% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3551.500 | 3748.500 | 1.0555 | +5.55% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3476.000 | 3664.500 | 1.0542 | +5.42% |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8093.500 | 8519.000 | 1.0526 | +5.26% |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 7971.500 | 8380.500 | 1.0513 | +5.13% |

## Exempt LayerNorm input VJP cells over 1.03

| Threads | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |
|---:|---|---:|---:|---:|---:|
| 1T | `norm_silu/f32/w512-r1/vjp_fused` | 377.500 | 467.500 | 1.2384 | +23.84% |
| 1T | `norm_silu/f32/w1024-r16/vjp_fused` | 11637.000 | 14068.500 | 1.2089 | +20.89% |
| 1T | `norm_silu/f32/w1024-r1/vjp_fused` | 721.500 | 868.500 | 1.2037 | +20.37% |
| 1T | `norm_silu/f32/w4096-r1/vjp_fused` | 2927.000 | 3492.500 | 1.1932 | +19.32% |
| 1T | `norm_silu/f32/w512-r16/vjp_fused` | 5951.000 | 7084.500 | 1.1905 | +19.05% |
| 1T | `norm_silu/f64/w512-r16/vjp_fused` | 7214.000 | 8577.500 | 1.1890 | +18.90% |
| 1T | `norm_silu/f32/w2048-r16/vjp_fused` | 22985.000 | 27248.500 | 1.1855 | +18.55% |
| 1T | `norm_silu/f64/w512-r1/vjp_fused` | 456.000 | 538.000 | 1.1798 | +17.98% |
| 1T | `norm_silu/f32/w2048-r1/vjp_fused` | 1477.000 | 1740.000 | 1.1781 | +17.81% |
| 1T | `norm_silu/f32/w1024-r256/vjp_fused` | 201118.500 | 236065.000 | 1.1738 | +17.38% |
| 1T | `norm_silu/f64/w1024-r16/vjp_fused` | 13811.000 | 16146.500 | 1.1691 | +16.91% |
| 1T | `norm_silu/f32/w512-r256/vjp_fused` | 98540.500 | 114971.000 | 1.1667 | +16.67% |
| 1T | `norm_silu/f32/w4096-r256/vjp_fused` | 811423.000 | 943580.500 | 1.1629 | +16.29% |
| 1T | `norm_silu/f32/w4096-r16/vjp_fused` | 49532.000 | 57535.000 | 1.1616 | +16.16% |
| 1T | `norm_silu/f32/w2048-r256/vjp_fused` | 390942.000 | 453105.000 | 1.1590 | +15.90% |
| 1T | `norm_silu/f64/w1024-r1/vjp_fused` | 908.000 | 1052.000 | 1.1586 | +15.86% |
| 1T | `norm_silu/f64/w4096-r1/vjp_fused` | 3709.500 | 4281.500 | 1.1542 | +15.42% |
| 1T | `norm_silu/f64/w4096-r16/vjp_fused` | 66450.500 | 76652.000 | 1.1535 | +15.35% |
| 1T | `norm_silu/f32/w512-r4096/vjp_fused` | 1736521.000 | 1992233.000 | 1.1473 | +14.73% |
| 1T | `norm_silu/f64/w512-r256/vjp_fused` | 128564.000 | 147366.500 | 1.1463 | +14.63% |
| 1T | `norm_silu/f64/w2048-r1/vjp_fused` | 1846.500 | 2115.000 | 1.1454 | +14.54% |
| 1T | `row_families/A/strided/layer_norm/vjp_input` | 933003.500 | 1060249.500 | 1.1364 | +13.64% |
| 1T | `norm_silu/f64/w2048-r16/vjp_fused` | 31214.500 | 35427.000 | 1.1350 | +13.50% |
| 1T | `norm_silu/f64/w1024-r256/vjp_fused` | 243096.000 | 275865.500 | 1.1348 | +13.48% |
| 1T | `norm_silu/f64/w2048-r256/vjp_fused` | 526110.000 | 590324.000 | 1.1221 | +12.21% |
| 1T | `norm_silu/f64/w4096-r256/vjp_fused` | 1242406.500 | 1386447.000 | 1.1159 | +11.59% |
| 1T | `norm_silu/f32/w1024-r4096/vjp_fused` | 4229844.000 | 4496635.500 | 1.0631 | +6.31% |
| 1T | `norm_silu/f32/w4096-r4096/vjp_fused` | 18150530.000 | 19257836.000 | 1.0610 | +6.10% |
| 1T | `norm_silu/f64/w4096-r4096/vjp_fused` | 26027451.500 | 27575131.000 | 1.0595 | +5.95% |
| 1T | `norm_silu/f32/w1024-r4096/vjp_two_pass` | 5446911.000 | 5669089.000 | 1.0408 | +4.08% |
| 1T | `norm_silu/f64/w512-r4096/vjp_fused` | 3252984.000 | 3355465.500 | 1.0315 | +3.15% |
