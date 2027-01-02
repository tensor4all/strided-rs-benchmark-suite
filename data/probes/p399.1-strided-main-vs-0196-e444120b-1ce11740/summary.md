# p399.1 summary (AFTER/BEFORE, >1 slower)

Gate: no cell slower than 3 % except the LayerNorm input VJP cells of (A).

Full per-cell table: `summary.tsv` and `README.md`.

- 1T: 104 cells; 71 cells > 1.03 (62 exempt LayerNorm input VJP, 9 gate failures).
- 8T: 40 cells; 7 cells > 1.03 (2 exempt LayerNorm input VJP, 5 gate failures).

## Gate failures (not exempt, ratio > 1.03)

| Threads | Scope | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |
|---:|---|---|---:|---:|---:|---:|
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8000.000 | 26500.000 | 3.3125 | +231.25% |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 8000.000 | 25500.000 | 3.1875 | +218.75% |
| 1T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 8T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 43500.000 | 46500.000 | 1.0690 | +6.90% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 45000.000 | 48000.000 | 1.0667 | +6.67% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 498000.000 | 529500.000 | 1.0633 | +6.33% |
| 1T | C | `row_probe/f32_softmax_long_1048576` | 489993.466 | 520008.294 | 1.0613 | +6.13% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 502500.000 | 532000.000 | 1.0587 | +5.87% |
| 1T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 502000.000 | 531000.000 | 1.0578 | +5.78% |

## Exempt LayerNorm input VJP cells over 1.03

| Threads | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |
|---:|---|---:|---:|---:|---:|
| 1T | `norm_silu/f32/w512-r16/vjp_fused` | 5905.000 | 8969.500 | 1.5190 | +51.90% |
| 1T | `norm_silu/f32/w1024-r1/vjp_fused` | 723.000 | 1096.000 | 1.5159 | +51.59% |
| 1T | `norm_silu/f32/w512-r1/vjp_fused` | 378.000 | 571.500 | 1.5119 | +51.19% |
| 1T | `norm_silu/f32/w1024-r16/vjp_fused` | 11699.000 | 17682.500 | 1.5115 | +51.15% |
| 1T | `norm_silu/f32/w4096-r1/vjp_fused` | 2943.500 | 4414.500 | 1.4997 | +49.97% |
| 1T | `norm_silu/f32/w2048-r1/vjp_fused` | 1473.000 | 2202.000 | 1.4949 | +49.49% |
| 1T | `norm_silu/f32/w4096-r256/vjp_fused` | 817997.000 | 1198941.500 | 1.4657 | +46.57% |
| 1T | `norm_silu/f32/w2048-r16/vjp_fused` | 23836.500 | 34904.000 | 1.4643 | +46.43% |
| 1T | `norm_silu/f32/w4096-r16/vjp_fused` | 50533.500 | 73964.000 | 1.4637 | +46.37% |
| 1T | `norm_silu/f32/w2048-r256/vjp_fused` | 393199.500 | 573453.000 | 1.4584 | +45.84% |
| 1T | `norm_silu/f32/w512-r256/vjp_fused` | 100429.000 | 146295.000 | 1.4567 | +45.67% |
| 1T | `norm_silu/f64/w1024-r1/vjp_fused` | 888.000 | 1285.000 | 1.4471 | +44.71% |
| 1T | `norm_silu/f64/w512-r1/vjp_fused` | 453.500 | 653.000 | 1.4399 | +43.99% |
| 1T | `norm_silu/f64/w512-r16/vjp_fused` | 7265.500 | 10385.500 | 1.4294 | +42.94% |
| 1T | `norm_silu/f32/w1024-r256/vjp_fused` | 209657.000 | 295489.000 | 1.4094 | +40.94% |
| 1T | `norm_silu/f64/w2048-r1/vjp_fused` | 1828.500 | 2568.000 | 1.4044 | +40.44% |
| 1T | `norm_silu/f64/w4096-r1/vjp_fused` | 3727.000 | 5202.000 | 1.3958 | +39.58% |
| 1T | `norm_silu/f64/w1024-r16/vjp_fused` | 14548.500 | 20209.500 | 1.3891 | +38.91% |
| 1T | `norm_silu/f64/w1024-r256/vjp_fused` | 244717.000 | 337550.000 | 1.3793 | +37.93% |
| 1T | `norm_silu/f32/w512-r4096/vjp_fused` | 1955876.500 | 2691348.500 | 1.3760 | +37.60% |
| 1T | `norm_silu/f64/w2048-r16/vjp_fused` | 32433.000 | 44542.000 | 1.3734 | +37.34% |
| 1T | `norm_silu/f64/w4096-r256/vjp_fused` | 1251574.500 | 1710202.000 | 1.3664 | +36.64% |
| 1T | `norm_silu/f64/w2048-r256/vjp_fused` | 530179.500 | 724143.500 | 1.3658 | +36.58% |
| 1T | `norm_silu/f64/w4096-r16/vjp_fused` | 66310.000 | 90547.000 | 1.3655 | +36.55% |
| 1T | `norm_silu/f32/w4096-r4096/vjp_fused` | 18272588.000 | 24618765.000 | 1.3473 | +34.73% |
| 1T | `norm_silu/f64/w512-r256/vjp_fused` | 138371.000 | 179331.500 | 1.2960 | +29.60% |
| 1T | `row_families/A/strided/layer_norm/vjp_input` | 954746.000 | 1233692.500 | 1.2922 | +29.22% |
| 1T | `norm_silu/f64/w4096-r4096/vjp_fused` | 25990271.000 | 33355586.500 | 1.2834 | +28.34% |
| 1T | `norm_silu/f32/w1024-r4096/vjp_fused` | 4403694.000 | 5587534.500 | 1.2688 | +26.88% |
| 1T | `norm_silu/f32/w2048-r4096/vjp_fused` | 9689663.500 | 12116529.000 | 1.2505 | +25.05% |
| 1T | `norm_silu/f64/w512-r4096/vjp_fused` | 3224771.500 | 4007991.500 | 1.2429 | +24.29% |
| 1T | `norm_silu/f64/w2048-r4096/vjp_fused` | 13728864.000 | 16633653.000 | 1.2116 | +21.16% |
| 1T | `norm_silu/f32/w2048-r1/vjp_two_pass` | 2150.000 | 2571.500 | 1.1960 | +19.60% |
| 1T | `norm_silu/f32/w4096-r1/vjp_two_pass` | 4361.000 | 5211.000 | 1.1949 | +19.49% |
| 1T | `norm_silu/f32/w1024-r16/vjp_two_pass` | 17512.500 | 20840.000 | 1.1900 | +19.00% |
| 1T | `norm_silu/f32/w4096-r16/vjp_two_pass` | 74579.000 | 88505.000 | 1.1867 | +18.67% |
| 1T | `norm_silu/f32/w4096-r256/vjp_two_pass` | 1210818.500 | 1434918.500 | 1.1851 | +18.51% |
| 1T | `norm_silu/f32/w512-r16/vjp_two_pass` | 9166.000 | 10852.500 | 1.1840 | +18.40% |
| 1T | `norm_silu/f32/w1024-r1/vjp_two_pass` | 1128.000 | 1333.500 | 1.1822 | +18.22% |
| 1T | `norm_silu/f64/w2048-r16/vjp_two_pass` | 45200.500 | 53263.000 | 1.1784 | +17.84% |
| 1T | `norm_silu/f32/w512-r1/vjp_two_pass` | 617.000 | 724.000 | 1.1734 | +17.34% |
| 1T | `norm_silu/f32/w512-r4096/vjp_two_pass` | 2551912.500 | 2993423.500 | 1.1730 | +17.30% |
| 1T | `norm_silu/f32/w2048-r256/vjp_two_pass` | 586409.500 | 687179.500 | 1.1718 | +17.18% |
| 1T | `norm_silu/f32/w2048-r16/vjp_two_pass` | 35447.000 | 41496.000 | 1.1706 | +17.06% |
| 1T | `norm_silu/f32/w512-r256/vjp_two_pass` | 153269.000 | 178983.500 | 1.1678 | +16.78% |
| 1T | `norm_silu/f64/w512-r16/vjp_two_pass` | 10263.500 | 11960.000 | 1.1653 | +16.53% |
| 1T | `norm_silu/f64/w1024-r1/vjp_two_pass` | 1267.500 | 1473.500 | 1.1625 | +16.25% |
| 1T | `norm_silu/f64/w512-r1/vjp_two_pass` | 671.500 | 779.000 | 1.1601 | +16.01% |
| 1T | `norm_silu/f64/w2048-r1/vjp_two_pass` | 2616.000 | 3028.000 | 1.1575 | +15.75% |
| 1T | `row_families/A/contig/layer_norm/vjp_input` | 1845355.000 | 2130576.000 | 1.1546 | +15.46% |
| 1T | `norm_silu/f64/w2048-r256/vjp_two_pass` | 757444.000 | 872480.000 | 1.1519 | +15.19% |
| 1T | `norm_silu/f64/w4096-r1/vjp_two_pass` | 5307.500 | 6111.000 | 1.1514 | +15.14% |
| 1T | `norm_silu/f64/w4096-r16/vjp_two_pass` | 96128.000 | 109991.500 | 1.1442 | +14.42% |
| 8T | `row_families/A/strided/layer_norm/vjp_input` | 557571.000 | 637519.000 | 1.1434 | +14.34% |
| 1T | `norm_silu/f32/w1024-r256/vjp_two_pass` | 316657.500 | 361767.000 | 1.1425 | +14.25% |
| 1T | `norm_silu/f64/w1024-r256/vjp_two_pass` | 352501.000 | 402445.000 | 1.1417 | +14.17% |
| 1T | `norm_silu/f64/w1024-r16/vjp_two_pass` | 21079.000 | 23935.500 | 1.1355 | +13.55% |
| 1T | `norm_silu/f64/w512-r4096/vjp_two_pass` | 3668107.000 | 4108243.000 | 1.1200 | +12.00% |
| 8T | `row_families/A/contig/layer_norm/vjp_input` | 335058.500 | 374816.500 | 1.1187 | +11.87% |
| 1T | `norm_silu/f32/w1024-r4096/vjp_two_pass` | 5620335.000 | 6225778.000 | 1.1077 | +10.77% |
| 1T | `norm_silu/f64/w512-r256/vjp_two_pass` | 199176.500 | 219224.000 | 1.1007 | +10.07% |
| 1T | `norm_silu/f64/w1024-r4096/vjp_fused` | 7259692.000 | 7880112.500 | 1.0855 | +8.55% |
| 1T | `norm_silu/f32/w4096-r4096/vjp_two_pass` | 27008455.500 | 28739689.000 | 1.0641 | +6.41% |
| 1T | `norm_silu/f32/w2048-r4096/vjp_two_pass` | 13056553.000 | 13743322.000 | 1.0526 | +5.26% |
