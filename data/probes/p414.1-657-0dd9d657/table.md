# Full table: p414.1-657-0dd9d657

All rows from `results/summary.tsv`, sorted by ratio (candidate/baseline, >1 slower) within each part and link. Times are medians in milliseconds (ns/1e6).

- Part (a): baseline = reference, candidate = new (AFTER `0dd9d6579f5a540de566cb5a2d15b96009dee746` only).
- Part (b): baseline = BEFORE `57da104e8bbe549342012520f620c89cdf3948c4`, candidate = AFTER `0dd9d6579f5a540de566cb5a2d15b96009dee746` (new reductions).
- Part (c): existing reduction, BEFORE vs AFTER.
- Flag `yes` = ratio > 1.03; `expected` = part (a) f32/c32 `abs_sum` / `squared_norm_into` over 1.03, exempt only for the cost of adding in f64; `no` = within 3 %.

## Part (a) linkA: new vs reference at AFTER

Cells: 52; over 1.03: 15 flagged + 5 expected; over 1.10: 15; faster (<1.00): 30.

| Cell | Path | Baseline (ms) | Candidate (ms) | Ratio | Delta | Flag | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---|---:|
| `norm/f64/4194304/axis0/row` | full_reduce | 4.731925 | 22.721884 | 4.8018 | +380.18% | yes | no | 9.328e-13 |
| `norm/f64/300x300/axis0/col` | outputs | 0.124167 | 0.461161 | 3.7140 | +271.40% | yes | yes | 1.244e-15 |
| `norm/c64/4194304/axis0/row` | full_reduce | 19.060486 | 41.965138 | 2.2017 | +120.17% | yes | no | 3.848e-14 |
| `norm/f64/2048x2048/axis0/row/alltiny` | sweep | 5.002808 | 8.416319 | 1.6823 | +68.23% | yes | yes | 5.105e-213 |
| `squared_norm_into/f64/16x9/axis0/col` | outputs | 0.000255 | 0.000383 | 1.5029 | +50.29% | yes | yes | 0.000e+00 |
| `norm/f64/16x9/axis0/col` | outputs | 0.000439 | 0.000641 | 1.4587 | +45.87% | yes | yes | 2.094e-16 |
| `norm/f64/2048x2048/axis0/row/onehuge` | sweep | 4.015310 | 5.728796 | 1.4267 | +42.67% | yes | yes | 0.000e+00 |
| `squared_norm_into/f32/100000/axis0/row` | full_reduce | 0.004298 | 0.005945 | 1.3833 | +38.33% | expected | no | 2.273e-06 |
| `norm/c32/16x4000/axis0/col` | outputs | 0.039528 | 0.054068 | 1.3678 | +36.78% | yes | yes | 5.874e-08 |
| `squared_norm_into/f64/16x12/axis0/col` | short_block | 0.000303 | 0.000398 | 1.3155 | +31.55% | yes | yes | 0.000e+00 |
| `squared_norm_into/f32/4194304/axis0/row` | full_reduce | 0.197212 | 0.255977 | 1.2980 | +29.80% | expected | no | 8.879e-05 |
| `norm/f64/16x9/axis0/row` | sweep | 0.000478 | 0.000600 | 1.2549 | +25.49% | yes | yes | 2.094e-16 |
| `norm/f64/16x12/axis0/col` | short_block | 0.000518 | 0.000643 | 1.2405 | +24.05% | yes | yes | 1.954e-16 |
| `norm/f64/16x12/axis0/row` | sweep | 0.000576 | 0.000663 | 1.1500 | +15.00% | yes | yes | 1.954e-16 |
| `squared_norm_into/c32/4194304/axis0/row` | full_reduce | 0.690575 | 0.763562 | 1.1057 | +10.57% | expected | no | 2.895e-05 |
| `abs_sum/f32/100000/axis0/row` | full_reduce | 0.005600 | 0.005988 | 1.0693 | +6.93% | expected | no | 3.283e-11 |
| `norm/f32/100000/axis0/row` | full_reduce | 0.005642 | 0.006030 | 1.0687 | +6.87% | yes | yes | 1.386e-08 |
| `norm/f32/4194304/axis0/row` | full_reduce | 0.246702 | 0.260551 | 1.0561 | +5.61% | yes | yes | 4.787e-08 |
| `squared_norm_into/f64/300x300/axis1/col` | sweep | 0.008563 | 0.008967 | 1.0471 | +4.71% | yes | yes | 0.000e+00 |
| `abs_sum/f32/4194304/axis0/row` | full_reduce | 0.240845 | 0.248543 | 1.0320 | +3.20% | expected | no | 7.662e-09 |
| `norm/c32/4194304/axis0/row` | full_reduce | 0.745611 | 0.764793 | 1.0257 | +2.57% | no | yes | 3.610e-08 |
| `abs_sum/f64/300x300/axis1/col` | sweep | 0.008617 | 0.008797 | 1.0210 | +2.10% | no | yes | 0.000e+00 |
| `norm/c32/16x4000/axis0/row` | sweep | 0.015614 | 0.015584 | 0.9981 | -0.19% | no | yes | 5.874e-08 |
| `abs_sum/f64/16x4000/axis0/row` | sweep | 0.006138 | 0.006042 | 0.9843 | -1.57% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x4000/axis0/row` | sweep | 0.006511 | 0.005791 | 0.8894 | -11.06% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x31/axis0/col` | outputs | 0.000567 | 0.000481 | 0.8492 | -15.08% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x33/axis0/col` | short_block | 0.000600 | 0.000464 | 0.7737 | -22.63% | no | yes | 0.000e+00 |
| `abs_sum/f64/2x2x16000/axis0/col` | outputs | 0.115259 | 0.083785 | 0.7269 | -27.31% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/300x300/axis1/row` | outputs | 0.014829 | 0.010102 | 0.6812 | -31.88% | no | yes | 8.544e-16 |
| `norm/f64/16x2x2000/axis0/col` | outputs | 0.104590 | 0.070798 | 0.6769 | -32.31% | no | yes | 3.119e-16 |
| `abs_sum/f64/300x300/axis1/row` | outputs | 0.015473 | 0.009809 | 0.6340 | -36.60% | no | yes | 9.491e-16 |
| `squared_norm_into/f64/2x2x16000/axis0/col` | outputs | 0.115363 | 0.070759 | 0.6134 | -38.66% | no | yes | 0.000e+00 |
| `norm/f64/16x2x2000/axis0/row` | outputs | 0.120586 | 0.072957 | 0.6050 | -39.50% | no | yes | 3.119e-16 |
| `abs_sum/f64/16x2x2000/axis0/row` | outputs | 0.076829 | 0.041957 | 0.5461 | -45.39% | no | yes | 0.000e+00 |
| `norm/f64/16x4000/axis0/col` | short_block | 0.102780 | 0.055854 | 0.5434 | -45.66% | no | yes | 3.119e-16 |
| `norm/f64/4000x16/axis1/row` | short_block | 0.102903 | 0.055522 | 0.5396 | -46.04% | no | yes | 2.013e-16 |
| `norm/f64/16x4000/axis0/row` | sweep | 0.066449 | 0.030183 | 0.4542 | -54.58% | no | yes | 3.119e-16 |
| `squared_norm_into/f64/16x2x2000/axis0/row` | outputs | 0.076577 | 0.034599 | 0.4518 | -54.82% | no | yes | 0.000e+00 |
| `norm/f64/2x2x16000/axis0/col` | outputs | 0.392148 | 0.174068 | 0.4439 | -55.61% | no | yes | 2.215e-16 |
| `squared_norm_into/c32/8x8000/axis0/col` | outputs | 0.082805 | 0.035183 | 0.4249 | -57.51% | no | no | 2.202e-07 |
| `squared_norm_into/f64/16x2x2000/axis0/col` | outputs | 0.059219 | 0.020687 | 0.3493 | -65.07% | no | yes | 0.000e+00 |
| `squared_norm_into/c32/16x4000/axis0/row` | sweep | 0.031185 | 0.010866 | 0.3484 | -65.16% | no | no | 3.143e-07 |
| `squared_norm_into/c32/16x4000/axis0/col` | outputs | 0.105232 | 0.034708 | 0.3298 | -67.02% | no | no | 3.143e-07 |
| `norm/f64/300x300/axis0/row` | sweep | 0.084849 | 0.025980 | 0.3062 | -69.38% | no | yes | 1.600e-15 |
| `abs_sum/f64/16x4000/axis0/col` | short_block | 0.045347 | 0.013144 | 0.2899 | -71.01% | no | yes | 0.000e+00 |
| `abs_sum/f64/4000x16/axis1/row` | short_block | 0.045293 | 0.013079 | 0.2888 | -71.12% | no | yes | 0.000e+00 |
| `squared_norm_into/c32/31x2064/axis0/col` | outputs | 0.140170 | 0.034664 | 0.2473 | -75.27% | no | no | 3.207e-07 |
| `abs_sum/c32/16x4000/axis0/col` | short_block | 0.367523 | 0.082768 | 0.2252 | -77.48% | no | no | 5.874e-08 |
| `squared_norm_into/f64/4000x16/axis1/row` | short_block | 0.057642 | 0.012830 | 0.2226 | -77.74% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x4000/axis0/col` | short_block | 0.057714 | 0.012815 | 0.2220 | -77.80% | no | yes | 0.000e+00 |
| `abs_sum/c32/4194304/axis0/row` | full_reduce | 20.950310 | 1.503782 | 0.0718 | -92.82% | no | no | 4.469e-09 |
| `abs_sum/c32/16x4000/axis0/row` | sweep | 0.366008 | 0.023343 | 0.0638 | -93.62% | no | no | 5.874e-08 |

## Part (a) linkB: new vs reference at AFTER

Cells: 4; over 1.03: 1 flagged + 0 expected; over 1.10: 1; faster (<1.00): 3.

| Cell | Path | Baseline (ms) | Candidate (ms) | Ratio | Delta | Flag | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---|---:|
| `norm/f64/2048x2048/axis0/row/alltiny` | sweep | 5.050985 | 7.713647 | 1.5272 | +52.72% | yes | yes | 5.105e-213 |
| `squared_norm_into/f64/16x4000/axis0/row` | sweep | 0.006532 | 0.005831 | 0.8926 | -10.74% | no | yes | 0.000e+00 |
| `norm/f64/16x4000/axis0/row` | sweep | 0.066926 | 0.030865 | 0.4612 | -53.88% | no | yes | 3.119e-16 |
| `norm/f64/300x300/axis0/row` | sweep | 0.085245 | 0.025574 | 0.3000 | -70.00% | no | yes | 1.600e-15 |

## Part (b) linkA: BEFORE 57da104e vs AFTER 0dd9d657 (new reductions)

Cells: 52; over 1.03: 7 flagged + 0 expected; over 1.10: 6; faster (<1.00): 33.

| Cell | Path | Baseline (ms) | Candidate (ms) | Ratio | Delta | Flag | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---|---:|
| `norm/c64/4194304/axis0/row` | full_reduce | 7.277346 | 41.953366 | 5.7649 | +476.49% | yes | yes | 3.032e-14 |
| `norm/f64/4194304/axis0/row` | full_reduce | 4.426397 | 21.689181 | 4.9000 | +390.00% | yes | yes | 9.328e-13 |
| `norm/f64/300x300/axis0/col` | outputs | 0.093906 | 0.426452 | 4.5413 | +354.13% | yes | yes | 1.244e-15 |
| `norm/f64/2048x2048/axis0/row/alltiny` | sweep | 4.809406 | 8.332378 | 1.7325 | +73.25% | yes | yes | 5.105e-213 |
| `norm/f64/2048x2048/axis0/row/onehuge` | sweep | 3.948754 | 5.676507 | 1.4375 | +43.75% | yes | yes | 0.000e+00 |
| `abs_sum/f64/2x2x16000/axis0/col` | outputs | 0.074501 | 0.083919 | 1.1264 | +12.64% | yes | yes | 0.000e+00 |
| `squared_norm_into/f64/2x2x16000/axis0/col` | outputs | 0.066876 | 0.070015 | 1.0469 | +4.69% | yes | yes | 0.000e+00 |
| `norm/c32/16x4000/axis0/col` | outputs | 0.036455 | 0.037380 | 1.0254 | +2.54% | no | yes | 5.874e-08 |
| `squared_norm_into/f32/4194304/axis0/row` | full_reduce | 0.255902 | 0.262356 | 1.0252 | +2.52% | no | yes | 4.540e-09 |
| `abs_sum/f32/4194304/axis0/row` | full_reduce | 0.251318 | 0.254798 | 1.0138 | +1.38% | no | yes | 7.662e-09 |
| `norm/f32/4194304/axis0/row` | full_reduce | 0.254057 | 0.256060 | 1.0079 | +0.79% | no | yes | 4.787e-08 |
| `squared_norm_into/f64/16x2x2000/axis0/row` | outputs | 0.034462 | 0.034693 | 1.0067 | +0.67% | no | yes | 0.000e+00 |
| `abs_sum/f64/16x2x2000/axis0/row` | outputs | 0.041710 | 0.041938 | 1.0055 | +0.55% | no | yes | 0.000e+00 |
| `abs_sum/c32/4194304/axis0/row` | full_reduce | 1.490757 | 1.494530 | 1.0025 | +0.25% | no | yes | 4.469e-09 |
| `abs_sum/f32/100000/axis0/row` | full_reduce | 0.005999 | 0.006008 | 1.0015 | +0.15% | no | yes | 3.283e-11 |
| `squared_norm_into/c32/16x4000/axis0/col` | outputs | 0.034649 | 0.034699 | 1.0014 | +0.14% | no | yes | 5.755e-08 |
| `norm/f32/100000/axis0/row` | full_reduce | 0.006041 | 0.006044 | 1.0005 | +0.05% | no | yes | 1.386e-08 |
| `squared_norm_into/c32/31x2064/axis0/col` | outputs | 0.034655 | 0.034661 | 1.0002 | +0.02% | no | yes | 4.723e-08 |
| `squared_norm_into/c32/8x8000/axis0/col` | outputs | 0.035143 | 0.035143 | 1.0000 | -0.00% | no | yes | 5.755e-08 |
| `abs_sum/c32/16x4000/axis0/row` | sweep | 0.023547 | 0.023518 | 0.9988 | -0.12% | no | yes | 5.874e-08 |
| `squared_norm_into/c32/4194304/axis0/row` | full_reduce | 0.753755 | 0.752629 | 0.9985 | -0.15% | no | yes | 1.446e-08 |
| `norm/c32/4194304/axis0/row` | full_reduce | 0.766131 | 0.764925 | 0.9984 | -0.16% | no | yes | 3.610e-08 |
| `squared_norm_into/f32/100000/axis0/row` | full_reduce | 0.005952 | 0.005941 | 0.9983 | -0.17% | no | yes | 4.687e-08 |
| `squared_norm_into/f64/300x300/axis1/row` | outputs | 0.010317 | 0.010230 | 0.9916 | -0.84% | no | yes | 8.544e-16 |
| `squared_norm_into/f64/16x31/axis0/col` | outputs | 0.000496 | 0.000486 | 0.9805 | -1.95% | no | yes | 0.000e+00 |
| `abs_sum/f64/300x300/axis1/col` | sweep | 0.009069 | 0.008891 | 0.9804 | -1.96% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/300x300/axis1/col` | sweep | 0.009267 | 0.009058 | 0.9774 | -2.26% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x12/axis0/col` | short_block | 0.000407 | 0.000397 | 0.9766 | -2.34% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x9/axis0/col` | outputs | 0.000397 | 0.000387 | 0.9751 | -2.49% | no | yes | 0.000e+00 |
| `norm/c32/16x4000/axis0/row` | sweep | 0.016190 | 0.015695 | 0.9694 | -3.06% | no | yes | 5.874e-08 |
| `squared_norm_into/c32/16x4000/axis0/row` | sweep | 0.011237 | 0.010852 | 0.9658 | -3.42% | no | yes | 5.755e-08 |
| `norm/f64/16x9/axis0/col` | outputs | 0.000666 | 0.000637 | 0.9565 | -4.35% | no | yes | 2.094e-16 |
| `norm/f64/16x12/axis0/row` | sweep | 0.000708 | 0.000674 | 0.9525 | -4.75% | no | yes | 1.954e-16 |
| `norm/f64/2x2x16000/axis0/col` | outputs | 0.185051 | 0.173223 | 0.9361 | -6.39% | no | yes | 2.215e-16 |
| `abs_sum/f64/300x300/axis1/row` | outputs | 0.010792 | 0.010054 | 0.9316 | -6.84% | no | yes | 9.491e-16 |
| `norm/f64/16x2x2000/axis0/col` | outputs | 0.076127 | 0.070741 | 0.9293 | -7.07% | no | yes | 3.119e-16 |
| `squared_norm_into/f64/16x33/axis0/col` | short_block | 0.000495 | 0.000460 | 0.9288 | -7.12% | no | yes | 0.000e+00 |
| `abs_sum/f64/16x4000/axis0/row` | sweep | 0.006557 | 0.006016 | 0.9176 | -8.24% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x4000/axis0/row` | sweep | 0.006396 | 0.005848 | 0.9143 | -8.57% | no | yes | 0.000e+00 |
| `norm/f64/16x12/axis0/col` | short_block | 0.000728 | 0.000627 | 0.8605 | -13.95% | no | yes | 1.954e-16 |
| `norm/f64/16x9/axis0/row` | sweep | 0.000678 | 0.000580 | 0.8562 | -14.38% | no | yes | 2.094e-16 |
| `norm/f64/16x2x2000/axis0/row` | outputs | 0.094840 | 0.072715 | 0.7667 | -23.33% | no | yes | 3.119e-16 |
| `norm/f64/4000x16/axis1/row` | short_block | 0.076276 | 0.056188 | 0.7366 | -26.34% | no | yes | 2.013e-16 |
| `norm/f64/16x4000/axis0/col` | short_block | 0.075830 | 0.055549 | 0.7325 | -26.75% | no | yes | 3.119e-16 |
| `abs_sum/f64/16x4000/axis0/col` | short_block | 0.017978 | 0.013077 | 0.7274 | -27.26% | no | yes | 0.000e+00 |
| `abs_sum/f64/4000x16/axis1/row` | short_block | 0.018168 | 0.013103 | 0.7213 | -27.87% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x4000/axis0/col` | short_block | 0.019240 | 0.012836 | 0.6672 | -33.28% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/4000x16/axis1/row` | short_block | 0.019237 | 0.012812 | 0.6660 | -33.40% | no | yes | 0.000e+00 |
| `squared_norm_into/f64/16x2x2000/axis0/col` | outputs | 0.039542 | 0.020727 | 0.5242 | -47.58% | no | yes | 0.000e+00 |
| `abs_sum/c32/16x4000/axis0/col` | short_block | 0.162475 | 0.082624 | 0.5085 | -49.15% | no | yes | 5.874e-08 |
| `norm/f64/16x4000/axis0/row` | sweep | 0.068328 | 0.030304 | 0.4435 | -55.65% | no | yes | 3.119e-16 |
| `norm/f64/300x300/axis0/row` | sweep | 0.079748 | 0.025548 | 0.3204 | -67.96% | no | yes | 1.600e-15 |

## Part (b) linkB: BEFORE 57da104e vs AFTER 0dd9d657 (new reductions)

Cells: 4; over 1.03: 1 flagged + 0 expected; over 1.10: 1; faster (<1.00): 3.

| Cell | Path | Baseline (ms) | Candidate (ms) | Ratio | Delta | Flag | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---|---:|
| `norm/f64/2048x2048/axis0/row/alltiny` | sweep | 4.808075 | 7.707876 | 1.6031 | +60.31% | yes | yes | 5.105e-213 |
| `squared_norm_into/f64/16x4000/axis0/row` | sweep | 0.006469 | 0.005989 | 0.9258 | -7.42% | no | yes | 0.000e+00 |
| `norm/f64/16x4000/axis0/row` | sweep | 0.069135 | 0.030392 | 0.4396 | -56.04% | no | yes | 3.119e-16 |
| `norm/f64/300x300/axis0/row` | sweep | 0.080262 | 0.025868 | 0.3223 | -67.77% | no | yes | 1.600e-15 |

## Part (c) linkA: existing reduction BEFORE vs AFTER

Cells: 1; over 1.03: 0 flagged + 0 expected; over 1.10: 0; faster (<1.00): 1.

| Cell | Path | Baseline (ms) | Candidate (ms) | Ratio | Delta | Flag | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---|---:|
| `existing_dot/c64/4194304/axis0/row` | - | 3.963396 | 3.884367 | 0.9801 | -1.99% | no | yes | 0.000e+00 |
