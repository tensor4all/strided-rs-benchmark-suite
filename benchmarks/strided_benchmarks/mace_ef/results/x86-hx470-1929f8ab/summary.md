Anchor: 521.1 ms before, 516.9 ms after, drift 0.8 %, valid.

† The single worker had less than 0.95 CPU: another job disturbed the stage; do not use the row.

Full energy and force call, llmlip alone

| atoms | dtype | radial | threads | case | median ms | p95 ms | allocations | peak live MiB | effective workers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | f32 | direct | 1 | prepare: model load | 123.387 | — | — | — | — |
| 128 | f32 | direct | 1 | topology: neighbor list | 2.606 | 2.699 | 10350 | 2.9 | 1.00 |
| 128 | f32 | direct | 1 | prepare: prediction input | 235.375 | 237.552 | 12466 | 154.1 | 1.00 |
| 128 | f32 | direct | 1 | ef: unchanged coordinates | 520.802 | 523.301 | 11428 | 108.6 | 1.00 |
| 128 | f32 | direct | 1 | ef: unchanged, prepared input | 424.097 | 425.736 | 89 | 58.3 | 1.00 |
| 128 | f32 | direct | 1 | ef: moved sequence | 520.952 | 523.686 | 11428 | 108.6 | 1.00 |
| 128 | f32 | direct | 1 | ef: reordered atoms | 521.771 | 524.292 | 11422 | 108.6 | 1.00 |
| 128 | f32 | direct | 1 | ef: changed graph | 516.670 | 518.806 | 11427 | 108.4 | 1.00 |
| 128 | f32 | direct | 4 | prepare: model load | 121.478 | — | — | — | — |
| 128 | f32 | direct | 4 | topology: neighbor list | 2.535 | 2.604 | 10350 | 2.9 | 1.00 |
| 128 | f32 | direct | 4 | prepare: prediction input | 231.672 | 233.490 | 12479 | 154.1 | 1.07 |
| 128 | f32 | direct | 4 | ef: unchanged coordinates | 341.068 | 367.007 | 29293 | 68.3 | 1.52 |
| 128 | f32 | direct | 4 | ef: unchanged, prepared input | 272.415 | 275.851 | 279 | 18.0 | 1.60 |
| 128 | f32 | direct | 4 | ef: moved sequence | 360.022 | 362.885 | 29294 | 68.3 | 1.47 |
| 128 | f32 | direct | 4 | ef: reordered atoms | 338.225 | 341.387 | 29287 | 68.3 | 1.56 |
| 128 | f32 | direct | 4 | ef: changed graph | 339.681 | 359.008 | 29293 | 68.2 | 1.53 |
| 1024 | f32 | direct | 1 | prepare: model load | 127.621 | — | — | — | — |
| 1024 | f32 | direct | 1 | topology: neighbor list | 33.827 | 36.115 | 82512 | 23.1 | 1.00 |
| 1024 | f32 | direct | 1 | prepare: prediction input | 38.893 | 38.975 | 83549 | 23.1 | 1.00 |
| 1024 | f32 | direct | 1 | ef: unchanged coordinates | 4212.969 | 4242.027 | 83611 | 868.7 | 1.00 |
| 1024 | f32 | direct | 1 | ef: unchanged, prepared input | 4186.683 | 4205.264 | 1091 | 862.1 | 1.00 |
| 1024 | f32 | direct | 1 | ef: moved sequence | 4224.700 | 4239.418 | 83610 | 868.7 | 1.00 |
| 1024 | f32 | direct | 1 | ef: reordered atoms | 4226.894 | 4233.188 | 83607 | 868.7 | 1.00 |
| 1024 | f32 | direct | 1 | ef: changed graph | 4219.557 † | 7282.309 | 83607 | 868.6 | 0.92 |
| 1024 | f32 | direct | 4 | prepare: model load | 122.220 | — | — | — | — |
| 1024 | f32 | direct | 4 | topology: neighbor list | 33.951 | 34.841 | 82512 | 23.1 | 1.00 |
| 1024 | f32 | direct | 4 | prepare: prediction input | 34.269 | 34.444 | 83562 | 23.1 | 1.07 |
| 1024 | f32 | direct | 4 | ef: unchanged coordinates | 2694.345 | 2829.846 | 225220 | 546.2 | 1.55 |
| 1024 | f32 | direct | 4 | ef: unchanged, prepared input | 2732.705 | 2830.339 | 142700 | 539.6 | 1.51 |
| 1024 | f32 | direct | 4 | ef: moved sequence | 2844.078 | 2984.375 | 225219 | 546.2 | 1.48 |
| 1024 | f32 | direct | 4 | ef: reordered atoms | 2770.911 | 2852.273 | 225217 | 546.2 | 1.52 |
| 1024 | f32 | direct | 4 | ef: changed graph | 2730.776 | 2872.388 | 225223 | 546.1 | 1.53 |
| 128 | f64 | direct | 1 | prepare: model load | 119.619 | — | — | — | — |
| 128 | f64 | direct | 1 | topology: neighbor list | 2.539 | 2.552 | 10350 | 2.9 | 1.00 |
| 128 | f64 | direct | 1 | prepare: prediction input | 236.561 | 237.522 | 12466 | 154.1 | 1.00 |
| 128 | f64 | direct | 1 | ef: unchanged coordinates | 779.874 | 782.837 | 11683 | 192.7 | 1.00 |
| 128 | f64 | direct | 1 | ef: unchanged, prepared input | 616.823 | 620.136 | 340 | 94.1 | 1.00 |
| 128 | f64 | direct | 1 | ef: moved sequence | 783.117 | 785.872 | 11682 | 192.7 | 1.00 |
| 128 | f64 | direct | 1 | ef: reordered atoms | 781.825 | 786.195 | 11677 | 192.7 | 1.00 |
| 128 | f64 | direct | 1 | ef: changed graph | 781.452 | 784.368 | 11682 | 192.4 | 1.00 |
| 128 | f64 | direct | 4 | prepare: model load | 121.091 | — | — | — | — |
| 128 | f64 | direct | 4 | topology: neighbor list | 2.407 | 2.433 | 10350 | 2.9 | 1.00 |
| 128 | f64 | direct | 4 | prepare: prediction input | 230.080 | 231.864 | 12479 | 154.1 | 1.09 |
| 128 | f64 | direct | 4 | ef: unchanged coordinates | 394.958 | 397.324 | 12651 | 135.2 | 1.62 |
| 128 | f64 | direct | 4 | ef: unchanged, prepared input | 238.642 | 239.666 | 836 | 36.6 | 1.94 |
| 128 | f64 | direct | 4 | ef: moved sequence | 397.068 | 401.140 | 12513 | 135.2 | 1.61 |
| 128 | f64 | direct | 4 | ef: reordered atoms | 398.002 | 403.591 | 12549 | 135.2 | 1.61 |
| 128 | f64 | direct | 4 | ef: changed graph | 396.467 | 414.283 | 12514 | 135.0 | 1.60 |

- 128 f32 1T ef: unchanged, prepared input: {"energy_difference_eV": 0.0}
- 128 f32 1T ef: moved sequence: {"frames_with_the_base_graph": 8, "matched_rebuild_schedule": false, "rebuilds": "every frame", "total_ms": 6249.689497000001}
- 128 f32 1T ef: reordered atoms: {"energy_difference_eV": 4.524722953647142e-06, "max_force_difference_eV_A": 8.091289695477677e-07, "same_graph_ids": false}
- 128 f32 1T ef: changed graph: {"graph_changed": true, "new_edges": 5878}
- 128 f32 4T ef: unchanged, prepared input: {"energy_difference_eV": 0.0}
- 128 f32 4T ef: moved sequence: {"frames_with_the_base_graph": 8, "matched_rebuild_schedule": false, "rebuilds": "every frame", "total_ms": 4285.97229}
- 128 f32 4T ef: reordered atoms: {"energy_difference_eV": 4.524722953647142e-06, "max_force_difference_eV_A": 8.140348408125497e-07, "same_graph_ids": false}
- 128 f32 4T ef: changed graph: {"graph_changed": true, "new_edges": 5878}
- 1024 f32 1T ef: unchanged, prepared input: {"energy_difference_eV": 0.0}
- 1024 f32 1T ef: moved sequence: {"frames_with_the_base_graph": 9, "matched_rebuild_schedule": false, "rebuilds": "every frame", "total_ms": 50680.238435}
- 1024 f32 1T ef: reordered atoms: {"energy_difference_eV": 1.2082101420674007e-05, "max_force_difference_eV_A": 1.0630844137216044e-06, "same_graph_ids": false}
- 1024 f32 1T ef: changed graph: {"graph_changed": true, "new_edges": 47096}
- 1024 f32 4T ef: unchanged, prepared input: {"energy_difference_eV": 0.0}
- 1024 f32 4T ef: moved sequence: {"frames_with_the_base_graph": 9, "matched_rebuild_schedule": false, "rebuilds": "every frame", "total_ms": 33844.435172}
- 1024 f32 4T ef: reordered atoms: {"energy_difference_eV": 1.0480859600647818e-05, "max_force_difference_eV_A": 9.88472354274128e-07, "same_graph_ids": false}
- 1024 f32 4T ef: changed graph: {"graph_changed": true, "new_edges": 47096}
- 128 f64 1T ef: unchanged, prepared input: {"energy_difference_eV": 0.0}
- 128 f64 1T ef: moved sequence: {"frames_with_the_base_graph": 8, "matched_rebuild_schedule": false, "rebuilds": "every frame", "total_ms": 9392.535469}
- 128 f64 1T ef: reordered atoms: {"energy_difference_eV": 0.0, "max_force_difference_eV_A": 1.27675647831893e-15, "same_graph_ids": false}
- 128 f64 1T ef: changed graph: {"graph_changed": true, "new_edges": 5878}
- 128 f64 4T ef: unchanged, prepared input: {"energy_difference_eV": 0.0}
- 128 f64 4T ef: moved sequence: {"frames_with_the_base_graph": 8, "matched_rebuild_schedule": false, "rebuilds": "every frame", "total_ms": 4764.364398}
- 128 f64 4T ef: reordered atoms: {"energy_difference_eV": 1.1368683772161603e-13, "max_force_difference_eV_A": 1.4988010832439613e-15, "same_graph_ids": false}
- 128 f64 4T ef: changed graph: {"graph_changed": true, "new_edges": 5878}
- 128 f32 hermite 1T: unavailable, requested MP0b radial mode Hermite is unavailable for this model, precision or graph

Second interaction

| case | side | threads | stage | median ms | p95 ms | allocations | peak live MiB | effective workers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| silicon128-0-f32-1T | llmlip | 1 | pack: expand w | 2.399 | 2.544 | 1 | 28.8 | 1.00 |
| silicon128-0-f32-1T | llmlip | 1 | kernel: forward | 32.267 | 32.514 | 1 | 2.5 | 1.00 |
| silicon128-0-f32-1T | llmlip | 1 | kernel: reverse, production branch | 42.270 | 42.718 | 3 | 29.4 | 1.00 |
| silicon128-0-f32-1T | llmlip | 1 | kernel: reverse, split | 42.630 | 42.920 | 3 | 29.4 | 1.00 |
| silicon128-0-f32-1T | llmlip | 1 | dot: bar_w . dw/dr | 5.227 | 5.291 | 1 | 0.0 | 1.00 |
| silicon128-0-f32-1T | llmlip | 1 | layer: forward | 34.838 | 35.232 | 2 | 31.2 | 1.00 |
| silicon128-0-f32-1T | llmlip | 1 | layer: reverse, split + dot | 47.667 | 48.084 | 4 | 29.4 | 1.00 |
| silicon128-0-f32-1T | llmlip | 1 | inner: forward | 0.377 | 0.390 | 1 | 1.2 | 0.99 |
| silicon128-0-f32-1T | llmlip | 1 | inner: reverse with bar_w | 0.453 | 0.460 | 3 | 0.4 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | prepare: plan | 0.000 | 0.001 | 23 | 0.0 | 1.52 |
| silicon128-0-f32-1T | scalar | 1 | topology: both orders | 0.039 | 0.039 | 4 | 0.1 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | pack: x and bar_m | 0.348 | 0.351 | 2 | 2.8 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | kernel: forward | 11.187 | 11.210 | 4 | 2.5 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | kernel: reverse, fused | 61.868 | 63.249 | 6 | 0.6 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | layer: forward | 11.994 | 12.102 | 6 | 5.2 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | layer: reverse, fused | 61.392 | 62.090 | 9 | 3.6 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | layer: reverse, split + dot | 61.428 | 62.135 | 10 | 32.4 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | inner: forward | 0.124 | 0.127 | 4 | 1.3 | 1.00 |
| silicon128-0-f32-1T | scalar | 1 | inner: reverse with bar_w | 0.592 | 0.605 | 5 | 0.4 | 1.00 |
| silicon128-0-f32-4T | llmlip | 4 | pack: expand w | 1.889 | 1.941 | 1 | 28.8 | 3.24 |
| silicon128-0-f32-4T | llmlip | 4 | kernel: forward | 8.280 | 8.636 | 4 | 2.5 | 3.93 |
| silicon128-0-f32-4T | llmlip | 4 | kernel: reverse, production branch | 31.935 | 32.148 | 132 | 5.6 | 3.98 |
| silicon128-0-f32-4T | llmlip | 4 | kernel: reverse, split | 10.965 | 11.454 | 100 | 29.6 | 3.83 |
| silicon128-0-f32-4T | llmlip | 4 | dot: bar_w . dw/dr | 1.394 | 1.425 | 1 | 0.0 | 3.96 |
| silicon128-0-f32-4T | llmlip | 4 | layer: forward | 10.166 | 10.495 | 6 | 31.3 | 3.81 |
| silicon128-0-f32-4T | llmlip | 4 | layer: reverse, split + dot | 13.051 | 14.209 | 101 | 29.6 | 3.70 |
| silicon128-0-f64-1T | llmlip | 1 | pack: expand w | 16.543 | 16.636 | 1 | 57.5 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | kernel: forward | 76.286 | 76.484 | 29 | 5.1 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | kernel: reverse, production branch | 183.161 | 184.661 | 32 | 58.8 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | kernel: reverse, split | 182.680 | 183.773 | 32 | 58.8 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | dot: bar_w . dw/dr | 5.843 | 5.934 | 1 | 0.0 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | layer: forward | 96.905 | 98.439 | 30 | 62.6 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | layer: reverse, split + dot | 189.662 | 190.789 | 33 | 58.8 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | inner: forward | 0.902 | 0.925 | 29 | 2.6 | 1.00 |
| silicon128-0-f64-1T | llmlip | 1 | inner: reverse with bar_w | 1.832 | 1.864 | 32 | 1.0 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | prepare: plan | 0.000 | 0.001 | 23 | 0.0 | 1.40 |
| silicon128-0-f64-1T | scalar | 1 | topology: both orders | 0.038 | 0.039 | 4 | 0.1 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | pack: x and bar_m | 0.713 | 0.760 | 2 | 5.5 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | kernel: forward | 23.443 | 23.493 | 4 | 5.0 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | kernel: reverse, fused | 70.104 | 74.527 | 6 | 1.3 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | layer: forward | 23.393 | 24.026 | 6 | 10.5 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | layer: reverse, fused | 73.645 | 75.406 | 9 | 7.3 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | layer: reverse, split + dot | 90.597 | 95.390 | 10 | 64.7 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | inner: forward | 0.230 | 0.237 | 4 | 2.5 | 1.00 |
| silicon128-0-f64-1T | scalar | 1 | inner: reverse with bar_w | 0.676 | 0.725 | 5 | 0.9 | 1.00 |
| silicon128-0-f64-4T | llmlip | 4 | pack: expand w | 9.279 | 9.534 | 1 | 57.5 | 1.70 |
| silicon128-0-f64-4T | llmlip | 4 | kernel: forward | 18.882 | 19.393 | 159 | 5.1 | 1.98 |
| silicon128-0-f64-4T | llmlip | 4 | kernel: reverse, production branch | 74.395 | 75.162 | 242 | 11.3 | 2.00 |
| silicon128-0-f64-4T | llmlip | 4 | kernel: reverse, split | 30.343 | 31.861 | 224 | 59.2 | 2.68 |
| silicon128-0-f64-4T | llmlip | 4 | dot: bar_w . dw/dr | 2.601 | 2.653 | 1 | 0.0 | 2.99 |
| silicon128-0-f64-4T | llmlip | 4 | layer: forward | 22.677 | 22.837 | 161 | 62.6 | 2.65 |
| silicon128-0-f64-4T | llmlip | 4 | layer: reverse, split + dot | 33.942 | 35.845 | 225 | 59.2 | 2.69 |
| silicon1024-0-f32-1T | llmlip | 1 | pack: expand w | 64.794 | 65.690 | 1 | 230.0 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | kernel: forward | 259.191 | 260.238 | 1 | 20.0 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | kernel: reverse, production branch | 402.211 | 404.437 | 3 | 234.9 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | kernel: reverse, split | 404.749 | 405.801 | 3 | 234.9 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | dot: bar_w . dw/dr | 41.662 | 41.743 | 1 | 0.2 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | layer: forward | 336.588 | 338.717 | 2 | 250.0 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | layer: reverse, split + dot | 447.595 | 449.822 | 4 | 235.1 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | inner: forward | 0.374 | 0.382 | 1 | 1.2 | 1.00 |
| silicon1024-0-f32-1T | llmlip | 1 | inner: reverse with bar_w | 0.456 | 0.460 | 3 | 0.4 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | prepare: plan | 0.000 | 0.001 | 23 | 0.0 | 1.45 |
| silicon1024-0-f32-1T | scalar | 1 | topology: both orders | 0.397 | 0.404 | 4 | 0.5 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | pack: x and bar_m | 4.809 | 4.867 | 2 | 22.0 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | kernel: forward | 92.219 | 93.779 | 4 | 20.0 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | kernel: reverse, fused | 510.550 | 512.141 | 6 | 5.1 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | layer: forward | 106.937 | 109.455 | 6 | 42.0 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | layer: reverse, fused | 512.963 | 515.123 | 9 | 29.1 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | layer: reverse, split + dot | 587.905 | 594.781 | 10 | 258.9 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | inner: forward | 0.123 | 0.127 | 4 | 1.3 | 1.00 |
| silicon1024-0-f32-1T | scalar | 1 | inner: reverse with bar_w | 0.590 | 0.597 | 5 | 0.4 | 1.00 |
| silicon1024-0-f32-4T | llmlip | 4 | pack: expand w | 24.778 | 25.903 | 1 | 230.0 | 2.29 |
| silicon1024-0-f32-4T | llmlip | 4 | kernel: forward | 90.094 | 94.733 | 4 | 20.4 | 2.93 |
| silicon1024-0-f32-4T | llmlip | 4 | kernel: reverse, production branch | 258.760 | 322.262 | 228 | 45.0 | 3.82 |
| silicon1024-0-f32-4T | llmlip | 4 | kernel: reverse, split | 116.216 | 117.494 | 196 | 236.9 | 3.57 |
| silicon1024-0-f32-4T | llmlip | 4 | dot: bar_w . dw/dr | 11.417 | 11.662 | 1 | 0.2 | 3.96 |
| silicon1024-0-f32-4T | llmlip | 4 | layer: forward | 101.182 | 102.579 | 6 | 250.4 | 3.57 |
| silicon1024-0-f32-4T | llmlip | 4 | layer: reverse, split + dot | 122.509 | 128.625 | 197 | 236.9 | 3.68 |
| silicon1024-0-f64-1T | llmlip | 1 | pack: expand w | 123.587 | 124.914 | 1 | 460.0 | 1.00 |
| silicon1024-0-f64-1T | llmlip | 1 | kernel: forward | 621.143 | 622.753 | 29 | 40.1 | 1.00 |
| silicon1024-0-f64-1T | llmlip | 1 | kernel: reverse, production branch | 1465.540 | 1468.061 | 32 | 469.8 | 1.00 |
| silicon1024-0-f64-1T | llmlip | 1 | kernel: reverse, split | 3773.291 † | 5233.734 | 32 | 469.8 | 0.41 |
| silicon1024-0-f64-1T | llmlip | 1 | dot: bar_w . dw/dr | 228.775 † | 267.412 | 1 | 0.4 | 0.22 |
| silicon1024-0-f64-1T | llmlip | 1 | layer: forward | 775.473 | 779.017 | 30 | 500.1 | 1.00 |
| silicon1024-0-f64-1T | llmlip | 1 | layer: reverse, split + dot | 1496.310 | 1501.912 | 33 | 470.1 | 1.00 |
| silicon1024-0-f64-1T | llmlip | 1 | inner: forward | 0.898 | 0.914 | 29 | 2.6 | 1.00 |
| silicon1024-0-f64-1T | llmlip | 1 | inner: reverse with bar_w | 1.822 | 1.835 | 32 | 1.0 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | prepare: plan | 0.000 | 0.001 | 23 | 0.0 | 1.27 |
| silicon1024-0-f64-1T | scalar | 1 | topology: both orders | 0.398 | 0.402 | 4 | 0.5 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | pack: x and bar_m | 12.670 | 12.919 | 2 | 44.0 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | kernel: forward | 190.600 | 191.995 | 4 | 40.0 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | kernel: reverse, fused | 572.786 | 577.788 | 6 | 10.1 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | layer: forward | 208.842 | 211.616 | 6 | 84.0 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | layer: reverse, fused | 592.506 | 598.575 | 9 | 58.1 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | layer: reverse, split + dot | 723.153 | 727.598 | 10 | 517.8 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | inner: forward | 0.227 | 0.230 | 4 | 2.5 | 1.00 |
| silicon1024-0-f64-1T | scalar | 1 | inner: reverse with bar_w | 0.647 | 0.650 | 5 | 0.9 | 1.00 |
| silicon1024-0-f64-4T | llmlip | 4 | pack: expand w | 36.261 | 36.456 | 1 | 460.0 | 2.89 |
| silicon1024-0-f64-4T | llmlip | 4 | kernel: forward | 79.888 | 81.457 | 1055 | 40.5 | 3.91 |
| silicon1024-0-f64-4T | llmlip | 4 | kernel: reverse, production branch | 298.957 | 301.472 | 1234 | 90.3 | 3.98 |
| silicon1024-0-f64-4T | llmlip | 4 | kernel: reverse, split | 179.233 | 180.695 | 1216 | 473.8 | 3.60 |
| silicon1024-0-f64-4T | llmlip | 4 | dot: bar_w . dw/dr | 19.381 | 19.917 | 1 | 0.4 | 3.97 |
| silicon1024-0-f64-4T | llmlip | 4 | layer: forward | 135.824 | 138.501 | 1057 | 500.5 | 3.51 |
| silicon1024-0-f64-4T | llmlip | 4 | layer: reverse, split + dot | 193.295 | 199.711 | 1217 | 473.8 | 3.68 |

Paired processes, silicon128-0-f32-1T: direct scalar replay / llmlip

| stage | pairs | median ratio | 95 % interval | p95 ratio | total ratio |
| --- | --- | --- | --- | --- | --- |
| inner: forward | 12 | 0.329 | [0.328, 0.331] | 0.332 | — |
| inner: reverse with bar_w | 12 | 1.298 | [1.295, 1.302] | 1.301 | — |
| layer: forward | 12 | 0.337 | [0.336, 0.338] | 0.337 | 0.336 |
| layer: reverse, split + dot | 12 | 1.290 | [1.284, 1.294] | 1.298 | 1.291 |

Paired processes, 128 atoms f32 1T: llmlip / llmlip, the noise of a full EF comparison

| stage | pairs | median ratio | 95 % interval | p95 ratio | total ratio |
| --- | --- | --- | --- | --- | --- |
| ef: full call | 12 | 1.004 | [0.999, 1.005] | 1.003 | 1.001 |

Paired processes, 128 atoms f32 4T: llmlip / llmlip, the noise of a full EF comparison

| stage | pairs | median ratio | 95 % interval | p95 ratio | total ratio |
| --- | --- | --- | --- | --- | --- |
| ef: full call | 12 | 1.000 | [0.997, 1.002] | 1.002 | 1.000 |

