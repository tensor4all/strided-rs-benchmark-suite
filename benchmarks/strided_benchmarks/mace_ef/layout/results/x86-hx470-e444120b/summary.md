Drift of the reference cell (silicon128, f32, 1 worker, `model`) after the 1-worker cells: -5.0 % (within the 10 % gate).
Drift of the reference cell (silicon128, f32, 1 worker, `model`) at the end: -4.1 % (within the 10 % gate).
Repeated because of other processes: 16; given up: 0.

## Topology: what a changed graph costs

Builds are the same for all sides and 1 and 4 workers: True. Growth: side `tile+x`, 1 worker.

| frame | N | E | radial rows | run indexes built | radial keys built | SegPolyPlan compiles | projection plans built | workspace growths / bytes | record allocations / bytes, pass 1 | pass 2 | pass 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 9 | 109 | 78 | 2 | 1 | 2 | 1 | 6 / 1717248 | 27 / 11156 | 0 / 0 | 0 / 0 |
| A reordered | 9 | 109 | 78 | 2 | 1 | 0 | 0 | 0 / 0 | 28 / 12028 | 0 / 0 | 0 / 0 |
| same order, moved | 9 | 109 | 78 | 0 | 1 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| one edge added | 9 | 110 | 78 | 2 | 1 | 0 | 0 | 1 / 5120 | 7 / 8728 | 7 / 9592 | 0 / 0 |
| one edge deleted | 9 | 109 | 78 | 2 | 1 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| no edges | 9 | 0 | 0 | 2 | 1 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| A again | 9 | 109 | 78 | 2 | 1 | 0 | 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| more atoms | 14 | 232 | 188 | 2 | 1 | 0 | 1 | 4 / 747520 | 12 / 24208 | 8 / 16016 | 0 / 0 |

| ms, 1 worker | silicon128 | silicon1024 | mixed (115 atoms) | allocations |
| --- | --- | --- | --- | --- |
| record: unchanged | 0.0217 | 0.2052 | 0.0119 | 0 |
| record: moved | 0.0417 | 0.6030 | 0.0223 | 0 |
| record: reordered | 0.0694 | 0.9761 | 0.0374 | 0 |
| record: new | 0.0683 | 0.6869 | 0.0395 | 48 |
| two new run indexes alone | 0.0137 | 0.1024 | 0.0079 | 5 |

## Message conversions alone

| ms, f32 | silicon128 1T | silicon1024 1T | mixed (115 atoms) 1T | silicon128 4T | silicon1024 4T | mixed (115 atoms) 4T |
| --- | --- | --- | --- | --- | --- | --- |
| pack: Major | 0.153 | 1.689 | 0.129 | 0.039 | 0.900 | 0.036 |
| unpack: Major | 0.417 | 3.303 | 0.370 | 0.106 | 0.882 | 0.096 |
| pack: Order | 0.155 | 2.041 | 0.133 | 0.040 | 0.932 | 0.036 |
| unpack: Order | 0.480 | 4.633 | 0.379 | 0.107 | 1.333 | 0.096 |
| pack: Split | 0.153 | 2.126 | 0.137 | 0.040 | 0.950 | 0.036 |
| unpack: Split | 0.474 | 4.924 | 0.392 | 0.106 | 1.400 | 0.096 |
| copy | 0.053 | 1.064 | 0.057 | 0.064 | 0.993 | 0.056 |

Bytes written by each: silicon128 2.5 MiB, silicon1024 20.0 MiB, mixed (115 atoms) 2.2 MiB.

## The joined layer, every side

One process per row; ms. `converted` is what one forward and one reverse projection copy.

silicon128, f32, 1 worker(s):

| side | total | forward | conv | linear | reverse | linear | conv | effective workers | converted MiB | workspace MiB | allocations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `model` | 50.669 | 14.266 | 11.666 | 2.454 | 36.188 | 2.488 | 33.452 | 1.00 | 12.0 | 34.9 | 0 |
| `materialize` | 49.622 | 14.237 | 12.047 | 2.048 | 35.788 | 2.066 | 33.814 | 1.00 | 7.0 | 35.0 | 0 |
| `view` | 49.786 | 14.244 | 11.974 | 2.396 | 35.887 | 2.079 | 33.913 | 1.00 | 0.0 | 33.1 | 12 |
| `tile` | 50.637 | 14.118 | 12.181 | 2.037 | 36.503 | 2.267 | 33.950 | 1.00 | 7.0 | 32.4 | 0 |
| `order-tile` | 51.623 | 14.325 | 12.044 | 2.051 | 37.595 | 2.400 | 34.594 | 1.00 | 7.0 | 32.4 | 0 |
| `split-grouped` | 57.822 | 13.781 | 11.903 | 1.853 | 43.631 | 1.883 | 41.486 | 1.00 | 2.0 | 32.5 | 0 |
| `split-tile` | 59.599 | 14.295 | 12.455 | 1.875 | 45.219 | 1.873 | 43.729 | 1.00 | 2.0 | 32.4 | 0 |
| `tile+x` | 40.823 | 9.536 | 7.511 | 2.000 | 31.514 | 2.255 | 29.313 | 1.00 | 7.0 | 32.7 | 0 |
| `split-tile+x` | 43.905 | 10.264 | 8.369 | 1.868 | 33.920 | 1.806 | 32.524 | 1.00 | 2.0 | 32.7 | 0 |
| `tile+x+slope` | 135.022 | 9.484 | 7.628 | 2.002 | 125.047 | 2.261 | 122.525 | 1.00 | 7.0 | 3.9 | 0 |
| `tile+x+slope@patched` | 41.172 | 9.441 | 7.250 | 1.994 | 31.619 | 2.209 | 29.258 | 1.00 | 7.0 | 3.9 | 0 |

mixed (115 atoms), f32, 1 worker(s):

| side | total | forward | conv | linear | reverse | linear | conv | effective workers | converted MiB | workspace MiB | allocations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `model` | 28.048 | 8.670 | 6.305 | 2.197 | 19.677 | 2.230 | 17.325 | 1.00 | 10.8 | 21.5 | 0 |
| `materialize` | 28.229 | 8.470 | 6.489 | 1.844 | 20.100 | 1.757 | 18.239 | 1.00 | 6.3 | 21.5 | 0 |
| `view` | 27.633 | 8.185 | 6.138 | 2.146 | 19.044 | 1.802 | 17.279 | 1.00 | 0.0 | 19.9 | 12 |
| `tile` | 27.156 | 7.908 | 6.001 | 1.812 | 19.335 | 2.017 | 17.369 | 1.00 | 6.3 | 19.2 | 0 |
| `order-tile` | 27.639 | 8.036 | 5.830 | 1.793 | 19.567 | 2.024 | 17.306 | 1.00 | 6.3 | 19.2 | 0 |
| `split-grouped` | 33.033 | 8.524 | 6.728 | 1.661 | 24.585 | 1.585 | 23.016 | 1.00 | 1.8 | 19.2 | 0 |
| `split-tile` | 33.106 | 8.243 | 6.734 | 1.705 | 24.818 | 1.622 | 22.982 | 1.00 | 1.8 | 19.2 | 0 |
| `tile+x` | 25.420 | 6.558 | 4.452 | 1.782 | 18.932 | 2.016 | 16.882 | 1.00 | 6.3 | 19.4 | 0 |
| `split-tile+x` | 27.044 | 6.796 | 4.931 | 1.690 | 20.344 | 1.653 | 18.451 | 1.00 | 1.8 | 19.4 | 0 |
| `tile+x+slope` | 76.695 | 6.407 | 4.541 | 1.787 | 70.111 | 2.016 | 67.810 | 1.00 | 6.3 | 3.6 | 0 |
| `tile+x+slope@patched` | 25.432 | 6.437 | 4.401 | 1.796 | 19.153 | 2.047 | 17.011 | 1.00 | 6.3 | 3.6 | 0 |

silicon128, f64, 1 worker(s):

| side | total | forward | conv | linear | reverse | linear | conv | effective workers | converted MiB | workspace MiB | allocations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `model` | 87.197 | 23.498 | 18.309 | 4.469 | 63.693 | 4.721 | 53.594 | 1.00 | 24.0 | 69.8 | 0 |
| `materialize` | 86.025 | 22.796 | 18.311 | 4.065 | 63.010 | 4.059 | 53.691 | 1.00 | 14.0 | 70.1 | 0 |
| `view` | 85.236 | 23.655 | 19.123 | 4.625 | 62.382 | 3.893 | 52.899 | 1.00 | 0.0 | 65.1 | 18 |
| `tile` | 85.747 | 23.050 | 18.645 | 3.913 | 62.063 | 4.197 | 53.153 | 1.00 | 14.0 | 64.8 | 0 |
| `order-tile` | 87.038 | 22.526 | 17.708 | 3.937 | 64.287 | 4.270 | 54.851 | 1.00 | 14.0 | 64.8 | 0 |
| `split-grouped` | 90.025 | 21.961 | 17.417 | 3.678 | 66.906 | 3.578 | 59.355 | 1.00 | 4.0 | 65.1 | 0 |
| `split-tile` | 89.551 | 22.137 | 17.542 | 3.760 | 67.903 | 3.675 | 58.974 | 1.00 | 4.0 | 64.8 | 0 |
| `tile+x` | 75.728 | 19.333 | 14.475 | 3.963 | 56.157 | 4.194 | 47.947 | 1.00 | 14.0 | 65.3 | 0 |
| `split-tile+x` | 82.944 | 20.689 | 16.007 | 3.784 | 61.738 | 3.668 | 52.863 | 1.00 | 4.0 | 65.3 | 0 |
| `tile+x+slope` | 166.230 | 19.595 | 14.733 | 4.013 | 146.531 | 4.328 | 138.498 | 1.00 | 14.0 | 7.8 | 0 |
| `tile+x+slope@patched` | 75.847 | 19.375 | 14.414 | 3.985 | 55.794 | 4.296 | 46.618 | 1.00 | 14.0 | 7.8 | 0 |

silicon128, f32, 4 worker(s):

| side | total | forward | conv | linear | reverse | linear | conv | effective workers | converted MiB | workspace MiB | allocations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `model` | 13.007 | 3.494 | 2.717 | 0.622 | 9.663 | 0.647 | 8.952 | 3.96 | 12.0 | 37.7 | 0 |
| `materialize` | 13.318 | 3.656 | 2.723 | 0.719 | 9.724 | 0.685 | 8.913 | 3.81 | 7.0 | 35.2 | 2 |
| `view` | 13.194 | 3.522 | 2.761 | 0.606 | 9.596 | 0.590 | 8.879 | 3.84 | 0.0 | 36.3 | 18 |
| `tile` | 12.899 | 3.391 | 2.718 | 0.484 | 9.626 | 0.558 | 8.928 | 3.95 | 7.0 | 35.2 | 0 |
| `order-tile` | 12.963 | 3.342 | 2.709 | 0.489 | 9.654 | 0.560 | 8.987 | 3.93 | 7.0 | 35.2 | 0 |
| `split-grouped` | 16.651 | 3.812 | 2.950 | 0.694 | 12.210 | 0.639 | 11.428 | 3.77 | 2.0 | 32.7 | 1 |
| `split-tile` | 15.634 | 3.541 | 3.004 | 0.454 | 11.941 | 0.442 | 11.415 | 3.95 | 2.0 | 35.2 | 0 |
| `tile+x` | 11.614 | 2.677 | 2.026 | 0.482 | 8.990 | 0.565 | 8.354 | 3.95 | 7.0 | 35.4 | 0 |
| `split-tile+x` | 12.410 | 2.803 | 2.279 | 0.456 | 9.526 | 0.442 | 9.013 | 3.74 | 2.0 | 35.4 | 0 |
| `tile+x+slope` | 34.193 | 2.788 | 2.265 | 0.494 | 31.934 | 0.568 | 30.740 | 3.95 | 7.0 | 6.7 | 0 |
| `tile+x+slope@patched` | 11.249 | 2.723 | 2.055 | 0.502 | 8.512 | 0.579 | 7.805 | 3.95 | 7.0 | 6.7 | 0 |

mixed (115 atoms), f32, 4 worker(s):

| side | total | forward | conv | linear | reverse | linear | conv | effective workers | converted MiB | workspace MiB | allocations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `model` | 8.020 | 2.345 | 1.455 | 0.605 | 5.802 | 0.619 | 5.015 | 3.85 | 10.8 | 24.2 | 0 |
| `materialize` | 8.039 | 2.371 | 1.449 | 0.626 | 5.724 | 0.606 | 5.040 | 3.71 | 6.3 | 21.6 | 0 |
| `view` | 8.341 | 2.421 | 1.442 | 0.746 | 5.718 | 0.519 | 5.037 | 3.04 | 0.0 | 23.1 | 18 |
| `tile` | 7.831 | 2.222 | 1.468 | 0.492 | 5.702 | 0.576 | 5.012 | 3.84 | 6.3 | 22.0 | 0 |
| `order-tile` | 8.098 | 2.232 | 1.468 | 0.490 | 5.840 | 0.551 | 5.154 | 3.83 | 6.3 | 22.0 | 0 |
| `split-grouped` | 9.643 | 2.311 | 1.566 | 0.645 | 7.109 | 0.577 | 6.347 | 3.56 | 1.8 | 19.4 | 0 |
| `split-tile` | 9.307 | 2.284 | 1.630 | 0.458 | 6.935 | 0.444 | 6.367 | 3.88 | 1.8 | 22.0 | 0 |
| `tile+x` | 7.103 | 1.788 | 1.142 | 0.491 | 5.333 | 0.565 | 4.735 | 3.77 | 6.3 | 22.2 | 0 |
| `split-tile+x` | 7.430 | 1.775 | 1.221 | 0.459 | 5.567 | 0.445 | 5.076 | 3.77 | 1.8 | 22.2 | 0 |
| `tile+x+slope` | 20.044 | 1.748 | 1.161 | 0.494 | 18.101 | 0.549 | 17.280 | 3.84 | 6.3 | 6.4 | 0 |
| `tile+x+slope@patched` | 6.560 | 1.767 | 1.103 | 0.485 | 4.995 | 0.550 | 4.193 | 3.84 | 6.3 | 6.4 | 0 |

## First interaction: products with a variable edge count

- silicon128: 5888 edges, 3519 exact radial rows, 128 products, 0 isolated; edges per product: 46×128 (d×count)
- silicon1024: 47104 edges, 27229 exact radial rows, 1024 products, 0 isolated; edges per product: 46×1024 (d×count)
- mixed (115 atoms): 3244 edges, 2609 exact radial rows, 339 products, 1 isolated; edges per product: 1×8, 2×16, 3×20, 4×30, 5×25, 6×22, 7×19, 8×9, 9×22, 10×27, 11×21, 12×18, 13×18, 14×13, 15×16, 16×11, 17×16, 18×14, 19×1, 20×7, 21×2, 22×2, 23×2 (d×count)
- star (1002): 2000 edges, 1000 exact radial rows, 1001 products, 1 isolated; edges per product: 1×1000, 1000×1 (d×count)

forward + reverse, ms, f32, 1 worker(s):

| case | loop | segpoly | tile | padded | perjob | fused | runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| silicon128 | 3.517 | 5.367 | **0.780** | 0.855 | 1.117 | 1.504 | - |
| mixed (115 atoms) | 1.820 | 3.238 | **0.751** | 0.793 | 0.936 | 1.917 | - |
| star (1002) | **0.935** | 2.047 | 1.127 | 1.583 | 1.048 | 3.237 | - |
| d=0 | 0.005 | 0.007 | 0.005 | 0.005 | 0.004 | **0.004** | - |
| d=1 | **3.081** | 7.228 | 5.253 | 8.089 | 5.367 | 18.150 | 4.215 |
| d=3 | **2.538** | 5.826 | 3.135 | 2.882 | 3.117 | 6.487 | 2.582 |
| d=7 | 2.436 | 5.402 | 1.298 | 1.446 | 1.243 | 3.393 | **0.895** |
| d=16 | 2.402 | 5.358 | 0.781 | 1.039 | 0.688 | 1.559 | **0.579** |
| d=31 | 2.390 | 5.268 | 0.645 | 0.819 | 0.569 | 1.183 | **0.498** |
| d=46 | 2.348 | 5.219 | 0.536 | 0.765 | 0.517 | 1.018 | **0.452** |
| d=65 | 2.349 | 5.233 | 0.483 | 0.729 | 0.485 | 0.861 | **0.435** |

forward, ms, f32, 1 worker(s):

| case | loop | segpoly | tile | padded | perjob | fused | runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| silicon128 | 0.660 | 1.002 | **0.221** | 0.224 | 0.224 | 0.281 | - |
| mixed (115 atoms) | 0.372 | 0.641 | **0.187** | 0.221 | 0.187 | 0.293 | - |
| star (1002) | **0.288** | 0.428 | 0.323 | 0.478 | 0.313 | 0.507 | - |
| d=0 | 0.005 | 0.006 | 0.005 | 0.005 | 0.004 | **0.004** | - |
| d=1 | **1.345** | 2.261 | 2.315 | 2.818 | 2.240 | 3.236 | 1.925 |
| d=3 | 0.807 | 1.468 | 0.861 | 0.912 | 0.840 | 1.146 | **0.648** |
| d=7 | 0.691 | 1.202 | 0.339 | 0.428 | 0.334 | 0.582 | **0.265** |
| d=16 | 0.635 | 1.116 | 0.219 | 0.273 | 0.211 | 0.305 | **0.180** |
| d=31 | 0.626 | 1.076 | 0.173 | 0.229 | 0.171 | 0.236 | **0.153** |
| d=46 | 0.622 | 1.087 | 0.157 | 0.219 | 0.154 | 0.222 | **0.143** |
| d=65 | 0.625 | 1.063 | 0.146 | 0.213 | 0.145 | 0.209 | **0.137** |

setup, ms, f32, 1 worker(s):

| case | loop | segpoly | tile | padded | perjob | fused | runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| silicon128 | 0.000 | 0.003 | 0.005 | 0.005 | 0.022 | 0.029 | - |
| mixed (115 atoms) | 0.000 | 0.003 | 0.105 | 0.014 | 0.204 | 0.322 | - |
| star (1002) | 0.001 | 0.004 | 0.012 | 0.012 | 0.397 | 0.427 | - |
| d=0 | 0.000 | 0.004 | 0.000 | 0.000 | 0.001 | 0.001 | - |
| d=1 | 0.007 | 0.010 | 0.024 | 0.024 | 1.072 | 1.615 | 0.998 |
| d=3 | 0.004 | 0.007 | 0.012 | 0.012 | 0.336 | 0.374 | 0.318 |
| d=7 | 0.003 | 0.006 | 0.009 | 0.009 | 0.117 | 0.161 | 0.135 |
| d=16 | 0.002 | 0.005 | 0.007 | 0.007 | 0.056 | 0.069 | 0.061 |
| d=31 | 0.002 | 0.005 | 0.007 | 0.007 | 0.033 | 0.043 | 0.038 |
| d=46 | 0.002 | 0.005 | 0.006 | 0.006 | 0.024 | 0.032 | 0.029 |
| d=65 | 0.002 | 0.005 | 0.006 | 0.006 | 0.020 | 0.028 | 0.024 |

| case | products | useful multiply-adds | padding adds | plans `tile` | plans `padded` | packed MiB | workspace MiB `tile` | `perjob` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| silicon128 | 128 | 6.03 M | 4 % | 1 | 1 | 1.8 | 0.0 | 3.6 |
| mixed (115 atoms) | 339 | 3.32 M | 41 % | 23 | 3 | 1.0 | 0.0 | 2.0 |
| star (1002) | 1001 | 2.05 M | 350 % | 2 | 2 | 0.6 | 0.6 | 1.2 |
| d=0 | 0 | 0.00 M | 0 % | 0 | 0 | 0.0 | 0.0 | 0.0 |
| d=1 | 5888 | 6.03 M | 700 % | 1 | 1 | 0.0 | 0.0 | 0.0 |
| d=3 | 1963 | 6.03 M | 167 % | 1 | 1 | 0.0 | 0.0 | 0.0 |
| d=7 | 842 | 6.04 M | 14 % | 1 | 1 | 0.0 | 0.0 | 0.0 |
| d=16 | 368 | 6.03 M | 0 % | 1 | 1 | 0.0 | 0.0 | 0.0 |
| d=31 | 190 | 6.03 M | 3 % | 1 | 1 | 0.0 | 0.0 | 0.0 |
| d=46 | 128 | 6.03 M | 4 % | 1 | 1 | 0.0 | 0.0 | 0.0 |
| d=65 | 91 | 6.06 M | 11 % | 1 | 1 | 0.0 | 0.0 | 0.0 |

forward + reverse, ms, f32, 4 worker(s):

| case | segpoly | tile | perjob | fused | runs |
| --- | --- | --- | --- | --- | --- |
| silicon128 | 1.318 | **0.183** | 0.249 | 0.361 | - |
| mixed (115 atoms) | 0.794 | **0.167** | 0.224 | 0.385 | - |
| d=1 | 2.190 | **1.591** | 2.795 | 6.100 | 1.782 |

## Paired comparisons

Median of the paired process ratios with the 95 % bootstrap interval. The speed gate is a median of at
most 0.80 with an upper bound below 1.

| comparison | case | dtype | workers | stage | pairs | ratio | speed gate | fewest effective workers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `tile+x` / `model` | silicon128 | f32 | 1 | layer: total | 12 | 0.831 [0.828, 0.840] | no | 1.00 |
| `tile+x` / `model` | silicon128 | f32 | 1 | layer: forward | 12 | 0.691 [0.682, 0.701] | pass | 1.00 |
| `tile+x` / `model` | silicon128 | f32 | 1 | layer: reverse | 12 | 0.887 [0.883, 0.891] | no | 0.99 |
| `tile+x` / `model` | silicon1024 | f32 | 1 | layer: total | 12 | 0.911 [0.902, 0.924] | no | 1.00 |
| `tile+x` / `model` | silicon1024 | f32 | 1 | layer: forward | 12 | 0.765 [0.757, 0.790] | pass | 1.00 |
| `tile+x` / `model` | silicon1024 | f32 | 1 | layer: reverse | 12 | 0.970 [0.966, 0.976] | no | 0.99 |
| `tile` / `model` | silicon128 | f32 | 1 | layer: total | 12 | 0.983 [0.976, 0.992] | no | 0.99 |
| `tile` / `model` | silicon128 | f32 | 1 | layer: forward | 12 | 0.961 [0.949, 0.968] | no | 0.99 |
| `tile` / `model` | silicon128 | f32 | 1 | layer: reverse | 12 | 0.997 [0.984, 1.003] | no | 0.99 |
| `tile+x` / `model` | mixed (115 atoms) | f32 | 1 | layer: total | 12 | 0.911 [0.898, 0.922] | no | 0.99 |
| `tile+x` / `model` | mixed (115 atoms) | f32 | 1 | layer: forward | 12 | 0.802 [0.768, 0.817] | no | 1.00 |
| `tile+x` / `model` | mixed (115 atoms) | f32 | 1 | layer: reverse | 12 | 0.971 [0.963, 0.977] | no | 0.99 |
| `tile+x` / `model` | silicon128 | f64 | 1 | layer: total | 12 | 0.900 [0.889, 0.901] | no | 1.00 |
| `tile+x` / `model` | silicon128 | f64 | 1 | layer: forward | 12 | 0.840 [0.833, 0.845] | no | 1.00 |
| `tile+x` / `model` | silicon128 | f64 | 1 | layer: reverse | 12 | 0.911 [0.903, 0.922] | no | 1.00 |
| `model@patched` / `model` | silicon128 | f32 | 1 | layer: total | 12 | 1.005 [1.000, 1.018] | no | 0.99 |
| `model@patched` / `model` | silicon128 | f32 | 1 | layer: forward | 12 | 1.011 [0.998, 1.017] | no | 0.98 |
| `model@patched` / `model` | silicon128 | f32 | 1 | layer: reverse | 12 | 1.005 [1.000, 1.014] | no | 0.99 |
| `tile+x+slope@patched` / `model` | silicon128 | f32 | 1 | layer: total | 12 | 0.833 [0.820, 0.840] | no | 0.99 |
| `tile+x+slope@patched` / `model` | silicon128 | f32 | 1 | layer: forward | 12 | 0.731 [0.704, 0.740] | pass | 0.99 |
| `tile+x+slope@patched` / `model` | silicon128 | f32 | 1 | layer: reverse | 12 | 0.880 [0.871, 0.887] | no | 0.99 |
| `tile+x+slope@patched` / `model` | silicon1024 | f32 | 1 | layer: total | 12 | 0.925 [0.915, 0.927] | no | 1.00 |
| `tile+x+slope@patched` / `model` | silicon1024 | f32 | 1 | layer: forward | 12 | 0.804 [0.792, 0.810] | no | 0.99 |
| `tile+x+slope@patched` / `model` | silicon1024 | f32 | 1 | layer: reverse | 12 | 0.967 [0.957, 0.974] | no | 1.00 |
| `tile` / `perjob` | silicon128 | f32 | 1 | moment: total | 12 | 0.786 [0.770, 0.802] | pass | 0.99 |
| `tile` / `perjob` | mixed (115 atoms) | f32 | 1 | moment: total | 12 | 0.901 [0.885, 0.917] | no | 0.98 |
| `tile+x` / `model` | silicon128 | f32 | 4 | layer: total | 12 | 0.888 [0.885, 0.890] | no | 3.68 |
| `tile+x` / `model` | silicon128 | f32 | 4 | layer: forward | 12 | 0.756 [0.750, 0.763] | pass | 3.68 |
| `tile+x` / `model` | silicon128 | f32 | 4 | layer: reverse | 12 | 0.930 [0.927, 0.933] | no | 3.89 |
| `tile+x` / `model` | silicon1024 | f32 | 4 | layer: total | 12 | 0.874 [0.872, 0.877] | no | 3.86 |
| `tile+x` / `model` | silicon1024 | f32 | 4 | layer: forward | 12 | 0.740 [0.737, 0.752] | pass | 3.76 |
| `tile+x` / `model` | silicon1024 | f32 | 4 | layer: reverse | 12 | 0.924 [0.921, 0.928] | no | 3.86 |
| `tile` / `perjob` | silicon128 | f32 | 4 | moment: total | 12 | 0.742 [0.732, 0.753] | pass | 3.90 |
| `tile` / `perjob` | mixed (115 atoms) | f32 | 4 | moment: total | 12 | 0.766 [0.763, 0.774] | pass | 3.65 |

