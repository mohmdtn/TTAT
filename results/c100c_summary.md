# CIFAR-100-C results summary

**A. Coverage.** 80 conditions, 16 corruptions, severities [1, 2, 3, 4, 5]; n = [10000] images per condition.

## B. Severity 5, standard corruptions (15/15 available)

| Corruption | Fixed p8 | Fixed (p16) | Uniform Ens. | Tent | TTAT-batch (ours) | TTAT-sample (raw) | TTAT-sample (calibrated) |
|---|---|---|---|---|---|---|---|
| gaussian noise | 29.01 | 39.70 | 43.23 | 33.10 | 45.70 | 43.42 | 42.80 |
| shot noise | 32.19 | 42.59 | 45.44 | 47.39 | 47.38 | 45.63 | 44.99 |
| impulse noise | 24.27 | 24.27 | 32.28 | 6.25 | 31.55 | 32.58 | 32.47 |
| defocus blur | 46.50 | 44.55 | 47.47 | 51.93 | 47.57 | 47.84 | 47.85 |
| glass blur | 49.39 | 51.38 | 53.11 | 52.67 | 52.88 | 52.68 | 52.69 |
| motion blur | 48.10 | 45.50 | 47.46 | 52.79 | 47.47 | 47.64 | 47.63 |
| zoom blur | 50.73 | 48.51 | 50.83 | 55.42 | 50.87 | 50.60 | 50.58 |
| snow | 52.62 | 51.34 | 53.04 | 53.30 | 53.23 | 52.50 | 52.23 |
| frost | 49.63 | 49.27 | 50.56 | 51.49 | 50.63 | 50.06 | 49.96 |
| fog | 28.09 | 25.02 | 25.68 | 4.00 | 26.37 | 25.74 | 25.35 |
| brightness | 56.82 | 53.72 | 54.68 | 56.50 | 55.76 | 54.63 | 53.98 |
| contrast | 12.69 | 11.81 | 11.90 | 2.09 | 12.02 | 11.75 | 11.73 |
| elastic transform | 55.94 | 53.99 | 55.52 | 55.66 | 55.69 | 55.09 | 54.95 |
| pixelate | 42.19 | 54.02 | 55.16 | 58.15 | 55.24 | 54.51 | 53.85 |
| jpeg compression | 52.88 | 53.49 | 55.20 | 54.84 | 55.14 | 54.98 | 54.98 |
| **Mean** | **42.07** | **43.28** | **45.44** | **42.37** | **45.83** | **45.31** | **45.07** |

## C. Paired comparisons of TTAT-batch (one-sided paired bootstrap, 10,000 resamples)

**standard-15 @ severity 5** (15 conditions)

| Comparison (A vs B) | n | mean A-B (pp) | A better / tie / worse | significantly better | significantly worse |
|---|---|---|---|---|---|
| TTAT-batch (ours) vs Fixed (p16) | 15 | +2.56 | 15/0/0 | 14 | 0 |
| TTAT-batch (ours) vs Fixed p8 | 15 | +3.76 | 10/0/5 | 9 | 4 |
| TTAT-batch (ours) vs Tent | 15 | +3.46 | 7/0/8 | 4 | 6 |
| TTAT-batch (ours) vs Uniform Ens. | 15 | +0.40 | 12/0/3 | 5 | 1 |
| TTAT-batch (ours) vs TTAT-sample (raw) | 15 | +0.52 | 12/0/3 | 9 | 1 |
| TTAT-batch (ours) vs TTAT-sample (calibrated) | 15 | +0.76 | 12/0/3 | 9 | 1 |
| TTAT-sample (calibrated) vs TTAT-sample (raw) | 15 | -0.24 | 2/1/12 | 0 | 7 |
| TTAT-batch (ours) vs TTAT-batch hard | 15 | +1.78 | 11/0/4 | 11 | 3 |

**all evaluated conditions** (80 conditions)

| Comparison (A vs B) | n | mean A-B (pp) | A better / tie / worse | significantly better | significantly worse |
|---|---|---|---|---|---|
| TTAT-batch (ours) vs Fixed (p16) | 80 | +2.43 | 80/0/0 | 79 | 0 |
| TTAT-batch (ours) vs Fixed p8 | 80 | +1.68 | 38/0/42 | 33 | 27 |
| TTAT-batch (ours) vs Tent | 80 | +0.97 | 45/0/35 | 30 | 26 |
| TTAT-batch (ours) vs Uniform Ens. | 80 | +0.50 | 69/0/11 | 52 | 4 |
| TTAT-batch (ours) vs TTAT-sample (raw) | 80 | +0.73 | 75/1/4 | 65 | 1 |
| TTAT-batch (ours) vs TTAT-sample (calibrated) | 80 | +1.03 | 77/0/3 | 68 | 1 |
| TTAT-sample (calibrated) vs TTAT-sample (raw) | 80 | -0.31 | 7/1/72 | 1 | 57 |
| TTAT-batch (ours) vs TTAT-batch hard | 80 | +0.79 | 46/0/34 | 39 | 23 |

## D. Severity sweep for the five corruption families studied earlier

| Condition | Fixed p8 | Fixed (p16) | Uniform Ens. | Tent | TTAT-batch (ours) | TTAT-sample (raw) | TTAT-sample (calibrated) |
|---|---|---|---|---|---|---|---|
| gaussian noise s1 | 57.42 | 58.81 | 59.91 | 60.20 | 60.15 | 59.83 | 59.77 |
| gaussian noise s2 | 48.14 | 53.82 | 55.46 | 56.49 | 55.68 | 55.19 | 54.97 |
| gaussian noise s3 | 38.17 | 47.91 | 49.74 | 51.68 | 51.16 | 49.74 | 49.34 |
| gaussian noise s4 | 32.60 | 43.72 | 46.72 | 48.13 | 48.28 | 46.64 | 46.00 |
| gaussian noise s5 | 29.01 | 39.70 | 43.23 | 33.10 | 45.70 | 43.42 | 42.80 |
| gaussian blur s1 | 64.85 | 61.85 | 63.27 | 62.75 | 64.23 | 63.06 | 62.29 |
| gaussian blur s2 | 59.80 | 57.04 | 58.76 | 59.94 | 59.30 | 58.78 | 58.39 |
| gaussian blur s3 | 55.49 | 53.46 | 55.30 | 57.78 | 55.40 | 55.40 | 55.27 |
| gaussian blur s4 | 51.08 | 49.27 | 51.59 | 55.32 | 51.55 | 51.52 | 51.54 |
| gaussian blur s5 | 41.76 | 40.08 | 43.11 | 48.25 | 43.36 | 43.38 | 43.34 |
| brightness s1 | 65.31 | 62.27 | 63.61 | 62.95 | 64.55 | 63.40 | 62.87 |
| brightness s2 | 64.78 | 61.35 | 62.98 | 62.53 | 64.08 | 62.98 | 62.17 |
| brightness s3 | 63.65 | 60.12 | 61.99 | 61.35 | 63.14 | 61.87 | 60.91 |
| brightness s4 | 62.16 | 58.82 | 60.22 | 60.28 | 61.21 | 60.08 | 59.32 |
| brightness s5 | 56.82 | 53.72 | 54.68 | 56.50 | 55.76 | 54.63 | 53.98 |
| contrast s1 | 64.29 | 61.38 | 62.71 | 61.94 | 63.70 | 62.67 | 61.99 |
| contrast s2 | 58.30 | 55.03 | 55.89 | 57.86 | 57.15 | 56.00 | 55.51 |
| contrast s3 | 51.09 | 47.42 | 48.17 | 53.66 | 49.02 | 48.01 | 47.63 |
| contrast s4 | 37.61 | 34.54 | 34.75 | 43.80 | 35.46 | 34.76 | 34.57 |
| contrast s5 | 12.69 | 11.81 | 11.90 | 2.09 | 12.02 | 11.75 | 11.73 |
| pixelate s1 | 64.76 | 61.55 | 63.35 | 62.26 | 64.45 | 63.04 | 62.49 |
| pixelate s2 | 62.55 | 60.97 | 62.14 | 61.81 | 62.27 | 61.68 | 61.62 |
| pixelate s3 | 62.57 | 61.00 | 62.09 | 61.87 | 62.49 | 61.85 | 61.75 |
| pixelate s4 | 55.00 | 58.10 | 59.27 | 60.09 | 58.95 | 58.65 | 58.74 |
| pixelate s5 | 42.19 | 54.02 | 55.16 | 58.15 | 55.24 | 54.51 | 53.85 |

| Mean over corruptions | Fixed p8 | Fixed (p16) | Uniform Ens. | Tent | TTAT-batch (ours) | TTAT-sample (raw) | TTAT-sample (calibrated) |
|---|---|---|---|---|---|---|---|
| severity 1 (mean of 5) | 63.33 | 61.17 | 62.57 | 62.02 | 63.42 | 62.40 | 61.88 |
| severity 2 (mean of 5) | 58.71 | 57.64 | 59.05 | 59.73 | 59.70 | 58.93 | 58.53 |
| severity 3 (mean of 5) | 54.19 | 53.98 | 55.46 | 57.27 | 56.24 | 55.37 | 54.98 |
| severity 4 (mean of 5) | 47.69 | 48.89 | 50.51 | 53.52 | 51.09 | 50.33 | 50.03 |
| severity 5 (mean of 5) | 36.49 | 39.87 | 41.62 | 39.62 | 42.42 | 41.54 | 41.14 |

## E. Oracle / complementarity across granularities

| Condition | patch 8 | patch 16 | patch 32 | Oracle | Oracle gain (pp) | Best branch != p8 |
|---|---|---|---|---|---|---|
| brightness s1 | 65.31 | 62.27 | 53.87 | 70.91 | +5.60 | no |
| brightness s2 | 64.78 | 61.35 | 52.96 | 70.35 | +5.57 | no |
| brightness s3 | 63.65 | 60.12 | 51.34 | 69.12 | +5.47 | no |
| brightness s4 | 62.16 | 58.82 | 49.43 | 68.00 | +5.84 | no |
| brightness s5 | 56.82 | 53.72 | 44.22 | 63.31 | +6.49 | no |
| contrast s1 | 64.29 | 61.38 | 53.02 | 69.65 | +5.36 | no |
| contrast s2 | 58.30 | 55.03 | 44.89 | 63.79 | +5.49 | no |
| contrast s3 | 51.09 | 47.42 | 37.77 | 57.07 | +5.98 | no |
| contrast s4 | 37.61 | 34.54 | 27.09 | 43.00 | +5.39 | no |
| contrast s5 | 12.69 | 11.81 | 9.75 | 15.75 | +3.06 | no |
| defocus blur s1 | 64.78 | 61.87 | 53.85 | 70.61 | +5.83 | no |
| defocus blur s2 | 62.96 | 60.45 | 53.09 | 69.08 | +6.12 | no |
| defocus blur s3 | 59.95 | 57.35 | 51.86 | 66.59 | +6.64 | no |
| defocus blur s4 | 55.70 | 54.08 | 50.59 | 63.39 | +7.69 | no |
| defocus blur s5 | 46.50 | 44.55 | 45.09 | 55.73 | +9.23 | no |
| elastic transform s1 | 60.52 | 58.15 | 50.26 | 66.92 | +6.40 | no |
| elastic transform s2 | 60.37 | 58.25 | 50.61 | 66.89 | +6.52 | no |
| elastic transform s3 | 58.17 | 56.37 | 50.66 | 65.31 | +7.14 | no |
| elastic transform s4 | 56.68 | 55.03 | 49.08 | 63.80 | +7.12 | no |
| elastic transform s5 | 55.94 | 53.99 | 48.52 | 63.23 | +7.29 | no |
| fog s1 | 64.68 | 61.74 | 53.57 | 70.46 | +5.78 | no |
| fog s2 | 60.94 | 57.63 | 47.79 | 66.90 | +5.96 | no |
| fog s3 | 54.18 | 50.51 | 40.59 | 60.42 | +6.24 | no |
| fog s4 | 45.46 | 40.84 | 31.67 | 51.59 | +6.13 | no |
| fog s5 | 28.09 | 25.02 | 19.31 | 33.89 | +5.80 | no |
| frost s1 | 63.05 | 60.24 | 51.57 | 69.13 | +6.08 | no |
| frost s2 | 59.10 | 57.25 | 48.84 | 66.34 | +7.24 | no |
| frost s3 | 54.16 | 52.77 | 45.40 | 62.50 | +8.34 | no |
| frost s4 | 53.70 | 53.15 | 45.81 | 62.48 | +8.78 | no |
| frost s5 | 49.63 | 49.27 | 42.57 | 59.17 | +9.54 | no |
| gaussian blur s1 | 64.85 | 61.85 | 53.83 | 70.65 | +5.80 | no |
| gaussian blur s2 | 59.80 | 57.04 | 51.88 | 66.48 | +6.68 | no |
| gaussian blur s3 | 55.49 | 53.46 | 50.06 | 62.87 | +7.38 | no |
| gaussian blur s4 | 51.08 | 49.27 | 47.67 | 59.29 | +8.21 | no |
| gaussian blur s5 | 41.76 | 40.08 | 42.27 | 51.49 | +9.22 | **yes** |
| gaussian noise s1 | 57.42 | 58.81 | 52.79 | 67.81 | +9.00 | **yes** |
| gaussian noise s2 | 48.14 | 53.82 | 51.03 | 64.05 | +10.23 | **yes** |
| gaussian noise s3 | 38.17 | 47.91 | 48.16 | 59.50 | +11.34 | **yes** |
| gaussian noise s4 | 32.60 | 43.72 | 46.52 | 57.00 | +10.48 | **yes** |
| gaussian noise s5 | 29.01 | 39.70 | 45.03 | 54.63 | +9.60 | **yes** |
| glass blur s1 | 53.22 | 55.58 | 51.94 | 65.33 | +9.75 | **yes** |
| glass blur s2 | 54.23 | 56.02 | 52.00 | 65.70 | +9.68 | **yes** |
| glass blur s3 | 56.04 | 56.48 | 51.09 | 65.35 | +8.87 | **yes** |
| glass blur s4 | 45.66 | 49.89 | 49.12 | 61.20 | +11.31 | **yes** |
| glass blur s5 | 49.39 | 51.38 | 48.34 | 61.67 | +10.29 | **yes** |
| impulse noise s1 | 62.52 | 58.06 | 51.74 | 69.84 | +7.32 | no |
| impulse noise s2 | 58.58 | 51.92 | 48.62 | 66.96 | +8.38 | no |
| impulse noise s3 | 53.04 | 46.27 | 45.41 | 62.85 | +9.81 | no |
| impulse noise s4 | 38.37 | 34.65 | 40.11 | 52.98 | +12.87 | **yes** |
| impulse noise s5 | 24.27 | 24.27 | 35.24 | 44.25 | +9.01 | **yes** |
| jpeg compression s1 | 60.68 | 59.46 | 53.27 | 68.17 | +7.49 | no |
| jpeg compression s2 | 57.81 | 57.29 | 51.92 | 66.68 | +8.87 | no |
| jpeg compression s3 | 56.27 | 56.35 | 51.16 | 65.77 | +9.42 | **yes** |
| jpeg compression s4 | 54.95 | 55.43 | 51.04 | 65.27 | +9.84 | **yes** |
| jpeg compression s5 | 52.88 | 53.49 | 50.06 | 63.54 | +10.05 | **yes** |
| motion blur s1 | 61.11 | 58.70 | 52.38 | 67.53 | +6.42 | no |
| motion blur s2 | 57.24 | 54.32 | 49.00 | 63.80 | +6.56 | no |
| motion blur s3 | 52.29 | 49.50 | 45.94 | 59.49 | +7.20 | no |
| motion blur s4 | 52.44 | 49.50 | 45.90 | 59.28 | +6.84 | no |
| motion blur s5 | 48.10 | 45.50 | 42.98 | 55.82 | +7.72 | no |
| pixelate s1 | 64.76 | 61.55 | 53.87 | 70.78 | +6.02 | no |
| pixelate s2 | 62.55 | 60.97 | 53.81 | 70.08 | +7.53 | no |
| pixelate s3 | 62.57 | 61.00 | 53.54 | 69.91 | +7.34 | no |
| pixelate s4 | 55.00 | 58.10 | 53.06 | 67.32 | +9.22 | **yes** |
| pixelate s5 | 42.19 | 54.02 | 51.86 | 64.12 | +10.10 | **yes** |
| shot noise s1 | 61.46 | 60.77 | 53.66 | 69.54 | +8.08 | no |
| shot noise s2 | 56.96 | 58.62 | 52.74 | 67.72 | +9.10 | **yes** |
| shot noise s3 | 44.96 | 52.34 | 50.30 | 63.27 | +10.93 | **yes** |
| shot noise s4 | 40.21 | 48.95 | 48.61 | 60.66 | +11.71 | **yes** |
| shot noise s5 | 32.19 | 42.59 | 46.05 | 57.03 | +10.98 | **yes** |
| snow s1 | 63.23 | 60.21 | 53.03 | 69.57 | +6.34 | no |
| snow s2 | 58.99 | 57.31 | 50.78 | 66.76 | +7.77 | no |
| snow s3 | 58.03 | 55.57 | 47.76 | 65.26 | +7.23 | no |
| snow s4 | 55.79 | 52.98 | 45.00 | 63.13 | +7.34 | no |
| snow s5 | 52.62 | 51.34 | 43.03 | 60.90 | +8.28 | no |
| zoom blur s1 | 60.29 | 57.49 | 51.59 | 66.60 | +6.31 | no |
| zoom blur s2 | 58.96 | 56.85 | 50.93 | 65.73 | +6.77 | no |
| zoom blur s3 | 56.49 | 54.45 | 50.06 | 63.79 | +7.30 | no |
| zoom blur s4 | 54.18 | 52.31 | 48.84 | 61.78 | +7.60 | no |
| zoom blur s5 | 50.73 | 48.51 | 46.66 | 58.42 | +7.69 | no |

Mean oracle gain: **7.79 pp** over 80 conditions; best single branch is not patch 8 in **22/80** conditions.

## F. What the batch controller does: mean branch weights

| Condition | w(p8) | w(p16) | w(p32) | most accurate branch |
|---|---|---|---|---|
| brightness s1 | 0.475 | 0.359 | 0.166 | p8 |
| brightness s2 | 0.480 | 0.356 | 0.164 | p8 |
| brightness s3 | 0.490 | 0.349 | 0.161 | p8 |
| brightness s4 | 0.488 | 0.347 | 0.164 | p8 |
| brightness s5 | 0.461 | 0.357 | 0.181 | p8 |
| contrast s1 | 0.465 | 0.341 | 0.194 | p8 |
| contrast s2 | 0.444 | 0.316 | 0.240 | p8 |
| contrast s3 | 0.429 | 0.304 | 0.266 | p8 |
| contrast s4 | 0.398 | 0.319 | 0.283 | p8 |
| contrast s5 | 0.370 | 0.330 | 0.300 | p8 |
| defocus blur s1 | 0.466 | 0.369 | 0.165 | p8 |
| defocus blur s2 | 0.440 | 0.378 | 0.182 | p8 |
| defocus blur s3 | 0.401 | 0.391 | 0.208 | p8 |
| defocus blur s4 | 0.366 | 0.385 | 0.249 | p8 |
| defocus blur s5 | 0.324 | 0.314 | 0.362 | p8 |
| elastic transform s1 | 0.425 | 0.379 | 0.196 | p8 |
| elastic transform s2 | 0.425 | 0.351 | 0.224 | p8 |
| elastic transform s3 | 0.420 | 0.363 | 0.217 | p8 |
| elastic transform s4 | 0.365 | 0.335 | 0.299 | p8 |
| elastic transform s5 | 0.330 | 0.411 | 0.259 | p8 |
| fog s1 | 0.454 | 0.354 | 0.192 | p8 |
| fog s2 | 0.512 | 0.321 | 0.167 | p8 |
| fog s3 | 0.494 | 0.329 | 0.176 | p8 |
| fog s4 | 0.420 | 0.346 | 0.235 | p8 |
| fog s5 | 0.388 | 0.393 | 0.219 | p8 |
| frost s1 | 0.453 | 0.368 | 0.179 | p8 |
| frost s2 | 0.457 | 0.374 | 0.170 | p8 |
| frost s3 | 0.412 | 0.371 | 0.217 | p8 |
| frost s4 | 0.431 | 0.360 | 0.209 | p8 |
| frost s5 | 0.407 | 0.336 | 0.257 | p8 |
| gaussian blur s1 | 0.466 | 0.369 | 0.165 | p8 |
| gaussian blur s2 | 0.403 | 0.391 | 0.206 | p8 |
| gaussian blur s3 | 0.376 | 0.386 | 0.238 | p8 |
| gaussian blur s4 | 0.357 | 0.365 | 0.279 | p8 |
| gaussian blur s5 | 0.313 | 0.299 | 0.388 | p32 |
| gaussian noise s1 | 0.312 | 0.438 | 0.250 | p16 |
| gaussian noise s2 | 0.246 | 0.394 | 0.361 | p16 |
| gaussian noise s3 | 0.178 | 0.365 | 0.457 | p32 |
| gaussian noise s4 | 0.184 | 0.373 | 0.444 | p32 |
| gaussian noise s5 | 0.183 | 0.369 | 0.448 | p32 |
| glass blur s1 | 0.218 | 0.405 | 0.377 | p16 |
| glass blur s2 | 0.238 | 0.380 | 0.382 | p16 |
| glass blur s3 | 0.268 | 0.393 | 0.339 | p16 |
| glass blur s4 | 0.194 | 0.319 | 0.486 | p16 |
| glass blur s5 | 0.228 | 0.336 | 0.436 | p16 |
| impulse noise s1 | 0.406 | 0.350 | 0.245 | p8 |
| impulse noise s2 | 0.424 | 0.302 | 0.274 | p8 |
| impulse noise s3 | 0.375 | 0.307 | 0.318 | p8 |
| impulse noise s4 | 0.285 | 0.321 | 0.394 | p32 |
| impulse noise s5 | 0.306 | 0.386 | 0.308 | p32 |
| jpeg compression s1 | 0.353 | 0.418 | 0.229 | p8 |
| jpeg compression s2 | 0.314 | 0.416 | 0.270 | p8 |
| jpeg compression s3 | 0.314 | 0.402 | 0.284 | p16 |
| jpeg compression s4 | 0.324 | 0.347 | 0.330 | p16 |
| jpeg compression s5 | 0.295 | 0.371 | 0.334 | p16 |
| motion blur s1 | 0.424 | 0.391 | 0.184 | p8 |
| motion blur s2 | 0.413 | 0.376 | 0.212 | p8 |
| motion blur s3 | 0.390 | 0.355 | 0.255 | p8 |
| motion blur s4 | 0.378 | 0.353 | 0.269 | p8 |
| motion blur s5 | 0.374 | 0.336 | 0.290 | p8 |
| pixelate s1 | 0.525 | 0.282 | 0.193 | p8 |
| pixelate s2 | 0.268 | 0.440 | 0.291 | p8 |
| pixelate s3 | 0.358 | 0.364 | 0.278 | p8 |
| pixelate s4 | 0.214 | 0.326 | 0.460 | p16 |
| pixelate s5 | 0.114 | 0.279 | 0.606 | p16 |
| shot noise s1 | 0.390 | 0.417 | 0.192 | p8 |
| shot noise s2 | 0.325 | 0.425 | 0.250 | p16 |
| shot noise s3 | 0.223 | 0.390 | 0.387 | p16 |
| shot noise s4 | 0.233 | 0.371 | 0.396 | p16 |
| shot noise s5 | 0.223 | 0.332 | 0.445 | p32 |
| snow s1 | 0.440 | 0.371 | 0.189 | p8 |
| snow s2 | 0.425 | 0.349 | 0.226 | p8 |
| snow s3 | 0.468 | 0.342 | 0.190 | p8 |
| snow s4 | 0.472 | 0.342 | 0.186 | p8 |
| snow s5 | 0.408 | 0.406 | 0.186 | p8 |
| zoom blur s1 | 0.395 | 0.370 | 0.235 | p8 |
| zoom blur s2 | 0.389 | 0.369 | 0.243 | p8 |
| zoom blur s3 | 0.375 | 0.355 | 0.270 | p8 |
| zoom blur s4 | 0.357 | 0.350 | 0.293 | p8 |
| zoom blur s5 | 0.334 | 0.348 | 0.318 | p8 |

Spearman correlation across conditions between [w(p32) - w(p8)] and [acc(p32) - acc(p8)]: **0.90** (positive = the controller shifts weight toward the coarse branch when the coarse branch is relatively better).

## E2. Breakdowns

| Mean over corruptions | Fixed p8 | Fixed (p16) | Uniform Ens. | Tent | TTAT-batch (ours) |
|---|---|---|---|---|---|
| severity 1 (16 cond.) | 62.01 | 59.88 | 61.49 | 60.99 | 62.15 |
| severity 2 (16 cond.) | 58.73 | 57.13 | 58.87 | 59.03 | 59.36 |
| severity 3 (16 cond.) | 54.66 | 53.62 | 55.57 | 56.39 | 56.08 |
| severity 4 (16 cond.) | 49.47 | 49.45 | 51.63 | 51.35 | 52.07 |
| severity 5 (16 cond.) | 42.05 | 43.08 | 45.29 | 42.74 | 45.68 |

| Mean over severities | Fixed p8 | Fixed (p16) | Uniform Ens. | Tent | TTAT-batch (ours) |
|---|---|---|---|---|---|
| noise (15 cond.) | 45.19 | 48.16 | 51.68 | 48.05 | 52.43 |
| blur (25 cond.) | 54.93 | 53.46 | 55.37 | 57.21 | 55.61 |
| weather (15 cond.) | 54.78 | 52.39 | 53.93 | 51.50 | 54.61 |
| digital (25 cond.) | 55.92 | 54.64 | 55.89 | 56.18 | 56.38 |

Outright winner per condition among Fixed p8, Fixed (p16), Uniform Ens., Tent, TTAT-batch (ours): **Tent** 33, **Fixed p8** 28, **TTAT-batch (ours)** 11, **Uniform Ens.** 8 (of 80).

**Do-no-harm view** - accuracy change relative to a fixed, unadapted single branch (pp):

| Reference | Method | mean | worst case | # conditions worse | # worse by > 1 pp | mean loss when worse |
|---|---|---|---|---|---|---|
| Fixed (p16) | Uniform Ens. | +1.94 | +0.09 | 0 | 0 | - |
| Fixed (p16) | Tent | +1.47 | -21.02 | 6 | 6 | -12.56 |
| Fixed (p16) | TTAT-batch (ours) | +2.43 | +0.21 | 0 | 0 | - |
| Fixed p8 | Uniform Ens. | +1.18 | -3.02 | 45 | 26 | -1.22 |
| Fixed p8 | Tent | +0.71 | -24.09 | 35 | 25 | -3.76 |
| Fixed p8 | TTAT-batch (ours) | +1.68 | -2.15 | 42 | 6 | -0.62 |
| Best branch per condition (hindsight) | Uniform Ens. | -0.30 | -3.02 | 48 | 28 | -1.26 |
| Best branch per condition (hindsight) | Tent | -0.77 | -28.99 | 36 | 26 | -4.34 |
| Best branch per condition (hindsight) | TTAT-batch (ours) | +0.20 | -3.69 | 43 | 7 | -0.69 |

## G. Computational cost

Measured at batch size 32 on condition gaussian_noise_s5 (single device, branches sequential).

| Operation | ms / image | ratio to Fixed forward |
|---|---|---|
| forward_p8 | 2.929 | 4.20x |
| forward_p16 | 0.697 | 1.00x |
| forward_p32 | 0.240 | 0.34x |
| forward_3_branches | 3.950 | 5.67x |
| tent_step | 2.198 | 3.15x |

## H. Hyper-parameters

```json
{
 "tau": 0.25,
 "ema_momentum": 0.99,
 "ttat_batch_val_acc": 53.338334461053215,
 "default_ttat_batch_val_acc": 52.7316669623057,
 "val_corruptions": [
  "speckle_noise",
  "spatter",
  "saturate"
 ],
 "val_severities": [
  3,
  5
 ],
 "ref_fixed_p16": 50.311667223771416,
 "ref_uniform_ensemble": 52.41499890883764,
 "tent_lr": 0.003,
 "tent_val_acc": 52.271666626135506
}
```

Hyper-parameters recorded in the shards: ['{"ema_momentum": 0.99, "tau": 0.25, "tent_lr": 0.003}']

## I. Numbers for the paper (auto-generated - verify against the tables above)

- standard-15 @ severity 5: TTAT-batch (ours) vs Fixed (p16): mean +2.56 pp over 15 conditions; better in 15, tied in 0, worse in 0; significantly better in 14, significantly worse in 0.
- standard-15 @ severity 5: TTAT-batch (ours) vs Fixed p8: mean +3.76 pp over 15 conditions; better in 10, tied in 0, worse in 5; significantly better in 9, significantly worse in 4.
- standard-15 @ severity 5: TTAT-batch (ours) vs Tent: mean +3.46 pp over 15 conditions; better in 7, tied in 0, worse in 8; significantly better in 4, significantly worse in 6.
- standard-15 @ severity 5: TTAT-batch (ours) vs Uniform Ens.: mean +0.40 pp over 15 conditions; better in 12, tied in 0, worse in 3; significantly better in 5, significantly worse in 1.
- all evaluated conditions: TTAT-batch (ours) vs Fixed (p16): mean +2.43 pp over 80 conditions; better in 80, tied in 0, worse in 0; significantly better in 79, significantly worse in 0.
- all evaluated conditions: TTAT-batch (ours) vs Fixed p8: mean +1.68 pp over 80 conditions; better in 38, tied in 0, worse in 42; significantly better in 33, significantly worse in 27.
- all evaluated conditions: TTAT-batch (ours) vs Tent: mean +0.97 pp over 80 conditions; better in 45, tied in 0, worse in 35; significantly better in 30, significantly worse in 26.
- all evaluated conditions: TTAT-batch (ours) vs Uniform Ens.: mean +0.50 pp over 80 conditions; better in 69, tied in 0, worse in 11; significantly better in 52, significantly worse in 4.
- Oracle: mean gain 7.79 pp; best branch differs from patch 8 in 22/80 conditions.

> If TTAT-batch is NOT clearly better than Tent and/or the Uniform Ensemble in these tables, the paper's claims must be rewritten to match - report what the data show.
