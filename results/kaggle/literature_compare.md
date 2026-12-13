# Our CSI-Bench models vs published results

Compare rows with the SAME metric only. 'f1 (paper)' = the F1 reported by the CSI-Bench paper (check there whether it is macro or weighted). OOD3 = mean(cross-device, cross-env, cross-user).

| model                                          | metric      | ID           | Cross-device   | Cross-env    | Cross-user   | OOD3         |
|:-----------------------------------------------|:------------|:-------------|:---------------|:-------------|:-------------|:-------------|
| OURS CNN_w8_robust                             | weighted_f1 | 79.95 ± 0.44 | 68.15 ± 1.29   | 59.80 ± 0.90 | 62.47 ± 0.96 | 63.47 ± 0.70 |
| OURS CNN_w8                                    | weighted_f1 | 81.50 ± 0.30 | 66.30 ± 0.88   | 61.39 ± 1.63 | 60.89 ± 0.91 | 62.86 ± 0.58 |
| OURS CNN_w32                                   | weighted_f1 | 90.69 ± 0.51 | 68.03 ± 0.84   | 61.29 ± 1.53 | 65.41 ± 0.45 | 64.91 ± 0.66 |
| OURS ERM|sc_z                                  | weighted_f1 | 78.95 ± 1.02 | 67.01 ± 0.69   | 60.48 ± 0.55 | 60.96 ± 0.28 | 62.82 ± 0.20 |
| OURS A_globalz_meangate                        | weighted_f1 | 96.67 ± 0.07 | 34.05 ± 1.22   | 33.77 ± 1.86 | 45.19 ± 1.38 | 37.67 ± 0.20 |
| OURS C_scz_motiongate_timeaug                  | weighted_f1 | 82.86 ± 1.67 | 54.74 ± 0.80   | 55.21 ± 1.14 | 54.79 ± 1.25 | 54.92 ± 0.80 |
| OURS CNN_w8_robust                             | macro_f1    | 76.16 ± 0.71 | 64.41 ± 0.89   | 49.11 ± 0.84 | 56.05 ± 1.06 | 56.52 ± 0.29 |
| OURS CNN_w8                                    | macro_f1    | 78.10 ± 0.33 | 62.08 ± 0.48   | 51.04 ± 1.72 | 55.27 ± 1.76 | 56.13 ± 0.16 |
| OURS CNN_w32                                   | macro_f1    | 88.38 ± 0.62 | 63.21 ± 0.68   | 50.11 ± 1.52 | 58.79 ± 0.46 | 57.37 ± 0.43 |
| OURS ERM|sc_z                                  | macro_f1    | 75.29 ± 1.44 | 62.84 ± 2.00   | 50.34 ± 0.23 | 54.75 ± 0.89 | 55.98 ± 0.95 |
| OURS A_globalz_meangate                        | macro_f1    | 95.42 ± 0.02 | 25.92 ± 1.63   | 23.28 ± 0.42 | 30.14 ± 2.75 | 26.45 ± 1.31 |
| OURS C_scz_motiongate_timeaug                  | macro_f1    | 79.60 ± 1.46 | 47.79 ± 0.97   | 44.60 ± 1.28 | 45.72 ± 0.97 | 46.04 ± 0.18 |
| OURS CNN_w8_robust                             | acc         | 79.61 ± 0.34 | 67.92 ± 1.97   | 60.83 ± 1.84 | 62.45 ± 1.28 | 63.73 ± 1.46 |
| OURS CNN_w8                                    | acc         | 81.23 ± 0.29 | 65.66 ± 0.99   | 62.01 ± 1.92 | 60.35 ± 0.77 | 62.67 ± 0.77 |
| OURS CNN_w32                                   | acc         | 90.65 ± 0.52 | 67.94 ± 1.09   | 63.63 ± 2.39 | 66.29 ± 0.75 | 65.95 ± 1.24 |
| OURS ERM|sc_z                                  | acc         | 78.53 ± 0.97 | 66.33 ± 0.75   | 61.02 ± 0.58 | 60.29 ± 0.44 | 62.55 ± 0.15 |
| OURS A_globalz_meangate                        | acc         | 96.67 ± 0.06 | 32.92 ± 1.40   | 32.63 ± 2.80 | 48.63 ± 0.88 | 38.06 ± 0.83 |
| OURS C_scz_motiongate_timeaug                  | acc         | 82.62 ± 1.94 | 55.25 ± 1.58   | 56.30 ± 2.73 | 55.77 ± 1.62 | 55.78 ± 1.76 |
| Multiresolution Multiplex Graph (Sensors 2026) | weighted_f1 | 95.96        | 50.16          | 44.08        | 52.19        | 48.81        |
| CSI-Bench Transformer (NeurIPS 2025)           | f1 (paper)  | 75.49        | 57.8           | 47.17        | 46.67        | 50.55        |
| CSI-Bench ViT (NeurIPS 2025)                   | f1 (paper)  | nan          | 63.65          | 51.86        | 51.48        | 55.66        |
| CSI-Bench ResNet-18 (NeurIPS 2025)             | f1 (paper)  | nan          | 63.57          | 50.9         | 52.07        | 55.51        |
| CSI-Bench Transformer (NeurIPS 2025)           | acc         | 75.4         | 61.82          | 54.92        | 54.72        | 57.15        |
| CSI-Bench ViT (NeurIPS 2025)                   | acc         | nan          | 66.33          | 58.87        | 59.0         | 61.4         |
| CSI-Bench ResNet-18 (NeurIPS 2025)             | acc         | nan          | 66.21          | 57.98        | 59.24        | 61.14        |

## Notes

- none
