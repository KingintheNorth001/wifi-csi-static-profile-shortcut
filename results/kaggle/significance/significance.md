# CSI-Bench significance tests

n = 3 seeds per model (ours). Published values are single numbers, treated as fixed. Holm-Bonferroni within each family. With n=3 (df=2) the t-tests are conservative.

## A1. CNN_w8_robust vs published (weighted-F1)

| b                     | split        |   mean_a | ci95_a         |   mean_b |   diff |      p |   p_holm | sig_0.05   |
|:----------------------|:-------------|---------:|:---------------|---------:|-------:|-------:|---------:|:-----------|
| CSI-Bench ViT         | Cross-device |    68.15 | [64.95, 71.35] |    63.65 |   4.5  | 0.0263 |   0.1018 | False      |
| CSI-Bench ViT         | Cross-env    |    59.8  | [57.56, 62.04] |    51.86 |   7.94 | 0.0043 |   0.0659 | False      |
| CSI-Bench ViT         | Cross-user   |    62.47 | [60.09, 64.85] |    51.48 |  10.99 | 0.0025 |   0.0659 | False      |
| CSI-Bench ViT         | OOD3         |    63.47 | [61.73, 65.21] |    55.66 |   7.81 | 0.0027 |   0.0659 | False      |
| CSI-Bench ResNet-18   | Cross-device |    68.15 | [64.95, 71.35] |    63.57 |   4.58 | 0.0254 |   0.1018 | False      |
| CSI-Bench ResNet-18   | Cross-env    |    59.8  | [57.56, 62.04] |    50.9  |   8.9  | 0.0034 |   0.0659 | False      |
| CSI-Bench ResNet-18   | Cross-user   |    62.47 | [60.09, 64.85] |    52.07 |  10.4  | 0.0028 |   0.0659 | False      |
| CSI-Bench ResNet-18   | OOD3         |    63.47 | [61.73, 65.21] |    55.51 |   7.96 | 0.0026 |   0.0659 | False      |
| CSI-Bench Transformer | Cross-device |    68.15 | [64.95, 71.35] |    57.8  |  10.35 | 0.0051 |   0.0659 | False      |
| CSI-Bench Transformer | Cross-env    |    59.8  | [57.56, 62.04] |    47.17 |  12.63 | 0.0017 |   0.0541 | False      |
| CSI-Bench Transformer | Cross-user   |    62.47 | [60.09, 64.85] |    46.67 |  15.8  | 0.0012 |   0.043  | True       |
| CSI-Bench Transformer | OOD3         |    63.47 | [61.73, 65.21] |    50.55 |  12.92 | 0.001  |   0.0371 | True       |
| Graph (Sensors 2026)  | Cross-device |    68.15 | [64.95, 71.35] |    50.16 |  17.99 | 0.0017 |   0.0541 | False      |
| Graph (Sensors 2026)  | Cross-env    |    59.8  | [57.56, 62.04] |    44.08 |  15.72 | 0.0011 |   0.0393 | True       |
| Graph (Sensors 2026)  | Cross-user   |    62.47 | [60.09, 64.85] |    52.19 |  10.28 | 0.0029 |   0.0659 | False      |
| Graph (Sensors 2026)  | OOD3         |    63.47 | [61.73, 65.21] |    48.81 |  14.66 | 0.0008 |   0.0302 | True       |

## A2. sc_z vs global_z (re-implemented ResNet-18 / Transformer / ViT)

| a                | b                    | split        |   mean_a |   mean_b |   diff |        t |      p |   p_holm | sig_0.05   |
|:-----------------|:---------------------|:-------------|---------:|---------:|-------:|---------:|-------:|---------:|:-----------|
| ResNet18|sc_z    | ResNet18|global_z    | Cross-device |    63.79 |    35.45 |  28.34 |  77.6123 | 0      |   0      | True       |
| ResNet18|sc_z    | ResNet18|global_z    | Cross-env    |    57.7  |    35.98 |  21.72 |  46.6119 | 0      |   0.0001 | True       |
| ResNet18|sc_z    | ResNet18|global_z    | Cross-user   |    62.6  |    42.11 |  20.49 |  17.628  | 0.002  |   0.0178 | True       |
| ResNet18|sc_z    | ResNet18|global_z    | OOD3         |    61.36 |    37.85 |  23.51 |  65.4235 | 0      |   0.0002 | True       |
| ResNet18|sc_z    | ResNet18|global_z    | ID           |    87.7  |    98.17 | -10.47 | -48.9945 | 0      |   0      | True       |
| Transformer|sc_z | Transformer|global_z | Cross-device |    50.84 |    39.56 |  11.28 |   6.4499 | 0.0218 |   0.0404 | True       |
| Transformer|sc_z | Transformer|global_z | Cross-env    |    47.57 |    37.45 |  10.12 |  12.2349 | 0.0058 |   0.0352 | True       |
| Transformer|sc_z | Transformer|global_z | Cross-user   |    49.72 |    44.83 |   4.89 |   6.3489 | 0.0039 |   0.0315 | True       |
| Transformer|sc_z | Transformer|global_z | OOD3         |    49.38 |    40.62 |   8.76 |  13.614  | 0.005  |   0.0352 | True       |
| Transformer|sc_z | Transformer|global_z | ID           |    76.15 |    93.72 | -17.57 | -81.2753 | 0      |   0      | True       |
| ViT|sc_z         | ViT|global_z         | Cross-device |    58.28 |    42.87 |  15.41 |   8.3045 | 0.0135 |   0.0404 | True       |
| ViT|sc_z         | ViT|global_z         | Cross-env    |    53.15 |    37.43 |  15.72 |   9.7114 | 0.007  |   0.0352 | True       |
| ViT|sc_z         | ViT|global_z         | Cross-user   |    56.16 |    48.85 |   7.31 |   6.4421 | 0.0184 |   0.0404 | True       |
| ViT|sc_z         | ViT|global_z         | OOD3         |    55.86 |    43.05 |  12.81 |  10.5079 | 0.0088 |   0.0354 | True       |
| ViT|sc_z         | ViT|global_z         | ID           |    69.48 |    92.88 | -23.4  | -68.0624 | 0      |   0      | True       |
| ResNet18|sc_z    | ResNet18|global_z    | Cross-device |    57.24 |    25.09 |  32.15 |  40.8382 | 0.0001 |   0.0015 | True       |
| ResNet18|sc_z    | ResNet18|global_z    | Cross-env    |    45    |    21.66 |  23.34 |  18.3293 | 0.0002 |   0.0024 | True       |
| ResNet18|sc_z    | ResNet18|global_z    | Cross-user   |    54.82 |    26.49 |  28.33 |  15.1179 | 0.0031 |   0.0278 | True       |
| ResNet18|sc_z    | ResNet18|global_z    | OOD3         |    52.35 |    24.41 |  27.94 |  23.5286 | 0.001  |   0.0102 | True       |
| ResNet18|sc_z    | ResNet18|global_z    | ID           |    84.89 |    97.36 | -12.47 | -37.9333 | 0      |   0.0003 | True       |
| Transformer|sc_z | Transformer|global_z | Cross-device |    41.38 |    29.67 |  11.71 |   4.7489 | 0.0386 |   0.044  | True       |
| Transformer|sc_z | Transformer|global_z | Cross-env    |    34.47 |    27.16 |   7.31 |   8.9315 | 0.0073 |   0.044  | True       |
| Transformer|sc_z | Transformer|global_z | Cross-user   |    38.63 |    29.32 |   9.31 |   8.2975 | 0.0051 |   0.0408 | True       |
| Transformer|sc_z | Transformer|global_z | OOD3         |    38.16 |    28.72 |   9.44 |  10.0995 | 0.009  |   0.044  | True       |
| Transformer|sc_z | Transformer|global_z | ID           |    70.59 |    91.4  | -20.81 | -76.672  | 0      |   0      | True       |
| ViT|sc_z         | ViT|global_z         | Cross-device |    50.92 |    33.05 |  17.87 |  10.1374 | 0.0095 |   0.044  | True       |
| ViT|sc_z         | ViT|global_z         | Cross-env    |    41.95 |    22.57 |  19.38 |  11.2885 | 0.0052 |   0.0408 | True       |
| ViT|sc_z         | ViT|global_z         | Cross-user   |    47.69 |    34.67 |  13.02 |   6.7871 | 0.0202 |   0.044  | True       |
| ViT|sc_z         | ViT|global_z         | OOD3         |    46.85 |    30.1  |  16.75 |  11.1346 | 0.0077 |   0.044  | True       |
| ViT|sc_z         | ViT|global_z         | ID           |    63.17 |    90.5  | -27.33 | -79.7411 | 0      |   0      | True       |

## A3. CNN_w8_robust vs strong architectures with sc_z (weighted-F1)

| a             | b                | split        |   mean_a |   mean_b |   diff |       t |      p |   p_holm | sig_0.05   |
|:--------------|:-----------------|:-------------|---------:|---------:|-------:|--------:|-------:|---------:|:-----------|
| CNN_w8_robust | ResNet18|sc_z    | Cross-device |    68.15 |    63.79 |   4.36 |  5.6386 | 0.0215 |   0.086  | False      |
| CNN_w8_robust | ResNet18|sc_z    | Cross-env    |    59.8  |    57.7  |   2.1  |  3.2418 | 0.0354 |   0.086  | False      |
| CNN_w8_robust | ResNet18|sc_z    | Cross-user   |    62.47 |    62.6  |  -0.13 | -0.2115 | 0.8466 |   0.8466 | False      |
| CNN_w8_robust | ResNet18|sc_z    | OOD3         |    63.47 |    61.36 |   2.11 |  4.9167 | 0.0243 |   0.086  | False      |
| CNN_w8_robust | Transformer|sc_z | Cross-device |    68.15 |    50.84 |  17.31 | 22.4742 | 0.001  |   0.0091 | True       |
| CNN_w8_robust | Transformer|sc_z | Cross-env    |    59.8  |    47.57 |  12.23 | 23.0291 | 0.0012 |   0.0097 | True       |
| CNN_w8_robust | Transformer|sc_z | Cross-user   |    62.47 |    49.72 |  12.75 | 17.5816 | 0.0001 |   0.0009 | True       |
| CNN_w8_robust | Transformer|sc_z | OOD3         |    63.47 |    49.38 |  14.09 | 34.5133 | 0.0007 |   0.0073 | True       |
| CNN_w8_robust | ViT|sc_z         | Cross-device |    68.15 |    58.28 |   9.87 | 12.9078 | 0.004  |   0.0198 | True       |
| CNN_w8_robust | ViT|sc_z         | Cross-env    |    59.8  |    53.15 |   6.65 | 10.2111 | 0.0007 |   0.0074 | True       |
| CNN_w8_robust | ViT|sc_z         | Cross-user   |    62.47 |    56.16 |   6.31 | 10.4301 | 0.0028 |   0.0177 | True       |
| CNN_w8_robust | ViT|sc_z         | OOD3         |    63.47 |    55.86 |   7.61 | 18.7081 | 0.0025 |   0.0177 | True       |

Full table incl. accuracy, CNN_w8, CNN_w32: `tests_summary_stats.csv`.

## B. Bootstrap

Not run: no per-sample predictions found. Download `rescore_metrics/preds/` and `strong_baselines_scz/preds/` from the Kaggle output into `results/kaggle/` and rerun this script.
