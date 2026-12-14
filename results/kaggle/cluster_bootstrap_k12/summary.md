# k12 cluster bootstrap (B = 2000)

    preds root: /kaggle/input/csi-har-preds
    k06: labels match pool split order = True; official json order = True
    k07: labels match pool split order = True; official json order = True
    k05: labels match pool split order = True; official json order = True
    k05_lrfix: labels match pool split order = True; official json order = True

## k06: center_only - sc_z (weighted-F1)
- test_id: window +3.05 [2.33, 3.76] p=0 (n=4602); recording +3.05 [2.06, 4.01] p=0 (n=980); condition +3.05 [1.89, 4.29] p=0 (n=340); context +3.05 [1.31, 4.65] p=0 (n=45)
- OOD3: window -1.95 [-2.35, -1.54] p=0 (n=28390); recording -1.95 [-3.46, -0.46] p=0.014 (n=839); condition -1.95 [-4.28, 0.21] p=0.08 (n=282); context -1.95 [-4.29, 0.00] p=0.051 (n=36)

## k06: first_diff - sc_z (weighted-F1)
- test_id: window +2.55 [1.76, 3.35] p=0 (n=4602); recording +2.55 [1.50, 3.56] p=0 (n=980); condition +2.55 [1.25, 3.87] p=0 (n=340); context +2.55 [0.75, 4.45] p=0.005 (n=45)
- OOD3: window -5.27 [-5.71, -4.82] p=0 (n=28390); recording -5.27 [-6.96, -3.55] p=0 (n=839); condition -5.27 [-8.11, -2.60] p=0 (n=282); context -5.27 [-8.08, -2.68] p=0 (n=36)

## k06: global_z - sc_z (weighted-F1)
- test_id: window +13.15 [12.30, 14.04] p=0 (n=4602); recording +13.15 [11.79, 14.56] p=0 (n=980); condition +13.15 [11.15, 15.25] p=0 (n=340); context +13.15 [9.51, 17.05] p=0 (n=45)
- OOD3: window -18.79 [-19.34, -18.26] p=0 (n=28390); recording -18.79 [-21.05, -16.45] p=0 (n=839); condition -18.79 [-22.54, -15.30] p=0 (n=282); context -18.79 [-23.46, -15.00] p=0 (n=36)

## k06: global_z_staticaug - sc_z (weighted-F1)
- test_id: window +7.60 [6.81, 8.35] p=0 (n=4602); recording +7.60 [6.53, 8.66] p=0 (n=980); condition +7.60 [6.35, 8.95] p=0 (n=340); context +7.60 [6.23, 9.01] p=0 (n=45)
- OOD3: window -11.91 [-12.42, -11.39] p=0 (n=28390); recording -11.91 [-14.28, -9.66] p=0 (n=839); condition -11.91 [-15.54, -8.34] p=0 (n=282); context -11.91 [-16.48, -8.32] p=0 (n=36)

## k06: highpass - sc_z (weighted-F1)
- test_id: window +2.49 [1.73, 3.24] p=0 (n=4602); recording +2.49 [1.56, 3.42] p=0 (n=980); condition +2.49 [1.40, 3.51] p=0 (n=340); context +2.49 [0.86, 4.01] p=0.001 (n=45)
- OOD3: window -5.35 [-5.76, -4.94] p=0 (n=28390); recording -5.35 [-6.86, -3.85] p=0 (n=839); condition -5.35 [-7.77, -3.04] p=0 (n=282); context -5.35 [-8.85, -2.45] p=0 (n=36)

## k06: sample_minmax - sc_z (weighted-F1)
- test_id: window +10.79 [9.98, 11.59] p=0 (n=4602); recording +10.79 [9.56, 12.02] p=0 (n=980); condition +10.79 [9.05, 12.57] p=0 (n=340); context +10.79 [8.14, 13.49] p=0 (n=45)
- OOD3: window -16.03 [-16.60, -15.49] p=0 (n=28390); recording -16.03 [-18.38, -13.85] p=0 (n=839); condition -16.03 [-20.03, -12.36] p=0 (n=282); context -16.03 [-20.88, -12.15] p=0 (n=36)

## k06: sc_minmax - sc_z (weighted-F1)
- test_id: window -3.50 [-4.23, -2.71] p=0 (n=4602); recording -3.50 [-4.44, -2.59] p=0 (n=980); condition -3.50 [-4.69, -2.29] p=0 (n=340); context -3.50 [-4.98, -2.15] p=0 (n=45)
- OOD3: window -1.89 [-2.26, -1.51] p=0 (n=28390); recording -1.89 [-2.96, -0.89] p=0.001 (n=839); condition -1.89 [-3.45, -0.34] p=0.013 (n=282); context -1.89 [-3.67, -0.17] p=0.029 (n=36)

## k06: scale_only - sc_z (weighted-F1)
- test_id: window +7.43 [6.58, 8.23] p=0 (n=4602); recording +7.43 [6.20, 8.60] p=0 (n=980); condition +7.43 [5.92, 8.83] p=0 (n=340); context +7.43 [5.72, 9.15] p=0 (n=45)
- OOD3: window -11.87 [-12.39, -11.37] p=0 (n=28390); recording -11.87 [-14.18, -9.53] p=0 (n=839); condition -11.87 [-15.55, -8.28] p=0 (n=282); context -11.87 [-16.68, -8.06] p=0 (n=36)

## k06: static_only - sc_z (weighted-F1)
- test_id: window +13.17 [12.13, 14.12] p=0 (n=4602); recording +13.17 [11.59, 14.84] p=0 (n=980); condition +13.17 [10.73, 15.73] p=0 (n=340); context +13.17 [8.69, 18.07] p=0 (n=45)
- OOD3: window -26.42 [-27.03, -25.80] p=0 (n=28390); recording -26.42 [-29.36, -23.52] p=0 (n=839); condition -26.42 [-31.24, -21.80] p=0 (n=282); context -26.42 [-31.80, -22.20] p=0 (n=36)

## k07: dual_poe_l0.5 - sc_z (weighted-F1)
- test_id: window +1.37 [0.12, 2.54] p=0.033 (n=4602); recording +1.37 [-0.16, 2.95] p=0.079 (n=980); condition +1.37 [-0.53, 3.11] p=0.147 (n=340); context +1.37 [-1.05, 3.60] p=0.297 (n=45)
- OOD3: window -7.61 [-8.26, -6.95] p=0 (n=28390); recording -7.61 [-9.71, -5.48] p=0 (n=839); condition -7.61 [-10.93, -4.41] p=0 (n=282); context -7.61 [-11.45, -4.31] p=0 (n=36)

## k07: dual_poe_l1 - sc_z (weighted-F1)
- test_id: window -47.18 [-48.85, -45.55] p=0 (n=4602); recording -47.18 [-50.04, -44.26] p=0 (n=980); condition -47.18 [-51.66, -42.77] p=0 (n=340); context -47.18 [-54.01, -41.04] p=0 (n=45)
- OOD3: window -29.84 [-30.60, -29.11] p=0 (n=28390); recording -29.84 [-32.94, -26.62] p=0 (n=839); condition -29.84 [-34.70, -24.90] p=0 (n=282); context -29.84 [-35.81, -25.00] p=0 (n=36)

## k07: dual_poe_l2 - sc_z (weighted-F1)
- test_id: window -66.50 [-68.03, -64.89] p=0 (n=4602); recording -66.50 [-69.33, -63.60] p=0 (n=980); condition -66.50 [-70.82, -61.94] p=0 (n=340); context -66.50 [-74.30, -58.14] p=0 (n=45)
- OOD3: window -53.89 [-54.57, -53.19] p=0 (n=28390); recording -53.89 [-56.46, -51.07] p=0 (n=839); condition -53.89 [-58.46, -49.06] p=0 (n=282); context -53.89 [-59.60, -48.85] p=0 (n=36)

## k07: dual - sc_z (weighted-F1)
- test_id: window +12.13 [11.00, 13.21] p=0 (n=4602); recording +12.13 [10.64, 13.61] p=0 (n=980); condition +12.13 [10.19, 14.15] p=0 (n=340); context +12.13 [9.16, 15.27] p=0 (n=45)
- OOD3: window -8.51 [-9.20, -7.85] p=0 (n=28390); recording -8.51 [-11.13, -5.95] p=0 (n=839); condition -8.51 [-12.64, -4.61] p=0 (n=282); context -8.51 [-12.28, -5.36] p=0 (n=36)

## k07: global_z_poe - sc_z (weighted-F1)
- test_id: window -45.21 [-46.91, -43.44] p=0 (n=4602); recording -45.21 [-48.54, -42.15] p=0 (n=980); condition -45.21 [-50.11, -40.60] p=0 (n=340); context -45.21 [-55.01, -36.49] p=0 (n=45)
- OOD3: window -37.53 [-38.32, -36.77] p=0 (n=28390); recording -37.53 [-40.93, -34.22] p=0 (n=839); condition -37.53 [-42.79, -32.15] p=0 (n=282); context -37.53 [-46.40, -30.40] p=0 (n=36)

## k05: resnet18_official_z - resnet18_sc_z (weighted-F1)
- test_id: window +29.60 [28.05, 31.11] p=0 (n=4602); recording +29.60 [27.11, 32.32] p=0 (n=980); condition +29.60 [25.55, 33.95] p=0 (n=340); context +29.60 [26.11, 33.55] p=0 (n=45)
- OOD3: window -18.90 [-19.64, -18.19] p=0 (n=28390); recording -18.90 [-21.91, -15.77] p=0 (n=839); condition -18.90 [-24.12, -13.93] p=0 (n=282); context -18.90 [-23.81, -14.74] p=0 (n=36)

## k05: transformer_official_z - transformer_sc_z (weighted-F1)
- test_id: window +16.38 [15.09, 17.64] p=0 (n=4602); recording +16.38 [14.61, 18.13] p=0 (n=980); condition +16.38 [14.08, 18.71] p=0 (n=340); context +16.38 [13.73, 19.45] p=0 (n=45)
- OOD3: window -14.28 [-15.00, -13.58] p=0 (n=28390); recording -14.28 [-17.47, -11.18] p=0 (n=839); condition -14.28 [-19.15, -9.67] p=0 (n=282); context -14.28 [-19.43, -10.32] p=0 (n=36)

## k05: vit_official_z - vit_sc_z (weighted-F1)
- test_id: window +32.04 [30.51, 33.58] p=0 (n=4602); recording +32.04 [29.70, 34.51] p=0 (n=980); condition +32.04 [27.81, 36.31] p=0 (n=340); context +32.04 [28.55, 35.86] p=0 (n=45)
- OOD3: window -12.78 [-13.46, -12.10] p=0 (n=28390); recording -12.78 [-15.46, -10.19] p=0 (n=839); condition -12.78 [-17.53, -8.45] p=0 (n=282); context -12.78 [-18.59, -8.71] p=0 (n=36)

## k05_lrfix: resnet18_official_z - resnet18_sc_z (weighted-F1)
- test_id: window +13.77 [12.76, 14.79] p=0 (n=4602); recording +13.77 [12.21, 15.30] p=0 (n=980); condition +13.77 [11.39, 16.44] p=0 (n=340); context +13.77 [10.09, 18.29] p=0 (n=45)
- OOD3: window -23.92 [-24.61, -23.22] p=0 (n=28390); recording -23.92 [-26.85, -20.92] p=0 (n=839); condition -23.92 [-28.89, -19.19] p=0 (n=282); context -23.92 [-28.32, -20.54] p=0 (n=36)

## k06: static_only / global_z (weighted-F1)
- test_id: window +1.00 [0.99, 1.01] p=0.926 (n=4602); recording +1.00 [0.99, 1.01] p=0.965 (n=980); condition +1.00 [0.99, 1.01] p=0.936 (n=340); context +1.00 [0.99, 1.01] p=0.985 (n=45)

Median CI width, condition-level / window-level: diff 5.9x, spsi 1.7x
