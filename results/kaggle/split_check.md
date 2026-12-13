# CSI-Bench split check

| split               |   official |   in_pool |   missing_from_pool |   extra_not_official |   invalid_dropped |   used |   used_% |   n_user |   n_environment |   n_device |   cls_jumping |   cls_running |   cls_seated-breathing |   cls_walking |   cls_wavinghand |   seen_user_% |   seen_environment_% |   seen_device_% |   id_overlap_train |
|:--------------------|-----------:|----------:|--------------------:|---------------------:|------------------:|-------:|---------:|---------:|----------------:|-----------:|--------------:|--------------:|-----------------------:|--------------:|-----------------:|--------------:|---------------------:|----------------:|-------------------:|
| train_id            |      21473 |     21473 |                   0 |                    0 |                 0 |  21473 |      100 |        6 |               6 |          8 |          2132 |          2857 |                   2663 |         10952 |             2869 |         nan   |                nan   |           nan   |                nan |
| val_id              |       4601 |      4601 |                   0 |                    0 |                 0 |   4601 |      100 |        6 |               6 |          8 |           450 |           608 |                    613 |          2290 |              640 |         100   |                100   |           100   |                  0 |
| test_id             |       4602 |      4602 |                   0 |                    0 |                 0 |   4602 |      100 |        6 |               6 |          8 |           432 |           609 |                    562 |          2388 |              611 |         100   |                100   |           100   |                  0 |
| test_cross_env      |       6650 |      6650 |                   0 |                    0 |                 0 |   6650 |      100 |        1 |               1 |         10 |           651 |           847 |                    860 |          3414 |              878 |         100   |                  0   |            83.4 |                  0 |
| test_cross_user     |      12109 |     12109 |                   0 |                    0 |                 0 |  12109 |      100 |        1 |               1 |         10 |          1086 |          1715 |                   1596 |          6118 |             1594 |           0   |                100   |            81.2 |                  0 |
| test_cross_device   |       9631 |      9631 |                   0 |                    0 |                 0 |   9631 |      100 |        7 |               7 |          2 |           890 |          1328 |                   1185 |          4899 |             1329 |          76.4 |                 88.5 |             0   |                  0 |
| test_cross_user_env |      18759 |     18759 |                   0 |                    0 |                 0 |  18759 |      100 |        2 |               2 |         10 |          1737 |          2562 |                   2456 |          9532 |             2472 |          35.4 |                 64.6 |            82   |                  0 |

## Class share per split (%)

| split               |   cls_jumping |   cls_running |   cls_seated-breathing |   cls_walking |   cls_wavinghand |
|:--------------------|--------------:|--------------:|-----------------------:|--------------:|-----------------:|
| train_id            |           9.9 |          13.3 |                   12.4 |          51   |             13.4 |
| val_id              |           9.8 |          13.2 |                   13.3 |          49.8 |             13.9 |
| test_id             |           9.4 |          13.2 |                   12.2 |          51.9 |             13.3 |
| test_cross_env      |           9.8 |          12.7 |                   12.9 |          51.3 |             13.2 |
| test_cross_user     |           9   |          14.2 |                   13.2 |          50.5 |             13.2 |
| test_cross_device   |           9.2 |          13.8 |                   12.3 |          50.9 |             13.8 |
| test_cross_user_env |           9.3 |          13.7 |                   13.1 |          50.8 |             13.2 |

## Verdict

CHECK:

  - test_cross_user_env: 35.4% of samples have a user seen in training

  - test_cross_user_env: 64.6% of samples have a environment seen in training
