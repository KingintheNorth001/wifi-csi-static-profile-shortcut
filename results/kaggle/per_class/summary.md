# CSI-Bench per-class F1 (%)

Mean over seeds (CNN_w8: 3 seeds; official-code ResNet-18: seed 42). OOD3 = mean of the three OOD splits.

| model                                | split        |   jumping |   running |   seated-breathing |   walking |   waving hand |   macro |
|:-------------------------------------|:-------------|----------:|----------:|-------------------:|----------:|--------------:|--------:|
| CNN_w8 global_z                      | ID           |      89.5 |      89.7 |               93.8 |      97.0 |          94.4 |    92.9 |
| CNN_w8 global_z                      | cross-device |      29.1 |      25.1 |               37.6 |      51.5 |          30.0 |    34.7 |
| CNN_w8 global_z                      | cross-env    |      10.6 |      14.5 |               36.5 |      56.8 |          19.9 |    27.7 |
| CNN_w8 global_z                      | cross-user   |      29.4 |      26.2 |               51.9 |      70.0 |          20.5 |    39.6 |
| CNN_w8 global_z                      | OOD3         |      23.0 |      21.9 |               42.0 |      59.5 |          23.5 |    34.0 |
| CNN_w8 sc_z                          | ID           |      70.0 |      71.4 |               83.8 |      86.1 |          79.1 |    78.1 |
| CNN_w8 sc_z                          | cross-device |      56.3 |      39.2 |               80.8 |      72.7 |          62.2 |    62.2 |
| CNN_w8 sc_z                          | cross-env    |      33.1 |      10.1 |               74.5 |      75.0 |          53.4 |    49.2 |
| CNN_w8 sc_z                          | cross-user   |      57.5 |      33.8 |               80.9 |      71.0 |          44.8 |    57.6 |
| CNN_w8 sc_z                          | OOD3         |      49.0 |      27.7 |               78.7 |      72.9 |          53.5 |    56.3 |
| CNN_w8 static_only                   | ID           |      88.2 |      90.4 |               94.3 |      97.0 |          94.4 |    92.9 |
| CNN_w8 static_only                   | cross-device |      15.6 |       6.9 |               13.8 |      55.6 |          21.5 |    22.7 |
| CNN_w8 static_only                   | cross-env    |      10.4 |      14.7 |               19.2 |      48.1 |          12.1 |    20.9 |
| CNN_w8 static_only                   | cross-user   |      14.3 |       9.0 |               14.8 |      69.6 |          17.1 |    25.0 |
| CNN_w8 static_only                   | OOD3         |      13.4 |      10.2 |               15.9 |      57.8 |          16.9 |    22.8 |
| ResNet-18 official_z (official code) | ID           |      96.7 |      97.5 |               99.2 |      99.7 |          98.8 |    98.4 |
| ResNet-18 official_z (official code) | cross-device |      12.9 |      16.7 |               39.8 |      40.4 |          15.1 |    25.0 |
| ResNet-18 official_z (official code) | cross-env    |       9.2 |      11.1 |               17.7 |      50.0 |          16.3 |    20.9 |
| ResNet-18 official_z (official code) | cross-user   |       9.8 |      11.0 |               28.9 |      67.1 |          17.7 |    26.9 |
| ResNet-18 official_z (official code) | OOD3         |      10.7 |      12.9 |               28.8 |      52.5 |          16.4 |    24.2 |
| ResNet-18 sc_z (official code)       | ID           |      72.3 |      71.6 |               90.5 |      90.7 |          81.3 |    81.3 |
| ResNet-18 sc_z (official code)       | cross-device |      44.5 |      26.7 |               80.1 |      73.6 |          45.0 |    54.0 |
| ResNet-18 sc_z (official code)       | cross-env    |      24.3 |       8.3 |               62.9 |      75.3 |          53.4 |    44.8 |
| ResNet-18 sc_z (official code)       | cross-user   |      41.1 |      17.3 |               81.8 |      74.6 |          33.7 |    49.7 |
| ResNet-18 sc_z (official code)       | OOD3         |      36.6 |      17.4 |               75.0 |      74.5 |          44.0 |    49.5 |

## Where OOD errors go (rows = true class, % of that class's OOD windows)

### CNN_w8 global_z

|                  |   jumping |   running |   seated-breathing |   walking |   waving hand |
|:-----------------|----------:|----------:|-------------------:|----------:|--------------:|
| jumping          |      27.3 |      17.1 |                4.2 |      46.1 |           5.3 |
| running          |      11.4 |      23.0 |                2.5 |      57.8 |           5.2 |
| seated-breathing |       1.3 |       1.5 |               39.7 |      27.5 |          30.0 |
| walking          |       9.2 |      13.7 |                5.9 |      62.9 |           8.3 |
| waving hand      |      11.4 |       9.6 |               14.6 |      40.9 |          23.6 |

### CNN_w8 sc_z

|                  |   jumping |   running |   seated-breathing |   walking |   waving hand |
|:-----------------|----------:|----------:|-------------------:|----------:|--------------:|
| jumping          |      67.0 |       8.9 |                1.6 |      17.9 |           4.6 |
| running          |      20.9 |      34.3 |                1.2 |      40.8 |           2.9 |
| seated-breathing |       1.4 |       0.7 |               80.2 |       4.1 |          13.5 |
| walking          |       9.5 |      16.3 |                2.3 |      68.4 |           3.5 |
| waving hand      |       8.9 |      14.6 |                9.8 |      18.3 |          48.5 |

### CNN_w8 static_only

|                  |   jumping |   running |   seated-breathing |   walking |   waving hand |
|:-----------------|----------:|----------:|-------------------:|----------:|--------------:|
| jumping          |      14.0 |       9.1 |               10.9 |      52.7 |          13.2 |
| running          |      11.9 |       7.6 |                3.9 |      63.8 |          12.8 |
| seated-breathing |       9.0 |      10.2 |               14.1 |      51.4 |          15.2 |
| walking          |       6.9 |       6.1 |                9.0 |      66.4 |          11.6 |
| waving hand      |      12.4 |      11.2 |                9.7 |      48.8 |          17.9 |

### ResNet-18 official_z (official code)

|                  |   jumping |   running |   seated-breathing |   walking |   waving hand |
|:-----------------|----------:|----------:|-------------------:|----------:|--------------:|
| jumping          |      12.1 |      30.6 |                2.8 |      47.2 |           7.3 |
| running          |      16.7 |      14.6 |                4.1 |      60.2 |           4.3 |
| seated-breathing |       5.9 |       7.9 |               31.1 |      42.5 |          12.7 |
| walking          |      12.4 |      16.6 |                8.1 |      57.1 |           5.8 |
| waving hand      |       5.9 |      20.5 |               16.4 |      44.3 |          12.8 |

### ResNet-18 sc_z (official code)

|                  |   jumping |   running |   seated-breathing |   walking |   waving hand |
|:-----------------|----------:|----------:|-------------------:|----------:|--------------:|
| jumping          |      41.9 |      10.4 |                0.2 |      41.7 |           5.9 |
| running          |      16.1 |      14.5 |                0.4 |      61.9 |           7.1 |
| seated-breathing |       1.9 |       0.7 |               65.7 |       5.7 |          26.0 |
| walking          |       6.7 |       6.2 |                0.4 |      80.2 |           6.4 |
| waving hand      |      10.5 |       7.7 |                1.9 |      36.4 |          43.5 |

