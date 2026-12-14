# MM-Fi per-class results (sequence level, 3 seeds)

## t1 same recording | CNN_w8 global_z: macro-F1 41.2; classes with F1 = 0: 0/27
- hardest: A22 kicking_toward_left 12.0; A01 stretching_relaxing 15.0; A21 throwing_toward_right 20.4
- easiest: A11 limb_extension_both 60.1; A26 jumping_up 61.0; A09 lunge_toward_left_front 66.8
- most confused (true -> pred, count over seeds): A02 chest_expansion_h -> A03 chest_expansion_v (22); A17 waving_left_hand -> A18 waving_right_hand (21); A22 kicking_toward_left -> A16 lunge_toward_right_side (20)

## t1 unseen recording | CNN_w8 global_z: macro-F1 15.1; classes with F1 = 0: 2/27
- hardest: A07 limb_extension_left 0.0; A21 throwing_toward_right 0.0; A13 raising_left_hand 4.4
- easiest: A16 lunge_toward_right_side 28.8; A15 lunge_toward_left_side 37.9; A26 jumping_up 49.9
- most confused (true -> pred, count over seeds): A16 lunge_toward_right_side -> A15 lunge_toward_left_side (11); A15 lunge_toward_left_side -> A16 lunge_toward_right_side (9); A09 lunge_toward_left_front -> A25 body_extension_right (8)

## t1 unseen room | CNN_w8 global_z: macro-F1 9.3; classes with F1 = 0: 7/27
- hardest: A21 throwing_toward_right 0.0; A27 bowing 0.0; A25 body_extension_right 0.0
- easiest: A16 lunge_toward_right_side 26.3; A24 body_extension_left 29.0; A09 lunge_toward_left_front 31.0
- most confused (true -> pred, count over seeds): A22 kicking_toward_left -> A26 jumping_up (14); A05 twist_right -> A06 mark_time (14); A01 stretching_relaxing -> A06 mark_time (13)

## t1 same recording | CNN_w8 sc_z: macro-F1 23.9; classes with F1 = 0: 0/27
- hardest: A13 raising_left_hand 4.6; A22 kicking_toward_left 6.8; A12 squat 9.6
- easiest: A06 mark_time 35.5; A09 lunge_toward_left_front 42.2; A26 jumping_up 65.2
- most confused (true -> pred, count over seeds): A03 chest_expansion_v -> A02 chest_expansion_h (24); A10 lunge_toward_right_front -> A09 lunge_toward_left_front (23); A05 twist_right -> A04 twist_left (22)

## t1 unseen recording | CNN_w8 sc_z: macro-F1 22.4; classes with F1 = 0: 1/27
- hardest: A08 limb_extension_right 0.0; A10 lunge_toward_right_front 4.8; A12 squat 5.1
- easiest: A02 chest_expansion_h 43.3; A26 jumping_up 46.0; A01 stretching_relaxing 57.1
- most confused (true -> pred, count over seeds): A05 twist_right -> A04 twist_left (9); A03 chest_expansion_v -> A02 chest_expansion_h (8); A16 lunge_toward_right_side -> A15 lunge_toward_left_side (8)

## t1 unseen room | CNN_w8 sc_z: macro-F1 15.2; classes with F1 = 0: 2/27
- hardest: A10 lunge_toward_right_front 0.0; A21 throwing_toward_right 0.0; A25 body_extension_right 1.9
- easiest: A26 jumping_up 39.5; A02 chest_expansion_h 42.8; A11 limb_extension_both 43.1
- most confused (true -> pred, count over seeds): A17 waving_left_hand -> A18 waving_right_hand (13); A15 lunge_toward_left_side -> A16 lunge_toward_right_side (12); A06 mark_time -> A26 jumping_up (12)

## t1 same recording | CNN_w8_robust sc_z: macro-F1 29.1; classes with F1 = 0: 0/27
- hardest: A23 kicking_toward_right 12.6; A24 body_extension_left 12.7; A13 raising_left_hand 12.8
- easiest: A06 mark_time 36.6; A09 lunge_toward_left_front 43.0; A26 jumping_up 72.5
- most confused (true -> pred, count over seeds): A05 twist_right -> A04 twist_left (24); A10 lunge_toward_right_front -> A09 lunge_toward_left_front (22); A18 waving_right_hand -> A17 waving_left_hand (22)

## t1 unseen recording | CNN_w8_robust sc_z: macro-F1 23.7; classes with F1 = 0: 1/27
- hardest: A10 lunge_toward_right_front 0.0; A20 throwing_toward_left 5.6; A13 raising_left_hand 6.7
- easiest: A01 stretching_relaxing 50.6; A26 jumping_up 52.0; A16 lunge_toward_right_side 52.3
- most confused (true -> pred, count over seeds): A18 waving_right_hand -> A17 waving_left_hand (10); A10 lunge_toward_right_front -> A09 lunge_toward_left_front (10); A09 lunge_toward_left_front -> A25 body_extension_right (9)

## t1 unseen room | CNN_w8_robust sc_z: macro-F1 16.2; classes with F1 = 0: 3/27
- hardest: A14 raising_right_hand 0.0; A23 kicking_toward_right 0.0; A25 body_extension_right 0.0
- easiest: A16 lunge_toward_right_side 42.7; A26 jumping_up 42.7; A11 limb_extension_both 47.2
- most confused (true -> pred, count over seeds): A17 waving_left_hand -> A18 waving_right_hand (18); A15 lunge_toward_left_side -> A16 lunge_toward_right_side (13); A06 mark_time -> A26 jumping_up (12)

## t1 same recording | ResNet-18 global_z: macro-F1 89.5; classes with F1 = 0: 0/27
- hardest: A01 stretching_relaxing 78.0; A06 mark_time 79.8; A23 kicking_toward_right 80.0
- easiest: A11 limb_extension_both 96.8; A27 bowing 97.2; A09 lunge_toward_left_front 97.8
- most confused (true -> pred, count over seeds): A03 chest_expansion_v -> A02 chest_expansion_h (9); A18 waving_right_hand -> A17 waving_left_hand (7); A22 kicking_toward_left -> A16 lunge_toward_right_side (6)

## t1 unseen recording | ResNet-18 global_z: macro-F1 13.3; classes with F1 = 0: 10/27
- hardest: A04 twist_left 0.0; A03 chest_expansion_v 0.0; A07 limb_extension_left 0.0
- easiest: A12 squat 41.0; A15 lunge_toward_left_side 42.8; A22 kicking_toward_left 43.5
- most confused (true -> pred, count over seeds): A14 raising_right_hand -> A13 raising_left_hand (12); A09 lunge_toward_left_front -> A10 lunge_toward_right_front (10); A07 limb_extension_left -> A08 limb_extension_right (9)

## t1 unseen room | ResNet-18 global_z: macro-F1 8.0; classes with F1 = 0: 7/27
- hardest: A04 twist_left 0.0; A12 squat 0.0; A14 raising_right_hand 0.0
- easiest: A10 lunge_toward_right_front 25.8; A26 jumping_up 26.2; A11 limb_extension_both 27.4
- most confused (true -> pred, count over seeds): A22 kicking_toward_left -> A26 jumping_up (12); A20 throwing_toward_left -> A26 jumping_up (10); A06 mark_time -> A26 jumping_up (9)

## t1 same recording | ResNet-18 sc_z: macro-F1 61.6; classes with F1 = 0: 0/27
- hardest: A13 raising_left_hand 42.4; A08 limb_extension_right 44.1; A18 waving_right_hand 44.9
- easiest: A10 lunge_toward_right_front 78.3; A12 squat 81.7; A09 lunge_toward_left_front 87.0
- most confused (true -> pred, count over seeds): A03 chest_expansion_v -> A02 chest_expansion_h (15); A06 mark_time -> A26 jumping_up (14); A18 waving_right_hand -> A17 waving_left_hand (12)

## t1 unseen recording | ResNet-18 sc_z: macro-F1 20.8; classes with F1 = 0: 2/27
- hardest: A08 limb_extension_right 0.0; A09 lunge_toward_left_front 0.0; A23 kicking_toward_right 4.4
- easiest: A03 chest_expansion_v 40.8; A26 jumping_up 53.5; A01 stretching_relaxing 75.4
- most confused (true -> pred, count over seeds): A16 lunge_toward_right_side -> A15 lunge_toward_left_side (9); A02 chest_expansion_h -> A03 chest_expansion_v (8); A18 waving_right_hand -> A17 waving_left_hand (7)

## t1 unseen room | ResNet-18 sc_z: macro-F1 11.6; classes with F1 = 0: 7/27
- hardest: A04 twist_left 0.0; A09 lunge_toward_left_front 0.0; A15 lunge_toward_left_side 0.0
- easiest: A03 chest_expansion_v 24.6; A26 jumping_up 29.3; A11 limb_extension_both 30.1
- most confused (true -> pred, count over seeds): A06 mark_time -> A26 jumping_up (15); A02 chest_expansion_h -> A03 chest_expansion_v (14); A22 kicking_toward_left -> A26 jumping_up (11)

## S1 official | CNN_w8 global_z: macro-F1 10.6; classes with F1 = 0: 7/27
- hardest: A01 stretching_relaxing 0.0; A07 limb_extension_left 0.0; A13 raising_left_hand 0.0
- easiest: A16 lunge_toward_right_side 35.2; A15 lunge_toward_left_side 40.7; A26 jumping_up 43.2
- most confused (true -> pred, count over seeds): A10 lunge_toward_right_front -> A09 lunge_toward_left_front (14); A22 kicking_toward_left -> A16 lunge_toward_right_side (10); A01 stretching_relaxing -> A06 mark_time (9)

## S1 official | CNN_w8 sc_z: macro-F1 20.1; classes with F1 = 0: 1/27
- hardest: A25 body_extension_right 0.0; A22 kicking_toward_left 3.5; A13 raising_left_hand 5.1
- easiest: A01 stretching_relaxing 39.8; A11 limb_extension_both 43.3; A26 jumping_up 49.6
- most confused (true -> pred, count over seeds): A10 lunge_toward_right_front -> A09 lunge_toward_left_front (15); A17 waving_left_hand -> A18 waving_right_hand (10); A18 waving_right_hand -> A17 waving_left_hand (9)

## S1 official | CNN_w8_robust sc_z: macro-F1 21.2; classes with F1 = 0: 0/27
- hardest: A20 throwing_toward_left 3.2; A13 raising_left_hand 4.4; A25 body_extension_right 6.1
- easiest: A01 stretching_relaxing 38.9; A11 limb_extension_both 53.7; A26 jumping_up 56.1
- most confused (true -> pred, count over seeds): A10 lunge_toward_right_front -> A09 lunge_toward_left_front (14); A18 waving_right_hand -> A17 waving_left_hand (10); A17 waving_left_hand -> A18 waving_right_hand (9)

## S1 official | ResNet-18 global_z: macro-F1 7.6; classes with F1 = 0: 8/27
- hardest: A02 chest_expansion_h 0.0; A03 chest_expansion_v 0.0; A04 twist_left 0.0
- easiest: A15 lunge_toward_left_side 20.7; A19 picking_up_things 20.9; A26 jumping_up 21.1
- most confused (true -> pred, count over seeds): A22 kicking_toward_left -> A16 lunge_toward_right_side (12); A21 throwing_toward_right -> A16 lunge_toward_right_side (9); A14 raising_right_hand -> A13 raising_left_hand (8)

## S1 official | ResNet-18 sc_z: macro-F1 19.1; classes with F1 = 0: 2/27
- hardest: A08 limb_extension_right 0.0; A14 raising_right_hand 0.0; A04 twist_left 3.2
- easiest: A12 squat 40.1; A02 chest_expansion_h 42.1; A01 stretching_relaxing 65.2
- most confused (true -> pred, count over seeds): A18 waving_right_hand -> A17 waving_left_hand (13); A17 waving_left_hand -> A18 waving_right_hand (10); A21 throwing_toward_right -> A16 lunge_toward_right_side (9)

## S2 official | CNN_w8 global_z: macro-F1 16.0; classes with F1 = 0: 3/27
- hardest: A13 raising_left_hand 0.0; A12 squat 0.0; A21 throwing_toward_right 0.0
- easiest: A06 mark_time 30.7; A27 bowing 41.7; A26 jumping_up 54.5
- most confused (true -> pred, count over seeds): A10 lunge_toward_right_front -> A09 lunge_toward_left_front (9); A15 lunge_toward_left_side -> A16 lunge_toward_right_side (8); A18 waving_right_hand -> A17 waving_left_hand (7)

## S2 official | CNN_w8 sc_z: macro-F1 20.2; classes with F1 = 0: 3/27
- hardest: A13 raising_left_hand 0.0; A23 kicking_toward_right 0.0; A21 throwing_toward_right 0.0
- easiest: A06 mark_time 37.1; A26 jumping_up 45.2; A11 limb_extension_both 46.7
- most confused (true -> pred, count over seeds): A07 limb_extension_left -> A02 chest_expansion_h (10); A21 throwing_toward_right -> A10 lunge_toward_right_front (9); A13 raising_left_hand -> A14 raising_right_hand (9)

## S2 official | CNN_w8_robust sc_z: macro-F1 21.2; classes with F1 = 0: 0/27
- hardest: A25 body_extension_right 3.3; A21 throwing_toward_right 3.5; A24 body_extension_left 3.9
- easiest: A05 twist_right 35.1; A26 jumping_up 43.6; A11 limb_extension_both 53.4
- most confused (true -> pred, count over seeds): A26 jumping_up -> A06 mark_time (12); A03 chest_expansion_v -> A06 mark_time (10); A17 waving_left_hand -> A18 waving_right_hand (10)

## S2 official | ResNet-18 global_z: macro-F1 16.0; classes with F1 = 0: 3/27
- hardest: A03 chest_expansion_v 0.0; A05 twist_right 0.0; A21 throwing_toward_right 0.0
- easiest: A15 lunge_toward_left_side 33.3; A16 lunge_toward_right_side 34.8; A22 kicking_toward_left 41.1
- most confused (true -> pred, count over seeds): A09 lunge_toward_left_front -> A20 throwing_toward_left (9); A22 kicking_toward_left -> A20 throwing_toward_left (7); A14 raising_right_hand -> A01 stretching_relaxing (6)

## S2 official | ResNet-18 sc_z: macro-F1 22.6; classes with F1 = 0: 0/27
- hardest: A08 limb_extension_right 3.7; A13 raising_left_hand 4.8; A21 throwing_toward_right 5.1
- easiest: A27 bowing 44.5; A25 body_extension_right 46.4; A26 jumping_up 49.0
- most confused (true -> pred, count over seeds): A26 jumping_up -> A06 mark_time (8); A24 body_extension_left -> A25 body_extension_right (7); A16 lunge_toward_right_side -> A15 lunge_toward_left_side (7)

## S3 official | CNN_w8 global_z: macro-F1 9.0; classes with F1 = 0: 8/27
- hardest: A07 limb_extension_left 0.0; A05 twist_right 0.0; A14 raising_right_hand 0.0
- easiest: A24 body_extension_left 20.9; A18 waving_right_hand 29.5; A26 jumping_up 42.0
- most confused (true -> pred, count over seeds): A19 picking_up_things -> A12 squat (14); A10 lunge_toward_right_front -> A25 body_extension_right (11); A27 bowing -> A09 lunge_toward_left_front (10)

## S3 official | CNN_w8 sc_z: macro-F1 16.4; classes with F1 = 0: 5/27
- hardest: A04 twist_left 0.0; A10 lunge_toward_right_front 0.0; A12 squat 0.0
- easiest: A16 lunge_toward_right_side 46.0; A18 waving_right_hand 49.0; A11 limb_extension_both 49.1
- most confused (true -> pred, count over seeds): A17 waving_left_hand -> A18 waving_right_hand (15); A15 lunge_toward_left_side -> A16 lunge_toward_right_side (12); A01 stretching_relaxing -> A06 mark_time (11)

## S3 official | CNN_w8_robust sc_z: macro-F1 13.4; classes with F1 = 0: 5/27
- hardest: A12 squat 0.0; A14 raising_right_hand 0.0; A10 lunge_toward_right_front 0.0
- easiest: A02 chest_expansion_h 37.2; A26 jumping_up 39.8; A18 waving_right_hand 41.7
- most confused (true -> pred, count over seeds): A17 waving_left_hand -> A18 waving_right_hand (14); A21 throwing_toward_right -> A16 lunge_toward_right_side (10); A10 lunge_toward_right_front -> A09 lunge_toward_left_front (9)

## S3 official | ResNet-18 global_z: macro-F1 4.9; classes with F1 = 0: 9/27
- hardest: A03 chest_expansion_v 0.0; A05 twist_right 0.0; A07 limb_extension_left 0.0
- easiest: A10 lunge_toward_right_front 13.5; A15 lunge_toward_left_side 13.6; A26 jumping_up 21.0
- most confused (true -> pred, count over seeds): A22 kicking_toward_left -> A26 jumping_up (16); A16 lunge_toward_right_side -> A26 jumping_up (12); A05 twist_right -> A10 lunge_toward_right_front (10)

## S3 official | ResNet-18 sc_z: macro-F1 13.7; classes with F1 = 0: 3/27
- hardest: A05 twist_right 0.0; A22 kicking_toward_left 0.0; A21 throwing_toward_right 0.0
- easiest: A01 stretching_relaxing 32.6; A26 jumping_up 38.4; A18 waving_right_hand 46.6
- most confused (true -> pred, count over seeds): A22 kicking_toward_left -> A26 jumping_up (12); A06 mark_time -> A26 jumping_up (12); A02 chest_expansion_h -> A13 raising_left_hand (11)

## Mirror confusions (errors on a left/right action that go to its mirror)

- t1 same recording | CNN_w8 global_z: 26.3% of 768 errors (chance about 3.8%)
- t1 unseen recording | CNN_w8 global_z: 21.3% of 296 errors (chance about 3.8%)
- t1 unseen room | CNN_w8 global_z: 10.7% of 487 errors (chance about 3.8%)
- t1 same recording | CNN_w8 sc_z: 19.7% of 992 errors (chance about 3.8%)
- t1 unseen recording | CNN_w8 sc_z: 27.1% of 280 errors (chance about 3.8%)
- t1 unseen room | CNN_w8 sc_z: 13.5% of 468 errors (chance about 3.8%)
- t1 same recording | CNN_w8_robust sc_z: 25.0% of 912 errors (chance about 3.8%)
- t1 unseen recording | CNN_w8_robust sc_z: 30.4% of 273 errors (chance about 3.8%)
- t1 unseen room | CNN_w8_robust sc_z: 15.3% of 458 errors (chance about 3.8%)
- t1 same recording | ResNet-18 global_z: 32.5% of 120 errors (chance about 3.8%)
- t1 unseen recording | ResNet-18 global_z: 31.5% of 305 errors (chance about 3.8%)
- t1 unseen room | ResNet-18 global_z: 10.5% of 496 errors (chance about 3.8%)
- t1 same recording | ResNet-18 sc_z: 18.9% of 475 errors (chance about 3.8%)
- t1 unseen recording | ResNet-18 sc_z: 26.0% of 308 errors (chance about 3.8%)
- t1 unseen room | ResNet-18 sc_z: 13.5% of 481 errors (chance about 3.8%)
- S1 official | CNN_w8 global_z: 17.0% of 382 errors (chance about 3.8%)
- S1 official | CNN_w8 sc_z: 28.3% of 360 errors (chance about 3.8%)
- S1 official | CNN_w8_robust sc_z: 28.0% of 357 errors (chance about 3.8%)
- S1 official | ResNet-18 global_z: 16.2% of 390 errors (chance about 3.8%)
- S1 official | ResNet-18 sc_z: 23.8% of 378 errors (chance about 3.8%)
- S2 official | CNN_w8 global_z: 19.1% of 367 errors (chance about 3.8%)
- S2 official | CNN_w8 sc_z: 17.1% of 356 errors (chance about 3.8%)
- S2 official | CNN_w8_robust sc_z: 18.3% of 344 errors (chance about 3.8%)
- S2 official | ResNet-18 global_z: 10.8% of 361 errors (chance about 3.8%)
- S2 official | ResNet-18 sc_z: 16.9% of 356 errors (chance about 3.8%)
- S3 official | CNN_w8 global_z: 9.2% of 490 errors (chance about 3.8%)
- S3 official | CNN_w8 sc_z: 14.8% of 452 errors (chance about 3.8%)
- S3 official | CNN_w8_robust sc_z: 13.5% of 468 errors (chance about 3.8%)
- S3 official | ResNet-18 global_z: 9.7% of 504 errors (chance about 3.8%)
- S3 official | ResNet-18 sc_z: 11.3% of 478 errors (chance about 3.8%)
