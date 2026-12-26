# M545 Bucket-Back Extreme Locomotion 鈥?Evaluation & Ablation Summary

Elapsed: 89.7s | Held-out set: 128 scenarios (32/task 脳 4 tasks)

## 1. Main Benchmark & Ablations (128 Held-Out Scenarios)

| Method | SR (%) | Peak Tilt (掳) | Tilt RMS (掳) | Peak az (m/s虏) | Back Contact (%) | Tip Viol (%) | Align RMS (掳) | Slip RMS | Time (s) | Work (kJ) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ours_PPO_FlatBack | 100.0 (128/128) | 1.143 | 0.426 | 3.171 | 100.0 | 0.0 | 0.253 | 0.043 | 104.668 | 581.356 |
| B1_PureRolling | 7.8 (10/128) | 2.5 | 1.443 | 3.805 | 100.0 | 0.0 | 0.0 | 0.0 | 42.005 | 21.457 |
| B2_Analytical_FlatBack | 99.2 (127/128) | 1.324 | 0.453 | 3.242 | 100.0 | 0.0 | 0.194 | 0.042 | 109.83 | 579.801 |
| B3_NoForceCtrl_Kinematic | 0.0 (0/128) | 7.627 | 5.234 | 2.488 | 100.0 | 0.0 | 2.928 | 0.0 | 52.02 | 64.331 |
| A1_TipContact_NoBack | 90.6 (116/128) | 1.298 | 0.432 | 3.181 | 0.0 | 100.0 | 47.838 | 0.039 | 99.443 | 506.732 |
| A3_NoSlipSync | 90.6 (116/128) | 1.132 | 0.373 | 3.19 | 100.0 | 0.0 | 0.106 | 0.105 | 133.98 | 669.118 |
| A4_ScalarObs_PPO | 100.0 (128/128) | 1.141 | 0.431 | 3.182 | 100.0 | 0.0 | 0.294 | 0.041 | 103.848 | 582.483 |

## 2. Per-Task Breakdown (Ours vs B2 Analytical)

| Task | Ours SR (%) | B2 SR (%) | Ours Tilt (掳) | B2 Tilt (掳) | Ours az (m/s虏) | B2 az (m/s虏) | Ours Time (s) | B2 Time (s) | Ours Work (kJ) | B2 Work (kJ) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gap | 100.0 | 100.0 | 1.147 | 1.195 | 2.973 | 3.191 | 98.797 | 104.323 | 517.729 | 517.157 |
| step_up | 100.0 | 100.0 | 1.119 | 1.618 | 3.096 | 3.5 | 97.137 | 102.091 | 568.077 | 575.089 |
| step_down | 100.0 | 100.0 | 1.141 | 1.303 | 3.311 | 3.023 | 100.086 | 104.73 | 507.916 | 510.449 |
| obstacle | 100.0 | 96.9 | 1.163 | 1.178 | 3.302 | 3.257 | 122.652 | 128.768 | 731.703 | 720.918 |

## 3. Sim-to-Real Robustness Stress Tests (32 Scenarios Each)

| Condition | Ours SR (%) | B2 SR (%) | Ours Tilt (掳) | B2 Tilt (掳) | Ours az (m/s虏) | B2 az (m/s虏) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| nominal | 100.0 | 100.0 | 1.138 | 1.293 | 3.24 | 3.27 |
| low_friction_0.45 | 100.0 | 100.0 | 1.139 | 1.285 | 3.234 | 3.267 |
| delay_1tick_50ms | 100.0 | 100.0 | 1.305 | 1.521 | 3.368 | 3.425 |
| delay_2ticks_100ms | 100.0 | 96.9 | 1.444 | 1.679 | 3.897 | 3.678 |
| imu_bias_2deg | 100.0 | 100.0 | 2.538 | 2.665 | 3.357 | 3.179 |
| elev_noise_3cm | 100.0 | 100.0 | 1.144 | 1.293 | 3.249 | 3.27 |
| combined_dr | 100.0 | 96.9 | 2.306 | 2.357 | 3.006 | 3.208 |

## 4. Obstacle Width x Height Capability Grid: 28/28 Passed

