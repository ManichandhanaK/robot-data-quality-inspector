# Dataset Quality Report

Release `v1.0.0` | sha256 `90c0f0dab6e5bf30...`

## Quality metrics (before release gate)

| embodiment   |   episodes |   steps |   completeness_pct |   timing_regularity_pct |   episode_pass_rate_pct |
|:-------------|-----------:|--------:|-------------------:|------------------------:|------------------------:|
| arm_a        |         40 |    6722 |              99.99 |                   99.75 |                    67.5 |
| arm_b        |         40 |    6883 |              99.99 |                   98.98 |                    62.5 |

## Validator audit against injected faults

Episodes: 80 | faulty: 28 | flagged: 28 | episode recall: 1.0 | episode precision: 1.0

| fault                    |   injected |   detected |   false_alarms |   missed |   recall |   precision |
|:-------------------------|-----------:|-----------:|---------------:|---------:|---------:|------------:|
| action_spike             |          6 |          6 |              0 |        0 |        1 |           1 |
| duplicate_rows           |          4 |          4 |              0 |        0 |        1 |           1 |
| frozen_sensor            |          2 |          2 |              0 |        0 |        1 |           1 |
| irregular_sampling       |          4 |          4 |              0 |        0 |        1 |           1 |
| joint_limit_violation    |          4 |          4 |              0 |        0 |        1 |           1 |
| nan_values               |          3 |          3 |              0 |        0 |        1 |           1 |
| non_monotonic_timestamps |          1 |          1 |              0 |        0 |        1 |           1 |
| truncated_episode        |          1 |          1 |              0 |        0 |        1 |           1 |
| unit_mismatch            |          3 |          3 |              0 |        0 |        1 |           1 |

## Release

Released 52 clean episodes (9036 steps); quarantined 28.

![issues](issues_by_type.png)

![examples](example_trajectories.png)

![sampling](sampling_intervals.png)
