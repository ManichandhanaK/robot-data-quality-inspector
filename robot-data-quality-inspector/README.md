# Robot Data Quality Inspector

A data pipeline that ingests teleoperation logs from **two robot embodiments with different action dimensions, units and control rates**, harmonizes them into one cross-embodiment schema, runs automated quality checks, audits the checks against known injected faults, and publishes a **versioned, hash-verified release** with bad episodes quarantined.

Robot learning models (VLAs, world models) are only as good as their training data. Silent problems such as degrees logged as radians, swapped timestamps or a frozen joint encoder corrupt training without raising any error. This project catches them before release.

## Pipeline

```
raw logs (per robot, native format)
   arm_a: 6-DoF + gripper, 7-dim actions, radians, seconds, 50 Hz
   arm_b: 4-DoF + gripper, 5-dim actions, degrees, milliseconds, 30 Hz
        |
        v
[1] embodiment registry (configs/embodiments.yaml)
        joints, units, limits, control rate, velocity limits per robot
        |
        v
[2] harmonize  ->  standard schema
        radians, seconds, actions zero-padded to 7 dims + action_mask
        |
        v
[3] validate (9 episode-level checks)
        |
        v
[4] audit validator vs ground-truth injected faults (precision / recall)
        |
        v
[5] release gate  ->  outputs/release/<version>/
        dataset.csv (clean only), quarantine.csv, manifest.json (sha256, metrics)
```

## Checks

| Check | What it catches |
|---|---|
| duplicate_rows | logger writing the same sample twice |
| truncated_episode | episodes shorter than the minimum useful length |
| nan_values | dropped sensor readings |
| non_monotonic_timestamps | clock jumps or out-of-order writes |
| irregular_sampling | dropped frames (more than 2% of steps off the nominal rate) |
| unit_mismatch | degrees logged in a radian dataset (reported as root cause, so it does not also trigger limit and velocity checks) |
| joint_limit_violation | states outside the robot's physical joint range |
| frozen_sensor | a joint encoder stuck at a constant value |
| action_spike | commanded joint velocity above the robot's physical limit |

## Results (seed 42, 80 episodes, 35% fault rate)

| Embodiment | Episodes | Completeness | Timing regularity | Pass rate |
|---|---|---|---|---|
| arm_a | 40 | 99.99% | 99.75% | 67.5% |
| arm_b | 40 | 99.99% | 98.98% | 62.5% |

- 28 of 28 faulty episodes caught, 0 clean episodes falsely flagged.
- Episode recall and precision were both 1.0 on 5 other seeds with 200 episodes each.
- Release v1.0.0: 52 clean episodes (9,036 steps) released, 28 quarantined.

Full report: [`outputs/report/quality_report.md`](outputs/report/quality_report.md)

![examples](outputs/report/example_trajectories.png)

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py --seed 42 --version v1.0.0
python -m pytest -q        # 20 tests
```

## Design decisions

- **Registry as the single source of truth.** Adding a robot means adding one YAML entry, with no code changes.
- **Padding + mask for different action sizes.** This is the same approach cross-embodiment policies use to train one model on robots with different degrees of freedom.
- **Root-cause reporting.** A unit mismatch would also break the limit and velocity checks. Reporting only the root cause keeps quarantine reasons actionable.
- **Validator audited, not trusted.** Faults are injected with ground truth so the checks themselves are measured.
- **Reproducible releases.** Each snapshot records its version, generator seed, schema and sha256 hash.

## Limitations and next steps

- Data is synthetic. Perfect scores reflect known fault types. Next step: run on public LeRobot datasets (ALOHA, SO-100) and report what real data contains.
- Coordinate frame checks (for example, end-effector pose frames) and camera-to-action time alignment are not covered yet.
- Thresholds are fixed. They could be learned per robot from clean data.
- Next step: a policy evaluation harness that compares checkpoints trained on raw vs. cleaned data, to show the downstream effect on task success.
