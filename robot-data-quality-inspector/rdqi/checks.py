"""Episode-level validation checks on harmonized data.

Every check returns True when the problem is present. `validate_episode`
runs them in a fixed order and returns the list of detected issue names.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .harmonize import limits_in_standard_units


def _real_dims(cfg: dict) -> int:
    return cfg["action_dim"]


def state_cols(cfg):
    return [f"state_{j}" for j in range(_real_dims(cfg))]


def action_cols(cfg):
    return [f"action_{j}" for j in range(_real_dims(cfg))]


def arm_joint_idx(cfg):
    """All joints except the gripper (last dimension)."""
    return list(range(_real_dims(cfg) - 1))


def has_duplicates(ep: pd.DataFrame) -> bool:
    subset = [c for c in ep.columns if c != "step"]
    return bool(ep.duplicated(subset=subset).any())


def is_truncated(ep: pd.DataFrame, min_len: int) -> bool:
    return len(ep) < min_len


def has_nans(ep: pd.DataFrame, cfg: dict) -> bool:
    return bool(ep[state_cols(cfg) + action_cols(cfg)].isna().any().any())


def has_non_monotonic_time(ep: pd.DataFrame) -> bool:
    return bool((np.diff(ep["timestamp_s"].to_numpy()) < 0).any())


def has_irregular_sampling(ep: pd.DataFrame, cfg: dict, std: dict) -> bool:
    nominal = 1.0 / cfg["control_hz"]
    dt = np.diff(np.sort(ep["timestamp_s"].to_numpy()))
    if len(dt) == 0:
        return False
    irregular = np.abs(dt - nominal) > std["sampling_tolerance"] * nominal
    return bool(irregular.mean() > std["max_irregular_fraction"])


def has_unit_mismatch(ep: pd.DataFrame, cfg: dict) -> bool:
    """Angles above 2*pi in a radian schema almost always mean degrees were logged."""
    cols = [f"state_{j}" for j in arm_joint_idx(cfg)] + [f"action_{j}" for j in arm_joint_idx(cfg)]
    return bool((ep[cols].abs().max() > 2 * np.pi).any())


def has_joint_limit_violation(ep: pd.DataFrame, cfg: dict, eps: float = 1e-6) -> bool:
    lim = limits_in_standard_units(cfg)
    q = ep[state_cols(cfg)].to_numpy()
    with np.errstate(invalid="ignore"):
        below = q < lim[:, 0] - eps
        above = q > lim[:, 1] + eps
    return bool((below | above).any())


def has_frozen_sensor(ep: pd.DataFrame, cfg: dict) -> bool:
    if len(ep) < 10:
        return False
    stds = ep[state_cols(cfg)].std(skipna=True)
    return bool((stds < 1e-9).any())


def has_action_spike(ep: pd.DataFrame, cfg: dict) -> bool:
    """Commanded joint velocity above the robot's physical limit.

    Uses recorded order and only forward time steps, so swapped timestamps
    are reported by the monotonicity check, not double-counted here.
    """
    ts = ep["timestamp_s"].to_numpy()
    dt = np.diff(ts)
    cols = [f"action_{j}" for j in arm_joint_idx(cfg)]
    da = np.abs(np.diff(ep[cols].to_numpy(), axis=0))
    ok = dt > 0
    if not ok.any():
        return False
    with np.errstate(invalid="ignore"):
        vel = da[ok] / dt[ok][:, None]
    return bool(np.nanmax(vel) > cfg["max_joint_velocity"])


def validate_episode(ep: pd.DataFrame, cfg: dict, std: dict) -> list[str]:
    issues = []
    if has_duplicates(ep):
        issues.append("duplicate_rows")
    subset = [c for c in ep.columns if c != "step"]
    ep = ep.drop_duplicates(subset=subset).reset_index(drop=True)

    if is_truncated(ep, std["min_episode_length"]):
        issues.append("truncated_episode")
    if has_nans(ep, cfg):
        issues.append("nan_values")
    if has_non_monotonic_time(ep):
        issues.append("non_monotonic_timestamps")
    if has_irregular_sampling(ep, cfg, std):
        issues.append("irregular_sampling")

    if has_unit_mismatch(ep, cfg):
        # degree values would also trip limit and velocity checks; report the root cause only
        issues.append("unit_mismatch")
        return issues

    if has_joint_limit_violation(ep, cfg):
        issues.append("joint_limit_violation")
    if has_frozen_sensor(ep, cfg):
        issues.append("frozen_sensor")
    if has_action_spike(ep, cfg):
        issues.append("action_spike")
    return issues


def validate_dataset(df: pd.DataFrame, registry: dict) -> pd.DataFrame:
    std = registry["standard_schema"]
    by_id = {c["id"]: (n, c) for n, c in registry["embodiments"].items()}
    rows = []
    for ep_id, ep in df.groupby("episode_id", sort=True):
        name, cfg = by_id[int(ep["embodiment_id"].iloc[0])]
        issues = validate_episode(ep, cfg, std)
        rows.append({
            "episode_id": ep_id,
            "embodiment": name,
            "n_steps": len(ep),
            "issues": ";".join(issues) if issues else "none",
            "passed": not issues,
        })
    return pd.DataFrame(rows)


def quality_metrics(df: pd.DataFrame, results: pd.DataFrame, registry: dict) -> pd.DataFrame:
    """Dataset-level quality metrics per embodiment."""
    out = []
    for name, cfg in registry["embodiments"].items():
        part = df[df["embodiment_id"] == cfg["id"]]
        res = results[results["embodiment"] == name]
        cells = part[state_cols(cfg) + action_cols(cfg)]
        nominal = 1.0 / cfg["control_hz"]
        regular = []
        for _, ep in part.groupby("episode_id"):
            dt = np.diff(np.sort(ep["timestamp_s"].to_numpy()))
            if len(dt):
                regular.append(np.mean(np.abs(dt - nominal) <= 0.5 * nominal))
        out.append({
            "embodiment": name,
            "episodes": len(res),
            "steps": len(part),
            "completeness_pct": round(100 * (1 - cells.isna().to_numpy().mean()), 2),
            "timing_regularity_pct": round(100 * float(np.mean(regular)), 2),
            "episode_pass_rate_pct": round(100 * res["passed"].mean(), 1),
        })
    return pd.DataFrame(out)
