"""Synthetic robot teleoperation data with known, injected faults.

Each embodiment produces episodes in its own native format (units, timestamp
unit, control rate, action dimension). A fraction of episodes receive exactly
one fault. The ground-truth fault list lets us measure how well the
validator catches problems (precision / recall), the way a real data team
would audit its own QA tooling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FAULT_TYPES = [
    "nan_values",
    "duplicate_rows",
    "non_monotonic_timestamps",
    "irregular_sampling",
    "joint_limit_violation",
    "frozen_sensor",
    "action_spike",
    "truncated_episode",
    "unit_mismatch",  # only injected for arm_a (logged in degrees by mistake)
]


def _clean_episode(cfg: dict, rng: np.random.Generator, length: int) -> pd.DataFrame:
    """Smooth sinusoidal joint trajectories that stay inside joint limits."""
    dim = cfg["action_dim"]
    hz = cfg["control_hz"]
    limits = np.array(cfg["joint_limits"], dtype=float)
    t = np.arange(length + 1) / hz

    centre = limits.mean(axis=1)
    half_range = (limits[:, 1] - limits[:, 0]) / 2
    amp = half_range * rng.uniform(0.2, 0.6, size=dim)
    freq = rng.uniform(0.1, 0.4, size=dim)
    phase = rng.uniform(0, 2 * np.pi, size=dim)
    q = centre + amp * np.sin(2 * np.pi * freq * t[:, None] + phase)

    state = q[:-1]
    action = q[1:]  # action = next commanded joint target
    ts = t[:-1] * (1000.0 if cfg["timestamp_unit"] == "ms" else 1.0)

    df = pd.DataFrame({"timestamp": ts})
    for j in range(dim):
        df[f"q{j}"] = state[:, j]
    for j in range(dim):
        df[f"a{j}"] = action[:, j]
    return df


def _inject(df: pd.DataFrame, fault: str, cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    dim = cfg["action_dim"]
    limits = np.array(cfg["joint_limits"], dtype=float)
    deg = cfg["angle_unit"] == "deg"

    if fault == "nan_values":
        rows = rng.choice(n, size=max(3, n // 30), replace=False)
        col = f"q{rng.integers(0, dim)}"
        df.loc[rows, col] = np.nan
    elif fault == "duplicate_rows":
        rows = rng.choice(n, size=5, replace=False)
        df = pd.concat([df, df.iloc[rows]]).sort_index(kind="stable").reset_index(drop=True)
    elif fault == "non_monotonic_timestamps":
        i = int(rng.integers(10, n - 10))
        ts = df["timestamp"].to_numpy().copy()
        ts[i], ts[i + 3] = ts[i + 3], ts[i]
        df["timestamp"] = ts
    elif fault == "irregular_sampling":
        drop = rng.choice(np.arange(1, n - 1), size=int(n * 0.1), replace=False)
        df = df.drop(index=drop).reset_index(drop=True)
    elif fault == "joint_limit_violation":
        j = int(rng.integers(0, dim - 1))  # an arm joint, not the gripper
        overshoot = (57.3 if deg else 1.0) * 0.8
        start = int(rng.integers(0, n - 10))
        df.loc[start:start + 5, f"q{j}"] = limits[j, 1] + overshoot
    elif fault == "frozen_sensor":
        j = int(rng.integers(0, dim - 1))
        df[f"q{j}"] = df[f"q{j}"].iloc[0]
    elif fault == "action_spike":
        j = int(rng.integers(0, dim - 1))
        i = int(rng.integers(5, n - 5))
        df.loc[i, f"a{j}"] += (57.3 if deg else 1.0) * 1.5
    elif fault == "truncated_episode":
        df = df.iloc[: int(rng.integers(15, 40))].reset_index(drop=True)
    elif fault == "unit_mismatch":
        cols = [f"q{j}" for j in range(dim - 1)] + [f"a{j}" for j in range(dim - 1)]
        df[cols] = np.degrees(df[cols])
    else:
        raise ValueError(f"unknown fault {fault}")
    return df


def generate(registry: dict, n_episodes: int = 40, fault_rate: float = 0.35, seed: int = 42):
    """Return {embodiment_name: raw DataFrame} and a ground-truth fault table."""
    rng = np.random.default_rng(seed)
    raw, truth = {}, []
    for name, cfg in registry["embodiments"].items():
        allowed = [f for f in FAULT_TYPES if f != "unit_mismatch" or cfg["angle_unit"] == "rad"]
        episodes = []
        for ep in range(n_episodes):
            df = _clean_episode(cfg, rng, length=int(rng.integers(120, 220)))
            fault = None
            if rng.random() < fault_rate:
                fault = allowed[int(rng.integers(0, len(allowed)))]
                df = _inject(df, fault, cfg, rng)
            df.insert(0, "episode", ep)
            episodes.append(df)
            truth.append({"episode_id": f"{name}/ep_{ep:03d}", "embodiment": name,
                          "injected_fault": fault or "none"})
        raw[name] = pd.concat(episodes, ignore_index=True)
    return raw, pd.DataFrame(truth)
