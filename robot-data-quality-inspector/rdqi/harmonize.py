"""Convert raw per-robot logs into one standard cross-embodiment schema.

Standard schema (one row per timestep):
    episode_id, embodiment_id, step, timestamp_s,
    state_0..state_{D-1}, action_0..action_{D-1}, action_mask_0..action_mask_{D-1}

D = max_action_dim. Robots with fewer joints are zero-padded and the mask marks
which dimensions are real. This is the same trick cross-embodiment VLA models
use to train one policy on robots with different action sizes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def harmonize(raw: pd.DataFrame, name: str, cfg: dict, std: dict) -> pd.DataFrame:
    dim = cfg["action_dim"]
    max_dim = std["max_action_dim"]
    out = pd.DataFrame()
    out["episode_id"] = raw["episode"].map(lambda e: f"{name}/ep_{e:03d}")
    out["embodiment_id"] = cfg["id"]

    ts = raw["timestamp"].astype(float)
    out["timestamp_s"] = ts / 1000.0 if cfg["timestamp_unit"] == "ms" else ts

    to_rad = np.pi / 180.0 if cfg["angle_unit"] == "deg" else 1.0
    for j in range(max_dim):
        if j < dim:
            # last joint is the gripper: already normalised 0..1, never converted
            scale = 1.0 if j == dim - 1 else to_rad
            out[f"state_{j}"] = raw[f"q{j}"] * scale
            out[f"action_{j}"] = raw[f"a{j}"] * scale
            out[f"action_mask_{j}"] = 1
        else:
            out[f"state_{j}"] = 0.0
            out[f"action_{j}"] = 0.0
            out[f"action_mask_{j}"] = 0
    out.insert(2, "step", out.groupby("episode_id").cumcount())
    return out


def limits_in_standard_units(cfg: dict) -> np.ndarray:
    lim = np.array(cfg["joint_limits"], dtype=float)
    if cfg["angle_unit"] == "deg":
        lim[:-1] = np.radians(lim[:-1])
    return lim
