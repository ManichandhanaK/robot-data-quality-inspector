import numpy as np
import pandas as pd
import pytest
import yaml
from pathlib import Path

from rdqi.checks import validate_episode
from rdqi.generate import _clean_episode, _inject
from rdqi.harmonize import harmonize

REG = yaml.safe_load((Path(__file__).parents[1] / "configs" / "embodiments.yaml").read_text())
STD = REG["standard_schema"]


def _episode(name, fault=None, seed=0):
    cfg = REG["embodiments"][name]
    rng = np.random.default_rng(seed)
    raw = _clean_episode(cfg, rng, length=150)
    if fault:
        raw = _inject(raw, fault, cfg, rng)
    raw.insert(0, "episode", 0)
    return harmonize(raw, name, cfg, STD), cfg


@pytest.mark.parametrize("name", ["arm_a", "arm_b"])
def test_clean_episode_passes(name):
    ep, cfg = _episode(name)
    assert validate_episode(ep, cfg, STD) == []


@pytest.mark.parametrize("name", ["arm_a", "arm_b"])
@pytest.mark.parametrize("fault", [
    "nan_values", "duplicate_rows", "non_monotonic_timestamps", "irregular_sampling",
    "joint_limit_violation", "frozen_sensor", "action_spike", "truncated_episode",
])
def test_each_fault_detected(name, fault):
    for seed in range(5):
        ep, cfg = _episode(name, fault, seed)
        assert fault in validate_episode(ep, cfg, STD), (name, fault, seed)


def test_unit_mismatch_reports_root_cause_only():
    ep, cfg = _episode("arm_a", "unit_mismatch")
    assert validate_episode(ep, cfg, STD) == ["unit_mismatch"]


def test_harmonized_schema_padding_and_units():
    ep, _ = _episode("arm_b")
    assert (ep["action_mask_5"] == 0).all() and (ep["action_mask_4"] == 1).all()
    assert (ep["state_6"] == 0).all()
    assert ep["timestamp_s"].diff().dropna().between(0.03, 0.04).all()  # ms -> s at 30 Hz
    assert ep[[f"state_{j}" for j in range(4)]].abs().max().max() < np.pi  # deg -> rad
