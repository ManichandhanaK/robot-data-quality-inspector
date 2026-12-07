"""Validator audit, plots, markdown quality report and versioned release."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def audit_validator(results: pd.DataFrame, truth: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compare detected issues against injected faults (ground truth)."""
    m = results.merge(truth[["episode_id", "injected_fault"]], on="episode_id")
    fault_types = sorted(f for f in truth["injected_fault"].unique() if f != "none")
    rows = []
    for f in fault_types:
        injected = m["injected_fault"] == f
        detected = m["issues"].str.split(";").apply(lambda xs: f in xs)
        tp = int((injected & detected).sum())
        fp = int((~injected & detected).sum())
        fn = int((injected & ~detected).sum())
        rows.append({
            "fault": f, "injected": int(injected.sum()), "detected": tp,
            "false_alarms": fp, "missed": fn,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 1.0,
            "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
        })
    per_fault = pd.DataFrame(rows)

    faulty = m["injected_fault"] != "none"
    flagged = ~m["passed"]
    summary = {
        "episodes": int(len(m)),
        "faulty_episodes": int(faulty.sum()),
        "flagged_episodes": int(flagged.sum()),
        "episode_recall": round(float((faulty & flagged).sum() / max(faulty.sum(), 1)), 3),
        "episode_precision": round(float((faulty & flagged).sum() / max(flagged.sum(), 1)), 3),
    }
    return per_fault, summary


def make_plots(df: pd.DataFrame, results: pd.DataFrame, truth: pd.DataFrame, out: Path):
    out.mkdir(parents=True, exist_ok=True)

    counts = results["issues"].str.split(";").explode()
    counts = counts[counts != "none"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.sort_values().plot.barh(ax=ax, color="#4C72B0")
    ax.set_title("Detected issues by type")
    ax.set_xlabel("episodes")
    fig.tight_layout()
    fig.savefig(out / "issues_by_type.png", dpi=120)
    plt.close(fig)

    examples = {"clean": "none", "action spike": "action_spike",
                "joint limit violation": "joint_limit_violation", "frozen sensor": "frozen_sensor"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, (label, fault) in zip(axes.flat, examples.items()):
        ids = truth[(truth["injected_fault"] == fault) & (truth["embodiment"] == "arm_a")]["episode_id"]
        if ids.empty:
            ax.set_visible(False)
            continue
        ep = df[df["episode_id"] == ids.iloc[0]]
        for j in range(6):
            ax.plot(ep["timestamp_s"], ep[f"state_{j}"] if fault != "action_spike" else ep[f"action_{j}"],
                    label=f"joint {j}", lw=1)
        ax.set_title(f"{label}: {ids.iloc[0]}")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("rad")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "example_trajectories.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for emb_id, label in [(0, "arm_a (50 Hz)"), (1, "arm_b (30 Hz)")]:
        part = df[df["embodiment_id"] == emb_id]
        dts = part.groupby("episode_id")["timestamp_s"].apply(lambda s: np.diff(np.sort(s.to_numpy())))
        all_dt = np.concatenate(dts.to_list()) * 1000
        ax.hist(all_dt[(all_dt >= 0) & (all_dt < 120)], bins=60, alpha=0.6, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("time between samples (ms)")
    ax.set_title("Sampling interval distribution after harmonization")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "sampling_intervals.png", dpi=120)
    plt.close(fig)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def release(df: pd.DataFrame, results: pd.DataFrame, metrics: pd.DataFrame,
            version: str, seed: int, out: Path) -> dict:
    """Release gate: only episodes that pass every check go into the snapshot."""
    out.mkdir(parents=True, exist_ok=True)
    passed_ids = set(results.loc[results["passed"], "episode_id"])
    clean = df[df["episode_id"].isin(passed_ids)]
    quarantined = results[~results["passed"]]

    data_path = out / "dataset.csv"
    clean.to_csv(data_path, index=False)
    quarantined.to_csv(out / "quarantine.csv", index=False)

    manifest = {
        "version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator_seed": seed,
        "schema": "standard_schema v1 (rad, seconds, padded actions + mask)",
        "episodes_released": len(passed_ids),
        "episodes_quarantined": int(len(quarantined)),
        "steps_released": int(len(clean)),
        "sha256": _sha256(data_path),
        "quality_metrics": metrics.to_dict(orient="records"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def write_markdown(path: Path, metrics, per_fault, summary, manifest):
    lines = [
        "# Dataset Quality Report",
        "",
        f"Release `{manifest['version']}` | sha256 `{manifest['sha256'][:16]}...`",
        "",
        "## Quality metrics (before release gate)",
        "",
        metrics.to_markdown(index=False),
        "",
        "## Validator audit against injected faults",
        "",
        f"Episodes: {summary['episodes']} | faulty: {summary['faulty_episodes']} | "
        f"flagged: {summary['flagged_episodes']} | episode recall: {summary['episode_recall']} | "
        f"episode precision: {summary['episode_precision']}",
        "",
        per_fault.to_markdown(index=False),
        "",
        "## Release",
        "",
        f"Released {manifest['episodes_released']} clean episodes "
        f"({manifest['steps_released']} steps); quarantined {manifest['episodes_quarantined']}.",
        "",
        "![issues](issues_by_type.png)",
        "",
        "![examples](example_trajectories.png)",
        "",
        "![sampling](sampling_intervals.png)",
        "",
    ]
    path.write_text("\n".join(lines))
