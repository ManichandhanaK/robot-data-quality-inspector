"""End-to-end pipeline: generate -> harmonize -> validate -> audit -> report -> release.

Usage:
    python run_pipeline.py --seed 42 --version v1.0.0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from rdqi.checks import quality_metrics, validate_dataset
from rdqi.generate import generate
from rdqi.harmonize import harmonize
from rdqi.report import audit_validator, make_plots, release, write_markdown

ROOT = Path(__file__).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--episodes", type=int, default=40, help="episodes per embodiment")
    p.add_argument("--fault-rate", type=float, default=0.35)
    p.add_argument("--version", default="v1.0.0")
    args = p.parse_args()

    registry = yaml.safe_load((ROOT / "configs" / "embodiments.yaml").read_text())
    std = registry["standard_schema"]
    out = ROOT / "outputs"
    (out / "raw").mkdir(parents=True, exist_ok=True)

    print("1/5 generating raw multi-robot data with injected faults")
    raw, truth = generate(registry, args.episodes, args.fault_rate, args.seed)
    for name, df in raw.items():
        df.to_csv(out / "raw" / f"{name}.csv", index=False)
    truth.to_csv(out / "raw" / "ground_truth_faults.csv", index=False)

    print("2/5 harmonizing to the standard schema")
    harmonized = pd.concat(
        [harmonize(raw[n], n, c, std) for n, c in registry["embodiments"].items()],
        ignore_index=True,
    )
    harmonized.to_csv(out / "harmonized.csv", index=False)

    print("3/5 validating episodes")
    results = validate_dataset(harmonized, registry)
    results.to_csv(out / "validation_results.csv", index=False)
    metrics = quality_metrics(harmonized, results, registry)

    print("4/5 auditing validator and plotting")
    per_fault, summary = audit_validator(results, truth)
    make_plots(harmonized, results, truth, out / "report")

    print("5/5 releasing versioned snapshot")
    manifest = release(harmonized, results, metrics, args.version, args.seed,
                       out / "release" / args.version)
    write_markdown(out / "report" / "quality_report.md", metrics, per_fault, summary, manifest)

    print()
    print(metrics.to_string(index=False))
    print()
    print(per_fault.to_string(index=False))
    print()
    print(summary)
    print(f"released {manifest['episodes_released']} episodes, "
          f"quarantined {manifest['episodes_quarantined']} -> outputs/release/{args.version}")


if __name__ == "__main__":
    main()
