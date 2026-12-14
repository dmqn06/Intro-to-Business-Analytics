"""Single CLI entrypoint for the Data Engineering pipeline (two-phase execution).

Usage:
    python -m src.data_engineering.run_pipeline --phase 1
    python -m src.data_engineering.run_pipeline --phase 2   # Enabled after DA EDA feedback
"""

from __future__ import annotations

import argparse
import json
import sys

from src.data_engineering.build_data_dictionary import run_build_data_dictionary
from src.data_engineering.config_loader import load_config
from src.data_engineering.generate_data import run_generate_pristine
from src.data_engineering.simulate_corruption import run_simulate_corruption
from src.data_engineering.validate_data import run_phase1_validation


def run_phase_1() -> None:
    cfg = load_config()
    print("[Phase 1 / Step 1] Generating pristine 4-table synthetic dataset (seed=42)...")
    gen_summary = run_generate_pristine(cfg)
    print(
        f"  -> Pristine generated in {gen_summary['elapsed_seconds']}s: "
        f"transactions={gen_summary['pristine_tables']['transactions']['rows']:,}, "
        f"app_usage={gen_summary['pristine_tables']['monthly_app_usage']['rows']:,}, "
        f"tickets={gen_summary['pristine_tables']['support_tickets']['rows']:,}"
    )

    print("[Phase 1 / Step 2] Simulating mechanism-driven raw banking ETL incidents...")
    corr_summary = run_simulate_corruption(cfg)
    print(
        f"  -> Raw synthetic written to data/synthetic/raw/ "
        f"(total logged incident modifications={corr_summary['total_logged_corruptions']:,}; "
        f"row-level log restricted to data/synthetic/logs/corruption_log.csv)"
    )

    print("[Phase 1 / Step 3] Running Phase 1 schema, integrity, temporal & diagnostic validation...")
    val_report = run_phase1_validation(cfg)
    print(
        f"  -> Validation overall_passed={val_report['overall_passed']} "
        f"(pristine violations={val_report['pristine_hard_invariants']['total_violations']})"
    )
    print("[Phase 1 / Step 4] Building synchronized English Data Dictionary (.md & .xlsx)...")
    md_path, xlsx_path = run_build_data_dictionary(cfg)
    print(f"  -> Wrote {md_path.name} and {xlsx_path.name} to docs/")

    print("\nMulti-seed diagnostic baselines (diagnostic ONLY, no mandatory AUC thresholds):")
    print(json.dumps(val_report["anti_leakage_diagnostics"]["multi_seed_baselines"], indent=2))
    print("\nRaw file sizes (MB):", val_report["raw_layer_checks"]["file_sizes_mb"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Digital Bank Data Engineering Pipeline")
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2],
        required=True,
        help="Pipeline phase: 1 = Raw generation & Handoff 1; 2 = Blind cleaning & evaluation (post-EDA).",
    )
    args = parser.parse_args(argv)

    if args.phase == 1:
        run_phase_1()
        return 0

    print(
        "Phase 2 (Blind Cleaning, Comprehensive Validation, and Pristine Benchmark Evaluation) "
        "is intentionally staged AFTER Data Analyst EDA feedback (Handoff 1).",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
