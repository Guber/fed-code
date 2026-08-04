from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def _dedup_key(row: Dict[str, str]) -> Tuple[str, ...]:
    ds = row.get("dataset", "")
    ds_scale = row.get("delta_scale", "")
    nb = row.get("num_bits", "")
    return (ds, ds_scale, nb)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Merge dataset_entropy_summary.csv files from all timestamp "
        "directories under --analysis-root into the latest directory. "
        "Rows are deduplicated by (dataset, delta_scale, num_bits), "
        "keeping the row from the latest directory for each key."
    )
    ap.add_argument(
        "--analysis-root",
        type=str,
        default="results/analyze_delta_distribution",
        help="Root directory containing timestamped entropy analysis output dirs.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be merged without writing.",
    )
    args = ap.parse_args()

    root = Path(args.analysis_root)
    if not root.is_dir():
        raise SystemExit(f"Analysis root not found: {root}")

    ts_dirs: List[Path] = sorted(
        d for d in root.iterdir() if d.is_dir()
    )
    if not ts_dirs:
        raise SystemExit(f"No timestamp directories found under {root}")

    # Collect rows keyed by (dataset, delta_scale, num_bits) -> (timestamp_dir_name, row)
    merged: Dict[Tuple[str, ...], Tuple[str, Dict[str, str]]] = {}

    for d in ts_dirs:
        csv_path = d / "dataset_entropy_summary.csv"
        if not csv_path.exists():
            continue
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                key = _dedup_key(r)
                merged[key] = (d.name, r)

    if not merged:
        raise SystemExit("No dataset_entropy_summary.csv files found.")

    # Sort rows by (dataset, delta_scale, num_bits) for deterministic output
    sorted_rows: List[Dict[str, str]] = []
    for key in sorted(merged):
        _, row = merged[key]
        sorted_rows.append(row)

    latest_dir = ts_dirs[-1]
    headers = list(sorted_rows[0].keys()) if sorted_rows else []

    if args.dry_run:
        print(f"Would merge {len(sorted_rows)} rows into {latest_dir / 'dataset_entropy_summary.csv'}")
        print(f"  Headers: {headers}")
        for r in sorted_rows:
            ds = r.get("dataset", "")
            ds_scale = r.get("delta_scale", "")
            nb = r.get("num_bits", "")
            src = merged.get(_dedup_key(r), ("", ""))[0]
            print(f"  {ds:10s}  delta_scale={ds_scale:>8s}  num_bits={nb:>2s}  from={src}")
        return

    out_csv = latest_dir / "dataset_entropy_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in sorted_rows:
            w.writerow(r)
    print(f"[saved] {out_csv} ({len(sorted_rows)} rows)")

    out_json = latest_dir / "dataset_entropy_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(sorted_rows, f, indent=2)
    print(f"[saved] {out_json}")

    # Also save a manifest showing source of each row
    manifest: List[Dict[str, str]] = []
    for r in sorted_rows:
        key = _dedup_key(r)
        src = merged.get(key, ("", ""))[0]
        manifest.append({
            "dataset": r.get("dataset", ""),
            "delta_scale": r.get("delta_scale", ""),
            "num_bits": r.get("num_bits", ""),
            "source_dir": src,
        })
    manifest_path = latest_dir / "merge_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[saved] {manifest_path}")


if __name__ == "__main__":
    main()
