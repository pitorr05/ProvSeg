"""Rebuild aggregate tables from recorded development evaluation artifacts."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from .configuration import REPO
from .provenance import file_hash, write_json


def reproduce(manifest_path, dry_run=False):
    manifest_path = Path(manifest_path).resolve()
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("plans", [])
    if not sources:
        raise ValueError("manifest must declare at least one completed ablation plan")
    rows, provenance = [], []
    for relative in sources:
        path = (manifest_path.parent / relative).resolve()
        if not path.exists():
            if dry_run:
                print("PENDING:", path)
                continue
            raise FileNotFoundError(f"missing experiment plan: {path}; no results invented")
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("status") != "complete":
            if dry_run:
                print("PENDING incomplete plan:", path)
                continue
            raise ValueError(f"plan is not complete: {path}")
        provenance.append({"path": str(path), "sha256": file_hash(path)})
        for item in plan["completed"]:
            result_path = Path(item["evaluation"])
            result = json.loads(result_path.read_text(encoding="utf-8"))
            rows.append({"variant": item["variant"], "seed": item["seed"], "dataset": result["dataset"],
                         "split": result["split"], "n_documents": result["n_documents"],
                         "word_macro_f1": result["raw"]["macro_f1"], "span_f1": result["raw"]["span_f1"],
                         "evaluation": str(result_path)})
            provenance.append({"path": str(result_path), "sha256": file_hash(result_path)})
    if dry_run:
        print(f"Ready artifacts: {len(rows)} evaluations")
        return
    out = (manifest_path.parent / manifest["output"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], row["variant"], row["split"])].append(row)
    lines = ["# Recorded development evaluations", "", manifest.get("label", ""), "",
             "These are observed artifacts, not a claim of held-out superiority.", "",
             "| dataset | variant | split | seeds | documents/run | word macro-F1 mean | std |", "|---|---|---|---:|---:|---:|---:|"]
    for (dataset, variant, split), items in sorted(grouped.items()):
        seeds = [item["seed"] for item in items]
        if len(set(seeds)) != len(seeds):
            raise ValueError("duplicate seeds would inflate the reported run count")
        values = np.array([item["word_macro_f1"] for item in items])
        std = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
        lines.append(f"| {dataset} | {variant} | {split} | {len(items)} | {items[0]['n_documents']} | {values.mean():.6f} | {std:.6f} |")
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "provenance.json", {"manifest": file_hash(manifest_path), "sources": provenance})
    print("Reproduced table:", out / "table.md")
