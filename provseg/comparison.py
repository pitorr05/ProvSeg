"""Portable prediction exchange and verified common-protocol comparison tables.

No published scores are inserted. Each result belongs to one exact protocol and
scorer hash; method source versions are recorded separately. Frozen artifact
checks are provenance checks, not proof that an external trainer used its claimed IDs.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path

import numpy as np

from .configuration import resolved_path
from .eval.benchmark import score_records
from .protocol import digest, portable, protocol_records, read_protocol, scorer_hash
from .provenance import file_hash, json_safe, write_json


def write_predictions(path, metadata, entries):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(json_safe({"__meta__": metadata}), allow_nan=False) + "\n")
        for uid, entry in entries.items():
            if uid != "__meta__":
                handle.write(json.dumps(json_safe({"uid": uid, **entry}), allow_nan=False) + "\n")
    temporary.replace(path)


def read_predictions(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as handle:
        first = json.loads(next(handle))
        if set(first) != {"__meta__"}:
            raise ValueError("prediction JSONL needs a first-line __meta__ header")
        for line in handle:
            entry = json.loads(line)
            uid = entry.pop("uid")
            if uid in rows or uid == "__meta__":
                raise ValueError("duplicate prediction UID")
            rows[uid] = entry
    return first["__meta__"], rows


def freeze_method(protocol_path, method, seed, artifacts, source_files, output):
    protocol = read_protocol(protocol_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError("method registration is immutable")
    if not artifacts or not source_files:
        raise ValueError("register actual model/config artifacts and source files before final evaluation")
    value = {"protocol_id": protocol["protocol_id"], "scorer_sha256": scorer_hash(), "method": method,
             "training_seed": seed, "train_uid_hash": protocol["splits"]["train"]["uid_hash"],
             "artifacts": {portable(p): file_hash(p) for p in artifacts},
             "source_files": {portable(p): file_hash(p) for p in source_files},
             "scope": "Frozen declared method files; external data use still requires trainer/source audit."}
    value["registration_id"] = digest(value)
    write_json(output, value)
    return value


def verify_method(path, protocol, metadata):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value["registration_id"] != digest({k: v for k, v in value.items() if k != "registration_id"}):
        raise ValueError("method registration content changed")
    for key, expected in {"protocol_id": protocol["protocol_id"], "scorer_sha256": scorer_hash(),
                          "method": metadata["method"], "training_seed": metadata["training_seed"],
                          "train_uid_hash": protocol["splits"]["train"]["uid_hash"]}.items():
        if value[key] != expected:
            raise ValueError("method registration/prediction/protocol mismatch")
    for key in ["artifacts", "source_files"]:
        if not value[key] or any(file_hash(resolved_path(p)) != sha for p, sha in value[key].items()):
            raise ValueError("frozen method artifact or source changed")
    return value


def evaluate_external(protocol_path, prediction_path, split, output, final=False, method_manifest=None):
    if split not in {"dev", "test"}:
        raise ValueError("common raw comparison is dev or final test")
    if split == "test" and (not final or not method_manifest):
        raise ValueError("final test needs --final and --method_manifest registered before prediction")
    protocol, records = protocol_records(protocol_path, split)
    metadata, entries = read_predictions(prediction_path)
    required = {"protocol_id": protocol["protocol_id"], "split": split,
                "train_uid_hash": protocol["splits"]["train"]["uid_hash"]}
    if any(metadata.get(k) != v for k, v in required.items()) or not metadata.get("method") or "training_seed" not in metadata:
        raise ValueError("prediction metadata differs from protocol; do not relabel a different training/evaluation population")
    if split == "test":
        verify_method(method_manifest, protocol, metadata)
    result = {"protocol_id": protocol["protocol_id"], "scorer_sha256": scorer_hash(), "dataset": protocol["dataset_name"],
              "method": metadata["method"], "training_seed": metadata["training_seed"], "split": split,
              "train_uid_hash": required["train_uid_hash"], "evaluated_uid_hash": protocol["splits"][split]["uid_hash"],
              "n_documents": len(records), "n_train_documents": protocol["splits"]["train"]["n_documents"],
              "n_train_used": metadata.get("n_train_used", protocol["splits"]["train"]["n_documents"]),
              "method_config_hash": metadata.get("method_config_hash"),
              "compute": metadata.get("compute", {}),
              "raw": score_records(records, entries), "status": "completed", "prediction_sha256": file_hash(prediction_path),
              "prediction_path": portable(prediction_path), "method_metadata": metadata,
              "test_exposure_status": protocol["test_exposure_status"],
              "scope": "Common protocol; external training UID use is declared and must be audited separately."}
    write_json(output, result)
    return result


def aggregate(protocol_path, result_paths, output_dir, plan_path=None):
    protocol = read_protocol(protocol_path)
    rows, seen, evaluations, splits, configurations = [], set(), [], set(), {}
    for path in result_paths:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        split = result["split"]
        if result.get("status") != "completed" or result.get("protocol_id") != protocol["protocol_id"] or result.get("scorer_sha256") != scorer_hash():
            raise ValueError("comparison requires completed results from exactly the frozen dataset/scorer contract")
        if result["evaluated_uid_hash"] != protocol["splits"][split]["uid_hash"] or result["train_uid_hash"] != protocol["splits"]["train"]["uid_hash"]:
            raise ValueError("comparison sample sets differ")
        key = (result["method"], result["training_seed"])
        if key in seen:
            raise ValueError("duplicate method/seed would inflate run count")
        seen.add(key); splits.add(split)
        configuration = result.get("method_config_hash")
        if result["method"] in configurations and configurations[result["method"]] != configuration:
            raise ValueError("different model configurations cannot be aggregated as seed-only repetitions")
        configurations[result["method"]] = configuration
        evaluations.append({"path": portable(path), "sha256": file_hash(path)})
        rows.append({"method": result["method"], "seed": result["training_seed"], "status": "completed", "split": split,
                     "n_train": protocol["splits"]["train"]["n_documents"], "n_test_or_dev": result["n_documents"],
                     "n_train_used": result.get("n_train_used"),
                     "training_seconds": result.get("compute", {}).get("training_seconds"),
                     "peak_training_vram_bytes": result.get("compute", {}).get("peak_training_vram_bytes"),
                     "inference_seconds": result.get("compute", {}).get("inference_seconds"),
                     "selective_coverage": result.get("selective", {}).get("metrics", {}).get("coverage"),
                     "selective_risk": result.get("selective", {}).get("target_empirical_risk"),
                     "macro_f1": result["raw"]["macro_f1"], "ai_f1": result["raw"]["ai_f1"],
                     "native_boundary_mae": result["raw"].get("native_boundary_mae"), "span_f1": result["raw"]["span_f1"],
                     "result": portable(path)})
    if len(splits) > 1:
        raise ValueError("dev and test results need separate comparison tables")
    if plan_path:
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
        for method in plan["methods"]:
            if not any(row["method"] == method["method"] for row in rows):
                rows.append({"method": method["method"], "seed": None, "status": method["status"], "split": None,
                             "n_train": protocol["splits"]["train"]["n_documents"], "n_test_or_dev": None,
                             "n_train_used": None, "training_seconds": None, "peak_training_vram_bytes": None,
                             "inference_seconds": None, "selective_coverage": None, "selective_risk": None,
                             "macro_f1": None, "ai_f1": None, "native_boundary_mae": None, "span_f1": None,
                             "result": method.get("reason", "not run")})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        columns = ["method", "seed", "status", "split", "n_train", "n_train_used", "n_test_or_dev", "macro_f1", "ai_f1", "native_boundary_mae", "span_f1", "training_seconds", "peak_training_vram_bytes", "inference_seconds", "selective_coverage", "selective_risk", "result"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    grouped = []
    for method in sorted({row["method"] for row in rows}):
        observed = [r for r in rows if r["method"] == method and r["status"] == "completed"]
        item = {"method": method, "n_runs": len(observed), "status": "completed" if observed else next(r["status"] for r in rows if r["method"] == method)}
        for metric in ["macro_f1", "ai_f1", "native_boundary_mae", "span_f1"]:
            values = [r[metric] for r in observed if r[metric] is not None]
            item[metric + "_mean"] = float(np.mean(values)) if values else None
            item[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        grouped.append(item)
    lines = ["# Common-protocol results", "", "Observed artifacts only. No superiority claim; missing results stay pending.", "",
             "| Method | Status | Runs | Word macro-F1 | Native boundary MAE |", "|---|---|---:|---:|---:|"]
    row_end = chr(92) * 2
    tex = ["Method & Status & Runs & Word macro-F1 & Native boundary MAE " + row_end]
    for item in grouped:
        scores = []
        for metric in ["macro_f1", "native_boundary_mae"]:
            mean, std = item[metric + "_mean"], item[metric + "_std"]
            scores.append("--" if mean is None else f"{mean:.6f}" + (f" +/- {std:.6f}" if std is not None else ""))
        lines.append(f"| {item['method']} | {item['status']} | {item['n_runs']} | {scores[0]} | {scores[1]} |")
        label = item["method"].replace("_", chr(92) + "_").replace("&", chr(92) + "&").replace("%", chr(92) + "%")
        tex.append(f"{label} & {item['status'].replace('_', ' ')} & {item['n_runs']} & {scores[0]} & {scores[1]} " + row_end)
    (output_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    write_json(output_dir / "summary.json", {"protocol_id": protocol["protocol_id"], "scorer_sha256": scorer_hash(),
               "groups": grouped, "sources": evaluations, "note": "std undefined for one run; no token-IID significance or held-out superiority implied"})
    return grouped
