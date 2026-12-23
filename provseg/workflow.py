"""Artifact-oriented stages for one framework, not separate experimental models.

Design templates: RACE's configuration/runner separation; DomainBed validation
selection; official SeqXGPT computation. No upstream code is copied here.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

from .configuration import REPO, resolved_path, trainer_args, evaluation_data_path, evaluation_feature_path
from .conformal.selective import SelectiveCalibrator
from .data.torch_data import load_records
from .eval.metrics import all_metrics
from .provenance import file_hash, implementation_hash, write_json


def train(config, name, seed, dry_run=False):
    verify_protocol_inputs(config)
    arguments = trainer_args(config, name, seed)
    print("python -m provseg.training.engine " + subprocess.list2cmdline(arguments))
    if not dry_run:
        from .training.engine import main
        main(arguments + ["--resolved_config_json", json.dumps(config, sort_keys=True)])


def verify_protocol_inputs(config):
    path = config["data"].get("protocol_manifest")
    if not path:
        return
    from .protocol import protocol_records, read_protocol
    from .features.token_features import FEATURE_SCHEMA, FEAT_NAMES
    manifest = read_protocol(resolved_path(path))
    for split in ["train", "dev", "cal", "test"]:
        protocol_records(resolved_path(path), split)
    if config["features"]["kind"] != "contrast":
        raise ValueError("the current publication protocol requires the explicitly versioned contrast cache")
    for feature in set([evaluation_feature_path(config), *[resolved_path(p) for p in config["features"]["train_feature_paths"]]]):
        meta = json.loads(feature.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if (meta.get("feature_schema") != FEATURE_SCHEMA or meta.get("feature_names") != FEAT_NAMES or
                meta.get("data_sha256") != manifest["data"]["sha256"] or meta.get("sha256") != file_hash(feature)):
            raise ValueError("feature cache/schema/data contract differs; extract into a new cache")
        if meta.get("synthetic") and manifest["purpose"] != "synthetic_integration":
            raise ValueError("synthetic features cannot certify a real-data publication experiment")
        if not meta.get("synthetic"):
            for key in ["observer", "performer", "observer_revision", "performer_revision"]:
                if meta.get("requested_" + key, meta.get(key)) != config["features"][key]:
                    raise ValueError(f"feature cache {key} differs from requested extractor")
            if meta.get("max_tokens") != config["training"]["max_tokens"]:
                raise ValueError("feature cache token window differs from requested extractor")
        if 6 in config["features"]["columns"] and not meta.get("rep_direction_fitted"):
            raise ValueError("rep feature requires a train-fitted direction recorded in the cache")
        expected = {u for split in manifest["splits"].values() for u in split["uids"]}
        if set(meta["uids"]) != expected:
            raise ValueError("publication cache must cover every frozen train/dev/cal/test UID")


def calibration_path(config, run):
    explicit = config["paths"].get("calibration_file", "")
    if explicit:
        return resolved_path(explicit)
    policy = confidence_policy(config)
    key = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()[:12]
    return run / f"calibration_{config['data']['dataset']}_{key}.json"


def confidence_policy(config):
    """Bind fitted thresholds to the exact decision/confidence computation."""
    return {"model": config["model"], "feature_kind": config["features"]["kind"],
            "feature_columns": config["features"]["columns"], "calibration": config["calibration"],
            "inference_numerics": {k: config["training"][k] for k in ["batch_size", "bf16"]}}


def frozen_inputs(config, run):
    value = {"checkpoint_sha256": file_hash(run / "checkpoint.pt"), "implementation": implementation_hash(),
             "data_sha256": file_hash(evaluation_data_path(config)),
             "features_sha256": file_hash(evaluation_feature_path(config)), "config": config}
    if config["abstention"]:
        value["calibration_sha256"] = file_hash(calibration_path(config, run))
    return value


def run_path(config, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else resolved_path(config["paths"]["runs"]) / path


def verify_run(run):
    done = json.loads((run / "completed.json").read_text(encoding="utf-8"))
    for path, checksum in done["files"].items():
        if file_hash(run / path) != checksum:
            raise ValueError(f"corrupt or modified artifact: {run / path}")
    metadata = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    if metadata.get("contract", {}).get("implementation") != implementation_hash():
        raise ValueError("checkpoint source changed; use the original source snapshot or retrain under the new implementation")
    return metadata


def export_split(config, run, split, explain=False):
    """Inference in an isolated folder, leaving training predictions unchanged."""
    from .training.engine import main
    verify_protocol_inputs(config)
    metadata = verify_run(run)
    # Preserve the trained feature representation; dataset/path changes must be
    # deliberate and are recorded with the inference artifact.
    if config["features"]["kind"] != metadata["feat_kind"]:
        raise ValueError("feature kind differs from trained checkpoint")
    if metadata["feat_kind"] == "contrast" and config["features"]["columns"] != [int(v) for v in metadata["feat_cols"].split(",")]:
        raise ValueError("feature columns differ from trained checkpoint")
    resolved = run / "resolved_config.json"
    if resolved.exists():
        trained = json.loads(resolved.read_text(encoding="utf-8"))["model"]
        legacy = {"decoder": "bmes", "robust_weight": 0.5, "group_dropout": False, "evidence_families": [],
                  "require_coalition_consensus": True}
        if any(trained.get(k, legacy.get(k)) != v for k, v in config["model"].items() if k != "stability_confidence"):
            raise ValueError("model configuration differs from trained checkpoint; retrain this ablation")
    dataset = config["data"]["dataset"]
    source_path = evaluation_data_path(config)
    feature_path = evaluation_feature_path(config)
    signature = hashlib.sha256((file_hash(run / "checkpoint.pt") + file_hash(source_path) + file_hash(feature_path)
                                + implementation_hash() + split + str(explain) + str(config["training"]["limit"])
                                  + str(config["model"]["stability_confidence"])
                                  + json.dumps({k: config["training"][k] for k in ["batch_size", "bf16", "device"]}, sort_keys=True)).encode()).hexdigest()
    name = f"{dataset}_{split}_{signature[:12]}" + ("_explain" if explain else "")
    out = resolved_path(config["paths"]["inference_output_dir"]) if config["paths"]["inference_output_dir"] else run / "evaluations"
    prediction = out / name / f"pred_{dataset}.pkl"
    signature_file = out / name / "export_complete.json"
    if signature_file.exists():
        completed = json.loads(signature_file.read_text(encoding="utf-8"))
        hashes = completed.get("files", {})
        if completed["signature"] == signature and hashes and all(
            (out / name / rel).is_file() and file_hash(out / name / rel) == checksum for rel, checksum in hashes.items()
        ):
            return prediction
        raise ValueError("inference output exists but integrity verification failed")
    args = trainer_args(config, name, metadata["seed"]) + ["--checkpoint", str(run), "--out", str(out),
           "--predict_splits", split]
    if explain:
        args.append("--shapley")
    main(args)
    hashes = {p.name: file_hash(p) for p in prediction.parent.iterdir() if p.is_file() and p.name != "export_complete.json"}
    write_json(signature_file, {"signature": signature, "files": hashes})
    return prediction


def aligned_predictions(config, path, split):
    """Only loads trusted locally generated prediction pickles; rejects omissions."""
    with path.open("rb") as handle:
        predictions = pickle.load(handle)
    dataset = config["data"]["dataset"]
    records = load_records([evaluation_data_path(config)],
                           {split}, config["training"]["limit"])
    expected = {r["meta"]["uid"] for r in records}
    found = {u for u, item in predictions.items() if u != "__meta__" and item["split"] == split}
    if not expected or expected != found:
        raise ValueError(f"prediction coverage mismatch: expected {len(expected)}, found {len(found)}")
    gold, pred, prob = [], [], []
    for record in records:
        item = predictions[record["meta"]["uid"]]
        gold.append(np.asarray(record["labels"]))
        pred.append(np.asarray(item["pred"]))
        prob.append(np.asarray(item["prob"]))
        if len(gold[-1]) != len(pred[-1]) or prob[-1].shape != (len(pred[-1]), 2):
            raise ValueError("prediction/record alignment mismatch")
    return gold, pred, prob


def calibrate(config, run):
    prediction = export_split(config, run, "cal")
    gold, pred, prob = aligned_predictions(config, prediction, "cal")
    dataset = config["data"]["dataset"]
    records = load_records([evaluation_data_path(config)],
                           {"cal"}, config["training"]["limit"])
    identifiers = [r["doc_id"] for r in records]
    groups = identifiers if len(set(identifiers)) < len(identifiers) else None
    with prediction.open("rb") as handle:
        dump = pickle.load(handle)
    ambiguity = [dump[r["meta"]["uid"]].get("ambiguity", np.zeros(len(r["words"]))) for r in records]
    calibrator = SelectiveCalibrator(**config["calibration"]).fit(pred, prob, gold, group_ids=groups, ambig=ambiguity)
    artifact = {"calibrator": asdict(calibrator), "checkpoint_sha256": file_hash(run / "checkpoint.pt"),
                "calibration_prediction_sha256": file_hash(prediction), "implementation": implementation_hash(),
                "data_sha256": file_hash(evaluation_data_path(config)),
                "features_sha256": file_hash(evaluation_feature_path(config)), "confidence_policy": confidence_policy(config)}
    path = calibration_path(config, run)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != artifact:
            raise ValueError("different calibration artifact already exists; use a new frozen run")
    else:
        write_json(path, artifact)
    print(f"Calibration target={calibrator.risk_target}, certified={calibrator.certified}, threshold={calibrator.lam}")
    return path


def evaluate(config, run, split="dev", protocol=None, method=None):
    dataset = config["data"]["dataset"]
    if split == "test":
        if not protocol:
            raise ValueError("test requires an explicit frozen protocol")
        frozen = json.loads(Path(protocol).read_text(encoding="utf-8"))
        expected = frozen_inputs(config, run)
        if any(frozen.get(k) != v for k, v in expected.items()):
            raise ValueError("frozen protocol does not match checkpoint, implementation, config or data")
    prediction = export_split(config, run, split)
    gold, pred, prob = aligned_predictions(config, prediction, split)
    records = load_records([evaluation_data_path(config)], {split}, config["training"]["limit"])
    with prediction.open("rb") as handle:
        dump = pickle.load(handle)
    ambiguity = [dump[r["meta"]["uid"]].get("ambiguity", np.zeros(len(r["words"]))) for r in records]
    confidence_rule = SelectiveCalibrator(**config["calibration"])
    confidences = [confidence_rule.confidence(p, pr, u) for p, pr, u in zip(pred, prob, ambiguity)]
    for record, confidence in zip(records, confidences):
        dump[record["meta"]["uid"]]["selection_confidence"] = confidence
    from .eval.benchmark import score_records
    raw = score_records(records, {r["meta"]["uid"]: dump[r["meta"]["uid"]] for r in records})
    raw.update(all_metrics(gold, pred, prob, confidences=confidences))
    result = {"dataset": dataset, "split": split, "n_documents": len(gold),
              "raw": raw, "checkpoint_sha256": file_hash(run / "checkpoint.pt"),
              "prediction_path": str(prediction), "abstention": config["abstention"]}
    run_meta = verify_run(run)
    result["compute"] = {"training_seconds": run_meta.get("training_seconds"),
                         "peak_training_vram_bytes": run_meta.get("peak_vram_bytes"),
                         "device": config["training"]["device"],
                         "inference_seconds": dump["__meta__"].get("inference_seconds"),
                         "inference_peak_vram_bytes": dump["__meta__"].get("inference_peak_vram_bytes"),
                         "inference_scope": dump["__meta__"].get("inference_scope"),
                         "inference_head_passes": 1 + len(config["model"]["evidence_families"] or ["statistics", *(["context"] if config["model"]["context"] else [])])
                             if config["model"]["decoder"] == "coalition_robust" else 1}
    if config["data"].get("protocol_manifest"):
        from .protocol import read_protocol
        protocol_value = read_protocol(resolved_path(config["data"]["protocol_manifest"]))
        metadata = verify_run(run)
        result.update(protocol_id=protocol_value["protocol_id"], scorer_sha256=protocol_value["scorer"]["sha256"],
                      evaluated_uid_hash=protocol_value["splits"][split]["uid_hash"],
                      method=method or config["name"], training_seed=metadata["seed"], status="completed",
                      train_uid_hash=protocol_value["splits"]["train"]["uid_hash"])
        from .comparison import write_predictions
        from .protocol import digest
        method_hash = digest({"model": config["model"], "feature_columns": config["features"]["columns"],
                              "training": {k: v for k, v in config["training"].items() if k not in {"device", "cpu_threads"}}})
        result["method_config_hash"] = method_hash
        result["n_train_used"] = protocol_value["splits"]["train"]["n_documents"]
        policy_hash = digest({"confidence_policy": confidence_policy(config), "method": result["method"]})[:12]
        portable_predictions = prediction.parent / f"predictions_{policy_hash}.jsonl"
        write_predictions(portable_predictions, {"protocol_id": protocol_value["protocol_id"], "split": split,
            "train_uid_hash": result["train_uid_hash"], "method": result["method"], "training_seed": metadata["seed"],
            "method_source_hash": implementation_hash(), "method_config_hash": method_hash,
            "n_train_used": result["n_train_used"], "compute": result["compute"], "checkpoint_sha256": result["checkpoint_sha256"]},
            {r["meta"]["uid"]: dump[r["meta"]["uid"]] for r in records})
        result["portable_prediction_path"] = str(portable_predictions)
    if split == "test":
        result["test_exposure_status"] = frozen["test_exposure_status"]
    if config["abstention"]:
        path = calibration_path(config, run)
        if not path.exists():
            raise ValueError("calibration is required; run the calibrate stage first, or disable abstention explicitly")
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if artifact["checkpoint_sha256"] != result["checkpoint_sha256"] or artifact["implementation"] != implementation_hash():
            raise ValueError("stale calibrator: checkpoint or implementation changed")
        if artifact["data_sha256"] != file_hash(evaluation_data_path(config)):
            raise ValueError("calibration and evaluation dataset contracts differ")
        if (artifact.get("features_sha256") != file_hash(evaluation_feature_path(config)) or
                artifact.get("confidence_policy") != confidence_policy(config)):
            raise ValueError("calibration feature/confidence policy contract differs; recalibrate in a new artifact")
        calibrator = SelectiveCalibrator(**artifact["calibrator"])
        if calibrator.summary.get("source_grouped"):
            records = load_records([evaluation_data_path(config)],
                                   {split}, config["training"]["limit"])
            groups = {}
            for record in records:
                groups.setdefault(record["doc_id"], []).append(record)
            if any(len(rows) > calibrator.max_group_documents for rows in groups.values()):
                raise ValueError("evaluation source group exceeds the declared group-size support")
            if calibrator.risk_target == "word" and any(
                sum(len(r["words"]) for r in rows) > calibrator.max_doc_words for rows in groups.values()
            ):
                raise ValueError("evaluation source group exceeds the declared word support")
        for key, value in config["calibration"].items():
            if getattr(calibrator, key) != value:
                raise ValueError("requested calibration settings differ from the fitted artifact")
        selected = [calibrator.apply(p, pr, u) for p, pr, u in zip(pred, prob, ambiguity)]
        metrics = all_metrics(gold, selected, prob)
        target_key = "document_selective_risk" if calibrator.risk_target == "document" else "selective_risk"
        result["selective"] = {"metrics": metrics, "risk_target": calibrator.risk_target,
                               "target_metric": target_key, "target_empirical_risk": metrics[target_key],
                               "certified_on_calibration": calibrator.certified,
                               "population_scope": "IID documents from calibration population only"}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    path = prediction.parent / f"evaluation_{fingerprint}.json"
    write_json(path, result)
    print(f"Evaluation {dataset}/{split}: {path}")
    return path


def freeze(config, run, destination):
    dataset = config["data"]["dataset"]
    verify_run(run)
    value = {**frozen_inputs(config, run), "test_exposure_status": "historical_exposed",
             "note": "Existing benchmark tests were inspected historically. This is not a new independent holdout."}
    path = Path(destination)
    if path.exists():
        raise FileExistsError("frozen protocol is immutable; choose a new path")
    write_json(path, value)


def prepare(config, from_raw=False):
    dataset = config["data"]["dataset"]
    data = resolved_path(config["paths"]["data"])
    if from_raw:
        if config["data"]["eval_data_path"]:
            raise ValueError("--from-raw uses --set paths.data=...; audit explicit existing files without --from-raw")
        target = data / f"{dataset}.jsonl"
        if target.exists():
            raise FileExistsError("prepare never overwrites existing processed data; select a new paths.data")
        subprocess.run([sys.executable, str(REPO / "scripts" / "build_data.py"), "--only", dataset,
                        "--hf", str(resolved_path(config["paths"]["raw_hf"])),
                        "--refs", str(resolved_path(config["paths"]["references"])), "--out", str(data)], check=True)
    records = load_records([evaluation_data_path(config)])
    counts, groups, texts = {}, {}, {}
    for row in records:
        if len(row["labels"]) != len(row["words"]) or not set(row["labels"]) <= {-1, 0, 1}:
            raise ValueError("invalid label/word schema")
        split = row["split"]
        if split not in {"train", "dev", "cal", "test"}:
            raise ValueError("invalid split")
        counts[split] = counts.get(split, 0) + 1
        groups.setdefault(row["doc_id"], set()).add(split)
        h = hashlib.sha256(" ".join(row["words"]).encode()).hexdigest()
        texts.setdefault(h, set()).add(split)
    report = {"dataset": dataset, "splits": counts,
              "source_overlap_groups": sum(len(v) > 1 for v in groups.values()),
              "exact_text_overlap_groups": sum(len(v) > 1 for v in texts.values()),
              "sha256": file_hash(evaluation_data_path(config))}
    path = resolved_path(config["paths"]["results"]) / f"prepare_{dataset}.json"
    write_json(path, report)
    if report["source_overlap_groups"] or report["exact_text_overlap_groups"]:
        raise ValueError(f"split leakage detected; report saved to {path}; historical data left unchanged")
    print(f"Validated {len(records)} records: {path}")


def extract(config, splits="train,dev,cal", dry_run=False):
    if any(s not in {"train", "dev", "cal", "test"} for s in splits.split(",")):
        raise ValueError("unknown feature split")
    dataset = config["data"]["dataset"]
    folder = resolved_path(config["paths"]["features"])
    kind = config["features"]["kind"]
    target = evaluation_feature_path(config)
    module = "llm_logprob" if kind == "lp4" else "token_features"
    args = [sys.executable, "-m", f"provseg.features.{module}", "--records",
            str(evaluation_data_path(config)), "--out", str(target),
            "--splits", splits, "--limit", str(config["training"]["limit"]),
            "--cap", f"train:{config['training']['train_cap']}",
            "--max_len", str(config["training"]["max_tokens"])]
    args += ["--device", config["training"]["device"], "--bf16" if config["training"]["bf16"] else "--no-bf16"]
    if kind == "lp4":
        args += ["--lms", ",".join(config["features"]["logprob_models"]), "--bs", str(config["features"]["batch_size"])]
    else:
        args += ["--observer", config["features"]["observer"], "--performer", config["features"]["performer"],
                 "--observer_revision", config["features"]["observer_revision"], "--performer_revision", config["features"]["performer_revision"]]
    print(subprocess.list2cmdline(args))
    if not dry_run:
        if target.exists():
            raise FileExistsError("feature extraction never overwrites an existing cache; select a new features path")
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(args, cwd=REPO, check=True)
        meta_path = target.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        write_json(meta_path, {**meta, "command": args, "sha256": file_hash(target),
                   "data_sha256": file_hash(evaluation_data_path(config)), "splits": splits})
