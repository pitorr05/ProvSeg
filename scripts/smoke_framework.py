"""End-to-end synthetic protocol smoke, not a real-data quality benchmark.

One framework/engine. Exercises frozen IDs, train/reload, native scoring,
calibration, portable predictions, a later-added deterministic control and tables.
No pretrained models or external APIs. --device cuda verifies the head only;
the README's separate real-data GPU smoke also exercises Qwen/DeBERTa.
"""
from pathlib import Path
import argparse
import contextlib
import json
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from provseg.configuration import load_config, REPO, resolved_path, validate_config
from provseg.data.alignment import semeval_view
from provseg.features.token_features import FEATURE_SCHEMA, FEAT_NAMES
from provseg.protocol import create_protocol, portable, protocol_records
from provseg.provenance import write_json, file_hash, implementation_hash
from provseg.comparison import write_predictions, evaluate_external, aggregate
from provseg import workflow


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[13, 21, 42])
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; GPU smoke remains pending")
    root = resolved_path(a.output_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("smoke output already exists; choose a new folder")
    root.mkdir(parents=True, exist_ok=True)
    rows, arrays = [], {}
    for split, count in [("train", 12), ("dev", 4), ("cal", 4), ("test", 4)]:
        for i in range(count):
            prefix = 2 + i % 3
            human = [f"doc_{split}_{i}"] + [f"H{j}" for j in range(prefix - 1)]
            ai = [f"AI{j}" for j in range(6 - prefix)]
            words, labels, metadata = semeval_view(" ".join(human) + "  " + " ".join(ai), prefix + 1)
            uid = f"{split}:{i}"
            metadata.update(uid=uid, synthetic=True, dataset_release="synthetic_marker_fixture")
            rows.append({"dataset": "synthetic_marker", "doc_id": uid, "words": words, "labels": labels,
                         "split": split, "generator": "synthetic", "meta": metadata})
            arrays[uid] = np.array([[(-1 if word.startswith("AI") else 1) + j*.01 for j in range(8)] for word in words], np.float32)
    data = root / "original.jsonl"
    data.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    protocol = root / "protocol.json"
    value = create_protocol(data, protocol, root / "selected.jsonl", ntrain=12)
    feature = root / "synthetic_features.npz"
    np.savez(feature, **arrays)
    write_json(feature.with_suffix(".meta.json"), {"feature_schema": FEATURE_SCHEMA, "feature_names": FEAT_NAMES,
               "sha256": file_hash(feature), "data_sha256": value["data"]["sha256"], "uids": sorted(arrays),
               "synthetic": True, "definition": "Lexical markers, not language-model statistics; integration fixture only."})
    config = load_config(REPO / "configs/framework.yaml")
    config["name"] = "ProvSeg-synthetic"
    config["paths"].update(runs=portable(root / "runs"), results=portable(root / "results"))
    config["data"].update(dataset="synthetic_marker", train_datasets=["synthetic_marker"],
        train_data_paths=[portable(root / "selected.jsonl")], eval_data_path=portable(root / "selected.jsonl"), protocol_manifest=portable(protocol))
    config["features"].update(train_feature_paths=[portable(feature)], eval_feature_path=portable(feature))
    config["model"].update(context="", evidence_families=["likelihood:ll_obs,ll_perf", "distribution:ent_obs,bino_xent,fdg_z,log_rank"])
    config["training"].update(epochs=a.epochs, batch_size=4, window=16, train_cap=0, dev_cap=0, limit=0,
        learning_rate=.001, encoder_learning_rate=.001, bf16=False, device=a.device, selection_metric="native_boundary_mae")
    validate_config(config)
    results, losses = [], []
    with (root / "execution.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        for seed in a.seeds:
            name = f"synthetic_s{seed}"
            workflow.train(config, name, seed)
            run = resolved_path(config["paths"]["runs"]) / name
            raw_config = json.loads(json.dumps(config)); raw_config["abstention"] = False
            workflow.evaluate(raw_config, run)
            workflow.calibrate(config, run)
            result = workflow.evaluate(config, run)
            results.append(result)
            report = json.loads(result.read_text())
            external = root / f"external_rescore_s{seed}.json"
            rescored = evaluate_external(protocol, Path(report["portable_prediction_path"]), "dev", external)
            for metric in ["macro_f1", "native_boundary_mae", "aurc"]:
                assert np.isclose(report["raw"][metric], rescored["raw"][metric], rtol=1e-7, atol=1e-9), metric
            metadata = workflow.verify_run(run)
            losses.append({"seed": seed, "first_loss": metadata["history"][0]["train_loss"],
                           "last_loss": metadata["history"][-1]["train_loss"], "best_dev_score": metadata["best_dev_selection_score"]})
            workflow.train(config, name, seed)  # signed resume; must not retrain
        _, dev = protocol_records(protocol, "dev")
        control_predictions = root / "lexical_control.jsonl"
        write_predictions(control_predictions, {"method": "Synthetic lexical control", "training_seed": None, "split": "dev",
            "protocol_id": value["protocol_id"], "train_uid_hash": value["splits"]["train"]["uid_hash"],
            "n_train_used": 0, "training_regime": "deterministic_text_rule; synthetic_fixture_only"},
            {r["meta"]["uid"]: {"pred": [int(word.startswith("AI")) for word in r["words"]]} for r in dev})
        control_result = root / "control_result.json"
        evaluate_external(protocol, control_predictions, "dev", control_result)
        aggregate(protocol, [*results, control_result], root / "tables")
    write_json(root / "integration_summary.json", {"status": "completed", "implementation": implementation_hash(),
        "protocol_id": value["protocol_id"], "seeds": a.seeds, "device": a.device, "losses": losses,
        "n_comparisons": len(results) + 1, "evaluations": [portable(p) for p in results],
        "limitations": "Synthetic lexical markers, no pretrained context/scorers. Software/mechanism exercise only; no real-data superiority."})
    print("Completed synthetic integration:", root / "integration_summary.json")


if __name__ == "__main__":
    main()
