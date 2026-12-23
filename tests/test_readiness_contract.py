"""Independent counterexamples, reference parity and frozen comparison contracts."""
import argparse
import ast
import json
from pathlib import Path
import sys
from typing import List

import numpy as np
import pytest
import torch

from provseg.configuration import REPO, load_config
from provseg.data.alignment import semeval_view, project_boundary, native_boundary_labels
from provseg.data.loaders.pasted import load_file
from provseg.eval.benchmark import native_boundary_metrics, score_records
from provseg.eval.metrics import boundary_mae, ratio_mae, risk_coverage, window_diff, _majority
from provseg.features.token_features import distribution_features, FEAT_NAMES, FEATURE_SCHEMA
from provseg.protocol import create_protocol, read_protocol, protocol_records, digest
from provseg.comparison import write_predictions, evaluate_external, freeze_method, aggregate
from provseg.provenance import file_hash, write_json

sys.path.insert(0, str(REPO / "scripts"))
from _baseline_io import load as baseline_load, signed_run


def reference_function(path, name, globals):
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8-sig")).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), globals)
    return globals[name]


def fixture_data(tmp_path, n=2):
    rows, arrays = [], {}
    for split in ["train", "dev", "cal", "test"]:
        for i in range(n):
            text = f"doc_{split}_{i} H0 H1  A0 A1 A2"
            words, labels, meta = semeval_view(text, 4)
            uid = f"{split}:{i}"
            meta.update(uid=uid, original_id=uid, original_split=split)
            rows.append({"dataset": "fixture", "doc_id": uid, "words": words, "labels": labels, "split": split, "meta": meta})
            arrays[uid] = np.array([[(-1 if word.startswith('A') else 1) + j * .01 for j in range(8)] for word in words], dtype=np.float32)
    data, feature = tmp_path / "fixture.jsonl", tmp_path / "fixture.npz"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    np.savez(feature, **arrays)
    write_json(feature.with_suffix(".meta.json"), {"feature_schema": FEATURE_SCHEMA, "feature_names": FEAT_NAMES,
               "sha256": file_hash(feature), "data_sha256": file_hash(data), "uids": sorted(arrays)})
    return data, feature, rows


def test_native_space_coordinates_are_preserved_without_gold_clipping():
    words, labels, meta = semeval_view("  Alpha\nBeta  Gamma ", 4)
    assert words == ["Alpha", "Beta", "Gamma"] and labels == [0, 0, 1]
    record = {"words": words, "labels": labels, "meta": meta}
    assert project_boundary(record, labels) == 4
    assert project_boundary(record, [1, 1, 1]) == 0
    assert project_boundary(record, [0, 0, 0]) == 6
    assert native_boundary_labels(record, 4) == labels
    for boundary in range(7):
        semeval_view("  Alpha\nBeta  Gamma ", boundary)
    with pytest.raises(ValueError, match="outside"):
        semeval_view("a", 2)


def test_boundary_endpoints_and_native_gold_not_reconstructed_from_model_labels():
    assert boundary_mae([np.array([1]*4), np.array([0, 0, 1, 1])], [np.array([0]*4), np.array([0, 0, 1, 1])]) == 2
    words, labels, meta = semeval_view(" a", 1)
    # The empty native token makes word labels insufficient to recover gold=1.
    # Scoring must retain that gold and report the projection error, not silently set gold=0.
    record = {"words": words, "labels": labels, "meta": meta}
    assert native_boundary_metrics([record], [{"pred": [1]}])["native_boundary_mae"] == 1
    assert native_boundary_metrics([record], [{"native_boundary": 1}])["native_boundary_mae"] == 0


def test_windowdiff_reference_exhaustive_small_sequences():
    import itertools
    path = REPO.parent / "CodeThamKhao/WCP_DetectLLMSegmentation/scripts/metrics.py"
    reference = reference_function(path, "window_difference", {"np": np, "List": List})
    for n in [2, 3, 4]:
        for g in itertools.product([0, 1], repeat=n):
            for p in itertools.product([0, 1], repeat=n):
                assert window_diff([np.array(g)], [np.array(p)]) == reference(list(g), list(p))


def test_ties_and_unknown_cannot_produce_fake_improvements():
    g, p, c = np.array([0, 0, 1, 1]), np.zeros(4, int), np.full(4, .5)
    assert risk_coverage([g], [p], [c])[2] == .5
    assert risk_coverage([g[::-1]], [p], [c])[2] == .5
    assert np.isnan(ratio_mae([np.array([0, 1])], [np.array([2, 2])]))
    assert _majority(np.array([1, 0])) == 1


def test_binoculars_direction_matches_upstream_entropy():
    import transformers
    entropy = reference_function(REPO.parent / "refs/Binoculars/binoculars/metrics.py", "entropy",
        {"np": np, "torch": torch, "transformers": transformers, "softmax_fn": torch.nn.Softmax(-1),
         "ce_loss_fn": torch.nn.CrossEntropyLoss(reduction="none")})
    obs, perf = torch.tensor([[[.9, .1], [.8, .2]]]), torch.tensor([[[.4, .6], [.3, .7]]])
    enc = type("Encoding", (), {"input_ids": torch.tensor([[0, 1]])})()
    stats = distribution_features(obs.log(), perf.log(), enc.input_ids)
    assert float(stats[-1].mean()) == pytest.approx(float(entropy(obs.log(), perf.log(), enc, 99)[0]))
    assert not torch.allclose(stats[3], stats[-1])


def test_pasted_targets_are_explicit_and_not_conflated(tmp_path):
    path = tmp_path / "pasted.json"
    path.write_text(json.dumps([{"index": 1, "text": "one two three four </s> five six seven eight", "label": [0, 1], "src": "news_machine"}]))
    ptd = list(load_file(path, "pasted_ptd", "test", target="paraphrase"))[0]
    provenance = list(load_file(path, "pasted_origin", "test", target="provenance"))[0]
    assert ptd.labels == [0]*4 + [1]*4 and provenance.labels == [1]*8
    assert ptd.meta["sentence_intervals"] == [[0, 4], [4, 8]]
    assert ptd.meta["label_names"][0] == "NotParaphrased"


def test_baseline_missing_uid_fails_and_seed_changes_signature(tmp_path):
    data, feature, rows = fixture_data(tmp_path)
    with np.load(feature) as old:
        arrays = {k: old[k] for k in old.files if k != "dev:1"}
    np.savez(feature, **arrays)
    with pytest.raises(ValueError, match="coverage"):
        baseline_load("fixture", str(tmp_path), str(tmp_path), "fdg")
    args = argparse.Namespace(data_path=str(data), feature_path=str(feature), protocol_manifest=None,
                              ds="fixture", data=str(tmp_path), feats=str(tmp_path), out=str(tmp_path / "runs"), seed=13)
    first = signed_run(args, "mrf_adapter")
    args.seed = 42
    second = signed_run(args, "mrf_adapter")
    assert first[0] != second[0] and first[1] != second[1]


def test_protocol_and_external_scoring_use_exact_same_ids_and_reject_unknown(tmp_path):
    data, feature, rows = fixture_data(tmp_path)
    protocol = tmp_path / "protocol.json"
    value = create_protocol(data, protocol, tmp_path / "selected.jsonl", ntrain=1, data_seed=27)
    manifest, dev = protocol_records(protocol, "dev")
    entries = {r["meta"]["uid"]: {"pred": r["labels"], "split": "dev"} for r in dev}
    predictions = tmp_path / "predictions.jsonl"
    meta = {"protocol_id": value["protocol_id"], "split": "dev", "train_uid_hash": value["splits"]["train"]["uid_hash"],
            "method": "control", "training_seed": 13}
    write_predictions(predictions, meta, entries)
    result = evaluate_external(protocol, predictions, "dev", tmp_path / "evaluation.json")
    assert result["raw"]["macro_f1"] == 1 and result["raw"]["native_boundary_mae"] == 0
    removed = entries.pop(next(iter(entries)))
    with pytest.raises(ValueError, match="coverage"):
        score_records(dev, entries)
    entries[dev[0]["meta"]["uid"]] = {"pred": [2]*6}
    with pytest.raises(ValueError, match="binary"):
        score_records(dev, entries)
    with pytest.raises(ValueError, match="final test"):
        evaluate_external(protocol, predictions, "test", tmp_path / "bad.json")
    value["data_seed"] = 99
    protocol.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="modified"):
        read_protocol(protocol)


def test_frozen_external_method_and_comparison_table(tmp_path):
    data, _, _ = fixture_data(tmp_path)
    protocol = tmp_path / "protocol.json"
    value = create_protocol(data, protocol, tmp_path / "selected.jsonl", ntrain=1)
    _, rows = protocol_records(protocol, "test")
    artifact, source = tmp_path / "model.bin", tmp_path / "method.py"
    artifact.write_bytes(b"fixture model")
    source.write_text("# deterministic test fixture\n")
    registration = tmp_path / "method.json"
    freeze_method(protocol, "control", 13, [artifact], [source], registration)
    prediction = tmp_path / "pred.jsonl"
    write_predictions(prediction, {"method": "control", "training_seed": 13, "split": "test",
        "protocol_id": value["protocol_id"], "train_uid_hash": value["splits"]["train"]["uid_hash"]},
        {r["meta"]["uid"]: {"native_boundary": 4} for r in rows})
    result_path = tmp_path / "evaluation.json"
    evaluate_external(protocol, prediction, "test", result_path, True, registration)
    grouped = aggregate(protocol, [result_path], tmp_path / "tables")
    assert grouped[0]["native_boundary_mae_mean"] == 0 and grouped[0]["macro_f1_std"] is None
    assert (tmp_path / "tables/table.tex").read_text().splitlines()[0].endswith(chr(92)*2)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate(protocol, [result_path, result_path], tmp_path / "bad_tables")
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        evaluate_external(protocol, prediction, "test", result_path, True, registration)


def test_cache_and_baseline_numerical_failures_are_explicit(tmp_path):
    from provseg.data.torch_data import FeatureStore
    from _baseline_io import dump
    from _baseline_io import word_scores
    with pytest.raises(FloatingPointError, match="language-model logits"):
        distribution_features(torch.tensor([[float("nan"), 0.]]), torch.zeros(1, 2), torch.tensor([0]))
    with pytest.raises(FloatingPointError, match="baseline feature"):
        word_scores(np.full((2, 8), np.inf), "fdg")
    data, feature, rows = fixture_data(tmp_path)
    with np.load(feature) as old:
        arrays = {k: old[k] for k in old.files}
    arrays["train:0"][0, 0] = np.inf
    np.savez(feature, **arrays)
    store = FeatureStore([feature], feat_idx=[0])
    with pytest.raises((ValueError, FloatingPointError), match="[Ii]nf|finite"):
        store.fit_norm([r["meta"]["uid"] for r in rows])
    with pytest.raises(ValueError, match="counts"):
        dump(tmp_path, "bad", "fixture", "adapter", [(rows[0], None)], [], [])
    with pytest.raises(ValueError, match="invalid"):
        dump(tmp_path, "bad", "fixture", "adapter", [(rows[0], None)], [np.full(6, np.nan)], [np.zeros(6)])


def test_protocol_cli_roundtrip_signs_configuration_and_honors_inference_batch(tmp_path):
    from provseg.cli import main
    from provseg import workflow
    from provseg.comparison import read_predictions
    data, feature, rows = fixture_data(tmp_path)
    protocol, selected = tmp_path / "protocol.json", tmp_path / "selected.jsonl"
    value = create_protocol(data, protocol, selected, ntrain=2)
    meta = json.loads(feature.with_suffix(".meta.json").read_text())
    meta.update(synthetic=True, data_sha256=file_hash(selected))
    # This fixture is explicitly marked synthetic in its protocol too.
    for row in rows:
        row["meta"]["synthetic"] = True
    data2 = tmp_path / "synthetic.jsonl"
    data2.write_text("".join(json.dumps(r) + "\n" for r in rows))
    protocol, selected = tmp_path / "synthetic_protocol.json", tmp_path / "synthetic_selected.jsonl"
    create_protocol(data2, protocol, selected, ntrain=2)
    meta["data_sha256"] = file_hash(selected)
    write_json(feature.with_suffix(".meta.json"), meta)
    runs = tmp_path / "runs"
    main(["train", "--protocol_manifest", str(protocol), "--train_feature_paths", str(feature),
          "--eval_feature_path", str(feature), "--no-use_context", "--feature_names", "ll_obs", "bino_xent",
          "--evidence_families", "a:ll_obs", "b:bino_xent", "--epochs", "1", "--batch_size", "2",
          "--ntrain", "2", "--max_words", "8", "--device", "cpu", "--no-bf16",
          "--output_dir", str(runs), "--run_name", "contract", "--method_name", "fixture"])
    run = runs / "contract"
    config = json.loads((run / "resolved_config.json").read_text())
    assert config["training"]["selection_metric"] == "native_boundary_mae"
    assert workflow.verify_run(run)["best_dev_f1"] is None
    main(["evaluate", "--checkpoint_dir", str(run), "--batch_size", "1", "--no-abstention", "--device", "cpu"])
    result_path = next(run.glob("evaluations/*/evaluation_*.json"))
    result = json.loads(result_path.read_text())
    _, entries = read_predictions(result["portable_prediction_path"])
    assert all("selection_confidence" in item for item in entries.values())
    rescored = evaluate_external(protocol, result["portable_prediction_path"], "dev", tmp_path / "rescored.json")
    for metric in ["macro_f1", "native_boundary_mae", "aurc"]:
        assert result["raw"][metric] == pytest.approx(rescored["raw"][metric])
    with pytest.raises(ValueError, match="not an inference"):
        main(["evaluate", "--checkpoint_dir", str(run), "--epochs", "3", "--print_config"])
    from unittest.mock import patch
    with patch("provseg.workflow.implementation_hash", return_value="different source"):
        with pytest.raises(ValueError, match="checkpoint source changed"):
            workflow.verify_run(run)
    (run / "resolved_config.json").write_text(json.dumps({**config, "name": "tampered"}))
    with pytest.raises(ValueError, match="modified artifact"):
        workflow.verify_run(run)
