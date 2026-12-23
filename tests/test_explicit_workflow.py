"""The documented named-argument API must run without a user-written YAML."""
import json
import os
import pickle

import numpy as np
import pytest

from provseg.cli import main
from provseg import workflow
from provseg.configuration import REPO
from provseg.data.torch_data import FeatureStore


def test_explicit_files_train_reload_calibrate_and_evaluate(tmp_path):
    data, features, runs, results = [tmp_path / name for name in ["custom.jsonl", "custom.npz", "runs", "results"]]
    records, arrays = [], {}
    for split in ["train", "dev", "cal"]:
        for i in range(2):
            uid = f"{split}:{i}"
            records.append({"doc_id": uid, "words": ["one", "two", "three", "four"], "labels": [0, 0, 1, 1],
                            "split": split, "generator": "unit", "meta": {"uid": uid}})
            arrays[uid] = np.random.default_rng(i).normal(size=(4, 7)).astype(np.float32)
    records.append({"split": "test", "must_not_be_read": True})
    data.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    np.savez(features, **arrays)
    main(["train", "--train_data_paths", str(data), "--train_feature_paths", str(features),
          "--no-use_context", "--feature_names", "ll_obs", "fdg_z", "--evidence_families", "a:ll_obs", "b:fdg_z",
          "--decoder", "coalition_robust", "--group_dropout", "--evidence_dropout", "0.2", "--robust_weight", "0.5",
          "--epochs", "1", "--batch_size", "2", "--ntrain", "2", "--ndev", "2", "--max_words", "8",
          "--device", "cpu", "--no-bf16", "--output_dir", str(runs), "--run_name", "explicit", "--seed", "21"])
    run = runs / "explicit"
    saved = json.loads((run / "resolved_config.json").read_text())
    assert saved["model"]["decoder"] == "coalition_robust" and saved["model"]["context"] == ""
    assert saved["data"]["eval_data_path"] == str(data)
    with (run / "pred_custom.pkl").open("rb") as handle:
        before = pickle.load(handle)
    calibration = tmp_path / "calibration.json"
    try:  # exercise a repo-relative checkpoint path; on Windows tmp may sit on another drive (no relpath)
        checkpoint_dir = os.path.relpath(run, REPO)
    except ValueError:
        checkpoint_dir = str(run)
    common = ["--checkpoint_dir", checkpoint_dir, "--eval_data_path", str(data), "--eval_feature_path", str(features),
              "--calibration_file", str(calibration), "--output_dir", str(results), "--device", "cpu"]
    main(["calibrate", *common])
    main(["evaluate", *common, "--split", "dev"])
    evaluations = list(results.rglob("evaluation_*.json"))
    assert len(evaluations) == 1
    report = json.loads(evaluations[0].read_text())
    assert report["n_documents"] == 2 and report["selective"]["metrics"]["coverage"] == 0
    with open(report["prediction_path"], "rb") as handle:
        after = pickle.load(handle)
    for uid in ["dev:0", "dev:1"]:
        assert np.array_equal(before[uid]["pred"], after[uid]["pred"])
        assert np.allclose(before[uid]["ambiguity"], after[uid]["ambiguity"])
    with pytest.raises(ValueError, match="confidence policy"):
        main(["evaluate", *common, "--no-stability_confidence"])
    # A changed feature cache must be detected before any final-test record is read.
    frozen_config = json.loads((run / "resolved_config.json").read_text())
    frozen_config["paths"]["calibration_file"] = str(calibration)
    protocol = tmp_path / "protocol.json"
    workflow.freeze(frozen_config, run, protocol)
    with features.open("ab") as handle:
        handle.write(b"modified after freeze")
    with pytest.raises(ValueError, match="frozen protocol"):
        workflow.evaluate(frozen_config, run, "test", protocol)


def test_conflicting_cache_uids_cannot_silently_replace_features(tmp_path):
    first, second = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(first, uid=np.zeros((2, 7)))
    np.savez(second, uid=np.ones((2, 7)))
    with pytest.raises(ValueError, match="conflicting"):
        FeatureStore([first, second])
