"""A real CPU train/reload/abstention round trip on a controlled tiny dataset."""
import json
import pickle

import numpy as np
import pytest

from provseg.configuration import REPO, load_config
from provseg import workflow
from provseg.provenance import write_json
from scripts.significance import matched_seed_rows
from provseg.data.torch_data import WindowDataset


def test_seed_comparisons_do_not_pair_by_position_or_truncate():
    left = [({"seed": s}, None) for s in [13, 21, 42]]
    right = [({"seed": s}, None) for s in [42, 13, 21]]
    assert matched_seed_rows(left, right) == [(0, 1), (1, 2), (2, 0)]
    assert matched_seed_rows(left, right[:2]) is None
    assert matched_seed_rows(left, [({"seed": 13}, None)] * 3) is None


def test_token_budget_preserves_each_word_exactly_once():
    class LongTokenizer:
        def __call__(self, words, **kwargs):
            return {"input_ids": [1] + [2] * (3 * len(words)) + [3]}

    words = [f"word{i}" for i in range(13)]
    record = {"meta": {"uid": "long"}, "words": words, "labels": [0] * len(words)}
    dataset = WindowDataset([record], LongTokenizer(), win=10, max_len=14)
    assert [w for item in dataset.items for w in item[2]] == words
    assert [item[1] for item in dataset.items] == [0, 4, 8, 12]
    assert all(3 * len(item[2]) + 2 <= 14 for item in dataset.items)
    with pytest.raises(ValueError, match="one word"):
        WindowDataset([record], LongTokenizer(), win=10, max_len=4)


def test_checkpoint_round_trip_preserves_predictions_and_never_reads_test(tmp_path):
    config = load_config(REPO / "configs/cpu_smoke.yaml")
    data, feats, runs = (tmp_path / n for n in ["data", "feats", "runs"])
    data.mkdir(); feats.mkdir()
    config["paths"].update(data=str(data), features=str(feats), runs=str(runs), results=str(tmp_path / "results"))
    config["training"].update(limit=0, window=8, epochs=1, batch_size=2)
    records, arrays = [], {}
    for split in ["train", "dev", "cal"]:
        for i in range(2):
            uid = f"{split}:{i}"
            records.append({"doc_id": uid, "words": ["one", "two", "three", "four"],
                            "labels": [0, 0, 1, 1], "split": split, "generator": "test", "meta": {"uid": uid}})
            arrays[uid] = np.random.default_rng(i).normal(size=(4, 7)).astype(np.float32)
    # A malformed test row fails on access: development must not parse it as a
    # usable Record. JSON remains valid so source hashing can include the file.
    records.append({"split": "test", "must_not_be_read": True})
    (data / "semeval8c.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    np.savez(feats / "semeval8c.npz", **arrays)
    workflow.train(config, "roundtrip", 13)
    run = runs / "roundtrip"
    with (run / "pred_semeval8c.pkl").open("rb") as handle:
        original = pickle.load(handle)
    assert all(v["split"] == "dev" for k, v in original.items() if k != "__meta__")
    reloaded_path = workflow.export_split(config, run, "dev")
    with reloaded_path.open("rb") as handle:
        reloaded = pickle.load(handle)
    for uid in ["dev:0", "dev:1"]:
        assert np.array_equal(original[uid]["pred"], reloaded[uid]["pred"])
        assert np.allclose(original[uid]["prob"], reloaded[uid]["prob"], atol=1e-7)
    workflow.calibrate(config, run)
    result = workflow.evaluate(config, run)
    value = json.loads(result.read_text())
    assert not value["selective"]["certified_on_calibration"]
    assert value["selective"]["target_metric"] == "document_selective_risk"
    assert value["selective"]["metrics"]["coverage"] == 0
    workflow.train(config, "roundtrip", 13)  # verified resume
    config["training"]["learning_rate"] *= 2
    with pytest.raises(ValueError, match="matching complete contract"):
        workflow.train(config, "roundtrip", 13)
