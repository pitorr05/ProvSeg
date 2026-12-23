"""Immutable sample/scorer manifests, independent of any method implementation.

Templates: DomainBed recorded inputs/selection; official benchmark label contracts.
This implementation is original. References are documented in docs/readiness.md.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from .configuration import REPO, resolved_path
from .data.torch_data import load_records
from .provenance import file_hash, write_json

PROTOCOL_SCHEMA = "fixed_samples_1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def scorer_hash():
    paths = [REPO / "provseg/eval/metrics.py", REPO / "provseg/eval/benchmark.py", REPO / "provseg/data/alignment.py"]
    return digest({p.relative_to(REPO).as_posix(): file_hash(p) for p in paths})


def portable(path):
    """Repo-relative POSIX path when possible; absolute path when it lies on another drive (Windows),
    where no relative path exists. resolved_path() reads both forms back."""
    import os
    target = Path(path).resolve()
    try:
        return Path(os.path.relpath(target, REPO)).as_posix()
    except ValueError:
        return target.as_posix()


def create_protocol(data, output, selected_data, ntrain=512, ndev=0, data_seed=0, ncal=0, ntest=0):
    data, output, selected_data = map(lambda p: Path(p).resolve(), [data, output, selected_data])
    if output.exists() or selected_data.exists():
        raise FileExistsError("protocol/data are immutable; choose new output paths")
    rows = load_records([data])
    from .data.alignment import validate_offsets
    seen, sources, texts = set(), {}, {}
    for r in rows:
        uid = r["meta"]["uid"]
        if uid in seen or r["split"] not in {"train", "dev", "cal", "test"}:
            raise ValueError("duplicate UID or unknown split")
        seen.add(uid)
        if not r["words"] or len(r["words"]) != len(r["labels"]) or not set(r["labels"]) <= {-1, 0, 1}:
            raise ValueError("invalid labeled model words")
        if "word_spans" in r["meta"]:
            validate_offsets(r["words"], r["meta"])
        sources.setdefault(r["doc_id"], set()).add(r["split"])
        texts.setdefault(digest(r["words"]), set()).add(r["split"])
    if any(len(v) != 1 for v in [*sources.values(), *texts.values()]):
        raise ValueError("source/exact-text split leakage; use an explicitly repaired protocol")
    semantics = sorted({r["meta"].get("label_semantics", "legacy_unspecified") for r in rows})
    if len(semantics) != 1 or semantics == ["legacy_unspecified"]:
        raise ValueError("one explicitly specified label semantics required")
    selected, splits = [], {}
    for split in ["train", "dev", "cal", "test"]:
        population = [r for r in rows if r["split"] == split]
        cap = {"train": ntrain, "dev": ndev, "cal": ncal, "test": ntest}[split]
        if cap < 0 or cap > len(population):
            raise ValueError(f"requested {split} sample count exceeds available records")
        if cap:
            keep = {r["meta"]["uid"] for r in sorted(population, key=lambda r: digest([data_seed, r["meta"]["uid"]]))[:cap]}
            population = [r for r in population if r["meta"]["uid"] in keep]
        if not population:
            raise ValueError(f"empty {split} split; cannot freeze train/dev/cal/test experiment")
        selected.extend(population)
        uids = sorted(r["meta"]["uid"] for r in population)
        splits[split] = {"uids": uids, "uid_hash": digest(uids), "n_documents": len(uids),
                         "n_source_groups": len({r["doc_id"] for r in population}),
                         "n_labeled_words": sum(sum(v >= 0 for v in r["labels"]) for r in population)}
    selected_data.parent.mkdir(parents=True, exist_ok=True)
    with selected_data.open("x", encoding="utf-8", newline="\n") as handle:
        for r in selected:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    native = all("native_boundary" in r["meta"] for r in rows)
    value = {"schema": PROTOCOL_SCHEMA, "dataset_name": rows[0].get("dataset", data.stem),
             "purpose": "synthetic_integration" if all(r["meta"].get("synthetic") for r in rows) else "smoke" if ncal or ntest else "comparison",
             "data": {"path": portable(selected_data), "sha256": file_hash(selected_data),
                      "source_path": portable(data), "source_sha256": file_hash(data)},
             "label_semantics": semantics[0], "sample_unit": "documents", "data_seed": data_seed,
             "selection_rule": "sha256(data_seed,uid); fixed across training seeds", "splits": splits,
             "scorer": {"sha256": scorer_hash(), "primary_metric": "native_boundary_mae" if native else "macro_f1",
                        "selection_metric": "native_boundary_mae" if native else "word_macro_f1",
                        "convention": "common_provenance_2; raw full coverage; native boundaries if present"},
             "test_exposure_status": "historical_exposed", "status": "frozen_sample_and_scorer_contract",
             "limitations": ["exact-text/source checks do not certify absence of near duplicates or cross-corpus contamination",
                             "not an independent fresh-holdout claim; method and calibration choices need separate freezing"]}
    value["protocol_id"] = digest(value)
    write_json(output, value)
    return value


def read_protocol(path, check_scorer=True):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    claimed = value["protocol_id"]
    if claimed != digest({k: v for k, v in value.items() if k != "protocol_id"}):
        raise ValueError("protocol content was modified")
    if value["schema"] != PROTOCOL_SCHEMA or file_hash(resolved_path(value["data"]["path"])) != value["data"]["sha256"]:
        raise ValueError("protocol dataset content mismatch")
    if check_scorer and value["scorer"]["sha256"] != scorer_hash():
        raise ValueError("scorer changed: create a new protocol and rescore all compared methods")
    return value


def protocol_records(path, split):
    manifest = read_protocol(path)
    rows = load_records([resolved_path(manifest["data"]["path"])], {split})
    wanted = manifest["splits"][split]
    uids = sorted(r["meta"]["uid"] for r in rows)
    if len(uids) != len(set(uids)) or uids != wanted["uids"]:
        raise ValueError("protocol UID coverage mismatch")
    return manifest, rows


def apply_protocol(config, args):
    path = config["data"].get("protocol_manifest", "")
    if not path:
        return config
    value = read_protocol(resolved_path(path))
    selected = value["data"]["path"]
    for requested in [getattr(args, "eval_data_path", None), *(getattr(args, "train_data_paths", None) or [])]:
        if requested and resolved_path(requested) != resolved_path(selected):
            raise ValueError("explicit data path differs from protocol; use the frozen selected-data file")
    for field, split in [("ntrain", "train"), ("ndev", "dev")]:
        cap = getattr(args, field, None)
        if cap is not None and cap not in (0, value["splits"][split]["n_documents"]):
            raise ValueError(f"{field} differs from protocol sample count")
    if config["training"]["limit"] or config["data"]["dev_data_paths"]:
        raise ValueError("a protocol run cannot truncate splits or substitute dev files; create a smoke protocol instead")
    config["data"].update(dataset=value["dataset_name"], train_datasets=[value["dataset_name"]],
                          train_data_paths=[selected], eval_data_path=selected)
    config["training"].update(train_cap=0, dev_cap=0, selection_metric=value["scorer"]["selection_metric"])
    return config
