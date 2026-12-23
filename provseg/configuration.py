"""Validated YAML configuration and sparse ablation overrides.

Configuration/entry-point separation follows the local RACE reference repo;
explicit selection/recording follows DomainBed. This parser is original code.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key not in result:
            raise ValueError(f"unknown configuration key: {key}")
        if isinstance(value, dict) and isinstance(result[key], dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path, overrides=()):
    path = Path(path).resolve()
    seen = set()

    def read(p):
        if p in seen:
            raise ValueError("cyclic configuration inheritance")
        seen.add(p)
        source = p.read_text(encoding="utf-8")
        value = json.loads(source) if p.suffix == ".json" else yaml.safe_load(source)
        if not isinstance(value, dict):
            raise ValueError("configuration must be a mapping")
        parent = value.pop("extends", None)
        if parent:
            value = merge(read((p.parent / parent).resolve()), value)
        return value

    config = read(path)
    schema = yaml.safe_load((REPO / "configs" / "framework.yaml").read_text(encoding="utf-8"))
    config = merge(schema, config)
    for item in overrides:
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError("overrides must have the form section.key=value")
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise ValueError(f"unknown override: {key}")
            node = node[part]
        if parts[-1] not in node:
            raise ValueError(f"unknown override: {key}")
        node[parts[-1]] = yaml.safe_load(raw)
    validate_config(config)
    return config


def validate_config(config):
    if type(config["abstention"]) is not bool:
        raise ValueError("abstention must be boolean")
    model, train, features = config["model"], config["training"], config["features"]
    if features["kind"] not in {"contrast", "lp4"}:
        raise ValueError("features.kind must be contrast or lp4")
    if type(features["batch_size"]) is not int or features["batch_size"] < 1:
        raise ValueError("feature batch size must be positive")
    if features["kind"] == "contrast" and features["batch_size"] != 1:
        raise ValueError("contrast extraction currently processes one document per call; use --feature_batch_size 1")
    cols = features["columns"]
    if not isinstance(cols, list) or not cols or len(set(cols)) != len(cols) or any(type(c) is not int or not 0 <= c <= 7 for c in cols):
        raise ValueError("feature columns must be unique integers from 0 to 7")
    if not isinstance(model["context"], str) or type(model["boundary"]) is not bool:
        raise ValueError("context must be a model ID/string and boundary must be boolean")
    if not 0 <= model["evidence_dropout"] < 1:
        raise ValueError("evidence dropout must be in [0,1)")
    if model["decoder"] not in {"bmes", "coalition_robust"} or not 0 <= model["robust_weight"] <= 1:
        raise ValueError("decoder must be bmes/coalition_robust and robust_weight must be in [0,1]")
    for key in ["group_dropout", "stability_confidence", "require_coalition_consensus"]:
        if type(model[key]) is not bool:
            raise ValueError(f"model.{key} must be boolean")
    if train["device"] not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto/cpu/cuda")
    if config["data"]["train_data_paths"] and len(config["data"]["train_data_paths"]) != len(config["data"]["train_datasets"]):
        raise ValueError("train_data_paths and train_datasets must align")
    if features["train_feature_paths"] and not config["data"]["train_data_paths"]:
        raise ValueError("explicit train_feature_paths require explicit train_data_paths")
    if features["train_feature_paths"] and len(features["train_feature_paths"]) != len(config["data"]["train_data_paths"]):
        raise ValueError("one train feature cache is required per train data file; include dev UIDs in these caches")
    if features["train_feature_paths"] and not features["eval_feature_path"]:
        raise ValueError("explicit training caches require an explicit eval_feature_path")
    names = ["nll_gpt2", "nll_gptneo", "nll_gptj", "nll_llama"] if features["kind"] == "lp4" else [
        ["ll_obs", "ent_obs", "ll_perf", "reverse_xent", "fdg_z", "log_rank", "rep", "bino_xent"][c] for c in cols]
    from .models.coalitions import evidence_families
    evidence_families(names + (["context"] if model["context"] else []), model["evidence_families"])
    for field in ["epochs", "batch_size", "window", "max_tokens", "cpu_threads"]:
        if type(train[field]) is not int or train[field] < 1:
            raise ValueError(f"training.{field} must be a positive integer")
    if train["learning_rate"] <= 0 or train["encoder_learning_rate"] <= 0:
        raise ValueError("learning rates must be positive")
    for field in ["limit", "train_cap", "dev_cap"]:
        if type(train[field]) is not int or train[field] < 0:
            raise ValueError(f"training.{field} must be nonnegative")
    if train["selection_metric"] not in {"word_macro_f1", "native_boundary_mae"}:
        raise ValueError("unknown training selection metric")
    for field in ["dataset", "train_datasets"]:
        names = [config["data"]["dataset"]] if field == "dataset" else config["data"][field]
        if not names or any(not isinstance(n, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", n) for n in names):
            raise ValueError("dataset names must be identifiers, not paths")
    from provseg.conformal.selective import SelectiveCalibrator
    SelectiveCalibrator(**config["calibration"])
    cal = config["calibration"]
    if (model["decoder"] == "coalition_robust" and model["stability_confidence"] and
            model["require_coalition_consensus"]):
        if cal["span_mode"] and cal["span_reduction"] != "min":
            raise ValueError("hard coalition consensus requires span_reduction=min or --no-span_abstention")
        if cal["thresholds"] is not None and min(cal["thresholds"]) <= 1e-10:
            raise ValueError("hard coalition consensus requires positive thresholds > 1e-10")


def resolved_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (REPO / path).resolve()


def evaluation_data_path(config):
    explicit = config["data"]["eval_data_path"]
    return resolved_path(explicit) if explicit else resolved_path(config["paths"]["data"]) / (config["data"]["dataset"] + ".jsonl")


def evaluation_feature_path(config):
    explicit = config["features"]["eval_feature_path"]
    suffix = "_lp4.npz" if config["features"]["kind"] == "lp4" else ".npz"
    return resolved_path(explicit) if explicit else resolved_path(config["paths"]["features"]) / (config["data"]["dataset"] + suffix)


def trainer_args(config, name, seed):
    t, m, f, p, d = (config[k] for k in ["training", "model", "features", "paths", "data"])
    values = {"name": name, "arch": "seqx", "step": "framework", "seed": seed,
              "data": resolved_path(p["data"]), "feats": resolved_path(p["features"]),
              "out": resolved_path(p["runs"]), "train": ",".join(d["train_datasets"]), "eval": d["dataset"],
              "feat_kind": f["kind"], "feat_cols": ",".join(map(str, f["columns"])), "context": m["context"],
              "evidence_dropout": m["evidence_dropout"], "lam_bnd": m["boundary_loss_weight"],
              "bnd_pos_weight": m["boundary_positive_weight"], "epochs": t["epochs"], "bs": t["batch_size"],
              "lr": t["learning_rate"], "enc_lr": t["encoder_learning_rate"], "win": t["window"],
              "max_len": t["max_tokens"], "cap": t["train_cap"], "dev_cap": t["dev_cap"],
              "limit": t["limit"], "cpu_threads": t["cpu_threads"], "predict_splits": "dev"}
    values.update(device=t["device"], decoder=m["decoder"], robust_weight=m["robust_weight"])
    values.update(selection_metric=t["selection_metric"])
    values.update(context_revision=m["context_revision"])
    args = [item for key, value in values.items() for item in ["--" + key, str(value)]]
    if m["boundary"]:
        args.append("--boundary_head")
    if t["bf16"]:
        args.append("--bf16")
    if m["group_dropout"]:
        args.append("--group_dropout")
    if not m["stability_confidence"]:
        args.append("--no-stability_confidence")
    if not m["require_coalition_consensus"]:
        args.append("--no-require_coalition_consensus")
    if m["evidence_families"]:
        args += ["--evidence_families", *m["evidence_families"]]
    if d["train_data_paths"]:
        args += ["--train_data_paths", *[str(resolved_path(p)) for p in d["train_data_paths"]]]
    if d["dev_data_paths"]:
        args += ["--dev_data_paths", *[str(resolved_path(p)) for p in d["dev_data_paths"]]]
    if d["eval_data_path"]:
        args += ["--eval_data_paths", str(evaluation_data_path(config))]
    if f["train_feature_paths"]:
        args += ["--train_feature_paths", *[str(resolved_path(p)) for p in f["train_feature_paths"]]]
    if f["eval_feature_path"]:
        args += ["--eval_feature_paths", str(evaluation_feature_path(config))]
    return args
