"""Shared I/O for score-based baselines (Markov'26, WCP'26): per-word detector scores + prediction dumps.

Per-word scores come from the S1 evidence file data/feats_small/<ds>.npz (token_features.FEAT_NAMES), i.e.
exactly the per-token Fast-DetectGPT / Binoculars statistics our own model sees (same LLM pair, same budget):
  fdg   Fast-DetectGPT analytic per-token z (higher = more machine-like)
  bino  per-token Binoculars ratio  -log p_perf(x_t) / x-entropy_t, negated so that higher = more machine-like
"""
from __future__ import annotations

import os
import pickle
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from provseg.data.torch_data import load_records  # noqa: E402
from provseg.features.token_features import FEAT_NAMES  # noqa: E402
from provseg.provenance import file_hash, implementation_hash, run_signature, write_json

SPLITS = ("train", "dev", "cal", "test")


def word_scores(arr, kind):
    a = np.asarray(arr, dtype=np.float64)
    if np.isinf(a).any():
        raise FloatingPointError("infinite baseline feature values are numerical failures")
    if kind == "fdg":
        s = a[:, FEAT_NAMES.index("fdg_z")]
    elif kind == "bino":
        if a.shape[1] < len(FEAT_NAMES):
            raise ValueError("Binoculars-direction word adapter needs contrast_2_raw_offsets cache; reverse-CE cache is not equivalent")
        ll_perf, xent = a[:, FEAT_NAMES.index("ll_perf")], a[:, FEAT_NAMES.index("bino_xent")]
        s = -((-ll_perf) / np.maximum(xent, 1e-6))
    else:
        raise ValueError(kind)
    if np.isinf(s).any():
        raise FloatingPointError("non-finite computed baseline scores")
    return s


def load(ds, data, feats, kind, limit=0, cap=25000, dev_cap=2500, evaluation_splits=("dev",),
         data_path=None, feature_path=None, protocol_manifest=None):
    """{split: [(record, scores)]} with NaN scores (no left context) imputed by the train median."""
    if protocol_manifest:
        from provseg.protocol import read_protocol
        from provseg.configuration import resolved_path
        protocol = read_protocol(protocol_manifest)
        frozen_data = str(resolved_path(protocol["data"]["path"]))
        if data_path and Path(data_path).resolve() != Path(frozen_data):
            raise ValueError("baseline data differs from frozen protocol")
        data_path, cap, dev_cap = frozen_data, 0, 0
        if limit:
            raise ValueError("protocol baseline cannot truncate samples")
        from provseg.features.token_features import FEATURE_SCHEMA
        cache = Path(feature_path or os.path.join(feats, f"{ds}.npz"))
        meta = json.loads(cache.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if meta.get("feature_schema") != FEATURE_SCHEMA or meta.get("sha256") != file_hash(cache) or meta.get("data_sha256") != protocol["data"]["sha256"]:
            raise ValueError("baseline feature cache/schema/data contract differs")
    z = np.load(feature_path or os.path.join(feats, f"{ds}.npz"))
    caps = {"train": cap, "dev": dev_cap, "cal": 0, "test": 0}
    out = {}
    for sp in SPLITS:
        if sp not in {"train", "dev", *evaluation_splits}:
            out[sp] = []
            continue
        recs = load_records([data_path or os.path.join(data, f"{ds}.jsonl")], {sp}, limit, caps[sp])
        bad = [r["meta"]["uid"] for r in recs if r["meta"]["uid"] not in z.files or
               len(z[r["meta"]["uid"]]) != len(r["words"])]
        if bad:
            raise ValueError(f"baseline feature coverage missing/misaligned: {bad[:5]}")
        if protocol_manifest and sorted(r["meta"]["uid"] for r in recs) != protocol["splits"][sp]["uids"]:
            raise ValueError("baseline sample IDs differ from protocol")
        out[sp] = [(r, word_scores(z[r["meta"]["uid"]], kind)) for r in recs]
    med = np.nanmedian(np.concatenate([s for _, s in out["train"]])) if out["train"] else 0.0
    for sp in SPLITS:
        out[sp] = [(r, np.where(np.isnan(s), med, s)) for r, s in out[sp]]
    return out


def dump(out_dir, name, ds, arch, items, probs, preds, extra=None):
    """items: [(record, ...)] over dev/cal/test; probs/preds aligned lists of per-word arrays."""
    if not (len(items) == len(probs) == len(preds)):
        raise ValueError("baseline prediction document counts differ")
    d = {"__meta__": {"name": name, "step": "baseline", "arch": arch, "train": ds, "channels": [], **(extra or {})}}
    for (r, *_), p, y in zip(items, probs, preds):
        uid = r["meta"]["uid"]
        p = np.asarray(p, dtype=np.float64)
        if uid in d or len(p) != len(r["words"]) or len(y) != len(r["words"]):
            raise ValueError("baseline duplicate UID or misaligned prediction")
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.isin(y, [0, 1]).all():
            raise ValueError("baseline probabilities/labels are invalid")
        d[r["meta"]["uid"]] = {"pred": np.asarray(y, dtype=int), "prob": np.stack([1 - p, p], 1), "split": r["split"]}
    rd = os.path.join(out_dir, name)
    os.makedirs(rd, exist_ok=True)
    pickle.dump(d, open(os.path.join(rd, f"pred_{ds}.pkl"), "wb"))
    if extra and "contract" in extra:
        write_json(Path(rd) / "completed.json", {"signature": extra["signature"], "contract": extra["contract"],
                   "files": {p.name: file_hash(p) for p in Path(rd).iterdir() if p.is_file() and p.name != "completed.json"}})
    return rd


def add_contract_arguments(parser):
    parser.add_argument("--data_path")
    parser.add_argument("--feature_path")
    parser.add_argument("--protocol_manifest")
    parser.add_argument("--predict_splits", choices=["dev", "cal", "dev,cal", "dev,test", "dev,cal,test"], default="dev",
                        help="legacy adapted runners are development-only; final test uses the shared registered prediction scorer")


def signed_run(args, prefix):
    """Resume only matching, checksummed method/seed/data/feature contracts."""
    data = args.data_path or os.path.join(args.data, args.ds + ".jsonl")
    if args.protocol_manifest:
        from provseg.protocol import read_protocol
        from provseg.configuration import resolved_path
        data = str(resolved_path(read_protocol(args.protocol_manifest)["data"]["path"]))
    inputs = [data, args.feature_path or os.path.join(args.feats, args.ds + ".npz")]
    if args.protocol_manifest:
        inputs.append(args.protocol_manifest)
    signature, contract = run_signature(vars(args), inputs)
    name = f"{prefix}_{args.ds}_s{getattr(args, 'seed', 0)}_{signature[:12]}"
    run = Path(args.out) / name
    if run.exists() and any(run.iterdir()):
        if not (run / "completed.json").is_file():
            raise ValueError("incomplete baseline run; inspect it and choose a new output directory")
        completed = json.loads((run / "completed.json").read_text(encoding="utf-8"))
        if completed["signature"] != signature or not completed["files"] or any(
                not (run / rel).is_file() or file_hash(run / rel) != checksum for rel, checksum in completed["files"].items()):
            raise ValueError("baseline run integrity/configuration mismatch")
        print(f"[{name}] verified matching run -> skip")
        return name, signature, contract, True
    return name, signature, contract, False


def load_arguments(args, kind):
    return load(args.ds, args.data, args.feats, kind, args.limit, evaluation_splits=args.predict_splits.split(","),
                data_path=args.data_path, feature_path=args.feature_path, protocol_manifest=args.protocol_manifest)


def gold(r):
    return np.asarray(r["labels"])


def word_macro_f1(golds, preds):
    from sklearn.metrics import f1_score
    g = np.concatenate(golds)
    p = np.concatenate(preds)
    m = g >= 0
    return float(f1_score(g[m], p[m], average="macro", labels=[0, 1]))
