"""ProvSeg: one command for the whole research ladder (Kaggle T4 x2, H100 or CPU).

    python run.py                      ->  S0 = original SeqXGPT (EMNLP'23) on SemEval-2024 Task 8C
    python run.py --use_contrast ...   ->  turn on our components one at a time
    python run.py --use_all            ->  full ProvSeg
    python run.py --baseline markov    ->  Markov calibration (ICLR'26), the closest recent A* paper

Default = the base paper. Each --use_xxx adds exactly one idea:

  flag              rung  what changes                                                    file
  (none)            S0    official SeqXGPT class, 4 LM log-prob channels, BMES + Viterbi   baselines/seqxgpt/official
  --use_contrast    S1    evidence = observer/performer statistics (Qwen2.5-0.5B pair)     provseg/features/token_features.py
  --use_context     S2    + DeBERTa-v3 word context                                        provseg/models/seqx.py
  --use_boundary    S2b   + boundary head (Human->AI switch points)                        provseg/models/seqx.py
  --use_dropout     S3    + drop a whole evidence family during training                   provseg/models/coalitions.py
  --use_stability   S4    + deletion-stability decoding (main idea of the paper)           provseg/models/coalitions.py
  --use_abstention  S5    + calibrated Human / AI / Unknown (Learn-then-Test on cal)       provseg/conformal/selective.py

Stages run in order and skip work that already exists:
  data -> features -> train (+ dev/cal/test predictions) -> evaluate -> results/summary.csv
Pick one with --stage. Model selection uses dev only; test numbers are written for the table.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
QWEN_OBS, QWEN_PERF = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"
CONTEXT_MODEL = "microsoft/deberta-v3-base"
LM_SETS = {   # SeqXGPT evidence: one log-prob channel per LM
    "small": "gpt2,EleutherAI/gpt-neo-125m,EleutherAI/pythia-410m,Qwen/Qwen2.5-0.5B",       # default, same budget as ProvSeg
    "paper": "gpt2-xl,EleutherAI/gpt-neo-2.7B,EleutherAI/gpt-j-6b,huggyllama/llama-7b",    # SeqXGPT paper (slow on T4)
}
CONTRAST_COLS = "0,1,2,7,4,5"   # ll_obs ent_obs ll_perf bino_xent fdg_z log_rank
N512_MANIFEST = REPO / "experiments" / "protocol_semeval8c_n512.json"
CALIBRATION = dict(alpha=0.05, delta=0.1, span_mode=True, span_reduction="min", method="bonferroni",
                   risk_target="document", max_doc_words=8192, max_group_documents=64, min_documents=10,
                   thresholds=[0.5, 0.7, 0.9])


# ----------------------------------------------------------------------------- options
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group("our components (default: all off = original SeqXGPT)")
    g.add_argument("--use_contrast", action="store_true", help="S1: observer/performer evidence instead of 4 LM log-probs")
    g.add_argument("--use_context", action="store_true", help="S2: DeBERTa-v3 context encoder")
    g.add_argument("--use_boundary", action="store_true", help="S2b: boundary head")
    g.add_argument("--use_dropout", action="store_true", help="S3: evidence-family dropout in training")
    g.add_argument("--use_stability", action="store_true", help="S4: deletion-stability decoding (needs --use_context)")
    g.add_argument("--use_abstention", action="store_true", help="S5: calibrated Unknown")
    g.add_argument("--use_all", action="store_true", help="all of the above = full ProvSeg")
    ap.add_argument("--baseline", choices=["markov", "markov_raw", "wcp"], help="run a comparison method instead")
    ap.add_argument("--stage", choices=["all", "data", "features", "train", "evaluate"], default="all")
    ap.add_argument("--ntrain", type=int, default=0, help="0 = full official train (3,649 docs); 512 = frozen few-shot protocol")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--window", type=int, default=160, help="words per training window (same for every rung)")
    ap.add_argument("--lm_set", choices=sorted(LM_SETS), default="small", help="S0 evidence LMs")
    ap.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto",
                    help="auto = bf16 on A100/H100, fp32 on T4/P100 (no native bf16)")
    ap.add_argument("--gpu", default="", help="pin this run to one GPU, e.g. --gpu 1 (T4 x2: two seeds in parallel)")
    ap.add_argument("--smoke", action="store_true", help="8 docs per split, 1 epoch: checks that everything runs")
    ap.add_argument("--work", default="", help="output root (default /kaggle/working on Kaggle, else the folder above the repo)")
    ap.add_argument("--feats_dir", default="", help="read feature caches from here (e.g. an attached Kaggle dataset)")
    ap.add_argument("--name", default="", help="run name (default: built from the flags)")
    a = ap.parse_args(argv)
    if a.use_all:
        a.use_contrast = a.use_context = a.use_boundary = a.use_dropout = a.use_stability = a.use_abstention = True
    if a.use_stability and not a.use_context:
        ap.error("--use_stability compares the full input with each evidence family removed; "
                 "it needs two families, so add --use_context")
    if a.smoke:
        a.epochs = 1
    return a


def check_lm_set(a, prec):
    import torch
    if a.lm_set == "paper" and torch.cuda.is_available() and prec != "bf16":
        raise SystemExit("--lm_set paper loads GPT-J-6B / LLaMA-7B; in fp32 they do not fit a 16 GB T4. "
                         "Use the default --lm_set small on Kaggle, or run on an A100/H100.")


def rung(a):
    """Human-readable name of what is switched on, e.g. S0_seqxgpt or S4_contrast+context+boundary+dropout+stability."""
    if a.baseline:
        return f"baseline_{a.baseline}"
    parts = [p for p, on in [("contrast", a.use_contrast), ("context", a.use_context), ("boundary", a.use_boundary),
                             ("dropout", a.use_dropout), ("stability", a.use_stability),
                             ("abstention", a.use_abstention)] if on]
    if not parts:
        return "S0_seqxgpt"
    level = ("S5" if a.use_abstention else "S4" if a.use_stability else "S3" if a.use_dropout else
             "S2" if (a.use_context or a.use_boundary) else "S1")
    return level + "_" + "+".join(parts)


class Paths:
    def __init__(self, a):
        kaggle = Path("/kaggle/working")
        root = Path(a.work) if a.work else (kaggle if kaggle.is_dir() else REPO.parent)
        tag = "_smoke" if a.smoke else ""
        self.data = root / "data"
        self.full = self.data / "semeval8c.jsonl"
        self.train_file = (self.data / f"semeval8c_n{a.ntrain}.jsonl") if a.ntrain else self.data / "semeval8c.jsonl"
        feats = Path(a.feats_dir) if a.feats_dir else root / "feats"
        self.lp4 = feats / f"semeval8c_lp4_{a.lm_set}{tag}.npz"
        self.contrast = feats / f"semeval8c_contrast{tag}.npz"
        self.feats_out = root / "feats"
        self.runs = root / "runs"
        self.results = root / "results"
        for p in [self.data, self.runs, self.results]:
            p.mkdir(parents=True, exist_ok=True)


def precision(a):
    import torch
    if not torch.cuda.is_available():
        return "fp32"
    if a.precision != "auto":
        return a.precision
    return "bf16" if torch.cuda.get_device_capability(0)[0] >= 8 else "fp32"


def sh(cmd):
    print("\n$ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=REPO, check=True)


# ----------------------------------------------------------------------------- data
def stage_data(a, P):
    """SemEval-2024 Task 8 subtask C: official train / dev / test; 20% of dev (by id hash) -> cal."""
    if not P.full.exists():
        base = P.data / "hf" / "d0rj__SemEval2024-task8"
        if not list(base.glob("subtaskC/*.parquet")):
            from huggingface_hub import snapshot_download
            print("Downloading SemEval-2024 Task 8 subtask C (d0rj/SemEval2024-task8) ...")
            snapshot_download("d0rj/SemEval2024-task8", repo_type="dataset", allow_patterns=["subtaskC/*"], local_dir=base)
        from provseg.data.loaders import semeval8c
        from provseg.data.schema import write_jsonl
        records = list(semeval8c.load(str(P.data / "hf")))
        write_jsonl(records, str(P.full))
        counts = {}
        for r in records:
            counts[r.split] = counts.get(r.split, 0) + 1
        print(f"wrote {P.full}: {counts}")
    if a.ntrain and not P.train_file.exists():
        if a.ntrain == 512 and N512_MANIFEST.exists():   # frozen, hash-checked few-shot protocol
            sh([sys.executable, "scripts/materialize_protocol_data.py", "--protocol_manifest", N512_MANIFEST,
                "--source_data_path", P.full, "--output_path", P.train_file])
        else:                                              # any other N: deterministic uid-hash subset of train
            from provseg.data.torch_data import cap_subset
            rows = [json.loads(line) for line in open(P.full, encoding="utf8")]
            keep = {r["meta"]["uid"] for r in cap_subset([r for r in rows if r["split"] == "train"], a.ntrain)}
            with open(P.train_file, "w", encoding="utf8", newline="\n") as f:
                for r in rows:
                    if r["split"] != "train" or r["meta"]["uid"] in keep:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"wrote {P.train_file}: {len(keep)} train docs + all dev/cal/test")


# ----------------------------------------------------------------------------- features
def needed_features(a):
    if a.baseline:
        return ["contrast"]                       # Markov / WCP score words with Fast-DetectGPT z
    return ["contrast" if a.use_contrast else "lp4"]


def stage_features(a, P, prec):
    """LM features are computed ONCE for every document of the full file; every run reuses them."""
    limit = ["--limit", "8"] if a.smoke else []
    dtype = "--bf16" if prec == "bf16" else "--no-bf16"
    for kind in needed_features(a):
        target = P.contrast if kind == "contrast" else P.lp4
        if target.exists():
            print(f"[features] reuse {target}")
            continue
        if a.feats_dir:
            raise FileNotFoundError(f"{target} not found in --feats_dir")
        target.parent.mkdir(parents=True, exist_ok=True)
        if kind == "contrast":
            sh([sys.executable, "-m", "provseg.features.token_features", "--records", P.full, "--out", target,
                "--observer", QWEN_OBS, "--performer", QWEN_PERF, "--splits", "train,dev,cal,test", "--cap", "",
                "--max_len", "512", "--device", "auto", dtype, *limit])
        else:
            sh([sys.executable, "-m", "provseg.features.llm_logprob", "--records", P.full, "--out", target,
                "--lms", LM_SETS[a.lm_set], "--splits", "train,dev,cal,test", "--cap", "", "--bs", "4",
                "--max_len", "512", "--device", "auto", dtype, *limit])


# ----------------------------------------------------------------------------- train
def trainer_args(a, P, prec, name):
    feats = P.contrast if a.use_contrast else P.lp4
    ours = a.use_contrast or a.use_context or a.use_boundary or a.use_dropout or a.use_stability
    args = ["--name", name, "--step", rung(a), "--arch", "seqx" if ours else "seqxgpt",
            "--out", P.runs, "--train", "semeval8c", "--eval", "semeval8c",
            "--train_data_paths", P.train_file, "--eval_data_paths", P.train_file,
            "--train_feature_paths", feats, "--eval_feature_paths", feats,
            "--feat_kind", "contrast" if a.use_contrast else "lp4", "--feat_cols", CONTRAST_COLS,
            "--epochs", a.epochs, "--bs", a.batch_size, "--win", a.window, "--max_len", 512,
            "--seed", a.seed, "--cap", 0, "--dev_cap", 0, "--limit", 8 if a.smoke else 0,
            "--selection_metric", "native_boundary_mae", "--predict_splits", "dev,cal,test",
            "--device", "auto", "--cpu_threads", 4]
    if prec == "bf16":
        args.append("--bf16")
    if a.use_context:
        args += ["--context", CONTEXT_MODEL]
    if a.use_boundary:
        args += ["--boundary_head", "--lam_bnd", 0.5, "--bnd_pos_weight", 5]
    if a.use_dropout:
        args += ["--evidence_dropout", 0.1, "--group_dropout"]
    if a.use_stability:
        args += ["--decoder", "coalition_robust", "--robust_weight", 0.5,
                 "--stability_confidence", "--require_coalition_consensus"]
    else:
        args += ["--no-stability_confidence"]
    if a.use_abstention:
        args += ["--resolved_config_json", json.dumps({"calibration": CALIBRATION})]
    return [str(x) for x in args]


def stage_train(a, P, prec, name):
    from provseg.training.engine import main as train
    train(trainer_args(a, P, prec, name))


def stage_baseline(a, P, name):
    out = P.runs / "baselines"
    common = ["--ds", "semeval8c", "--data_path", P.train_file, "--feature_path", P.contrast, "--out", out,
              "--predict_splits", "dev,cal,test"] + (["--limit", "8"] if a.smoke else [])
    if a.baseline == "wcp":
        sh([sys.executable, "scripts/baseline_wcp.py", *common])
        pattern = "wcp_word_adapter_semeval8c_*"
    else:
        sh([sys.executable, "scripts/baseline_markov.py", *common, "--score", "fdg", "--seed", a.seed,
            "--t", 0 if a.baseline == "markov_raw" else 10])
        pattern = f"markov_word_adapter_fdg_semeval8c_s{a.seed}_*"
    runs = sorted(glob.glob(str(out / pattern)), key=os.path.getmtime)
    return Path(runs[-1])


# ----------------------------------------------------------------------------- evaluate
def stage_evaluate(a, P, run_dir, name):
    import numpy as np
    from provseg.data.torch_data import load_records
    from provseg.eval.benchmark import score_records
    from provseg.eval.metrics import all_metrics
    from provseg.provenance import write_json
    limit = 8 if a.smoke else 0
    if (run_dir / "result.json").exists():
        print(f"[evaluate] {run_dir / 'result.json'} already exists (row already in summary.csv) -> skip")
        return
    dump = pickle.load(open(run_dir / "pred_semeval8c.pkl", "rb"))
    split_records = {s: load_records([P.train_file], {s}, limit) for s in ["dev", "cal", "test"]}
    result = {"run": name, "rung": rung(a), "seed": a.seed, "ntrain": a.ntrain or "full", "smoke": a.smoke}
    for split in ["dev", "test"]:
        recs = split_records[split]
        m = score_records(recs, {r["meta"]["uid"]: dump[r["meta"]["uid"]] for r in recs})
        result[split] = {k: m[k] for k in ["native_boundary_mae", "macro_f1", "ai_f1", "span_f1", "auroc",
                                           "word_windowdiff", "sent_f1"] if k in m}
    if a.use_abstention:
        from provseg.conformal.selective import SelectiveCalibrator

        def arrays(recs):
            golds = [np.asarray(r["labels"]) for r in recs]
            preds = [np.asarray(dump[r["meta"]["uid"]]["pred"]) for r in recs]
            probs = [np.asarray(dump[r["meta"]["uid"]]["prob"]) for r in recs]
            amb = [dump[r["meta"]["uid"]].get("ambiguity", np.zeros(len(r["words"]))) for r in recs]
            return golds, preds, probs, amb
        g, p, pr, u = arrays(split_records["cal"])
        cal = SelectiveCalibrator(**CALIBRATION).fit(p, pr, g, ambig=u)
        g, p, pr, u = arrays(split_records["test"])
        m = all_metrics(g, [cal.apply(x, y, z) for x, y, z in zip(p, pr, u)], pr)
        result["abstention"] = {"threshold": cal.lam, "certified_on_cal": cal.certified,
                                "test_coverage": m.get("coverage"), "test_selective_risk": m.get("selective_risk"),
                                "test_document_selective_risk": m.get("document_selective_risk"),
                                "target_alpha": CALIBRATION["alpha"]}
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        result["train_minutes"] = round(meta.get("training_seconds", 0) / 60, 1)
        result["peak_vram_gb"] = round(meta.get("peak_vram_bytes", 0) / 2**30, 2)
    write_json(run_dir / "result.json", result)
    row = {"run": name, "rung": result["rung"], "seed": a.seed, "ntrain": result["ntrain"], "smoke": a.smoke,
           "dev_mae": result["dev"].get("native_boundary_mae"), "test_mae": result["test"].get("native_boundary_mae"),
           "dev_f1": result["dev"].get("macro_f1"), "test_f1": result["test"].get("macro_f1"),
           "test_span_f1": result["test"].get("span_f1"),
           "coverage": result.get("abstention", {}).get("test_coverage"),
           "selective_risk": result.get("abstention", {}).get("test_document_selective_risk"),
           "train_minutes": result.get("train_minutes"), "peak_vram_gb": result.get("peak_vram_gb"),
           "finished": time.strftime("%Y-%m-%d %H:%M")}
    table = P.results / "summary.csv"
    new = not table.exists()
    with open(table, "a", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("\n" + json.dumps(result, indent=2, default=str))
    print(f"\nappended to {table}  (SemEval official metric = test_mae, lower is better)")


# ----------------------------------------------------------------------------- main
def main(argv=None):
    a = parse(argv)
    if a.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu       # must happen before torch touches CUDA
    sys.path.insert(0, str(REPO))
    P = Paths(a)
    prec = precision(a)
    check_lm_set(a, prec)
    ntag = f"n{a.ntrain}" if a.ntrain else "full"
    name = a.name or f"{rung(a)}_{ntag}_s{a.seed}" + ("_smoke" if a.smoke else "")
    print(f"run={name}  precision={prec}  work={P.runs.parent}")
    stages = ["data", "features", "train", "evaluate"] if a.stage == "all" else [a.stage]
    run_dir = P.runs / name
    if "data" in stages:
        stage_data(a, P)
    if "features" in stages:
        stage_features(a, P, prec)
    if "train" in stages:
        if a.baseline:
            run_dir = stage_baseline(a, P, name)
        else:
            stage_train(a, P, prec, name)
    if "evaluate" in stages:
        if a.baseline and "train" not in stages:
            run_dir = Path(sorted(glob.glob(str(P.runs / "baselines" / "*")), key=os.path.getmtime)[-1])
        stage_evaluate(a, P, run_dir, name)


if __name__ == "__main__":
    main()
