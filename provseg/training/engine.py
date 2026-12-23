"""One trainer for the whole ladder (S0-S4) and the supervised baselines.

  --arch seqxgpt      S0 / baseline: the *official* SeqXGPT class (ModelWiseTransformerClassifier),
                      4 LM log-prob channels (--feat_kind lp4)
  --arch seqx         S1-S4: SeqXNet (same computation, any #channels, optional --context encoder,
                      --evidence_dropout, --shapley)
  --arch seqroberta   baseline: official Seq-RoBERTa class (RoBERTa + BMES tags), from the SeqXGPT repo
  --arch sentroberta  baseline: official Sent-RoBERTa class (one label per sentence)

Training follows SeqXGPT: BMES tags, token cross-entropy, AdamW(betas .9/.98, wd .1), linear warm-up
10%, BMES-constrained Viterbi decoding. Keep best dev word macro-F1 or lowest
native boundary MAE as fixed by the dataset protocol.

Writes checkpoint, train normalization, signed metadata and dev-only predictions
by default. Final test export is a separate, explicit CLI evaluation action.
Reference: official SeqXGPT computation and optimizer; DomainBed validation-only
model selection. See docs/implementation_sources.md for exact template locations.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from baselines.seqxgpt import (ModelWiseTransformerClassifier, SentRoBERTaClassifier,  # noqa: E402
                               SeqRoBERTaClassifier)
from provseg.data.torch_data import FeatureStore, WindowDataset, cap_subset, load_records  # noqa: E402
from provseg.eval.metrics import all_metrics, sentence_metrics, sentence_spans  # noqa: E402
from provseg.features.token_features import FEAT_NAMES  # noqa: E402
from provseg.models.seqx import (SeqXNet, bmes_id2label, channel_shapley, class_probs,  # noqa: E402
                                 segment_starts, to_bmes)
from provseg.provenance import environment, file_hash, run_signature, write_json
from provseg.models.coalitions import evidence_families, family_dropout, structured_coalition_decision

SEQX_CLASSES = ["gpt2", "gptneo", "gptj", "llama", "gpt3", "human"]   # SeqXGPT-Bench, 6-way protocol
LP4_NAMES = ["nll_gpt2", "nll_gptneo", "nll_gptj", "nll_llama"]


def amp(a, dev):
    """bf16 autocast on CUDA when --bf16 (losses, probabilities and Viterbi are computed in fp32)."""
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(getattr(a, "bf16", False)) and dev == "cuda")


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------- data
def with_classes(recs, classes, multiclass):
    """Replace word labels (0 H / 1 A / -1) by class ids."""
    out = []
    hum = classes.index("human")
    for r in recs:
        r = dict(r)
        if multiclass:
            gen = classes.index(r["generator"]) if r["generator"] in classes else None
            r["labels"] = [hum if l == 0 else (gen if l == 1 and gen is not None else -1) for l in r["labels"]]
        else:
            r["labels"] = [hum if l == 0 else (1 - hum if l == 1 else -1) for l in r["labels"]]
        out.append(r)
    return out


def feature_store(a, ds_list):
    if a.arch in ("seqroberta", "sentroberta"):
        return None, []
    if a.feat_kind == "lp4":
        paths, idx, names = [os.path.join(a.feats, f"{d}_lp4.npz") for d in ds_list], None, LP4_NAMES
    else:
        cols = [int(c) for c in a.feat_cols.split(",")]
        paths, idx, names = [os.path.join(a.feats, f"{d}.npz") for d in ds_list], cols, [FEAT_NAMES[c] for c in cols]
    explicit = getattr(a, "train_feature_paths", []) + getattr(a, "eval_feature_paths", [])
    if explicit:
        paths = list(dict.fromkeys(explicit))
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"missing feature files {missing}: run scripts/extract_features.py with explicit data/model/output paths")
    return FeatureStore(paths, idx), names


def data_paths(a, stage):
    names = a.train.split(",") if stage == "train" else a.eval.split(",")
    explicit = getattr(a, "train_data_paths", []) if stage == "train" else getattr(a, "eval_data_paths", [])
    if explicit and len(explicit) != len(names):
        raise ValueError(f"{stage} dataset names/data paths must have matching counts")
    return dict(zip(names, explicit or [os.path.join(a.data, name + ".jsonl") for name in names]))


def tag_tensor(labels, wmask, seq_len=None):
    """(B, W) class ids -> (B, W') BMES tag ids, -1 on padding / ignored words."""
    B, W = labels.shape
    L = seq_len or W
    out = torch.full((B, L), -1, dtype=torch.long)
    for k in range(B):
        n = int(wmask[k].sum())
        out[k, :n] = torch.tensor(to_bmes(labels[k, :n].tolist()))
    return out


def pad_to(x, L, value=0.0):
    if x.shape[1] >= L:
        return x[:, :L]
    pad = list(x.shape)
    pad[1] = L - x.shape[1]
    return torch.cat([x, x.new_full(pad, value)], 1)


# ---------------------------------------------------------------- models
def build(a, n_classes, n_channels):
    id2label = bmes_id2label(a.classes)
    if a.arch == "seqxgpt":
        assert n_channels == 4, "official SeqXGPT expects exactly 4 LM channels (--feat_kind lp4)"
        return ModelWiseTransformerClassifier(id2labels=id2label, seq_len=a.win)
    if a.arch == "seqx":
        model = SeqXNet(id2label, seq_len=a.win, n_channels=n_channels, context=a.context or None,
                        boundary=a.boundary_head, context_revision=getattr(a, "context_revision", "main"))
        names = LP4_NAMES if a.feat_kind == "lp4" else [FEAT_NAMES[int(c)] for c in a.feat_cols.split(",")]
        model.evidence_names = names + (["context"] if model.enc is not None else [])
        model.evidence_family_indices = evidence_families(model.evidence_names, getattr(a, "evidence_families", []))
        return model
    if a.arch == "seqroberta":
        return SeqRoBERTaClassifier(a.encoder, id2label)
    if a.arch == "sentroberta":
        return SentRoBERTaClassifier(a.encoder, class_num=n_classes)
    raise ValueError(a.arch)


def token_tags(batch, tags):
    """Word tags -> sub-token tags on each word's first sub-token (Seq-RoBERTa labelling)."""
    widx = batch["word_index"]
    out = torch.full(widx.shape, -1, dtype=torch.long)
    prev = torch.cat([torch.full((widx.shape[0], 1), -2), widx[:, :-1]], 1)
    first = (widx >= 0) & (widx != prev)
    b, t = first.nonzero(as_tuple=True)
    w = widx[b, t]
    ok = w < tags.shape[1]
    out[b[ok], t[ok]] = tags[b[ok], w[ok]]
    return out, first


def step_loss(model, a, batch, dev):
    tags = tag_tensor(batch["labels"], batch["word_mask"], a.win if a.arch in ("seqxgpt", "seqx") else None)
    if a.arch == "seqxgpt":
        x = pad_to(batch["feats"], a.win).to(dev)
        return model(x, tags.to(dev))["loss"]
    if a.arch == "seqx":
        x = pad_to(batch["feats"], a.win).to(dev)
        mask = pad_to(batch["word_mask"], a.win, False).to(dev)
        ctx = None
        if model.enc is not None:
            ctx = pad_to(model.context_states(batch["input_ids"].to(dev), batch["attention_mask"].to(dev),
                                              batch["word_index"].to(dev), batch["word_mask"].shape[1]), a.win)
        keep = None
        if a.evidence_dropout > 0:
            if getattr(a, "group_dropout", False):
                keep = family_dropout(x.shape[0], model.n_players, model.evidence_family_indices, a.evidence_dropout, dev)
            else:
                keep = (torch.rand(x.shape[0], model.n_players, device=dev) >= a.evidence_dropout).float()
        logits = model(x, mask, ctx, keep)
        tags = tags.to(dev)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tags.reshape(-1), ignore_index=-1)
        if model.boundary:                       # Boundary Curator: rare positives -> pos_weight
            st = segment_starts(tags)
            m = st >= 0
            loss = loss + a.lam_bnd * F.binary_cross_entropy_with_logits(
                model.last_boundary[m], st[m].float(), pos_weight=torch.tensor(a.bnd_pos_weight, device=dev))
        return loss
    if a.arch == "seqroberta":
        tt, _ = token_tags(batch, tags)
        return model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev), tt.to(dev))["loss"]
    raise ValueError(a.arch)


@torch.no_grad()
def word_logits(model, a, batch, dev):
    """(logits (B, W, T), tag paths (B, W)) for a window batch."""
    W = batch["word_mask"].shape[1]
    wmask = batch["word_mask"].to(dev)
    if a.arch == "seqxgpt":
        x = pad_to(batch["feats"], a.win).to(dev)
        lab = torch.where(pad_to(batch["word_mask"], a.win, False), 0, -1).to(dev)
        o = model(x, lab)
        return o["logits"][:, :W], o["preds"][:, :W]
    if a.arch == "seqx":
        x = pad_to(batch["feats"], a.win).to(dev)
        mask = pad_to(batch["word_mask"], a.win, False).to(dev)
        ctx = None
        if model.enc is not None:
            ctx = pad_to(model.context_states(batch["input_ids"].to(dev), batch["attention_mask"].to(dev),
                                              batch["word_index"].to(dev), W), a.win)
        if getattr(a, "decoder", "bmes") == "coalition_robust":
            decision = structured_coalition_decision(model, x, mask, ctx, model.evidence_family_indices,
                                                      getattr(a, "robust_weight", 0.5), len(a.classes),
                                                      getattr(a, "require_coalition_consensus", True))
            model.last_coalition_decision = decision
            return decision.emissions[:, :W], decision.paths[:, :W]
        model.last_coalition_decision = None
        logits = model(x, mask, ctx)
        return logits[:, :W], model.decode(logits, mask)[:, :W]
    if a.arch == "seqroberta":
        h = model.roberta(input_ids=batch["input_ids"].to(dev), attention_mask=batch["attention_mask"].to(dev)).last_hidden_state
        tok_logits = model.classifier(model.dropout(h))
        _, first = token_tags(batch, torch.zeros(batch["word_mask"].shape, dtype=torch.long))
        logits = tok_logits.new_zeros(h.shape[0], W, tok_logits.shape[-1])
        b, t = first.nonzero(as_tuple=True)
        w = batch["word_index"][b, t]
        ok = w < W
        logits[b[ok].to(dev), w[ok].to(dev)] = tok_logits[b[ok].to(dev), t[ok].to(dev)]
        paths, _ = model.crf.viterbi_decode(logits=logits, mask=wmask)
        return logits, paths.masked_fill(~wmask, -1)
    raise ValueError(a.arch)


# ---------------------------------------------------------------- sentence-level baseline
class SentData(torch.utils.data.Dataset):
    def __init__(self, recs, tok, max_len=128):
        self.items, self.tok, self.max_len = [], tok, max_len
        for ri, r in enumerate(recs):
            g = np.asarray(r["labels"])
            for s, e in sentence_spans(r["words"]):
                m = g[s:e] >= 0
                lab = int(np.bincount(g[s:e][m]).argmax()) if m.any() else -1
                self.items.append((ri, s, e, " ".join(r["words"][s:e]), lab))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def collate(self, b):
        enc = self.tok([x[3] for x in b], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "labels": torch.tensor([x[4] for x in b]), "rec_idx": [x[0] for x in b],
                "span": [(x[1], x[2]) for x in b]}


# ---------------------------------------------------------------- loops
def make_loader(a, recs, tok, fs, shuffle):
    if a.arch == "sentroberta":
        ds = SentData(recs, tok)
        return DataLoader(ds, batch_size=a.bs, shuffle=shuffle, collate_fn=ds.collate)
    ds = WindowDataset(recs, tok, fs, None, win=a.win, max_len=a.max_len)
    return DataLoader(ds, batch_size=a.bs, shuffle=shuffle, collate_fn=ds.collate)


@torch.no_grad()
def predict(model, a, recs, tok, fs, dev, n_classes):
    """uid -> {"cls": (n,) class ids, "cprob": (n, C) class probabilities}."""
    model.eval()
    out = {r["meta"]["uid"]: {"cls": np.full(len(r["words"]), -1), "cprob": np.full((len(r["words"]), n_classes), 1.0 / n_classes)}
           for r in recs}
    for batch in make_loader(a, recs, tok, fs, False):
        if a.arch == "sentroberta":
            with amp(a, dev):
                p = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev)).float().softmax(-1).cpu().numpy()
            for k, (ri, (s, e)) in enumerate(zip(batch["rec_idx"], batch["span"])):
                o = out[recs[ri]["meta"]["uid"]]
                o["cprob"][s:e] = p[k]
                o["cls"][s:e] = int(p[k].argmax())
            continue
        with amp(a, dev):
            logits, paths = word_logits(model, a, batch, dev)
        decision = getattr(model, "last_coalition_decision", None)
        cp = (decision.full_probabilities[:, :logits.shape[1]] if decision is not None else class_probs(logits, n_classes)).cpu().numpy()
        cls = torch.where(paths >= 0, paths // 4, -1).cpu().numpy()
        for k in range(len(cls)):
            ri, s = int(batch["rec_idx"][k]), int(batch["start"][k])
            n = int(batch["word_mask"][k].sum())
            o = out[recs[ri]["meta"]["uid"]]
            o["cls"][s:s + n] = cls[k, :n]
            o["cprob"][s:s + n] = cp[k, :n]
            if decision is not None:
                for key, value in [("ambiguity", decision.ambiguity), ("min_support", decision.min_support),
                                   ("agreement", decision.agreement), ("coalition_confidence", decision.confidence)]:
                    if key not in o:
                        o[key] = np.full(len(o["cls"]), np.nan)
                    o[key][s:s + n] = value[k, :n].float().cpu().numpy()
    n_bad = 0
    for o in out.values():   # never let NaN reach the metrics silently
        bad = ~np.isfinite(o["cprob"]).all(-1)
        if bad.any():
            n_bad += int(bad.sum())
    if n_bad:
        raise ValueError(f"{n_bad} words have non-finite probabilities; inference failed")
    for uid, o in out.items():
        if (o["cls"] < 0).any():
            raise ValueError(f"uncovered words in {uid}: decrease win or increase max_len; no uniform imputation allowed")
        for key in ["ambiguity", "min_support", "agreement", "coalition_confidence"]:
            if key in o and not np.isfinite(o[key]).all():
                raise FloatingPointError(f"non-finite {key} in {uid}")
    return out


def binary(o, hum):
    p_ai = 1.0 - o["cprob"][:, hum]
    return (o["cls"] != hum).astype(int), np.stack([1 - p_ai, p_ai], 1)


def dev_score(model, a, recs, tok, fs, dev, n_classes, hum):
    P = predict(model, a, recs, tok, fs, dev, n_classes)
    golds = [np.asarray(r["labels"]) for r in recs]
    preds = [P[r["meta"]["uid"]]["cls"] for r in recs]
    if a.selection_metric == "native_boundary_mae":
        from provseg.eval.benchmark import native_boundary_metrics
        return -native_boundary_metrics(recs, [{"pred": p} for p in preds])["native_boundary_mae"]
    from sklearn.metrics import f1_score
    g = np.concatenate(golds)
    p = np.concatenate(preds)
    m = g >= 0
    return float(f1_score(g[m], p[m], average="macro"))


@torch.no_grad()
def dump_shapley(model, a, recs, fs, tok, dev, names, path):
    recs = cap_subset(recs, a.shap_cap)
    out = {"__players__": names + (["context"] if model.enc is not None else [])}
    model.eval()
    for batch in tqdm(make_loader(a, recs, tok, fs, False), desc="shapley", mininterval=30):
        W = batch["word_mask"].shape[1]
        x = pad_to(batch["feats"], a.win).to(dev)
        mask = pad_to(batch["word_mask"], a.win, False).to(dev)
        ctx = None
        if model.enc is not None:
            ctx = pad_to(model.context_states(batch["input_ids"].to(dev), batch["attention_mask"].to(dev),
                                              batch["word_index"].to(dev), W), a.win)
        hum = a.classes.index("human")
        with amp(a, dev):
            phi, mf, me, loo = channel_shapley(model, x, mask, ctx, pos=1 - hum, n_classes=2, return_loo=True)
        phi, mf, me = phi[:, :W].float().cpu().numpy(), mf[:, :W].float().cpu().numpy(), me[:, :W].float().cpu().numpy()
        loo = loo[:, :W].float().cpu().numpy()
        for k in range(len(phi)):
            r = recs[int(batch["rec_idx"][k])]
            s, n = int(batch["start"][k]), int(batch["word_mask"][k].sum())
            d = out.setdefault(r["meta"]["uid"], {"phi": np.zeros((len(r["words"]), phi.shape[-1]), np.float32),
                                                  "m_full": np.zeros(len(r["words"]), np.float32),
                                                  "m_empty": np.zeros(len(r["words"]), np.float32),
                                                  "m_loo": np.zeros((len(r["words"]), phi.shape[-1]), np.float32)})
            d["phi"][s:s + n], d["m_full"][s:s + n], d["m_empty"][s:s + n] = phi[k, :n], mf[k, :n], me[k, :n]
            d["m_loo"][s:s + n] = loo[k, :n]
    pickle.dump(out, open(path, "wb"))


def argument_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", choices=["seqxgpt", "seqx", "seqroberta", "sentroberta"], required=True)
    ap.add_argument("--step", default="", help="label for the results table (S0..S4, baseline)")
    ap.add_argument("--data", default="../data/processed")
    ap.add_argument("--feats", default="../data/feats")
    ap.add_argument("--out", default="../runs_ladder")
    ap.add_argument("--train", default="semeval8c")
    ap.add_argument("--eval", default="")
    ap.add_argument("--feat_kind", choices=["lp4", "contrast"], default="lp4")
    ap.add_argument("--feat_cols", default="0,1,2,3,4,5", help="contrast: columns of token_features.FEAT_NAMES")
    ap.add_argument("--context", default="", help="seqx: HF encoder for word context (S2+)")
    ap.add_argument("--context_revision", default="main")
    ap.add_argument("--encoder", default="roberta-base", help="seqroberta / sentroberta backbone")
    ap.add_argument("--evidence_dropout", type=float, default=0.0)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast on CUDA for the head (encoder stays fp32)")
    ap.add_argument("--boundary_head", action="store_true", help="S2b Boundary Curator")
    ap.add_argument("--lam_bnd", type=float, default=0.5)
    ap.add_argument("--bnd_pos_weight", type=float, default=5.0)
    ap.add_argument("--multiclass", action="store_true", help="SeqXGPT-Bench 6-way protocol")
    ap.add_argument("--shapley", action="store_true")
    ap.add_argument("--force", action="store_true", help="retrain even if this run already finished")
    ap.add_argument("--shap_cap", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5, help="head lr (SeqXGPT default)")
    ap.add_argument("--enc_lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--win", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap", type=int, default=25000)
    ap.add_argument("--dev_cap", type=int, default=2500)
    ap.add_argument("--predict_splits", default="dev", help="comma-separated export splits; default never reads cal/test")
    ap.add_argument("--checkpoint", default="", help="reload a saved run for inference without training")
    ap.add_argument("--cpu_threads", type=int, default=2)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--selection_metric", choices=["word_macro_f1", "native_boundary_mae"], default="word_macro_f1")
    ap.add_argument("--resolved_config_json", default="", help=argparse.SUPPRESS)
    ap.add_argument("--train_data_paths", nargs="+", default=[])
    ap.add_argument("--dev_data_paths", nargs="+", default=[])
    ap.add_argument("--eval_data_paths", nargs="+", default=[])
    ap.add_argument("--train_feature_paths", nargs="+", default=[])
    ap.add_argument("--eval_feature_paths", nargs="+", default=[])
    ap.add_argument("--decoder", choices=["bmes", "coalition_robust"], default="bmes")
    ap.add_argument("--robust_weight", type=float, default=0.5)
    ap.add_argument("--group_dropout", action="store_true")
    ap.add_argument("--evidence_families", nargs="+", default=[])
    ap.add_argument("--stability_confidence", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--require_coalition_consensus", action=argparse.BooleanOptionalAction, default=True)
    return ap


def main(argv=None):
    a = argument_parser().parse_args(argv)
    if a.cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(a.cpu_threads)
    exports = a.predict_splits.split(",")
    if not exports or any(s not in {"dev", "cal", "test"} for s in exports) or len(set(exports)) != len(exports):
        raise ValueError("predict_splits must be unique dev/cal/test values")
    a.eval = a.eval or a.train
    rd0 = os.path.join(a.out, a.name)
    if a.checkpoint:
        return export_checkpoint(a)
    train_paths, eval_paths = data_paths(a, "train"), data_paths(a, "eval")
    inputs = list(train_paths.values()) + list(eval_paths.values()) + a.dev_data_paths
    if a.arch not in {"seqroberta", "sentroberta"}:
        suffix = "_lp4.npz" if a.feat_kind == "lp4" else ".npz"
        inputs += (a.train_feature_paths + a.eval_feature_paths or
                   [os.path.join(a.feats, ds + suffix) for ds in set((a.train + "," + a.eval).split(","))])
    signature, contract = run_signature(vars(a), inputs)
    rdpath = Path(rd0)
    if rdpath.exists() and any(rdpath.iterdir()) and not a.force:
        done_path = rdpath / "completed.json"
        if done_path.exists():
            done = json.loads(done_path.read_text(encoding="utf-8"))
            hashes = done.get("files", {})
            if done.get("signature") == signature and hashes and all(
                (rdpath / rel).is_file() and file_hash(rdpath / rel) == h for rel, h in hashes.items()
            ):
                print(f"[{a.name}] matching complete run -> skip")
                return
        raise ValueError(f"{rd0} exists without a matching complete contract; choose a new run name")
    seed_all(a.seed)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    a.classes = SEQX_CLASSES if a.multiclass else ["human", "AI"]
    n_classes, hum = len(a.classes), a.classes.index("human")
    trains, evals = a.train.split(","), a.eval.split(",")
    tr = with_classes(load_records(list(train_paths.values()), {"train"}, a.limit, a.cap), a.classes, a.multiclass)
    dv = with_classes(load_records(a.dev_data_paths or list(train_paths.values()), {"dev"}, a.limit, a.dev_cap), a.classes, a.multiclass)
    if not tr or not dv:
        raise ValueError("training and validation must both have records")
    fs, names = feature_store(a, sorted(set(trains + evals)))
    if fs is not None:
        fs.fit_norm([r["meta"]["uid"] for r in tr])
    use_tok = a.arch in ("seqroberta", "sentroberta") or (a.arch == "seqx" and a.context)
    tok = AutoTokenizer.from_pretrained(a.context if a.arch == "seqx" else a.encoder,
                                        revision=a.context_revision if a.arch == "seqx" else "main") if use_tok else None
    # always train fp32 master weights (official Seq/Sent-RoBERTa classes load with the checkpoint dtype)
    model = build(a, n_classes, len(names)).float().to(dev)
    print(f"[{a.name}] arch={a.arch} channels={names} context={a.context or '-'} train={len(tr)} dev={len(dv)} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M device={dev} decoder={a.decoder} "
          f"families={getattr(model, 'evidence_family_indices', [])}")

    loader = make_loader(a, tr, tok, fs, True)
    enc_names = ("enc.", "roberta.")
    groups = [{"params": [p for n, p in model.named_parameters() if not n.startswith(enc_names)], "lr": a.lr},
              {"params": [p for n, p in model.named_parameters() if n.startswith(enc_names)], "lr": a.enc_lr}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], betas=(0.9, 0.98), eps=1e-8, weight_decay=a.wd)
    total = len(loader) * a.epochs
    sch = get_linear_schedule_with_warmup(opt, int(a.warmup * total), total)
    best, best_state, t0 = -float("inf"), None, time.time()
    history = []
    for ep in range(a.epochs):
        model.train()
        tot, n, skipped = 0.0, 0, 0
        for batch in tqdm(loader, desc=f"epoch {ep + 1}/{a.epochs}", mininterval=30):
            with amp(a, dev):
                if a.arch == "sentroberta":
                    logits = model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev))
                    loss = F.cross_entropy(logits.float(), batch["labels"].to(dev), ignore_index=-1)
                else:
                    loss = step_loss(model, a, batch, dev)
            opt.zero_grad()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss; run is not a valid experiment")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):              # NaN/inf gradient: never let it reach the weights
                raise FloatingPointError("non-finite gradient; run is not a valid experiment")
            opt.step()
            sch.step()
            tot, n = tot + loss.item(), n + 1
        bad = [k for k, v in model.state_dict().items() if v.is_floating_point() and not torch.isfinite(v).all()]
        if bad:
            raise SystemExit(f"[{a.name}] non-finite weights after epoch {ep + 1}: {bad[:5]} - aborting")
        f1 = dev_score(model, a, dv, tok, fs, dev, n_classes, hum)
        history.append({"epoch": ep + 1, "train_loss": tot / max(n, 1), "dev_selection_score": f1})
        print(f"epoch {ep + 1}: train_loss {tot / max(n, 1):.4f}  dev selection {a.selection_metric} score {f1:.4f}  "
              f"skipped_batches {skipped}/{skipped + n}  ({(time.time() - t0) / 60:.1f} min)")
        if f1 > best:
            best, best_state = f1, copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    if dev == "cuda":
        print(f"[{a.name}] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    rd = os.path.join(a.out, a.name)
    os.makedirs(rd, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(rd, "checkpoint.pt"))
    if fs is not None:
        np.savez(os.path.join(rd, "normalization.npz"), mean=fs.mu, std=fs.sd)
    write_json(os.path.join(rd, "meta.json"), {**vars(a), "best_dev_f1": best if a.selection_metric == "word_macro_f1" else None,
               "best_dev_selection_score": best, "channels": names,
               "history": history,
               "resolved_context_revision": getattr(getattr(getattr(model, "enc", None), "config", None), "_commit_hash", None),
               "signature": signature, "contract": contract, "environment": environment(),
               "training_seconds": time.time() - t0,
               "peak_vram_bytes": torch.cuda.max_memory_allocated() if dev == "cuda" else 0})
    export_predictions(model, a, fs, tok, dev, names, exports)
    if a.resolved_config_json:
        write_json(Path(rd) / "resolved_config.json", json.loads(a.resolved_config_json))
    files = {p.name: file_hash(p) for p in Path(rd).iterdir() if p.is_file() and p.name != "completed.json"}
    write_json(Path(rd) / "completed.json", {"signature": signature, "files": files})


def export_predictions(model, a, fs, tok, dev, names, exports):
    """Write only requested splits; never silently export final test predictions."""
    rd = os.path.join(a.out, a.name)
    os.makedirs(rd, exist_ok=True)
    n_classes, hum = len(a.classes), a.classes.index("human")
    paths = data_paths(a, "eval")
    for ds in a.eval.split(","):
        recs = [r for sp in exports for r in load_records([paths[ds]], {sp}, a.limit)]
        if not recs:
            raise ValueError(f"no records to export for {ds}, splits={exports}")
        recs = with_classes(recs, a.classes, a.multiclass)
        if dev == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        inference_start = time.perf_counter()
        P = predict(model, a, recs, tok, fs, dev, n_classes)
        if dev == "cuda":
            torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - inference_start
        dump = {"__meta__": {"name": a.name, "step": a.step, "arch": a.arch, "train": a.train,
                             "channels": names, "seed": a.seed, "splits": exports,
                             "inference_seconds": inference_seconds,
                             "inference_peak_vram_bytes": torch.cuda.max_memory_allocated() if dev == "cuda" else 0,
                             "inference_scope": "tokenization/context/head/decode with precomputed LM features; no warmup; excludes model load"}}
        for r in recs:
            pr, pb = binary(P[r["meta"]["uid"]], hum)
            dump[r["meta"]["uid"]] = {"pred": pr, "prob": pb, "split": r["split"]}
            if "native_boundary" in r["meta"]:
                from provseg.data.alignment import project_boundary
                dump[r["meta"]["uid"]]["native_boundary"] = project_boundary(r, pr)
            for key in ["min_support", "agreement", "coalition_confidence", "ambiguity"]:
                if key in P[r["meta"]["uid"]] and (key != "ambiguity" or a.stability_confidence):
                    dump[r["meta"]["uid"]][key] = P[r["meta"]["uid"]][key]
            if a.resolved_config_json and not a.multiclass:
                from provseg.conformal.selective import SelectiveCalibrator
                rule = SelectiveCalibrator(**json.loads(a.resolved_config_json)["calibration"])
                entry = dump[r["meta"]["uid"]]
                entry["selection_confidence"] = rule.confidence(pr, pb, entry.get("ambiguity"))
        with open(os.path.join(rd, f"pred_{ds}.pkl"), "wb") as handle:
            pickle.dump(dump, handle)
        for split in exports:
            te = [r for r in recs if r["split"] == split]
            if not te:
                continue
            golds_bin = [np.where(np.asarray(r["labels"]) < 0, -1, (np.asarray(r["labels"]) != hum).astype(int)) for r in te]
            m = all_metrics(golds_bin, [dump[r["meta"]["uid"]]["pred"] for r in te],
                            [dump[r["meta"]["uid"]]["prob"] for r in te])
            from provseg.eval.benchmark import score_records
            if not a.multiclass:
                m = score_records(te, {r["meta"]["uid"]: dump[r["meta"]["uid"]] for r in te})
            else:
                m.update(sentence_metrics([r["words"] for r in te], golds_bin, [dump[r["meta"]["uid"]]["pred"] for r in te]))
            if a.multiclass:
                mc = sentence_metrics([r["words"] for r in te], [np.asarray(r["labels"]) for r in te],
                                      [P[r["meta"]["uid"]]["cls"] for r in te])
                m.update({"multiclass_" + k: v for k, v in mc.items()})
            write_json(os.path.join(rd, f"metrics_{ds}_{split}.json"), m)
            print(f"[{a.name}] {ds} {split}: macro-F1={m['macro_f1']:.4f}")
        if a.shapley and a.arch == "seqx":
            dump_shapley(model, a, recs, fs, tok, dev, names, os.path.join(rd, f"shap_{ds}.pkl"))


def export_checkpoint(a):
    """Reload a trusted local state dict and its train-only feature normalization."""
    source = Path(a.checkpoint)
    metadata = json.loads((source / "meta.json").read_text(encoding="utf-8"))
    allowed = {"data", "feats", "out", "name", "eval", "predict_splits", "checkpoint", "cpu_threads", "shapley", "shap_cap", "limit",
               "device", "eval_data_paths", "eval_feature_paths", "stability_confidence", "bs", "bf16"}
    requested = vars(a).copy()
    a = argparse.Namespace(**{**metadata, **{k: v for k, v in requested.items() if k in allowed}})
    a.classes = metadata["classes"]
    a.context_revision = metadata.get("resolved_context_revision") or metadata.get("context_revision", "main")
    names = metadata["channels"]
    a.train_feature_paths = []  # inference loads only its explicit target cache
    fs, found_names = feature_store(a, a.eval.split(","))
    if found_names != names:
        raise ValueError("checkpoint feature contract mismatch")
    if fs is not None:
        with np.load(source / "normalization.npz") as z:
            fs.mu, fs.sd = z["mean"], z["std"]
    tok = AutoTokenizer.from_pretrained(a.context if a.arch == "seqx" else a.encoder,
                                        revision=a.context_revision if a.arch == "seqx" else "main") if (
        a.arch in {"seqroberta", "sentroberta"} or a.context) else None
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    model = build(a, len(a.classes), len(names)).float().to(dev)
    model.load_state_dict(torch.load(source / "checkpoint.pt", map_location=dev, weights_only=True))
    write_json(Path(a.out) / a.name / "inference_meta.json", {"source_run": str(source.resolve()),
               "source_checkpoint_sha256": file_hash(source / "checkpoint.pt"), "arguments": vars(a)})
    export_predictions(model, a, fs, tok, dev, names, a.predict_splits.split(","))


if __name__ == "__main__":
    main()
