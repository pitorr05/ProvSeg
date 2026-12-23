"""Per-word evidence features from an observer/performer LLM pair (one forward pass each).

Features (per word = mean over its sub-tokens; first token of a window has no
left context and is skipped):
  0 ll_obs      observer log p(x_t | x_<t)                 (likelihood, DetectGPT family)
  1 ent_obs     observer predictive entropy
  2 ll_perf     performer log p(x_t | x_<t)
  3 reverse_xent  CE(performer distribution, observer logits)
  4 fdg_z       Fast-DetectGPT per-token analytic z-score:
                (ll_obs - E_{q}[log p_obs]) / sqrt(Var_q[log p_obs]),  q = performer
  5 log_rank    log(1 + rank of x_t under observer)          (GLTR)
  6 rep         RepreGuard-style representation score: projection of the observer's
                hidden states on an AI-vs-human direction fitted on DetectRL pairs,
                averaged over layers (reimplemented; see fit_rep_direction).
  7 bino_xent   CE(observer distribution, performer logits), official CE direction.
Word-level ratios remain adaptations of the document detector.

Run on GPU; observer and performer must share a tokenizer (e.g. Qwen2.5-7B /
Qwen2.5-7B-Instruct, or Falcon-7B / Falcon-7B-Instruct as in Binoculars).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

FEATURE_SCHEMA = "contrast_2_raw_offsets"
FEAT_NAMES = ["ll_obs", "ent_obs", "ll_perf", "reverse_xent", "fdg_z", "log_rank", "rep", "bino_xent"]


def distribution_features(observer_logits, performer_logits, targets):
    """Original analytic statistics; both CE directions named explicitly.

    Binoculars official metrics.entropy uses q_observer * -log p_performer.
    Fast-DetectGPT uses performer as reference for observer log probabilities.
    These components are per target position; a word ratio is an adaptation,
    not the exact document score's ratio of aggregates.
    """
    if not torch.isfinite(observer_logits).all() or not torch.isfinite(performer_logits).all():
        raise FloatingPointError("non-finite language-model logits; extraction cannot mark numerical failures as missing context")
    logp_o, logp_p = observer_logits.float().log_softmax(-1), performer_logits.float().log_softmax(-1)
    p_o, p_p = logp_o.exp(), logp_p.exp()
    ll_obs = logp_o.gather(-1, targets[..., None]).squeeze(-1)
    ll_perf = logp_p.gather(-1, targets[..., None]).squeeze(-1)
    reverse_ce = -(p_p * logp_o).sum(-1)
    mean = -reverse_ce
    variance = (p_p * logp_o.square()).sum(-1) - mean.square()
    z = (ll_obs - mean) / variance.clamp_min(1e-6).sqrt()
    rank = (logp_o > ll_obs[..., None]).sum(-1).float()
    return [ll_obs, -(p_o * logp_o).sum(-1), ll_perf, reverse_ce, z, torch.log1p(rank),
            -(p_o * logp_p).sum(-1)]


def _word_char_spans(words):
    spans, pos = [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w) + 1
    return " ".join(words), spans


class FeatureExtractor:
    def __init__(self, observer: str, performer: str, max_len: int = 1024,
                 rep_layers: int = 8, dtype=torch.bfloat16, device="auto", observer_revision="main", performer_revision="main"):
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        use_cuda = torch.cuda.is_available() if device == "auto" else device == "cuda"
        self.tok = AutoTokenizer.from_pretrained(observer, use_fast=True, revision=observer_revision)
        self.performer_tok = AutoTokenizer.from_pretrained(performer, use_fast=True, revision=performer_revision)
        if self.tok.get_vocab() != self.performer_tok.get_vocab():
            raise ValueError("observer/performer token-to-ID vocabularies differ")
        if not use_cuda:
            dtype = torch.float32
        self.dev = "cuda:0" if use_cuda else "cpu"
        dev2 = "cuda:1" if use_cuda and torch.cuda.device_count() > 1 else self.dev
        self.obs = AutoModelForCausalLM.from_pretrained(observer, torch_dtype=dtype, device_map={"": self.dev}, revision=observer_revision).eval()
        self.perf = AutoModelForCausalLM.from_pretrained(performer, torch_dtype=dtype, device_map={"": dev2}, revision=performer_revision).eval()
        self.max_len = max_len
        n = self.obs.config.num_hidden_layers
        self.rep_layers = list(range(max(0, n - rep_layers), n + 1))
        self.rep_dirs = None  # (L, D) unit vectors, sign-corrected so AI > human

    # ---------- RepreGuard-style direction ----------
    @torch.no_grad()
    def _mean_hidden(self, text):
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_len).to(self.dev)
        hs = self.obs(**enc, output_hidden_states=True).hidden_states
        return torch.stack([hs[l][0].float().mean(0) for l in self.rep_layers]).cpu()  # L,D

    def fit_rep_direction(self, ai_texts, human_texts):
        """First principal component of paired (AI - human) mean hidden-state differences per layer."""
        diffs = torch.stack([self._mean_hidden(a) - self._mean_hidden(h)
                             for a, h in tqdm(list(zip(ai_texts, human_texts)), desc="rep-dir")])  # N,L,D
        dirs = []
        for l in range(diffs.size(1)):
            X = diffs[:, l]
            mu = X.mean(0)
            _, _, V = torch.pca_lowrank(X - mu, q=1, center=False)
            d = V[:, 0]
            if (X @ d).mean() < 0:
                d = -d
            dirs.append(d / d.norm())
        self.rep_dirs = torch.stack(dirs)
        return self.rep_dirs

    # ---------- per-token features ----------
    @torch.no_grad()
    def _window(self, ids):
        ids = ids.unsqueeze(0)
        o = self.obs(input_ids=ids.to(self.dev), output_hidden_states=self.rep_dirs is not None)
        lo = o.logits[0, :-1].float()
        lp = self.perf(input_ids=ids.to(self.perf.device)).logits[0, :-1].float().to(lo.device)
        tgt = ids[0, 1:].to(lo.device)
        statistics = distribution_features(lo, lp, tgt)
        feats = statistics[:6]
        if self.rep_dirs is not None:
            hs = torch.stack([o.hidden_states[l][0, 1:].float() for l in self.rep_layers])  # L,T-1,D
            rep = torch.einsum("ltd,ld->lt", hs, self.rep_dirs.to(hs.device)).mean(0)
        else:
            rep = torch.zeros_like(statistics[0])
        feats.append(rep)
        feats.append(statistics[6])
        matrix = torch.stack(feats, -1)
        if not torch.isfinite(matrix).all():
            raise FloatingPointError("non-finite computed token features; extraction failed")
        return matrix.cpu().numpy()  # (T-1, F) for tokens 1..T-1

    def word_features(self, words, raw_text=None, word_spans=None):
        if raw_text is None:
            text, wspans = _word_char_spans(words)
        else:
            from ..data.alignment import validate_offsets
            validate_offsets(words, {"raw_text": raw_text, "word_spans": word_spans})
            text, wspans = raw_text, word_spans
        enc = self.tok(text, return_offsets_mapping=True, add_special_tokens=False)
        if enc["input_ids"] != self.performer_tok.encode(text, add_special_tokens=False):
            raise ValueError("observer/performer tokenization differs on the input text")
        ids = torch.tensor(enc["input_ids"])
        offs = enc["offset_mapping"]
        F = len(FEAT_NAMES)
        tok_feat = np.full((len(ids), F), np.nan, dtype=np.float32)
        for s in range(0, len(ids), self.max_len):
            chunk = ids[s:s + self.max_len]
            if len(chunk) < 2:
                continue
            tok_feat[s + 1:s + len(chunk)] = self._window(chunk)
        # token -> word by char offsets
        out = np.zeros((len(words), F), dtype=np.float32)
        cnt = np.zeros(len(words))
        wi = 0
        for t, (a, b) in enumerate(offs):
            if b <= a or np.isnan(tok_feat[t, 0]):
                continue
            while wi < len(wspans) and wspans[wi][1] <= a:
                wi += 1
            if wi >= len(wspans):
                break
            j = wi
            while j < len(wspans) and wspans[j][0] < b:
                if wspans[j][1] > a:
                    out[j] += tok_feat[t]
                    cnt[j] += 1
                j += 1
        out[cnt > 0] /= cnt[cnt > 0, None]
        out[cnt == 0] = np.nan  # no left context / unmapped -> imputed to the train mean later
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True, help="jsonl of provseg Records")
    ap.add_argument("--out", required=True, help=".npz output: one (n_words, F) array per record")
    ap.add_argument("--observer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--performer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--observer_revision", default="main")
    ap.add_argument("--performer_revision", default="main")
    ap.add_argument("--rep_train", default="", help="DetectRL train json for the rep direction")
    ap.add_argument("--rep_n", type=int, default=512)
    ap.add_argument("--rep_dir_cache", default="")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", default="", help="only these splits (comma); default all")
    ap.add_argument("--cap", default="train:25000,dev:2500",
                    help="per-split max docs, same uid-hash subset as train.py (empty = no cap)")
    a = ap.parse_args()

    fx = FeatureExtractor(a.observer, a.performer, a.max_len, device=a.device,
                          dtype=torch.bfloat16 if a.bf16 else torch.float32,
                          observer_revision=a.observer_revision, performer_revision=a.performer_revision)
    if a.rep_dir_cache and os.path.exists(a.rep_dir_cache):
        fx.rep_dirs = torch.load(a.rep_dir_cache)
    elif a.rep_train:
        data = []
        for p in a.rep_train.split(","):
            data += json.load(open(p, encoding="utf8"))
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(data))[: a.rep_n]
        fx.fit_rep_direction([data[i]["direct_prompt"] for i in idx], [data[i]["human_text"] for i in idx])
        if a.rep_dir_cache:
            torch.save(fx.rep_dirs, a.rep_dir_cache)

    from provseg.data.torch_data import select_records
    todo = select_records(a.records, a.splits, a.limit, a.cap)
    feats = {}
    for r in tqdm(todo, desc="features", mininterval=60):
        meta = r["meta"]
        raw = meta.get("raw_text") if "word_spans" in meta else None
        feats[meta["uid"]] = fx.word_features(r["words"], raw, meta.get("word_spans"))
    if torch.cuda.is_available():
        print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    np.savez_compressed(a.out, **feats)
    from ..provenance import file_hash, write_json
    from pathlib import Path
    write_json(Path(a.out).with_suffix(".meta.json"), {
        "feature_schema": FEATURE_SCHEMA, "feature_names": FEAT_NAMES, "sha256": file_hash(a.out),
        "data_sha256": file_hash(a.records), "uids": sorted(feats), "max_tokens": a.max_len,
        "observer": a.observer, "performer": a.performer,
        "rep_direction_fitted": fx.rep_dirs is not None,
        "requested_observer_revision": a.observer_revision,
        "requested_performer_revision": a.performer_revision,
        "observer_revision": getattr(fx.obs.config, "_commit_hash", None) or a.observer_revision,
        "performer_revision": getattr(fx.perf.config, "_commit_hash", None) or a.performer_revision,
        "text_view": "raw_offsets_when_available_else_normalized_words", "splits": a.splits,
        "dtype": str(next(fx.obs.parameters()).dtype), "device": fx.dev})


if __name__ == "__main__":
    main()
