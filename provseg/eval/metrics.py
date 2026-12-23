"""Evaluation metrics for word-level provenance.

All functions take per-document integer arrays: gold in {0,1,-1(ignore)},
pred in {0,1} or {0,1,2(Unknown)}.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def _flat(golds, preds):
    if len(golds) != len(preds):
        raise ValueError("gold/prediction document counts differ")
    for g, p in zip(golds, preds):
        if np.asarray(g).shape != np.asarray(p).shape:
            raise ValueError("gold/prediction word alignment mismatch")
    if not golds:
        return np.array([], dtype=int), np.array([], dtype=int)
    g = np.concatenate([np.asarray(x) for x in golds])
    p = np.concatenate([np.asarray(x) for x in preds])
    m = g >= 0
    return g[m], p[m]


def word_metrics(golds, preds) -> dict:
    g, p = _flat(golds, preds)
    ans = p != 2
    doc_risks = []
    for gold, pred in zip(golds, preds):
        gold, pred = np.asarray(gold), np.asarray(pred)
        kept = (gold >= 0) & (pred != 2)
        if kept.any():
            doc_risks.append(float((pred[kept] != gold[kept]).mean()))
    out = {"coverage": float(ans.mean()) if len(ans) else 0.0,
           "answered_words": int(ans.sum()), "labeled_words": len(g),
           "answered_documents": len(doc_risks),
           "document_selective_risk": float(np.mean(doc_risks)) if doc_risks else float("nan"),
           "selective_risk": float("nan"), "acc": float("nan"),
           "macro_f1": float("nan"), "ai_f1": float("nan")}
    if ans.any():
        out["acc"] = float((p[ans] == g[ans]).mean())
        out["macro_f1"] = float(f1_score(g[ans], p[ans], average="macro", labels=[0, 1], zero_division=0))
        out["ai_f1"] = float(f1_score(g[ans], p[ans], pos_label=1, average="binary", zero_division=0))
        out["selective_risk"] = 1 - out["acc"]
    return out


def spans(lab):
    """Maximal runs of label 1 as (start, end) half-open."""
    out, i, lab = [], 0, list(lab)
    while i < len(lab):
        if lab[i] == 1:
            j = i
            while j < len(lab) and lab[j] == 1:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def match_spans(predicted, gold, iou=0.5):
    """Maximum-cardinality IoU matching; total IoU breaks ties.

    Template: DETR's HungarianMatcher (facebookresearch/detr/models/matcher.py).
    This is independent 1D metric code, not DETR's learned matching loss.
    """
    from scipy.optimize import linear_sum_assignment

    if not 0 < iou <= 1:
        raise ValueError("IoU threshold must be in (0,1]")
    if not predicted or not gold:
        return 0
    overlap = np.zeros((len(predicted), len(gold)))
    for i, a in enumerate(predicted):
        for j, b in enumerate(gold):
            inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
            union = (a[1] - a[0]) + (b[1] - b[0]) - inter
            overlap[i, j] = inter / union if union else 0.0
    eligible = overlap >= iou
    # One extra valid match must dominate every possible IoU tie-break gain.
    reward = eligible * (min(overlap.shape) + 1 + overlap)
    rows, cols = linear_sum_assignment(-reward)
    return int(eligible[rows, cols].sum())


def span_f1(golds, preds, iou: float = 0.5) -> float:
    """AI-span F1 with optimal one-to-one matching; ignore gaps split regions.

    Unknown predictions count as non-AI. All-empty span sets score zero;
    report this convention rather than interpreting it as failed localization.
    """
    _flat(golds, preds)  # validate alignment before zip
    tp = fp = fn = 0
    for g, p in zip(golds, preds):
        g, p = np.asarray(g), np.asarray(p)
        for a, b in spans((g >= 0).astype(int)):
            gs, ps = spans((g[a:b] == 1).astype(int)), spans((p[a:b] == 1).astype(int))
            matched = match_spans(ps, gs, iou)
            tp += matched
            fp += len(ps) - matched
            fn += len(gs) - matched
    return 2 * tp / max(2 * tp + fp + fn, 1)


def boundary_mae(golds, preds) -> float:
    """Model-word first-AI MAE on monotone binary gold, including both endpoints.

    This is not native SemEval scoring: use saved native boundaries/offsets there.
    General alternating-authorship gold has no single boundary; return NaN rather
    than silently evaluating a different subset. Selective outputs also lack a
    complete boundary decision.
    """
    _flat(golds, preds)
    errs = []
    for g, p in zip(golds, preds):
        g, p = np.asarray(g), np.asarray(p)
        if not len(g) or not np.isin(g, [0, 1]).all() or not np.isin(p, [0, 1]).all() or np.any(np.diff(g) < 0):
            return float("nan")
        gb = int(np.argmax(g == 1)) if (g == 1).any() else len(g)
        pb = int(np.argmax(p == 1)) if (p == 1).any() else len(p)
        errs.append(abs(gb - pb))
    return float(np.mean(errs)) if errs else float("nan")


def ratio_mae(golds, preds) -> float:
    """Full-coverage hard-label ratio MAE; undefined when a labeled word is Unknown."""
    _flat(golds, preds)
    errs = []
    for g, p in zip(golds, preds):
        g, p = np.asarray(g), np.asarray(p)
        m = g >= 0
        if not m.any():
            continue
        if (p[m] == 2).any():
            return float("nan")
        errs.append(abs(g[m].mean() - p[m].mean()))
    return float(np.mean(errs)) if errs else float("nan")


def risk_coverage(golds, preds, confs, n: int = 50):
    """Tie-aware threshold curve and right-step area; ties are accepted together.

    With distinct scores this equals discrete rank AURC. With ties it represents
    achievable threshold selections, not an arbitrary ordering inside a block.
    """
    g, p = _flat(golds, preds)
    if len(confs) != len(golds) or any(np.asarray(c).shape != np.asarray(g).shape for c, g in zip(confs, golds)):
        raise ValueError("confidence/word alignment mismatch")
    if not len(g):
        return np.array([]), np.array([]), float("nan")
    c = np.concatenate([np.asarray(x) for x in confs])
    c = c[np.concatenate([np.asarray(x) >= 0 for x in golds])]
    if not np.isfinite(c).all() or not np.isin(p, [0, 1]).all():
        raise ValueError("risk curve requires finite scores and raw binary predictions")
    order = np.argsort(-c)
    err = (p[order] != g[order]).astype(float)
    ends = np.r_[np.flatnonzero(c[order][1:] != c[order][:-1]), len(c) - 1]
    risks = np.cumsum(err)[ends] / (ends + 1)
    coverage = (ends + 1) / len(err)
    aurc = float(np.sum(np.diff(np.r_[0, coverage]) * risks))
    idx = np.unique(np.linspace(0, len(ends) - 1, min(n, len(ends))).astype(int))
    return coverage[idx], risks[idx], aurc


def ece(golds, confs_pos, bins: int = 15) -> float:
    """Expected calibration error of P(AI) at word level."""
    g = np.concatenate([np.asarray(x) for x in golds])
    c = np.concatenate([np.asarray(x)[: len(y)] for x, y in zip(confs_pos, golds)])
    m = g >= 0
    g, c = g[m], c[m]
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (c >= lo) & (c < hi if hi < 1 else c <= hi)
        if s.any():
            tot += s.mean() * abs(c[s].mean() - g[s].mean())
    return float(tot)


def word_auroc(golds, probs) -> float:
    """Word-level AUROC of P(AI) (Binoculars / Fast-DetectGPT style, at word granularity)."""
    from sklearn.metrics import roc_auc_score
    g = np.concatenate([np.asarray(x) for x in golds])
    s = np.concatenate([np.asarray(pr)[: len(x), 1] for x, pr in zip(golds, probs)])
    m = (g >= 0) & np.isfinite(s)
    return float(roc_auc_score(g[m], s[m])) if len(set(g[m].tolist())) == 2 else float("nan")


def all_metrics(golds, preds, probs=None, confidences=None) -> dict:
    m = word_metrics(golds, preds)
    m["span_f1"] = span_f1(golds, preds)
    m["boundary_mae"] = boundary_mae(golds, preds)
    m["ratio_mae"] = ratio_mae(golds, preds)
    m["metric_scope"] = "answered_words" if any((np.asarray(p) == 2).any() for p in preds) else "full_coverage_words"
    m["boundary_coordinate"] = "model_words; monotone gold only; native scorer separate"
    m["aurc_convention"] = "threshold_ties_together_right_step"
    if probs is not None:
        # Unknown labels have lost the original structured decision. Do not
        # silently replace it with local argmax to invent a risk-coverage curve.
        if not any((np.asarray(p) == 2).any() for p in preds):
            confidence = confidences if confidences is not None else [
                np.asarray(pr)[np.arange(len(p)), np.asarray(p, dtype=int)] for p, pr in zip(preds, probs)]
            _, _, m["aurc"] = risk_coverage(golds, preds, confidence)
        m["ece"] = ece(golds, [np.asarray(pr)[:, 1] for pr in probs])
        m["auroc"] = word_auroc(golds, probs)
    return m


_END = (".", "!", "?")


def sentence_spans(words):
    """Rule-based sentence split over whitespace words: a sentence ends at a word whose text,
    stripped of closing quotes/brackets, ends with . ! or ?  Returns [(start, end)] half-open."""
    out, s = [], 0
    for i, w in enumerate(words):
        if w.rstrip("\"')]}”’").endswith(_END):
            out.append((s, i + 1))
            s = i + 1
    if s < len(words):
        out.append((s, len(words)))
    return out


def _majority(x):
    from collections import Counter
    return int(Counter(np.asarray(x).tolist()).most_common(1)[0][0])


def sentence_metrics(words_list, golds, preds, intervals=None, probs=None) -> dict:
    """Common word-majority protocol, optionally using saved dataset sentences.

    Punctuation fallback is explicitly heuristic, not official SeqXGPT Punkt.
    Sentence probability is mean word P(AI), an explicitly adapted score.
    """
    _flat(golds, preds)
    if len(words_list) != len(golds):
        raise ValueError("sentence/text document alignment mismatch")
    g_all, p_all, scores = [], [], []
    for ri, (ws, g, p) in enumerate(zip(words_list, golds, preds)):
        g, p = np.asarray(g), np.asarray(p)
        regions = intervals[ri] if intervals is not None and intervals[ri] is not None else sentence_spans(ws[:len(g)])
        for a, b in regions:
            if not 0 <= a <= b <= len(g):
                raise ValueError("sentence interval outside model words")
            m = g[a:b] >= 0
            if not m.any():
                continue
            g_all.append(_majority(g[a:b][m]))
            p_all.append(_majority(p[a:b][m]))
            if probs is not None:
                scores.append(float(np.asarray(probs[ri])[a:b, 1][m].mean()))
    if not g_all:
        return {"sent_acc": float("nan"), "sent_f1": float("nan")}
    g_all, p_all = np.array(g_all), np.array(p_all)
    from sklearn.metrics import matthews_corrcoef, roc_auc_score
    return {"sent_acc": float((g_all == p_all).mean()), "sent_n": len(g_all),
            "sent_f1": float(f1_score(g_all, p_all, average="macro", labels=[0, 1], zero_division=0)),
            "sent_mcc": float(matthews_corrcoef(g_all, p_all)) if len(set(g_all.tolist()) | set(p_all.tolist())) > 1 else 0.0,
            "sent_auroc": float(roc_auc_score(g_all, scores)) if probs is not None and len(set(g_all.tolist())) == 2 else float("nan"),
            "sentence_protocol": "saved_intervals_or_punctuation_fallback; majority_first_tie; mean_word_probability"}


def window_diff(golds, preds, k=None) -> float:
    """WCP reference convention, on the supplied units, document-averaged.

    Reference scripts/metrics.py: floor(T/(2*n_segments)), min k=1. To match a
    sentence-level benchmark, callers must supply sentence labels, not words.
    Unknown/ignored positions have no full segmentation: return NaN.
    """
    _flat(golds, preds)
    vals = []
    for g, p in zip(golds, preds):
        g, p = np.asarray(g), np.asarray(p)
        if not np.isin(g, [0, 1]).all() or not np.isin(p, [0, 1]).all():
            return float("nan")
        n = len(g)
        if n < 2:
            vals.append(0.0)
            continue
        bg = (g[1:] != g[:-1]).astype(int)
        bp = (p[1:] != p[:-1]).astype(int)
        kk = max(1, n // (2 * (int(bg.sum()) + 1))) if k is None else k
        if type(kk) is not int or kk < 1:
            raise ValueError("WindowDiff k must be positive integer")
        if kk >= n:
            vals.append(0.0)
            continue
        cg, cp = np.r_[0, np.cumsum(bg)], np.r_[0, np.cumsum(bp)]
        dg = cg[kk:] - cg[:-kk]
        dp = cp[kk:] - cp[:-kk]
        vals.append(float((dg != dp).mean()))
    return float(np.mean(vals)) if vals else float("nan")
