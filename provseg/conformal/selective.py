"""Learn-then-Test abstention with an explicit document or pooled-word target.

The model, confidence rule and finite threshold grid must be fixed independently
of IID calibration documents. Dependence within a document is allowed; mere
exchangeability of arbitrary dependent documents is insufficient for the HB test.

``document`` controls E[errors / answered | answered > 0] for a random document.
``word`` controls E[errors] / E[answered], requiring a predeclared document-length
bound B. Its bounded test loss is alpha + (errors - alpha * answered) / B, with
ALL documents retained. These targets differ for unequal document lengths.

References / implementation templates (independently implemented here):
  https://github.com/aangelopoulos/ltt (core/bounds.py, fixed-grid tests)
  https://github.com/aangelopoulos/nonmonotonic-crc (selective.py, signed loss)
The latter has a different expected-risk theorem; its guarantee is NOT reused.
The complete derivation and scope are in docs/calibration.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom


def _hb_pvalue(rhat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for H0: R > alpha given empirical mean rhat over n bounded units."""
    if n <= 0 or rhat >= alpha:
        return 1.0
    def h(a, b):
        return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b)) if 0 < a < 1 else (
            -math.log(1 - b) if a == 0 else -math.log(b))
    hoeff = math.exp(-n * h(rhat, alpha))
    bentkus = math.e * binom.cdf(math.ceil(n * rhat), n, alpha)
    return min(hoeff, bentkus, 1.0)


def span_confidence(pred: np.ndarray, conf: np.ndarray, reduction="mean") -> np.ndarray:
    """Pool within predicted runs; min cannot promote an unstable word to stable."""
    out = conf.copy()
    i = 0
    while i < len(pred):
        j = i
        while j < len(pred) and pred[j] == pred[i]:
            j += 1
        out[i:j] = conf[i:j].min() if reduction == "min" else conf[i:j].mean()
        i = j
    return out


@dataclass
class SelectiveCalibrator:
    alpha: float = 0.05
    delta: float = 0.1
    span_mode: bool = True
    span_reduction: str = "mean"
    method: str = "bonferroni"   # or "fixed_sequence"
    lam: float = 1.01   # abstain on everything until calibrated
    risk_target: str = "document"
    max_doc_words: int = 4096  # predeclared support bound, not fitted on calibration
    max_group_documents: int = 64  # source-group support bound when group_ids are supplied
    min_documents: int = 10
    certified: bool = False
    summary: dict = field(default_factory=dict)
    thresholds: list[float] | None = None

    def __post_init__(self):
        if not 0 < self.alpha < 1 or not 0 < self.delta < 1:
            raise ValueError("alpha and delta must lie strictly between 0 and 1")
        if self.risk_target not in {"document", "word"}:
            raise ValueError("risk_target must be document or word")
        if self.span_reduction not in {"mean", "min"}:
            raise ValueError("span_reduction must be mean or min")
        if self.method not in {"bonferroni", "fixed_sequence"}:
            raise ValueError("unknown multiple-testing method")
        if self.max_doc_words < 1 or self.min_documents < 1 or self.max_group_documents < 1:
            raise ValueError("document bound and minimum sample size must be positive")
        if self.thresholds is not None:
            grid = np.asarray(self.thresholds, dtype=float)
            if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1)):
                raise ValueError("thresholds must be a nonempty finite vector in [0,1]")

    @staticmethod
    def default_grid():
        return np.unique(np.concatenate([np.linspace(0.5, 0.95, 10), 1 - np.logspace(-1.3, -4, 15)]))[::-1]

    def _doc_stats(self, preds, confs, golds, lam):
        risks, answered = [], 0
        for p, c, g in zip(preds, confs, golds):
            keep = (c >= lam) & (g >= 0)
            k = keep.sum()
            if k == 0 and self.risk_target == "document":
                continue
            answered += k
            risks.append(((p[keep] != g[keep]).sum(), k))
        return risks, answered

    def fit(self, preds, probs, golds, grid=None, ambig=None, group_ids=None):
        """preds/golds: list of int arrays per doc; probs: list of (T,2) arrays;
        ambig: optional list of per-word ambiguity u >= 0 (confidence becomes p_max / (1 + u))."""
        if not (len(preds) == len(probs) == len(golds)) or not preds:
            raise ValueError("nonempty aligned document lists required")
        if ambig is not None and len(ambig) != len(preds):
            raise ValueError("ambiguity/document counts differ")
        for p, pr, g in zip(preds, probs, golds):
            if np.asarray(g).shape != np.asarray(p).shape:
                raise ValueError("prediction/gold word alignment mismatch")
            if not np.isin(g, [-1, 0, 1]).all():
                raise ValueError("gold labels must be -1/0/1")
            if self.risk_target == "word" and len(g) > self.max_doc_words:
                raise ValueError("document exceeds the predeclared max_doc_words bound")
        ambig = ambig if ambig is not None else [None] * len(preds)
        confs = [self.confidence(p, pr, u) for p, pr, u in zip(preds, probs, ambig)]
        groups = None
        if group_ids is not None:
            if len(group_ids) != len(preds):
                raise ValueError("source-group IDs must align with documents")
            groups = {}
            for index, key in enumerate(group_ids):
                groups.setdefault(key, []).append(index)
            if any(len(indices) > self.max_group_documents for indices in groups.values()):
                raise ValueError("source group exceeds max_group_documents support bound")
            if self.risk_target == "word" and any(
                sum(len(golds[i]) for i in indices) > self.max_doc_words for indices in groups.values()
            ):
                raise ValueError("source-group words exceed max_doc_words support bound")
        grid = (self.default_grid() if self.thresholds is None else np.asarray(self.thresholds, dtype=float)) if grid is None else np.asarray(grid, dtype=float)
        if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or np.any((grid < 0) | (grid > 1)):
            raise ValueError("fixed grid must be a nonempty finite vector in [0,1]")
        grid = np.unique(grid)[::-1]
        cutoff = self.delta / len(grid) if self.method == "bonferroni" else self.delta
        self.certified, self.lam = False, 1.01
        trials = []
        best = None
        for lam in grid:
            risks, answered = self._doc_stats(preds, confs, golds, lam)
            if groups is not None:
                losses = []
                for indices in groups.values():
                    numerator = denominator = 0.0
                    for i in indices:
                        kept = (confs[i] >= lam) & (np.asarray(golds[i]) >= 0)
                        k = int(kept.sum())
                        e = int((np.asarray(preds[i])[kept] != np.asarray(golds[i])[kept]).sum())
                        if self.risk_target == "document":
                            numerator += e / k if k else 0.0
                            denominator += int(k > 0)
                        else:
                            numerator += e
                            denominator += k
                    bound = self.max_group_documents if self.risk_target == "document" else self.max_doc_words
                    losses.append(self.alpha + (numerator - self.alpha * denominator) / bound)
                losses = np.asarray(losses)
            elif self.risk_target == "document":
                losses = np.array([e / k for e, k in risks])
            else:
                losses = np.array([self.alpha + (e - self.alpha * k) / self.max_doc_words for e, k in risks])
            pvalue = _hb_pvalue(float(losses.mean()), len(losses), self.alpha) if len(losses) >= self.min_documents else 1.0
            accepted = answered > 0 and pvalue <= cutoff
            trials.append({"threshold": float(lam), "independent_units": len(losses), "answered_words": int(answered),
                           "pvalue": pvalue, "accepted": bool(accepted)})
            if accepted:
                best = float(lam) if best is None else min(best, float(lam))
            elif self.method == "fixed_sequence":
                # A fixed sequence must stop at EVERY non-rejection, including
                # insufficient samples; skipping a failed test invalidates FWER.
                break
        self.lam = 1.01 if best is None else float(best)
        self.certified = best is not None
        self.summary = {"risk_target": self.risk_target, "calibration_documents": len(preds),
                        "threshold": self.lam, "certified": self.certified, "trials": trials,
                        "alpha": self.alpha, "delta": self.delta, "max_doc_words": self.max_doc_words,
                        "source_grouped": groups is not None, "max_group_documents": self.max_group_documents,
                        "assumptions": "IID source groups or independent documents; fixed model/confidence/grid; same population; declared support bounds"}
        return self

    def confidence(self, pred, prob, u=None):
        pred, prob = np.asarray(pred), np.asarray(prob, dtype=float)
        if pred.ndim != 1 or prob.shape != (len(pred), 2) or not np.isin(pred, [0, 1]).all():
            raise ValueError("binary decoded predictions and aligned (words,2) probabilities required")
        if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)) or not np.allclose(prob.sum(-1), 1):
            raise ValueError("probabilities must be finite, normalized and within [0,1]")
        if self.risk_target == "word" and len(pred) > self.max_doc_words:
            raise ValueError("inference document exceeds max_doc_words; word-risk guarantee is out of scope")
        # Structured decoding can disagree with local argmax. Confidence must
        # describe the label actually returned, not the alternative label.
        c = prob[np.arange(len(pred)), pred.astype(int)]
        if u is not None:
            u = np.asarray(u)
            if u.shape != c.shape or not np.isfinite(u).all() or np.any(u < 0):
                raise ValueError("ambiguity must be aligned, finite and nonnegative")
            c = c / (1.0 + u)
        return span_confidence(np.asarray(pred), c, self.span_reduction) if self.span_mode else c

    def apply(self, pred, prob, u=None):
        """Returns labels in {0:H, 1:A, 2:Unknown}."""
        c = self.confidence(pred, prob, u)
        out = np.asarray(pred).copy()
        out[c < self.lam] = 2
        return out
