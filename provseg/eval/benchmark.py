"""Shared, model-independent scoring contract. Native and common metrics stay named.

SemEval: original integer boundary MAE, all documents. Native boundary estimates
can be supplied by a boundary method; other binary localizers use declared
first-AI projection through raw offsets. Never reconstruct gold from model labels.
"""
import numpy as np

from ..data.alignment import native_boundary_labels, project_boundary
from .metrics import all_metrics, sentence_metrics, window_diff

SCORER_SCHEMA = "common_provenance_2"


def native_boundary_metrics(records, entries):
    errors = []
    for record, entry in zip(records, entries):
        meta = record["meta"]
        if "native_boundary" not in meta:
            raise ValueError("native SemEval scorer requires original boundary metadata")
        boundary = entry.get("native_boundary")
        if boundary is None:
            boundary = project_boundary(record, entry["pred"])
        if type(boundary) is not int or not 0 <= boundary <= len(meta["native_token_spans"]):
            raise ValueError("predicted native boundary out of support")
        errors.append(abs(meta["native_boundary"] - boundary))
    return {"native_boundary_mae": float(np.mean(errors)) if errors else float("nan"),
            "native_boundary_documents": len(errors), "native_boundary_unit": "literal_space_tokens"}


def score_records(records, dump, require_probabilities=False):
    expected = {r["meta"]["uid"] for r in records}
    found = {k for k in dump if k != "__meta__"}
    if not records or len(expected) != len(records) or expected != found:
        raise ValueError(f"exact prediction UID coverage required: missing={len(expected-found)}, extra={len(found-expected)}")
    gold, pred, prob, entries = [], [], [], []
    for record in records:
        entry = dict(dump[record["meta"]["uid"]])
        if entry.get("split", record["split"]) != record["split"]:
            raise ValueError("prediction split differs from protocol")
        if "pred" not in entry and "native_boundary" in entry:
            entry["pred"] = native_boundary_labels(record, entry["native_boundary"])
        g, p = np.asarray(record["labels"]), np.asarray(entry["pred"])
        if p.shape != g.shape or not np.isin(p, [0, 1]).all():
            raise ValueError("raw scorer needs complete binary model-word predictions; score Unknown separately")
        gold.append(g); pred.append(p); entries.append(entry)
        if "prob" in entry:
            pr = np.asarray(entry["prob"], dtype=float)
            if pr.shape != (len(p), 2) or not np.isfinite(pr).all() or np.any((pr < 0) | (pr > 1)) or not np.allclose(pr.sum(-1), 1):
                raise ValueError("invalid probabilities")
            prob.append(pr)
    if prob and len(prob) != len(records):
        raise ValueError("probabilities must be present for every record or none")
    if require_probabilities and not prob:
        raise ValueError("this stage requires probabilities")
    confidence = None
    if any("selection_confidence" in e for e in entries):
        if not all("selection_confidence" in e for e in entries):
            raise ValueError("selection confidence must cover every predicted word")
        confidence = [np.asarray(e["selection_confidence"], dtype=float) for e in entries]
        if any(c.shape != g.shape or not np.isfinite(c).all() or np.any((c < 0) | (c > 1)) for c, g in zip(confidence, gold)):
            raise ValueError("invalid selection confidence")
    result = all_metrics(gold, pred, prob or None, confidences=confidence)
    intervals = [r["meta"].get("sentence_intervals") for r in records]
    result.update(sentence_metrics([r["words"] for r in records], gold, pred, intervals, prob or None))
    result["word_windowdiff"] = window_diff(gold, pred)
    if all("native_boundary" in r["meta"] for r in records):
        result.update(native_boundary_metrics(records, entries))
    result["scorer_schema"] = SCORER_SCHEMA
    result["diagnostics"] = prediction_diagnostics(gold, pred, entries)
    return result


def prediction_diagnostics(golds, predictions, entries):
    """Collapse/stability diagnostics; descriptive, no token-IID inference."""
    from .metrics import spans
    labeled_gold = np.concatenate(golds)
    labeled_pred = np.concatenate(predictions)
    valid = labeled_gold >= 0
    transitions = [int(np.count_nonzero(p[1:] != p[:-1])) for p in predictions]
    lengths = [b - a for p in predictions for a, b in spans(p)]
    result = {"gold_ai_fraction": float((labeled_gold[valid] == 1).mean()),
              "predicted_ai_fraction": float((labeled_pred[valid] == 1).mean()),
              "all_human_documents": sum(bool(np.all(p == 0)) for p in predictions),
              "all_ai_documents": sum(bool(np.all(p == 1)) for p in predictions),
              "mean_transitions": float(np.mean(transitions)), "n_ai_spans": len(lengths),
              "median_ai_span_words": float(np.median(lengths)) if lengths else None,
              "scope": "Descriptive document/word counts, not a significance test"}
    if all("agreement" in entry for entry in entries):
        agreement = np.concatenate([np.asarray(e["agreement"]) for e in entries])[valid]
        stable = agreement == 1
        errors = labeled_gold[valid] != labeled_pred[valid]
        result.update(stable_word_fraction=float(stable.mean()),
                      stable_word_error=float(errors[stable].mean()) if stable.any() else None,
                      unstable_word_error=float(errors[~stable].mean()) if (~stable).any() else None)
    return result
