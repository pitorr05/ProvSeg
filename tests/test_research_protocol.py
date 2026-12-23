"""Counterexamples that can invalidate research conclusions, not shape-only tests."""
import itertools

import numpy as np
import pytest

from provseg.conformal.selective import SelectiveCalibrator, _hb_pvalue
from provseg.eval.metrics import match_spans, span_f1, word_metrics


def test_macro_document_risk_is_not_pooled_word_risk():
    gold = [np.zeros(1, int), np.zeros(99, int)]
    pred = [np.ones(1, int), np.zeros(99, int)]
    metrics = word_metrics(gold, pred)
    assert metrics["document_selective_risk"] == 0.5
    assert metrics["selective_risk"] == pytest.approx(0.01)


def test_confidence_belongs_to_decoded_prediction():
    calibrator = SelectiveCalibrator(span_mode=False, lam=0.8)
    pred = np.array([0, 1])
    prob = np.array([[0.01, 0.99], [0.01, 0.99]])
    assert np.allclose(calibrator.confidence(pred, prob), [0.01, 0.99])
    assert calibrator.apply(pred, prob).tolist() == [2, 1]


def test_pooled_word_loss_includes_empty_selection_documents():
    calibrator = SelectiveCalibrator(risk_target="word", max_doc_words=10, span_mode=False)
    stats, answered = calibrator._doc_stats([np.array([0]), np.array([1])],
                                          [np.array([0.9]), np.array([0.1])],
                                          [np.array([1]), np.array([1])], 0.5)
    assert stats == [(1, 1), (0, 0)] and answered == 1
    for alpha in [0.05, 0.1, 0.5]:
        loss = [alpha + (e - alpha * k) / 10 for e, k in stats]
        assert all(0 <= x <= 1 for x in loss)
        assert (np.mean(loss) <= alpha) == (sum(e for e, _ in stats) <= alpha * sum(k for _, k in stats))


def test_word_risk_support_bound_and_all_abstain_are_explicit():
    calibrator = SelectiveCalibrator(risk_target="word", max_doc_words=1, span_mode=False)
    with pytest.raises(ValueError, match="bound"):
        calibrator.fit([np.array([0, 0])], [np.array([[0.9, 0.1]] * 2)], [np.array([0, 0])])
    calibrator = SelectiveCalibrator(span_mode=False)
    calibrator.fit([np.array([0])], [np.array([[0.9, 0.1]])], [np.array([0])])
    assert not calibrator.certified and calibrator.lam > 1
    metrics = word_metrics([np.array([0])], [np.array([2])])
    assert metrics["coverage"] == 0 and np.isnan(metrics["selective_risk"])


def test_fixed_sequence_stops_on_insufficient_sample_nonrejection():
    pred = [np.zeros(2, int)] * 300
    prob = [np.array([[0.9, 0.1], [0.9, 0.1]])] * 300
    cal = SelectiveCalibrator(method="fixed_sequence", span_mode=False)
    cal.fit(pred, prob, pred, grid=[0.99, 0.8])
    assert not cal.certified and len(cal.summary["trials"]) == 1


def test_hb_zero_loss_boundary_and_input_validation():
    assert _hb_pvalue(0.0, 100, 0.1) == pytest.approx(0.9 ** 100)
    assert _hb_pvalue(0.2, 100, 0.1) == 1
    with pytest.raises(ValueError):
        SelectiveCalibrator(alpha=0)
    with pytest.raises(ValueError, match="aligned"):
        SelectiveCalibrator().fit([], [], [])


def test_matching_is_maximum_cardinality_and_order_invariant():
    # First prediction can match either gold at this threshold; the second
    # can only match the first. Greedy first-hit loses a legitimate match.
    predicted, gold = [(0, 5), (6, 10)], [(0, 2), (3, 10)]
    assert match_spans(predicted, gold, iou=0.2) == 2
    for p in itertools.permutations(predicted):
        for g in itertools.permutations(gold):
            assert match_spans(p, g, iou=0.2) == 2


def test_ignored_gold_cannot_create_false_positive_spans():
    gold = [np.array([1, 1, -1, -1, 0])]
    pred = [np.array([1, 1, 0, 1, 0])]
    assert span_f1(gold, pred) == 1.0
    assert span_f1([np.zeros(5, int)], [np.zeros(5, int)]) == 0


def test_alignment_and_probability_errors_fail_visibly():
    with pytest.raises(ValueError, match="alignment"):
        word_metrics([np.zeros(2)], [np.zeros(3)])
    with pytest.raises(ValueError, match="normalized"):
        SelectiveCalibrator().confidence(np.array([0]), np.array([[0.4, 0.4]]))


def test_correlated_versions_do_not_inflate_independent_calibration_count():
    pred = [np.array([0])] * 200
    prob = [np.array([[0.9, 0.1]])] * 200
    independent = SelectiveCalibrator(span_mode=False).fit(pred, prob, pred, grid=[0.8])
    grouped = SelectiveCalibrator(span_mode=False, max_group_documents=200).fit(
        pred, prob, pred, grid=[0.8], group_ids=["one-source"] * 200)
    assert independent.certified
    assert not grouped.certified
    assert grouped.summary["trials"][0]["independent_units"] == 1
