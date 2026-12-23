"""Mechanism counterexamples and score guarantees for the research candidate."""
import itertools

import numpy as np
import pytest
import torch

from baselines.seqxgpt.official.seqxgpt_model import ConditionalRandomField, allowed_transitions
from provseg.conformal.selective import SelectiveCalibrator
from provseg.models.coalitions import (deletion_masks, evidence_families, family_dropout,
                                       robust_emissions, structured_coalition_decision)
from provseg.models.seqx import SeqXNet, bmes_id2label


def test_correlated_players_are_removed_and_sampled_together():
    names = ["ll_obs", "fdg_z", "context"]
    groups = evidence_families(names, ["statistics:ll_obs,fdg_z", "semantic:context"])
    assert deletion_masks(3, groups, "cpu", torch.float32).tolist() == [[1, 1, 1], [0, 0, 1], [1, 1, 0]]
    torch.manual_seed(123)
    keep = family_dropout(200, 3, groups, 0.5, "cpu")
    assert torch.equal(keep[:, 0], keep[:, 1])
    assert (keep[:, 0] != keep[:, 2]).any()
    for invalid in [["a:ll_obs", "b:fdg_z,ll_obs,context"], ["a:ll_obs"], ["a:unknown"]]:
        with pytest.raises(ValueError):
            evidence_families(names, invalid)


def test_envelope_lower_bound_for_every_path_and_not_a_posterior():
    torch.manual_seed(4)
    logits = torch.randn(3, 1, 3, 8)
    scores = logits.log_softmax(-1)
    envelope = robust_emissions(logits, 1)
    for path in itertools.product(range(8), repeat=3):
        bound = sum(envelope[0, i, t] for i, t in enumerate(path))
        originals = torch.stack([sum(scores[m, 0, i, t] for i, t in enumerate(path)) for m in range(3)])
        assert (bound <= originals + 1e-6).all()
    assert (envelope.exp().sum(-1) < 1).all()  # do not reinterpret as full-model probabilities
    with pytest.raises(ValueError):
        robust_emissions(logits, 1.1)


def test_zero_envelope_weight_preserves_actual_bmes_path():
    torch.manual_seed(8)
    model = SeqXNet(bmes_id2label(["human", "AI"]), seq_len=8, n_channels=2).eval()
    x, mask = torch.randn(2, 8, 2), torch.ones(2, 8, dtype=torch.bool)
    mask[1, 5:] = False
    full = model.head(x, mask)
    decision = structured_coalition_decision(model, x, mask, None, [[0], [1]], weight=0)
    assert torch.equal(decision.paths, model.decode(full, mask))
    assert torch.allclose(decision.full_probabilities.sum(-1), torch.ones(2, 8))
    assert decision.confidence[1, 5:].eq(0).all()
    model.train()
    with pytest.raises(ValueError, match="eval mode"):
        structured_coalition_decision(model, x, mask, None, [[0], [1]])


class ContradictionHead:
    """The first word changes decoded class when a family is removed."""
    training = False
    n_players = 2

    def __init__(self):
        labels = bmes_id2label(["human", "AI"])
        self.crf = ConditionalRandomField(num_tags=8, allowed_transitions=allowed_transitions(labels))
        self.crf.trans_m.data.zero_()

    def head(self, x, mask, ctx, keep):
        out = torch.zeros(*x.shape[:2], 8)
        out[..., 4:] = 4
        if keep[0, 0] == 0:
            out[:, 0, :4], out[:, 0, 4:] = 4, 0
        return out

    def decode(self, logits, mask):
        paths, _ = self.crf.viterbi_decode(logits, mask)
        return paths.masked_fill(~mask, -1)


def test_high_full_confidence_is_rejected_on_structured_deletion_disagreement():
    model = ContradictionHead()
    x, mask = torch.zeros(1, 4, 2), torch.tensor([[True, True, True, False]])
    decision = structured_coalition_decision(model, x, mask, None, [[0], [1]], weight=0)
    pred = (decision.paths[0, :3] // 4).numpy()
    prob = decision.full_probabilities[0, :3].numpy()
    assert pred.tolist() == [1, 1, 1]
    assert prob[:, 1].min() > 0.98
    assert decision.agreement[0, 0] < 1 and decision.confidence[0, 0] == 0
    assert decision.agreement[0, 1:3].eq(1).all()
    calibrator = SelectiveCalibrator(span_mode=False, lam=0.5)
    u = decision.ambiguity[0, :3].numpy()
    assert np.allclose(calibrator.confidence(pred, prob, u), decision.confidence[0, :3].numpy(), atol=1e-10)
    assert calibrator.apply(pred, prob, u).tolist() == [2, 1, 1]
    # Minimum pooling preserves the property for a whole predicted run.
    calibrator.span_mode, calibrator.span_reduction = True, "min"
    assert calibrator.apply(pred, prob, u).tolist() == [2, 2, 2]
    soft = structured_coalition_decision(model, x, mask, None, [[0], [1]], weight=0, require_consensus=False)
    assert soft.confidence[0, 0] > 0

