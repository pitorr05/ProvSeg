"""Evidence-family deletion envelopes for structured provenance decisions.

Candidate method, not a claim of established novelty or adversarial certification.
References: HeMIS (missing modalities), single-source multimodal robustness,
and the existing SeqXGPT BMES decoder. See docs/method.md for the exact transfer.
No external implementation is copied.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .seqx import class_probs


def evidence_families(names, specifications=()):
    """Partition correlated channels explicitly; context is a separate default family."""
    if len(set(names)) != len(names) or not names:
        raise ValueError("evidence player names must be unique and nonempty")
    if not specifications:
        groups = [[i for i, name in enumerate(names) if name != "context"]]
        if "context" in names:
            groups.append([names.index("context")])
        return [g for g in groups if g]
    groups, assigned, group_names = [], set(), set()
    for specification in specifications:
        label, sep, raw = specification.partition(":")
        if not sep or not label or label in group_names:
            raise ValueError("families must have unique names: family:channel_a,channel_b")
        group_names.add(label)
        members = raw.split(",")
        if not members or any(name not in names for name in members):
            raise ValueError(f"unknown/empty evidence family: {specification}; available={names}")
        indices = [names.index(name) for name in members]
        if len(set(indices)) != len(indices) or assigned.intersection(indices):
            raise ValueError("evidence families must not overlap")
        groups.append(indices)
        assigned.update(indices)
    if assigned != set(range(len(names))):
        raise ValueError("every evidence player must belong to exactly one family")
    return groups


def family_dropout(batch_size, players, groups, probability, device):
    """Drop a correlated family together; same masking operation at train/inference."""
    if not 0 <= probability < 1:
        raise ValueError("family dropout must be in [0,1)")
    keep = torch.ones(batch_size, players, device=device)
    present = torch.rand(batch_size, len(groups), device=device) >= probability
    for i, indices in enumerate(groups):
        keep[:, indices] = present[:, i:i + 1].to(keep.dtype)
    return keep


def deletion_masks(players, groups, device, dtype):
    full = torch.ones(players, device=device, dtype=dtype)
    masks = [full]
    for indices in groups:
        mask = full.clone()
        mask[indices] = 0
        masks.append(mask)
    return torch.stack(masks)


def robust_emissions(logits, weight):
    """Convex full/envelope scores for a shared sequence path.

    logits: (coalitions, batch, words, tags). At weight=1, every path's
    additive score is a lower bound on its score under each declared deletion
    mask. This is NOT exact global max-min decoding and not a probability model.
    """
    if not 0 <= weight <= 1 or logits.ndim != 4 or logits.shape[0] < 1:
        raise ValueError("weight in [0,1] and (coalitions,batch,words,tags) logits required")
    scores = logits.float().log_softmax(-1)
    return (1 - weight) * scores[0] + weight * scores.amin(0)


@dataclass
class CoalitionDecision:
    emissions: torch.Tensor
    paths: torch.Tensor
    full_probabilities: torch.Tensor
    min_support: torch.Tensor
    agreement: torch.Tensor
    confidence: torch.Tensor
    ambiguity: torch.Tensor


@torch.no_grad()
def structured_coalition_decision(model, x, mask, ctx, groups, weight=0.5, n_classes=2, require_consensus=True):
    """Reuse encoder states; only the tagger head is rerun for G+1 masks."""
    if model.training:
        raise ValueError("coalition decisions require eval mode (dropout disabled)")
    if n_classes != 2:
        raise ValueError("coalition provenance currently supports binary H/AI only")
    masks = deletion_masks(model.n_players, groups, x.device, x.dtype)
    logits = torch.stack([model.head(x, mask, ctx, keep.expand(x.shape[0], -1)) for keep in masks])
    emissions = robust_emissions(logits, weight)
    paths = model.decode(emissions, mask)
    labels = (paths // 4).clamp(min=0)
    probabilities = class_probs(logits, n_classes)
    support = probabilities.gather(-1, labels[None, ..., None].expand(len(masks), -1, -1, 1)).squeeze(-1)
    min_support = support.amin(0)
    decoded = torch.stack([model.decode(scores, mask) // 4 for scores in logits])
    agreement = (decoded == labels[None]).float().mean(0)
    confidence = min_support * ((agreement == 1).float() if require_consensus else agreement)
    full = probabilities[0]
    full_support = full.gather(-1, labels[..., None]).squeeze(-1)
    # Calibrator confidence c/(1+u) matches deletion support (up to epsilon at
    # exact zero); probabilities remain the normalized full-input probabilities.
    ambiguity = (full_support / confidence.clamp_min(1e-12) - 1).clamp_min(0)
    return CoalitionDecision(emissions, paths, full, min_support.masked_fill(~mask, 0),
                             agreement.masked_fill(~mask, 0), confidence.masked_fill(~mask, 0),
                             ambiguity.masked_fill(~mask, 0))
