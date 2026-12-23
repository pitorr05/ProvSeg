"""Raw-text/model-word/native-boundary mappings. Reference: SemEval official FAQ.

The benchmark uses split(' '); model words are nonempty whitespace words.
Never transfer an index between these systems without the saved offsets.
"""
from __future__ import annotations
import re

ALIGNMENT_SCHEMA = "raw_offsets_1"


def whitespace_view(text):
    matches = list(re.finditer(r"\S+", text))
    return [m.group() for m in matches], [[m.start(), m.end()] for m in matches]


def space_token_view(text):
    tokens = text.split(" ")
    spans, position = [], 0
    for token in tokens:
        spans.append([position, position + len(token)])
        position += len(token) + 1
    return tokens, spans


def native_boundary_char(text, boundary):
    tokens, spans = space_token_view(text)
    if type(boundary) is not int or not 0 <= boundary <= len(tokens):
        raise ValueError("native boundary outside the declared split-space token support")
    return len(text) if boundary == len(tokens) else spans[boundary][0]


def semeval_view(text, boundary):
    words, spans = whitespace_view(text)
    if not words:
        raise ValueError("empty SemEval text needs a separately declared empty-input policy")
    point = native_boundary_char(text, boundary)
    _, native_spans = space_token_view(text)
    return words, [int(a >= point) for a, _ in spans], {
        "alignment_schema": ALIGNMENT_SCHEMA, "raw_text": text, "word_spans": spans,
        "native_token_spans": native_spans, "native_boundary": boundary,
        "native_boundary_char": point, "native_unit": "literal_space_tokens",
        "label_semantics": "human_vs_ai_continuation", "label_names": ["Human", "AI"],
    }


def validate_offsets(words, metadata):
    text, spans = metadata["raw_text"], metadata["word_spans"]
    if len(words) != len(spans):
        raise ValueError("raw word-offset count mismatch")
    previous = 0
    for word, (a, b) in zip(words, spans):
        if not 0 <= previous <= a < b <= len(text) or text[a:b] != word:
            raise ValueError("raw text/word offset mismatch")
        previous = b


def project_boundary(record, predictions):
    """First-AI projection, endpoints included; never uses gold in prediction."""
    meta = record["meta"]
    validate_offsets(record["words"], meta)
    values = list(predictions)
    if len(values) != len(record["words"]) or any(v not in (0, 1) for v in values):
        raise ValueError("native boundary needs full-coverage binary model-word predictions")
    first = next((i for i, value in enumerate(values) if value == 1), len(values))
    if first == len(values):
        return len(meta["native_token_spans"])
    return 0 if first == 0 else meta["raw_text"].count(" ", 0, meta["word_spans"][first][0])


def native_boundary_labels(record, boundary):
    meta = record["meta"]
    validate_offsets(record["words"], meta)
    point = native_boundary_char(meta["raw_text"], boundary)
    return [int(a >= point) for a, _ in meta["word_spans"]]
