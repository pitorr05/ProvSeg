# Data contract and label semantics

Inputs are JSONL Records with `doc_id`, dataset, words, aligned binary labels
(`-1` ignored), split, generator/domain when known, and a unique `meta.uid`.
The inference model reads final-text evidence and optional final-text context.
Edit traces/history are not test-time model inputs.

| Dataset | Operational label |
|---|---|
| SemEval-8C | Human prefix then machine continuation; original integer boundary in literal-space tokens, raw offsets retained for model words |
| SeqXGPT | Character prefix/continuation projected to whitespace words |
| Beemo | Original human/model labels and retained provenance inferred by text diff after human editing |
| PASTED | Explicit paraphrase target by default; provenance target is a separately named adaptation. Original sentence intervals/labels retained. |
| CoAuthor | Authorship replayed from interaction events |
| EditLens | Edit-extent dataset adapted by its loader; document score is not direct word supervision |

These labels do not all measure the same kind of authorship. A method comparison
must state its label conversion. Whitespace-word ratios do not directly measure
semantic contribution or the last editor's identity. Final text cannot always
identify its historical generation process.

The accepted main protocol is SemEval-only; see [readiness.md](readiness.md).
New processed data are in `../data/processed_paper_offsets`, separate from legacy
files. Main samples are materialized in `../data/protocols/semeval8c_n512.jsonl`
and frozen by `experiments/protocol_semeval8c_n512.json`. Training seeds do not
change these IDs. Native SemEval gold is never clipped or recovered from word
labels. Near duplicates and the other corpora's native protocols remain unaudited
at this readiness level. PASTED's loader still filters examples below eight words;
it needs a separate official-reproduction population audit before a native claim.

`prepare` checks record schema, source-ID overlap and exact-text overlap. It
does not prove absence of near duplicates or cross-corpus contamination. Keep
official/historical data unchanged; a repaired source-group split must be a
separately named protocol, not an unnoticed replacement.

Calibration groups related records by source ID; IID assumptions refer to sources,
not every edit version or every word. Source identifiers do not automatically
resolve unknown shared prompts or cross-dataset duplicates.

`--dataset` selects the evaluation dataset. Training datasets are explicitly set
with `--set 'data.train_datasets=[semeval8c,beemo]'`; changing the evaluation target
alone is an OOD comparison, not retraining on the new dataset.
