# Development, calibration and final evaluation

The sample/scorer contract is frozen before training in
`experiments/protocol_semeval8c_n512.json`. It fixes train/dev/cal/test IDs,
label semantics, native coordinates, sample counts and scorer SHA256 independently
of any method source version. Training seeds never change the selected train IDs.

1. Audit offsets, releases, exact-text/source leakage and label semantics.
2. Extract fixed pretrained features; save actual model revisions and metadata.
3. Fit normalization on selected train only. Select checkpoint on dev: native
   SemEval boundary MAE for this manifest, word macro-F1 only where explicitly set.
4. Fix model, evidence families, decoder, confidence rule and calibration grid.
   Fit thresholds on cal with the declared IID unit and support. All-abstain is
   a calibration failure to obtain useful nonempty coverage, not success in quality.
5. Compare structural and confidence ablations on dev, including matched coverage,
   short-span recall and compute. Do not adapt the rule using cal and retain an
   old calibration certificate. Repeated adaptive dev use must be disclosed.
6. Freeze checkpoint/config/cache/calibration separately with freeze_protocol.py,
   then run evaluate.py --split test --final --protocol PATH. Keep all seed results.

Commands, real-model GPU smoke, fixed feature paths and full main-training flags:
[Linux](commands_linux.md) / [PowerShell](commands_powershell.md).
Baseline exchange and artifact-derived tables:
[comparison protocol](comparison_protocol.md).

Existing benchmark tests were historically exposed. A late freeze is not a new
independent holdout. Independent confirmation requires new source groups chosen
before outcomes are observed. Exact-text checks do not certify near-duplicate or
pretraining contamination absence.

Common word/span/sentence metrics and native paper reproduction are separate.
Do not call common span IoU F1 GigaCheck/Info-Mask native parity, or call punctuation
sentence splitting the official SeqXGPT Punkt evaluator. For SemEval retain the
original integer boundary and all documents, including pure Human/AI endpoints.

Raw quality always has full binary coverage. Unknown is scored separately;
ratio MAE with Unknown is undefined, not computed by filling Unknown with 0.5.
Equal-confidence AURC blocks are accepted together with right-step integration.
Local class probabilities are not structured posterior marginals. Native boundary
projection can have empty-slot quantization error even with perfect word labels.

`scripts/significance.py` remains a historical analysis tool: it requires matched
training seeds and bootstraps source groups. Its historical pickle contracts are
not automatically the new portable JSONL interface. No new confidence interval
or significance claim has been computed for the full real-data protocol.
