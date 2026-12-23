# Implementation references and adaptations

The framework has one `SeqXNet` and one trainer in `provseg/training/engine.py`.
`scripts/train_seq.py` is a compatibility entry point, not another trainer.
No new architecture is claimed as selected by full experiments.
The implemented deletion-stability proposal and its precise prior-art boundary
are described in [method.md](method.md); it is no longer only a future fusion idea.

| Implementation | Reference inspected | Adaptation / limitation |
|---|---|---|
| Backbone, BMES, optimizer | Official SeqXGPT, `baselines/seqxgpt/official/seqxgpt_model.py` | Existing generalized backbone retained; official-weight parity is tested. Small feature LMs are a different experimental setting. |
| Configuration/runner separation | Local `CodeThamKhao/RACE/configs/`, `scripts/` | Independent YAML and CLI implementation; no RACE graph model is copied. |
| Validation-only selection and recorded experiment arguments | DomainBed `domainbed/model_selection.py`, revision `b93c22a1cf` (full revision in external manifest) | Dev selection, explicit test freeze and signed run contracts; this does not reproduce DomainBed algorithms. |
| HB concentration test | `aangelopoulos/ltt/core/bounds.py`, revision `3ad7a64ada` | Independent implementation with defined boundary cases and fixed-grid multiple testing. IID unit/estimand made explicit. |
| Signed selective loss | `aangelopoulos/nonmonotonic-crc/selective.py`, revision `f9e825d5e8` | Adapt signed loss to bounded document/source sums; retain LTT high-probability test. Do not import the different stability guarantee. |
| Span assignment | DETR `models/matcher.py`, revision `29901c51d7` | Independent 1D maximum-cardinality metric with IoU tie-breaking; no DETR architecture/training loss added. |
| Evidence attribution comparison | `CodeThamKhao/DetectorScope/detectorscope/model/detectors/auditable.py` and head implementation | Existing exhaustive channel Shapley retained. It explains local class log-odds, not decoder decisions or causal authorship. |
| FPR calibration comparison | `CodeThamKhao/MCP_RealDet/MCP.py` | Used to distinguish FPR from selective risk, not copied as a word-risk guarantee. |
| Family masks and structured deletion confidence | Existing `provseg/models/seqx.py` channel-Shapley masking, official SeqXGPT Viterbi and LTT confidence interface | Independently implemented family partition, log-score envelope and decoded-label consensus. Dropout/calibration themselves are prior art; see the MCCF/Azizi comparison in method.md. |
| Explicit CLI and separate analysis/evaluation | User-provided RepreGuard command examples and local RepreGuard README | Named data/model/sample/batch options; wrappers forward to one package. Analysis measures deletion agreement rather than reproducing RepreGuard representations. |
| CE direction and numerical guards | `refs/Binoculars/binoculars/metrics.py`, official `entropy` | Independent per-token statistics; AST reference parity. Reverse CE retained separately, per-word ratios still adapters. |
| Native boundary alignment/scoring | SemEval original literal-space contract, mirrored raw release and its original integer labels | Raw offsets and all endpoints preserved; word-to-native projection limitation disclosed. |
| WindowDiff | `CodeThamKhao/WCP_DetectLLMSegmentation/scripts/metrics.py`, `window_difference` | Independent implementation, exhaustive small-sequence parity; word units do not reproduce sentence-native setup. |
| Fixed samples / portable exchange / comparison | Official benchmark contracts and DomainBed recorded inputs/selection design above | Original method-independent protocol and exact-UID scorer interface. External source/training declarations still need audit. |

Read-only source templates, source licenses when published, exact URLs and full
commit SHAs are stored outside the publishable repo in
`research_notes/source_templates/SOURCES.json`. No source from a repository with
an unclear license has been vendored into the framework by this change.

Current adapters in `scripts/baseline_markov.py` and `baseline_wcp.py` are inherited
implementations and adaptations, not newly verified exact reproductions of every
paper setting. Keep this distinction in reported comparisons.
