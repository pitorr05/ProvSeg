# Framework readiness — 18 December 2026

**YES, có điều kiện để chuyển lên server chạy GPU smoke và thí nghiệm phương
pháp.** Phần mềm đã qua regression/CPU integration và khóa sample/scorer contract.
Regression cuối: **59 tests passed**, 35 lệnh parser/config checked. Chưa có
bằng chứng GPU thực thi hoặc chất lượng dữ liệu thật. Chạy GPU smoke với
Qwen/DeBERTa thành công trước full training; không diễn giải PASS_CPU thành SOTA,
novelty được xác nhận hay bảo đảm không còn bug.

## Scorecard

| Điều kiện | Trạng thái | Bằng chứng và phạm vi |
|---|---|---|
| Data/alignment | PASS cho SemEval release local | 15.277 rows, raw offsets/native integer gold, không clip/drop mẫu ngắn; `readiness_after.json` |
| Fixed common protocol | PASS | N=512 train / 414 dev / 91 cal / 11.123 test; exact UIDs, source groups, labeled words, hashes, selection metric |
| Common metrics | PASS theo contract đã công bố | Counterexamples; official Binoculars CE direction; exhaustive small WCP WindowDiff parity; endpoint/tie/Unknown tests |
| Model computation | PASS_CPU | Forward/backward, train-only normalization, window coverage, padding/finite checks, reload, BMES parity, score bound, consensus counterexample |
| Artifact/reuse safety | PASS_CPU | Config/checkpoint/normalization checksums, seed-sensitive baseline signatures, cache schema/hash/UID checks, frozen test gate |
| CPU workflow | PASS | Three synthetic seeds 13/21/42: train → reload → raw eval → cal → selective eval → external rescore → tables |
| GPU pretrained smoke | PENDING_GPU | Local Torch CUDA build exists but `torch.cuda.is_available() == false`; Qwen/DeBERTa extraction/backprop chưa chạy |
| Real-data quality | NOT_EVALUATED | Chưa train/evaluate real-data N=512 mới; không có baseline score cho protocol này |
| Useful selective coverage | NOT_EVALUATED trên real data | Synthetic có 4 cal docs: uncertified/all-abstain; risk ở coverage=0 là undefined |
| Baseline extension | PASS interface | External JSONL exact-UID score và final registration/tamper tests; chưa xác minh mọi external trainer |
| Paper-native reproductions | BLOCKED_RESOURCE / PENDING | GigaCheck/InfoMask/HACoDet native scorers chưa verified; SenDetEX upstream runner blocker |
| Novelty / superiority / OOD | NOT_ESTABLISHED | Cơ chế đã cài, cần prior-art review và discriminating experiments; không có theorem OOD |
| New independent holdout | NOT_AVAILABLE | Existing benchmark tests historical_exposed; near-duplicate/pretraining contamination chưa được chứng nhận |

Evidence paths below are relative to the workspace root `Detect2027ICLR/`:

- `research_notes/artifacts/readiness_after.json`: data hashes, counts, projection diagnostics, original-data integrity and synthetic result audit.
- `research_notes/artifacts/pytest_readiness_final.log` and `readiness_test_summary.json`: final regression process result.
- `research_notes/artifacts/readiness_documented_commands.json`: 35 commands parser/config checked; no downloads/GPU execution implied.
- `results_framework_readiness/integration_summary.json`, `execution.log`, `tables/`: completed three-seed software integration.
- `results_paper/planned_tables/`: no real scores, all missing methods PENDING/BLOCKED.
- `ProvSeg/environment_readiness.json`: actual local package versions/hardware scope, not a tested GPU lockfile.

## B01–B12 resolution

| Audit | Resolution | Remaining limit |
|---|---|---|
| B01 SemEval coordinate mismatch | `alignment.py` preserves raw text, nonempty word offsets, literal-space native slots and gold boundary; loader saves release/IDs | Word outputs cannot always distinguish empty native slots. First-AI projection is declared, not gold-corrected. |
| B02 MAE population omission | Native MAE scores every exact-ID document including all-Human/all-AI endpoints; no mixed-only filtering | Native first boundary is not a multi-boundary segmentation score. |
| B03 Missing baseline UIDs | Missing/misaligned features fail; raw exchange rejects missing/extra/duplicate UIDs; immutable protocol overrides hidden caps | External trainer must still be audited for truthful data usage. |
| B04 Stale baseline seeds/configs | Full argument/input/source signatures and completed-file checksums; incomplete runs fail | Existing historical outputs are not promoted into new results. |
| B05 Reversed Binoculars CE | Eight-column versioned cache names reverse CE separately and adds correct observer→performer CE; tests compare official entropy code | Per-word ratio remains an adaptation; main uses small Qwen pair, not official Falcon document setting. |
| B06 Sentence protocol mismatch | Saved intervals supported; majority-first ties; sentence AUC/MCC; common fallback clearly named | Official SeqXGPT Punkt/benchmark reproduction remains separate, not claimed PASS_NATIVE. |
| B07 PASTED target conflation | Explicit paraphrase/provenance target and label names; preserved sentence intervals | Main readiness is SemEval. PASTED minimum-length filtering/source split/native PTD reproduction still need their own audit. |
| B08 WCP/MRF adaptation and WindowDiff | WindowDiff matches inspected WCP function on exhaustive small sequences; source/seed guards fixed | Word-vs-sentence units, MRF loss/aggregation and WCP detector settings differ; runners labeled adapters. |
| B09 Paper-specific metrics absent | Common scorer named explicitly; incompatible native protocols cannot be advertised as reproduced | Native GigaCheck character mAP/F1@K, InfoMask SBDA/SegPrec, HACoDet/SenDetEX original scorer parity BLOCKED/PENDING. |
| B10 Unknown=0.5 ratio | Ratio MAE returns undefined when labeled words have Unknown; raw full-coverage and selective metrics saved separately | No authorship-ratio guarantee from abstention. ECE/AUROC in selective metrics still describe raw probability scores over all labeled words, independent of selection. |
| B11 Arbitrary confidence ties | AURC accepts tied blocks together, explicit right-step area; permutation test | Values differ from rank conventions that split ties; compare every method using this same scorer. |
| B12 SenDetEX upstream issue | Upstream reference left intact, blocker recorded in comparison plan | Need author fix/verified reproduction before adding a claimed native SenDetEX row. |

The reference audit and its old failing reproduction outputs remain in
`research_notes/BENCHMARK_CODE_REVIEW.md` and `artifacts/benchmark_parity_review.json`.
They describe the pre-fix implementation, not the current acceptance test.

LM logits/computed feature matrices, encoder states at real subtokens, loss,
gradients and predictions must be finite. Only explicitly missing left-context
features use train-mean imputation. Checkpoint inference also rejects a changed
framework source fingerprint; reusing the original frozen source or retraining
is required. These numerical/artifact guards are regression tested.

## Dataset accounting and metric units

The mirror `d0rj/SemEval2024-task8/subtaskC` has 3.649 train, 505 original dev and
11.123 test examples. Original dev is partitioned by fixed source-ID hash into
414 dev and 91 cal. This is a declared common few-shot/calibration setup, not the
unaltered official training/validation protocol.

Source/exact-normalized-text checks passed before selecting N=512. They do not
prove absence of near duplicates or external contamination. The mirror card
declares Apache-2.0; preserve the card/raw-file hashes in `readiness_after.json`
and audit original component terms before redistributing text. The source ZIP
does not include the corpus or large model weights.

No original data file was modified. The new preprocessing retains pure examples
and native boundaries greater than nonempty word count. In test, 107 documents
have nonzero error when the **gold word labels** are projected through the fixed
first-AI rule; its MAE is about 0.009800 native slots. This is a projection
diagnostic, not a model result or universal lower bound for native estimators.
Do not silently reconstruct gold from word labels to remove this error.

Frozen main protocol:

```text
protocol_id = 1f5b8055e53e6e04fd4e03a6fd4a73826c14032276693bdac6881f5eff3404d9
schema      = fixed_samples_1
scorer      = common_provenance_2
```

Model/scorer revisions, dtype, window and hardware are bound in actual cache/run
metadata, separately from the method-independent sample protocol. Planned main
resources are Qwen2.5-0.5B + Qwen2.5-0.5B-Instruct, DeBERTa-v3-base, 512-token
feature/context budget, 160-word maximum window, 20 epochs, batch 8, bf16 CUDA.
Resolved commits are saved; `main` is a requested revision, not an immutable pin.
Tuning budget, extra data/model access and deviations must accompany future rows.

## Actual CPU evidence and its scientific limit

Synthetic integration deliberately encodes Human/AI lexical markers into feature
arrays. It exercises software, not pretrained statistics or the real task. The
same single engine learned the fixture for all three seeds; train loss decreased
approximately 2.926→1.030, 3.099→0.435 and 3.303→0.653. Raw dev macro-F1=1 and
native MAE=0, with no all-Human/all-AI collapse. A deterministic lexical control
also scores perfectly. There is no superiority conclusion.

Calibration has four examples, below minimum ten: all three runs abstain,
`certified=false`, coverage=0, risk undefined. Perfect raw fixture accuracy does
not make calibration valid. External JSONL rescoring reproduces raw macro-F1,
native MAE and AURC; signed reload/resume checks passed. Main context branch and
LM feature extraction remain unexecuted with actual pretrained weights locally.

## Method claim and required experiments

The revision fixes benchmark/software correctness and keeps the existing method
hypothesis. These corrections are not new research contributions. The candidate
contribution is family interventions + conservative BMES score envelope + decoded
path consensus/minimum support + run-level abstention. SeqXGPT backbone, detector
statistics, modality dropout and LTT are prior art; see [method.md](method.md).

Reject improvement claims if they disappear at matched coverage/compute, produce
coverage collapse or lose short spans. Required controls: strong context model,
full-input BMES, rho=0 versus rho>0, hard/soft/no stability, family/individual/no
dropout, context/boundary removals and no abstention. Use three fixed-subset seeds,
source-group paired intervals, clean/OOD/attack splits with distinct estimands.
One context pass and G+1 shared-head passes are required per window; no arbitrary
corruption certificate or exact sequence max-min solution is claimed.

## Migration and server handoff

Old artifacts are historical and fail the new source/schema contract. Re-extract
features from the corrected selected JSONL, retrain normalization/checkpoint,
recalibrate and refreeze. Do not rename old `xent` cache columns as `bino_xent`.
Original data, previous source ZIP, refs and old results remain intact.

Run [Linux commands](commands_linux.md) or [PowerShell commands](commands_powershell.md)
in order: environment/manifest → real-model GPU smoke → full extraction → train
→ raw dev → calibration/selective dev → ablation → freeze/final test. Then add
baselines through [the shared exchange](comparison_protocol.md). GPU results,
baseline scores and publication claims are pending actual experiments.


