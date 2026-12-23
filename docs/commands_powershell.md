# GPU commands — Windows / PowerShell

Chạy từ thư mục ProvSeg/. Giữ ../data/ bên cạnh repo. Các lệnh in đầy đủ model, data, features, decoder và budget. Model weights không đặt vào source repo.

## 1. Environment và kiểm tra manifest

Cài Torch tương thích driver/CUDA server trước, rồi cài dependencies. Environment đã kiểm thử trên CPU được ghi ở environment_readiness.json; chưa kiểm thử CUDA.
```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print('bf16:', torch.cuda.is_bf16_supported())"
python -c "from provseg.protocol import read_protocol; p=read_protocol('experiments/protocol_semeval8c_n512.json'); print(p['protocol_id']); print({s:v['n_documents'] for s,v in p['splits'].items()})"
```

Copy cả processed_paper_offsets, data/protocols và manifests sang server. Trong workspace bàn giao các files này ĐÃ CÓ: bỏ qua các lệnh tạo một lần dưới đây. Nếu build trên máy mới, cần cùng raw release/hash; script từ chối ghi đè. Muốn kiểm tra rebuild, chọn output names mới rồi so hash.
```powershell
python scripts/build_data.py --only semeval8c --hf ../data/hf --refs ../refs --out ../data/processed_paper_offsets
python scripts/create_protocol.py --data_path ../data/processed_paper_offsets/semeval8c.jsonl --output_path experiments/protocol_semeval8c_n512.json --selected_data_path ../data/protocols/semeval8c_n512.jsonl --ntrain 512 --ndev 0 --ncal 0 --ntest 0 --data_seed 0
python scripts/create_protocol.py --data_path ../data/processed_paper_offsets/semeval8c.jsonl --output_path experiments/protocol_semeval8c_gpu_smoke.json --selected_data_path ../data/protocols/semeval8c_gpu_smoke.jsonl --ntrain 8 --ndev 2 --ncal 2 --ntest 2 --data_seed 0
```


Copy the supplied source ZIP and selected JSONL byte-for-byte. A rebuild with different line endings or Git normalization can change source/data hashes: create a new protocol and rescore every method rather than editing frozen hashes.

## 2. GPU smoke với Qwen + DeBERTa thật

Kiểm tra extraction, forward/backward, checkpoint và reload trước N=512. 8 train/2 dev/2 cal/2 test là smoke protocol riêng. Chỉ evaluate DEV; hai cal docs chưa đủ certification. Test feature extraction dùng scorer pretrained cố định, không chọn phương pháp bằng test outcomes.
```powershell
python scripts/extract_features.py `
  --protocol_manifest experiments/protocol_semeval8c_gpu_smoke.json `
  --eval_data_path ../data/protocols/semeval8c_gpu_smoke.jsonl `
  --eval_feature_path ../data/feats_paper/semeval8c_gpu_smoke.npz `
  --observer_model_name_or_path Qwen/Qwen2.5-0.5B `
  --performer_model_name_or_path Qwen/Qwen2.5-0.5B-Instruct `
  --observer_revision main --performer_revision main `
  --feature_kind contrast --feature_batch_size 1 `
  --splits train,dev,cal,test --max_tokens 512 --device cuda --bf16

python scripts/train.py `
  --protocol_manifest experiments/protocol_semeval8c_gpu_smoke.json `
  --train_data_paths ../data/protocols/semeval8c_gpu_smoke.jsonl `
  --eval_data_path ../data/protocols/semeval8c_gpu_smoke.jsonl `
  --train_feature_paths ../data/feats_paper/semeval8c_gpu_smoke.npz `
  --eval_feature_path ../data/feats_paper/semeval8c_gpu_smoke.npz `
  --context_model_name_or_path microsoft/deberta-v3-base --context_model_revision main `
  --observer_model_name_or_path Qwen/Qwen2.5-0.5B `
  --performer_model_name_or_path Qwen/Qwen2.5-0.5B-Instruct `
  --observer_revision main --performer_revision main `
  --feature_names ll_obs ent_obs ll_perf bino_xent fdg_z log_rank `
  --evidence_families statistics:ll_obs,ent_obs,ll_perf,bino_xent,fdg_z,log_rank semantic:context `
  --decoder coalition_robust --robust_weight 0.5 --group_dropout --evidence_dropout 0.1 `
  --boundary_head --boundary_loss_weight 0.5 --boundary_positive_weight 5 `
  --stability_confidence --require_coalition_consensus `
  --ntrain 8 --ndev 2 --epochs 1 --batch_size 2 `
  --learning_rate 0.00005 --encoder_learning_rate 0.00002 `
  --max_words 160 --max_tokens 512 --cpu_threads 2 --seed 13 --device cuda --bf16 `
  --abstention --alpha 0.05 --delta 0.1 --risk_target document `
  --span_abstention --span_reduction min --calibration_thresholds 0.5 0.7 0.9 `
  --max_doc_words 8192 --max_group_documents 64 --min_calibration_documents 10 `
  --method_name ProvSeg-GPU-smoke --run_name provseg_gpu_smoke_s13 --output_dir ../runs_paper_smoke

python scripts/evaluate.py `
  --checkpoint_dir ../runs_paper_smoke/provseg_gpu_smoke_s13 `
  --eval_data_path ../data/protocols/semeval8c_gpu_smoke.jsonl `
  --eval_feature_path ../data/feats_paper/semeval8c_gpu_smoke.npz `
  --batch_size 2 --device cuda --bf16 `
  --split dev --no-abstention
```

Kiểm tra meta.json: history, training_seconds, peak_vram_bytes; evaluation_*.json: inference_seconds/VRAM, confusion, AI fraction, transitions và stable-but-wrong. Inference timer gồm tokenization/context/head/decode với LM features đã có, bỏ model load, chưa warmup; không phải latency end-to-end với LM online. GPU smoke chưa chạy ở máy bàn giao vì CUDA unavailable.

## 3. Extract cache N=512

Cache phải chứa đúng toàn bộ train/dev/cal/test IDs của manifest; schema contrast_2_raw_offsets, 8 cột. main được ghi cùng actual resolved commit trong metadata: pin lại commit đó để tái lập về sau. Không dùng cache cũ hoặc synthetic cho real data.
```powershell
python scripts/extract_features.py `
  --protocol_manifest experiments/protocol_semeval8c_n512.json `
  --eval_data_path ../data/protocols/semeval8c_n512.jsonl `
  --eval_feature_path ../data/feats_paper/semeval8c_n512.npz `
  --observer_model_name_or_path Qwen/Qwen2.5-0.5B `
  --performer_model_name_or_path Qwen/Qwen2.5-0.5B-Instruct `
  --observer_revision main --performer_revision main `
  --feature_kind contrast --feature_batch_size 1 `
  --splits train,dev,cal,test --max_tokens 512 --device cuda --bf16
```


## 4. Train main framework

512 là số tài liệu train. Data seed=0 cố định IDs, training seed không đổi subset. Manifest buộc checkpoint selection theo LOWEST NATIVE BOUNDARY MAE trên 414 dev docs. Engine train cap=0 sau khi đã materialize đúng 512 IDs, không có nghĩa train full 3.649 docs.
```powershell
python scripts/train.py `
  --protocol_manifest experiments/protocol_semeval8c_n512.json `
  --train_data_paths ../data/protocols/semeval8c_n512.jsonl `
  --eval_data_path ../data/protocols/semeval8c_n512.jsonl `
  --train_feature_paths ../data/feats_paper/semeval8c_n512.npz `
  --eval_feature_path ../data/feats_paper/semeval8c_n512.npz `
  --context_model_name_or_path microsoft/deberta-v3-base --context_model_revision main `
  --observer_model_name_or_path Qwen/Qwen2.5-0.5B `
  --performer_model_name_or_path Qwen/Qwen2.5-0.5B-Instruct `
  --observer_revision main --performer_revision main `
  --feature_names ll_obs ent_obs ll_perf bino_xent fdg_z log_rank `
  --evidence_families statistics:ll_obs,ent_obs,ll_perf,bino_xent,fdg_z,log_rank semantic:context `
  --decoder coalition_robust --robust_weight 0.5 --group_dropout --evidence_dropout 0.1 `
  --boundary_head --boundary_loss_weight 0.5 --boundary_positive_weight 5 `
  --stability_confidence --require_coalition_consensus `
  --ntrain 512 --ndev 0 --epochs 20 --batch_size 8 `
  --learning_rate 0.00005 --encoder_learning_rate 0.00002 `
  --max_words 160 --max_tokens 512 --cpu_threads 2 --seed 13 --device cuda --bf16 `
  --abstention --alpha 0.05 --delta 0.1 --risk_target document `
  --span_abstention --span_reduction min --calibration_thresholds 0.5 0.7 0.9 `
  --max_doc_words 8192 --max_group_documents 64 --min_calibration_documents 10 `
  --method_name ProvSeg --run_name provseg_n512_s13 --output_dir ../runs_paper
```

Chạy nguyên lệnh với seed=21/run_name=provseg_n512_s21 rồi seed=42/run_name=provseg_n512_s42. Không chọn best test seed. Nếu OOM giảm batch và dùng run mới; nếu GPU thiếu bf16, dùng --no-bf16 từ extraction đến calibration/evaluation với cache/run mới. Giữ cùng batch/dtype giữa calibration và evaluation; thay chúng cần recalibration.

## 5. Raw dev, calibration và selective dev

Inference đọc saved resolved_config.json. Các flags dưới ghi rõ data/batch/dtype/policy. Calibrator dùng 91 cal docs, không dùng dev/test để fit threshold.
```powershell
python scripts/evaluate.py `
  --checkpoint_dir ../runs_paper/provseg_n512_s13 `
  --eval_data_path ../data/protocols/semeval8c_n512.jsonl `
  --eval_feature_path ../data/feats_paper/semeval8c_n512.npz `
  --batch_size 8 --device cuda --bf16 `
  --split dev --no-abstention

python scripts/calibrate.py `
  --checkpoint_dir ../runs_paper/provseg_n512_s13 `
  --eval_data_path ../data/protocols/semeval8c_n512.jsonl `
  --eval_feature_path ../data/feats_paper/semeval8c_n512.npz `
  --batch_size 8 --device cuda --bf16 `
  --alpha 0.05 --delta 0.1 --risk_target document `
  --span_abstention --span_reduction min --calibration_thresholds 0.5 0.7 0.9 `
  --max_doc_words 8192 --max_group_documents 64 --min_calibration_documents 10

python scripts/evaluate.py `
  --checkpoint_dir ../runs_paper/provseg_n512_s13 `
  --eval_data_path ../data/protocols/semeval8c_n512.jsonl `
  --eval_feature_path ../data/feats_paper/semeval8c_n512.npz `
  --batch_size 8 --device cuda --bf16 `
  --split dev --abstention
```

Outputs ở ../runs_paper/provseg_n512_s13/: checkpoint.pt, normalization.npz, resolved_config.json, meta.json, completed.json; calibration_*.json; evaluations/*/{pred_semeval8c.pkl,predictions_*.jsonl,evaluation_*.json}. JSON ghi chính xác đường dẫn artifact. Calibration có thể certified=false/all-abstain; raw metrics vẫn giữ full coverage. Không sửa grid sau khi xem cal rồi tiếp tục claim certificate cũ.

## 6. Failure analysis và ablation

evaluation_*.json đã có diagnostics collapse/short spans/stability. Dùng prediction_path của JSON với analyze_coalitions.py --prediction_path ... --data_path ../data/protocols/semeval8c_n512.jsonl --split dev --sample_size 0 --save_plot_name ... để vẽ descriptive error plot. Explain là channel Shapley, không phải causal authorship hoặc exact attribution cho Viterbi.
```powershell
python scripts/analyze_coalitions.py --help
python scripts/explain.py `
  --checkpoint_dir ../runs_paper/provseg_n512_s13 `
  --eval_data_path ../data/protocols/semeval8c_n512.jsonl `
  --eval_feature_path ../data/feats_paper/semeval8c_n512.npz `
  --batch_size 8 --device cuda --bf16

python scripts/run_ablation.py `
  --protocol_manifest experiments/protocol_semeval8c_n512.json `
  --train_feature_paths ../data/feats_paper/semeval8c_n512.npz `
  --eval_feature_path ../data/feats_paper/semeval8c_n512.npz `
  --context_model_name_or_path microsoft/deberta-v3-base `
  --feature_names ll_obs ent_obs ll_perf bino_xent fdg_z log_rank `
  --evidence_families statistics:ll_obs,ent_obs,ll_perf,bino_xent,fdg_z,log_rank semantic:context `
  --decoder coalition_robust --robust_weight 0.5 --group_dropout --evidence_dropout 0.1 `
  --ntrain 512 --ndev 0 --epochs 20 --batch_size 8 --max_words 160 --max_tokens 512 `
  --learning_rate 0.00005 --encoder_learning_rate 0.00002 `
  --variants standard_decoder no_envelope soft_consensus no_stability_confidence individual_dropout no_dropout no_context no_boundary no_abstention `
  --seeds 13 21 42 --method_name ProvSeg --output_dir ../runs_paper_ablations `
  --results_dir ../results_paper/ablation --device cuda --bf16 --dry-run
```

Kiểm tra plan rồi bỏ --dry-run để train/evaluate. Full luôn được thêm vào suite. Cùng engine/IDs; structural variants retrain, postprocessing variants có thể dùng cùng weights khi chữ ký training cho phép. Dùng dev để so phương pháp; cal chỉ chứng nhận policy đã cố định. Báo matched coverage, short-span recall và compute; không gọi all-abstain là cải thiện.

## 7. Freeze và final test

Chỉ chạy sau khi chốt phương pháp và calibration. Hai lệnh sau dùng nguyên saved config; không đổi batch/dtype/paths sau freeze. protocol_manifest = IDs/scorer chung; protocol = freeze checkpoint/calibration riêng. Test hiện có historical_exposed, không phải holdout mới.
```powershell
python scripts/freeze_protocol.py `
  --checkpoint_dir ../runs_paper/provseg_n512_s13 `
  --device cuda --bf16 --output ../results_paper/frozen_provseg_n512_s13.json

python scripts/evaluate.py `
  --checkpoint_dir ../runs_paper/provseg_n512_s13 `
  --device cuda --bf16 --split test --final `
  --protocol ../results_paper/frozen_provseg_n512_s13.json
```

Lặp lại cho các seed, không chỉnh phương pháp theo test. Baseline chạy sau nhận đúng manifest/scorer qua [comparison_protocol.md](comparison_protocol.md). Chưa có con số baseline thật nào cho protocol này trước khi thực nghiệm.

