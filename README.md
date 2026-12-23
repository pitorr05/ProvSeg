# ProvSeg: structured text provenance with evidence deletion stability

Một framework duy nhất trong `provseg/`; các script gọi chung model và trainer.
Mục tiêu: định vị Human/AI theo từ, dự đoán boundary và cho phép Unknown theo
policy đã hiệu chuẩn.

**Trạng thái:** regression tests và CPU integration đã chạy; GPU smoke và kết
quả dữ liệu thật còn `PENDING_GPU`. Cơ chế nghiên cứu đã cài; novelty/hiệu quả
vượt baseline chưa được chứng minh. Xem [readiness](docs/readiness.md),
[công thức phương pháp](docs/method.md), [nguồn code](docs/implementation_sources.md).

## Luồng nghiên cứu và code

```text
raw text + native offsets
 -> fixed observer/performer features -> train-only normalization
 -> context encoder + shared CNN/Transformer/BMES head
 -> full input + leave-one-evidence-family-out passes
 -> conservative score envelope -> constrained Viterbi
 -> decoded-label consensus + minimum class support
 -> span-min rule + calibrated threshold -> Human / AI / Unknown
```

| Thành phần | File | Nguồn / đóng góp |
|---|---|---|
| Raw/native alignment | `provseg/data/alignment.py` | Giữ tọa độ benchmark; sửa preprocessing, không gọi là novelty |
| LM statistics | `provseg/features/token_features.py` | Likelihood, entropy, Fast-DetectGPT, rank, đúng chiều CE Binoculars |
| Backbone | `provseg/models/seqx.py` | Tổng quát hóa SeqXGPT; context/boundary head |
| Cơ chế đề xuất | `provseg/models/coalitions.py` | Family deletion, BMES score envelope, path-consistent confidence |
| Học/reload | `provseg/training/engine.py` | Một trainer; train-only normalization; dev selection |
| Abstention | `provseg/conformal/selective.py` | Fixed-grid Learn-then-Test với điều kiện IID/support |
| Benchmark | `provseg/protocol.py`, `provseg/eval/benchmark.py` | Cùng IDs/nhãn/scorer; native boundary MAE chính cho SemEval |
| Bảng | `provseg/comparison.py` | Prediction JSONL từ baseline cài sau; CSV/JSON/Markdown/LaTeX |

Giả thuyết: prediction tự tin nhưng đổi nhãn sau khi bỏ một nhóm evidence có
risk cao hơn prediction ổn định. Phải so full-input BMES, strong context control,
rho=0/rho>0, hard/soft/no consensus, dropout và matched coverage/compute.
Sự kết hợp này chưa tự chứng minh novelty hay bảo đảm paper A*.

## Chạy GPU từng bước

Làm việc từ `ProvSeg/`, giữ `../data/` bên cạnh repo:

- **Linux/Bash:** [commands_linux.md](docs/commands_linux.md).
- **Windows/PowerShell:** [commands_powershell.md](docs/commands_powershell.md).
- **Baseline chạy sau và bảng paper:** [comparison_protocol.md](docs/comparison_protocol.md).

Chạy GPU smoke với Qwen/DeBERTa trước N=512. Máy bàn giao không có CUDA;
parser-check không thay kiểm tra GPU, download model hoặc training thật.

## Data và subset cố định

| Artifact | Train | Dev | Cal | Test |
|---|---:|---:|---:|---:|
| `../data/processed_paper_offsets/semeval8c.jsonl` | 3.649 | 414 | 91 | 11.123 |
| `experiments/protocol_semeval8c_n512.json` | 512 | 414 | 91 | 11.123 |
| `experiments/protocol_semeval8c_gpu_smoke.json` | 8 | 2 | 2 | 2 |

N=512 là 512 tài liệu train. Data seed=0 chọn IDs một lần; training seeds
13/21/42 dùng nguyên subset. Manifest chứa UID/hash/source groups/labeled words.
Không chép published scores full-data vào bảng few-shot. Test hiện có đã được
xem trong lịch sử; freeze mới không biến nó thành holdout độc lập.

Native SemEval boundary dùng `raw_text.split(" ")`; model words dùng whitespace
và raw offsets. Không clip gold sang số model words. First-AI projection được
khai báo; boundary giữa empty native slots có thể không khôi phục từ word labels.
Giữ sai số lượng tử hóa đó, không dùng gold sửa prediction.

## Cache/checkpoint phải tạo lại

Giữ nguyên data/artifacts cũ làm lịch sử. **Không dùng cache/checkpoint cũ cho
protocol mới.** Schema `contrast_2_raw_offsets` có 8 cột:

```text
ll_obs ent_obs ll_perf reverse_xent fdg_z log_rank rep bino_xent
```

Main chọn `ll_obs ent_obs ll_perf bino_xent fdg_z log_rank`. `bino_xent` là
CE(observer distribution, performer logits); reverse-CE có tên riêng. Per-word
Binoculars ratio là adapter, khác official document ratio-of-aggregates.
`rep` chưa dùng trong main; chỉ bật nếu train-fitted direction có metadata hợp lệ.

Tạo mới processed offsets -> fixed sample file -> feature cache + metadata ->
normalization/checkpoint -> calibration -> final freeze. Run được ký theo
source/input/config và kiểm tra checksums; đổi contract phải dùng run mới.

## Kiểm tra phần mềm

CPU integration dùng synthetic lexical markers, không tải pretrained model:

```bash
python scripts/smoke_framework.py --output_dir ../results_my_cpu_check --device cpu --seeds 13 21 42 --epochs 8
python -m pytest -q -p no:cacheprovider tests
```

Output smoke phải là thư mục mới. Artifacts bàn giao:
`../results_framework_readiness/integration_summary.json`, `execution.log`, `tables/`.
Không dùng điểm synthetic trong bảng chất lượng thật của paper.

Full GPU benchmark, official baseline reproduction, robustness/OOD, grouped
confidence intervals và novelty validation chưa thực nghiệm. Kế hoạch ở
`experiments/comparison_plan.json`; thiếu kết quả ghi PENDING/BLOCKED, không ghi 0.


