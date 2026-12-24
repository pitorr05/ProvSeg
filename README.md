# ProvSeg: structured text provenance with evidence deletion stability

Định vị Human/AI theo từng từ trong văn bản đồng tác giả người–máy, dự đoán ranh giới, và cho phép trả lời Unknown theo một ngưỡng đã hiệu chỉnh.

**Trạng thái:**
- Đã chạy: test hồi quy và smoke CPU cho mọi luồng.
- Chưa có: kết quả GPU trên dữ liệu thật.
- Novelty và việc vượt baseline chưa được chứng minh.

## Một lệnh: paper gốc mặc định, cờ `--use_*` bật phần của mình

```bash
python run.py                    # S0: SeqXGPT gốc (EMNLP'23) trên SemEval-2024 Task 8C
python run.py --use_contrast     # S1: + đặc trưng observer/performer
python run.py --use_contrast --use_context --use_boundary --use_dropout --use_stability   # S4
python run.py --use_all          # ProvSeg đầy đủ (+ Unknown đã hiệu chỉnh)
python run.py --baseline markov  # Markov calibration (ICLR'26), đối thủ gần nhất
python run.py --smoke --use_all  # 8 tài liệu, 1 epoch: kiểm tra luồng chạy
```

Kaggle T4 x2, các bước và thời gian ước lượng: xem **[docs/KAGGLE.md](docs/KAGGLE.md)**.

| Cờ | Bậc | Thành phần | File |
|---|---|---|---|
| (không) | S0 | SeqXGPT gốc: 4 kênh log-prob, CNN + Transformer, BMES + Viterbi | `baselines/seqxgpt/official/` |
| `--use_contrast` | S1 | Likelihood, entropy, Fast-DetectGPT z, rank, Binoculars CE (cặp Qwen2.5-0.5B) | `provseg/features/token_features.py` |
| `--use_context` | S2 | Ngữ cảnh DeBERTa-v3 theo từ | `provseg/models/seqx.py` |
| `--use_boundary` | S2b | Nhánh dự đoán ranh giới | `provseg/models/seqx.py` |
| `--use_dropout` | S3 | Bỏ ngẫu nhiên cả một nhóm bằng chứng khi train | `provseg/models/coalitions.py` |
| `--use_stability` | S4 | Giải mã ổn định khi xoá từng nhóm bằng chứng: bao điểm thận trọng, đồng thuận nhãn | `provseg/models/coalitions.py` |
| `--use_abstention` | S5 | Human/AI/Unknown, ngưỡng Learn-then-Test trên tập cal | `provseg/conformal/selective.py` |

**Giả thuyết:** một dự đoán tự tin nhưng đổi nhãn khi bỏ một nhóm bằng chứng thì có rủi ro cao hơn dự đoán ổn định.
- Phải so với: SeqXGPT, Markov (ICLR'26), WCP, và từng ablation.
- Phải so ở cùng coverage và cùng chi phí tính toán.
- Phải chạy 3 seed (13, 21, 42).

## Cấu trúc code

```text
run.py                      lệnh duy nhất: data -> features -> train -> evaluate -> results/summary.csv
provseg/data/               loader SemEval (giữ offset gốc), schema, torch dataset
provseg/features/           llm_logprob.py (S0, 4 LM) · token_features.py (S1+, cặp Qwen)
provseg/models/             seqx.py (SeqXGPT tổng quát hoá) · coalitions.py (đóng góp chính)
provseg/training/engine.py  một trainer cho mọi bậc
provseg/conformal/          bộ hiệu chỉnh Unknown
provseg/eval/               metric, scorer MAE ranh giới gốc của SemEval
baselines/                  code chính thức SeqXGPT, Fast-DetectGPT, Binoculars
scripts/baseline_*.py       Markov (ICLR'26), WCP (2026)
experiments/                protocol đã đóng băng (N=512, smoke)
```

**Luồng cũ vẫn giữ để có tính tái lập:**
- `provseg/cli.py`, `provseg/workflow.py`, `configs/`, `scripts/{train,evaluate,calibrate,...}.py`;
- protocol khoá chặt bằng hash, có test;
- các bước freeze và final test.

`run.py` là đường chính để nghiên cứu.

## Dữ liệu

SemEval-2024 Task 8 subtask C, mirror `d0rj/SemEval2024-task8`. `run.py` tự tải về.

| | Train | Dev | Cal | Test |
|---|---:|---:|---:|---:|
| Toàn bộ (mặc định) | 3.649 | 414 | 91 | 11.123 |
| `--ntrain 512` | 512 | 414 | 91 | 11.123 |

**Ghi chú về dữ liệu:**
- **Chia dev/cal:** dev chính thức (505 tài liệu) được chia theo hash id thành 414 dev và 91 cal.
- **Protocol N=512:** đối chiếu sha256 với `experiments/protocol_semeval8c_n512.json`.
- **Metric chính:** MAE ranh giới gốc, đếm theo token tách bằng khoảng trắng.
- **Lịch sử test:** tập test đã từng được xem trong quá trình phát triển, nên không được gọi là holdout độc lập.

## Kiểm tra phần mềm

```bash
python -m pytest -q -p no:cacheprovider tests
python run.py --smoke && python run.py --smoke --use_all
```
