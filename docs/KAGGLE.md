# Chạy ProvSeg trên Kaggle (GPU T4 x2)

Mọi thứ đi qua **một lệnh**: `python run.py`.

- **Không cờ** → chạy **paper gốc SeqXGPT (EMNLP'23)** trên SemEval-2024 Task 8C.
- **Thêm `--use_...`** → bật từng phần của mình.
- **`--baseline ...`** → chạy phương pháp đối thủ.

| Lệnh | Bậc | Thêm gì so với bậc trước |
|---|---|---|
| `python run.py` | S0 | SeqXGPT gốc: 4 kênh log-prob của 4 LM nhỏ, CNN + Transformer, BMES + Viterbi |
| `--use_contrast` | S1 | Thay bằng đặc trưng thống kê observer/performer (cặp Qwen2.5-0.5B) |
| `--use_context` | S2 | Thêm ngữ cảnh DeBERTa-v3 |
| `--use_boundary` | S2b | Thêm nhánh dự đoán điểm chuyển Human→AI |
| `--use_dropout` | S3 | Khi train, bỏ ngẫu nhiên cả một nhóm bằng chứng |
| `--use_stability` | S4 | **Ý tưởng chính:** chỉ tin nhãn nếu vẫn giữ nguyên khi bỏ từng nhóm bằng chứng (cần `--use_context`) |
| `--use_abstention` | S5 | Thêm nhãn Unknown, ngưỡng hiệu chỉnh trên tập cal (Learn-then-Test) |
| `--use_all` | full | Bật tất cả = ProvSeg |
| `--baseline markov` | — | Markov calibration (ICLR'26), paper A* gần nhất cùng chủ đề |
| `--baseline markov_raw` | — | Cùng detector đó nhưng không có Markov (t=0) |
| `--baseline wcp` | — | Change-point WCP (2026) |

**Tham số chung:**
- `--seed 13|21|42`
- `--ntrain 0` (toàn bộ 3.649 tài liệu train chính thức) hoặc `--ntrain 512` (protocol few-shot đã đóng băng)
- `--epochs 20`
- `--gpu 0|1`: ghim run vào một card
- `--smoke`: 8 tài liệu mỗi split, 1 epoch

**Precision:** tự chọn. T4 không có bf16 thật nên chạy fp32; A100/H100 chạy bf16.

**Kết quả:**
- Từng run: `/kaggle/working/runs/<tên>/result.json`.
- Bảng tổng hợp: `/kaggle/working/results/summary.csv`, mỗi run một dòng.
- Metric chính thức của SemEval subtask C là `test_mae` (MAE ranh giới, càng thấp càng tốt).
- Chọn checkpoint chỉ dựa trên dev; test chỉ dùng để điền bảng.

## 0. Cài notebook (làm một lần)

1. **Settings → Accelerator: GPU T4 x2; Internet: On.** Bật Internet cần tài khoản đã xác minh số điện thoại.
2. **Add-ons → Secrets:** tạo `GH_TOKEN`, là GitHub token chỉ có quyền đọc repo `ProvSeg`. Không dán token vào notebook.
3. Cell đầu tiên:

```python
from kaggle_secrets import UserSecretsClient
import os
os.environ["GH_TOKEN"] = UserSecretsClient().get_secret("GH_TOKEN")
```

```bash
%%bash
cd /kaggle/working
[ -d ProvSeg ] || git clone -q https://$GH_TOKEN@github.com/pitorr05/ProvSeg.git
cd ProvSeg && git pull -q
pip install -q -r requirements.txt
nvidia-smi --query-gpu=name,memory.total --format=csv
```

Từ đây, mọi cell `%%bash` đều bắt đầu bằng `cd /kaggle/working/ProvSeg`.

## 1. Smoke: kiểm tra luồng chạy được (khoảng 10 phút)

```bash
python run.py --smoke                      # paper gốc SeqXGPT
python run.py --smoke --use_all            # ProvSeg đầy đủ
python run.py --smoke --baseline markov    # Markov ICLR'26
```

**Đạt khi** cả 3 lệnh in ra JSON kết quả, không có `Traceback`, NaN hay OOM. Số liệu smoke **vô nghĩa**: chỉ có 8 tài liệu và 1 epoch.

## 2. Trích đặc trưng LM (một lần, rồi lưu lại)

Đặc trưng được tính một lần cho toàn bộ 15.277 tài liệu (train/dev/cal/test). Mọi run và mọi seed sau đó dùng lại.

```bash
python run.py --stage data
python run.py --stage features             # 4 LM nhỏ cho S0 (SeqXGPT)
python run.py --stage features --use_contrast   # cặp Qwen; tự chia observer/performer ra 2 GPU
```

**Lưu lại để phiên sau không phải tính lại:**
1. Bấm **Save Version** (Save & Run All, hoặc Quick Save khi đã có output).
2. Ở phiên mới: **Add Input** → chọn output của notebook này.
3. Thêm `--feats_dir /kaggle/input/<tên-notebook>/feats` vào mọi lệnh.

## 3. Paper gốc: SeqXGPT (S0), 3 seed

Hai GPU chạy song song, mỗi card một seed:

```bash
python run.py --seed 13 --gpu 0 > s0_13.log 2>&1 &
python run.py --seed 21 --gpu 1 > s0_21.log 2>&1 &
wait
python run.py --seed 42 --gpu 0
```

Mốc tham chiếu: số đo cũ (15/11, phiên bản khác) cho S0 trên SemEval là MAE 28.5 và word-F1 87.3. Nếu lệch quá xa thì kiểm tra lại trước khi đi tiếp.

## 4. Thêm từng phần của mình (thang S1 → S5)

Mỗi dòng dưới đây chạy với 3 seed như bước 3:

```bash
python run.py --use_contrast
python run.py --use_contrast --use_context
python run.py --use_contrast --use_context --use_boundary
python run.py --use_contrast --use_context --use_boundary --use_dropout
python run.py --use_contrast --use_context --use_boundary --use_dropout --use_stability
python run.py --use_all
```

**Ablation** (bỏ một phần khỏi bản đầy đủ): chạy bản đầy đủ nhưng bỏ đúng một cờ. Ví dụ `--use_contrast --use_context --use_boundary --use_stability --use_abstention` là bản không có dropout.

## 5. Đối thủ: Markov (ICLR'26) và WCP

```bash
for s in 13 21 42; do python run.py --baseline markov --seed $s; python run.py --baseline markov_raw --seed $s; done
python run.py --baseline wcp
```

Các baseline này dùng cùng đặc trưng Qwen với mình, nên so sánh cùng ngân sách.

## 6. Protocol few-shot (N=512)

Chạy lại các lệnh ở bước 3–5 với thêm `--ntrain 512`.

## 7. Đọc kết quả

```python
import pandas as pd
df = pd.read_csv("/kaggle/working/results/summary.csv")
df[~df.smoke].groupby(["rung", "ntrain"])[["dev_mae", "test_mae", "test_f1", "coverage"]].agg(["mean", "std"])
```

**Quy tắc quyết định**, chỉ dựa trên dev, không chọn theo test:
- Một bậc chỉ được giữ khi `dev_mae` giảm ổn định qua 3 seed. Nếu không, ghi lại là kết quả âm, không giấu đi.

## Thời gian và giới hạn

Các con số thời gian dưới đây chưa đo, chỉ là ước lượng. Hãy xem `train_minutes` trong summary sau lần đầu.

- **Đặc trưng:** khoảng 1–2 giờ cho mỗi loại (fp32 trên T4).
- **S0:** vài phút mỗi seed.
- **Bậc có DeBERTa:** khoảng 1–3 giờ mỗi seed.
- **Giới hạn của Kaggle:**
  - mỗi phiên tối đa 12 giờ;
  - khoảng 30 giờ GPU mỗi tuần;
  - thư mục `/kaggle/working` tối đa 20 GB.
- **Kết quả không mất khi phiên hết:**
  - đặc trưng đã có thì không tính lại;
  - run đã xong thì được bỏ qua;
  - `summary.csv` được ghi thêm từng dòng.
- **`--lm_set paper`** (GPT-J-6B, LLaMA-7B như paper SeqXGPT) **không chạy được trên T4**. Mặc định dùng 4 LM nhỏ và ghi rõ điều này trong paper.
