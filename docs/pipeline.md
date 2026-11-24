# Pipeline hiện thực: CA-ViSoBERT trên ViGoEmotions

Chốt ngày 14/11/2026, deadline 13/12/2026. Tổng hợp từ `assignment.pdf`, `Đề xuất 6.md`, `report.md` và code thật trong `D:\ASUS\ViGoEmotions` (đã đọc `model/ViSoBERT.ipynb` và thống kê `corpus/*.csv`).

---

## 0. Phương pháp (chốt lại sau khi đối chiếu report)

`Đề xuất 6` mô tả 3 đóng góp (count head, consistency loss, top-k decoding). `report.md` cho thấy count head + top-k **đã có tiền lệ** (LSEP CVPR'17, ML-Net 2019, Conditional Set Generation EMNLP'22). Vì vậy:

- **Phần kế thừa (không claim là mới):** ViSoBERT + Weighted BCE, count head, giải mã top-k.
- **Đóng góp để bảo vệ:** *per-sample cardinality-consistency loss* giữa hai nhánh, cộng với bằng chứng thực nghiệm trên lỗi dự đoán thiếu nhãn của ViGoEmotions.
- **Mô hình:** h = dropout(pooler_output của ViSoBERT). Có hai head: emotion `Linear(768,28)` cho P_j = σ(z_j), và count `Linear(768,5)` cho Q(k|x), k = 1..5.
- **Loss:** `L = WBCE + λ·CE(Q, c) + μ·(ΣP_j − Σ k·Q_k)²`, với c = số nhãn thật.
- **Giả thuyết kiểm chứng:** *"Dưới cùng split, cùng ngân sách huấn luyện, CA-ViSoBERT giảm tỉ lệ dự đoán thiếu nhãn và tăng Macro-F1 ở nhóm ≥3 nhãn so với ViSoBERT+WBCE (kể cả khi đã hiệu chỉnh ngưỡng), mà không làm giảm Macro-F1 ở nhãn đuôi."* Nếu kết quả âm, vẫn báo cáo trung thực (rubric cho điểm phần phân tích).

## 1. Sự thật về repo và dữ liệu (đã kiểm chứng)

| Mục | Kết quả |
|---|---|
| Baseline nằm ở đâu | Chỉ có **notebook Colab** (`model/ViSoBERT.ipynb`), không có script `.py`, không có `requirements`. Phải tự tách thành code module. |
| Dữ liệu | `corpus/{train,val,test}.csv` (cột `id,text,labels`; labels dạng `"[2, 8, 3]"`). Kích thước 16 531 / 2 066 / 2 067 = 20 664, khớp với `dataset_V1.xlsx`. Dùng CSV (đọc `encoding="utf-8-sig"`). |
| Cardinality (train) | 1 nhãn: 5 431 · 2: 7 706 · 3: 2 915 · 4: 438 · **5: 41**. Trung bình 1,91. Val/test: nhãn 5 chỉ có 7 và 12 mẫu. |
| Mất cân bằng nhãn | Từ 2 868 (amusement) xuống 635 (relief). |
| Trùng lặp | 3 văn bản trùng trong train, 1 văn bản trùng train↔test (sau khi chuẩn hóa). Mức rò rỉ không đáng kể, vẫn nên ghi trong báo cáo. |
| Độ dài | p95 = 186 ký tự, p99 = 355. |
| Nhãn lạ | 251 mẫu train có `neutral` đi kèm nhãn khác. Đây là đặc điểm của dataset, giữ nguyên và ghi chú. |
| Máy bạn | RTX 3050 **4 GB**; đã có torch 2.12, pandas, sklearn, openpyxl. **Chưa có** `transformers`, `pyvi`, `emoji`. |

Baseline thực tế (từ notebook), phải giữ nguyên để tái lập:
- `clean_text`: lowercase → `patterns.json` → bỏ ký tự lặp → bỏ emoji lặp → thay teencode → xử lý xuống dòng/dấu câu. **Giữ emoji.**
- `pyvi.tokenize` rồi mới đưa vào tokenizer `uitnlp/visobert` (use_fast=False). Thực hành này đáng nghi với ViSoBERT (SentencePiece) nhưng là baseline gốc, nên giữ cho tái lập; không đổi trong thí nghiệm chính.
- Encoder lấy `pooler_output` → Dropout 0.2 → `Linear(768,28)`. `hidden/attention dropout = 0.1`.
- `max_len=200`, batch 32, AdamW lr 5e-5, scheduler linear với warmup = 1 epoch, 12 epochs, clip grad 1.0.
- `BCEWithLogitsLoss(pos_weight=(N−n_j)/n_j)`, ngưỡng 0.5, chọn checkpoint theo **val Macro-F1**.
- ⚠️ Notebook **không đặt seed** và lưu cả object bằng `torch.save(model)`. Con số 61,50% của paper chỉ là tham chiếu, không phải đích phải đạt. Mình đo lại baseline với ≥3 seed.

## 2. Cấu trúc code đề xuất

```
cardvigo/
  README.md              # hướng dẫn lấy data (gated), env, lệnh chạy; ghi rõ phần reuse từ ViGoEmotions
  requirements.txt
  configs/               # base.yaml + 1 file/biến thể (m0 … m4)
  data/                  # KHÔNG commit dữ liệu (license cấm phân phối lại)
  src/
    preprocess.py        # clean_text, pyvi (copy từ notebook, ghi rõ nguồn); cache token ids
    dataset.py           # Dataset + collate dynamic padding; trả y (28) và c = sum(y)
    model.py             # ViSoBERT + emo head + count head (count_head bật/tắt bằng config)
    losses.py            # WBCE, CE count, consistency, direct-count constraint
    decode.py            # D0..D5 (thuần numpy trên probs, chạy sau huấn luyện)
    train.py             # vòng lặp, seed, AMP, lưu state_dict + val/test probs mỗi run
    evaluate.py          # mọi metric + phân nhóm
    twostage.py          # M4: đóng băng encoder, huấn luyện count head
    sweep.py             # chạy lưới / nhiều seed, gom kết quả → CSV
  notebooks/analysis.ipynb  # vẽ bảng/hình cho báo cáo
  results/               # runs/<variant>/<seed>/{config.json, val_probs.npy, test_probs.npy, metrics.json}
```

Nguyên tắc: `train.py` **lưu xác suất val/test** (P và Q). Mọi decoder và metric tính sau đó từ `.npy`, nên ablation về decoder gần như không tốn GPU.

## 3. Các bước thực hiện

### Bước A: Tái lập baseline (14–18/11)
1. `pip install transformers pyvi emoji pyyaml`. Xác nhận đăng nhập HF nếu cần tải `uitnlp/visobert`.
2. Viết `preprocess/dataset/model/train/evaluate` theo đúng cấu hình ở mục 1, thêm seed, AMP fp16, `state_dict`.
3. **Kiểm tra tương đương:** chạy M0 với seed 42 và so Macro-F1 test với 61,50% của paper (kỳ vọng sai lệch nhỏ). Nếu lệch nhiều, rà lại tiền xử lý/pyvi trước khi làm tiếp.
4. **Đo trước khi thiết kế loss** (rất quan trọng): trên M0 đo (a) trung bình ΣP_j so với trung bình c, (b) tỉ lệ thiếu/thừa nhãn theo nhóm c. `pos_weight` lớn làm P bị thổi cao, ảnh hưởng thang của consistency loss, và cần xác nhận hiện tượng thiếu nhãn của paper có tái hiện được.
5. Đo thời gian 1 epoch trên 3050 và Colab T4, sau đó chốt số seed/epoch. Trên 4 GB: fp16, batch 16 × gradient accumulation 2 (tương đương batch 32), dynamic padding, `max_len=200` (kết quả giống baseline nhưng nhanh hơn `padding='max_length'`).

### Bước B: Hiện thực phương pháp (19–25/11)
```python
# losses.py (rút gọn)
def total_loss(z, q_logits, y, pos_weight, lam, mu):
    c = y.sum(1)                                   # 1..5
    l_wbce = F.binary_cross_entropy_with_logits(z, y, pos_weight=pos_weight)
    l_cnt  = F.cross_entropy(q_logits, (c - 1).long())
    P, Q   = torch.sigmoid(z), q_logits.softmax(-1)
    k      = torch.arange(1, Q.size(1) + 1, device=Q.device)
    l_cons = ((P.sum(1) - (Q * k).sum(1)) ** 2).mean()
    return l_wbce + lam * l_cnt + mu * l_cons
```
Giải mã (`decode.py`, tính trên P và Q đã lưu):

| Mã | Quy tắc |
|---|---|
| D0 | P ≥ 0,5 (baseline gốc) |
| D1 | một ngưỡng chung, chọn trên **val** |
| D2 | ngưỡng riêng từng nhãn, chọn trên **val** (= "Baseline 2" của Đề xuất 6) |
| D3 | top-k̂ với k̂ = argmax Q |
| D4 | top-round(E_Q[k]) |
| D5 (tùy chọn) | top-k̂ nhưng loại nhãn có P < τ_min (giảm false positive khi đoán sai k) |

Luôn đảm bảo ít nhất 1 nhãn (dataset không có mẫu 0 nhãn).

Chọn siêu tham số **chỉ trên val**, tìm theo từng tọa độ để tiết kiệm: tìm λ ∈ {0,1; 0,5; 1} với μ=0, rồi μ ∈ {0,01; 0,1; 1} với λ tốt nhất. Cộng 6 run tuning với seed 42, sau đó cố định.

### Bước C: Ma trận thí nghiệm (26/11–03/12)

| Mã | Mô hình | Huấn luyện | Decoder đánh giá | Trả lời câu hỏi |
|---|---|---|---|---|
| M0 | ViSoBERT | WBCE | D0, D1, D2 | Baseline và baseline có hiệu chỉnh ngưỡng |
| M1 | + count head | WBCE + λ·CE | D2, D3, D4 | RQ1: count head + top-k có hơn ngưỡng đã hiệu chỉnh không? |
| **M2** | + consistency (**đề xuất**) | WBCE + λ·CE + μ·cons | D2, D3, D4, D5 | RQ2: consistency có đóng góp thêm không? |
| M3 | không count head | WBCE + μ·(ΣP − c)² | D1, D2 | RQ3: lợi ích đến từ count head từng mẫu hay chỉ từ regularizer kỳ vọng? |
| M4 | ML-Net-style (hai bước) | lấy encoder M0, đóng băng, chỉ học count head bằng CE | D3 | RQ4: huấn luyện đồng thời có hơn hai bước không? Gọi là "biến thể thích ứng lấy cảm hứng từ ML-Net", không phải tái lập nguyên bản. |

Cùng init, split, tiền xử lý, epoch, lr, batch giữa các biến thể (M4 tốn thêm ngân sách đã ghi nhận rõ). Mỗi cấu hình chạy **3 seed {13, 42, 2026}**, báo cáo mean ± std. Nếu thiếu GPU, giữ 3 seed cho M0/M1/M2, còn M3/M4 có thể ít seed hơn và nói rõ.

Thí nghiệm tổng quát hóa (**định nghĩa nhóm ngay bây giờ, trước khi xem test**):
- **Theo cardinality:** c = 1, 2, 3, ≥4 (nhóm 4 và 5 gộp, vì nhãn 5 chỉ có 12 mẫu test). Đo Macro-F1, Recall, tỉ lệ thiếu/thừa nhãn, Cardinality MAE.
- **Theo tần suất nhãn:** chia 28 nhãn thành head/medium/tail theo tần suất train (chia tam phân vị) và đo F1 trung bình mỗi nhóm.
- **Low-resource:** 25/50/75/100% train (lấy mẫu phân tầng theo cardinality, cố định theo seed), giữ nguyên val/test. Chạy cho M0 và M2.
- **Phân tích lỗi:** ma trận nhầm lẫn của count head, ví dụ thành công và thất bại thực tế.

### Bước D: Metric (cố định trước khi chạy)
- **Chính:** Macro-F1. **Phụ:** Micro-F1, Weighted-F1, Precision/Recall (macro), Hamming loss, Exact Match.
- **Cardinality:** MAE, Accuracy, tỉ lệ thiếu nhãn (ĉ < c), tỉ lệ thừa nhãn (ĉ > c).
- **Hiệu năng:** số tham số, latency, bộ nhớ trên phần cứng đã ghi rõ (cần vì rubric yêu cầu khi có claim về hiệu quả; ở đây count head chỉ thêm ~4k tham số, chỉ cần báo cáo ngắn).
- Dùng **một** hàm metric cho mọi mô hình. Nêu rõ giới hạn: nhãn nhiều thì ít mẫu nên nhóm c≥4 có phương sai cao.
- Chọn λ, μ, ngưỡng, checkpoint và decoder **chỉ bằng val**; test chạy một lần cho cấu hình cuối.

## 4. Rủi ro đã thấy trong dữ liệu (xử lý có chủ đích)

1. **Count head có thể sụp về lớp 2–3** vì lớp 4 chỉ 2,6% và lớp 5 chỉ 0,25%. Báo cáo ma trận nhầm lẫn. Phương án dự phòng (chỉ dùng nếu xảy ra, ghi rõ trong báo cáo): trọng số lớp/label smoothing cho CE count, hoặc head thứ tự (ordinal). Không đổi thiết kế sau khi xem test.
2. **Top-k luôn xuất đúng k nhãn:** nếu k̂ sai thì tăng FP; đó là lý do có D5 và theo dõi Precision.
3. **Thang của consistency loss:** `pos_weight` làm ΣP bị thổi cao, nên cần đo ở Bước A.4, và μ phải chọn trên val, không chọn tùy ý.
4. **Phương sai lớn do dữ liệu nhỏ và nhóm hiếm:** bắt buộc đa seed; ưu tiên diễn giải theo hướng và độ lớn, tránh khẳng định nhờ chênh lệch nhỏ hơn std.
5. **License ViGoEmotions:** gated, chỉ dùng phi thương mại và **không phân phối lại**. Nộp code mà không kèm CSV; README hướng dẫn tải qua HF và chấp nhận điều khoản.
6. **Tính mới:** không viết "đầu tiên trên thế giới". Báo cáo cần bảng so sánh với ML-Net và các paper liên quan trong `report.md`.

## 5. Lịch làm việc

| Giai đoạn | Việc chính |
|---|---|
| 14–18/11 | Cài môi trường, tách notebook thành module, tái lập M0, đo ΣP và tỉ lệ thiếu nhãn, đo thời gian |
| 19–25/11 | Hiện thực M1/M2/M3/M4 và decoder, unit test (shape, loss, decoder ≥1 nhãn); tuning λ, μ trên val |
| 26/11–03/12 | Chạy đa seed, low-resource, phân tích theo nhóm; chạy test cuối cho cấu hình đã khóa |
| 04–09/12 | Viết báo cáo LNCS (Overleaf), hình kiến trúc, bảng, phân tích lỗi, mục Limitations |
| 10–12/12 | Dọn code, README, `requirements.txt`, checkpoint, kiểm tra chạy lại từ đầu |
| 13/12 | Nộp PDF và codebase |

## 6. Điểm cần bạn quyết định trước khi code

1. **Chạy ở đâu:** 3050 4 GB đủ cho debug, nhưng nhiều seed/sweep nên dùng Colab T4 hoặc nhờ giảng viên hỗ trợ tính toán (assignment có nhắc).
2. **Có thử bỏ `pyvi`** như thí nghiệm phụ không (nếu còn ngân sách). Không bắt buộc.
3. **Có thêm backbone PhoBERT** làm baseline phụ không (Đề xuất 6 coi là tùy chọn). Gợi ý: bỏ qua cho đến khi các biến thể chính xong.
