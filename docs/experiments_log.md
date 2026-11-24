# Sổ Nhật Ký Thực Nghiệm (Experiment Log) - CardViGo

File này theo dõi toàn bộ các lượt chạy thực nghiệm theo chuẩn khoa học phục vụ BTL (CO3133), đảm bảo mọi thay đổi về Loss, Kiến trúc và Decoder đều được ghi nhận có hệ thống và đối chứng rõ ràng.

---

## 1. Bảng Tổng Hợp Kết Quả (Leaderboard)

| Run ID | Mô hình | Cấu hình chính (Loss / Head / Decoder) | Seed | Macro-F1 | Macro-P | Macro-R | Card MAE | Under-pred | Over-pred | Trạng thái / Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **M0_baseline** | M0 | ViSoBERT + WBCE (pos_weight), D0 (0.5) | 42 | **0.6125** | 0.585 | 0.646 | 0.699 | 19.9% | 34.7% | Tái hiện chuẩn paper EACL 2026 (0.6150) |
| **M0_D2** | M0 | D2 (Ngưỡng riêng từng nhãn trên Val) | 42 | 0.6131 | 0.598 | 0.639 | 0.687 | 20.2% | 34.1% | Ngưỡng riêng không tăng đáng kể F1 |
| **M0_ASL** | M0 | Asymmetric Loss (thay WBCE), D0 | 42 | 0.6118 | 0.571 | 0.663 | 0.741 | 18.1% | 38.8% | Thổi phồng xác suất, over-predict tăng |
| **M1_lam0.1** | M1 | WBCE + 0.1*CE_count, D0 | 42 | 0.6128 | 0.583 | 0.649 | 0.714 | 19.5% | 35.6% | λ=0.1 khôi phục nhánh cảm xúc |
| **M1_lam0.1_D3**| M1 | WBCE + 0.1*CE_count, D3 (Top-k) | 42 | 0.6018 | 0.622 | 0.586 | **0.497** | 24.7% | 20.4% | Giảm mạnh sai số đếm nhưng giảm F1 do under-pred c>=3 |
| **M2_mu0.1** | M2 | + Consistency Loss (λ=0.1, μ=0.1), D0 | 42 | **0.6140** | 0.591 | 0.643 | 0.692 | 20.1% | 34.4% | D0 giữ F1 ổn định |
| **M2_mu0.1_D3** | M2 | + Consistency Loss (λ=0.1, μ=0.1), D3 | 42 | 0.5988 | 0.602 | 0.599 | 0.517 | 21.5% | 24.6% | Giảm under-pred ở c=3 (71% -> 62%) |
| **M2_improved** | M2 cải tiến | Class-weighted CE + Ordinal + Smoothing, D0 | 42 | **0.6187** | 0.609 | 0.633 | 0.660 | 22.8% | 30.2% | **Vượt baseline (+0.62%)**, giảm over-pred, k=4/5 phục hồi |
| **M2_improved_D5** | M2 cải tiến | D5 (Soft Top-k, tau=0.4 trên val) | 42 | 0.6052 | 0.631 | 0.586 | 0.518 | 27.2% | 18.9% | Exact match cao nhất (30.4%), Over-pred thấp nhất (18.9%) |
| **M3_direct** | M3 | WBCE + μ*(ΣP - c)^2 (Không Count Head, μ=0.1) | 42 | 0.6113 | **0.626** | 0.603 | 0.637 | 27.9% | 24.8% | **Negative Control:** F1 tụt thua cả M0 (0.6113 < 0.6125) -> Bóp nghẹt Recall (60.3%), chứng minh Count Head là bắt buộc! |
| *M2_gate* | M2 cải tiến | Gating/FiLM Layer (Q điều biến h qua MLP) | 42 | *chờ chạy* | - | - | - | - | - | **Cải tiến kiến trúc:** Tương tác 2 chiều Count -> Emotion |
| *M2_mu0.01* | M2 | Tuning μ=0.01 trên Val | 42 | *chờ chạy* | - | - | - | - | - | Thử nghiệm đối chứng siêu tham số μ |

---

## 2. Nhật Ký Tiến Trình Nghiên Cứu Tuần Tự

### [Giai đoạn 0] Hoàn thành Tái Hiện Baseline & Khảo Sát
- **M0:** ViSoBERT + SPTokenizer + WBCE đạt 0.6125 F1 trên test set (seed 42).
- **Phát hiện:** Count Head bị nghẽn (Accuracy ~55%), overfit mạnh trên train (loss -> 0.01) do mẫu c=4,5 quá hiếm.

### [Giai đoạn 1] Cải tiến Hàm Loss (Loss-level Contributions)
- [x] **M2_improved (Hoàn thành):**
  - Đã tích hợp `count_weight` (1/sqrt(freq)), `count_smoothing=0.05`, `ord_weight=0.1`.
  - Kết quả: Macro-F1 D0 đạt **0.6187** (vượt baseline M0 0.6125 và ViSoBERT paper 0.6150).
  - Phân phối k=4,5 được cải thiện rõ rệt: đoán được 32 lần k=4, 2 lần k=5 (thay vì 8 và 0).
- [x] **M3 (Negative Control - Hoàn thành):**
  - Ép trực tiếp tổng xác suất về $c$ thực tế: $\mu (\sum P_j - c)^2$ với $\mu=0.1$.
  - Kết quả: Macro-F1 D0 rớt xuống **0.6113** (thua cả baseline M0 0.6125). Tỷ lệ under-prediction tăng vọt lên 27.9% (ở $c \ge 4$ lên 80.3%).
  - Ý nghĩa: Chứng minh bằng chứng thép rằng việc ép cứng trực tiếp làm bóp nghẹt Recall, khẳng định nhánh Count Head là bắt buộc!
- [ ] **M2 với $\mu = 0.01$:** Hoàn thành lưới tìm kiếm siêu tham số $\mu \in \{0.01, 0.1, 1.0\}$.

### [Giai đoạn 2] Cải tiến Kiến Trúc (Architecture-level Contributions)
- [ ] **Gating / FiLM Module (`use_gating=True`):** Vector $Q$ của Count Head điều biến vector đặc trưng $h$ của Emotion Head trước khi đưa vào Linear(768, 28) (`configs/m2_gate.yaml`).

### [Giai đoạn 3] Cải tiến Bộ Giải Mã (Decoder-level Contributions)
- [x] Tối ưu hóa **Soft Top-$k$ (D5)** với ngưỡng sàn tự thích ứng trên Validation: Đạt Exact Match 30.43% và tỷ lệ Over-pred thấp nhất (18.92%).

### [Giai đoạn 4] Đa Seed & Phân Tích Tổng Quát Hóa
- [ ] Chạy 3 Seed `{13, 42, 2026}` cho M0 và mô hình tốt nhất để báo cáo `mean ± std`.
- [ ] Xuất bảng phân rã Cardinality ($c=1, 2, 3, \ge 4$) và Tần suất nhãn (Head, Medium, Tail).
