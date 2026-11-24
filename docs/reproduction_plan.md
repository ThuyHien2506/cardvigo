# Kế hoạch tái lập và đối chiếu thí nghiệm

Tài liệu này chuyển các yêu cầu BTL CO3133 thành checklist cho thí nghiệm
ViGoEmotions / ViSoBERT, đồng thời ghi lại khác biệt kết quả giữa các máy.
Chỉ cập nhật bảng từ run đã lưu, không ghi số theo trí nhớ.

## 1. Yêu cầu BTL áp dụng cho đề tài

Nguồn: tài liệu CO3133 Project Assignment được cung cấp trong cuộc trò chuyện.

- [ ] Nêu rõ bài toán, ứng dụng, câu hỏi nghiên cứu và giả thuyết có thể kiểm
      chứng về một đóng góp liên quan đến mô hình học sâu.
- [ ] Mô tả nguồn dữ liệu, điều kiện sử dụng, kích thước các split, nhãn, mất
      cân bằng, nhãn nhiễu/trùng lặp và kiểm tra rò rỉ dữ liệu. Không commit
      hoặc phân phối lại bộ dữ liệu gated.
- [ ] Ghi rõ tiền xử lý, tokenizer, pretrained checkpoint, kiến trúc, loss,
      optimizer, scheduler, batch size, số epoch, quy tắc chọn checkpoint,
      seed, phiên bản phần mềm và phần cứng.
- [ ] Tách đúng vai trò train/validation/test. Chọn siêu tham số, ngưỡng,
      decoder và checkpoint bằng validation; chỉ dùng test để đánh giá cuối.
- [ ] Chọn metric chính phù hợp với giả thuyết, thêm metric phụ và phân tích
      lỗi. Nếu tuyên bố hiệu quả tính toán, phải ghi phần cứng và cách đo.
- [ ] So sánh phương pháp đề xuất với baseline phù hợp trong ngân sách công
      bằng. Làm ablation, đánh giá nhóm dữ liệu liên quan và chạy nhiều seed
      khi khả thi.
- [ ] Lưu cấu hình và kết quả có thể truy vết; README cần có hướng dẫn dữ
      liệu, môi trường và cách chạy lại.
- [ ] Nộp báo cáo tiếng Anh theo định dạng Springer LNCS và codebase do nhóm
      tự triển khai. Ghi nguồn code được sử dụng lại, mô tả phần sửa đổi, báo
      cáo cả kết quả âm và giới hạn.

BTL **không yêu cầu** phải khớp chính xác điểm số của paper hoặc chạy cùng GPU.
Yêu cầu là protocol có thể bảo vệ được và các khác biệt so với nguồn tham chiếu
được trình bày minh bạch.

## 2. Baseline gốc thực sự ghi những gì?

Nguồn: [repo ViGoEmotions](https://github.com/ricardo-tran/ViGoEmotions),
notebook
[`model/ViSoBERT.ipynb`](https://github.com/ricardo-tran/ViGoEmotions/blob/main/model/ViSoBERT.ipynb)
và [paper EACL 2026](https://aclanthology.org/2026.eacl-long.129/).

Notebook ViSoBERT trong repo là notebook Google Colab. Cấu hình trong code:

- `uitnlp/visobert`, `AutoTokenizer(..., use_fast=False)`.
- Dùng pooled representation, dropout 0.2 và linear head 28 nhãn.
- Tokenize với `padding='max_length'`, `max_length=200`.
- Train DataLoader batch size 32, `num_workers=2`.
- 12 epoch, AdamW `5e-5`, linear scheduler warmup 1 epoch, gradient clipping
  1.0 và `BCEWithLogitsLoss(pos_weight=...)`.
- Không đặt random seed.

Paper báo cáo Macro-F1 ViSoBERT 61.50%. Metadata của notebook ViSoBERT công bố
ghi `accelerator: GPU` và `colab.gpuType: T4`. Đây là cấu hình Colab lưu trong
notebook. Chưa có log thiết bị xác nhận GPU của lượt chạy tạo ra điểm trong paper.
T4 là lựa chọn gần nhất với cấu hình công bố khi chạy đối chứng.
[Metadata notebook gốc](https://raw.githubusercontent.com/ricardo-tran/ViGoEmotions/main/model/ViSoBERT.ipynb#L4512-L4517).

## 3. Khác biệt protocol cần đối chiếu

| Hạng mục | Notebook gốc | Code hiện tại | Vì sao cần quan tâm |
|---|---|---|---|
| Random seed | Không đặt | Seed 42 | Khởi tạo classifier/pooler và thứ tự dữ liệu có thể khác, làm thay đổi fine-tuning. |
| Padding | Padding cố định đến 200 | Dynamic padding theo batch | Với attention mask đúng, nội dung tương đương về ý nghĩa; kernel và số học vẫn có thể khác. |
| Batch | Batch 32 trong một lượt forward/backward | Micro-batch 16, accumulation 2 | Effective batch danh nghĩa bằng nhau nhưng dropout mask và thứ tự cộng số không giống hệt. |
| DataLoader workers | 2 | 0 | Chủ yếu ảnh hưởng tốc độ; có thể ảnh hưởng randomness nếu xử lý/seed nằm trong worker. |
| Precision | Notebook không thể hiện AMP trong training loop | CUDA fp16 AMP | GradScaler có thể bỏ qua optimizer update khi gradient overflow; scheduler phải được xử lý tương ứng. |
| Tokenizer | Hugging Face slow tokenizer | SentencePiece trực tiếp | Nên kiểm tra token IDs giữa hai cách với đúng phiên bản Transformers và model revision. |
| Chọn checkpoint | Theo vòng validation/test riêng của notebook | Lưu checkpoint tốt nhất theo decoder đã cấu hình | Cần dùng cùng metric và decoder chọn checkpoint trước khi so sánh. |

Đây là các nguồn sai khác có thể kiểm tra. Không nên quy toàn bộ khác biệt cho
GPU khi chưa khóa seed, code, dữ liệu và protocol.

## 4. Bảng kết quả hiện tại (đang chờ đối chứng)

Các số Colab lấy từ log được gửi trong chat; số local lấy từ `run.json` và
`eval.json` hiện có. Đây chưa phải cặp run được kiểm soát đầy đủ.

| Run/nguồn | Test Macro-F1 D0 (ngưỡng 0.5) | Ghi chú |
|---|---:|---|
| Máy người bạn – M0 | 0.6125 | Kết quả đã ghi trong `docs/results.md`; người dùng xác nhận đây là máy bạn. |
| Máy bạn – M0 | 0.6082 | `results/m0/seed42/eval.json`; `run.json` ghi validation tốt nhất ở epoch 9. |
| Máy bạn – M2 improved | 0.6187 | `results/m2_improved/seed42/eval.json`; checkpoint được chọn bằng D5 rồi cũng đánh giá D0. |
| Colab – M0 | 0.6173 | Log cung cấp ghi validation tốt nhất 0.6268 ở epoch 11. |
| Colab – M2 improved | 0.6127 | Log cung cấp ghi validation tốt nhất 0.6110 ở epoch 9. |

Theo các số hiện tại, M2 improved trên máy bạn hơn M0 của bạn `0.0105`;
trong log Colab, M2 improved thấp hơn M0 `0.0046`. Tuy nhiên, M2 improved
được chọn checkpoint theo D5 (`select_decoder: d5`), còn M0 được chọn theo
D0. Vì vậy, đây chưa phải phép so sánh checkpoint cân bằng nếu tuyên bố chính
là D0. Cần xác minh thêm commit/config/split chính xác mà Colab đã chạy.

Log M2 improved trên Colab còn có cảnh báo PyTorch tại
`src/train.py:186`: `lr_scheduler.step()` chạy trước `optimizer.step()`. Với
AMP, cảnh báo này có thể xuất hiện nếu GradScaler bỏ qua optimizer update vì
gradient không hữu hạn nhưng scheduler vẫn tăng bước. Đây là vấn đề cụ thể cần
kiểm tra, chưa phải bằng chứng rằng nó là nguyên nhân duy nhất khiến điểm số
khác nhau. Nên lưu GradScaler scale và số optimizer update thực sự thành công.

## 5. Kế hoạch đối chiếu có kiểm soát

### A. Khóa danh tính của mỗi thí nghiệm

- [ ] Chọn một revision code và lưu Git commit SHA trong thông tin từng run.
- [ ] Trên Colab, trước khi chạy, lưu `git status --short`,
      `git rev-parse HEAD` và SHA-256 của YAML config cùng script train.
- [ ] Ghi SHA-256 của từng file split ở local và Colab để đảm bảo đúng cùng dữ
      liệu. Không đưa dataset lên repository công khai.
- [ ] Ghi phiên bản Python, PyTorch, CUDA, Transformers, SentencePiece,
      scikit-learn, PyVi, tên GPU và dung lượng bộ nhớ GPU thực tế.
- [ ] Xác nhận cùng model revision và tokenizer assets pretrained.
- [ ] In và lưu toàn bộ config hiệu lực: micro-batch, accumulation, AMP, loss
      weights, decoder, seed. Không dựa vào giá trị nhớ từ notebook.

### B. Làm công bằng quy tắc chọn checkpoint

- [ ] Nếu phép so sánh chính theo protocol paper/ngưỡng 0.5, chọn D0 Macro-F1
      làm metric chính.
- [ ] Chọn checkpoint cho cả M0 và M2 bằng **validation D0 Macro-F1** trong
      phép so sánh này. Không chọn M2 theo D5 rồi chỉ so điểm D0 với M0 vốn
      được chọn theo D0.
- [ ] Nếu D5 là đóng góp riêng, chọn checkpoint theo validation D5 và báo cáo
      riêng phép so sánh D5. Không dùng test để chọn.

### C. Chẩn đoán rồi chạy cặp đối chứng

- [ ] Trước tiên xử lý hoặc giải thích rõ cảnh báo AMP/scheduler. Chỉ tăng
      scheduler khi optimizer update thành công; log các update bị bỏ qua và
      thay đổi GradScaler scale.
- [ ] Chạy smoke test ngắn ở cả hai môi trường, so sánh số mẫu, số batch, labels
      và token IDs của batch đầu, initial loss, optimizer steps và validation
      predictions.
- [ ] Để chẩn đoán local/Colab trực tiếp, dùng cùng code, quy tắc chọn
      checkpoint, seed, split hashes, config, tokenizer và precision. Lưu
      validation/test probability arrays và config của từng run.
- [ ] Nếu đủ compute, chạy lại M0 và M2 với seed 13, 42, 2026. Báo cáo mean và
      standard deviation; không kết luận phương pháp tốt hơn từ một seed hoặc
      chỉ vì khớp một điểm paper.
- [ ] Không thay preprocessing, threshold hoặc decoder sau khi xem test. Các
      test result đã dùng để khám phá phải được đánh dấu exploratory, không
      chọn làm kết quả cuối.

### D. Báo cáo bằng chứng đúng mức

- [ ] Bảng chính: M0 và M2 dùng cùng decoder chính và quy tắc chọn checkpoint;
      có seed và `mean ± std` nếu đã chạy đủ.
- [ ] Bảng phụ: D1/D2/D3/D4/D5; ghi rõ tham số chọn bằng validation rồi mới
      đánh giá test.
- [ ] Phân tích cardinality và nhóm head/medium/tail, gồm trade-off precision,
      recall và ví dụ lỗi tiêu biểu.
- [ ] Nêu rõ khác biệt với notebook gốc (seed, batching, padding, AMP,
      tokenizer, phần mềm/phần cứng) và lý do thay đổi.
- [ ] Không ghi đè hay đổi tên run cũ khi protocol thay đổi. Mỗi run mới cần
      tên riêng và `run.json` riêng.

## 6. Định dạng notebook nộp

Đuôi file Jupyter chuẩn là **`.ipynb`**. Mỗi model có notebook riêng; M0 là
notebook đầu tiên. Notebook M0 chạy độc lập, không clone Git. Có thể lưu output
thật của các cell để người đọc xem lại log mà không cần khởi chạy training
ngay.

Notebook ghi cấu hình, phiên bản phần mềm/GPU, nguồn và hash dữ liệu. Dataset
không được đính kèm hoặc đẩy lên Git. Khi chạy xong trên Colab, lưu bản notebook
có output rồi mới tải lên repository.

## 7. Việc nên làm tiếp theo

1. Giữ riêng M0 `0.6125` (máy người bạn) và `0.6082` (máy bạn); không coi
   chúng là cùng một artifact.
2. Xác minh Colab chạy đúng `m2_improved.yaml`, đúng commit và đúng split. Initial
   loss gần nhau là dấu hiệu gợi ý, nhưng chưa chứng minh toàn bộ cấu hình giống.
3. Kiểm tra/fix scheduler với GradScaler trước khi chạy đối chứng mới.
4. Chạy lại phép so sánh chính với checkpoint M0/M2 đều chọn theo D0 trên val.
5. Nếu khả thi, lặp nhiều seed; chỉ cập nhật báo cáo từ các artifact có protocol
   đã xác minh.
