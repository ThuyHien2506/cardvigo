# Báo cáo tóm tắt: Cardinality-Aware ViSoBERT

**Đề tài:** Nhận diện cảm xúc đa nhãn tiếng Việt trên ViGoEmotions, kế thừa baseline ViSoBERT và bổ sung nhánh dự đoán số nhãn cùng consistency loss.

## 1. Các paper đáng đối chiếu

| Paper | Phương pháp chính | Lĩnh vực/đề tài | Điểm giống và khác đề xuất |
|---|---|---|---|
| [Improving Pairwise Ranking for Multi-label Image Classification — CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/papers/Li_Improving_Pairwise_Ranking_CVPR_2017_paper.pdf) | CNN + LSEP; MLP dự đoán số nhãn bằng softmax và CE; chọn top-k. | Phân loại ảnh đa nhãn trên VOC2007, NUS-WIDE, MS-COCO. | Đã có count loss và top-k. Khác WBCE và không có consistency loss giữa hai kỳ vọng như đề xuất. |
| [ML-Net — JAMIA 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC7647240/) | ELMo + BiRNN + attention; nhánh xếp hạng nhãn bằng LSEP và nhánh dự đoán số nhãn; chọn top-n; huấn luyện hai bước. | Phân loại tài liệu y sinh và ghi chú lâm sàng. | Rất gần về khung encoder → nhánh nhãn + nhánh đếm → top-k. Đề xuất khác ở backbone, loss phân loại, huấn luyện đồng thời và consistency loss. |
| [DeepSetNet — ICCV 2017](https://openaccess.thecvf.com/content_iccv_2017/html/Rezatofighi_DeepSetNet_Predicting_Sets_ICCV_2017_paper.html) | Mô hình hóa phần tử của tập và phân phối cardinality; dùng mô hình Poisson–Gamma, dẫn tới negative binomial. | Gán nhãn ảnh, đếm đối tượng, phát hiện người đi bộ. | Cùng nguyên lý học “nhãn nào” và “bao nhiêu nhãn”; khác cách mô hình hóa số lượng và mục tiêu tối ưu. |
| [Multi-Label Learning From Single Positive Labels — CVPR 2021](https://arxiv.org/abs/2106.09708) | Expected Positive Regularization phạt sai lệch giữa tổng xác suất nhãn trung bình trong batch và số nhãn dương kỳ vọng; ROLE bổ sung ước lượng nhãn thiếu. | Phân loại ảnh khi mỗi ảnh chỉ được gán một nhãn dương. | Có tiền lệ phạt sai lệch số nhãn kỳ vọng. Họ ràng buộc cấp batch với giá trị chung; đề xuất ràng buộc từng mẫu với kỳ vọng từ count head. |
| [Conditional Set Generation Using Seq2seq Models — EMNLP 2022](https://aclanthology.org/2022.emnlp-main.324/) | Sinh số phần tử trước rồi sinh tập nhãn; tăng cường dữ liệu bằng các thứ tự nhãn có thông tin. | NLP: GoEmotions, entity typing, phân loại tin tức, sinh từ khóa. | Đã khai thác cardinality trong nhận diện cảm xúc. Khác cơ chế seq2seq tự hồi quy; đề xuất dùng hai head và consistency loss. |
| [Cardinality-Aware Set Prediction and Top-k Classification — NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/2096bafd3073a2224f6f0adb594068df-Paper-Conference.pdf) | Học kích thước tập dự đoán để cân bằng khả năng chứa nhãn đúng và chi phí tập lớn. | Set-valued prediction trên CIFAR, ImageNet, SVHN. | Cùng chọn k theo đầu vào. Họ tìm tập ứng viên chứa một nhãn đúng trong multiclass; đề xuất tìm toàn bộ cảm xúc đúng trong multi-label. |

## 2. Phần mới của đề tài

**Phần kế thừa:** ViSoBERT + Weighted BCE từ baseline; ý tưởng count head và giải mã top-k đã có trong nghiên cứu trước.

**Phần cải tiến đề xuất:** Huấn luyện đồng thời nhánh cảm xúc và nhánh đếm, bổ sung ràng buộc giữa tổng xác suất cảm xúc và số nhãn kỳ vọng do count head dự đoán:

\[
L=L_{\mathrm{WBCE}}+\lambda\,CE(Q,c)
+\mu\left(\sum_{j=1}^{28}P_j-\sum_{k=1}^{K}kQ(k\mid x)\right)^2,
\qquad c=\sum_j y_j.
\]

Ràng buộc này khuyến khích hai nhánh khớp **kỳ vọng số nhãn**, không bảo đảm số nhãn sau giải mã giống nhau. Giả thuyết cần kiểm chứng là cơ chế này giảm dự đoán thiếu cảm xúc, đặc biệt ở mẫu nhiều nhãn, mà vẫn duy trì chất lượng F1 và precision.

**Giới hạn tuyên bố tính mới:** Đây là khác biệt cụ thể so với ML-Net và các nguồn đã đối chiếu; chưa đủ căn cứ khẳng định công thức chưa từng xuất hiện trong mọi nghiên cứu. Thay dataset hoặc backbone riêng lẻ chưa phải bằng chứng cho một phương pháp mới.

Đối chứng quan trọng: mô hình có count head + top-k nhưng không có consistency; đồng thời thử ràng buộc đơn giản \((\sum_jP_j-c)^2\) để kiểm tra lợi ích riêng của cơ chế hai nhánh.

## 3. So sánh trực tiếp với ML-Net

| Thành phần | ML-Net | Đề xuất CA-ViSoBERT |
|---|---|---|
| Bài toán | Phân loại văn bản y sinh đa nhãn | Nhận diện cảm xúc tiếng Việt đa nhãn |
| Encoder | ELMo + BiRNN + attention | ViSoBERT |
| Nhánh nhãn | Điểm xếp hạng; LSEP loss | Xác suất sigmoid; Weighted BCE |
| Nhánh đếm | MLP + softmax | Linear/MLP + softmax; CE count loss |
| Huấn luyện | Hai bước; cố định encoder khi học nhánh đếm | Đồng thời hai nhánh; cập nhật encoder chung |
| Consistency giữa hai nhánh | Không có công thức khớp kỳ vọng như đề xuất | Bình phương sai lệch giữa hai kỳ vọng số nhãn |
| Giải mã | Dự đoán n, lấy top-n | Dự đoán k, lấy top-k |

**Nhận định:** Khung hai nhánh và top-k đã có tiền lệ. Đóng góp cần tập trung vào cơ chế consistency, động lực thiết kế và bằng chứng thực nghiệm trên ViGoEmotions.

## 4. Lộ trình triển khai bốn bước

1. **Chạy lại baseline ViGoEmotions.** Kế thừa [code chính thức](https://github.com/ricardo-tran/ViGoEmotions), kiểm tra giấy phép và ghi nguồn. Kiểm tra, giữ đúng split, tiền xử lý, pretrained weights, `pos_weight`, ngưỡng và metric; ghi kết quả thực tế tái lập được.
2. **Tổ chức code rõ ràng.** Tách xử lý dữ liệu, model, huấn luyện và đánh giá; kiểm tra việc tổ chức lại vẫn giữ hành vi baseline. Lưu cấu hình, seed, phiên bản thư viện và kết quả.
3. **Tự triển khai phần đề xuất.** Thêm count head từ biểu diễn chung, CE count loss, consistency loss và decoder top-k. Chọn hệ số loss, ngưỡng và checkpoint trên validation; dành test cho đánh giá cuối.
4. **Bật/tắt thành phần bằng cấu hình để chạy đối chứng.** So sánh baseline có hiệu chỉnh ngưỡng, count head + top-k, phiên bản thêm consistency và ràng buộc số lượng trực tiếp. Dùng cùng pipeline, split và ngân sách tương đương; báo cáo F1, precision/recall, sai số cardinality và lỗi thiếu/thừa theo nhóm số nhãn; lặp nhiều seed khi khả thi.

ML-Net dùng làm tài liệu tham khảo. Nếu thay encoder/loss/cách huấn luyện để xây đối chứng trên ViSoBERT, cần gọi rõ là **biến thể thích ứng lấy cảm hứng từ ML-Net**, không phải tái lập nguyên bản.
