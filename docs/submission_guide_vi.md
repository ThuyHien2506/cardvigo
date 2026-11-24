# Hướng dẫn chuẩn bị bộ nộp và chạy lại trên Colab

## Những file nên đưa vào bộ nộp

- Code trong `src/`, các config trong `configs/`, tài nguyên trong `resources/`,
  tests, README và requirements.
- Notebook [M0.ipynb](../notebooks/M0.ipynb) và các notebook riêng cho M1, M2,
  M3, M4, M2 improved và M2 gate. Mỗi notebook chứa mã cần chạy.
- Tài liệu yêu cầu BTL và protocol trong thư mục `docs/`.
- Bảng kết quả trong README/báo cáo. Chỉ đưa metric tổng hợp, không đưa dữ
  liệu hoặc nhãn của từng mẫu.

Không đưa `.venv/`, cache, checkpoint, file kết quả theo từng mẫu, hoặc thư mục
`ViGoEmotions/` vào GitHub/ZIP công khai. `.gitignore` đã được cập nhật để tránh
commit nhầm notebook dataset và file Colab riêng.

## Dataset: không upload vào repo/ZIP

ViGoEmotions có điều kiện sử dụng phi thương mại và không được phân phối lại.
Vì vậy:

1. Không đính kèm `train.csv`, `val.csv`, `test.csv` trong codebase, notebook,
   ZIP hay Drive link chia sẻ công khai.
2. Mở trang dataset gated
   [`uitnlp/vigoemotions`](https://huggingface.co/datasets/uitnlp/vigoemotions),
   đăng nhập và chấp nhận điều khoản để lấy ba split. Khi notebook hiện hộp
   chọn file, upload ba CSV đã được cấp quyền lên runtime Colab.
3. Người chạy cần có quyền truy cập dataset. Nếu thầy chưa được cấp quyền,
   xin quyền theo hướng dẫn của trang dataset.
4. Nếu muốn dùng Drive cá nhân để giữ dữ liệu, chỉ dùng Drive riêng của bạn;
   không bật chia sẻ công khai và không coi Drive là cách phân phối dataset.

## Cách dùng notebook

1. Mở `notebooks/M0.ipynb` trực tiếp bằng Google Colab; notebook không cần
   clone repo.
2. Chọn GPU runtime và chạy từ trên xuống. Notebook ghi lại phiên bản thư viện,
   GPU, hash CSV, log train và metric test. Ở hộp chọn file thứ hai, dùng
   `patterns.json` và `teencode4.txt` từ
   [gói file đầu vào](../notebooks/cardvigo-colab-inputs.zip). Mỗi model dùng
   cấu hình trong notebook. Với M4, chọn thêm `best.pt` do M0 xuất ra.
3. Nếu muốn có output hiển thị như notebook tham khảo, chạy notebook rồi lưu
   lại bản `.ipynb` có output trước khi tải lên GitHub.
4. Không commit CSV hoặc file output chứa nhãn/xác suất từng mẫu. Chỉ đưa metric
   tổng hợp vào báo cáo.

## Kết quả có cần giống từng chữ số không?

Không nên hứa kết quả train sẽ trùng bit-for-bit trên mọi GPU. Seed, CUDA,
kernel, AMP, phiên bản thư viện và khởi tạo ngẫu nhiên có thể làm điểm lệch
nhỏ. Cách bảo vệ tính tái lập:

- pin commit/config/dataset split và ghi môi trường;
- chọn checkpoint/siêu tham số bằng validation, giữ test cho đánh giá cuối;
- báo cáo nhiều seed và `mean ± std` khi khả thi;
- lưu run JSON và metric tổng hợp để đối chiếu.

Nếu cần kiểm tra chính xác checkpoint đã tạo ra một con số cũ, phải cung cấp
checkpoint và đúng bộ code/môi trường tương ứng. Checkpoint không được đưa lên
repo công khai khi chưa xác minh quyền phân phối và điều khoản model/dataset.
