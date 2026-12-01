# ASL Sign Language Recognition

Đồ án nhận dạng chữ cái **American Sign Language (ASL)** từ ảnh tĩnh, kèm demo Gradio, ảnh mẫu, báo cáo và slide của Nhóm 6.

## Phạm vi dự án

Repository có hai phần cần phân biệt:

| Thành phần | Nội dung | Trạng thái |
| --- | --- | --- |
| Báo cáo và slide | Nghiên cứu Sign Language MNIST, đặc trưng HOG/FFT và các bộ phân loại ML truyền thống | Có tài liệu; chưa có mã huấn luyện và dữ liệu trong bản bàn giao |
| Demo Python và notebook | Cắt bàn tay bằng cvzone/MediaPipe, tách nền bằng rembg, phân loại bằng mô hình Keras RGB | Có mã inference; cần bổ sung trọng số mô hình |

Output lưu trong notebook gốc ghi nhận input mô hình là `(None, 200, 200, 3)` và output là `(None, 36)`. Đây là mô hình RGB riêng; ảnh grayscale 28×28 trong notebook xem trước chỉ dùng minh họa. **Kết quả 97,35% FFT + KNN trong báo cáo không phải kết quả đánh giá của demo RGB.** Repository hiện chưa đủ dữ liệu và mã huấn luyện để tái lập con số này.

## Cấu trúc

```text
app.py                                    # Demo chạy từ terminal, dùng chung cho notebook
config/class_names.json                   # Thứ tự 36 nhãn giả định từ mã gốc
notebooks/asl_recognition_demo.ipynb        # Demo nhận dạng
notebooks/asl_preprocessing_preview.ipynb   # Demo kèm ảnh grayscale minh họa
examples/hand_images/                      # 15 ảnh đầu vào để thử thủ công
models/README.md                          # Hướng dẫn bổ sung mô hình
docs/project-report.pdf                   # Báo cáo gốc
docs/project-slides.pptx                   # Slide gốc
tests/test_inference.py                    # Kiểm tra tiền xử lý và ánh xạ nhãn
```

## Cài đặt và chạy

Dùng **Python 3.10 hoặc 3.11** trong môi trường riêng. Ví dụ trên PowerShell:

```powershell
git clone https://github.com/superhero12309/asl-sign-language-recognition.git
cd asl-sign-language-recognition
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

1. Đặt file mô hình đã huấn luyện tại `models/asl_model.h5`.
2. Kiểm tra `config/class_names.json` khớp **chính xác thứ tự class khi huấn luyện**. File mặc định giữ giả định từ mã gốc: `0–9`, rồi `A–Z`; chưa có trọng số hoặc class mapping từ training để xác minh giả định này. Nếu mô hình có 24 lớp, thay bằng danh sách 24 nhãn đúng thứ tự của chính mô hình đó. Chỉ kiểm tra số lượng nhãn không thể phát hiện thứ tự bị sai.
3. Chạy demo:

```powershell
python app.py
# Hoặc chỉ định đường dẫn khác:
python app.py --model "D:\models\asl_model.h5" --class-names config/class_names.json
# Hiển thị thêm ảnh grayscale để minh họa:
python app.py --show-grayscale
```

Mở địa chỉ Gradio hiện trong terminal, sau đó tải ảnh bàn tay lên. Lần đầu, rembg cần Internet để tải mô hình tách nền U2Net vào cache ngoài repository. Thêm `--share` nếu muốn tạo đường dẫn Gradio công khai.

Để dùng notebook:

```powershell
python -m pip install -r requirements-dev.txt
```

Mở notebook bằng VS Code/Jupyter và chọn kernel của môi trường vừa cài. Chạy lần lượt các cell từ đầu. Notebook cần toàn bộ repository; nếu chạy trên Kaggle/Colab, clone repository và chỉ định lại `MODEL_PATH`, `CLASS_NAMES_PATH`.

## Luồng xử lý

```text
Ảnh RGB → phát hiện và cắt bàn tay → tách nền
        → căn giữa trên nền đen, giữ tỷ lệ theo kích thước input mô hình
        → float32 / 255 → Keras → top 5 nhãn chữ cái
```

Kích thước đầu vào được lấy từ mô hình thay vì cố định 200×200. Mô hình cần một input RGB channels-last với kích thước cố định và một output xác suất cho các lớp (ví dụ softmax). Các phép tiền xử lý vẫn cần khớp với quá trình huấn luyện của mô hình mà bạn cung cấp.

Top 5 chỉ xét nhãn chữ cái, giữ nguyên điểm số mô hình trên toàn bộ các lớp; các điểm này không được chuẩn hóa lại và không phải xác suất đã hiệu chuẩn. Demo ảnh tĩnh không xác nhận được các ký hiệu cần chuyển động như J/Z, kể cả khi chúng xuất hiện trong danh sách nhãn của mô hình.

## Kiểm tra

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m compileall -q app.py tests
```

Tests kiểm tra vùng cắt ở biên, trường hợp không có tay, giữ tỷ lệ ảnh, chuẩn hóa pixel, nhãn không hợp lệ và thứ tự điểm số. Tests không cần file mô hình, tải U2Net hoặc GPU; chúng **không đo độ chính xác nhận dạng**.

## Giới hạn của bản bàn giao

- Chưa có `asl_model.h5`, dataset, class mapping xuất từ training hoặc mã huấn luyện.
- Ảnh trong `examples/hand_images/` là ảnh thử thủ công được giữ từ thư mục gốc, không phải tập đánh giá chuẩn. Một số định dạng AVIF/WebP phụ thuộc codec của môi trường đọc ảnh.
- Báo cáo và slide được giữ nguyên nội dung. Chênh lệch giữa nghiên cứu MNIST và mô hình demo được ghi nhận tại đây, không sửa kết quả nghiên cứu gốc.
- Các phiên bản thư viện chính được cố định; MediaPipe 0.10.14 được chọn theo notebook gốc vì cvzone dùng API `mediapipe.solutions`.

## Tác giả

Nhóm 6 — Đoàn Hồng Bảo và Đinh Mạnh Hùng, môn Machine Learning, Trường Đại học Công nghệ Thông tin, ĐHQG TP.HCM. Thông tin theo báo cáo gốc.
