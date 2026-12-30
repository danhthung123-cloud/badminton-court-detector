# BWF Badminton Half-Court Detector (Python · OpenCV + NumPy)

Công cụ nhận diện nửa sân cầu lông chuẩn quốc tế BWF (`6.10 × 6.70 m` Đôi / `5.18 × 6.70 m` Đơn) chạy Real-Time, hỗ trợ:

- **Click tay 4 góc (`TL → TR → BR → BL`)** tính trực tiếp ma trận **Homography `H (3×3)`** sang bản vẽ 2D chuẩn (`5.18 × 6.70 m` Đơn hoặc `6.10 × 6.70 m` Đôi) và lưu JSON (`--save-json`).
- **Auto Detect 4 góc (không phụ thuộc màu thảm):** `Tiny U-Net (4 Heatmap)` + `2D Soft-Argmax` + cứu góc bị che bằng điểm tụ `VP_y` & giao điểm vạch nội bộ (kèm lớp PyTorch `TinyUNet4Corners` sẵn sàng huấn luyện nếu cài `torch`).
- **Tự động căn đường chân lưới (`NL–NR`, `Y = 670 cm`)**, **tua nhanh video (`0.25×` → `16×`)**, **lọc mượt EMA**, và **Tự ngắt khi video không quay sân (`NO_COURT` Auto-Cut)**.

## Cài đặt thư viện
```bash
pip install opencv-python numpy
```

## Cách chạy nhanh
```bash
# 1. Chạy benchmark Tiny U-Net trên 6 kịch bản + in Ma trận H (3x3) Đơn & Đôi (không cần GUI)
python badminton_court_detector.py --benchmark

# 2. Mở mô phỏng 3D tương tác Real-Time
python badminton_court_detector.py --demo

# 3. Chạy trên ảnh sân thật & lưu ma trận Homography khi click tay 4 góc
python badminton_court_detector.py --source court.jpg --mode singles --save-json homography.json

# 4. Chạy Real-Time trên Video MP4 (hỗ trợ --speed 0.25..16) hoặc Webcam (0)
python badminton_court_detector.py --source match.mp4 --mode doubles --speed 4
python badminton_court_detector.py --source 0
```

## Phím tắt trong cửa sổ tương tác
- `+` / `-`: Tăng / giảm tốc độ phát video (`0.25×` → `16×`)
- `s`: Đổi chuẩn 2D **Đôi (`6.10 × 6.70 m`)** ↔ **Đơn (`5.18 × 6.70 m`)**
- `p`: Đổi mốc click tay **4 góc chuẩn (`TL→TR→BR→BL`)** ↔ **4 góc vạch sơn (`SL→SR→BR→BL`)**
- `c`: Bật chế độ **Click tay 4 góc (`TL → TR → BR → BL`)** để tính & in Ma trận `H (3×3)`
- `m` / `o` / `k`: (Chế độ 3D demo) Đổi 4 loại sân / Bật che góc `BR` / Bật cắt cảnh không quay sân (`NO_COURT`)
- `r`: Dò lại sân · `q` / `Esc`: Thoát
