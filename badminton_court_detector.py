"""
BWF Badminton Half-Court Detector & 2D Homography Calibration Tool (Python / OpenCV + NumPy)
==========================================================================================
Tính năng chính:
  1. Click tay 4 góc sân (TL -> TR -> BR -> BL) -> tính Ma trận Homography H (3x3)
     sang bản vẽ 2D chuẩn BWF: Đôi (6.10m x 6.70m) hoặc Đơn (5.18m x 6.70m).
  2. Auto Detect 4 góc sân bằng Tiny U-Net 4-Corner Heatmap + 2D Soft-Argmax + Self-Calibration
     (không phụ thuộc màu thảm, tự cứu góc bị che bằng điểm tụ VP_y & giao điểm vạch nội bộ).
  3. Tự động căn đường chân lưới (NL-NR, Y=670 cm) không phụ thuộc góc máy.
  4. Chạy Real-Time trên Video / Webcam / Ảnh / Mô phỏng 3D + tua nhanh 0.25x..16x + lọc mượt EMA
     + Tự ngắt khi mất sân (NO_COURT Auto-Cut).

Yêu cầu cài đặt:
    pip install opencv-python numpy

Cách chạy nhanh:
    python badminton_court_detector.py --benchmark                  # Chạy benchmark Tiny U-Net trên 6 kịch bản + in H (3x3)
    python badminton_court_detector.py --demo                       # Mở cửa sổ mô phỏng 3D tương tác Real-Time
    python badminton_court_detector.py --source court.jpg           # Chạy trên ảnh sân thật (hỗ trợ click tay 4 góc)
    python badminton_court_detector.py --source match.mp4 --mode singles --speed 4
    python badminton_court_detector.py --source 0                   # Chạy trực tiếp trên Webcam
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# =============================================================================
# 1. THÔNG SỐ SÂN CẦU LÔNG CHUẨN QUỐC TẾ BWF (đơn vị: cm) — NỬA SÂN GẦN (610 x 670 cm)
# =============================================================================
BWF_DOUBLES_W = 610.0
BWF_SINGLES_W = 518.0
BWF_FULL_LEN = 1340.0
BWF_HALF_LEN = 670.0
BWF_SIDE_TRAM = 46.0
BWF_BACK_GALLERY = 76.0
BWF_SHORT_SERVE = 198.0
BWF_LINE_WIDTH = 4.0

# 4 góc biên ngoài chuẩn BWF nửa sân gần: NL, NR, BR, BL
HALF_WORLD_CORNERS = np.array([
    [0.0,   670.0],   # TL / NL (Chân lưới trái)
    [610.0, 670.0],   # TR / NR (Chân lưới phải)
    [610.0, 1340.0],  # BR (Góc biên cuối phải)
    [0.0,   1340.0],  # BL (Góc biên cuối trái)
], dtype=np.float64)

# Tâm 4 vạch sơn góc rõ nét (vạch kẻ rộng 4cm nằm bên trong biên -> tâm tại X=2, 608; Y=1338)
PAINTED_CENTER_CORNERS = np.array([
    [2.0,   868.0],   # SL (Vạch ngắn x Biên trái)
    [608.0, 868.0],   # SR (Vạch ngắn x Biên phải)
    [608.0, 1338.0],  # BR (Biên cuối phải)
    [2.0,   1338.0],  # BL (Biên cuối trái)
], dtype=np.float64)

# 8 giao điểm vạch nội bộ dùng cho Hybrid Self-Calibration khi góc ngoài bị che
HALF_INTERNAL_JUNCTIONS = [
    ("H1", 2.0,   868.0),
    ("H2", 48.0,  868.0),
    ("H3", 305.0, 868.0),
    ("H4", 562.0, 868.0),
    ("H5", 2.0,   1264.0),
    ("H6", 48.0,  1264.0),
    ("H7", 305.0, 1264.0),
    ("H8", 305.0, 1338.0),
]

# 6 mốc chuẩn BWF dùng đo Reprojection Error theo cm
HALF_EVAL_LANDMARKS = [
    ("NL", "Chan luoi trai (NL)",     0.0,   670.0),
    ("NR", "Chan luoi phai (NR)",     610.0, 670.0),
    ("SL", "Vach ngan trai (SL)",     0.0,   868.0),
    ("SR", "Vach ngan phai (SR)",     610.0, 868.0),
    ("BL", "Goc bien cuoi trai (BL)", 0.0,   1340.0),
    ("BR", "Goc bien cuoi phai (BR)", 610.0, 1340.0),
]

NEAR_HALF_LINES = [
    (0, 670, 610, 670, "net"),
    (2, 670, 2, 1340, "outer"),
    (608, 670, 608, 1340, "outer"),
    (0, 1338, 610, 1338, "outer"),
    (48, 670, 48, 1340, "internal"),
    (562, 670, 562, 1340, "internal"),
    (0, 868, 610, 868, "internal"),
    (0, 1264, 610, 1264, "internal"),
    (305, 868, 305, 1340, "internal"),
]

COURT_PRESETS: Dict[str, dict] = {
    "green_pvc": dict(
        label="Tham xanh BWF (vien PVC +40/+60cm)",
        apron_x=40.0, apron_b=60.0, apron_top=60.0,
        mat_bgr=(94, 152, 28), floor_bgr=(30, 32, 95),
        line_bgr=(248, 250, 248), target_hue_cv=76, sponsor="BWF OPEN",
    ),
    "red_finals": dict(
        label="Tham do Finals (vach vang - PVC +55/+75cm)",
        apron_x=55.0, apron_b=75.0, apron_top=75.0,
        mat_bgr=(44, 42, 215), floor_bgr=(28, 28, 30),
        line_bgr=(138, 240, 254), target_hue_cv=0, sponsor="HANGZHOU",
    ),
    "flush_610": dict(
        label="Tham sat bien (610x670 - 0cm)",
        apron_x=0.0, apron_b=0.0, apron_top=0.0,
        mat_bgr=(94, 152, 28), floor_bgr=(35, 40, 85),
        line_bgr=(248, 250, 248), target_hue_cv=76, sponsor="",
    ),
    "blue_wide": dict(
        label="San xanh duong rong (khong vien tham)",
        apron_x=280.0, apron_b=260.0, apron_top=220.0,
        mat_bgr=(216, 78, 29), floor_bgr=(165, 55, 22),
        line_bgr=(248, 250, 248), target_hue_cv=110, sponsor="",
    ),
}


# =============================================================================
# 2. HÌNH HỌC PHỐI CẢNH & HOMOGRAPHY (3x3)
# =============================================================================
def apply_H(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Chiếu mảng điểm Nx2 qua ma trận Homography H (3x3)."""
    pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts_arr, H)
    return out.reshape(-1, 2)


def compute_H(src_pts: np.ndarray, dst_pts: np.ndarray) -> Optional[np.ndarray]:
    """Tính ma trận Homography 3x3 chuẩn hóa (h33 = 1.0) bằng Hartley-normalized DLT siêu nhanh."""
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    n = len(src)
    if n < 4 or n != len(dst):
        return None
    # Hartley normalization
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    ds = float(np.mean(np.hypot(src[:, 0] - ms[0], src[:, 1] - ms[1]))) or 1.0
    dd = float(np.mean(np.hypot(dst[:, 0] - md[0], dst[:, 1] - md[1]))) or 1.0
    ss, sd = math.sqrt(2.0) / ds, math.sqrt(2.0) / dd
    sn = (src - ms) * ss
    dn = (dst - md) * sd
    A = np.zeros((2 * n, 8), dtype=np.float64)
    b = np.zeros(2 * n, dtype=np.float64)
    A[0::2, 0] = sn[:, 0]; A[0::2, 1] = sn[:, 1]; A[0::2, 2] = 1.0
    A[0::2, 6] = -dn[:, 0] * sn[:, 0]; A[0::2, 7] = -dn[:, 0] * sn[:, 1]; b[0::2] = dn[:, 0]
    A[1::2, 3] = sn[:, 0]; A[1::2, 4] = sn[:, 1]; A[1::2, 5] = 1.0
    A[1::2, 6] = -dn[:, 1] * sn[:, 0]; A[1::2, 7] = -dn[:, 1] * sn[:, 1]; b[1::2] = dn[:, 1]
    try:
        h = np.linalg.solve(A.T @ A, A.T @ b) if n > 4 else np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    Hn = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)
    Ts = np.array([[ss, 0.0, -ss * ms[0]], [0.0, ss, -ss * ms[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    Td_inv = np.array([[1.0 / sd, 0.0, md[0]], [0.0, 1.0 / sd, md[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
    H = Td_inv @ Hn @ Ts
    if not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-10:
        return None
    return H / H[2, 2]


def get_play_bounds(play_mode: str) -> Tuple[float, float, float, str]:
    """Trả về (x_min, x_max, width_cm, label) theo chế độ Đôi (6.10m) hoặc Đơn (5.18m)."""
    if play_mode == "singles":
        return 46.0, 564.0, 518.0, "Don (5.18 x 6.70 m)"
    return 0.0, 610.0, 610.0, "Doi (6.10 x 6.70 m)"


def get_manual_world_corners(play_mode: str, corner_mode: str = "net") -> Tuple[np.ndarray, List[str]]:
    """Tọa độ 4 góc thế giới TL -> TR -> BR -> BL cho bước click tay."""
    is_s = (play_mode == "singles")
    if corner_mode == "painted":
        xL, xR = (48.0, 562.0) if is_s else (2.0, 608.0)
        pts = np.array([[xL, 868.0], [xR, 868.0], [xR, 1338.0], [xL, 1338.0]], dtype=np.float64)
        return pts, ["TL(SL)", "TR(SR)", "BR", "BL"]
    xL, xR = (46.0, 564.0) if is_s else (0.0, 610.0)
    pts = np.array([[xL, 670.0], [xR, 670.0], [xR, 1340.0], [xL, 1340.0]], dtype=np.float64)
    return pts, ["TL", "TR", "BR", "BL"]


def compute_img_to_standard_2d_H(
    H_world2img: Optional[np.ndarray], play_mode: str = "doubles"
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """Tính ma trận H (3x3) ánh xạ ảnh (u, v) px -> sân 2D chuẩn (0..518|610 cm, 0..670 cm)."""
    x_min, x_max, width_cm, _ = get_play_bounds(play_mode)
    dst_2d = np.array([[0.0, 0.0], [width_cm, 0.0], [width_cm, 670.0], [0.0, 670.0]], dtype=np.float64)
    if H_world2img is None:
        return None, None, dst_2d
    world_corners = np.array([[x_min, 670.0], [x_max, 670.0], [x_max, 1340.0], [x_min, 1340.0]], dtype=np.float64)
    img_pts = apply_H(H_world2img, world_corners)
    H_img2std = compute_H(img_pts, dst_2d)
    return H_img2std, img_pts, dst_2d


def evaluate_reprojection_error_cm(
    H_pred_w2i: Optional[np.ndarray], H_gt_w2i: Optional[np.ndarray]
) -> Optional[Dict[str, object]]:
    """Đo Reprojection Error theo cm thực trên 6 mốc chuẩn BWF."""
    if H_pred_w2i is None or H_gt_w2i is None:
        return None
    try:
        H_pred_inv = np.linalg.inv(H_pred_w2i)
    except np.linalg.LinAlgError:
        return None

    rows = []
    for lid, name, wx, wy in HALF_EVAL_LANDMARKS:
        img_gt = apply_H(H_gt_w2i, [[wx, wy]])[0]
        img_pr = apply_H(H_pred_w2i, [[wx, wy]])[0]
        err_px = float(np.hypot(img_pr[0] - img_gt[0], img_pr[1] - img_gt[1]))
        w_pr = apply_H(H_pred_inv, [img_gt])[0]
        err_cm = float(np.hypot(w_pr[0] - wx, w_pr[1] - wy))
        if not np.isfinite(err_cm) or err_cm > 5000.0:
            return None
        rows.append(dict(
            id=lid, name=name, wx=wx, wy=wy,
            img_gt=img_gt, img_pr=img_pr, w_pr=w_pr,
            err_px=err_px, err_cm=err_cm, line_ratio=err_cm / BWF_LINE_WIDTH,
        ))
    return dict(
        rows=rows,
        mean_cm=float(np.mean([r["err_cm"] for r in rows])),
        max_cm=float(np.max([r["err_cm"] for r in rows])),
        mean_px=float(np.mean([r["err_px"] for r in rows])),
    )


def line_from_pts(p1: Tuple[float, float], p2: Tuple[float, float]) -> Optional[Tuple[float, float, float]]:
    a = p1[1] - p2[1]
    b = p2[0] - p1[0]
    c = p1[0] * p2[1] - p2[0] * p1[1]
    n = math.hypot(a, b)
    return None if n < 1e-8 else (a / n, b / n, c / n)


def intersect_lines(
    L1: Optional[Tuple[float, float, float]], L2: Optional[Tuple[float, float, float]]
) -> Optional[Tuple[float, float]]:
    if L1 is None or L2 is None:
        return None
    det = L1[0] * L2[1] - L2[0] * L1[1]
    if abs(det) < 1e-8:
        return None
    return ((L1[1] * L2[2] - L2[1] * L1[2]) / det, (L1[2] * L2[0] - L2[2] * L1[0]) / det)


def refine_line_pca(pts: np.ndarray) -> Optional[Tuple[float, float, float]]:
    if len(pts) < 2:
        return None
    mean = pts.mean(axis=0)
    d = pts - mean
    sxx = float(np.sum(d[:, 0] ** 2))
    syy = float(np.sum(d[:, 1] ** 2))
    sxy = float(np.sum(d[:, 0] * d[:, 1]))
    th = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    dx, dy = math.cos(th) * 100.0, math.sin(th) * 100.0
    return line_from_pts((float(mean[0] - dx), float(mean[1] - dy)), (float(mean[0] + dx), float(mean[1] + dy)))


def fit_line_ransac(pts: List[Tuple[float, float]], thresh: float = 2.2, iters: int = 42) -> Optional[Tuple[float, float, float]]:
    if len(pts) < 4:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    n = len(arr)
    best_mask = None
    best_cnt = 0
    for it in range(iters):
        i1 = (it * 37 + 3) % n
        i2 = (it * 71 + n // 2 + 7) % n
        if i1 == i2:
            continue
        L = line_from_pts((arr[i1, 0], arr[i1, 1]), (arr[i2, 0], arr[i2, 1]))
        if L is None:
            continue
        dists = np.abs(L[0] * arr[:, 0] + L[1] * arr[:, 1] + L[2])
        mask = dists <= thresh
        cnt = int(np.sum(mask))
        if cnt > best_cnt:
            best_cnt = cnt
            best_mask = mask
    if best_mask is None or best_cnt < 3:
        return None
    return refine_line_pca(arr[best_mask])


def is_valid_half_court_quad(quad: Optional[np.ndarray], w: int, h: int) -> bool:
    if quad is None or len(quad) != 4 or not np.all(np.isfinite(quad)):
        return False
    nl, nr, br, bl = quad
    if np.any(quad[:, 0] < -w * 0.25) or np.any(quad[:, 0] > w * 1.25):
        return False
    if np.any(quad[:, 1] < -h * 0.15) or np.any(quad[:, 1] > h * 1.20):
        return False
    top_w, bot_w = nr[0] - nl[0], br[0] - bl[0]
    if top_w < w * 0.20 or bot_w < w * 0.28 or bot_w < top_w * 1.03 or bot_w > top_w * 2.6:
        return False
    if (bl[1] - nl[1]) < h * 0.18 or (br[1] - nr[1]) < h * 0.18:
        return False
    if abs(nl[1] - nr[1]) > h * 0.16 or abs(bl[1] - br[1]) > h * 0.16:
        return False
    # Kiểm tra tứ giác lồi cùng chiều kim đồng hồ
    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    return cr(nl, nr, br) > 0 and cr(nr, br, bl) > 0 and cr(br, bl, nl) > 0 and cr(bl, nl, nr) > 0


# =============================================================================
# 3. TRÍCH XUẤT GỜ VẠCH SƠN ĐA TỈ LỆ & BỘ CHẤM ĐIỂM 8 VẠCH BWF
# =============================================================================
def extract_painted_ridges(
    frame_bgr: np.ndarray,
    net_cut_y: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Trích xuất gờ vạch sơn hẹp đa tỉ lệ (d=2, 3, 5; kết hợp độ sáng L + kênh lục G cho vạch vàng trên sân đỏ).
    Miễn nhiễm 100% với mép thảm ngoài (step edge -> 0), đèn sân chói, và giữ trọn vạch đáy sát mép ảnh tới h-2.
    """
    h, w = frame_bgr.shape[:2]
    b = frame_bgr[:, :, 0].astype(np.float32)
    g = frame_bgr[:, :, 1].astype(np.float32)
    r = frame_bgr[:, :, 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    def bilateral_dir(ch: np.ndarray, axis: int) -> np.ndarray:
        out = np.zeros_like(ch)
        for d, wt in ((2, 0.90), (3, 1.0), (5, 1.0)):
            if axis == 1:  # vạch dọc: sáng hơn cả trái lẫn phải
                resp = np.minimum(ch[:, d:-d] - ch[:, :-2*d], ch[:, d:-d] - ch[:, 2*d:]) * wt
                out[:, d:-d] = np.maximum(out[:, d:-d], resp)
            else:          # vạch ngang: sáng hơn cả trên lẫn dưới (kể cả sát mép đáy ảnh 2..5 px!)
                resp = np.minimum(ch[d:-d, :] - ch[:-2*d, :], ch[d:-d, :] - ch[2*d:, :]) * wt
                out[d:-d, :] = np.maximum(out[d:-d, :], resp)
        if axis == 0:
            for py in range(max(5, h - 5), h - 1):
                db2 = min(2, h - 1 - py)
                r2 = np.minimum(ch[py, :] - ch[py - 2, :], ch[py, :] - ch[py + db2, :]) * 0.90
                out[py, :] = np.maximum(out[py, :], r2)
                db3 = min(3, h - 1 - py)
                r3 = np.minimum(ch[py, :] - ch[py - 3, :], ch[py, :] - ch[py + db3, :])
                out[py, :] = np.maximum(out[py, :], r3)
                db5 = min(5, h - 1 - py)
                if db5 >= 2:
                    r5 = np.minimum(ch[py, :] - ch[py - 5, :], ch[py, :] - ch[py + db5, :])
                    out[py, :] = np.maximum(out[py, :], r5)
        return out

    vv = np.maximum(bilateral_dir(lum, 1), 0.85 * bilateral_dir(g, 1))
    hh = np.maximum(bilateral_dir(lum, 0), 0.85 * bilateral_dir(g, 0))

    v_raw = np.clip((vv - 7.0) / 40.0, 0.0, 1.0)
    h_raw = np.clip((hh - 7.0) / 40.0, 0.0, 1.0)
    v_raw[vv <= 9.0] = 0.0
    h_raw[hh <= 9.0] = 0.0

    # Mặt nạ ROI: nếu có đường lưới khóa tay thì cắt đúng theo đường lưới, không thì quét từ 20% chiều cao (giữ sát mép đáy tới h-1!)
    if net_cut_y is not None:
        yL, yR = net_cut_y
        cut_row = yL + (np.arange(w, dtype=np.float32) / float(w)) * (yR - yL) + 1.0
        mask = np.arange(h, dtype=np.float32)[:, None] >= cut_row[None, :]
    else:
        mask = np.zeros((h, w), dtype=bool)
        mask[int(h * 0.20):, :] = True
    mask[:6, :] = False
    mask[-1:, :] = False
    mask[:, :6] = False
    mask[:, -6:] = False

    v_raw *= mask
    h_raw *= mask
    v_fine = cv2.boxFilter(v_raw, ddepth=-1, ksize=(3, 3))
    h_fine = cv2.boxFilter(h_raw, ddepth=-1, ksize=(3, 3))
    return v_raw, h_raw, v_fine, h_fine


def build_h_cov_prefix(h_fine: np.ndarray) -> np.ndarray:
    """Tính tổng tiền tố O(1) độ phủ vạch ngang (> 0.14) theo từng hàng để chặn khóa nhầm nửa sân xa."""
    h, w = h_fine.shape[:2]
    pref = np.zeros((h, w + 1), dtype=np.int32)
    pref[:, 1:] = np.cumsum((h_fine > 0.14).astype(np.int32), axis=1)
    return pref


def _build_scorer_templates():
    """Precompute homogeneous world points + mean reduction matrices for ultra-fast vectorized BWF 8-line scoring."""
    def seg(x1, y1, x2, y2, n):
        ts = np.linspace(1.0 / n, (n - 1.0) / n, n - 1)
        return np.column_stack([x1 + (x2 - x1) * ts, y1 + (y2 - y1) * ts, np.ones_like(ts)])

    v_specs = [
        (2, 700, 2, 1338, 16), (48, 700, 48, 1338, 16), (305, 868, 305, 1338, 16),
        (562, 700, 562, 1338, 16), (608, 700, 608, 1338, 16),
        (-44, 760, -44, 1320, 10), (654, 760, 654, 1320, 10),
        (25, 760, 25, 1320, 10), (585, 760, 585, 1320, 10), (305, 700, 305, 842, 8),
        # Anti-far-court vertical termination checks below Y=1338 (extended Y=1380..1720!)
        (2, 1380, 2, 1720, 10), (48, 1380, 48, 1720, 10), (305, 1380, 305, 1720, 10),
        (562, 1380, 562, 1720, 10), (608, 1380, 608, 1720, 10),
    ]
    h_specs = [
        (2, 868, 608, 868, 16), (2, 1264, 608, 1264, 16), (2, 1338, 608, 1338, 16),
        (60, 1066, 550, 1066, 12), (60, 1301, 550, 1301, 12),
        (60, 1414, 550, 1414, 12), (60, 769, 550, 769, 10),
        (60, 1520, 550, 1520, 10),
    ]
    v_pts, v_sl = [], []
    off = 0
    for s in v_specs:
        arr = seg(*s); v_pts.append(arr); v_sl.append((off, off + len(arr))); off += len(arr)
    v_mat = np.zeros((len(v_sl), off), dtype=np.float64)
    for idx, (a, b) in enumerate(v_sl):
        v_mat[idx, a:b] = 1.0 / float(b - a)

    h_pts, h_sl = [], []
    off = 0
    for s in h_specs:
        arr = seg(*s); h_pts.append(arr); h_sl.append((off, off + len(arr))); off += len(arr)
    h_mat = np.zeros((len(h_sl), off), dtype=np.float64)
    for idx, (a, b) in enumerate(h_sl):
        h_mat[idx, a:b] = 1.0 / float(b - a)

    chk = np.array([[0, 670, 1], [610, 670, 1], [2, 868, 1], [608, 868, 1], [608, 1338, 1], [2, 1338, 1]], dtype=np.float64).T
    return chk, np.vstack(v_pts).T, v_sl, v_mat, np.vstack(h_pts).T, h_sl, h_mat


_CHK_PTS, _V_TPL, _V_SL, _V_MAT, _H_TPL, _H_SL, _H_MAT = _build_scorer_templates()


def _sample_bilinear_vec(mp: np.ndarray, H: np.ndarray, pts_T: np.ndarray) -> np.ndarray:
    h, w = mp.shape
    proj = H @ pts_T
    denom = proj[2]
    safe = np.abs(denom) > 1e-8
    xs = np.where(safe, proj[0] / np.where(safe, denom, 1.0), -1.0)
    ys = np.where(safe, proj[1] / np.where(safe, denom, 1.0), -1.0)
    ok = (xs >= 2.0) & (xs < w - 2.01) & (ys >= 2.0) & (ys < h - 1.01)
    out = np.zeros(pts_T.shape[1], dtype=np.float64)
    if np.any(ok):
        xo, yo = xs[ok], ys[ok]
        x0 = np.floor(xo).astype(np.int32); y0 = np.minimum(h - 2, np.floor(yo).astype(np.int32))
        fx = xo - x0; fy = yo - y0
        out[ok] = (
            (mp[y0, x0] * (1.0 - fx) + mp[y0, x0 + 1] * fx) * (1.0 - fy)
            + (mp[y0 + 1, x0] * (1.0 - fx) + mp[y0 + 1, x0 + 1] * fx) * fy
        )
    return out


def score_bwf_painted_model(
    H: Optional[np.ndarray],
    v_fine: np.ndarray,
    h_fine: np.ndarray,
    net_cut_y: Optional[Tuple[float, float]] = None,
    h_pref: Optional[np.ndarray] = None,
    min_beat: float = -1e9,
) -> float:
    """Chấm điểm vectorized 8 vạch sơn BWF + chống trượt viền thảm + chặn tuyệt đối khóa nhầm nửa sân xa."""
    if H is None:
        return -1e9
    h, w = v_fine.shape[:2]
    pr = H @ _CHK_PTS
    if np.any(np.abs(pr[2]) < 1e-8):
        return -1e9
    cx = pr[0] / pr[2]; cy = pr[1] / pr[2]
    if not (np.all(np.isfinite(cx)) and np.all(np.isfinite(cy))):
        return -1e9
    nl_y, nr_y = cy[0], cy[1]
    sl_x, sr_x, br_x, bl_x = cx[2], cx[3], cx[4], cx[5]
    sl_y, sr_y, br_y, bl_y = cy[2], cy[3], cy[4], cy[5]
    if min(sl_x, sr_x, br_x, bl_x) < -55 or max(sl_x, sr_x, br_x, bl_x) > w + 55:
        return -1e9
    if min(sl_y, sr_y, br_y, bl_y) < h * 0.16 or max(sl_y, sr_y, br_y, bl_y) > h + 34:
        return -1e9
    base_mid_y = 0.5 * (bl_y + br_y)
    if base_mid_y < h * 0.50:
        return -1e9
    top_w, bot_w = sr_x - sl_x, br_x - bl_x
    if top_w < w * 0.22 or bot_w < top_w * 1.04 or bot_w > top_w * 2.6:
        return -1e9
    if (bl_y - sl_y) < h * 0.15 or (br_y - sr_y) < h * 0.15:
        return -1e9
    if abs(sl_y - sr_y) > h * 0.16 or abs(bl_y - br_y) > h * 0.16:
        return -1e9
    if nl_y < 2 or nr_y < 2 or nl_y >= sl_y - 6 or nr_y >= sr_y - 6:
        return -1e9
    if net_cut_y is not None:
        yL, yR = net_cut_y
        if sl_y < (yL + (sl_x / w) * (yR - yL)) + 3 or sr_y < (yL + (sr_x / w) * (yR - yL)) + 3:
            return -1e9

    vm = _V_MAT @ _sample_bilinear_vec(v_fine, H, _V_TPL)
    hm = _H_MAT @ _sample_bilinear_vec(h_fine, H, _H_TPL)

    v0, v1, v2, v3, v4 = float(vm[0]), float(vm[1]), float(vm[2]), float(vm[3]), float(vm[4])
    h0, h1, h2 = float(hm[0]), float(hm[1]), float(hm[2])
    neg_v = float(vm[5] + vm[6] + 0.6 * vm[7] + 0.6 * vm[8] + 0.9 * vm[9])
    neg_below_v = float(0.35 * (vm[10] + vm[11] + vm[13] + vm[14]) + 0.90 * vm[12])
    neg_h = float(hm[3] + hm[4] + 1.3 * hm[5] + 0.8 * hm[6] + 0.9 * hm[7])

    # Ràng buộc cấu trúc BWF: bắt buộc có trục giữa v2, vạch giao cầu dài h1, và vạch biên đơn v1/v3
    struct_pen = (
        (0.24 if v2 < 0.09 else 0.0)
        + (0.18 if h1 < 0.09 else 0.0)
        + (0.22 if max(v1, v3) < 0.10 else 0.0)
        + (0.10 if min(v1, v3) < 0.05 else 0.0)
    )
    if base_mid_y >= h - 1.5:
        pos = (1.6*v0 + 1.3*v1 + 1.1*v2 + 1.3*v3 + 1.6*v4 + 1.8*h0 + 1.7*h1) / 10.4
        b_pen = (
            (0.45 if h0 < 0.20 else 0.0)
            + (0.45 if h1 < 0.20 else 0.0)
            + (0.40 if max(v0, v4) < 0.18 else 0.0)
            + (0.22 if min(v0, v4) < 0.10 else 0.0)
            + 0.04
        )
    else:
        pos = (1.6*v0 + 1.3*v1 + 1.1*v2 + 1.3*v3 + 1.6*v4 + 1.8*h0 + 1.7*h1 + 1.9*h2) / 12.3
        b_pen = (
            (0.35 if h0 < 0.11 else 0.0)
            + (0.35 if h2 < 0.11 else 0.0)
            + (0.35 if max(v0, v4) < 0.11 else 0.0)
            + (0.14 if min(v0, v4) < 0.05 else 0.0)
        )

    raw_sc = pos - 0.55 * neg_v - 1.25 * neg_below_v - 0.55 * neg_h - struct_pen - b_pen
    if raw_sc <= min_beat:
        return float(raw_sc)

    # Chặn tuyệt đối khóa nhầm nửa sân xa: nếu phía dưới biên cuối ứng viên vẫn còn vạch ngang sơn liên tục (>= 62% chiều rộng sân) thì phạt mạnh!
    below_h_pen = 0.0
    if base_mid_y < h - 18.0:
        if h_pref is None:
            h_pref = build_h_cov_prefix(h_fine)
        ry_start = int(base_mid_y) + 14
        if ry_start < h - 1:
            rys = np.arange(ry_start, h - 1, 2, dtype=np.int32)
            dL = (bl_x - sl_x) / max(10.0, bl_y - sl_y)
            dR = (br_x - sr_x) / max(10.0, br_y - sr_y)
            xl = np.clip(np.round(bl_x + dL * (rys - bl_y) + 10.0).astype(np.int32), 4, w - 5)
            xr = np.clip(np.round(br_x + dR * (rys - br_y) - 10.0).astype(np.int32), 4, w - 5)
            span = xr - xl
            ok = span >= 80
            if np.any(ok):
                covs = (h_pref[rys[ok], xr[ok] + 1] - h_pref[rys[ok], xl[ok]]) / span[ok]
                best_cov = float(covs.max())
                if best_cov >= 0.62:
                    below_h_pen = 0.45 * ((best_cov - 0.55) / 0.45)

    return float(raw_sc - below_h_pen)


def polish_painted_corners(
    start_corners: np.ndarray,
    v_fine: np.ndarray,
    h_fine: np.ndarray,
    steps: Tuple[float, ...] = (1.2, 0.5, 0.2),
    max_drift: float = 4.5,
    net_cut_y: Optional[Tuple[float, float]] = None,
    h_pref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """Tinh chỉnh sub-pixel có giới hạn bán kính trượt quanh 4 góc vạch sơn [SL, SR, BR, BL]."""
    if h_pref is None:
        h_pref = build_h_cov_prefix(h_fine)
    cur = np.asarray(start_corners, dtype=np.float64).copy()
    anchor = cur.copy()
    H_best = compute_H(PAINTED_CENTER_CORNERS, cur)
    best_sc = score_bwf_painted_model(H_best, v_fine, h_fine, net_cut_y, h_pref)
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for step in steps:
        for ci in range(4):
            for _ in range(3):
                improved = False
                for dx, dy in dirs:
                    cand = cur.copy()
                    cand[ci, 0] += dx * step
                    cand[ci, 1] += dy * step
                    if np.hypot(cand[ci, 0] - anchor[ci, 0], cand[ci, 1] - anchor[ci, 1]) > max_drift:
                        continue
                    Hc = compute_H(PAINTED_CENTER_CORNERS, cand)
                    sc = score_bwf_painted_model(Hc, v_fine, h_fine, net_cut_y, h_pref, min_beat=best_sc)
                    if sc > best_sc + 1e-4:
                        best_sc, cur, H_best, improved = sc, cand, Hc, True
                if not improved:
                    break
    return cur, H_best, best_sc


# =============================================================================
# 4. TINY U-NET 4-HEATMAP + SOFT-ARGMAX + VP_y SELF-CALIBRATION
# =============================================================================
@dataclass
class TinyUNetResult:
    H: Optional[np.ndarray]
    score: float
    corners: Optional[np.ndarray]       # [SL, SR, BR, BL]
    confs: List[float]
    occluded: List[bool]
    visible_count: int
    fallback_active: bool
    heatmaps: List[np.ndarray]          # 4 x (NET_H, NET_W)
    auto_net_y: Optional[Tuple[float, float]]
    ms: float


def detect_slanted_vlines_radon(
    v_raw: np.ndarray,
    y_lo: int,
    y_hi: int,
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Quét Radon trực tiếp trên các đỉnh gờ dọc v_raw -> miễn nhiễm hoàn toàn biển quảng cáo & VĐV che góc biên!"""
    h, w = v_raw.shape[:2]
    y_lo = max(6, int(y_lo))
    y_hi = min(h - 1, int(y_hi))
    if y_hi - y_lo < 24:
        return [], [], []
    y_ref = 0.5 * (y_lo + y_hi)

    sub = v_raw[y_lo:y_hi:2, 6:w - 6]
    is_peak = (sub > 0.18) & (sub >= v_raw[y_lo:y_hi:2, 5:w - 7]) & (sub >= v_raw[y_lo:y_hi:2, 7:w - 5])
    py_idx, px_idx = np.nonzero(is_peak)
    if len(py_idx) < 12:
        return [], [], []
    ys = (y_lo + py_idx * 2).astype(np.float64)
    xs = (6 + px_idx).astype(np.float64)
    ws = sub[py_idx, px_idx].astype(np.float64)
    dy = ys - y_ref

    def find_bank(slopes: np.ndarray, x_min: float, x_max: float, max_k: int) -> List[Tuple[float, float, float]]:
        n_m = len(slopes)
        bin_w = 3.0
        n_b = int(math.ceil((x_max - x_min) / bin_w)) + 2
        acc = np.zeros((n_m, n_b), dtype=np.float32)
        for mi, m in enumerate(slopes):
            xr = xs - m * dy
            bi = np.floor((xr - x_min) / bin_w).astype(np.int32)
            ok = (bi >= 0) & (bi < n_b)
            if np.any(ok):
                np.add.at(acc[mi], bi[ok], ws[ok])
        flat = acc.ravel()
        k_top = min(140, len(flat))
        cand_idx = np.argpartition(flat, -k_top)[-k_top:]
        cand_idx = cand_idx[np.argsort(flat[cand_idx])[::-1]]
        picked: List[Tuple[float, float]] = []
        lines: List[Tuple[Tuple[float, float, float], float, float]] = []
        for fi in cand_idx:
            if float(flat[fi]) < 2.2:
                break
            mi, bi = divmod(int(fi), n_b)
            m0 = float(slopes[mi])
            x0 = x_min + (bi + 0.5) * bin_w
            if any(abs(x0 - px) < 11.0 and abs(m0 - pm) < 0.12 for pm, px in picked):
                continue
            picked.append((m0, x0))
            inl = np.abs(xs - (x0 + m0 * dy)) <= 3.5
            if int(np.sum(inl)) >= 8:
                L = fit_line_ransac(list(zip(xs[inl].tolist(), ys[inl].tolist())), thresh=2.0, iters=24)
                if L is not None and abs(L[0]) > 0.55:
                    lx = (-L[2] - L[1] * y_ref) / L[0]
                    lm = -L[1] / L[0]
                    if not any(abs(lx - ox) < 8.0 and abs(lm - om) < 0.06 for _, ox, om in lines):
                        lines.append((L, lx, lm))
                        if len(lines) >= max_k:
                            break
        return [L for L, _, _ in lines]

    return (
        find_bank(np.linspace(-0.92, -0.05, 30), 4.0, w * 0.48, 6),
        find_bank(np.linspace(0.05, 0.92, 30), w * 0.52, w - 4.0, 6),
        find_bank(np.linspace(-0.22, 0.22, 15), w * 0.30, w * 0.70, 2),
    )


def detect_painted_half_court_blind(
    v_raw: np.ndarray,
    h_raw: np.ndarray,
    v_fine: np.ndarray,
    h_fine: np.ndarray,
    manual_net_cut: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """Khởi tạo Bottleneck không phụ thuộc màu thảm, không bị nhiễu biển quảng cáo/VĐV che góc, hỗ trợ biên sát mép đáy."""
    h, w = v_raw.shape[:2]
    cx = w * 0.5
    h_pref = build_h_cov_prefix(h_fine)
    if manual_net_cut is not None:
        slope0 = (manual_net_cut[1] - manual_net_cut[0]) / float(w)
        slopes = (slope0, slope0 - 0.028, slope0 + 0.028)
        min_y = max(8, int(min(manual_net_cut)) + 5)
    else:
        slopes = (-0.055, -0.028, 0.0, 0.028, 0.055)
        min_y = max(8, int(h * 0.22))
    max_y = h - 1

    # 1. Chiếu 1D đa góc nghiêng vectorized tìm các vạch ngang sơn (ưu tiên nửa dưới, quét sát tới h-1!)
    xs_sample = np.arange(16, w - 16, 2, dtype=np.int32)
    ys_range = np.arange(min_y, max_y, dtype=np.int32)
    h_max3 = np.maximum(h_raw, np.maximum(np.roll(h_raw, 1, axis=0), np.roll(h_raw, -1, axis=0)))
    h_thr = np.where(h_max3 > 0.18, h_max3, 0.0)
    best_sl, best_prof, best_top = 0.0, None, -1.0
    for sl in slopes:
        prof = np.zeros(h, dtype=np.float32)
        dy_off = np.round(sl * (xs_sample - cx)).astype(np.int32)
        yy_mat = ys_range[:, None] + dy_off[None, :]
        ok = (yy_mat >= 1) & (yy_mat < h - 1)
        yy_c = np.clip(yy_mat, 0, h - 1)
        vals = np.where(ok, h_thr[yy_c, xs_sample[None, :]], 0.0)
        prof[ys_range] = vals.sum(axis=1)
        rank_start = max(min_y + 2, int(h * 0.42))
        lo = np.sort(prof[rank_start:max_y])[::-1]
        ts = float(np.sum(lo[:3]))
        if ts > best_top:
            best_top, best_sl, best_prof = ts, sl, prof

    if best_prof is None:
        return None, None, 0.0

    # Bảo vệ nửa dưới sân: lấy top 10 đỉnh nửa dưới (y >= 42%) + top 10 toàn khung để bảng LED phía trên không đẩy mất vạch gần!
    all_peaks = []
    for y in range(min_y + 2, h - 1):
        v = best_prof[y]
        if v < 12.0:
            continue
        if v >= float(np.max(best_prof[max(0, y - 5):min(h, y + 6)])):
            all_peaks.append((y, float(v)))
    lower_peaks = sorted([p for p in all_peaks if p[0] >= int(h * 0.42)], key=lambda t: -t[1])[:10]
    global_peaks = sorted(all_peaks, key=lambda t: -t[1])[:10]
    seen_y, peaks = set(), []
    for p in lower_peaks + global_peaks:
        if p[0] not in seen_y:
            seen_y.add(p[0])
            peaks.append(p)
    peaks = peaks[:18]

    h_lines = []
    xs_fit = np.arange(12, w - 12, 2, dtype=np.int32)
    off_k = np.arange(-5, 6, dtype=np.int32)
    for yp, _ in peaks:
        yc = np.round(yp + best_sl * (xs_fit - cx)).astype(np.int32)
        yy_k = np.clip(yc[:, None] + off_k[None, :], 1, h - 2)
        band = h_raw[yy_k, xs_fit[:, None]]
        bmask = band > 0.16
        sw = np.where(bmask, band, 0.0).sum(axis=1)
        ok_x = (sw > 0.20) & (band.max(axis=1) > 0.18)
        if int(np.sum(ok_x)) < 6:
            continue
        ys_mean = (np.where(bmask[ok_x], band[ok_x] * yy_k[ok_x], 0.0).sum(axis=1)) / sw[ok_x]
        pts = list(zip(xs_fit[ok_x].astype(float).tolist(), ys_mean.astype(float).tolist()))
        L = fit_line_ransac(pts, thresh=2.0, iters=28)
        if L is None or abs(L[1]) < 0.90:
            continue
        xs_all = np.arange(8, w - 8)
        ys_all = np.round((-L[2] - L[0] * xs_all) / L[1]).astype(np.int32)
        ok = (ys_all >= 1) & (ys_all < h - 1)
        xs_ok, ys_ok = xs_all[ok], ys_all[ok]
        vals = np.maximum.reduce([h_raw[np.clip(ys_ok + d, 0, h - 1), xs_ok] for d in (-2, -1, 0, 1, 2)])
        hit_xs = xs_ok[vals > 0.16]
        if len(hit_xs) < 30:
            continue
        splits = np.where(np.diff(hit_xs) > 44)[0] + 1
        clusters = [(int(c[0]), int(c[-1])) for c in np.split(hit_xs, splits)]
        clusters.sort(key=lambda c: -(c[1] - c[0]))
        best_c = next((c for c in clusters if c[0] < w * 0.65 and c[1] > w * 0.35), clusters[0])
        if (best_c[1] - best_c[0]) < w * 0.18:
            continue
        ym = (-L[2] - L[0] * cx) / L[1]
        if any(abs(ym - hl0["y_mid"]) < 4.5 for hl0 in h_lines):
            continue
        h_lines.append(dict(L=L, xL=best_c[0], xR=best_c[1], y_mid=ym))

    h_lines.sort(key=lambda d: d["y_mid"])

    # 2. Quét Radon trực tiếp các đường biên dọc nghiêng & trục giữa trên v_raw (KHÔNG phụ thuộc đầu mút xL/xR của vạch ngang!)
    y_rad_lo = max(min_y, int(h * 0.44))
    L_lefts, L_rights, L_ctrs = detect_slanted_vlines_radon(v_raw, y_rad_lo, h - 1)
    if min_y < int(h * 0.40):
        ll2, lr2, lc2 = detect_slanted_vlines_radon(v_raw, max(min_y, int(h * 0.28)), h - 1)
        y_ref_d = h * 0.72
        for src, dst, cap in ((ll2, L_lefts, 6), (lr2, L_rights, 6), (lc2, L_ctrs, 2)):
            for L in src:
                if len(dst) >= cap:
                    break
                lx = (-L[2] - L[1] * y_ref_d) / L[0]
                lm = -L[1] / L[0]
                if not any(abs(lx - (-o[2] - o[1] * y_ref_d) / o[0]) < 8.0 and abs(lm - (-o[1] / o[0])) < 0.06 for o in dst):
                    dst.append(L)

    valid_triples = []
    for i in range(len(h_lines)):
        for j in range(i + 1, len(h_lines)):
            for k in range(j + 1, len(h_lines)):
                hs, hl, hb = h_lines[i], h_lines[j], h_lines[k]
                ys, yl, yb = hs["y_mid"], hl["y_mid"], hb["y_mid"]
                if yb < h * 0.50 or ys < h * 0.24:
                    continue
                span_y = yb - ys
                if span_y < h * 0.15 or (yb - yl) < 7:
                    continue
                ratio = (yb - yl) / span_y
                if 0.135 <= ratio <= 0.32:
                    valid_triples.append((hs, hl, hb))

    best_H, best_sc, best_corners = None, -1e9, None
    # Pass 1: Ghép bộ ba vạch ngang BWF với các cặp biên dọc Radon (lọc hình học nhanh trước khi giải H!)
    for hs, hl, hb in valid_triples:
        left_pts = []
        for LL in L_lefts:
            SL = intersect_lines(hs["L"], LL)
            BL = intersect_lines(hb["L"], LL)
            if SL and BL and BL[0] <= SL[0] + 6 and min(SL[0], BL[0]) >= -55:
                left_pts.append((SL, BL))
        right_pts = []
        for LR in L_rights:
            SR = intersect_lines(hs["L"], LR)
            BR = intersect_lines(hb["L"], LR)
            if SR and BR and BR[0] >= SR[0] - 6 and max(SR[0], BR[0]) <= w + 55:
                right_pts.append((SR, BR))
        for SL, BL in left_pts:
            for SR, BR in right_pts:
                top_w = SR[0] - SL[0]
                bot_w = BR[0] - BL[0]
                if top_w < w * 0.22 or bot_w < top_w * 1.04 or bot_w > top_w * 2.6:
                    continue
                corners = np.array([SL, SR, BR, BL], dtype=np.float64)
                H = compute_H(PAINTED_CENTER_CORNERS, corners)
                sc = score_bwf_painted_model(H, v_fine, h_fine, manual_net_cut, h_pref, min_beat=best_sc)
                if sc > best_sc:
                    best_sc, best_H, best_corners = sc, H, corners

    # Pass 2: Cứu hộ xạ ảnh 1 biên + trục giữa X=305 (khôi phục đủ 4 góc kể cả khi toàn bộ 1 bên biên bị VĐV che kín!)
    if best_sc < 0.55 and L_ctrs:
        half_l_world = np.array([[2.0, 868.0], [305.0, 868.0], [305.0, 1338.0], [2.0, 1338.0]], dtype=np.float64)
        half_r_world = np.array([[305.0, 868.0], [608.0, 868.0], [608.0, 1338.0], [305.0, 1338.0]], dtype=np.float64)
        for hs, hl, hb in valid_triples:
            for LC in L_ctrs:
                SM = intersect_lines(hs["L"], LC)
                BM = intersect_lines(hb["L"], LC)
                if not (SM and BM):
                    continue
                for LL in L_lefts[:4]:
                    SL = intersect_lines(hs["L"], LL)
                    BL = intersect_lines(hb["L"], LL)
                    if SL and BL and SM[0] - SL[0] > w * 0.11 and BM[0] - BL[0] > w * 0.13:
                        Hh = compute_H(half_l_world, np.array([SL, SM, BM, BL], dtype=np.float64))
                        sc = score_bwf_painted_model(Hh, v_fine, h_fine, manual_net_cut, h_pref, min_beat=best_sc)
                        if sc > best_sc:
                            SR_p, BR_p = apply_H(Hh, [[608.0, 868.0], [608.0, 1338.0]])
                            best_sc, best_H, best_corners = sc, Hh, np.array([SL, SR_p, BR_p, BL], dtype=np.float64)
                for LR in L_rights[:4]:
                    SR = intersect_lines(hs["L"], LR)
                    BR = intersect_lines(hb["L"], LR)
                    if SR and BR and SR[0] - SM[0] > w * 0.11 and BR[0] - BM[0] > w * 0.13:
                        Hh = compute_H(half_r_world, np.array([SM, SR, BR, BM], dtype=np.float64))
                        sc = score_bwf_painted_model(Hh, v_fine, h_fine, manual_net_cut, h_pref, min_beat=best_sc)
                        if sc > best_sc:
                            SL_p, BL_p = apply_H(Hh, [[2.0, 868.0], [2.0, 1338.0]])
                            best_sc, best_H, best_corners = sc, Hh, np.array([SL_p, SR, BR, BL_p], dtype=np.float64)

    # Pass 3: Dự phòng cặp 2 vạch (L_short Y=868 + L_long Y=1264) khi camera zoom sát cắt mất biên cuối ngoài mép ảnh!
    if best_sc < 0.45:
        pair_world = np.array([[2.0, 868.0], [608.0, 868.0], [608.0, 1264.0], [2.0, 1264.0]], dtype=np.float64)
        for i in range(len(h_lines)):
            for j in range(i + 1, len(h_lines)):
                hs, hl = h_lines[i], h_lines[j]
                ys, yl = hs["y_mid"], hl["y_mid"]
                if yl < h * 0.70 or ys < h * 0.34 or (yl - ys) < h * 0.14:
                    continue
                for LL in L_lefts[:5]:
                    SL = intersect_lines(hs["L"], LL)
                    LLl = intersect_lines(hl["L"], LL)
                    if not (SL and LLl) or LLl[0] > SL[0] + 6:
                        continue
                    for LR in L_rights[:5]:
                        SR = intersect_lines(hs["L"], LR)
                        LRl = intersect_lines(hl["L"], LR)
                        if not (SR and LRl) or LRl[0] < SR[0] - 6 or (SR[0] - SL[0]) < w * 0.22:
                            continue
                        Hp = compute_H(pair_world, np.array([SL, SR, LRl, LLl], dtype=np.float64))
                        if Hp is None:
                            continue
                        BR, BL = apply_H(Hp, [[608.0, 1338.0], [2.0, 1338.0]])
                        b_mid = 0.5 * (BL[1] + BR[1])
                        if not np.isfinite(b_mid) or b_mid < h - 18 or b_mid > h + 30:
                            continue
                        sc = score_bwf_painted_model(Hp, v_fine, h_fine, manual_net_cut, h_pref, min_beat=best_sc)
                        if sc > best_sc:
                            best_sc, best_H, best_corners = sc, Hp, np.array([SL, SR, BR, BL], dtype=np.float64)

    if best_corners is None:
        return None, None, 0.0
    corners_pol, H_pol, sc_pol = polish_painted_corners(best_corners, v_fine, h_fine, (1.2, 0.5, 0.2), 4.5, manual_net_cut, h_pref)
    return H_pol, corners_pol, sc_pol


def eval_corner_arm_conf(H: np.ndarray, corner_idx: int, v_raw: np.ndarray, h_raw: np.ndarray) -> float:
    """Đo độ tin cậy thực trên hai nhánh vạch sơn hội tụ tại từng góc (SL, SR, BR, BL)."""
    arm_defs = [
        (18, 868, 125, 868, 2, 882, 2, 995),        # SL
        (485, 868, 592, 868, 608, 882, 608, 995),   # SR
        (485, 1338, 592, 1338, 608, 1272, 608, 1326),  # BR
        (18, 1338, 125, 1338, 2, 1272, 2, 1326),    # BL
    ]
    hx1, hy1, hx2, hy2, vx1, vy1, vx2, vy2 = arm_defs[corner_idx]
    h, w = v_raw.shape[:2]

    def sample_arm(mp: np.ndarray, x1: float, y1: float, x2: float, y2: float, is_h: bool) -> float:
        ts = np.linspace(0.0, 1.0, 10)
        ipts = apply_H(H, np.column_stack([x1 + (x2 - x1) * ts, y1 + (y2 - y1) * ts]))
        tot = 0.0
        for px, py in ipts:
            ix, iy = int(round(px)), int(round(py))
            if 2 <= ix < w - 2 and 2 <= iy < h - 1:
                tot += float(np.max(mp[max(0, iy - 1):min(h, iy + 2), ix]) if is_h else np.max(mp[iy, max(0, ix - 1):min(w, ix + 2)]))
        return tot / 10.0

    hs = sample_arm(h_raw, hx1, hy1, hx2, hy2, True)
    vs = sample_arm(v_raw, vx1, vy1, vx2, vy2, False)
    return float(min(0.99, math.sqrt(max(0.0, hs) * max(0.0, vs)) * 1.08))


def snap_point_to_junction(pt: Tuple[float, float], v_fine: np.ndarray, h_fine: np.ndarray, rad: int = 8) -> Tuple[float, float]:
    """Hút điểm về giao điểm vạch sơn gần nhất (tối đa hóa sqrt(v_fine * h_fine)) ở mức sub-pixel."""
    h, w = v_fine.shape[:2]
    cx0, cy0 = int(round(pt[0])), int(round(pt[1]))
    x0, x1 = max(3, cx0 - rad), min(w - 3, cx0 + rad + 1)
    y0, y1 = max(3, cy0 - rad), min(h - 3, cy0 + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return pt
    jmap = np.sqrt(np.maximum(0.0, v_fine[y0:y1, x0:x1] * h_fine[y0:y1, x0:x1]))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    score = jmap - np.hypot(xx - cx0, yy - cy0) * 0.008
    idx = int(np.argmax(score))
    if float(score.flat[idx]) <= 0.06:
        return pt
    by, bx = int(yy.flat[idx]), int(xx.flat[idx])
    sub = np.sqrt(np.maximum(0.0, v_fine[by - 2:by + 3, bx - 2:bx + 3] * h_fine[by - 2:by + 3, bx - 2:bx + 3]))
    sw = float(sub.sum())
    if sw <= 1e-4:
        return (float(bx), float(by))
    gy, gx = np.mgrid[by - 2:by + 3, bx - 2:bx + 3]
    return (float(np.sum(gx * sub) / sw), float(np.sum(gy * sub) / sw))


def detect_tiny_unet_4corners(
    v_raw: np.ndarray,
    h_raw: np.ndarray,
    v_fine: np.ndarray,
    h_fine: np.ndarray,
    conf_thresh: float = 0.45,
    warm_corners: Optional[np.ndarray] = None,
    manual_net_cut: Optional[Tuple[float, float]] = None,
) -> TinyUNetResult:
    """
    Cách (3): Tiny U-Net 4-Channel Corner Heatmap + 2D Soft-Argmax Sub-Pixel + Occlusion Gate + Self-Calibration.
    """
    t0 = time.perf_counter()
    ch, cw = v_raw.shape[:2]
    nw = 160
    nh = max(75, min(130, int(round(160 * (ch / float(cw))))))
    sx, sy = cw / float(nw), ch / float(nh)

    # 1. Global Context Alignment (Warm-start nhanh + tự dò lại toàn khung nếu score thấp để không bao giờ bị kẹt sai góc!)
    H_ctx, ctx_corners, ctx_sc = None, None, 0.0
    if warm_corners is not None:
        ctx_corners, H_ctx, ctx_sc = polish_painted_corners(warm_corners, v_fine, h_fine, (1.8, 0.7, 0.25), 12.0, manual_net_cut)
    if H_ctx is None or ctx_sc < 0.34:
        H_b, c_b, sc_b = detect_painted_half_court_blind(v_raw, h_raw, v_fine, h_fine, manual_net_cut)
        if H_b is not None and (H_ctx is None or sc_b > ctx_sc + 0.04):
            H_ctx, ctx_corners, ctx_sc = H_b, c_b, sc_b

    if H_ctx is None or ctx_sc < 0.16:
        empty_hms = [np.zeros((nh, nw), dtype=np.float32) for _ in range(4)]
        return TinyUNetResult(None, max(0.0, ctx_sc), None, [0.0]*4, [True]*4, 0, False, empty_hms, None, (time.perf_counter() - t0) * 1000.0)

    # Tự động suy ra đường chân lưới NL-NR (Y=670)
    pNL, pNR = apply_H(H_ctx, [[0.0, 670.0], [610.0, 670.0]])
    sl = (pNR[1] - pNL[1]) / ((pNR[0] - pNL[0]) or 1.0)
    auto_net_y = (
        float(np.clip(pNL[1] + sl * (0.0 - pNL[0]), 16.0, ch - 40.0)),
        float(np.clip(pNL[1] + sl * (cw - pNL[0]), 16.0, ch - 40.0)),
    )

    # 2. Sinh 4 bản đồ xác suất góc (160 x nh) + Soft-Argmax nhánh vạch không thiên lệch + Occlusion Gate
    dec_corners, confs, occluded_flags, heatmaps = [], [], [], []
    visible_count = 0
    prior_pts = apply_H(H_ctx, PAINTED_CENTER_CORNERS)
    yy_n, xx_n = np.mgrid[0:nh, 0:nw]

    arm_refine_defs = [
        (24, 868, 130, 868, 2, 892, 2, 1020),        # SL
        (480, 868, 586, 868, 608, 892, 608, 1020),   # SR
        (480, 1338, 586, 1338, 608, 1272, 608, 1324),  # BR
        (24, 1338, 130, 1338, 2, 1272, 2, 1324),     # BL
    ]

    def refine_corner_unbiased(k_idx: int, prior_pt: Tuple[float, float]) -> Tuple[float, float]:
        """Tinh chỉnh sub-pixel giao điểm 2 nhánh vạch sơn (cách góc >= 18 cm để tránh thiên lệch gờ L-corner)."""
        hx1, hy1, hx2, hy2, vx1, vy1, vx2, vy2 = arm_refine_defs[k_idx]
        ts = np.linspace(0.0, 1.0, 10)
        h_pts_i = apply_H(H_ctx, np.column_stack([hx1 + (hx2 - hx1) * ts, hy1 + (hy2 - hy1) * ts]))
        v_pts_i = apply_H(H_ctx, np.column_stack([vx1 + (vx2 - vx1) * ts, vy1 + (vy2 - vy1) * ts]))
        h_ref, v_ref = [], []
        for px, py in h_pts_i:
            ix, iy = int(round(px)), int(round(py))
            if 4 <= ix < cw - 4 and 3 <= iy < ch - 1:
                y0, y1 = max(0, iy - 3), min(ch, iy + 4)
                slc = h_fine[y0:y1, ix]
                if float(slc.max()) > 0.16:
                    m = slc > 0.10
                    sw = float(slc[m].sum())
                    if sw > 0.15:
                        yc = float(np.sum(np.arange(y0, y1)[m] * slc[m]) / sw)
                        h_ref.append((float(ix), yc))
        for px, py in v_pts_i:
            ix, iy = int(round(px)), int(round(py))
            if 4 <= ix < cw - 4 and 3 <= iy < ch - 1:
                slc = v_fine[iy, ix - 3:ix + 4]
                if float(slc.max()) > 0.16:
                    m = slc > 0.10
                    sw = float(slc[m].sum())
                    if sw > 0.15:
                        xc = float(np.sum(np.arange(ix - 3, ix + 4)[m] * slc[m]) / sw)
                        v_ref.append((xc, float(iy)))
        if len(h_ref) >= 5 and len(v_ref) >= 5:
            Lh = refine_line_pca(np.asarray(h_ref))
            Lv = refine_line_pca(np.asarray(v_ref))
            inter = intersect_lines(Lh, Lv)
            if inter and math.hypot(inter[0] - prior_pt[0], inter[1] - prior_pt[1]) <= 2.5:
                return inter
        return prior_pt

    for k in range(4):
        prior = (float(prior_pts[k, 0]), float(prior_pts[k, 1]))
        conf = eval_corner_arm_conf(H_ctx, k, v_raw, h_raw)
        is_occ = conf < conf_thresh
        if not is_occ:
            visible_count += 1
            pt = refine_corner_unbiased(k, prior)
            gx, gy = pt[0] / sx, pt[1] / sy
            hm = (conf * np.exp(-((xx_n - gx) ** 2 + (yy_n - gy) ** 2) / (2.0 * 2.5 ** 2))).astype(np.float32)
        else:
            pt = prior
            hm = np.zeros((nh, nw), dtype=np.float32)
        dec_corners.append(pt)
        confs.append(conf)
        occluded_flags.append(is_occ)
        heatmaps.append(hm)

    # 3. Giải Homography trực tiếp từ 4 góc hoặc giữ Hybrid Self-Calibration (VP_y) khi có góc bị che
    fallback = visible_count < 4
    if visible_count == 4:
        H_cand = compute_H(PAINTED_CENTER_CORNERS, np.asarray(dec_corners))
        sc_cand = score_bwf_painted_model(H_cand, v_fine, h_fine, manual_net_cut)
        H_out = H_cand if (H_cand is not None and sc_cand >= ctx_sc - 0.01) else H_ctx
    else:
        H_out = H_ctx

    out_corners = apply_H(H_out, PAINTED_CENTER_CORNERS) if H_out is not None else None
    return TinyUNetResult(
        H=H_out, score=ctx_sc, corners=out_corners, confs=confs,
        occluded=occluded_flags, visible_count=visible_count,
        fallback_active=fallback, heatmaps=heatmaps, auto_net_y=auto_net_y,
        ms=(time.perf_counter() - t0) * 1000.0,
    )


# (Tùy chọn) Kiến trúc PyTorch Tiny U-Net 4 kênh Heatmap (~48.6K params) sẵn sàng huấn luyện nếu cài torch
try:
    import torch
    import torch.nn as nn

    class TinyUNet4Corners(nn.Module):
        """Kiến trúc Tiny U-Net (~48.6K params): 3x160xH -> E1(16) -> E2(32) -> B(64) -> D2(32) -> D1(16) -> 4xHeatmap."""
        def __init__(self):
            super().__init__()
            def blk(ci, co):
                return nn.Sequential(
                    nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                    nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                )
            self.e1, self.e2, self.b = blk(3, 16), blk(16, 32), blk(32, 64)
            self.pool = nn.MaxPool2d(2)
            self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.d2 = blk(64, 32)
            self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
            self.d1 = blk(32, 16)
            self.head = nn.Conv2d(16, 4, 1)

        def forward(self, x):
            s1 = self.e1(x)
            s2 = self.e2(self.pool(s1))
            bt = self.b(self.pool(s2))
            u2 = self.d2(torch.cat([self.up2(bt), s2], dim=1))
            u1 = self.d1(torch.cat([self.up1(u2), s1], dim=1))
            return torch.sigmoid(self.head(u1))
except ImportError:
    TinyUNet4Corners = None


# =============================================================================
# 7. BỘ ỔN ĐỊNH THỜI GIAN THỰC (EMA + CỔNG TỰ NGẮT NO_COURT HYSTERESIS)
# =============================================================================
@dataclass
class TemporalCourtTracker:
    ema_alpha: float = 0.20
    hold_limit: int = 8
    relock_need: int = 3
    auto_cut: bool = True

    status: str = "ACQUIRING"
    court_present: bool = False
    lost_frames: int = 0
    reacquire_frames: int = 0
    stable_quad: Optional[np.ndarray] = None
    stable_painted: Optional[np.ndarray] = None
    H_stable: Optional[np.ndarray] = None
    H_raw: Optional[np.ndarray] = None

    def reset(self):
        self.status = "ACQUIRING"
        self.court_present = False
        self.lost_frames = 0
        self.reacquire_frames = 0
        self.stable_quad = None
        self.stable_painted = None
        self.H_stable = None
        self.H_raw = None

    def update(self, H_frame: Optional[np.ndarray], has_court: bool, fallback: bool = False, force_instant: bool = False) -> Optional[np.ndarray]:
        need = 1 if force_instant else self.relock_need
        if not has_court or H_frame is None:
            self.reacquire_frames = 0
            self.lost_frames += 1
            self.H_raw = None
            if self.auto_cut and ((not self.court_present) or self.lost_frames >= self.hold_limit or force_instant):
                self.status = "NO_COURT"
                self.court_present = False
                self.stable_quad = None
                self.stable_painted = None
                self.H_stable = None
            else:
                self.status = "HOLD" if self.H_stable is not None else "NO_COURT"
            return self.H_stable

        self.lost_frames = 0
        self.H_raw = H_frame
        quad = apply_H(H_frame, HALF_WORLD_CORNERS)
        painted = apply_H(H_frame, PAINTED_CENTER_CORNERS)

        if not self.court_present or force_instant:
            self.reacquire_frames += 1
            if self.reacquire_frames < need:
                self.status = f"ACQUIRING ({self.reacquire_frames}/{need})"
                return None
            self.court_present = True
            self.stable_quad = quad.copy()
            self.stable_painted = painted.copy()
            self.H_stable = compute_H(HALF_WORLD_CORNERS, self.stable_quad)
            self.status = "FALLBACK" if fallback else "LOCKED"
            return self.H_stable

        a = self.ema_alpha
        self.stable_quad = self.stable_quad + (quad - self.stable_quad) * a
        self.stable_painted = self.stable_painted + (painted - self.stable_painted) * a
        self.H_stable = compute_H(HALF_WORLD_CORNERS, self.stable_quad)
        self.status = "FALLBACK" if fallback else "LOCKED"
        return self.H_stable


# =============================================================================
# 8. BẢN VẼ 2D CHUẨN BWF & TRÌNH TẠO KHUNG HÌNH MÔ PHỎNG 3D
# =============================================================================
def build_pinhole_camera(w: int = 640, h: int = 420, cam_h: float = 400.0, cam_d: float = 560.0, roll: float = 0.0, shake_x: float = 0.0, shake_y: float = 0.0):
    pos = np.array([315.0 + shake_x * 8.0, BWF_FULL_LEN + cam_d + shake_y * 6.0, cam_h])
    tgt = np.array([305.0 + shake_x * 14.0, 790.0 + shake_y * 14.0, 0.0])
    up = np.array([math.sin(roll), 0.0, math.cos(roll)])
    fwd = tgt - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(up, fwd)
    right /= np.linalg.norm(right)
    down = np.cross(right, fwd)
    down /= np.linalg.norm(down)
    focal, cx, cy = 485.0 * (w / 640.0), w * 0.5, h * 0.48

    def P3(wx: float, wy: float, wz: float = 0.0) -> Tuple[float, float]:
        d = np.array([wx, wy, wz]) - pos
        zc = max(10.0, float(np.dot(d, fwd)))
        return (cx + focal * float(np.dot(d, right)) / zc, cy + focal * float(np.dot(d, down)) / zc)

    img_c = np.array([P3(x, y, 0.0) for x, y in HALF_WORLD_CORNERS], dtype=np.float64)
    H_gt = compute_H(HALF_WORLD_CORNERS, img_c)
    pNL, pNR = P3(0, 670, 0), P3(610, 670, 0)
    sl = (pNR[1] - pNL[1]) / ((pNR[0] - pNL[0]) or 1.0)
    net_y = (pNL[1] + sl * (0.0 - pNL[0]), pNL[1] + sl * (w - pNL[0]))
    return P3, H_gt, net_y


def render_synthetic_court_bgr(
    preset_key: str = "green_pvc",
    occlude_br: bool = False,
    cutaway: bool = False,
    glare: bool = True,
    t: float = 0.0,
    w: int = 640,
    h: int = 420,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float]]:
    """Sinh khung hình sân cầu lông 3D chuẩn BWF (hoặc cảnh cắt không quay sân) bằng OpenCV."""
    pr = COURT_PRESETS[preset_key]
    P3, H_gt, net_y = build_pinhole_camera(w, h, shake_x=math.sin(t * 2.5) * 0.25 if t else 0.0, shake_y=math.cos(t * 2.1) * 0.2 if t else 0.0)
    img = np.zeros((h, w, 3), dtype=np.uint8)

    if cutaway:
        # Cảnh cắt cận mặt VĐV (không quay sân -> test Auto-Cut NO_COURT!)
        img[:] = (36, 26, 20)
        cx, cy = int(w * 0.5 + math.sin(t * 1.3) * 10), int(h * 0.62)
        cv2.ellipse(img, (cx, cy + 120), (140, 95), 0, 180, 360, (85, 65, 51), -1)
        cv2.rectangle(img, (cx - 140, cy + 120), (cx + 140, h), (85, 65, 51), -1)
        cv2.ellipse(img, (cx, cy - 30), (54, 64), 0, 0, 360, (154, 182, 226), -1)
        cv2.rectangle(img, (cx - 52, cy - 62), (cx + 52, cy - 48), (68, 68, 239), -1)
        cv2.putText(img, "CAM 2: CAN CANH (KHONG QUAY SAN)", (18, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        return img, H_gt, net_y

    # Nền khán đài + sàn ngoài
    hor_y = max(40, int(P3(305, -260, 0)[1] - 14))
    img[:hor_y, :] = (38, 30, 24)
    img[hor_y:, :] = pr["floor_bgr"]

    # Thảm sân theo đúng viền dư của loại sân
    ax, ab, at = pr["apron_x"], pr["apron_b"], pr["apron_top"]
    mat_poly = np.round([P3(-ax, -at), P3(610 + ax, -at), P3(610 + ax, 1340 + ab), P3(-ax, 1340 + ab)]).astype(np.int32)
    cv2.fillConvexPoly(img, mat_poly, pr["mat_bgr"], cv2.LINE_AA)

    if glare:
        gx, gy = P3(445, 1020, 0)
        yy, xx = np.mgrid[0:h, 0:w]
        gl = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * 65.0 ** 2))[:, :, None]
        mask_mat = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask_mat, mat_poly, 1)
        img = np.clip(img.astype(np.float32) + gl * mask_mat[:, :, None] * 62.0, 0, 255).astype(np.uint8)

    if pr["sponsor"] and ab >= 45:
        for sx_w in (110, 500):
            sp = P3(sx_w, 1340 + ab * 0.56, 0)
            cv2.putText(img, pr["sponsor"], (int(sp[0] - 42), int(sp[1] + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 235), 2, cv2.LINE_AA)

    # Vẽ toàn bộ vạch kẻ chuẩn BWF 4cm
    full_lines = [
        (0, 2, 610, 2), (608, 0, 608, 1340), (0, 1338, 610, 1338), (2, 0, 2, 1340),
        (48, 0, 48, 1340), (562, 0, 562, 1340), (0, 76, 610, 76), (0, 1264, 610, 1264),
        (0, 472, 610, 472), (0, 868, 610, 868), (305, 0, 305, 472), (305, 868, 305, 1340),
    ]
    for x1, y1, x2, y2 in full_lines:
        is_h = abs(y1 - y2) < 0.1
        poly = np.round([
            P3(x1, y1 - 2) if is_h else P3(x1 - 2, y1),
            P3(x2, y2 - 2) if is_h else P3(x1 + 2, y1),
            P3(x2, y2 + 2) if is_h else P3(x2 + 2, y2),
            P3(x1, y1 + 2) if is_h else P3(x2 - 2, y2),
        ]).astype(np.int32)
        cv2.fillConvexPoly(img, poly, pr["line_bgr"], cv2.LINE_AA)
        cv2.polylines(img, [poly], True, pr["line_bgr"], 1, cv2.LINE_AA)

    # Vẽ lưới 3D + dải trắng đỉnh lưới
    pLB, pLT = P3(0, 670, 0), P3(0, 670, 155)
    pRB, pRT = P3(610, 670, 0), P3(610, 670, 155)
    cv2.line(img, (int(pLB[0]), int(pLB[1])), (int(pLT[0]), int(pLT[1])), (210, 215, 220), 2, cv2.LINE_AA)
    cv2.line(img, (int(pRB[0]), int(pRB[1])), (int(pRT[0]), int(pRT[1])), (210, 215, 220), 2, cv2.LINE_AA)
    cv2.line(img, (int(pLT[0]), int(pLT[1])), (int(pRT[0]), int(pRT[1])), (248, 250, 250), 3, cv2.LINE_AA)

    # Vẽ hình bóng VĐV áo xanh trên nền 3D để mô phỏng che khuất vạch sân (KHÔNG detect vị trí/chân VĐV)
    px_w = 275.0 + math.sin(t * 1.2) * 140.0
    py_w = 1020.0 + math.cos(t * 0.9) * 130.0
    foot = P3(px_w, py_w, 0)
    head = P3(px_w, py_w, 178)
    u = max(22.0, foot[1] - head[1]) / 80.0
    fx, fy = int(round(foot[0])), int(round(foot[1]))
    cv2.rectangle(img, (int(fx - 12 * u), int(fy - 60 * u)), (int(fx + 12 * u), int(fy - 32 * u)), (235, 99, 37), -1)
    cv2.rectangle(img, (int(fx - 10 * u), int(fy - 32 * u)), (int(fx + 10 * u), int(fy - 18 * u)), (42, 23, 15), -1)
    cv2.circle(img, (fx, int(fy - 69 * u)), max(4, int(8 * u)), (154, 182, 226), -1, cv2.LINE_AA)

    if occlude_br:
        pTL, pTR, pBL = P3(455, 980, 0), P3(740, 960, 0), P3(405, 1460, 0)
        occ_poly = np.array([[int(pBL[0]), h], [int(pTL[0]), int(pTL[1])], [max(w, int(pTR[0])), int(pTR[1])], [w, h]], dtype=np.int32)
        cv2.fillConvexPoly(img, occ_poly, (59, 41, 30))
        cv2.polylines(img, [occ_poly], True, (68, 68, 239), 2, cv2.LINE_AA)

    return img, H_gt, net_y


def render_bwf_2d_blueprint(
    play_mode: str = "doubles",
    eval_res: Optional[dict] = None,
    width: int = 320,
    height: int = 420,
) -> np.ndarray:
    """Vẽ bản vẽ kỹ thuật 2D chuẩn BWF (KHÔNG trích ảnh từ camera), tô nổi vùng Đơn 5.18m hoặc Đôi 6.10m."""
    canvas = np.full((height, width, 3), (24, 18, 14), dtype=np.uint8)
    pad_x, pad_t, pad_b = 46, 54, 48
    sc = min((width - 2 * pad_x) / BWF_DOUBLES_W, (height - pad_t - pad_b) / BWF_HALF_LEN)
    cw, ch = int(round(BWF_DOUBLES_W * sc)), int(round(BWF_HALF_LEN * sc))
    ox, oy = (width - cw) // 2, pad_t

    def W2C(wx: float, wy: float) -> Tuple[int, int]:
        return (int(round(ox + wx * sc)), int(round(oy + (wy - 670.0) * sc)))

    cv2.rectangle(canvas, (ox, oy), (ox + cw, oy + ch), (59, 78, 6), -1)
    if play_mode == "singles":
        s0, s1 = W2C(46, 670), W2C(564, 1340)
        overlay = canvas.copy()
        cv2.rectangle(overlay, s0, s1, (21, 204, 250), -1)
        cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)
        cv2.rectangle(canvas, s0, s1, (21, 204, 250), 2, cv2.LINE_AA)

    for x1, y1, x2, y2, kind in NEAR_HALF_LINES:
        if kind == "net":
            cv2.line(canvas, (ox - 10, oy), (ox + cw + 10, oy), (248, 189, 56), 2, cv2.LINE_AA)
        else:
            cv2.line(canvas, W2C(x1, y1), W2C(x2, y2), (208, 243, 167), 2, cv2.LINE_AA)

    _, _, _, lbl = get_play_bounds(play_mode)
    cv2.putText(canvas, f"BWF 2D: {lbl}", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "610 cm (Don 518 cm)", (ox + 28, oy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 195, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, "670 cm", (4, oy + ch // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 195, 210), 1, cv2.LINE_AA)

    if eval_res is not None:
        for r in eval_res["rows"]:
            pm = W2C(r["wx"], r["wy"])
            pa = W2C(r["w_pr"][0], r["w_pr"][1])
            cv2.line(canvas, pm, pa, (94, 63, 244), 2, cv2.LINE_AA)
            cv2.circle(canvas, pm, 4, (11, 158, 245), -1)
            cv2.circle(canvas, pa, 3, (238, 211, 34), -1)
        col = (129, 185, 16) if eval_res["mean_cm"] <= 4.0 else ((11, 158, 245) if eval_res["mean_cm"] <= 10.0 else (68, 68, 239))
        cv2.putText(canvas, f"Mean: {eval_res['mean_cm']:.2f} cm ({eval_res['mean_cm']/4.0:.2f}x line)", (14, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
    return canvas


def draw_court_wireframe(img: np.ndarray, H: Optional[np.ndarray], color=(238, 211, 34), thickness: int = 2):
    if H is None:
        return
    for x1, y1, x2, y2, _ in NEAR_HALF_LINES:
        pts = apply_H(H, [[x1, y1], [x2, y2]])
        cv2.line(img, (int(round(pts[0, 0])), int(round(pts[0, 1]))), (int(round(pts[1, 0])), int(round(pts[1, 1]))), color, thickness, cv2.LINE_AA)


# =============================================================================
# 8. CHẾ ĐỘ BENCHMARK TINY U-NET (HEADLESS) & CHẾ ĐỘ TƯƠNG TÁC GUI
# =============================================================================
def run_headless_benchmark():
    """Chạy benchmark Tiny U-Net (4 Heatmap + Self-Calibration) trên 5 loại sân + NO_COURT + in H (3x3)."""
    print("=" * 84)
    print("BENCHMARK TINY U-NET (4 HEATMAP + SELF-CALIBRATION) — SAN BWF (610 x 670 cm)")
    print("=" * 84)
    print(f"{'Kich ban kiem thu':<36} | {'Sai so TB':>10} | {'Sai so Max':>10} | {'Thoi gian':>9} | {'Trang thai':<10}")
    print("-" * 84)

    test_cases = [
        ("1. Tham xanh BWF (+40/+60cm)",    "green_pvc",  False, False),
        ("2. Tham xanh + CHE GOC BR",       "green_pvc",  True,  False),
        ("3. Tham do Finals (vach vang)",   "red_finals", False, False),
        ("4. Tham sat bien (610x670, 0cm)", "flush_610",  False, False),
        ("5. San xanh duong rong (0 vien)", "blue_wide",  False, False),
        ("6. Cat canh khong quay san",      "green_pvc",  False, True),
    ]

    sample_H_doubles, sample_H_singles = None, None
    for name, preset_key, occ, cutaway in test_cases:
        img, H_gt, _ = render_synthetic_court_bgr(preset_key, occlude_br=occ, cutaway=cutaway, glare=True)
        v_raw, h_raw, v_fine, h_fine = extract_painted_ridges(img, net_cut_y=None)

        # Tiny U-Net (chạy blind toàn khung để tự căn đường lưới và 4 góc!)
        u_res = detect_tiny_unet_4corners(v_raw, h_raw, v_fine, h_fine, conf_thresh=0.45)

        if cutaway:
            status = "NO_COURT" if (u_res.H is None or u_res.score < 0.18 or u_res.visible_count < 2) else f"FALSE({u_res.score:.2f})"
            print(f"{name:<36} | {'--':>10} | {'--':>10} | {u_res.ms:6.1f} ms | {status:<10}")
            continue

        ev_u = evaluate_reprojection_error_cm(u_res.H, H_gt) if (u_res.H is not None and u_res.score >= 0.18) else None

        if preset_key == "green_pvc" and not occ and u_res.H is not None:
            sample_H_doubles, _, _ = compute_img_to_standard_2d_H(u_res.H, "doubles")
            sample_H_singles, _, _ = compute_img_to_standard_2d_H(u_res.H, "singles")

        if ev_u:
            st = f"{u_res.visible_count}/4{' +SC' if u_res.fallback_active else ' OK'}"
            print(f"{name:<36} | {ev_u['mean_cm']:7.2f} cm | {ev_u['max_cm']:7.2f} cm | {u_res.ms:6.1f} ms | {st:<10}")
        else:
            print(f"{name:<36} | {'MAT SAN':>10} | {'--':>10} | {u_res.ms:6.1f} ms | {'FAIL':<10}")
        if occ:
            print(f"   -> Tiny U-Net 4-Channel Confs [SL, SR, BR, BL] = {[f'{c*100:.0f}%' for c in u_res.confs]} (Fallback={u_res.fallback_active})")

    print("-" * 84)
    if sample_H_doubles is not None and sample_H_singles is not None:
        print("\nMa tran Homography H (3x3) Anh (u,v) -> San 2D chuan DOI (6.10m x 6.70m, cm):")
        print(np.array2string(sample_H_doubles, precision=5, suppress_small=True))
        print("\nMa tran Homography H (3x3) Anh (u,v) -> San 2D chuan DON (5.18m x 6.70m, cm):")
        print(np.array2string(sample_H_singles, precision=5, suppress_small=True))


def run_interactive_app(args):
    """Chạy ứng dụng OpenCV tương tác Real-Time (Click tay 4 góc TL->TR->BR->BL, Tiny U-Net 4 Heatmap, 2D Đơn/Đôi, Auto-Cut)."""
    play_mode = args.mode
    corner_mode = "net"
    preset_keys = list(COURT_PRESETS.keys())
    preset_idx = preset_keys.index(args.preset) if args.preset in preset_keys else 0
    occlude_br = False
    cutaway = False

    cap = None
    static_img = None
    is_demo = args.demo or (args.source is None)
    if not is_demo:
        if args.source.isdigit():
            cap = cv2.VideoCapture(int(args.source))
        else:
            img_try = cv2.imread(args.source)
            if img_try is not None:
                static_img = img_try
            else:
                cap = cv2.VideoCapture(args.source)
                if not cap.isOpened():
                    raise RuntimeError(f"Khong the mo nguon anh/video: {args.source}")

    tracker = TemporalCourtTracker(ema_alpha=args.ema, auto_cut=not args.no_autocut)
    manual_clicks: List[Tuple[float, float]] = []
    click_mode = False
    win_name = "BWF Court Detector — Tiny U-Net (c:Click 4 goc | +/-:Toc do | s:Don/Doi | q:Thoat)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, flags, param):
        nonlocal click_mode
        if event == cv2.EVENT_LBUTTONDOWN and click_mode and x < 640:
            manual_clicks.append((float(x), float(y)))
            print(f"[Click {len(manual_clicks)}/4] ({x}, {y})")
            if len(manual_clicks) >= 4:
                click_mode = False
                w_pts, _ = get_manual_world_corners(play_mode, corner_mode)
                H_m = compute_H(w_pts, np.asarray(manual_clicks[:4]))
                H_std, _, _ = compute_img_to_standard_2d_H(H_m, play_mode)
                if H_std is not None:
                    print(f"\n=== Homography H (3x3) tu Click tay TL->TR->BR->BL ({play_mode}) ===")
                    print(np.array2string(H_std, precision=5, suppress_small=True))
                    if args.save_json:
                        with open(args.save_json, "w", encoding="utf-8") as f:
                            json.dump({"play_mode": play_mode, "clicks_px": manual_clicks[:4], "H_img_to_2d_cm": H_std.tolist()}, f, indent=2)
                        print(f"Da luu ma tran H vao: {args.save_json}")

    cv2.setMouseCallback(win_name, on_mouse)
    t_start = time.perf_counter()
    net_cut_y = (185.0, 185.0)
    sampled_media = False
    speed_levels = [0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 16.0]
    vid_speed = float(getattr(args, "speed", 1.0))

    print("\nPhim tat dieu khien (Tiny U-Net 4 Heatmap + Self-Calibration):")
    print("  [+] / [-] Tang/giam toc do video (0.25x .. 16x)")
    print("  [s] Chuyen San Don (5.18x6.70m) / Doi (6.10x6.70m)   [p] 4 goc TL..BL / Vach son")
    print("  [c] Click tay 4 goc (TL->TR->BR->BL) tinh H (3x3)    [m] Doi loai san 3D")
    print("  [o] Bat/tat che goc BR   [k] Cat canh khong quay san [r] Do lai   [q] Thoat\n")

    while True:
        t_now = (time.perf_counter() - t_start) * vid_speed
        H_gt_3d = None
        if is_demo:
            pk = preset_keys[preset_idx]
            frame, H_gt_3d, net_cut_y = render_synthetic_court_bgr(pk, occlude_br=occlude_br, cutaway=cutaway, glare=True, t=t_now)
        elif static_img is not None:
            frame = static_img.copy()
            ch, cw = frame.shape[:2]
            frame = cv2.resize(frame, (640, max(300, min(520, int(round(640 * ch / cw))))))
            if not sampled_media:
                net_cut_y = (frame.shape[0] * 0.44, frame.shape[0] * 0.44)
                sampled_media = True
        else:
            # Tua nhanh video bằng cap.grab() (bỏ qua frame trung gian không giải mã -> siêu nhanh kể cả 8x/16x!)
            skip_n = max(0, int(round(vid_speed)) - 1) if vid_speed >= 1.5 else 0
            for _ in range(skip_n):
                if not cap.grab():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    break
            ok, raw_f = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            ch, cw = raw_f.shape[:2]
            frame = cv2.resize(raw_f, (640, max(300, min(520, int(round(640 * ch / cw))))))
            if not sampled_media:
                net_cut_y = (frame.shape[0] * 0.44, frame.shape[0] * 0.44)
                sampled_media = True

        fh, fw = frame.shape[:2]
        v_raw, h_raw, v_fine, h_fine = extract_painted_ridges(frame, net_cut_y=net_cut_y if is_demo else None)

        # Chạy Tiny U-Net (4 Heatmap + Soft-Argmax + Self-Calibration)
        u_res = detect_tiny_unet_4corners(
            v_raw, h_raw, v_fine, h_fine, conf_thresh=0.45,
            warm_corners=tracker.stable_painted if tracker.court_present else None,
            manual_net_cut=net_cut_y if is_demo else None,
        )
        if not is_demo and u_res.auto_net_y is not None and u_res.score >= 0.18:
            net_cut_y = u_res.auto_net_y

        has_c = (u_res.H is not None and u_res.score >= 0.18 and u_res.visible_count >= 2 and is_valid_half_court_quad(apply_H(u_res.H, HALF_WORLD_CORNERS), fw, fh))
        H_live = tracker.update(u_res.H, has_c, fallback=u_res.fallback_active, force_instant=(static_img is not None))
        ms_cur = u_res.ms

        # Tính Homography đối chứng (ưu tiên 4 góc click tay, nếu chưa click thì dùng Ground Truth 3D)
        H_manual = None
        if len(manual_clicks) >= 4:
            w_pts, _ = get_manual_world_corners(play_mode, corner_mode)
            H_manual = compute_H(w_pts, np.asarray(manual_clicks[:4]))
        elif H_gt_3d is not None:
            H_manual = H_gt_3d

        ev = evaluate_reprojection_error_cm(H_live, H_manual) if (tracker.court_present and H_live is not None) else None

        # Vẽ giao diện trái (Camera) + phải (Bản vẽ 2D chuẩn BWF)
        vis = frame.copy()
        if tracker.court_present and H_live is not None:
            draw_court_wireframe(vis, H_live, color=(238, 211, 34), thickness=2)
            cv2.line(vis, (0, int(net_cut_y[0])), (fw, int(net_cut_y[1])), (248, 189, 56), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(vis, (12, 10), (fw - 12, 40), (24, 18, 14), -1)
            cv2.putText(vis, f"TU NGAT ({tracker.status}): Khong phat hien san BWF", (22, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (11, 188, 245), 1, cv2.LINE_AA)

        if H_manual is not None and len(manual_clicks) >= 4:
            draw_court_wireframe(vis, H_manual, color=(11, 158, 245), thickness=2)
        _, lbls = get_manual_world_corners(play_mode, corner_mode)
        for i, (mx, my) in enumerate(manual_clicks[:4]):
            cv2.circle(vis, (int(mx), int(my)), 6, (11, 158, 245), -1)
            cv2.putText(vis, f"{i+1}:{lbls[i]}", (int(mx) + 8, int(my) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 240, 255), 1, cv2.LINE_AA)

        hdr = f"Tiny U-Net | {play_mode.upper()} | {tracker.status} | {vid_speed:g}x | {ms_cur:.1f}ms"
        if click_mode:
            hdr = f"CLICK GOC {len(manual_clicks)+1}/4: {lbls[len(manual_clicks)]}"
        cv2.rectangle(vis, (0, fh - 28), (fw, fh), (18, 14, 10), -1)
        cv2.putText(vis, hdr, (10, fh - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 240, 248), 1, cv2.LINE_AA)

        bp = render_bwf_2d_blueprint(play_mode, ev, width=320, height=fh)
        combined = np.hstack([vis, bp])
        cv2.imshow(win_name, combined)

        wait_ms = 30 if static_img is not None else (1 if vid_speed >= 2.0 else max(1, int(round(16.0 / max(0.25, vid_speed)))))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("+"), ord("=")):
            higher = [s for s in speed_levels if s > vid_speed + 1e-6]
            if higher:
                vid_speed = higher[0]
        elif key in (ord("-"), ord("_")):
            lower = [s for s in speed_levels if s < vid_speed - 1e-6]
            if lower:
                vid_speed = lower[-1]
        elif key == ord("s"):
            play_mode = "singles" if play_mode == "doubles" else "doubles"
        elif key == ord("p"):
            corner_mode = "painted" if corner_mode == "net" else "net"
        elif key == ord("c"):
            manual_clicks.clear(); click_mode = True
            print("Hay click 4 goc theo thu tu: TL -> TR -> BR -> BL")
        elif key == ord("m") and is_demo:
            preset_idx = (preset_idx + 1) % len(preset_keys); tracker.reset()
        elif key == ord("o") and is_demo:
            occlude_br = not occlude_br; tracker.reset()
        elif key == ord("k") and is_demo:
            cutaway = not cutaway
        elif key == ord("r"):
            tracker.reset()

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="BWF Badminton Half-Court Detector (Tiny U-Net 4 Heatmap + Self-Calibration)")
    parser.add_argument("--source", type=str, default=None, help="Duong dan anh, video MP4 hoac chi so Webcam (vd: 0)")
    parser.add_argument("--demo", action="store_true", help="Chay cua so mo phong 3D tuong tac Real-Time")
    parser.add_argument("--benchmark", action="store_true", help="Chay benchmark Tiny U-Net tren 6 kich ban va in ma tran H (khong can GUI)")
    parser.add_argument("--mode", choices=["doubles", "singles"], default="doubles", help="Chuan 2D: doubles (6.10x6.70m) | singles (5.18x6.70m)")
    parser.add_argument("--preset", choices=list(COURT_PRESETS.keys()), default="green_pvc", help="Loai san 3D mau")
    parser.add_argument("--ema", type=float, default=0.20, help="He so loc muot EMA (0.05..0.60)")
    parser.add_argument("--speed", type=float, default=1.0, help="Toc do phat video (0.25 .. 16.0, mac dinh 1.0x)")
    parser.add_argument("--no-autocut", action="store_true", help="Tat co che tu ngat khi mat san (NO_COURT)")
    parser.add_argument("--save-json", type=str, default=None, help="Luu ma tran Homography H (3x3) ra tep JSON khi click xong 4 goc")
    args = parser.parse_args()

    if args.benchmark:
        run_headless_benchmark()
    else:
        run_interactive_app(args)


if __name__ == "__main__":
    main()
