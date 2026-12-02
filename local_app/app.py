# -*- coding: utf-8 -*-
"""
BTL Thị giác Máy tính: Hệ thống Nhận diện Biểu cảm Khuôn mặt Thời gian thực (FER)
Mô hình: MobileNetV3-Large (RAF-DB) + ONNX Runtime + MediaPipe + Grad-CAM + Temporal Smoothing
Giao diện trình diễn & báo cáo: Streamlit Web App
"""

import base64
import io
import os
import time
import tempfile
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection")
except ImportError:
    HAS_MEDIAPIPE = False


# ==============================================================================
# 1. CẤU HÌNH HẰNG SỐ & ÁNH XẠ NHÃN CHUẨN RAF-DB
# ==============================================================================
CLASS_NAMES = ["Surprise", "Fear", "Disgust", "Happy", "Sad", "Angry", "Neutral"]
CLASS_NAMES_VI = [
    "Surprise (Ngạc nhiên)",
    "Fear (Sợ hãi)",
    "Disgust (Ghê tởm)",
    "Happy (Vui vẻ)",
    "Sad (Buồn bã)",
    "Angry (Giận dữ)",
    "Neutral (Bình thường)",
]
EMOTION_EMOJI = ["😲", "😨", "🤢", "😊", "😢", "😠", "😐"]
EMOTION_COLORS_HEX = [
    "#f59e0b",  # Surprise - Amber
    "#a78bfa",  # Fear - Violet
    "#34d399",  # Disgust - Emerald
    "#f472b6",  # Happy - Pink
    "#60a5fa",  # Sad - Blue
    "#f87171",  # Angry - Red
    "#94a3b8",  # Neutral - Slate
]
# Màu BGR cho OpenCV
EMOTION_COLORS_BGR = [
    (11, 158, 245),   # Surprise
    (250, 139, 167),  # Fear
    (153, 211, 52),   # Disgust
    (182, 114, 244),  # Happy
    (250, 165, 96),   # Sad
    (113, 113, 248),  # Angry
    (184, 163, 148),  # Neutral
]

NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Bảng màu Dark-UI thống nhất cho biểu đồ Matplotlib
CHART_BG = "#111827"
CHART_TEXT = "#e2e8f0"
CHART_MUTED = "#94a3b8"
CHART_GRID = "#334155"


# ==============================================================================
# 2. HELPER HIỂN THỊ ẢNH & BIỂU ĐỒ BASE64 (CHỐNG LỖI BROKEN IMAGE /MEDIA/)
# ==============================================================================
def render_image_card(
    img_rgb: np.ndarray,
    caption: str = None,
    fmt: str = "PNG",
    quality: int = 88,
    max_height_px: int = None,
    target=None,
):
    """Nhúng ảnh trực tiếp dạng data-URI base64 để hiển thị tức thì và không bao giờ lỗi /media/."""
    pil_img = Image.fromarray(np.asarray(img_rgb, dtype=np.uint8))
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        pil_img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    height_css = f"max-height:{max_height_px}px; object-fit:contain;" if max_height_px else ""
    cap_html = f'<div class="img-caption">{caption}</div>' if caption else ""
    html = (
        f'<div class="media-card">'
        f'<img src="data:{mime};base64,{b64}" '
        f'style="width:100%; {height_css} border-radius:10px; display:block; margin:0 auto;" />'
        f"{cap_html}"
        f"</div>"
    )
    container = target if target is not None else st
    container.markdown(html, unsafe_allow_html=True)


def render_figure_card(fig: plt.Figure, caption: str = None, target=None):
    """Xuất Matplotlib Figure sang PNG base64 và hiển thị trong thẻ bo góc."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cap_html = f'<div class="img-caption">{caption}</div>' if caption else ""
    html = (
        f'<div class="media-card">'
        f'<img src="data:image/png;base64,{b64}" style="width:100%; border-radius:10px; display:block;" />'
        f"{cap_html}"
        f"</div>"
    )
    container = target if target is not None else st
    container.markdown(html, unsafe_allow_html=True)


def render_kpi_card(title: str, value: str, subtext: str = "", accent: str = "#38bdf8", target=None):
    sub_html = f'<div class="kpi-sub">{subtext}</div>' if subtext else ""
    html = (
        f'<div class="kpi-card" style="border-top: 3px solid {accent};">'
        f'<div class="kpi-title">{title}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div>"
    )
    container = target if target is not None else st
    container.markdown(html, unsafe_allow_html=True)


# ==============================================================================
# 3. KIẾN TRÚC MÔ HÌNH PYTORCH & GRAD-CAM
# ==============================================================================
class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 7, dropout_p: float = 0.5):
        super().__init__()
        channels = [3, 32, 64, 128, 256, 512]
        blocks = []
        for in_c, out_c in zip(channels[:-1], channels[1:]):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                )
            )
        self.features = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_p),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


def build_model(model_name: str, num_classes: int = 7) -> nn.Module:
    name = model_name.lower()
    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, dropout_p=0.5)
    if name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    if name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    raise ValueError(f"Kiến trúc không hỗ trợ: {model_name}")


def get_gradcam_target_layer(model: nn.Module, model_name: str):
    name = model_name.lower()
    if name in ("mobilenet_v3_large", "efficientnet_b0", "custom_cnn"):
        return model.features[-1]
    if name == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Không xác định được lớp tích chập cuối cho {model_name}")


class GradCAM:
    """Trích xuất bản đồ nhiệt giải thích vùng chú ý Grad-CAM (an toàn với inplace activation)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad):
        self.gradients = grad.detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int = None):
        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        if class_idx is None:
            class_idx = int(np.argmax(probs))

        score = logits[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
        return cam, probs, class_idx

    def close(self):
        self.forward_handle.remove()


def overlay_gradcam(rgb_face_224: np.ndarray, cam_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_mask), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = np.uint8(np.clip((1.0 - alpha) * rgb_face_224 + alpha * heatmap_rgb, 0, 255))
    return blended


# ==============================================================================
# 4. TIỀN XỬ LÝ ẢNH & PHÁT HIỆN KHUÔN MẶT (MEDIAPIPE + FALLBACK OPENCV)
# ==============================================================================
def preprocess_face_rgb(face_rgb: np.ndarray) -> np.ndarray:
    """Resize 224x224, chuẩn hóa ImageNet, trả về tensor (1, 3, 224, 224) float32."""
    resized = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img_float = resized.astype(np.float32) / 255.0
    normalized = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(chw, axis=0).astype(np.float32)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


class FaceDetectorWrapper:
    """Phát hiện khuôn mặt dùng MediaPipe (ưu tiên) hoặc OpenCV Haar Cascade (dự phòng)."""

    def __init__(self, min_confidence: float = 0.5, model_selection: int = 0):
        self.min_confidence = min_confidence
        self.backend = "mediapipe" if HAS_MEDIAPIPE else "opencv"
        if self.backend == "mediapipe":
            self.detector = mp.solutions.face_detection.FaceDetection(
                model_selection=model_selection,
                min_detection_confidence=min_confidence,
            )
        else:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.detector = cv2.CascadeClassifier(cascade_path)

    def detect(self, frame_rgb: np.ndarray, pad_ratio: float = 0.12):
        h, w, _ = frame_rgb.shape
        boxes = []

        if self.backend == "mediapipe":
            results = self.detector.process(frame_rgb)
            if results.detections:
                for det in results.detections:
                    score = float(det.score[0]) if det.score else 1.0
                    rb = det.location_data.relative_bounding_box
                    x = int(rb.xmin * w)
                    y = int(rb.ymin * h)
                    bw = int(rb.width * w)
                    bh = int(rb.height * h)
                    if bw <= 10 or bh <= 10:
                        continue
                    pad_w = int(bw * pad_ratio)
                    pad_h = int(bh * pad_ratio)
                    x1 = max(0, x - pad_w)
                    y1 = max(0, y - pad_h)
                    x2 = min(w, x + bw + pad_w)
                    y2 = min(h, y + bh + pad_h)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes.append((x1, y1, x2, y2, score))
        else:
            gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
            rects = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
            for (x, y, bw, bh) in rects:
                pad_w = int(bw * pad_ratio)
                pad_h = int(bh * pad_ratio)
                x1 = max(0, int(x - pad_w))
                y1 = max(0, int(y - pad_h))
                x2 = min(w, int(x + bw + pad_w))
                y2 = min(h, int(y + bh + pad_h))
                if x2 <= x1 or y2 <= y1:
                    continue
                boxes.append((x1, y1, x2, y2, 1.0))

        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes

    @staticmethod
    def _nms_boxes(boxes: list, iou_thresh: float = 0.35) -> list:
        if len(boxes) <= 1:
            return boxes
        ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
        kept = []
        for cand in ordered:
            cx1, cy1, cx2, cy2, _ = cand
            c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
            is_dup = False
            for kb in kept:
                kx1, ky1, kx2, ky2, _ = kb
                ix1, iy1 = max(cx1, kx1), max(cy1, ky1)
                ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0:
                    k_area = max(1, (kx2 - kx1) * (ky2 - ky1))
                    iou = inter / float(c_area + k_area - inter)
                    if iou > iou_thresh:
                        is_dup = True
                        break
            if not is_dup:
                kept.append(cand)
        kept.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return kept

    def detect_with_tiling(self, frame_rgb: np.ndarray, pad_ratio: float = 0.05):
        """Phát hiện toàn cảnh; nếu không thấy mặt (ảnh tập thể đứng xa), tự động quét lưới phóng đại 2×2 / 3×3."""
        boxes = self.detect(frame_rgb, pad_ratio=pad_ratio)
        if len(boxes) > 0:
            return boxes

        h, w, _ = frame_rgb.shape
        overlap = 0.25
        for grid in (2, 3):
            tile_h = int(h / grid * (1.0 + overlap))
            tile_w = int(w / grid * (1.0 + overlap))
            step_y = max(1, (h - tile_h) // max(1, grid - 1)) if grid > 1 else h
            step_x = max(1, (w - tile_w) // max(1, grid - 1)) if grid > 1 else w

            collected = []
            for r in range(grid):
                ty1 = min(r * step_y, max(0, h - tile_h))
                ty2 = min(h, ty1 + tile_h)
                for c in range(grid):
                    tx1 = min(c * step_x, max(0, w - tile_w))
                    tx2 = min(w, tx1 + tile_w)
                    tile = frame_rgb[ty1:ty2, tx1:tx2]
                    if tile.size == 0:
                        continue
                    for bx1, by1, bx2, by2, score in self.detect(tile, pad_ratio=pad_ratio):
                        gx1 = max(0, bx1 + tx1)
                        gy1 = max(0, by1 + ty1)
                        gx2 = min(w, bx2 + tx1)
                        gy2 = min(h, by2 + ty1)
                        if gx2 > gx1 and gy2 > gy1:
                            collected.append((gx1, gy1, gx2, gy2, score))
            if collected:
                return self._nms_boxes(collected, iou_thresh=0.35)
        return []

    def close(self):
        if self.backend == "mediapipe" and hasattr(self.detector, "close"):
            self.detector.close()


# ==============================================================================
# 5. NẠP TRỌNG SỐ PYTORCH & ONNX RUNTIME
# ==============================================================================
def infer_arch_from_name(filename: str) -> str:
    lower = filename.lower()
    if "efficientnet" in lower:
        return "efficientnet_b0"
    if "resnet18" in lower:
        return "resnet18"
    if "custom" in lower:
        return "custom_cnn"
    return "mobilenet_v3_large"


ARCH_DISPLAY_NAMES = {
    "mobilenet_v3_large": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet18",
    "custom_cnn": "Custom CNN (Baseline)",
}


def discover_available_models() -> list:
    """Quét toàn bộ file .onnx và .pth để tạo danh sách mô hình cho phép đổi trực tiếp trên UI."""
    search_dirs = [WEIGHTS_DIR, BASE_DIR, BASE_DIR.parent / "outputs" / "weights"]
    seen_files = set()
    pth_files = []
    onnx_files = []

    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.pth")):
            key = p.name.lower()
            if key not in seen_files:
                seen_files.add(key)
                pth_files.append(p)
        for p in sorted(d.glob("*.onnx")):
            key = p.name.lower()
            if key not in seen_files:
                seen_files.add(key)
                onnx_files.append(p)

    # Ghép file ONNX với file PTH tương ứng theo kiến trúc (ưu tiên MobileNetV3 ONNX lên đầu)
    onnx_by_arch = {}
    for op in onnx_files:
        arch = infer_arch_from_name(op.name)
        if arch not in onnx_by_arch:
            onnx_by_arch[arch] = op

    pth_by_arch = {}
    for pp in pth_files:
        arch = infer_arch_from_name(pp.name)
        if arch not in pth_by_arch:
            pth_by_arch[arch] = pp

    entries = []
    priority_order = ["mobilenet_v3_large", "efficientnet_b0", "resnet18", "custom_cnn"]
    for arch in priority_order:
        op = onnx_by_arch.get(arch)
        pp = pth_by_arch.get(arch)
        disp = ARCH_DISPLAY_NAMES.get(arch, arch)
        if op is not None:
            entries.append(
                {
                    "id": f"{arch}_onnx",
                    "label": f"{disp} — ONNX Runtime (CPU)" + (" + Grad-CAM" if pp else ""),
                    "arch": arch,
                    "onnx_path": op,
                    "pth_path": pp,
                    "engine": "onnx",
                }
            )
            # Thêm chế độ Ensemble ngay vị trí số 2 nếu có đủ cả MobileNetV3 và EfficientNet-B0
            if arch == "mobilenet_v3_large" and "efficientnet_b0" in pth_by_arch:
                entries.append(
                    {
                        "id": "ensemble_mb_eff",
                        "label": "🏆 Ensemble (MobileNetV3 + EfficientNet-B0) — 84.88% Acc",
                        "arch": "efficientnet_b0",
                        "onnx_path": op,
                        "pth_path": pth_by_arch["efficientnet_b0"],
                        "engine": "ensemble",
                    }
                )
        if pp is not None:
            entries.append(
                {
                    "id": f"{arch}_pth",
                    "label": f"{disp} — PyTorch CPU + Grad-CAM",
                    "arch": arch,
                    "onnx_path": None,
                    "pth_path": pp,
                    "engine": "pytorch",
                }
            )
    return entries


def find_weight_files():
    """Giữ tương thích ngược: trả về (found_onnx, found_pth, detected_arch) ưu tiên cao nhất."""
    entries = discover_available_models()
    if not entries:
        return None, None, "mobilenet_v3_large"
    top = entries[0]
    return top["onnx_path"], top["pth_path"], top["arch"]


def auto_export_onnx_from_pth(pth_path: Path, model_name: str, onnx_out_path: Path) -> Path:
    model = build_model(model_name, NUM_CLASSES)
    try:
        ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(pth_path, map_location="cpu")

    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    export_kwargs = dict(
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    try:
        torch.onnx.export(model, dummy_input, str(onnx_out_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(onnx_out_path), **export_kwargs)
    return onnx_out_path


@st.cache_resource(show_spinner=False)
def load_pytorch_engine(pth_path_str: str, model_name: str):
    if not pth_path_str or not Path(pth_path_str).exists():
        return None
    model = build_model(model_name, NUM_CLASSES)
    try:
        ckpt = torch.load(pth_path_str, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(pth_path_str, map_location="cpu")

    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def load_onnx_engine(onnx_path_str: str):
    if not HAS_ORT or not onnx_path_str or not Path(onnx_path_str).exists():
        return None
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        onnx_path_str,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return session, input_name, output_name


def predict_probs(input_blob: np.ndarray, onnx_bundle=None, torch_model=None) -> np.ndarray:
    """Suy luận xác suất 7 lớp bằng ONNX Runtime, Ensemble (ONNX + PyTorch), hoặc PyTorch CPU."""
    if isinstance(onnx_bundle, dict) and onnx_bundle.get("mode") == "ensemble":
        sess, in_name, out_name = onnx_bundle["onnx"]
        logits_mb = sess.run([out_name], {in_name: input_blob})[0]
        probs_mb = softmax_np(logits_mb)[0]
        eff_model = onnx_bundle["eff_model"]
        with torch.inference_mode():
            probs_eff = F.softmax(eff_model(torch.from_numpy(input_blob)), dim=1)[0].cpu().numpy()
        return 0.5 * probs_mb + 0.5 * probs_eff
    if onnx_bundle is not None:
        session, input_name, output_name = onnx_bundle
        logits = session.run([output_name], {input_name: input_blob})[0]
        return softmax_np(logits)[0]
    if torch_model is not None:
        with torch.inference_mode():
            tensor_in = torch.from_numpy(input_blob)
            logits = torch_model(tensor_in)
            return F.softmax(logits, dim=1)[0].cpu().numpy()
    raise RuntimeError("Chưa nạp được mô hình ONNX hoặc PyTorch!")


def predict_probs_tta(
    img_rgb: np.ndarray,
    box: tuple,
    onnx_bundle=None,
    torch_model=None,
) -> np.ndarray:
    """Test-Time Augmentation (4-view): gốc + lật ngang + thu/phóng nhẹ ±4% để chống nhảy nhãn."""
    h, w, _ = img_rgb.shape
    x1, y1, x2, y2 = box[:4]
    bw, bh = x2 - x1, y2 - y1

    crops = []
    # View 1 & 2: Khung hiện tại + lật ngang
    base_crop = img_rgb[y1:y2, x1:x2]
    crops.append(base_crop)
    crops.append(cv2.flip(base_crop, 1))

    # View 3 & 4: Thu nhẹ -4% và mở nhẹ +4% quanh khung mặt
    for delta in (-0.04, 0.04):
        dx = int(bw * delta)
        dy = int(bh * delta)
        nx1 = max(0, x1 - dx)
        ny1 = max(0, y1 - dy)
        nx2 = min(w, x2 + dx)
        ny2 = min(h, y2 + dy)
        if nx2 > nx1 + 10 and ny2 > ny1 + 10:
            crops.append(img_rgb[ny1:ny2, nx1:nx2])

    probs_list = [
        predict_probs(preprocess_face_rgb(c), onnx_bundle=onnx_bundle, torch_model=torch_model)
        for c in crops
    ]
    return np.mean(probs_list, axis=0)


# ==============================================================================
# 6. HÀM VẼ BIỂU ĐỒ DARK-THEME & ANNOTATION OPENCV
# ==============================================================================
def style_dark_axes(fig, ax):
    fig.patch.set_facecolor(CHART_BG)
    ax.set_facecolor(CHART_BG)
    ax.tick_params(colors=CHART_TEXT, labelsize=9.5)
    ax.xaxis.label.set_color(CHART_MUTED)
    ax.yaxis.label.set_color(CHART_MUTED)
    ax.title.set_color(CHART_TEXT)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(CHART_GRID)


def plot_prob_bar_chart(probs: np.ndarray, title: str = "Phân bố xác suất 7 cảm xúc"):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    style_dark_axes(fig, ax)

    y_pos = np.arange(NUM_CLASSES)
    bars = ax.barh(y_pos, probs * 100.0, color=EMOTION_COLORS_HEX, height=0.60, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(CLASS_NAMES_VI, fontsize=9.5, color=CHART_TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Xác suất dự đoán (%)", fontsize=9.5)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", color=CHART_GRID, alpha=0.6)
    ax.set_axisbelow(True)

    best_idx = int(np.argmax(probs))
    for idx, bar in enumerate(bars):
        val = bar.get_width()
        weight = "bold" if idx == best_idx else "normal"
        txt_color = "#ffffff" if idx == best_idx else CHART_MUTED
        ax.text(
            val + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight=weight,
            color=txt_color,
        )
    plt.tight_layout()
    return fig


def draw_face_annotation(
    frame_bgr: np.ndarray,
    box: tuple,
    label_text: str,
    color_bgr: tuple,
    probs: np.ndarray = None,
):
    x1, y1, x2, y2 = box[:4]
    scale = max(1.0, max(frame_bgr.shape[:2]) / 850.0)
    box_thick = max(2, int(round(2 * scale)))
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color_bgr, box_thick)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.60 * scale
    thickness = max(2, int(round(1.8 * scale)))
    pad_px = max(6, int(round(6 * scale)))
    (tw, th), _ = cv2.getTextSize(label_text, font, font_scale, thickness)
    y_text_top = max(0, y1 - th - pad_px * 2)
    cv2.rectangle(frame_bgr, (x1, y_text_top), (x1 + tw + pad_px * 2, y_text_top + th + pad_px * 2), color_bgr, -1)
    cv2.putText(
        frame_bgr,
        label_text,
        (x1 + pad_px, y_text_top + th + pad_px),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    if probs is not None and (x2 + 125) < frame_bgr.shape[1]:
        bar_x = x2 + 10
        bar_y = y1
        panel_h = min(NUM_CLASSES * 18 + 8, frame_bgr.shape[0] - bar_y)
        if panel_h > 24:
            overlay = frame_bgr.copy()
            cv2.rectangle(overlay, (bar_x - 4, bar_y - 4), (bar_x + 115, bar_y + panel_h), (15, 23, 42), -1)
            cv2.addWeighted(overlay, 0.70, frame_bgr, 0.30, 0, frame_bgr)
        for idx, (cls_name, p) in enumerate(zip(CLASS_NAMES, probs)):
            row_y = bar_y + idx * 18
            if row_y + 14 > frame_bgr.shape[0]:
                break
            cv2.rectangle(frame_bgr, (bar_x, row_y), (bar_x + 64, row_y + 10), (51, 65, 85), -1)
            fill_w = int(64 * float(p))
            cv2.rectangle(frame_bgr, (bar_x, row_y), (bar_x + fill_w, row_y + 10), EMOTION_COLORS_BGR[idx], -1)
            cv2.putText(
                frame_bgr,
                f"{cls_name[:3]} {int(p*100)}%",
                (bar_x + 68, row_y + 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (226, 232, 240),
                1,
                cv2.LINE_AA,
            )


def create_browser_playable_writer(out_path: str, fps: float, width: int, height: int):
    for fourcc_str in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, fourcc_str
    raise RuntimeError("Không thể khởi tạo OpenCV VideoWriter cho định dạng MP4.")


# ==============================================================================
# 7. GIAO DIỆN CHÍNH STREAMLIT
# ==============================================================================
def main():
    st.set_page_config(
        page_title="BTL Thị giác Máy tính — Nhận diện Biểu cảm Khuôn mặt",
        page_icon="🎭",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 55%, #0284c7 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 16px;
            color: #f8fafc;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(56, 189, 248, 0.28);
            box-shadow: 0 8px 28px rgba(15, 23, 42, 0.35);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.01em;
        }
        .main-header p {
            margin: 0.4rem 0 0.7rem 0;
            font-size: 0.94rem;
            color: #e2e8f0;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .tech-badge {
            background: rgba(15, 23, 42, 0.45);
            border: 1px solid rgba(255, 255, 255, 0.22);
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #f1f5f9;
        }
        .media-card {
            background: #111827;
            border: 1px solid #1f2937;
            border-radius: 14px;
            padding: 10px;
            margin-bottom: 0.75rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
        }
        .img-caption {
            text-align: center;
            color: #94a3b8;
            font-size: 0.84rem;
            font-weight: 500;
            margin-top: 8px;
        }
        .kpi-card {
            background: #111827;
            border: 1px solid #1f2937;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.85rem;
        }
        .kpi-title {
            font-size: 0.78rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #38bdf8;
            margin-top: 4px;
            font-weight: 600;
        }
        .section-label {
            font-size: 0.96rem;
            font-weight: 700;
            color: #e2e8f0;
            margin: 0.2rem 0 0.55rem 0;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #1f2937;
        }
        .stTabs [data-baseweb="tab"] {
            height: 44px;
            padding: 0 18px;
            border-radius: 10px 10px 0 0;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="main-header">
            <h1>🎭 HỆ THỐNG NHẬN DIỆN BIỂU CẢM KHUÔN MẶT THỜI GIAN THỰC (FER)</h1>
            <p>Bài tập lớn Thị giác Máy tính • Phân loại 7 cảm xúc cơ bản Paul Ekman trên tập chuẩn RAF-DB</p>
            <div class="badge-row">
                <span class="tech-badge">Ensemble • 84.88% Acc (78.28% F1)</span>
                <span class="tech-badge">EfficientNet-B0 • 83.25% Acc</span>
                <span class="tech-badge">MobileNetV3 ONNX • 85.1 FPS (x3.0)</span>
                <span class="tech-badge">MediaPipe + TTA</span>
                <span class="tech-badge">Grad-CAM XAI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIDEBAR: QUẢN LÝ TRỌNG SỐ & THAM SỐ HỆ THỐNG
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Cấu hình Hệ thống")

        with st.expander("📁 Tải thêm File Trọng số (.onnx / .pth)", expanded=False):
            st.caption(f"Thư mục mặc định: `{WEIGHTS_DIR}`")
            uploaded_pth = st.file_uploader("Tải lên checkpoint PyTorch (.pth)", type=["pth"], key="up_pth")
            if uploaded_pth is not None:
                save_pth = WEIGHTS_DIR / uploaded_pth.name
                save_pth.write_bytes(uploaded_pth.getbuffer())
                st.success(f"Đã lưu: {uploaded_pth.name}")

            uploaded_onnx = st.file_uploader("Tải lên mô hình ONNX (.onnx)", type=["onnx"], key="up_onnx")
            if uploaded_onnx is not None:
                save_onnx = WEIGHTS_DIR / uploaded_onnx.name
                save_onnx.write_bytes(uploaded_onnx.getbuffer())
                st.success(f"Đã lưu: {uploaded_onnx.name}")

        available_models = discover_available_models()
        found_onnx = None
        found_pth = None
        detected_arch = "mobilenet_v3_large"

        st.subheader("🔄 Chọn Mô hình Suy luận")
        active_engine_type = "onnx"
        if available_models:
            if "model_selector_box" not in st.session_state or st.session_state["model_selector_box"] >= len(available_models):
                st.session_state["model_selector_box"] = 0

            model_labels = [m["label"] for m in available_models]
            selected_idx = st.selectbox(
                "Mô hình đang kích hoạt:",
                options=list(range(len(available_models))),
                format_func=lambda i: model_labels[i],
                key="model_selector_box",
            )

            if len(available_models) > 1:
                def _next_model():
                    st.session_state["model_selector_box"] = (st.session_state["model_selector_box"] + 1) % len(available_models)
                st.button("🔁 Đổi nhanh sang mô hình kế tiếp", width="stretch", on_click=_next_model)
            else:
                st.caption("💡 Copy thêm `best_efficientnet_b0.pth` / `best_custom_cnn.pth` vào `local_app/weights/` (hoặc tải lên ở mục trên) để đổi qua lại giữa 3 mô hình.")

            active_spec = available_models[selected_idx]
            found_onnx = active_spec["onnx_path"]
            found_pth = active_spec["pth_path"]
            detected_arch = active_spec["arch"]
            active_engine_type = active_spec["engine"]
        else:
            st.error("Chưa tìm thấy file `.onnx` hoặc `.pth` trong `local_app/weights/`.")

        raw_onnx_bundle = load_onnx_engine(str(found_onnx)) if found_onnx else None
        torch_model = load_pytorch_engine(str(found_pth), detected_arch) if found_pth else None

        if active_engine_type == "ensemble" and raw_onnx_bundle is not None and torch_model is not None:
            onnx_bundle = {"mode": "ensemble", "onnx": raw_onnx_bundle, "eff_model": torch_model}
        else:
            onnx_bundle = raw_onnx_bundle

        st.subheader("🔌 Trạng thái Mô hình")
        if active_engine_type == "ensemble" and onnx_bundle is not None:
            st.success(f"**Engine chính:** Ensemble (ONNX + PyTorch)\n\n`{found_onnx.name}` + `{found_pth.name}`")
        elif onnx_bundle is not None:
            st.success(f"**Engine chính:** ONNX Runtime CPU\n\n`{found_onnx.name}`")
        elif torch_model is not None:
            st.success(f"**Engine chính:** PyTorch CPU\n\n`{found_pth.name}` ({ARCH_DISPLAY_NAMES.get(detected_arch, detected_arch)})")
        else:
            st.error("**Engine chính:** Chưa sẵn sàng")

        if torch_model is not None:
            st.info(f"**Grad-CAM XAI:** Sẵn sàng (`{found_pth.name}`)")
        else:
            st.warning("**Grad-CAM XAI:** Cần file `.pth` cùng kiến trúc")

        st.divider()
        st.subheader("🎛️ Tham số Suy luận")
        det_conf = st.slider(
            "Ngưỡng phát hiện mặt",
            min_value=0.20,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )
        pad_ratio = st.slider(
            "Tỷ lệ mở rộng khung mặt (Padding)",
            min_value=0.00,
            max_value=0.25,
            value=0.05,
            step=0.01,
            help="Mặc định 0.05 khớp sát khung cắt chuẩn RAF-DB (tăng lên 0.10–0.15 nếu ảnh bị mất trán/cằm).",
        )
        use_tta = st.toggle(
            "🛡️ Ổn định ảnh tĩnh (TTA 4-view)",
            value=True,
            help="Trung bình xác suất trên 4 biến thể (gốc, lật ngang, thu/phóng ±4%) giúp chống nhảy nhãn khi lệch khung cắt.",
        )
        smooth_window = st.slider(
            "Cửa sổ làm mượt nhãn (Deque N)",
            min_value=1,
            max_value=15,
            value=7,
            step=1,
            help="Trung bình trượt xác suất N khung hình gần nhất giúp chống giật nhãn trên Video/Webcam.",
        )
        gradcam_alpha = st.slider(
            "Độ đậm bản đồ nhiệt Grad-CAM",
            min_value=0.20,
            max_value=0.80,
            value=0.45,
            step=0.05,
        )

        st.divider()
        detector_badge = "MediaPipe FaceDetection" if HAS_MEDIAPIPE else "OpenCV HaarCascade"
        st.caption(f"Detector Backend: **{detector_badge}**")

    # --------------------------------------------------------------------------
    # 4 TAB CHỨC NĂNG CHÍNH
    # --------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🖼️ Tab 1: Ảnh tĩnh & Grad-CAM",
            "🎬 Tab 2: Phân tích Video",
            "📹 Tab 3: Live Webcam",
            "📊 Tab 4: Kết quả Thực nghiệm",
        ]
    )

    # ==========================================================================
    # TAB 1: PHÂN TÍCH ẢNH TĨNH & GIẢI THÍCH GRAD-CAM
    # ==========================================================================
    with tab1:
        st.subheader("Phân tích Ảnh tĩnh & Giải thích Vùng chú ý (Grad-CAM)")
        st.caption(
            "Tải lên ảnh khuôn mặt đơn hoặc ảnh nhóm nhiều người. Hệ thống phát hiện mặt bằng MediaPipe, "
            "cắt vùng mặt với Padding +12%, dự đoán xác suất 7 cảm xúc và sinh bản đồ nhiệt Grad-CAM."
        )

        uploaded_img = st.file_uploader(
            "Chọn tệp ảnh đầu vào (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
            key="img_uploader",
        )

        if uploaded_img is not None:
            if onnx_bundle is None and torch_model is None:
                st.error("Vui lòng đặt file `best_mobilenet_v3_large.pth` hoặc `mobilenetv3_fer.onnx` vào thư mục `weights/`.")
            else:
                pil_img = ImageOps.exif_transpose(Image.open(uploaded_img)).convert("RGB")
                img_rgb = np.array(pil_img)

                detector = FaceDetectorWrapper(min_confidence=det_conf, model_selection=1)
                boxes = detector.detect_with_tiling(img_rgb, pad_ratio=pad_ratio)
                detector.close()

                if len(boxes) == 0:
                    st.warning("Không phát hiện thấy khuôn mặt nào trong ảnh. Hãy thử giảm ngưỡng phát hiện mặt ở thanh bên trái.")
                    render_image_card(img_rgb, caption="Ảnh gốc", max_height_px=480)
                else:
                    annotated_bgr = cv2.cvtColor(img_rgb.copy(), cv2.COLOR_RGB2BGR)
                    face_results = []

                    for idx, box in enumerate(boxes):
                        x1, y1, x2, y2, det_score = box
                        face_crop_rgb = img_rgb[y1:y2, x1:x2]
                        blob = preprocess_face_rgb(face_crop_rgb)

                        t0 = time.perf_counter()
                        if use_tta:
                            probs = predict_probs_tta(img_rgb, box, onnx_bundle=onnx_bundle, torch_model=torch_model)
                        else:
                            probs = predict_probs(blob, onnx_bundle=onnx_bundle, torch_model=torch_model)
                        infer_ms = (time.perf_counter() - t0) * 1000.0

                        pred_idx = int(np.argmax(probs))
                        pred_name = CLASS_NAMES[pred_idx]
                        pred_conf = float(probs[pred_idx]) * 100.0

                        label_str = f"#{idx+1} {pred_name}: {pred_conf:.1f}%"
                        draw_face_annotation(
                            annotated_bgr,
                            box,
                            label_str,
                            EMOTION_COLORS_BGR[pred_idx],
                            probs=probs if len(boxes) == 1 else None,
                        )
                        face_results.append(
                            {
                                "face_id": idx + 1,
                                "box": box,
                                "face_crop_rgb": face_crop_rgb,
                                "blob": blob,
                                "probs": probs,
                                "pred_idx": pred_idx,
                                "infer_ms": infer_ms,
                            }
                        )

                    col_left, col_right = st.columns([1.05, 1.15], gap="large")

                    with col_left:
                        st.markdown(f'<div class="section-label">📌 Kết quả phát hiện ({len(boxes)} khuôn mặt)</div>', unsafe_allow_html=True)
                        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                        render_image_card(
                            annotated_rgb,
                            caption=f"Ảnh gốc gắn nhãn ({img_rgb.shape[1]}×{img_rgb.shape[0]} px)",
                            max_height_px=560,
                        )

                    with col_right:
                        selected_face_num = 1
                        if len(face_results) > 1:
                            selected_face_num = st.selectbox(
                                "Chọn khuôn mặt cần phân tích chi tiết:",
                                options=[r["face_id"] for r in face_results],
                                format_func=lambda i: f"Khuôn mặt #{i} — {CLASS_NAMES_VI[face_results[i-1]['pred_idx']]}",
                            )
                        res = face_results[selected_face_num - 1]
                        pred_idx = res["pred_idx"]
                        probs = res["probs"]
                        accent_hex = EMOTION_COLORS_HEX[pred_idx]

                        m1, m2, m3 = st.columns(3)
                        render_kpi_card(
                            "Cảm xúc dự đoán",
                            f"{EMOTION_EMOJI[pred_idx]} {CLASS_NAMES[pred_idx]}",
                            f"Xác suất: {probs[pred_idx]*100:.1f}%",
                            accent=accent_hex,
                            target=m1,
                        )
                        render_kpi_card(
                            "Độ tin cậy mặt",
                            f"{res['box'][4]*100:.1f}%",
                            "MediaPipe" if HAS_MEDIAPIPE else "HaarCascade",
                            accent="#38bdf8",
                            target=m2,
                        )
                        render_kpi_card(
                            "Thời gian suy luận",
                            f"{res['infer_ms']:.2f} ms",
                            ("ONNX CPU • TTA" if use_tta else "ONNX Runtime CPU") if onnx_bundle else ("PyTorch CPU • TTA" if use_tta else "PyTorch CPU"),
                            accent="#34d399",
                            target=m3,
                        )

                        fig_bar = plot_prob_bar_chart(
                            probs,
                            title=f"Phân bố xác suất 7 lớp — Khuôn mặt #{selected_face_num}",
                        )
                        render_figure_card(fig_bar)

                        st.markdown('<div class="section-label">🔥 Giải thích vùng chú ý Grad-CAM (XAI)</div>', unsafe_allow_html=True)
                        if torch_model is None:
                            st.info("Cần nạp file `.pth` (`best_mobilenet_v3_large.pth`) ở thanh bên trái để vẽ Grad-CAM.")
                        else:
                            cam_mode = st.radio(
                                "Lớp mục tiêu trích xuất Grad-CAM:",
                                options=["Lớp dự đoán cao nhất (Top-1)", "Chọn lớp bất kỳ để đối chiếu"],
                                horizontal=True,
                            )
                            target_cls = pred_idx
                            if cam_mode == "Chọn lớp bất kỳ để đối chiếu":
                                target_cls = st.selectbox(
                                    "Chọn lớp cảm xúc:",
                                    options=list(range(NUM_CLASSES)),
                                    index=pred_idx,
                                    format_func=lambda i: f"{CLASS_NAMES_VI[i]} ({probs[i]*100:.1f}%)",
                                )

                            target_layer = get_gradcam_target_layer(torch_model, detected_arch)
                            gradcam = GradCAM(torch_model, target_layer)
                            try:
                                input_tensor = torch.from_numpy(res["blob"]).requires_grad_(True)
                                cam_mask, _, used_cls = gradcam.generate(input_tensor, class_idx=target_cls)
                            finally:
                                gradcam.close()

                            face_224 = cv2.resize(res["face_crop_rgb"], (IMG_SIZE, IMG_SIZE))
                            cam_overlay = overlay_gradcam(face_224, cam_mask, alpha=gradcam_alpha)

                            c1, c2 = st.columns(2, gap="medium")
                            render_image_card(face_224, caption=f"Vùng mặt cắt ({IMG_SIZE}×{IMG_SIZE})", target=c1)
                            render_image_card(
                                cam_overlay,
                                caption=f"Grad-CAM: {CLASS_NAMES[used_cls]} ({probs[used_cls]*100:.1f}%)",
                                target=c2,
                            )

    # ==========================================================================
    # TAB 2: PHÂN TÍCH VIDEO THEO THỜI GIAN
    # ==========================================================================
    with tab2:
        st.subheader("Phân tích Biến thiên Cảm xúc trên Video theo Thời gian")
        st.caption(
            "Tải lên đoạn video ngắn (.mp4, .avi, .mov). Hệ thống dùng ONNX Runtime + Temporal Smoothing "
            "để gắn nhãn từng khung hình, xuất Biểu đồ đường (Timeline) và Biểu đồ tròn (Pie Chart)."
        )

        uploaded_vid = st.file_uploader(
            "Chọn tệp video đầu vào (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov", "mkv"],
            key="vid_uploader",
        )

        col_v1, col_v2 = st.columns([1, 2], vertical_alignment="bottom")
        with col_v1:
            frame_stride = st.selectbox(
                "Bước nhảy khung hình (Frame Stride)",
                options=[1, 2, 3],
                index=0,
                help="1 = xử lý mọi khung hình; 2 hoặc 3 = tăng tốc xử lý gấp 2–3 lần với video dài.",
            )
        with col_v2:
            run_vid_btn = st.button("🚀 Bắt đầu Phân tích Video", type="primary", disabled=(uploaded_vid is None))

        if uploaded_vid is not None and run_vid_btn:
            if onnx_bundle is None and torch_model is None:
                st.error("Chưa có file mô hình `.onnx` hoặc `.pth` trong thư mục `weights/`.")
            else:
                tfile_in = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_vid.name).suffix)
                tfile_in.write(uploaded_vid.read())
                tfile_in.close()

                cap = cv2.VideoCapture(tfile_in.name)
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0 or np.isnan(fps):
                    fps = 25.0
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                tfile_out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile_out.close()

                writer, _ = create_browser_playable_writer(tfile_out.name, fps, width, height)
                detector = FaceDetectorWrapper(min_confidence=det_conf, model_selection=1)

                prob_queue = deque(maxlen=smooth_window)
                no_face_streak = 0
                timeline_records = []
                last_boxes_and_preds = []

                progress_bar = st.progress(0, text="Đang phân tích video...")
                t_start = time.perf_counter()
                frame_idx = 0

                while True:
                    ret, frame_bgr = cap.read()
                    if not ret:
                        break

                    if frame_idx % frame_stride == 0:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        boxes = detector.detect(frame_rgb, pad_ratio=pad_ratio)

                        if len(boxes) == 0:
                            no_face_streak += 1
                            if no_face_streak > 15:
                                prob_queue.clear()
                            last_boxes_and_preds = []
                        else:
                            no_face_streak = 0
                            primary_box = boxes[0]
                            x1, y1, x2, y2, _ = primary_box
                            blob = preprocess_face_rgb(frame_rgb[y1:y2, x1:x2])
                            probs = predict_probs(blob, onnx_bundle=onnx_bundle, torch_model=torch_model)

                            prob_queue.append(probs)
                            smoothed_probs = np.mean(prob_queue, axis=0)
                            pred_idx = int(np.argmax(smoothed_probs))

                            row_data = {
                                "Frame": frame_idx,
                                "Time_s": round(frame_idx / fps, 2),
                                "Emotion": CLASS_NAMES[pred_idx],
                                "Confidence": round(float(smoothed_probs[pred_idx]) * 100.0, 2),
                            }
                            for c_i, c_name in enumerate(CLASS_NAMES):
                                row_data[c_name] = round(float(smoothed_probs[c_i]) * 100.0, 2)
                            timeline_records.append(row_data)

                            last_boxes_and_preds = [(primary_box, pred_idx, smoothed_probs)]

                            for sub_box in boxes[1:]:
                                sx1, sy1, sx2, sy2, _ = sub_box
                                s_blob = preprocess_face_rgb(frame_rgb[sy1:sy2, sx1:sx2])
                                s_probs = predict_probs(s_blob, onnx_bundle=onnx_bundle, torch_model=torch_model)
                                s_idx = int(np.argmax(s_probs))
                                last_boxes_and_preds.append((sub_box, s_idx, s_probs))

                    for b_item, p_idx, p_probs in last_boxes_and_preds:
                        lbl = f"{CLASS_NAMES[p_idx]} ({p_probs[p_idx]*100:.0f}%)"
                        draw_face_annotation(frame_bgr, b_item, lbl, EMOTION_COLORS_BGR[p_idx], probs=None)

                    writer.write(frame_bgr)
                    frame_idx += 1
                    if total_frames > 0 and frame_idx % 10 == 0:
                        pct = min(1.0, frame_idx / total_frames)
                        progress_bar.progress(pct, text=f"Đang xử lý khung hình {frame_idx}/{total_frames}...")

                elapsed_sec = time.perf_counter() - t_start
                cap.release()
                writer.release()
                detector.close()
                progress_bar.progress(1.0, text="Hoàn tất phân tích video!")

                st.session_state["video_analysis"] = {
                    "out_path": tfile_out.name,
                    "records": timeline_records,
                    "total_frames": frame_idx,
                    "elapsed_sec": elapsed_sec,
                    "fps": fps,
                }
                os.unlink(tfile_in.name)

        if "video_analysis" in st.session_state:
            va = st.session_state["video_analysis"]
            df_vid = pd.DataFrame(va["records"])

            if df_vid.empty:
                st.warning("Không phát hiện được khuôn mặt nào trong toàn bộ video.")
            else:
                dom_emotion = df_vid["Emotion"].value_counts().idxmax()
                dom_idx = CLASS_NAMES.index(dom_emotion)
                dom_pct = (df_vid["Emotion"].value_counts().max() / len(df_vid)) * 100.0
                proc_fps = va["total_frames"] / max(1e-5, va["elapsed_sec"])

                k1, k2, k3, k4 = st.columns(4)
                render_kpi_card("Cảm xúc chủ đạo", f"{EMOTION_EMOJI[dom_idx]} {dom_emotion}", f"{dom_pct:.1f}% thời lượng", EMOTION_COLORS_HEX[dom_idx], k1)
                render_kpi_card("Độ tin cậy TB", f"{df_vid['Confidence'].mean():.1f}%", "Trung bình toàn video", "#38bdf8", k2)
                render_kpi_card("Khung hình có mặt", f"{len(df_vid)} / {va['total_frames']}", f"Video {va['fps']:.0f} FPS", "#a78bfa", k3)
                render_kpi_card("Tốc độ xử lý", f"{proc_fps:.1f} FPS", f"Tổng {va['elapsed_sec']:.1f}s", "#34d399", k4)

                v_col1, v_col2 = st.columns([1.15, 1.0], gap="large")
                with v_col1:
                    st.markdown('<div class="section-label">🎥 Video kết quả đã gắn nhãn</div>', unsafe_allow_html=True)
                    with open(va["out_path"], "rb") as vf:
                        video_bytes = vf.read()
                    st.video(video_bytes)
                    st.download_button(
                        label="⬇️ Tải xuống Video đã gắn nhãn (.mp4)",
                        data=video_bytes,
                        file_name="fer_annotated_output.mp4",
                        mime="video/mp4",
                    )

                with v_col2:
                    st.markdown('<div class="section-label">🥧 Biểu đồ tròn tỷ lệ % cảm xúc</div>', unsafe_allow_html=True)
                    counts = df_vid["Emotion"].value_counts()
                    pie_labels = counts.index.tolist()
                    pie_vals = counts.values
                    pie_colors = [EMOTION_COLORS_HEX[CLASS_NAMES.index(e)] for e in pie_labels]

                    fig_pie, ax_pie = plt.subplots(figsize=(5.5, 4.0), dpi=150)
                    fig_pie.patch.set_facecolor(CHART_BG)
                    ax_pie.set_facecolor(CHART_BG)
                    _, texts, autotexts = ax_pie.pie(
                        pie_vals,
                        labels=pie_labels,
                        autopct="%1.1f%%",
                        startangle=140,
                        colors=pie_colors,
                        pctdistance=0.78,
                        textprops={"color": CHART_TEXT, "fontsize": 9.5},
                        wedgeprops=dict(width=0.45, edgecolor=CHART_BG, linewidth=2),
                    )
                    for at in autotexts:
                        at.set_fontsize(8.5)
                        at.set_fontweight("bold")
                        at.set_color("#0f172a")
                    ax_pie.set_title("Tỷ lệ phân bố cảm xúc toàn Video", fontsize=11, fontweight="bold", color=CHART_TEXT)
                    plt.tight_layout()
                    render_figure_card(fig_pie)

                st.markdown('<div class="section-label">📈 Biểu đồ biến thiên xác suất cảm xúc theo dòng thời gian (Timeline)</div>', unsafe_allow_html=True)
                fig_line, ax_line = plt.subplots(figsize=(12, 3.8), dpi=150)
                style_dark_axes(fig_line, ax_line)
                for idx, cls_name in enumerate(CLASS_NAMES):
                    ax_line.plot(
                        df_vid["Time_s"],
                        df_vid[cls_name],
                        label=cls_name,
                        color=EMOTION_COLORS_HEX[idx],
                        linewidth=2.0,
                        alpha=0.92,
                    )
                ax_line.set_xlabel("Thời gian (giây)", fontsize=10)
                ax_line.set_ylabel("Xác suất dự đoán (%)", fontsize=10)
                ax_line.set_ylim(-2, 105)
                ax_line.set_title("Diễn biến xác suất 7 lớp cảm xúc theo thời gian", fontsize=11.5, fontweight="bold")
                leg = ax_line.legend(loc="upper right", ncol=4, fontsize=8.5, frameon=True, facecolor="#1e293b", edgecolor=CHART_GRID)
                for text in leg.get_texts():
                    text.set_color(CHART_TEXT)
                ax_line.grid(True, linestyle="--", color=CHART_GRID, alpha=0.55)
                plt.tight_layout()
                render_figure_card(fig_line)

                csv_bytes = df_vid.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button(
                    label="📥 Xuất dữ liệu chi tiết từng khung hình (.csv)",
                    data=csv_bytes,
                    file_name="fer_video_timeline.csv",
                    mime="text/csv",
                )

    # ==========================================================================
    # TAB 3: NHẬN DIỆN TRỰC TIẾP QUA WEBCAM (REAL-TIME + TEMPORAL SMOOTHING)
    # ==========================================================================
    with tab3:
        st.subheader("Nhận diện Biểu cảm Trực tiếp qua Webcam (Real-time)")
        st.caption(
            f"Luồng xử lý: OpenCV Webcam → MediaPipe FaceDetection → ONNX Runtime (CPU) → "
            f"Temporal Smoothing (Deque N={smooth_window}, tự xóa vết cũ sau 15 khung hình mất mặt)."
        )

        if "webcam_running" not in st.session_state:
            st.session_state["webcam_running"] = False

        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([0.9, 1.1, 1.0, 1.3], vertical_alignment="bottom")
        with ctrl1:
            cam_index = st.number_input("Camera ID", min_value=0, max_value=5, value=0, step=1)
        with ctrl2:
            if st.button("▶️ Bắt đầu Webcam", type="primary", width="stretch"):
                st.session_state["webcam_running"] = True
        with ctrl3:
            if st.button("⏹️ Dừng Webcam", width="stretch"):
                st.session_state["webcam_running"] = False
        with ctrl4:
            capture_snap = st.button("📸 Chụp ảnh làm Báo cáo", width="stretch")

        cam_col, info_col = st.columns([1.45, 1.0], gap="large")
        frame_placeholder = cam_col.empty()
        status_placeholder = info_col.empty()
        prob_table_placeholder = info_col.empty()

        if st.session_state["webcam_running"]:
            if onnx_bundle is None and torch_model is None:
                st.error("Chưa nạp được mô hình `.onnx` hoặc `.pth` ở thanh bên trái!")
                st.session_state["webcam_running"] = False
            else:
                cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(int(cam_index))
                if not cap.isOpened() and os.name == "nt":
                    cap = cv2.VideoCapture(int(cam_index))
                if not cap.isOpened():
                    st.error(f"Không thể mở Webcam (Camera ID = {cam_index}). Hãy kiểm tra kết nối camera.")
                    st.session_state["webcam_running"] = False
                else:
                    detector = FaceDetectorWrapper(min_confidence=det_conf, model_selection=0)
                    prob_queue = deque(maxlen=smooth_window)
                    no_face_streak = 0
                    fps_ema = 0.0
                    prev_time = time.perf_counter()

                    try:
                        while st.session_state["webcam_running"]:
                            ret, frame_bgr = cap.read()
                            if not ret:
                                st.warning("Mất tín hiệu từ Webcam.")
                                break

                            frame_bgr = cv2.flip(frame_bgr, 1)
                            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                            boxes = detector.detect(frame_rgb, pad_ratio=pad_ratio)
                            current_probs = None
                            current_pred = None

                            if len(boxes) == 0:
                                no_face_streak += 1
                                if no_face_streak > 15:
                                    prob_queue.clear()
                            else:
                                no_face_streak = 0
                                primary_box = boxes[0]
                                x1, y1, x2, y2, _ = primary_box
                                blob = preprocess_face_rgb(frame_rgb[y1:y2, x1:x2])
                                raw_probs = predict_probs(blob, onnx_bundle=onnx_bundle, torch_model=torch_model)

                                prob_queue.append(raw_probs)
                                smoothed_probs = np.mean(prob_queue, axis=0)
                                pred_idx = int(np.argmax(smoothed_probs))

                                current_probs = smoothed_probs
                                current_pred = pred_idx

                                label_text = f"{CLASS_NAMES[pred_idx]}: {smoothed_probs[pred_idx]*100:.1f}%"
                                draw_face_annotation(
                                    frame_bgr,
                                    primary_box,
                                    label_text,
                                    EMOTION_COLORS_BGR[pred_idx],
                                    probs=smoothed_probs,
                                )

                                for sub_box in boxes[1:]:
                                    sx1, sy1, sx2, sy2, _ = sub_box
                                    s_blob = preprocess_face_rgb(frame_rgb[sy1:sy2, sx1:sx2])
                                    s_probs = predict_probs(s_blob, onnx_bundle=onnx_bundle, torch_model=torch_model)
                                    s_idx = int(np.argmax(s_probs))
                                    draw_face_annotation(
                                        frame_bgr,
                                        sub_box,
                                        f"{CLASS_NAMES[s_idx]}: {s_probs[s_idx]*100:.0f}%",
                                        EMOTION_COLORS_BGR[s_idx],
                                        probs=None,
                                    )

                            now = time.perf_counter()
                            inst_fps = 1.0 / max(1e-5, now - prev_time)
                            prev_time = now
                            fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

                            hud_text = (
                                f"FPS: {fps_ema:.1f} | Deque: {len(prob_queue)}/{smooth_window} | "
                                f"Engine: {'ONNX' if onnx_bundle else 'PyTorch'}"
                            )
                            cv2.rectangle(frame_bgr, (8, 8), (470, 38), (15, 23, 42), -1)
                            cv2.putText(
                                frame_bgr,
                                hud_text,
                                (16, 29),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (56, 189, 248),
                                2,
                                cv2.LINE_AA,
                            )

                            display_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                            # Streaming JPEG base64 mượt mà, tránh lỗi /media/ 404
                            render_image_card(display_rgb, fmt="JPEG", quality=82, target=frame_placeholder)

                            if capture_snap:
                                st.session_state["last_snapshot"] = display_rgb
                                capture_snap = False

                            with status_placeholder.container():
                                c_a, c_b = st.columns(2)
                                render_kpi_card("Tốc độ thực tế", f"{fps_ema:.1f} FPS", "Real-time CPU", "#34d399", c_a)
                                render_kpi_card(
                                    "Hàng đợi Deque",
                                    f"{len(prob_queue)} / {smooth_window}",
                                    "Đã xóa vết cũ" if no_face_streak > 15 else "Đang làm mượt",
                                    "#38bdf8",
                                    c_b,
                                )
                                if current_pred is not None:
                                    st.success(
                                        f"**{EMOTION_EMOJI[current_pred]} Nhãn hiện tại:** {CLASS_NAMES_VI[current_pred]} — **{current_probs[current_pred]*100:.1f}%**"
                                    )
                                else:
                                    st.warning(f"Không thấy khuôn mặt (Mất dấu: {no_face_streak}/15 frame)")

                            if current_probs is not None:
                                df_live = pd.DataFrame(
                                    {
                                        "Biểu cảm": CLASS_NAMES_VI,
                                        "Xác suất (%)": np.round(current_probs * 100.0, 1),
                                    }
                                )
                                prob_table_placeholder.dataframe(
                                    df_live,
                                    hide_index=True,
                                    width="stretch",
                                    column_config={
                                        "Xác suất (%)": st.column_config.ProgressColumn(
                                            "Xác suất (%)",
                                            format="%.1f%%",
                                            min_value=0.0,
                                            max_value=100.0,
                                        )
                                    },
                                )
                    finally:
                        cap.release()
                        detector.close()
        else:
            frame_placeholder.info("Nhấn **▶️ Bắt đầu Webcam** ở phía trên để chạy nhận diện trực tiếp.")

        if "last_snapshot" in st.session_state:
            st.markdown("---")
            st.markdown('<div class="section-label">📸 Ảnh chụp màn hình Demo gần nhất (dùng chèn Chương 4 Báo cáo)</div>', unsafe_allow_html=True)
            snap_col1, snap_col2 = st.columns([1.4, 1])
            render_image_card(st.session_state["last_snapshot"], target=snap_col1)
            snap_pil = Image.fromarray(st.session_state["last_snapshot"])
            buf = io.BytesIO()
            snap_pil.save(buf, format="PNG")
            snap_col2.download_button(
                "⬇️ Tải ảnh chụp Demo (.png)",
                data=buf.getvalue(),
                file_name="demo_webcam_screenshot.png",
                mime="image/png",
            )

    # ==========================================================================
    # TAB 4: TỔNG QUAN KIẾN TRÚC & KẾT QUẢ THỰC NGHIỆM
    # ==========================================================================
    with tab4:
        st.subheader("Tổng hợp Kết quả Thực nghiệm trên Tập chuẩn RAF-DB")
        st.caption(
            "Bảng số liệu đối chiếu đồng nhất 3 kiến trúc trên cùng tập kiểm tra RAF-DB Test (3.068 ảnh) "
            "với hàm mất mát Weighted Cross-Entropy + Label Smoothing (ε = 0.1) và bộ tối ưu AdamW."
        )

        df_table1 = pd.DataFrame(
            [
                {
                    "STT": 1,
                    "Mô hình": "Custom CNN (Baseline - 5 khối Conv)",
                    "Nhóm kiến trúc": "Huấn luyện từ đầu (From scratch)",
                    "Params (M)": 1.57,
                    "Accuracy (%)": 67.99,
                    "Macro-F1 (%)": 56.27,
                    "CPU FPS": "11.27",
                },
                {
                    "STT": 2,
                    "Mô hình": "EfficientNet-B0 (Tối ưu Độ chính xác)",
                    "Nhóm kiến trúc": "Transfer Learning (ImageNet)",
                    "Params (M)": 4.02,
                    "Accuracy (%)": 83.25,
                    "Macro-F1 (%)": 76.09,
                    "CPU FPS": "19.81",
                },
                {
                    "STT": 3,
                    "Mô hình": "MobileNetV3-Large (Triển khai Real-time)",
                    "Nhóm kiến trúc": "Transfer Learning Lightweight",
                    "Params (M)": 4.21,
                    "Accuracy (%)": 81.75,
                    "Macro-F1 (%)": 75.01,
                    "CPU FPS": "41.52 (ONNX: 85.10)",
                },
                {
                    "STT": 4,
                    "Mô hình": "Ensemble (MobileNetV3 + EfficientNet-B0) + TTA",
                    "Nhóm kiến trúc": "Kết hợp 2 mạng Pretrained",
                    "Params (M)": 8.23,
                    "Accuracy (%)": 84.88,
                    "Macro-F1 (%)": 78.28,
                    "CPU FPS": "-",
                },
            ]
        )

        st.dataframe(df_table1, hide_index=True, width="stretch")

        c_chart1, c_chart2 = st.columns(2, gap="large")
        with c_chart1:
            fig_cmp, ax_cmp = plt.subplots(figsize=(6.4, 4.0), dpi=150)
            style_dark_axes(fig_cmp, ax_cmp)
            models_short = ["Custom CNN", "MobileNetV3", "EfficientNet-B0", "Ensemble"]
            x = np.arange(len(models_short))
            w = 0.35
            b1 = ax_cmp.bar(x - w / 2, [67.99, 81.75, 83.25, 84.88], w, label="Accuracy (%)", color="#3b82f6")
            b2 = ax_cmp.bar(x + w / 2, [56.27, 75.01, 76.09, 78.28], w, label="Macro-F1 (%)", color="#34d399")
            for bar in list(b1) + list(b2):
                ax_cmp.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 1.2,
                    f"{bar.get_height():.2f}%",
                    ha="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=CHART_TEXT,
                )
            ax_cmp.set_xticks(x)
            ax_cmp.set_xticklabels(models_short, fontweight="bold", color=CHART_TEXT)
            ax_cmp.set_ylim(0, 98)
            ax_cmp.set_ylabel("Điểm số (%)")
            ax_cmp.set_title("So sánh Accuracy & Macro-F1 trên RAF-DB Test (V2)", fontweight="bold")
            leg = ax_cmp.legend(facecolor="#1e293b", edgecolor=CHART_GRID)
            for text in leg.get_texts():
                text.set_color(CHART_TEXT)
            ax_cmp.grid(axis="y", linestyle="--", color=CHART_GRID, alpha=0.55)
            ax_cmp.set_axisbelow(True)
            plt.tight_layout()
            render_figure_card(fig_cmp)

        with c_chart2:
            df_per_class = pd.DataFrame(
                {
                    "Lớp cảm xúc": CLASS_NAMES_VI,
                    "Số mẫu Test": [329, 74, 160, 1185, 478, 162, 680],
                    "Precision (%)": [77.01, 58.44, 57.23, 97.54, 79.22, 78.88, 78.01],
                    "Recall (%)": [87.54, 60.81, 59.38, 87.00, 84.52, 78.40, 82.94],
                    "F1-Score (%)": [81.93, 59.60, 58.28, 91.97, 81.78, 78.64, 80.40],
                }
            )
            st.markdown('<div class="section-label">📋 Chi tiết hiệu năng từng lớp (EfficientNet-B0 V2)</div>', unsafe_allow_html=True)
            st.dataframe(df_per_class, hide_index=True, width="stretch")

        st.markdown("---")
        st.markdown('<div class="section-label">🔄 Kiến trúc Pipeline Triển khai Sản phẩm Demo</div>', unsafe_allow_html=True)
        st.code(
            "Input (Ảnh tĩnh / Video / Live Webcam)\n"
            "   │\n"
            "   ▼\n"
            "[1] Phát hiện khuôn mặt: MediaPipe FaceDetection + Tiled Scan cho ảnh xa (Padding +5% giữ trán, cằm)\n"
            "   │\n"
            "   ▼\n"
            "[2] Tiền xử lý chuẩn hóa: Resize(224×224) → RGB [0,1] → Chuẩn hóa ImageNet (μ, σ)\n"
            "   │\n"
            "   ▼\n"
            "[3] Suy luận phân loại: MobileNetV3-Large ONNX CPU (85.1 FPS, tăng tốc 3.00x) hoặc Ensemble (84.88% Acc)\n"
            "   │\n"
            "   ├──► Tab 1 (Ảnh tĩnh): TTA 4-view + Trích xuất bản đồ nhiệt Grad-CAM từ lớp tích chập cuối (XAI)\n"
            "   └──► Tab 2 & Tab 3 (Video / Webcam): Làm mượt chuỗi thời gian Deque(N=7), tự reset nếu mất mặt > 15 frames",
            language="text",
        )


if __name__ == "__main__":
    main()
