import base64
import os
import pathlib
import shutil
import sys
import threading
import time
import types
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Fix Linux-trained PosixPath pickle checkpoints on Windows
pathlib.PosixPath = pathlib.WindowsPath

# Compatibility shim for YOLOv5 expecting ultralytics.yolo.utils.checks
try:
    import ultralytics.utils.checks as _ul_checks

    if "ultralytics.yolo" not in sys.modules:
        _yolo_mod = types.ModuleType("ultralytics.yolo")
        _yolo_utils = types.ModuleType("ultralytics.yolo.utils")
        _yolo_utils.checks = _ul_checks
        _yolo_mod.utils = _yolo_utils
        sys.modules["ultralytics.yolo"] = _yolo_mod
        sys.modules["ultralytics.yolo.utils"] = _yolo_utils
        sys.modules["ultralytics.yolo.utils.checks"] = _ul_checks
except Exception:
    pass

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
YOLOV5_ROOT = RESULTS_DIR / "yolov5"
if str(YOLOV5_ROOT) not in sys.path:
    sys.path.insert(0, str(YOLOV5_ROOT))

from models.common import DetectMultiBackend  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_boxes  # noqa: E402

MODELS_DIR = BASE_DIR / "models"
CAPTURES_DIR = BASE_DIR / "captures"
LABELS_DIR = BASE_DIR / "labels_out"
STATIC_DIR = BASE_DIR / "static"
VIDEOS_DIR = BASE_DIR / "uploads"
SAMPLE_IMAGES_DIR = VIDEOS_DIR / "sample_images"

for _d in (MODELS_DIR, CAPTURES_DIR, LABELS_DIR, STATIC_DIR, VIDEOS_DIR, SAMPLE_IMAGES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    try:
        ext = os.path.splitext(path)[1] or ".jpg"
        success, encoded = cv2.imencode(ext, img)
        if success:
            encoded.tofile(path)
            return True
        return False
    except Exception:
        return False


def img_to_base64(bgr_img: Optional[np.ndarray], quality: int = 86) -> str:
    if bgr_img is None:
        return ""
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def find_initial_model() -> Path:
    candidates = [
        MODELS_DIR / "yolov5s_best_100ep.pt",
        MODELS_DIR / "yolov5s_best_10ep.pt",
        RESULTS_DIR / "yolov5" / "yolov5" / "runs" / "train" / "exp3" / "weights" / "best.pt",
        RESULTS_DIR / "yolov5" / "runs" / "train" / "exp2" / "weights" / "best.pt",
        MODELS_DIR / "frcnn-mobilenetv3.pt",
        RESULTS_DIR / "frcnn-mobilenetv3.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return MODELS_DIR / "yolov5s_best_100ep.pt"


def list_available_models() -> List[dict]:
    items = []
    descriptions = {
        "yolov5s_best_100ep.pt": "YOLOv5s Best (100 Epochs — mAP@0.5: 92.5%)",
        "yolov5s_best_10ep.pt": "YOLOv5s (10 Epochs — mAP@0.5: 86.0%)",
        "frcnn-mobilenetv3.pt": "Faster R-CNN MobileNetV3 (COCO 3-Class)",
    }
    for p in sorted(MODELS_DIR.glob("*")):
        if p.suffix.lower() in (".pt", ".onnx"):
            items.append(
                {
                    "filename": p.name,
                    "label": descriptions.get(p.name, p.name),
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                }
            )
    return items


class WeaponDetectionEngine:
    """
    Unified Inference & Auto-Labeling Engine for Gun & Knife Detection
    Supports:
      - YOLOv5 custom weights (yolov5s_best_100ep.pt, yolov5s_best_10ep.pt)
      - Faster R-CNN MobileNetV3 (frcnn-mobilenetv3.pt)
      - Ultralytics YOLOv8/ONNX models if uploaded
    Target Classes:
      0: knife (มีด / อาวุธมีคม)
      1: pistol (ปืนพก / อาวุธปืน)
    """

    CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
        0: (15, 155, 245),   # Knife: Bright Amber/Orange (BGR)
        1: (45, 45, 235),    # Pistol/Gun: Crimson Red (BGR)
    }

    WEAPON_CLASS_NAMES: Dict[int, str] = {
        0: "knife",
        1: "pistol",
    }

    def __init__(self, model_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.conf_threshold: float = 0.25
        self.iou_threshold: float = 0.45
        self.model_path: Path = Path(model_path)
        self.architecture: str = "YOLOv5s"
        self.yolo_model = None
        self.frcnn_model = None
        self.raw_names: Dict[int, str] = {0: "knife", 1: "pistol"}
        self._load_weights(self.model_path)

    def _load_weights(self, path: Path):
        path = Path(path)
        if "frcnn" in path.name.lower():
            frcnn = torch.load(str(path), map_location=self.device, weights_only=False)
            frcnn.to(self.device)
            frcnn.eval()
            self.frcnn_model = frcnn
            self.yolo_model = None
            self.architecture = "Faster R-CNN MobileNetV3"
            self.raw_names = {0: "weapon", 1: "knife", 2: "pistol"}
            self.model_path = path
            return

        # Load YOLOv5 via DetectMultiBackend
        model = DetectMultiBackend(str(path), device=self.device, fp16=False)
        self.yolo_model = model
        self.frcnn_model = None
        self.architecture = "YOLOv5s Object Detector"
        raw = getattr(model, "names", {0: "knife", 1: "pistol"})
        if isinstance(raw, list):
            self.raw_names = {i: str(v) for i, v in enumerate(raw)}
        elif isinstance(raw, dict):
            self.raw_names = {int(k): str(v) for k, v in raw.items()}
        else:
            self.raw_names = {0: "knife", 1: "pistol"}
        self.model_path = path

    def reload_model(self, new_model_path: Path):
        self._load_weights(new_model_path)

    def _predict_frcnn(self, frame: np.ndarray) -> List[dict]:
        h, w = frame.shape[:2]
        resized = cv2.resize(frame, (600, 600), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255.0

        with torch.no_grad():
            outputs = self.frcnn_model([tensor])[0]

        boxes = outputs["boxes"].detach().cpu().numpy()
        scores = outputs["scores"].detach().cpu().numpy()
        labels = outputs["labels"].detach().cpu().numpy()

        sx = w / 600.0
        sy = h / 600.0
        detections: List[dict] = []

        for box, score, label in zip(boxes, scores, labels):
            if float(score) < self.conf_threshold:
                continue
            lbl = int(label)
            # In COCO dataset from notebook: 0='weapon', 1='knife', 2='pistol'
            if lbl == 1:
                cid, cname = 0, "knife"
            elif lbl == 2:
                cid, cname = 1, "pistol"
            else:
                cid, cname = 1, "pistol"

            x1 = max(0, min(w - 1, int(round(box[0] * sx))))
            y1 = max(0, min(h - 1, int(round(box[1] * sy))))
            x2 = max(0, min(w - 1, int(round(box[2] * sx))))
            y2 = max(0, min(h - 1, int(round(box[3] * sy))))

            detections.append(
                {
                    "class_id": cid,
                    "class_name": cname,
                    "confidence": round(float(score), 2),
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return detections

    def _predict_yolov5(self, frame: np.ndarray) -> List[dict]:
        h, w = frame.shape[:2]
        im = letterbox(frame, 640, stride=self.yolo_model.stride, auto=self.yolo_model.pt)[0]
        im = im.transpose((2, 0, 1))[::-1]  # BGR to RGB, HWC to CHW
        im = np.ascontiguousarray(im)

        im_t = torch.from_numpy(im).to(self.device).float() / 255.0
        if im_t.ndimension() == 3:
            im_t = im_t.unsqueeze(0)

        with torch.no_grad():
            pred = self.yolo_model(im_t)
            pred = non_max_suppression(
                pred,
                conf_thres=self.conf_threshold,
                iou_thres=self.iou_threshold,
                classes=None,
                agnostic=False,
                max_det=100,
            )

        detections: List[dict] = []
        det = pred[0]
        if det is not None and len(det):
            det[:, :4] = scale_boxes(im_t.shape[2:], det[:, :4], frame.shape).round()
            for *xyxy, conf, cls in det.cpu().numpy():
                raw_id = int(cls)
                raw_name = str(self.raw_names.get(raw_id, raw_id)).lower()
                if "knife" in raw_name or raw_id == 0:
                    cid, cname = 0, "knife"
                else:
                    cid, cname = 1, "pistol"

                x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)

                detections.append(
                    {
                        "class_id": cid,
                        "class_name": cname,
                        "confidence": round(float(conf), 2),
                        "bbox": [x1, y1, x2, y2],
                    }
                )
        return detections

    def predict_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, dict]:
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        if self.frcnn_model is not None:
            detections = self._predict_frcnn(frame)
        else:
            detections = self._predict_yolov5(frame)

        counts = {"knife": 0, "pistol": 0}
        yolo_txt_lines: List[str] = []

        scale_factor = max(0.6, min(2.2, min(w, h) / 720.0))
        box_thickness = max(2, int(round(2.6 * scale_factor)))
        font_scale = 0.60 * scale_factor
        font_thickness = max(1, int(round(1.8 * scale_factor)))

        for det in detections:
            cid = det["class_id"]
            cname = det["class_name"]
            conf = det["confidence"]
            x1, y1, x2, y2 = det["bbox"]

            if cname in counts:
                counts[cname] += 1

            xc = ((x1 + x2) / 2.0) / w
            yc = ((y1 + y2) / 2.0) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            yolo_txt_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

            color = self.CLASS_COLORS.get(cid, (45, 45, 235))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

            label = f"{cname.upper()} {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            label_y1 = max(0, y1 - th - 10)
            label_y2 = label_y1 + th + 10
            cv2.rectangle(annotated, (x1, label_y1), (x1 + tw + 12, label_y2), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 6, label_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA,
            )

        knives_cnt = counts["knife"]
        pistols_cnt = counts["pistol"]
        total_weapons = knives_cnt + pistols_cnt

        if pistols_cnt > 0 and knives_cnt > 0:
            threat_status = "CRITICAL_MULTI"
            is_safe = False
        elif pistols_cnt > 0:
            threat_status = "PISTOL_DETECTED"
            is_safe = False
        elif knives_cnt > 0:
            threat_status = "KNIFE_DETECTED"
            is_safe = False
        else:
            threat_status = "CLEAR"
            is_safe = True

        # Top HUD status overlay
        hud_color = (40, 180, 60) if is_safe else (38, 38, 225)
        status_label = "SAFE / CLEAR" if is_safe else "WEAPON ALERT"
        hud_text = (
            f"{status_label}: Pistols={pistols_cnt} | Knives={knives_cnt} [{self.model_path.name}]"
        )
        (htw, hth), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.95, font_thickness)
        cv2.rectangle(annotated, (14, 14), (14 + htw + 24, 14 + hth + 18), (15, 23, 42), -1)
        cv2.rectangle(annotated, (14, 14), (20, 14 + hth + 18), hud_color, -1)
        cv2.putText(
            annotated,
            hud_text,
            (28, 14 + hth + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.95,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

        if not is_safe:
            cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), (38, 38, 225), max(3, box_thickness))

        info = {
            "total_boxes": total_weapons,
            "counts": counts,
            "threat_status": threat_status,
            "is_safe": is_safe,
            "detections": detections,
            "yolo_labels_txt": "\n".join(yolo_txt_lines),
        }
        return annotated, info


engine = WeaponDetectionEngine(find_initial_model())


class RuntimeState:
    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running: bool = False
        self.source: str = "0"
        self.fps: float = 0.0
        self.latest_jpeg: Optional[bytes] = None
        self.lock = threading.Lock()

        self.current_prediction: dict = {
            "total_boxes": 0,
            "counts": {"knife": 0, "pistol": 0},
            "threat_status": "READY",
            "is_safe": True,
            "detections": [],
            "yolo_labels_txt": "",
        }
        self.logs: List[dict] = []
        self.last_log_time: float = 0.0
        self.total_frames_tested: int = 0
        self.total_knives_detected: int = 0
        self.total_pistols_detected: int = 0
        self.last_labeled_video_url: str = ""

    def add_log(
        self,
        event_type: str,
        counts: Dict[str, int],
        total_boxes: int,
        snapshot_url: str = "",
        label_url: str = "",
        message: str = "",
    ):
        entry = {
            "id": int(time.time() * 1000) + len(self.logs),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "type": event_type,
            "counts": counts,
            "total_boxes": total_boxes,
            "snapshot_url": snapshot_url,
            "label_url": label_url,
            "message": message,
        }
        self.logs.insert(0, entry)
        if len(self.logs) > 120:
            self.logs = self.logs[:120]


runtime = RuntimeState()
runtime.add_log(
    "SYSTEM",
    {"knife": 0, "pistol": 0},
    0,
    message=f"Initialized Gun & Knife Detection Workbench with '{engine.model_path.name}' ({engine.architecture})",
)


def record_stream_detection(annotated: np.ndarray, info: dict, source_tag: str = "Stream"):
    runtime.total_frames_tested += 1
    runtime.current_prediction = info
    now = time.time()

    c = info["counts"]
    if info["total_boxes"] > 0 and (now - runtime.last_log_time >= 2.5):
        runtime.last_log_time = now
        runtime.total_knives_detected += c.get("knife", 0)
        runtime.total_pistols_detected += c.get("pistol", 0)

        ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_name = f"weapon_{ts_file}.jpg"
        txt_name = f"weapon_{ts_file}.txt"

        imwrite_unicode(str(CAPTURES_DIR / img_name), annotated)
        (LABELS_DIR / txt_name).write_text(info["yolo_labels_txt"], encoding="utf-8")

        runtime.add_log(
            info["threat_status"],
            c,
            info["total_boxes"],
            snapshot_url=f"/captures/{img_name}",
            label_url=f"/labels_out/{txt_name}",
            message=f"[{source_tag}] Detected {info['total_boxes']} weapon(s) (pistol: {c['pistol']}, knife: {c['knife']})",
        )


def camera_worker():
    prev_time = time.time()
    while runtime.is_running and runtime.cap is not None:
        ret, frame = runtime.cap.read()
        if not ret or frame is None:
            if not str(runtime.source).isdigit() and os.path.exists(str(runtime.source)):
                runtime.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            time.sleep(0.05)
            continue

        annotated, info = engine.predict_frame(frame)
        record_stream_detection(annotated, info, source_tag="Video/Stream")

        now = time.time()
        runtime.fps = round(1.0 / max(1e-4, now - prev_time), 1)
        prev_time = now

        disp = annotated
        if disp.shape[1] > 1280:
            scale = 1280.0 / disp.shape[1]
            disp = cv2.resize(disp, (1280, int(disp.shape[0] * scale)), interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if ok:
            with runtime.lock:
                runtime.latest_jpeg = buf.tobytes()

        time.sleep(0.01)


app = FastAPI(title="Gun & Knife Detection & Auto-Labeling Workbench (YOLOv5s & Faster R-CNN)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CameraStartRequest(BaseModel):
    source: str = "0"


class ThresholdRequest(BaseModel):
    threshold: float


class SelectModelRequest(BaseModel):
    filename: str


class FrameRequest(BaseModel):
    image_base64: str


@app.get("/api/status")
def get_status():
    sample_video_exists = (VIDEOS_DIR / "Gun_Knife_Sample_Video.mp4").exists()
    return {
        "is_running": runtime.is_running,
        "source": runtime.source,
        "fps": runtime.fps if runtime.is_running else 0.0,
        "threshold": round(engine.conf_threshold, 2),
        "model_name": engine.model_path.name,
        "architecture": engine.architecture,
        "available_models": list_available_models(),
        "task": "detect",
        "classes": engine.WEAPON_CLASS_NAMES,
        "current_prediction": runtime.current_prediction,
        "total_frames_tested": runtime.total_frames_tested,
        "total_knives_detected": runtime.total_knives_detected,
        "total_pistols_detected": runtime.total_pistols_detected,
        "sample_video_available": sample_video_exists,
        "last_labeled_video_url": runtime.last_labeled_video_url,
    }


@app.post("/api/threshold")
def set_threshold(req: ThresholdRequest):
    engine.conf_threshold = max(0.05, min(0.95, float(req.threshold)))
    return {"success": True, "threshold": engine.conf_threshold}


@app.post("/api/select_model")
def select_model(req: SelectModelRequest):
    target = MODELS_DIR / req.filename
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"ไม่พบไฟล์โมเดล '{req.filename}'")
    try:
        engine.reload_model(target)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"โหลดโมเดลไม่สำเร็จ: {e}")

    runtime.add_log(
        "SYSTEM",
        {"knife": 0, "pistol": 0},
        0,
        message=f"Switched active model to '{engine.model_path.name}' ({engine.architecture})",
    )
    return {
        "success": True,
        "model_name": engine.model_path.name,
        "architecture": engine.architecture,
    }


@app.post("/api/upload_model")
async def upload_model(file: UploadFile = File(...)):
    filename = file.filename or "best.pt"
    if not filename.lower().endswith((".pt", ".onnx")):
        raise HTTPException(status_code=400, detail="รองรับเฉพาะไฟล์โมเดลนามสกุล .pt หรือ .onnx เท่านั้น")

    save_path = MODELS_DIR / filename
    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    try:
        engine.reload_model(save_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"ไม่สามารถโหลดไฟล์โมเดลได้: {e}")

    runtime.add_log(
        "SYSTEM",
        {"knife": 0, "pistol": 0},
        0,
        message=f"Uploaded and activated model weights '{filename}' ({engine.architecture})",
    )
    return {
        "success": True,
        "model_name": engine.model_path.name,
        "architecture": engine.architecture,
    }


@app.post("/api/camera/start")
def start_camera(req: CameraStartRequest):
    if runtime.is_running:
        stop_camera()

    src_str = req.source.strip()
    source = int(src_str) if src_str.isdigit() else src_str

    if isinstance(source, int):
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise HTTPException(
            status_code=400,
            detail=f"ไม่สามารถเปิดกล้องหรือไฟล์วิดีโอจาก '{src_str}' ได้",
        )

    runtime.cap = cap
    runtime.source = src_str
    runtime.is_running = True
    runtime.add_log(
        "SYSTEM",
        {"knife": 0, "pistol": 0},
        0,
        message=f"Started Gun & Knife video/stream detection (Source: {Path(src_str).name if not src_str.isdigit() else src_str})",
    )
    threading.Thread(target=camera_worker, daemon=True).start()
    return {"success": True, "source": src_str}


@app.post("/api/camera/stop")
def stop_camera():
    runtime.is_running = False
    time.sleep(0.1)
    if runtime.cap is not None:
        runtime.cap.release()
        runtime.cap = None
    runtime.latest_jpeg = None
    return {"success": True}


@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    safe_name = "".join(c for c in (file.filename or "test_video.mp4") if c not in r'\/:*?"<>|')
    save_path = VIDEOS_DIR / safe_name
    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    return start_camera(CameraStartRequest(source=str(save_path)))


@app.post("/api/play_sample_video")
def play_sample_video():
    sample_path = VIDEOS_DIR / "Gun_Knife_Sample_Video.mp4"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="ไม่พบไฟล์วิดีโอตัวอย่าง")
    return start_camera(CameraStartRequest(source=str(sample_path)))


@app.post("/api/export_labeled_video")
def export_labeled_video():
    src_path = Path(runtime.source)
    if not src_path.exists() or not src_path.is_file():
        sample_path = VIDEOS_DIR / "Gun_Knife_Sample_Video.mp4"
        if sample_path.exists():
            src_path = sample_path
        else:
            raise HTTPException(status_code=400, detail="กรุณาอัปโหลดหรือเลือกไฟล์วิดีโอก่อนส่งออก")

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="ไม่สามารถเปิดไฟล์วิดีโอต้นฉบับได้")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 960)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 540)

    if orig_w > 1280:
        out_w = 1280
        out_h = int(round(orig_h * (1280.0 / orig_w)))
    else:
        out_w, out_h = orig_w, orig_h

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_name = f"labeled_{src_path.stem}_{ts}.mp4"
    out_path = CAPTURES_DIR / out_name

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))

    frames_count = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        if (frame.shape[1], frame.shape[0]) != (out_w, out_h):
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        annotated, _ = engine.predict_frame(frame)
        writer.write(annotated)
        frames_count += 1

    cap.release()
    writer.release()

    runtime.last_labeled_video_url = f"/captures/{out_name}"
    runtime.add_log(
        "SYSTEM",
        {"knife": 0, "pistol": 0},
        frames_count,
        snapshot_url="",
        message=f"Exported full labeled video '{out_name}' ({frames_count} frames) to captures/",
    )
    return {
        "success": True,
        "video_url": runtime.last_labeled_video_url,
        "filename": out_name,
        "frames_processed": frames_count,
    }


@app.post("/api/process_frame")
def process_frame(req: FrameRequest):
    raw_b64 = req.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    img_bytes = base64.b64decode(raw_b64)
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid frame")

    annotated, info = engine.predict_frame(frame)
    record_stream_detection(annotated, info, source_tag="Webcam")

    return {
        "annotated_base64": img_to_base64(annotated),
        "prediction": info,
    }


def _process_and_save_single_image(frame: np.ndarray, orig_filename: str) -> dict:
    annotated, info = engine.predict_frame(frame)
    runtime.total_frames_tested += 1
    runtime.current_prediction = info

    c = info["counts"]
    runtime.total_knives_detected += c.get("knife", 0)
    runtime.total_pistols_detected += c.get("pistol", 0)

    ts_file = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    safe_stem = (
        "".join(ch for ch in Path(orig_filename).stem if ch.isalnum() or ch in ("_", "-"))[:30]
        or "image"
    )
    img_filename = f"labeled_{safe_stem}_{ts_file}.jpg"
    txt_filename = f"labeled_{safe_stem}_{ts_file}.txt"

    imwrite_unicode(str(CAPTURES_DIR / img_filename), annotated)
    (LABELS_DIR / txt_filename).write_text(info["yolo_labels_txt"], encoding="utf-8")

    runtime.add_log(
        info["threat_status"],
        c,
        info["total_boxes"],
        snapshot_url=f"/captures/{img_filename}",
        label_url=f"/labels_out/{txt_filename}",
        message=f"[Image: {orig_filename}] Detected {info['total_boxes']} object(s) (pistol: {c['pistol']}, knife: {c['knife']})",
    )

    return {
        "filename": orig_filename,
        "annotated_base64": img_to_base64(annotated, quality=90),
        "snapshot_url": f"/captures/{img_filename}",
        "label_url": f"/labels_out/{txt_filename}",
        "prediction": info,
    }


@app.post("/api/test_image")
async def test_single_image(file: UploadFile = File(...)):
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="ไม่สามารถอ่านไฟล์รูปภาพนี้ได้")

    return _process_and_save_single_image(frame, file.filename or "image.jpg")


@app.post("/api/test_sample_images")
def test_sample_images():
    sample_files = sorted(SAMPLE_IMAGES_DIR.glob("*.jpg"))
    if not sample_files:
        raise HTTPException(status_code=404, detail="ไม่พบรูปภาพตัวอย่างในระบบ")

    results = []
    for p in sample_files:
        frame = cv2.imread(str(p))
        if frame is None:
            continue
        results.append(_process_and_save_single_image(frame, p.name))

    return {"results": results}


def mjpeg_generator():
    while runtime.is_running:
        with runtime.lock:
            frame_bytes = runtime.latest_jpeg
        if frame_bytes:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.03)


@app.get("/api/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/logs")
def get_logs():
    return {"logs": runtime.logs}


@app.delete("/api/logs")
def clear_logs():
    runtime.logs.clear()
    return {"success": True}


@app.post("/api/open_captures")
def open_captures():
    try:
        os.startfile(str(CAPTURES_DIR))
    except Exception:
        pass
    return {"success": True}


@app.post("/api/open_labels")
def open_labels():
    try:
        os.startfile(str(LABELS_DIR))
    except Exception:
        pass
    return {"success": True}


app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="captures")
app.mount("/labels_out", StaticFiles(directory=str(LABELS_DIR)), name="labels_out")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


if __name__ == "__main__":
    port = 8075
    url = f"http://localhost:{port}"
    print(f"Starting Gun & Knife Detection Workbench Server at {url}")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")

