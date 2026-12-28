import base64
import asyncio
import functools
import os
import pathlib
import shutil
import subprocess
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
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from face_engine import FaceEngine

# Fix Linux-trained PosixPath pickle checkpoints on Windows
if os.name == "nt":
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
FACE_MODELS_DIR = MODELS_DIR / "face"
FACE_DB_DIR = BASE_DIR / "targets_db"
FACE_CAPTURES_DIR = BASE_DIR / "face_captures"
CAPTURES_DIR = BASE_DIR / "captures"
LABELS_DIR = BASE_DIR / "labels_out"
STATIC_DIR = BASE_DIR / "static"
VIDEOS_DIR = BASE_DIR / "uploads"
SAMPLE_IMAGES_DIR = VIDEOS_DIR / "sample_images"

for _d in (
    MODELS_DIR,
    FACE_MODELS_DIR,
    FACE_DB_DIR,
    FACE_CAPTURES_DIR,
    CAPTURES_DIR,
    LABELS_DIR,
    STATIC_DIR,
    VIDEOS_DIR,
    SAMPLE_IMAGES_DIR,
):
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
        MODELS_DIR / "clip_overfit_yolo11n_reviewed_v3.pt",
        MODELS_DIR / "clip_overfit_yolo11n_reviewed_v2.pt",
        MODELS_DIR / "combined50.pt",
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
        "combined50.pt": "Combined 50 · YOLOv5s · weapon",
        "e01.pt": "E01 · V4 50 epochs · weapon",
        "clip_overfit_yolo11n_reviewed_v2.pt": "คลิป Drive · ปรับ label รอบ 2 · YOLO11n",
        "clip_overfit_yolo11n_reviewed_v3.pt": "คลิป Drive · ปรับ label รอบ 3 · YOLO11n",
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
        2: (230, 120, 20),   # Helmet: Blue (BGR)
    }

    WEAPON_CLASS_NAMES: Dict[int, str] = {
        0: "knife",
        1: "pistol",
    }

    def __init__(self, model_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ultralytics_device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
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

        if "_yolo11s_" in path.name or path.name.startswith("clip_overfit_yolo11n"):
            from ultralytics import YOLO
            net = YOLO(str(path), task="detect")
            if net.names not in ({0: "weapon"}, {0: "knife", 1: "weapon", 2: "helmet"}):
                raise ValueError("Expected a single weapon class")
            self.yolo_model = net
            self.frcnn_model = None
            self.architecture = "YOLO11s Object Detector"
            self.raw_names = net.names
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
        if self.architecture == "YOLO11s Object Detector":
            image_size = 960 if self.model_path.name in {
                "clip_overfit_yolo11n_expanded.pt", "clip_overfit_yolo11n_confidence.pt",
                "clip_overfit_yolo11n_reviewed_v2.pt"
            } else 640
            try:
                result = self.yolo_model.predict(frame, imgsz=image_size, device=self.ultralytics_device,
                    conf=self.conf_threshold, iou=self.iou_threshold, max_det=100, verbose=False)[0]
            except RuntimeError:
                if self.ultralytics_device != "mps":
                    raise
                self.ultralytics_device = "cpu"
                result = self.yolo_model.predict(frame, imgsz=image_size, device="cpu",
                    conf=self.conf_threshold, iou=self.iou_threshold, max_det=100, verbose=False)[0]
            return [dict(class_id=int(cid), class_name=self.raw_names[int(cid)], confidence=round(score, 2),
                         bbox=[round(x) for x in (x1, y1, x2, y2)])
                    for x1,y1,x2,y2,score,cid in result.boxes.data.cpu().tolist()]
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
                if raw_name == "weapon":
                    cid, cname = raw_id, "weapon"
                elif "knife" in raw_name or raw_id == 0:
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

        counts = {"knife": 0, "pistol": 0, "weapon": 0, "helmet": 0}
        yolo_txt_lines: List[str] = []

        scale_factor = max(0.6, min(2.2, min(w, h) / 720.0))
        box_thickness = max(3, int(round(4.0 * scale_factor)))
        font_scale = 0.80 * scale_factor
        font_thickness = max(2, int(round(2.0 * scale_factor)))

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
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 0), box_thickness + 3)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)

            label = f"{cname.upper()} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            label_x = max(0, min(x1, w - tw - 12))
            label_y1 = y1 - th - 12 if y1 >= th + 12 else min(h - th - 12, y1 + box_thickness)
            label_y2 = label_y1 + th + 10
            cv2.rectangle(annotated, (label_x, label_y1), (label_x + tw + 12, label_y2), (0, 0, 0), -1)
            cv2.putText(
                annotated,
                label,
                (label_x + 6, label_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thickness,
                cv2.LINE_AA,
            )

        knives_cnt = counts["knife"]
        pistols_cnt = counts["pistol"]
        total_weapons = counts["knife"] + counts["pistol"] + counts["weapon"]

        if counts["weapon"]:
            threat_status = "WEAPON_DETECTED"
            is_safe = False
        elif pistols_cnt > 0 and knives_cnt > 0:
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

        if self.raw_names != {0: "knife", 1: "weapon", 2: "helmet"}:
            # Top HUD status overlay
            hud_color = (40, 180, 60) if is_safe else (38, 38, 225)
            status_label = "SAFE / CLEAR" if is_safe else "WEAPON ALERT"
            hud_text = (
                f"{status_label}: Pistols={pistols_cnt} | Knives={knives_cnt} [{self.model_path.name}]"
            )
            if self.raw_names == {0: "weapon"}:
                hud_text = f"Weapons={total_weapons} [{self.model_path.name}]"
            elif self.raw_names == {0: "knife", 1: "weapon", 2: "helmet"}:
                hud_text = f"WEAPON {counts['weapon']}  KNIFE {knives_cnt}  HELMET {counts['helmet']}"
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
        self.is_paused: bool = False
        self.worker: Optional[threading.Thread] = None
        self.stream_revision: int = 0
        self.stream_error: str = ""
        self.control_lock = threading.RLock()
        self.source: str = "0"
        self.fps: float = 0.0
        self.latest_jpeg: Optional[bytes] = None
        self.frame_number: int = 0
        self.analysis_fps_limit: int = 5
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
        self.total_generic_detected = 0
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
        runtime.total_generic_detected += c.get("weapon", 0)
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
            message=f"[{source_tag}] Detected {info['total_boxes']} weapon(s) [{engine.model_path.name}]",
        )


def camera_worker():
    prev_time = time.monotonic()
    failed_reads = 0
    is_video_file = Path(runtime.source).is_file()
    source_fps = runtime.cap.get(cv2.CAP_PROP_FPS) if is_video_file else 0
    if not 0 < source_fps <= 240:
        source_fps = 0
    try:
        while runtime.is_running and runtime.cap is not None:
            if runtime.is_paused:
                time.sleep(0.1)
                prev_time = time.monotonic()
                continue
            frame_start = time.monotonic()
            ret, frame = runtime.cap.read()
            if not ret or frame is None:
                if not str(runtime.source).isdigit() and os.path.exists(str(runtime.source)):
                    failed_reads += 1
                    if failed_reads > 1:
                        raise RuntimeError("ไม่สามารถอ่านเฟรมวิดีโอได้")
                    runtime.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.05)
                continue
            failed_reads = 0

            annotated, info = engine.predict_frame(frame)
            record_stream_detection(annotated, info, source_tag="Video/Stream")

            now = time.monotonic()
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
                    runtime.frame_number += 1

            target_fps = runtime.analysis_fps_limit
            if is_video_file and source_fps:
                for _ in range(max(0, round(source_fps / target_fps) - 1)):
                    if not runtime.is_running or runtime.is_paused or not runtime.cap.grab():
                        break
            remaining = 1.0 / target_fps - (time.monotonic() - frame_start)
            while remaining > 0 and runtime.is_running and not runtime.is_paused:
                time.sleep(min(remaining, 0.05))
                remaining = 1.0 / target_fps - (time.monotonic() - frame_start)
    except Exception as exc:
        runtime.stream_error = f"วิดีโอหยุดเนื่องจากข้อผิดพลาด: {exc}"
        runtime.is_running = False
        runtime.is_paused = False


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
        "is_paused": runtime.is_paused,
        "stream_revision": runtime.stream_revision,
        "stream_error": runtime.stream_error,
        "analysis_fps_limit": runtime.analysis_fps_limit,
        "source": runtime.source,
        "fps": runtime.fps if runtime.is_running else 0.0,
        "threshold": round(engine.conf_threshold, 2),
        "model_name": engine.model_path.name,
        "architecture": engine.architecture,
        "available_models": list_available_models(),
        "task": "detect",
        "classes": engine.raw_names,
        "current_prediction": runtime.current_prediction,
        "total_frames_tested": runtime.total_frames_tested,
        "total_knives_detected": runtime.total_knives_detected,
        "total_pistols_detected": runtime.total_pistols_detected,
        "total_generic_detected": runtime.total_generic_detected,
        "sample_video_available": sample_video_exists,
        "last_labeled_video_url": runtime.last_labeled_video_url,
    }


@app.post("/api/threshold")
def set_threshold(req: ThresholdRequest):
    engine.conf_threshold = max(0.05, min(0.95, float(req.threshold)))
    return {"success": True, "threshold": engine.conf_threshold}


class AnalysisRateRequest(BaseModel):
    fps: int


@app.post("/api/video/analysis-rate")
def set_analysis_rate(req: AnalysisRateRequest):
    if req.fps not in (5, 10, 15):
        raise HTTPException(status_code=400, detail="รองรับ 5, 10 หรือ 15 FPS")
    runtime.analysis_fps_limit = req.fps
    return {"success": True, "fps": req.fps}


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


def serialized_video_control(func):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        with runtime.control_lock:
            return func(*args, **kwargs)
    return wrapped


@app.post("/api/camera/start")
@serialized_video_control
def start_camera(req: CameraStartRequest):
    if runtime.worker is not None or runtime.cap is not None:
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
    runtime.is_paused = False
    runtime.stream_error = ""
    runtime.stream_revision += 1
    with runtime.lock:
        runtime.latest_jpeg = None
    runtime.is_running = True
    runtime.add_log(
        "SYSTEM",
        {"knife": 0, "pistol": 0},
        0,
        message=f"Started Gun & Knife video/stream detection (Source: {Path(src_str).name if not src_str.isdigit() else src_str})",
    )
    runtime.worker = threading.Thread(target=camera_worker, daemon=True)
    runtime.worker.start()
    return {"success": True, "source": src_str}


@app.post("/api/camera/stop")
@serialized_video_control
def stop_camera():
    runtime.is_running = False
    runtime.is_paused = False
    if runtime.worker is not None:
        runtime.worker.join(timeout=10)
        if runtime.worker.is_alive():
            raise HTTPException(status_code=503, detail="กำลังหยุดวิดีโอ กรุณาลองอีกครั้ง")
        runtime.worker = None
    if runtime.cap is not None:
        runtime.cap.release()
        runtime.cap = None
    runtime.latest_jpeg = None
    return {"success": True}


@app.post("/api/video/pause")
@serialized_video_control
def pause_video():
    if not runtime.is_running or not Path(runtime.source).is_file():
        raise HTTPException(status_code=400, detail="ยังไม่มีคลิปวิดีโอที่กำลังเล่น")
    runtime.is_paused = True
    return {"success": True, "is_paused": True}


@app.post("/api/video/resume")
@serialized_video_control
def resume_video():
    if not runtime.is_running or not Path(runtime.source).is_file():
        raise HTTPException(status_code=400, detail="ยังไม่มีคลิปวิดีโอที่หยุดไว้")
    runtime.is_paused = False
    return {"success": True, "is_paused": False}


@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    safe_name = "".join(c for c in (file.filename or "test_video.mp4") if c not in r'\/:*?"<>|')
    save_path = VIDEOS_DIR / safe_name
    content = await file.read()
    with open(save_path, "wb") as f:
        f.write(content)

    return start_camera(CameraStartRequest(source=str(save_path)))


@app.get("/api/videos")
def list_videos():
    supported = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    return {"videos": [
        {"filename": path.name, "size_bytes": path.stat().st_size}
        for path in sorted(VIDEOS_DIR.iterdir(), key=lambda p: (not p.name.startswith("Drive_"), p.name.lower()))
        if path.is_file() and path.name.startswith("Drive_") and path.suffix.lower() in supported
    ]}


class VideoSelection(BaseModel):
    filename: str


@app.post("/api/videos/play")
def play_saved_video(req: VideoSelection):
    if Path(req.filename).name != req.filename:
        raise HTTPException(status_code=400, detail="ชื่อไฟล์วิดีโอไม่ถูกต้อง")
    path = VIDEOS_DIR / req.filename
    if not path.is_file() or path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=404, detail="ไม่พบไฟล์วิดีโอ")
    return start_camera(CameraStartRequest(source=str(path)))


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
    runtime.total_generic_detected += c.get("weapon", 0)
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
        message=f"[Image: {orig_filename}] Detected {info['total_boxes']} object(s) [{engine.model_path.name}]",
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


async def mjpeg_generator():
    sent_frame = -1
    while True:
        with runtime.lock:
            frame_bytes = runtime.latest_jpeg
            frame_number = runtime.frame_number
        if frame_bytes and frame_number != sent_frame:
            sent_frame = frame_number
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        await asyncio.sleep(0.05)


@app.get("/api/video_feed")
def video_feed():
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/logs")
def get_logs():
    return {"logs": runtime.logs}


@app.delete("/api/logs")
def clear_logs():
    runtime.logs.clear()
    return {"success": True}


def open_folder(folder: Path):
    try:
        if os.name == "nt":
            os.startfile(str(folder))
        else:
            subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(folder)], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HTTPException(status_code=500, detail="ไม่สามารถเปิดโฟลเดอร์บนเครื่องเซิร์ฟเวอร์ได้") from exc
    return {"success": True}


@app.post("/api/open_captures")
def open_captures():
    return open_folder(CAPTURES_DIR)


@app.post("/api/open_labels")
def open_labels():
    return open_folder(LABELS_DIR)


# ==============================================================================
# FACE RECOGNITION (YuNet + SFace) ENGINE & /api/face/* ENDPOINTS
# ==============================================================================
face_engine = FaceEngine(str(FACE_MODELS_DIR), str(FACE_DB_DIR))
face_engine.ensure_models()


class FaceRuntime:
    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running: bool = False
        self.source: str = "0"
        self.fps: float = 0.0
        self.latest_jpeg: Optional[bytes] = None
        self.frame_number: int = 0
        self.worker: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.control_lock = threading.RLock()
        self.logs: List[dict] = []
        self.last_log_time: Dict[str, float] = {}
        self.active_detections: List[dict] = []
        self.total_matches_count: int = 0

    def add_log(
        self,
        event_type: str,
        name: str,
        score: float,
        snapshot_url: str = "",
        message: str = "",
    ):
        entry = {
            "id": int(time.time() * 1000) + len(self.logs),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "time_short": datetime.now().strftime("%H:%M:%S"),
            "type": event_type,  # "MATCH", "SYSTEM", "REGISTER"
            "name": name,
            "score": round(score * 100, 1),
            "snapshot_url": snapshot_url,
            "message": message,
        }
        self.logs.insert(0, entry)
        if len(self.logs) > 120:
            self.logs = self.logs[:120]


face_runtime = FaceRuntime()
face_runtime.add_log(
    "SYSTEM",
    "System",
    1.0,
    message=f"Face Recognition Engine (YuNet + SFace) initialized with {len(face_engine.targets)} target(s).",
)


def _record_face_matches(annotated: np.ndarray, matches: List[dict], source_tag: str = "Camera"):
    now = time.time()
    for m in matches:
        name = m["name"]
        score = m["score"]
        last_t = face_runtime.last_log_time.get(name, 0.0)
        if now - last_t >= 3.0:
            face_runtime.last_log_time[name] = now
            face_runtime.total_matches_count += 1
            ts_file = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"match_{name}_{ts_file}.jpg"
            snap_path = FACE_CAPTURES_DIR / filename
            imwrite_unicode(str(snap_path), annotated)
            face_runtime.add_log(
                "MATCH",
                name,
                score,
                snapshot_url=f"/face_captures/{filename}",
                message=f"[{source_tag}] Target '{name}' detected ({score * 100:.1f}%)",
            )


def face_camera_worker():
    prev_time = time.time()
    while face_runtime.is_running and face_runtime.cap is not None:
        ret, frame = face_runtime.cap.read()
        if not ret or frame is None:
            if not str(face_runtime.source).isdigit() and os.path.exists(str(face_runtime.source)):
                face_runtime.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            time.sleep(0.05)
            continue

        annotated, matches = face_engine.process_frame(frame)

        now = time.time()
        dt = max(1e-4, now - prev_time)
        face_runtime.fps = round(1.0 / dt, 1)
        prev_time = now

        face_runtime.active_detections = [
            {"name": m["name"], "score": round(m["score"] * 100, 1)} for m in matches
        ]
        _record_face_matches(annotated, matches, source_tag="CCTV/Video")

        disp = annotated
        if disp.shape[1] > 1280:
            scale = 1280.0 / disp.shape[1]
            disp = cv2.resize(disp, (1280, int(disp.shape[0] * scale)), interpolation=cv2.INTER_AREA)

        ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if ok:
            with face_runtime.lock:
                face_runtime.latest_jpeg = buf.tobytes()
                face_runtime.frame_number += 1

        time.sleep(0.01)


@app.get("/api/face/status")
def get_face_status():
    return {
        "is_running": face_runtime.is_running,
        "source": face_runtime.source,
        "fps": face_runtime.fps if face_runtime.is_running else 0.0,
        "threshold": round(face_engine.cosine_threshold, 3),
        "targets_count": len(face_engine.targets),
        "total_matches": face_runtime.total_matches_count,
        "active_detections": face_runtime.active_detections if face_runtime.is_running else [],
    }


@app.get("/api/face/targets")
def get_face_targets():
    result = []
    for name, data in face_engine.targets.items():
        crop = data.get("face_crop")
        result.append(
            {
                "name": name,
                "image_base64": img_to_base64(crop, quality=88),
                "dimensions": "128-D SFace Vector",
                "status": "Active",
            }
        )
    return {"targets": result}


@app.post("/api/face/targets")
async def register_face_target(name: str = Form(...), file: UploadFile = File(...)):
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image file")

    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image file")

    faces = face_engine.detect_faces(img)
    if len(faces) == 0:
        raise HTTPException(
            status_code=400,
            detail="ไม่พบใบหน้าในรูปภาพนี้ กรุณาใช้รูปภาพที่เห็นใบหน้าชัดเจน",
        )

    largest_idx = int(np.argmax(faces[:, 2] * faces[:, 3]))
    best_face = faces[largest_idx]
    feature, aligned_crop = face_engine.extract_embedding(img, best_face)

    safe_name = "".join(c for c in name if c not in r'\/:*?"<>|').strip()
    if not safe_name:
        safe_name = f"Target_{len(face_engine.targets) + 1}"

    save_img_path = FACE_DB_DIR / f"{safe_name}.jpg"
    save_feat_path = FACE_DB_DIR / f"{safe_name}.npy"

    imwrite_unicode(str(save_img_path), aligned_crop)
    np.save(str(save_feat_path), feature)

    face_engine.targets[safe_name] = {
        "embedding": feature,
        "image_path": str(save_img_path),
        "face_crop": aligned_crop,
    }

    face_runtime.add_log(
        "REGISTER",
        safe_name,
        1.0,
        message=f"Registered 1-Shot Target Profile: '{safe_name}'",
    )

    return {
        "success": True,
        "name": safe_name,
        "message": f"บันทึกใบหน้าเป้าหมาย '{safe_name}' สำเร็จ",
        "image_base64": img_to_base64(aligned_crop, quality=88),
    }


@app.delete("/api/face/targets/{name}")
def delete_face_target(name: str):
    face_engine.remove_target(name)
    face_runtime.add_log("SYSTEM", name, 0.0, message=f"Removed target '{name}' from database.")
    return {"success": True}


@app.post("/api/face/threshold")
def set_face_threshold(req: ThresholdRequest):
    face_engine.cosine_threshold = max(0.20, min(0.80, float(req.threshold)))
    return {"success": True, "threshold": face_engine.cosine_threshold}


@app.post("/api/face/camera/start")
def start_face_camera(req: CameraStartRequest):
    with face_runtime.control_lock:
        if face_runtime.is_running:
            stop_face_camera()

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
                detail=f"ไม่สามารถเปิดกล้องหรือไฟล์วิดีโอจาก '{src_str}' ได้ กรุณาตรวจสอบการเชื่อมต่อกล้อง หรือสลับไปใช้โหมด Browser Webcam",
            )

        face_runtime.cap = cap
        face_runtime.source = src_str
        face_runtime.is_running = True
        face_runtime.active_detections = []
        face_runtime.add_log(
            "SYSTEM",
            "Camera",
            1.0,
            message=f"Started Face CCTV/Video stream (Source: {Path(src_str).name if not src_str.isdigit() else src_str})",
        )
        face_runtime.worker = threading.Thread(target=face_camera_worker, daemon=True)
        face_runtime.worker.start()
        return {"success": True, "source": src_str}


@app.post("/api/face/videos/play")
def play_face_saved_video(req: VideoSelection):
    if Path(req.filename).name != req.filename:
        raise HTTPException(status_code=400, detail="ชื่อไฟล์วิดีโอไม่ถูกต้อง")
    path = VIDEOS_DIR / req.filename
    if not path.is_file() or path.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(status_code=404, detail="ไม่พบไฟล์วิดีโอ")
    return start_face_camera(CameraStartRequest(source=str(path)))


@app.post("/api/face/camera/stop")
def stop_face_camera():
    with face_runtime.control_lock:
        face_runtime.is_running = False
        if face_runtime.worker is not None:
            face_runtime.worker.join(timeout=5)
            face_runtime.worker = None
        if face_runtime.cap is not None:
            face_runtime.cap.release()
            face_runtime.cap = None
        face_runtime.latest_jpeg = None
        face_runtime.active_detections = []
        face_runtime.add_log("SYSTEM", "Camera", 0.0, message="Stopped Face CCTV/Video stream.")
        return {"success": True}


@app.post("/api/face/process_frame")
def process_face_frame(req: FrameRequest):
    raw_b64 = req.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    img_bytes = base64.b64decode(raw_b64)
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid frame")

    annotated, matches = face_engine.process_frame(frame)
    _record_face_matches(annotated, matches, source_tag="Webcam/Image")

    return {
        "annotated_base64": img_to_base64(annotated, quality=88),
        "matches": [{"name": m["name"], "score": round(m["score"] * 100, 1)} for m in matches],
    }


async def face_mjpeg_generator():
    sent_frame = -1
    while True:
        with face_runtime.lock:
            frame_bytes = face_runtime.latest_jpeg
            frame_number = face_runtime.frame_number
        if frame_bytes and frame_number != sent_frame:
            sent_frame = frame_number
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        await asyncio.sleep(0.04)


@app.get("/api/face/video_feed")
def face_video_feed():
    return StreamingResponse(
        face_mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/face/logs")
def get_face_logs():
    return {"logs": face_runtime.logs}


@app.delete("/api/face/logs")
def clear_face_logs():
    face_runtime.logs.clear()
    return {"success": True}


@app.post("/api/face/open_captures")
def open_face_captures():
    return open_folder(FACE_CAPTURES_DIR)


app.mount("/captures", StaticFiles(directory=str(CAPTURES_DIR)), name="captures")
app.mount("/face_captures", StaticFiles(directory=str(FACE_CAPTURES_DIR)), name="face_captures")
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

