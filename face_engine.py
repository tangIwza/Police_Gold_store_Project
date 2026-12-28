import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Read an image supporting Unicode/Thai file paths on Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: str, img: np.ndarray) -> bool:
    """Write an image supporting Unicode/Thai file paths on Windows."""
    try:
        ext = os.path.splitext(path)[1] or ".jpg"
        success, encoded = cv2.imencode(ext, img)
        if success:
            encoded.tofile(path)
            return True
        return False
    except Exception:
        return False


class FaceEngine:
    """
    One-Shot Face Detection & Recognition Engine using OpenCV Zoo SOTA models:
    - Face Detection: YuNet (fast, accurate on small/angled faces in CCTV)
    - Face Recognition: SFace (128-D normalized face embeddings with cosine similarity)
    """

    def __init__(self, models_dir: str, db_dir: str):
        self.models_dir = Path(models_dir)
        self.db_dir = Path(db_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)

        self.yunet_path = self.models_dir / "face_detection_yunet_2023mar.onnx"
        self.sface_path = self.models_dir / "face_recognition_sface_2021dec.onnx"

        self.detector = None
        self.recognizer = None

        # Registered targets: { name: {"embedding": np.ndarray, "image_path": str, "face_crop": np.ndarray} }
        self.targets: Dict[str, dict] = {}
        self.cosine_threshold: float = 0.363  # OpenCV SFace official default threshold for Cosine similarity

    def ensure_models(self, status_callback=None) -> None:
        """Download ONNX models if not present and initialize YuNet + SFace."""
        if not self.yunet_path.exists():
            if status_callback:
                status_callback("กำลังดาวน์โหลดโมเดลตรวจจับใบหน้า (YuNet)...")
            urllib.request.urlretrieve(YUNET_URL, str(self.yunet_path))

        if not self.sface_path.exists():
            if status_callback:
                status_callback("กำลังดาวน์โหลดโมเดลจดจำใบหน้า (SFace)...")
            urllib.request.urlretrieve(SFACE_URL, str(self.sface_path))

        if status_callback:
            status_callback("กำลังโหลดโมเดล AI เข้าสู่ระบบ...")

        self.detector = cv2.FaceDetectorYN.create(
            model=str(self.yunet_path),
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            model=str(self.sface_path),
            config="",
        )
        self.load_saved_targets()
        if status_callback:
            status_callback("พร้อมใช้งาน (YuNet + SFace โหลดสำเร็จ)")

    def detect_faces(self, bgr_img: np.ndarray) -> np.ndarray:
        """Return detected faces array of shape (N, 15)."""
        if self.detector is None or bgr_img is None:
            return np.empty((0, 15))
        h, w = bgr_img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr_img)
        if faces is None:
            return np.empty((0, 15))
        return faces

    def extract_embedding(self, bgr_img: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        """Align face and extract 128-D feature vector."""
        aligned_face = self.recognizer.alignCrop(bgr_img, face_row)
        feature = self.recognizer.feature(aligned_face)
        return feature, aligned_face

    def register_target_from_image(
        self, name: str, image_path: str
    ) -> Tuple[bool, str, Optional[np.ndarray]]:
        """
        Register a target person from 1 reference image.
        If multiple faces exist in the image, picks the largest face.
        """
        img = imread_unicode(image_path)
        if img is None:
            return False, "ไม่สามารถอ่านไฟล์รูปภาพได้", None

        faces = self.detect_faces(img)
        if len(faces) == 0:
            return False, "ไม่พบใบหน้าในรูปภาพนี้ กรุณาใช้รูปที่เห็นใบหน้าชัดเจน", None

        # Pick largest face by area (w * h)
        largest_idx = int(np.argmax(faces[:, 2] * faces[:, 3]))
        best_face = faces[largest_idx]

        feature, aligned_crop = self.extract_embedding(img, best_face)

        # Save to db folder for persistence
        safe_name = "".join(c for c in name if c not in r'\/:*?"<>|').strip()
        if not safe_name:
            safe_name = f"Target_{len(self.targets) + 1}"

        save_img_path = self.db_dir / f"{safe_name}.jpg"
        save_feat_path = self.db_dir / f"{safe_name}.npy"

        imwrite_unicode(str(save_img_path), aligned_crop)
        np.save(str(save_feat_path), feature)

        self.targets[safe_name] = {
            "embedding": feature,
            "image_path": str(save_img_path),
            "face_crop": aligned_crop,
        }

        return True, f"บันทึกใบหน้า '{safe_name}' สำเร็จ", aligned_crop

    def remove_target(self, name: str) -> None:
        if name in self.targets:
            del self.targets[name]
        img_p = self.db_dir / f"{name}.jpg"
        npy_p = self.db_dir / f"{name}.npy"
        if img_p.exists():
            img_p.unlink()
        if npy_p.exists():
            npy_p.unlink()

    def load_saved_targets(self) -> None:
        """Load previously registered target faces from disk."""
        self.targets.clear()
        for npy_file in self.db_dir.glob("*.npy"):
            name = npy_file.stem
            img_file = self.db_dir / f"{name}.jpg"
            try:
                feature = np.load(str(npy_file))
                crop = imread_unicode(str(img_file)) if img_file.exists() else None
                self.targets[name] = {
                    "embedding": feature,
                    "image_path": str(img_file),
                    "face_crop": crop,
                }
            except Exception:
                continue

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, List[dict]]:
        """
        Detect all faces in a frame and compare against registered targets.
        Returns annotated frame and list of match dictionaries.
        """
        annotated = frame.copy()
        detections_info = []

        if self.detector is None or self.recognizer is None:
            return annotated, detections_info

        faces = self.detect_faces(frame)
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            conf = float(face[-1])

            best_name = "Unknown"
            best_score = 0.0
            is_match = False

            if len(self.targets) > 0:
                feature, aligned = self.extract_embedding(frame, face)
                for target_name, data in self.targets.items():
                    score = float(
                        self.recognizer.match(
                            feature,
                            data["embedding"],
                            cv2.FaceRecognizerSF_FR_COSINE,
                        )
                    )
                    if score > best_score:
                        best_score = score
                        best_name = target_name

                if best_score >= self.cosine_threshold:
                    is_match = True
                else:
                    best_name = "Unknown"
            else:
                aligned = None

            # Draw bounding box and landmarks
            color = (0, 230, 118) if is_match else (0, 140, 255)  # Green for target match, Orange for unknown
            thickness = 3 if is_match else 2
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)

            # Draw 5 facial landmarks (eyes, nose, mouth corners)
            landmarks = face[4:14].reshape((5, 2)).astype(int)
            for lx, ly in landmarks:
                cv2.circle(annotated, (lx, ly), 2, color, -1)

            # Label text
            similarity_pct = min(100.0, max(0.0, best_score * 100.0))
            if is_match:
                label = f"MATCH: {best_name} ({similarity_pct:.1f}%)"
            else:
                label = f"Unknown ({similarity_pct:.1f}%)" if self.targets else f"Face ({conf*100:.0f}%)"

            # Background banner for text
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_y = max(y - 10, th + 10)
            cv2.rectangle(
                annotated,
                (x, label_y - th - 8),
                (x + tw + 10, label_y + 4),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (x + 5, label_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (15, 15, 15) if is_match else (255, 255, 255),
                2,
            )

            if is_match:
                detections_info.append(
                    {
                        "name": best_name,
                        "score": best_score,
                        "bbox": (x, y, w, h),
                        "face_crop": aligned,
                    }
                )

        return annotated, detections_info
