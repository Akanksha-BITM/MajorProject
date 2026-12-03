"""
Optimized Surveillance Engine
================================
Production pipeline: YOLOv8n (detection) + ResNet18-LSTM (temporal classification)

VRAM strategy (4 GB RTX 3050)
------------------------------
• YOLOv8n runs at half precision (FP16) → ~400 MB VRAM
• LSTM inference uses torch.no_grad() + autocast → ~200 MB peak
• Frame buffer is a deque (O(1) pop) instead of list.pop(0) (O(n))
• BGR→RGB conversion and resize happen once per frame
"""

import os
import time
import threading
from collections import deque

import cv2
import numpy as np
import torch
from torch.amp import autocast
from ultralytics import YOLO
import torchvision.transforms as T

from core.models import CNNLSTM

# ── Inference transforms (no augmentation) ────────────────────────────────────
_INFER_TRANSFORM = T.Compose([
    T.ToPILImage(),
    T.Resize((112, 112)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


class SurveillanceEngine:
    """
    Real-time surveillance engine.

    Parameters
    ----------
    yolo_model   : YOLOv8 weights file (use 'yolov8n.pt' for lowest VRAM)
    lstm_path    : Path to trained CNN-LSTM weights
    seq_length   : Number of frames in the LSTM sliding window
    half         : Use FP16 for YOLO inference (recommended on CUDA)
    """

    def __init__(
        self,
        yolo_model : str = "yolov8n.pt",
        lstm_path  : str | None = None,
        seq_length : int = 16,
        half       : bool = True,
    ):
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_length = seq_length
        self._lock      = threading.Lock()

        # ── YOLOv8 ─────────────────────────────────────────────────────────
        print(f"[Engine] Loading YOLO: {yolo_model}")
        self.yolo = YOLO(yolo_model)
        # FP16 only on CUDA; avoids dtype mismatch on CPU
        self._yolo_half = half and self.device.type == "cuda"

        # ── Optional YOLOv8 classifier ──────────────────────────────────────
        self.cls_model = None
        cls_path = "runs/classify/suspicious_activity_cls/weights/best.pt"
        if os.path.exists(cls_path):
            self.cls_model = YOLO(cls_path)
            print(f"[Engine] Loaded YOLOv8 classifier: {cls_path}")

        # ── CNN-LSTM temporal model ─────────────────────────────────────────
        self.lstm_model = None
        # Resolve default LSTM path relative to the project if not provided.
        if lstm_path is None:
            # core/detection.py -> go up one level to project package root and into models/
            repo_root = os.path.dirname(os.path.dirname(__file__))
            lstm_path = os.path.join(repo_root, "models", "cnn_lstm_v2_best.pth")

        if os.path.exists(lstm_path):
            print(f"[Engine] Loading CNN-LSTM: {lstm_path}")
            self.lstm_model = CNNLSTM(num_classes=2).to(self.device)
            try:
                state = torch.load(lstm_path, map_location=self.device)
                # Handle torch.compile wrapper prefix
                clean = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
                self.lstm_model.load_state_dict(clean)
                self.lstm_model.eval()
                print(f"[Engine] CNN-LSTM loaded successfully.")
            except Exception as e:
                print(f"[Engine] Error loading weights: {e}")
                print(f"[Engine] Warning: Continuing with uninitialized LSTM. Please retrain.")
                self.lstm_model = None # Fallback to no LSTM if weights are bad
        else:
            print(f"[Engine] Warning: CNN-LSTM weights not found at {lstm_path}")

        # ── State ───────────────────────────────────────────────────────────
        self.frame_buffer    = deque(maxlen=seq_length)   # O(1) ops
        self.alert_callback  = None
        self.is_running      = True

        # Violence persistence counter (hysteresis)
        # Threshold is intentionally high because the model was trained on a
        # small dataset (150/150 videos) and val_acc peaked at ~64%.
        self.violence_counter   = 0
        self.violence_threshold = 10    # consecutive frames before alert fires
        self.violence_cooldown  = 90    # seconds between repeat alerts

        self.alert_cooldowns: dict[str, float] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def set_alert_callback(self, callback):
        self.alert_callback = callback

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process one BGR frame and return an annotated BGR frame.
        Thread-safe via internal lock.
        """
        if frame is None or np.mean(frame) < 10:
            return frame

        with self._lock:
            # Preprocess frame for LSTM buffer (112×112 normalised tensor)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t_rgb = np.array(cv2.resize(rgb, (112, 112)), dtype=np.uint8)
            self.frame_buffer.append(_INFER_TRANSFORM(t_rgb))  # [3, 112, 112]

            annotated = frame.copy()
            violence_this_frame = False

            # ── CNN-LSTM inference ──────────────────────────────────────────
            if self.lstm_model and len(self.frame_buffer) == self.seq_length:
                seq = torch.stack(list(self.frame_buffer)).unsqueeze(0)  # [1,T,C,H,W]
                seq = seq.to(self.device, non_blocking=True)

                with torch.no_grad(), autocast("cuda", enabled=self.device.type == "cuda"):
                    logits = self.lstm_model(seq)
                    prob   = torch.softmax(logits, dim=1)[0]

                violence_prob = prob[1].item()
                if violence_prob > 0.70:  # Increased sensitivity (was 0.82)
                    violence_this_frame = True
                    cv2.putText(
                        annotated,
                        f"LSTM: VIOLENCE {violence_prob:.2f}",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 0, 255), 2,
                    )

            # ── YOLOv8 object detection ─────────────────────────────────────
            results = self.yolo(
                frame, verbose=False, half=self._yolo_half
            )[0]

            for box in results.boxes.data.tolist():
                x1, y1, x2, y2, conf, cls_id = box
                label = self.yolo.names[int(cls_id)]

                if label == "person" and conf > 0.55:
                    cv2.rectangle(
                        annotated,
                        (int(x1), int(y1)), (int(x2), int(y2)),
                        (0, 255, 0), 2,
                    )
                    cv2.putText(
                        annotated,
                        f"Person {conf:.2f}",
                        (int(x1), int(y1) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                    )
                    # NOTE: Intrusion alert removed — fires on every person and
                    # generates constant false positives in normal environments.

                    # YOLOv8 classifier check (only if LSTM not already flagging)
                    if self.cls_model and not violence_this_frame:
                        cls_res = self.cls_model(frame, verbose=False)[0]
                        cls_name  = self.cls_model.names[cls_res.probs.top1]
                        cls_conf  = cls_res.probs.top1conf.item()
                        if cls_name == "fight" and cls_conf > 0.80:
                            violence_this_frame = True

            # ── Violence persistence logic ──────────────────────────────────
            if violence_this_frame:
                self.violence_counter += 1
                if self.violence_counter >= self.violence_threshold:
                    self._trigger_alert(
                        "Violence",
                        "Sustained violence detected!",
                        cooldown=self.violence_cooldown,
                    )
                    cv2.putText(
                        annotated, "!!! VIOLENCE !!!",
                        (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 255), 3,
                    )
            else:
                # Slow decay (hysteresis)
                self.violence_counter = max(0, self.violence_counter - 1)

            return annotated

    def stop(self):
        self.is_running = False

    # ── Internal ──────────────────────────────────────────────────────────────

    def _trigger_alert(self, alert_type: str, message: str, cooldown: float = 5.0):
        now = time.time()
        last = self.alert_cooldowns.get(alert_type, 0.0)
        if now - last >= cooldown:
            self.alert_cooldowns[alert_type] = now
            if self.alert_callback:
                self.alert_callback({
                    "type"      : alert_type,
                    "message"   : message,
                    "timestamp" : time.strftime("%H:%M:%S"),
                })
