"""
detection.py — Person detection using YOLOv8 (Ultralytics)
Optimized for multi-scale accuracy (Close-up and Distant).
"""

import cv2
import numpy as np
from ultralytics import YOLO
from utils import Config, draw_text


class PersonDetector:

    def __init__(self,
                 model_path: str = Config.YOLO_MODEL,
                 confidence: float = Config.CONFIDENCE_THRESHOLD):

        self.model = YOLO(model_path)
        # Bumping to 0.35 filters out background noise like clothes/furniture
        # while keeping the model sensitive enough for distant people.
        self.confidence = 0.35 

        # WiderPerson human-related classes:
        # 0: Pedestrian (Far), 1: Rider, 2: Partially-visible (Close)
        self.person_classes = [0, 1, 2]

    def detect(self, frame: np.ndarray) -> list[list[float]]:

        if frame is None:
            return []

        # --- FIX 1: TYPE SAFETY ---
        # Ensure frame is uint8 (0-255). If it's float32 from CSRNet, YOLO is blinded.
        if frame.dtype != np.uint8:
            if frame.max() <= 1.05:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = frame.astype(np.uint8)

        # --- FIX 2: UNIVERSAL SCALE INFERENCE ---
        # 1. imgsz=640: Standardizes the 'vision' of the model.
        # 2. augment=True: The 'Magic Bullet'. It allows the model to see you
        #    even when you are too close (zoomed in) by scaling internally.
        # 3. agnostic_nms=True: Essential for close-ups to prevent multiple 
        #    overlapping boxes for the same person.
        results = self.model.predict(
            source=frame, 
            conf=self.confidence, 
            imgsz=640, 
            iou=0.45,
            classes=self.person_classes,
            augment=True, 
            agnostic_nms=True,
            verbose=False
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                # Coordinate extraction
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                
                detections.append([
                    float(x1), float(y1), float(x2), float(y2), conf
                ])

        return detections

    @staticmethod
    def draw_detections(frame: np.ndarray,
                        detections: list[list[float]]) -> None:

        for det in detections:
            x1, y1, x2, y2, conf = det
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            # Reverted to Green (0, 255, 0) as requested
            box_color = (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            label = f"Person {conf:.0%}"
            draw_text(frame, label, (x1, y1 - 5),
                      color=box_color, scale=0.45, thickness=1)