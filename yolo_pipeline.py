"""
yolo_pipeline.py — Live Crowd Monitoring using YOLOv8 and WiderPerson classes.
"""

import cv2
import sys
import numpy as np
from detection import PersonDetector
from tracking import PersonTracker
from density import DensityEstimator
from anomaly import AnomalyDetector
from utils import Config, CSVLogger, FPSCounter, draw_text

class CrowdMonitor:
    def __init__(self, source, use_roi=False):
        self.source = source
        self.use_roi = use_roi
        self.running = False
        self._roi = None

        # Initialize components
        self.detector = PersonDetector()
        
        # --- FIX: WIDERPERSON CLASS MAPPING ---
        # 0:pedestrian, 1:rider, 2:partially-visible
        self.detector.person_classes = Config.TARGET_CLASSES
        self.detector.confidence = 0.35 # Increased to reduce background clothes detection

        self.tracker = PersonTracker()
        self.density = DensityEstimator()
        self.anomaly = AnomalyDetector()

        self.logger = CSVLogger()
        self.fps = FPSCounter()

    def select_roi(self, frame):
        # Resize large frames to make ROI selection manageable
        display_h, display_w = 480, 640
        temp_frame = cv2.resize(frame, (display_w, display_h))
        roi = cv2.selectROI("Select ROI — ENTER to confirm", temp_frame, fromCenter=False)
        cv2.destroyWindow("Select ROI — ENTER to confirm")
        
        if roi == (0, 0, 0, 0):
            return None
            
        # Scale ROI back to original frame size if needed
        h, w = frame.shape[:2]
        x, y, rw, rh = roi
        return (
            int(x * w / display_w),
            int(y * h / display_h),
            int(rw * w / display_w),
            int(rh * h / display_h)
        )

    def start(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open source: {self.source}")
            return

        self.running = True

        if self.use_roi:
            ret, first_frame = cap.read()
            if ret:
                self._roi = self.select_roi(first_frame)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            # --- THE CLOSE-RANGE FIX ---
            # Do NOT resize 'frame_proc' before detection. 
            # Let the PersonDetector handle the full-resolution pixels.
            frame_proc = frame.copy()

            if self._roi:
                x, y, w, h = self._roi
                frame_proc = frame_proc[y:y+h, x:x+w]

            # 2. DETECTION (Passes full res for better close-up feature extraction)
            detections = self.detector.detect(frame_proc)

            # 3. TRACKING
            tracks = self.tracker.update(frame_proc, detections)
            
            # Use tracker count, fallback to detection count
            count = len(tracks) if len(tracks) > 0 else len(detections)

            # 4. ANALYSIS
            level, color = self.density.classify(count)
            
            # Use the YOLO specific threshold for beeping
            is_anomaly = count > Config.OVERCROWDING_LIMIT_YOLO
            
            # 5. DRAWING
            if len(tracks) > 0:
                self.tracker.draw_tracks(frame_proc, tracks)
            else:
                self.detector.draw_detections(frame_proc, detections)

            self.density.draw_density_badge(frame_proc, count, level, color)
            
            # --- FIX: Send list of messages instead of boolean to avoid TypeError ---
            if is_anomaly:
                self.anomaly.draw_warning(frame_proc, ["OVERCROWDING ALERT"])

            fps_val = self.fps.tick()
            status_info = f"FPS: {fps_val:.1f} | People: {count}"
            draw_text(frame_proc, status_info, (15, 30), 
                      color=(0, 255, 0), scale=0.6, thickness=2)

            # 6. LOGGING & DISPLAY
            self.logger.log(count, level)
            
            # Resize ONLY for display to fit on screen
            display_frame = cv2.resize(frame_proc, (800, 600))
            cv2.imshow(Config.WINDOW_NAME, display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=0)
    parser.add_argument("--roi", action="store_true")
    args = parser.parse_args()

    src = int(args.source) if str(args.source).isdigit() else args.source
    monitor = CrowdMonitor(source=src, use_roi=args.roi)
    monitor.start()