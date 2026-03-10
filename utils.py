"""
utils.py — Configuration, logging, and helper utilities.
Central place for all system thresholds, logging, and drawing helpers.
"""

import csv
import os
import time
import yaml
from datetime import datetime

import cv2
import numpy as np


# =============================================================================
# CONFIGURATION
# =============================================================================

def load_config(config_path="config.yaml"):
    """Loads the YAML config and handles path normalization."""
    if not os.path.exists(config_path):
        print(f"[WARN] {config_path} not found. Using internal defaults.")
        return {}
        
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            return config if config else {}
    except Exception as e:
        print(f"[ERROR] Failed to parse {config_path}: {e}")
        return {}

# Load YAML for usage in Config class
_yaml_data = load_config()

class Config:
    """Central configuration for the entire application."""

    # -------------------------
    # Detection & Inference (Hybrid)
    # -------------------------
    YOLO_MODEL = _yaml_data.get('inference', {}).get('checkpoint_yolo', "yolov8n.pt")
    CHECKPOINT_A = _yaml_data.get('inference', {}).get('checkpoint_A', "checkpoints/partA_best.pth")
    CHECKPOINT_B = _yaml_data.get('inference', {}).get('checkpoint_B', "checkpoints/partB_best.pth")

    # Lowered to catch foreground people/motion blur
    CONFIDENCE_THRESHOLD = 0.25
    
    # WiderPerson human-related classes
    TARGET_CLASSES = [0, 1, 2]
    PERSON_CLASS_ID = 0
    DEVICE = _yaml_data.get('system', {}).get('device', "cuda")

    # -------------------------
    # Density thresholds
    # -------------------------
    LOW_MAX = 10
    MEDIUM_MAX = 25

    # -------------------------
    # Density colours
    # -------------------------
    COLOR_LOW = (0, 200, 0)      # Green
    COLOR_MEDIUM = (0, 220, 255) # Yellow/Orange
    COLOR_HIGH = (0, 0, 255)     # Red

    # -------------------------
    # Anomaly detection (Separated Thresholds)
    # -------------------------
    ANOMALY_SPIKE_PERCENT = 0.80
    ANOMALY_WINDOW_SECONDS = 10
    
    # FIX: Pulling separate limits for YOLO and CSRNet
    OVERCROWDING_LIMIT_CSR = _yaml_data.get('anomaly', {}).get('overcrowding_limit_csr', 800)
    OVERCROWDING_LIMIT_YOLO = _yaml_data.get('anomaly', {}).get('overcrowding_limit_yolo', 10)
    
    # Backward compatibility fallback
    OVERCROWDING_THRESHOLD = _yaml_data.get('anomaly', {}).get('overcrowding_limit', 50)

    # -------------------------
    # Logging
    # -------------------------
    CSV_FILE = _yaml_data.get('inference', {}).get('report_output', "crowd_data.csv")
    ALERT_LOG_FILE = "alerts.log"
    GRAPH_FILE = "crowd_analysis.png"
    LOG_INTERVAL_SECONDS = 1.0

    # -------------------------
    # Display
    # -------------------------
    WINDOW_NAME = "Crowd Monitoring System"
    BBOX_COLOR = (255, 255, 0) # Cyan
    ID_COLOR = (255, 255, 255)
    FONT_SCALE = 0.55
    FONT_THICKNESS = 2


# =============================================================================
# CSV LOGGER
# =============================================================================

class CSVLogger:
    """Append crowd count rows to CSV."""

    def __init__(self, filepath: str = Config.CSV_FILE):
        self.filepath = filepath
        self._last_log_time = 0.0

        dirname = os.path.dirname(self.filepath)
        if dirname and not os.path.exists(dirname):
            os.makedirs(dirname, exist_ok=True)

        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "crowd_count", "density_level"])

    def log(self, count: int, density_level: str, force: bool = False):
        now = time.time()
        if not force and (now - self._last_log_time) < Config.LOG_INTERVAL_SECONDS:
            return

        self._last_log_time = now
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            with open(self.filepath, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([timestamp, count, density_level])
        except Exception as e:
            print(f"[CSV ERROR] {e}")


# =============================================================================
# ALERT LOGGER
# =============================================================================

class AlertLogger:
    """Logs alerts to file and terminal."""

    def __init__(self, filepath: str = Config.ALERT_LOG_FILE):
        self.filepath = filepath

    def log(self, message: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}\n"
        try:
            with open(self.filepath, "a") as f:
                f.write(line)
        except Exception as e:
            print(f"[LOG ERROR] {e}")

        print(f"⚠ ALERT: {message}")


# =============================================================================
# FPS COUNTER
# =============================================================================

class FPSCounter:
    """Smooth FPS counter."""

    def __init__(self, smoothing: float = 0.9):
        self._smoothing = smoothing
        self._prev_time = time.time()
        self._fps = 0.0

    def tick(self):
        now = time.time()
        dt = now - self._prev_time
        self._prev_time = now
        instant_fps = 1.0 / max(dt, 1e-6)
        self._fps = (
            self._smoothing * self._fps
            + (1 - self._smoothing) * instant_fps
        )
        return self._fps

    @property
    def fps(self):
        return self._fps


# =============================================================================
# DRAWING HELPERS
# =============================================================================

def draw_text(
    frame: np.ndarray,
    text: str,
    position: tuple,
    color: tuple = (255, 255, 255),
    scale: float = Config.FONT_SCALE,
    thickness: int = Config.FONT_THICKNESS,
    bg_color: tuple | None = None,
):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = position

    if bg_color is not None:
        cv2.rectangle(
            frame,
            (x, y - th - baseline),
            (x + tw, y + baseline),
            bg_color,
            -1,
        )

    cv2.putText(
        frame,
        text,
        (x, y),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


# =============================================================================
# ALERT SOUND
# =============================================================================

def play_beep():
    try:
        import winsound
        winsound.Beep(1000, 250)
    except Exception:
        # Cross-platform fallback
        print("\a", end="")