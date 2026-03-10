import argparse
import logging
import os
import time
import csv
from collections import deque
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import yaml

from model import build_model

logger = logging.getLogger(__name__)

torch.backends.cudnn.benchmark = True


# ──────────────────────────────────────────────────────────────
# Overlay Renderer
# ──────────────────────────────────────────────────────────────

def render_overlay(frame, density, count, status, alpha=0.5):

    h, w = frame.shape[:2]

    d_norm = cv2.normalize(
        density,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
        cv2.CV_8U
    )

    heatmap = cv2.applyColorMap(d_norm, cv2.COLORMAP_JET)

    heatmap_resized = cv2.resize(
        heatmap,
        (w, h),
        interpolation=cv2.INTER_CUBIC
    )

    mask_threshold = int(d_norm.max() * 0.25)

    _, heat_mask = cv2.threshold(
        d_norm,
        mask_threshold,
        255,
        cv2.THRESH_BINARY
    )

    heat_mask = cv2.resize(heat_mask, (w, h))

    overlay = cv2.addWeighted(
        frame,
        1 - alpha,
        heatmap_resized,
        alpha,
        0
    )

    frame = np.where(heat_mask[:, :, None] > 0, overlay, frame)

    count_text = f"Final Count: {int(round(count))}"

    cv2.rectangle(frame, (0, 0), (450, 70), (0, 0, 0), -1)

    cv2.putText(
        frame,
        count_text,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        (0, 255, 0),
        3
    )

    if status.get('is_anomaly', False):

        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 15)

        cv2.putText(
            frame,
            "!! OVERCROWDING !!",
            (w // 2 - 250, h // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.8,
            (0, 0, 255),
            5
        )

    return frame


# ──────────────────────────────────────────────────────────────
# Helper Classes
# ──────────────────────────────────────────────────────────────

class FramePreprocessor:

    def __init__(self, image_size, normalize_mean, normalize_std):

        self.H, self.W = image_size

        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(
                mean=normalize_mean,
                std=normalize_std
            )
        ])

    def process(self, frame_bgr: np.ndarray):

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        frame_resized = cv2.resize(
            frame_rgb,
            (self.W, self.H),
            interpolation=cv2.INTER_LANCZOS4
        )

        return self.transform(frame_resized).unsqueeze(0)


def log_to_csv(count, source_path, custom_path):

    os.makedirs(os.path.dirname(custom_path), exist_ok=True)

    file_exists = os.path.isfile(custom_path)

    with open(custom_path, mode='a', newline='') as f:

        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["Timestamp", "Source", "Count"])

        writer.writerow([
            datetime.now().strftime("%H:%M:%S"),
            source_path,
            round(count, 2)
        ])


class CrowdAnomalyDetector:

    def __init__(self, limit=500):

        self.limit = limit

    def update(self, count: float):

        return {
            'count': count,
            'is_anomaly': count > self.limit
        }


# ──────────────────────────────────────────────────────────────
# Core Engine (FIXED WINDOW SHUTDOWN)
# ──────────────────────────────────────────────────────────────

def run_inference(cfg: dict):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Running inference on device: {device}")

    # Load Models
    model_a = build_model(cfg).to(device).eval()
    model_b = build_model(cfg).to(device).eval()

    ckpt_a = torch.load(cfg['inference']['checkpoint_A'], map_location=device)
    model_a.load_state_dict(ckpt_a.get('model_state', ckpt_a))

    ckpt_b = torch.load(cfg['inference']['checkpoint_B'], map_location=device)
    model_b.load_state_dict(ckpt_b.get('model_state', ckpt_b))

    # Setup Source
    source_raw = cfg['inference'].get('source', '0')
    source = str(source_raw).strip().replace('"', '').replace("'", "")

    # --- FIX 1: Detect if source is an image file ---
    is_image = any(source.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.bmp'])

    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        if not os.path.exists(source):
            print(f"\n[ERROR] File not found: {source}")
            return
        cap = cv2.VideoCapture(source)

    # Setup Utilities
    ds_cfg = cfg['dataset']
    preprocessor = FramePreprocessor(
        tuple(ds_cfg['image_size']),
        ds_cfg['normalize_mean'],
        ds_cfg['normalize_std']
    )
    
    detector = CrowdAnomalyDetector(limit=cfg['anomaly'].get('overcrowding_limit', 500))
    report_target = cfg['evaluation'].get('report_path', 'csv_reports/auto_report.csv')
    factor_dense = cfg['inference'].get('factor_dense', 1.0)

    cv2.namedWindow('Crowd Analytics - Live Feed', cv2.WINDOW_NORMAL)
    print("\n[SYSTEM] Starting live inference. Press 'q' to quit.")

    # FIX 2: Continuous loop with waitKey adjustment
    while cap.isOpened():
        start_time = time.time()
        
        ret, frame = cap.read()
        if not ret:
            # If it's a video, we exit. If it was an image, we've already displayed it.
            if not is_image:
                print("[SYSTEM] End of video stream or cannot read frame.")
            break

        input_tensor = preprocessor.process(frame).to(device)

        with torch.no_grad():
            out_a = model_a(input_tensor).detach().cpu().numpy().squeeze()
            out_b = model_b(input_tensor).detach().cpu().numpy().squeeze()

            # Ensemble and smooth
            combined_density = np.maximum(out_a, out_b * 1.25)
            combined_density = np.clip(combined_density, 0, None)
            combined_density = cv2.GaussianBlur(combined_density, (5, 5), 0)

            # Calculate count BEFORE destroying data with a threshold!
            final_count = float(np.sum(combined_density)) * factor_dense
            
            # Create a visual-only copy for the heatmap overlay
            visual_density = combined_density.copy()
            threshold = visual_density.max() * 0.12
            visual_density[visual_density < threshold] = 0

        status = detector.update(final_count)
        log_to_csv(final_count, source, report_target)

        frame_out = render_overlay(
            frame.copy(),
            visual_density, 
            final_count,
            status
        )

        # Calculate and display FPS
        fps = 1.0 / (time.time() - start_time)
        cv2.putText(frame_out, f"FPS: {fps:.1f}", (20, 100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Crowd Analytics - Live Feed', frame_out)

        # --- FIX 3: Wait logic adjustment ---
        # For images: wait forever until a key is pressed (waitKey(0)).
        # For video/webcam: wait 1ms and continue (waitKey(1)).
        key = cv2.waitKey(0 if is_image else 1) & 0xFF
        if key == ord('q') or is_image:
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("[SYSTEM] Inference shutdown complete.")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    
    with open('config.yaml', 'r') as f:
        cfg = yaml.safe_load(f)
        
    run_inference(cfg)