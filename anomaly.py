"""
anomaly.py — Crowd anomaly detection module.

Detects:
    1. Sudden spikes in crowd size
    2. Overcrowding conditions

When detected:
    - Logs event
    - Prints terminal warning
    - Plays alert sound
    - Draws warning overlay on frame
"""

import collections
import threading
import time

import cv2
import numpy as np

from utils import Config, AlertLogger, draw_text, play_beep


class AnomalyDetector:
    """Rolling-window anomaly detector for crowd counts."""

    def __init__(self):

        self._alert_logger = AlertLogger()

        # stores (timestamp, count)
        self._history = collections.deque()

        self._last_alert_time = 0.0

        # cooldown between alerts
        self._alert_cooldown = 3.0

        # prevent spawning multiple beep threads
        self._beep_active = False

    # --------------------------------------------------------
    # Helpers
    # --------------------------------------------------------

    def _prune_history(self):

        cutoff = time.time() - Config.ANOMALY_WINDOW_SECONDS

        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def _rolling_average(self):

        if not self._history:
            return 0.0

        total = sum(c for _, c in self._history)

        return total / len(self._history)

    # --------------------------------------------------------
    # Detection
    # --------------------------------------------------------

    def check(self, count: int):

        now = time.time()

        self._prune_history()

        anomalies = []

        avg = self._rolling_average()

        # ----------------------------
        # Spike detection
        # ----------------------------

        if avg > 1:

            spike_ratio = (count - avg) / avg

            if spike_ratio > Config.ANOMALY_SPIKE_PERCENT:

                anomalies.append(
                    f"SPIKE DETECTED: {count} vs avg {avg:.1f} (+{spike_ratio*100:.0f}%)"
                )

        # ----------------------------
        # Overcrowding detection
        # ----------------------------

        if count > Config.OVERCROWDING_THRESHOLD:

            anomalies.append(
                f"OVERCROWDING: {count} people (limit {Config.OVERCROWDING_THRESHOLD})"
            )

        # ----------------------------
        # Alert logging
        # ----------------------------

        if anomalies and (now - self._last_alert_time) > self._alert_cooldown:

            self._last_alert_time = now

            for msg in anomalies:
                self._alert_logger.log(msg)

            # play alert sound
            if not self._beep_active:

                self._beep_active = True

                def beep_wrapper():
                    play_beep()
                    self._beep_active = False

                threading.Thread(target=beep_wrapper, daemon=True).start()

        # store current count
        self._history.append((now, count))

        return anomalies

    # --------------------------------------------------------
    # Warning Drawing
    # --------------------------------------------------------

    @staticmethod
    def draw_warning(frame: np.ndarray, messages):

        if not messages:
            return

        h, w = frame.shape[:2]

        overlay = frame.copy()

        bar_height = 60 + 35 * len(messages)

        y_start = h // 2 - bar_height // 2

        # semi-transparent red bar
        cv2.rectangle(
            overlay,
            (0, y_start),
            (w, y_start + bar_height),
            (0, 0, 200),
            -1
        )

        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        # header
        draw_text(
            frame,
            "⚠ CROWD ALERT ⚠",
            (w // 2 - 140, y_start + 35),
            color=(255, 255, 255),
            scale=0.9,
            thickness=3
        )

        # messages
        for i, msg in enumerate(messages):

            draw_text(
                frame,
                msg,
                (40, y_start + 70 + i * 30),
                color=(255, 255, 255),
                scale=0.6,
                thickness=2
            )