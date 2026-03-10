"""
tracking.py — Multi-object tracking with DeepSORT.
"""

import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from utils import Config, draw_text


class PersonTracker:

    def __init__(self, max_age: int = 30, n_init: int = 3,
                 max_iou_distance: float = 0.7):

        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=max_iou_distance,
        )

    def update(self, frame: np.ndarray, detections: list[list[float]]) -> list[tuple]:

        if frame is None:
            return []

        ds_detections = []

        for det in detections:

            if len(det) < 5:
                continue

            x1, y1, x2, y2, conf = det
            w = x2 - x1
            h = y2 - y1

            ds_detections.append(([x1, y1, w, h], float(conf), "person"))

        tracks = self.tracker.update_tracks(ds_detections, frame=frame)

        results = []

        for track in tracks:

            if not track.is_confirmed():
                continue

            track_id = track.track_id
            l, t, r, b = track.to_ltrb()

            results.append(
                (
                    int(track_id),
                    int(l),
                    int(t),
                    int(r),
                    int(b)
                )
            )

        return results

    @staticmethod
    def draw_tracks(frame: np.ndarray, tracks: list[tuple]) -> None:

        for track_id, x1, y1, x2, y2 in tracks:

            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          Config.BBOX_COLOR, 2)

            label = f"ID {track_id}"

            draw_text(
                frame,
                label,
                (x1, y1 - 10),
                color=Config.ID_COLOR,
                scale=0.5,
                thickness=1,
                bg_color=(50, 50, 50)
            )