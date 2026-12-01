import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# Restricted zone: polygon, normalized coordinates (x, y) between 0 and 1
# (with this it work on any resolution). In this case it is the right side of the frame.
ZONE = [(0.55, 0.25), (0.98, 0.25), (0.98, 0.98), (0.55, 0.98)]
CROWD_LIMIT = 4                # if this much or more people in frame -> CROWD alert
COOLDOWN_FRAMES = 60           # same alert will not come again within this many frames


def zone_pixels(frame_shape):
    h, w = frame_shape[:2]
    return np.array([(int(x * w), int(y * h)) for x, y in ZONE], np.int32)


def foot_point(box):
    """Foot of the person (bottom-centre of the box)"""
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, y2)


def in_zone(point, zone_pts):
    return cv2.pointPolygonTest(zone_pts, (float(point[0]), float(point[1])), False) >= 0


def check_anomalies(frame, detections):
    """what are the anomalies in this frame? Return: list of alert dicts."""
    zone = zone_pixels(frame.shape)
    persons = [d for d in detections if d["label"] == "person"]
    alerts = []

    intruders = [d for d in persons if in_zone(foot_point(d["box"]), zone)]
    if intruders:
        alerts.append({
            "type": "ZONE_INTRUSION",
            "detail": f"{len(intruders)} person(s) in restricted zone",
            "confidence": max(d["conf"] for d in intruders),
        })

    if len(persons) >= CROWD_LIMIT:
        alerts.append({
            "type": "CROWD",
            "detail": f"{len(persons)} persons in frame",
            "confidence": sum(d["conf"] for d in persons) / len(persons),
        })
    return alerts


class AlertLog:
    """saves alerts in CSV and prevent same alert from triggering again and again(cooldown)"""

    def __init__(self, path, cooldown=COOLDOWN_FRAMES):
        self.path = Path(path)
        self.cooldown = cooldown
        self.last_frame = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "frame", "type", "detail", "confidence"])

    def add(self, frame_no, alerts):
        """return new alerts which are not in cooldown"""
        saved = []
        for a in alerts:
            if frame_no - self.last_frame.get(a["type"], -10**9) < self.cooldown:
                continue
            self.last_frame[a["type"]] = frame_no
            row = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "frame": frame_no,
                "type": a["type"],
                "detail": a["detail"],
                "confidence": round(a["confidence"], 2),
            }
            with open(self.path, "a", newline="") as f:
                csv.writer(f).writerow(row.values())
            saved.append(row)
        return saved


def draw_zone(frame, intruded):
    pts = zone_pixels(frame.shape)
    color = (0, 0, 255) if intruded else (0, 200, 255)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.polylines(frame, [pts], True, color, 2)
    return frame


def draw_banner(frame, alerts):
    if not alerts:
        return frame
    text = "ALERT: " + ", ".join(a["type"] for a in alerts)
    cv2.rectangle(frame, (0, frame.shape[0] - 36), (frame.shape[1], frame.shape[0]), (0, 0, 200), -1)
    cv2.putText(frame, text, (10, frame.shape[0] - 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame