import cv2
from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"      # smallest and fastest model; automatically downloads for first time
CONF = 0.40                    # ignore detections with less than this confidence
# COCO classes: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck
CLASSES = [0, 1, 2, 3, 5, 7]

_model = None


def get_model():
    global _model
    if _model is None:
        _model = YOLO(MODEL_NAME)
    return _model


def detect(frame):
    """detect objects in frame
    Return: list of {"label": str, "conf": float, "box": (x1, y1, x2, y2)}"""
    result = get_model()(frame, conf=CONF, classes=CLASSES, verbose=False)[0] # type: ignore
    found = []
    for box in result.boxes: # type: ignore
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        found.append({
            "label": result.names[int(box.cls[0])], # type: ignore
            "conf": float(box.conf[0]),
            "box": (x1, y1, x2, y2),
        })
    return found


def draw(frame, detections):
    """draw boxes and labels on frame"""
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        color = (0, 255, 0) if d["label"] == "person" else (255, 160, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{d['label']} {d['conf']:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame