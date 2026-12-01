from pathlib import Path

import cv2
from camera import frames # type: ignore
from enhancement import process # type: ignore
from object_detection import detect, draw # type: ignore
from anomaly_detection import check_anomalies, AlertLog, draw_zone, draw_banner # type: ignore

SOURCE = 0            # 0 = webcam, or "data/sample.mp4"
DETECT_EVERY = 2      # detection on every second frame (for smooth running on CPU)
LOG_FILE = Path(__file__).resolve().parent.parent / "data" / "surveillance_events.csv"

log = AlertLog(LOG_FILE)
last, alerts = [], []

for n, frame in frames(SOURCE):
    frame, enhanced = process(frame)
    if n % DETECT_EVERY == 0:
        last = detect(frame)
        alerts = check_anomalies(frame, last)

    draw(frame, last)
    draw_zone(frame, any(a["type"] == "ZONE_INTRUSION" for a in alerts))
    for a in log.add(n, alerts):
        print(f"[ALERT] {a['timestamp']}  {a['type']}  {a['detail']}  (conf {a['confidence']})")
    draw_banner(frame, alerts)

    cv2.imshow("Surveillance (q = quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()