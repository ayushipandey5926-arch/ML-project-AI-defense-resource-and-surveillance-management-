from pathlib import Path

import cv2
import numpy as np

from camera import frames # type: ignore
from enhancement import process, brightness, DARK_THRESHOLD # type: ignore
from object_detection import detect, draw # type: ignore
from anomaly_detection import check_anomalies, AlertLog, draw_zone, draw_banner # type: ignore

SOURCE = 0              # 0 = webcam, ya "data/sample.mp4"
PANEL_W = 480           # har panel ki chaudai (dono side-by-side)
DETECT_EVERY = 2
DARK_FACTOR = 0.2       # 'd' dabane par frame itna kaala ho jata hai
DATA = Path(__file__).resolve().parent.parent / "data"


def header(img, text, color=(255, 255, 255)):
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (30, 30, 30), -1)
    cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)


def compose(raw, out, enhanced, detections, alerts, logged, dark, recording):
    """Left = input, right = processed. Neeche ek status strip."""
    left, right = raw.copy(), out.copy()
    draw(right, detections)
    draw_zone(right, any(a["type"] == "ZONE_INTRUSION" for a in alerts))
    draw_banner(right, alerts)

    b = brightness(raw)
    low = b < DARK_THRESHOLD
    header(left, f"1. INPUT   brightness {b:.0f}" + ("  - LOW LIGHT" if low else ""),
           (80, 80, 255) if low else (255, 255, 255))
    persons = sum(d["label"] == "person" for d in detections)
    vehicles = len(detections) - persons
    header(right, ("2. ENHANCED" if enhanced else "2. NORMAL") +
           f" + DETECTION   persons {persons}  vehicles {vehicles}",
           (80, 255, 80) if enhanced else (255, 255, 255))

    view = np.hstack([left, right])
    strip = np.full((30, view.shape[1], 3), 30, np.uint8)
    status = (f"alerts logged: {logged}   |   darkness sim: {'ON' if dark else 'off'}"
              f"   |   [d] dark  [r] record  [s] snapshot  [q] quit")
    cv2.putText(strip, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    view = np.vstack([view, strip])
    if recording:
        cv2.circle(view, (view.shape[1] - 25, 14), 7, (0, 0, 255), -1)
    return view


def main():
    DATA.mkdir(exist_ok=True)
    log = AlertLog(DATA / "surveillance_events.csv")
    detections, alerts, logged = [], [], 0
    dark, recording, writer = False, False, None

    for n, frame in frames(SOURCE, width=PANEL_W):
        raw = (frame * DARK_FACTOR).astype(np.uint8) if dark else frame
        out, enhanced = process(raw)
        if n % DETECT_EVERY == 0:
            detections = detect(out)
            alerts = check_anomalies(out, detections)
        for a in log.add(n, alerts):
            logged += 1
            print(f"[ALERT] {a['timestamp']}  {a['type']}  {a['detail']}  (conf {a['confidence']})")

        view = compose(raw, out, enhanced, detections, alerts, logged, dark, recording)
        if recording:
            if writer is None:
                writer = cv2.VideoWriter(str(DATA / "demo_output.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         15, (view.shape[1], view.shape[0]))
            writer.write(view)
        cv2.imshow("Surveillance demo", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("d"):
            dark = not dark
        elif key == ord("r"):
            recording = not recording
            if not recording and writer is not None:
                writer.release(); writer = None
                print("Recording saved:", DATA / "demo_output.mp4")
        elif key == ord("s"):
            path = DATA / f"snapshot_{n}.png"
            cv2.imwrite(str(path), view)
            print("Snapshot saved:", path)

    if writer is not None:
        writer.release()
        print("Recording saved:", DATA / "demo_output.mp4")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()