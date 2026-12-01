import cv2
from camera import frames # type: ignore
from enhancement import process # type: ignore
from object_detection import detect, draw # type: ignore

SOURCE = 0            # 0 = webcam, or "data/sample.mp4"
DETECT_EVERY = 2      # detection on every second frame (for smooth running on CPU)

last = []
for n, frame in frames(SOURCE):
    frame, enhanced = process(frame)          # if low-light then enhance
    if n % DETECT_EVERY == 0:
        last = detect(frame)
    draw(frame, last)

    persons = sum(d["label"] == "person" for d in last)
    vehicles = len(last) - persons
    text = f"persons={persons} vehicles={vehicles}" + ("  [low-light enhanced]" if enhanced else "")
    cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Detection (q = quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()