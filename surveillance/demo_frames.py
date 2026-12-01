import cv2
from camera import frames # type: ignore
from enhancement import process, brightness # type: ignore

SOURCE = 0                       # 0 = webcam, ya "data/sample.mp4"

for n, frame in frames(SOURCE, skip=1):
    out, enhanced = process(frame)
    label = "ENHANCED (low-light)" if enhanced else "NORMAL"
    cv2.putText(out, f"{label}  brightness={brightness(frame):.0f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Surveillance (q = quit)", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()