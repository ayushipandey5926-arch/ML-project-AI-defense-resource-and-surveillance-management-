import cv2


def open_source(source=0):
    """source=0 -> path of video or image or 0 for webcam"""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Camera/video not opened {source}")
    return cap


def frames(source=0, skip=1, width=640):
    """yield frame number and frame
    skip=2 -> every second frame
    width -> resize frame width (processing speed)"""
    cap = open_source(source)
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:                       # video ended
                break
            n += 1
            if n % skip:
                continue
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(frame, (width, int(h * width / w)))
            yield n, frame
    finally:
        cap.release()