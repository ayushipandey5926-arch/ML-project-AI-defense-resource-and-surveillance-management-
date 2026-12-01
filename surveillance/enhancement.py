import cv2
import numpy as np

DARK_THRESHOLD = 70          # average brightness (0-255) if < 70 then low light


def brightness(frame):
    """calculate brightness of frame"""
    return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())


def is_low_light(frame):
    """check if frame is low light"""
    return brightness(frame) < DARK_THRESHOLD


def enhance(frame, gamma=1.6):
    """ CLAHE + gamma (brightness) enhance the frame."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    table = np.array([((i / 255.0) ** (1 / gamma)) * 255 for i in range(256)], dtype="uint8")
    return cv2.LUT(out, table)


def process(frame):
    """if low light then enhance frame. Return: (frame, enhanced or not)."""
    if is_low_light(frame):
        return enhance(frame), True
    return frame, False