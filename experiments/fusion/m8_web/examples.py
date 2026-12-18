"""Original, deterministic synthetic pages for public demos (CC0)."""
import cv2
import numpy as np


def examples(mode, count=3):
    page = np.full((1200, 900, 3), 54, np.uint8)
    cv2.rectangle(page, (72, 60), (828, 1140), (245, 245, 245), -1)
    for i in range(24):
        text = f"{i:02}   Paper Scan   /   Light study   {i*i+17}"
        cv2.putText(page, text, (110, 150 + 40*i), 0, .94, (24, 35, 44), 2, cv2.LINE_AA)
    y, x = np.indices(page.shape[:2], np.float32)
    if mode != "fusion":
        page = cv2.remap(page, x, y + 28*np.sin(x/135), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    frames = []
    for center in np.linspace(145, 755, count):
        light = 1 if mode == "dewarp" else 1 - .5*np.exp(-((x-center)/124)**2)
        frame = np.uint8(page * np.asarray(light)[..., None])
        frames.append(cv2.imencode(".png", frame)[1].tobytes())
    return frames[0] if mode in ("legacy", "dewarp") else frames
