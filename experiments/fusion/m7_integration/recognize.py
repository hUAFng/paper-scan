"""Offline recognition on the native, consistently budgeted output images."""

from time import perf_counter, sleep

import cv2 as cv

from experiments.fusion.m5_final_evaluation.common import dump, load
from experiments.fusion.m5_final_evaluation.engine import config, engine

from .audit import groups
from .experiment import methods


def recognize(out, wait=False):
    tool = engine()
    dump(
        out / "ocr_config.json",
        {
            "packages": config()["packages"],
            "files": config()["files"],
            "threads": [4, 1],
        },
    )
    for g in groups:
        for k in methods:
            folder = out / g / k
            row = folder / "row.json"
            deadline = perf_counter() + 1200
            while wait and not row.exists() and perf_counter() < deadline:
                sleep(2)
            success = load(row)["success"]
            for name in ("raw", "enh"):
                dest = folder / (name + "_ocr.json")
                if dest.exists():
                    continue
                boxes = []
                err = None
                elapsed = None
                if success:
                    img = cv.imread(str(folder / (name + ".png")))
                    start = perf_counter()
                    try:
                        boxes, _ = tool(img)
                    except (RuntimeError, ValueError, OSError, cv.error) as exc:
                        err = str(exc)
                    elapsed = (perf_counter() - start) * 1000
                else:
                    err = "rejected"
                dump(dest, {"boxes": boxes or [], "ms": elapsed, "error": err})
            print(g, k, len(boxes or []), flush=True)
