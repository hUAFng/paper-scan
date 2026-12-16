"""End-to-end CPU benchmark on a prespecified development-independent scenario."""

import subprocess
import sys
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from experiments.fusion.m41_advanced.benchmark import peak

from .common import METHODS, ROOT, dump, latest, load, new
from .engine import config, engine
from .geometry import rectify
from .run import calculate, snapshots


def worker(out, key):
    group = "T02"
    assert config() == load(ROOT / "evaluation_config.json")
    api = snapshots(out)
    ocr = engine()
    src = latest("geometry") / group
    H = np.array(load(src / "geometry.json")["01"]["H"])
    rows = []
    for _ in range(6):
        t = perf_counter()
        y, enh, log, z = calculate(group, key, api)
        assert y is not None
        start = perf_counter()
        matrix = H
        if key == "B":
            h, w = cv.imread(str(latest("images") / group / "A.png")).shape[:2]
            dest = np.float32(log["scan"]["corners"]) * np.float32([w, h])
            a, b = y.shape[:2]
            matrix = H @ cv.getPerspectiveTransform(
                np.float32([[0, 0], [b - 1, 0], [b - 1, a - 1], [0, a - 1]]), dest
            )
        x = rectify(cv.cvtColor(y, cv.COLOR_GRAY2BGR) if y.ndim == 2 else y, matrix)
        before = perf_counter()
        boxes, _ = ocr(x)
        finish = perf_counter()
        assert boxes and np.array_equal(
            x, cv.imread(str(src / (key + ".png")), cv.IMREAD_COLOR)
        )
        rows.append(
            {
                **log,
                "map": before - start,
                "ocr": finish - before,
                "end": finish - t,
                "rss": peak(),
            }
        )
        del z, y, enh
    dump(out / "trials.json", rows)
    print(key, np.median([r["end"] for r in rows[1:]]), rows[-1]["rss"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(Path(sys.argv[1]), sys.argv[2])
    else:
        p = new("bench")
        for k in METHODS:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, str(p / k), k], check=True
            )
