"""No network or tuning. Local raw OCR boxes for both evaluation tracks."""

from time import perf_counter

import cv2 as cv

from experiments.fusion.m41_advanced.benchmark import peak

from .common import GROUPS, METHODS, ROOT, dump, latest, load, new, sha
from .engine import config, engine


def main():
    assert config() == load(ROOT / "evaluation_config.json")
    p = latest("geometry")
    out = new("ocr")
    tool = engine()
    cache = {}
    for suffix in ["", "_enh"]:
        for group in GROUPS:
            d = out / group
            d.mkdir(exist_ok=True)
            for k in METHODS + "R":
                stem = k + suffix
                src = p / group / (stem + ".png")
                if not src.exists():
                    assert not load(latest("images") / group / (k + ".json"))["ok"]
                    row = {"boxes": [], "error": "method rejected", "seconds": 0}
                elif sha(src) in cache:
                    row = {**cache[sha(src)], "identical": True}
                else:
                    x = cv.imread(str(src))
                    t = perf_counter()
                    try:
                        boxes, parts = tool(x)
                        row = {
                            "boxes": boxes or [],
                            "seconds": perf_counter() - t,
                            "times": parts,
                            "peak": peak(),
                            "error": None if boxes else "empty",
                        }
                    except (RuntimeError, ValueError, OSError, cv.error) as e:
                        row = {
                            "boxes": [],
                            "seconds": perf_counter() - t,
                            "error": str(e),
                        }
                    cache[sha(src)] = row
                dump(d / (stem + ".json"), row)
                print(
                    group,
                    stem,
                    len(row["boxes"]),
                    round(row["seconds"], 2),
                    row["error"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
