"""CPU model initialization and reproducible offline configuration."""

from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2 as cv
import onnxruntime as ort
import rapidocr_onnxruntime as rapid
from rapidocr_onnxruntime import utils

from .common import dump, new, sha


def options():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.inter_op_num_threads = 1
    return opt


def engine():
    old = utils.SessionOptions
    try:
        utils.SessionOptions = options
        return rapid.RapidOCR()
    finally:
        utils.SessionOptions = old


def config():
    root = Path(rapid.__file__).parent
    return {
        "packages": {
            k: version(k)
            for k in [
                "rapidocr-onnxruntime",
                "onnxruntime",
                "rapidfuzz",
                "numpy",
                "opencv-python",
            ]
        },
        "files": {
            p.name: sha(p)
            for p in [root / "config.yaml", *sorted(root.rglob("*.onnx"))]
        },
        "threads": [4, 1],
        "page": [960, 1358],
        "direction": "upright annotated page corners, default line classifier",
        "geometry": "four points in first input, corresponding physical page, 1200 long side except native scanner B",
        "primary": "raw, separate enhanced sensitivity; B native gray",
        "normalization": "NFC and remove whitespace, case/punctuation unchanged",
        "failures": "empty prediction; count all deletions",
        "reading": "partition by manually defined print blocks and box centers; top to bottom, left to right per row; unassignable in-page boxes included as insertions; unverified embedded image excluded",
        "benchmark": "T02 fixed before test, warm then 5 per A-G",
        "reference": "index 0 vs highest input score (common.recommendation), ties first",
        "risk": "mask evaluation in rectified page, nearest; include source-free; T05 polygon annotation independent of algorithm",
    }


if __name__ == "__main__":
    from .common import ROOT

    tool = engine()
    dest = new("lock")
    for j in (4, 5):
        p = next((ROOT.parent / "m2_baseline/runs").glob(f"F00{j}_*/average.png"))
        a = cv.imread(str(p))
        t = perf_counter()
        boxes, _ = tool(a)
        print(j, len(boxes or []), perf_counter() - t, flush=True)
        assert boxes
    dump(dest / "evaluation_config.json", config())
    print(config())
