"""Serial, separate processes, one cold trial then five cached trials."""

import gc
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import cv2 as cv

from core.dewarp import pipeline as dewarp
from core.dewarp import traditional, uvdoc
from core.fusion import alignment, preprocessing
from core.fusion import pipeline as fusion
from core.joint import Options, recover
from experiments.fusion.m5_final_evaluation.common import dump, load
from experiments.fusion.m5_final_evaluation.engine import engine
from experiments.fusion.m41_advanced.benchmark import peak

from .audit import files, new
from .experiment import methods, table


def worker(out, k):
    cv.setNumThreads(4)
    opt = Options(**methods[k])
    paths = files("J02")
    rows = []
    ocr = None
    for rep in range(6):
        gc.collect()
        timing = {}

        def measured(func, timing=timing):
            def call(*args, **kwargs):
                start = perf_counter()
                result = func(*args, **kwargs)
                key = func.__name__
                timing[key] = timing.get(key, 0) + 1000 * (perf_counter() - start)
                return result

            return call

        with ExitStack() as stack:
            for module, attr in [
                (uvdoc, "_predict_grid"),
                (uvdoc, "_build_output_grid"),
                (traditional, "_build_grid"),
                (dewarp, "dewarp_traditional"),
                (preprocessing, "read_frame"),
                (alignment, "features"),
                (fusion, "features"),
                (cv, "findHomography"),
            ]:
                stack.enter_context(
                    patch.object(module, attr, measured(getattr(module, attr)))
                )
            t = perf_counter()
            r = recover(paths, opt)
            end = perf_counter()
        if not r.success:
            raise RuntimeError(r.message)
        if ocr is None:
            ocr = engine()
        boxes, _ = ocr(r.image)
        elapsed = perf_counter()

        def ms(name, timing=timing):
            return timing.get(name, 0)

        read = ms("read_frame")
        ds = [d.diagnostics for d in r.dewarps.values()]
        row = {
            "method": k,
            "rep": rep,
            "frames": len(r.frame_indices),
            "status": r.status,
            **r.times,
            "read_ms": read,
            "normalize_ms": r.times["prepare_ms"] - read,
            "features_ms": ms("features"),
            "ransac_ms": ms("findHomography"),
            "grid_ms": ms("_build_output_grid") + ms("_build_grid"),
            "traditional_ms": ms("dewarp_traditional"),
            "predict_ms": ms("_predict_grid"),
            "load_ms": sum(d.get("model_load_ms", 0) for d in ds),
            "cached": sum(bool(d.get("session_cached")) for d in ds),
            "dewarp_calls": len(ds),
            "ocr_ms": 1000 * (elapsed - end),
            "recognized_boxes": len(boxes or []),
            "end_to_end_ms": 1000 * (elapsed - t),
            "peak_mib": peak(),
        }
        assert row["predict_ms"] + row["grid_ms"] <= row["dewarp_ms"] + 1
        rows.append(row)
        print(k, rep, round(row["total_ms"]), round(row["ocr_ms"]), flush=True)
        del r
    dump(out / (k + ".json"), rows)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(Path(sys.argv[1]), sys.argv[2])
    else:
        dest = new("benchmark")
        all_rows = []
        summary = {}
        for key in ["Ftrad", "Etrad", "Fmodel", "Emodel"]:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, str(dest), key], check=True
            )
            data = load(dest / (key + ".json"))
            all_rows.extend(data)
            summary[key] = {}
            for field in data[0]:
                if field not in ("method", "rep", "status"):
                    values = [line[field] for line in data[1:]]
                    summary[key][field] = [median(values), min(values), max(values)]
        table(dest / "runs.csv", all_rows)
        dump(dest / "median_min_max.json", summary)
