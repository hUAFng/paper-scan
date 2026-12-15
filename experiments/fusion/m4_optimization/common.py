"""Shared frozen benchmark. Never check out an old revision into the source tree."""

import importlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2 as cv

from experiments.fusion.m2_baseline.run import ROI, crop, metrics

BASE = "f26a81b9e1611165f44fd4b861c3e8009c57e52f"
ROOT = Path(__file__).parent
M2 = ROOT.parent / "m2_baseline" / "runs"
M3 = ROOT.parent / "adaptive_weights" / "runs" / "20261215-002308-804523"


def folder(label):
    p = ROOT / "runs" / datetime.now().strftime(label + "-%Y%m%d-%H%M%S-%f")
    p.mkdir(parents=True)
    print(p, flush=True)
    return p


def dump(p, d):
    p.write_text(
        json.dumps(d, indent=2, default=float, allow_nan=False), encoding="utf8"
    )


def frozen(out):
    root = out / "snapshot"
    names = (
        subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                BASE,
                "core/fusion",
                "core/contracts.py",
            ]
        )
        .decode()
        .splitlines()
    )
    for name in names:
        if name.endswith(".py"):
            dst = root / "m3" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(subprocess.check_output(["git", "show", BASE + ":" + name]))
    sys.path.insert(0, str(root))
    return importlib.import_module("m3.core.fusion")


def group(j):
    return next(Path("data/fusion").glob(f"F00{j}_*")).name


def inputs(j, n=5):
    return [Path("data/fusion") / group(j) / f"{i:02}.jpg" for i in range(1, n + 1)]


def aligned(j):
    d = M2 / group(j)
    ids = json.loads((d / "metrics.json").read_text())["average"]["indices"]
    return (
        [cv.imread(str(d / f"aligned_{i + 1}.png")) for i in ids],
        [cv.imread(str(d / f"mask_{i + 1}.png"), 0) > 0 for i in ids],
        ids,
    )


def gray(a):
    return cv.cvtColor(a, cv.COLOR_BGR2GRAY)


def assess(a, j, ref):
    box = ROI[j]
    return metrics(a, box, cv.Canny(gray(crop(ref, box)), 50, 130) > 0)


def profile(api, j, n=5):
    """Exclusive wall time per Python line, including native calls, grouped by stage."""
    import linecache
    from collections import defaultdict

    prepare = importlib.import_module(api.__name__ + ".preprocessing").prepare
    t = perf_counter()
    images, masks, _ = prepare(inputs(j, n))
    stages = defaultdict(float)
    stages["prepare"] = (perf_counter() - t) * 1000
    active = {}
    previous = None
    last = perf_counter()

    def trace(f, event, arg):
        nonlocal previous, last
        if event == "call" and "/fusion/" not in f.f_code.co_filename.replace(
            chr(92), "/"
        ):
            return None
        now = perf_counter()
        if previous:
            stages[previous] += (now - last) * 1000
        fn = f.f_code.co_name
        if event == "call":
            active[f] = {
                "structural_support": "structure",
                "features": "SIFT",
                "pairs": "matching",
                "register": "matching",
                "project": "matching",
                "geometry": "matching",
                "measure": "detail/exposure",
                "background": "background",
                "evaluate": "glare",
                "combine": "weights",
                "normalize": "weights",
                "adaptive": "risk",
                "fuse_documents": "validation",
            }.get(fn, previous)
        if event == "line" and fn in ("register", "evaluate", "combine"):
            s = linecache.getline(f.f_code.co_filename, f.f_lineno).strip()
            if fn == "register" and "warpPerspective" in s:
                active[f] = "resample"
            if fn == "evaluate" and s.startswith("target ="):
                active[f] = "shadow"
            if fn == "combine" and s.startswith("result ="):
                active[f] = "blend"
        if event == "return":
            active.pop(f, None)
        previous = active.get(f, active.get(f.f_back))
        last = now
        return trace

    t = perf_counter()
    sys.settrace(trace)
    try:
        z = api.fuse_documents(images, valid_masks=masks)
    finally:
        sys.settrace(None)
    stages["total"] = (perf_counter() - t) * 1000
    return z, dict(stages)


if __name__ == "__main__":
    out = folder("frozen")
    api = frozen(out)
    for j in (1, 4, 5, 3, 2):
        z, ms = profile(api, j)
        d = M3 / group(j)
        a = cv.imread(str(d / "weighted.png"))
        log = json.loads((d / "metrics.json").read_text())
        assert z.frame_indices == log["indices"]
        diff = cv.absdiff(a, z.image)
        print(j, ms, diff.max(), flush=True)
        dump(
            out / f"{j}.json",
            {
                "stages": ms,
                "max_delta": diff.max(),
                "metrics": assess(z.image, j, z.aligned_images[0]),
            },
        )
        del z
