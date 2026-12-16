"""Immutable M4 snapshot and integrity checks, run from repository root."""

import hashlib
import importlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from experiments.fusion.m4_optimization.common import (
    aligned,
    assess,
    dump,
    group,
    profile,
)

ROOT = Path(__file__).parent
SHA = "eaa5f5bce9a48baa68593b1fe61124c5ddf63b47"


def folder(name):
    p = ROOT / "runs" / datetime.now().strftime(name + "-%Y%m%d-%H%M%S-%f")
    p.mkdir(parents=True)
    print(p, flush=True)
    return p


def freeze(p):
    root = p / "snapshot"
    paths = (
        subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                SHA,
                "core/fusion",
                "core/contracts.py",
            ]
        )
        .decode()
        .splitlines()
    )
    for path in paths:
        dst = root / "m4" / path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(subprocess.check_output(["git", "show", SHA + ":" + path]))
    sys.path.insert(0, str(root))
    return importlib.import_module("m4.core.fusion")


def manifest():
    paths = [
        ROOT.parent / x for x in ("m2_baseline", "adaptive_weights", "m4_optimization")
    ]
    paths += [Path("data/fusion") / group(j) for j in range(1, 6)]
    result = {}
    for d in paths:
        for f in d.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                with f.open("rb") as fp:
                    result[
                        str(f.relative_to(Path.cwd())) if f.is_absolute() else str(f)
                    ] = hashlib.file_digest(fp, "sha256").hexdigest()
    return result


def original(*args, **kwargs):
    if "m4.core.fusion.weights" not in sys.modules:
        freeze(folder("source"))
    return sys.modules["m4.core.fusion.weights"].adaptive(*args, **kwargs)


if __name__ == "__main__":
    out = folder("baseline")
    api = freeze(out)
    inventory = manifest()
    print(len(inventory), flush=True)
    dump(out / "manifest.json", inventory)
    for j in range(1, 6):
        z, ms = profile(api, j)
        a, m, ids = aligned(j)
        assert z.frame_indices == ids and all(
            np.array_equal(x, y) for x, y in zip(a, z.aligned_images, strict=True)
        )
        assert all(
            np.array_equal(x, y > 0) for x, y in zip(m, z.weight_maps, strict=True)
        )
        old = (
            ROOT.parent / "m4_optimization/runs/real-20261215-111352-989824" / group(j)
        )
        assert np.array_equal(z.image, cv.imread(str(old / "prefix_5.png")))
        log = {
            "metrics": assess(z.image, j, a[0]),
            "registration": z.diagnostics["registration"],
            "ms": ms,
        }
        print(j, json.dumps(log["metrics"]), ms, flush=True)
        dump(out / f"{j}.json", log)
        del z
