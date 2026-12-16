"""Incremental cost over shared, already computed F004 registration and M4 diagnostics."""

import json
import subprocess
import sys
from time import perf_counter

import numpy as np

from core.fusion.preprocessing import prepare
from experiments.fusion.m4_optimization.common import aligned, dump, inputs

from .baseline import ROOT, folder, original
from .benchmark import peak
from .candidates import color, consensus, ecc, robust
from .pyramid import pyramid
from .risk import classify


def measure(mode):
    a, m, ids = aligned(4)
    raw, flags, _ = prepare(inputs(4))
    stats = json.loads(
        (max((ROOT / "runs").glob("baseline-*")) / "4.json").read_text()
    )["registration"]
    source = [(raw[i], flags[i], np.array(stats[i]["H"])) for i in ids]
    _, _, w, _, diag = original(a, m)
    q = diag["quality"]
    f = {
        "V1": lambda: consensus(a, m, q, "quality"),
        "V2": lambda: ecc(a, m, w, q, source=source),
        "V3": lambda: robust(a, m, w, "huber"),
        "V4": lambda: pyramid(a, m, w, q, 3),
        "V5": lambda: color(a, m, q, w),
        "V6": lambda: classify(q, m, w, diag["risk"]),
    }[mode]
    times = []
    for _ in range(6):
        start = perf_counter()
        result = f()
        times.append(1000 * (perf_counter() - start))
        del result
    print(json.dumps({"ms": times, "peak": peak()}))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        measure(sys.argv[1])
    else:
        out = folder("cost")
        rows = {}
        for mode in ("V1", "V2", "V3", "V4", "V5", "V6"):
            data = subprocess.check_output([sys.executable, "-m", __spec__.name, mode])
            row = json.loads(data.splitlines()[-1])
            rows[mode] = row
            x = row["ms"][1:]
            print(mode, np.median(x), min(x), max(x), row["peak"], flush=True)
            dump(out / "cost.json", rows)
