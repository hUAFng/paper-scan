"""Serial Windows peak working sets and untraced, full diagnostic API timings."""

import ctypes as C
import json
import subprocess
import sys
from time import perf_counter

import numpy as np

from core import fusion
from core.fusion.preprocessing import prepare
from experiments.fusion.m4_optimization.common import dump, inputs

from .baseline import folder, freeze


def peak():
    class Counters(C.Structure):
        _fields_ = [
            ("size", C.c_ulong),
            ("faults", C.c_ulong),
            ("peak", C.c_size_t),
            ("rest", C.c_size_t * 7),
        ]

    p = Counters()
    if not C.windll.psapi.GetProcessMemoryInfo(C.c_void_p(-1), C.byref(p), C.sizeof(p)):
        raise OSError("memory counter unavailable")
    return p.peak / 2**20


def worker(j, method):
    from pathlib import Path

    api = freeze(Path(sys.argv[3])) if method == "M4" else fusion
    a, m, _ = prepare(inputs(j))
    rows = []
    for trial in range(6):
        t = perf_counter()
        z = api.fuse_documents(a, valid_masks=m)
        ms = 1000 * (perf_counter() - t)
        assert z.success and z.frame_indices == list(range(5))
        rows.append(
            {
                "ms": ms,
                "blend": z.diagnostics["blend_ms"],
                "registration": sum(x["ms"] for x in z.diagnostics["registration"]),
                "peak": peak(),
            }
        )
        del z
    print(json.dumps(rows))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]), sys.argv[2])
    else:
        root = folder("bench")
        data = {}
        for j, methods in [(4, ["M4", "M41"]), (5, ["M41", "M4"])]:
            for method in methods:
                rows = json.loads(
                    subprocess.check_output(
                        [
                            sys.executable,
                            "-m",
                            __spec__.name,
                            str(j),
                            method,
                            str(root / str(j)),
                        ]
                    )
                )
                x = [r["ms"] for r in rows[1:]]
                data[str(j) + method] = rows
                dump(root / "times.json", data)
                print(
                    j,
                    method,
                    np.median(x),
                    min(x),
                    max(x),
                    rows[-1]["peak"],
                    flush=True,
                )
