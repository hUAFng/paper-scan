"""Second stage, development data only. Compare gated robust weighting and ECC + consensus."""

import json
from time import perf_counter

import cv2 as cv
import numpy as np

from core.fusion.illumination import ramp
from core.fusion.preprocessing import prepare
from core.fusion.weights import normalize
from experiments.fusion.m2_baseline.run import ROI, crop, panel, save
from experiments.fusion.m4_optimization.common import (
    aligned,
    assess,
    dump,
    gray,
    inputs,
)

from .baseline import ROOT, folder
from .baseline import original as adaptive
from .candidates import consensus, ecc, linear
from .corpus import DEV, cases
from .evaluate import aggregate, measure
from .risk import classify


def gated(a, m, w, q, ref=0):
    # A majority-weight anchor is already a weighted median. Suppress
    # outliers only under comparable illumination and reliable anchor texture.
    d = q[ref]
    gate = (
        ramp(w[ref], 0.5, 0.75)
        * d["glare"]
        * d["shadow"]
        * d["photometric_sharpness"]
        * ramp(d["score"], 1, 5)
    )
    target = gray(a[ref])
    raw = list(w)
    for i, x in enumerate(a):
        if i == ref:
            continue
        similar = 1 - ramp(cv.absdiff(d["background"], q[i]["background"]), 10, 32)
        error = cv.absdiff(gray(x), target).astype("f")
        raw[i] = w[i] * (
            1 - gate * similar * (1 - np.minimum(1, 20 / np.maximum(error, 1)))
        )
    ww, _ = normalize(raw, m)
    return linear(a, ww), ww


if __name__ == "__main__":
    out = folder("joint")
    data = {}
    for seed in DEV:
        for name, truth, a, m, lost, chars in cases(seed):
            t = perf_counter()
            y, _, w, bad, d = adaptive(a, m)
            q = d["quality"]
            z, ww = gated(a, m, w, q)
            loss, _ = classify(q, m, ww, d["risk"])
            data[str(seed) + name] = {
                "V7": dict(
                    ms=1000 * (perf_counter() - t),
                    **measure(truth, z, m, loss, lost, chars),
                )
            }
    dump(out / "dev.json", data)
    dump(out / "summary.json", aggregate(data))
    base = max((ROOT / "runs").glob("baseline-*"))
    for j in range(1, 6):
        a, m, ids = aligned(j)
        raw, flags, _ = prepare(inputs(j))
        stats = json.loads((base / f"{j}.json").read_text())["registration"]
        source = [(raw[i], flags[i], np.array(stats[i]["H"])) for i in ids]
        t = perf_counter()
        y, _, w, bad, d = adaptive(a, m)
        q = d["quality"]
        z, ww = gated(a, m, w, q)
        loss, _ = classify(q, m, ww, d["risk"])
        log = {"V7": dict(ms=1000 * (perf_counter() - t), **assess(z, j, a[0]))}
        save(out / f"{j}.png", z)
        t = perf_counter()
        b, n, rows = ecc(a, m, w, q, source=source)
        u, _, _, _, diag = adaptive(b, n)
        (v, _), _ = consensus(b, n, diag["quality"], "quality")
        log["ECC_consensus"] = dict(
            ms=1000 * (perf_counter() - t), **assess(v, j, a[0])
        )
        dump(out / f"{j}.json", log)
        panel(
            out / f"joint{j}.png",
            [
                (key, crop(x, ROI[j]))
                for key, x in zip(["M4", "gated", "ECC", "ECC+consensus"], [y, z, u, v])
            ],
            530,
            240,
            2,
        )
        print(j, log, flush=True)
        del d, q, diag
