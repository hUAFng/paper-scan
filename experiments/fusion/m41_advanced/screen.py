"""Ablate one stage at a time on cached M4 geometry."""

import json
from time import perf_counter

import cv2 as cv
import numpy as np

from core.fusion.blending import blend
from core.fusion.preprocessing import prepare
from experiments.fusion.m2_baseline.run import ROI, crop, panel, save
from experiments.fusion.m4_optimization.common import (
    aligned,
    assess,
    dump,
    gray,
    inputs,
)

from .baseline import folder
from .baseline import original as adaptive
from .candidates import color, consensus, ecc, robust
from .pyramid import pyramid
from .risk import classify


def variants(a, m, ref=0):
    y, _valid, w, bad, diag = adaptive(a, m, ref)
    q = diag["quality"]
    yield "V0", y, bad, {}
    for mode in ("median", "quality", "pair", "loo"):
        (z, _), s = consensus(a, m, q, mode)
        yield "V1_" + mode, z, bad, {"support": s}
    yield "V3_median", blend(a, m, "median")[0], bad, {}
    for mode in ("wmedian", "huber", "mix", "reject"):
        yield "V3_" + mode, robust(a, m, w, mode)[0], bad, {}
    for depth in (2, 3, 4):
        for split in (False, True):
            preview = []
            z = pyramid(a, m, w, q, depth, split, preview)
            yield f"V4_{depth}_{int(split)}", z, bad, {"levels": preview}
    z, gains = color(a, m, q, w)
    yield "V5", z, bad, {"gains": gains}
    loss, extra = classify(q, m, w, diag["risk"])
    yield (
        "V6",
        y,
        loss,
        {"uncertain": extra["uncertain"].mean(), "trusted": extra["trusted"].mean()},
    )


def auxiliary(y, ref, mask):
    lab = cv.cvtColor(y, cv.COLOR_BGR2Lab)
    delta = cv.absdiff(lab, cv.cvtColor(ref, cv.COLOR_BGR2Lab))
    ab = lab[:, :, 1:].astype("f")
    safe = cv.erode(mask.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    flat = (cv.dilate(gray(ref), None) - cv.erode(gray(ref), None) < 12) & safe
    return {
        "chroma": delta[:, :, 1:][mask].mean(),
        "seam": np.abs(cv.Laplacian(ab, -1))[flat].mean() if flat.any() else None,
    }


def real(out, baseline):
    for j in range(1, 6):
        dest = out / str(j)
        dest.mkdir()
        a, m, ids = aligned(j)
        log = {}
        tiles = []

        def record(
            name, y, bad, extra, t, j=j, a=a, m=m, dest=dest, log=log, tiles=tiles
        ):
            ms = 1000 * (perf_counter() - t)
            if "support" in extra:
                save(
                    dest / (name + "_support.png"),
                    (255 * extra.pop("support")[-1]).astype("uint8"),
                )
            if "levels" in extra:
                panel(dest / (name + "_levels.png"), extra.pop("levels"), 440, 420, 2)
            log[name] = dict(
                ms=ms,
                risk=bad.mean(),
                **assess(y, j, a[0]),
                **auxiliary(y, a[0], m[0]),
                **extra,
            )
            save(dest / (name + ".png"), y)
            save(dest / (name + "_risk.png"), bad.astype("uint8") * 255)
            tiles.append((name, crop(y, ROI[j])))

        t = perf_counter()
        for name, y, bad, extra in variants(a, m):
            record(name, y, bad, extra, t)
            t = perf_counter()
        raw, flags, _ = prepare(inputs(j))
        stats = json.loads((baseline / f"{j}.json").read_text())["registration"]
        source = [(raw[i], flags[i], np.array(stats[i]["H"])) for i in ids]
        _, _, w, _, diag = adaptive(a, m)
        for mode in ("all", "demand", "double"):
            t = perf_counter()
            b, n, rows = ecc(
                a,
                m,
                w,
                diag["quality"],
                mode == "all",
                None if mode == "double" else source,
            )
            ecc_ms = (perf_counter() - t) * 1000
            y, _, _, bad, _ = adaptive(b, n)
            for row in rows:
                i = row["index"]
                row["input"] = ids[i]
                if row["take"]:
                    save(dest / f"{mode}_{i}_mask.png", n[i].astype("uint8") * 255)
                    panel(
                        dest / f"{mode}_{i}.png",
                        [
                            (label, crop(cv.addWeighted(a[0], 0.5, x, 0.5, 0), ROI[j]))
                            for label, x in zip(["before", "after"], [a[i], b[i]])
                        ],
                        540,
                        230,
                        2,
                    )
            record("V2_" + mode, y, bad, {"ecc_ms": ecc_ms, "decisions": rows}, t)
            print(
                j,
                mode,
                [
                    (
                        round(r["gradient"], 3),
                        round(r["mass"], 3),
                        r["trigger"],
                        r["take"],
                    )
                    for r in rows
                ],
                flush=True,
            )
        panel(dest / "comparison.png", tiles, 500, 210, 3)
        dump(dest / "scores.json", log)
        del diag


if __name__ == "__main__":
    from .baseline import ROOT

    real(folder("screen"), max((ROOT / "runs").glob("baseline-*")))
