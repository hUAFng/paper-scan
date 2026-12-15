"""Ground-truth scoring. Do not run TEST until model selection closes."""

from time import perf_counter

import cv2 as cv
import numpy as np

from experiments.fusion.m2_baseline.run import metrics, panel
from experiments.fusion.m4_optimization.common import dump, gray
from experiments.fusion.m4_optimization.synthetic import confusion, score

from .baseline import folder
from .baseline import original as adaptive
from .candidates import consensus
from .corpus import DEV, cases
from .screen import auxiliary, variants


def measure(truth, y, m, bad, lost, chars):
    valid = np.logical_or.reduce(m)
    err = cv.absdiff(truth, y)
    # Score only actual ink contours, excluding holes and nearby stencil.
    region = cv.dilate(chars.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
    region &= cv.erode(valid.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
    target = cv.Canny(gray(truth), 50, 130) > 0
    found = cv.Canny(gray(y), 50, 130) > 0
    return dict(
        **score(truth, y, valid),
        **confusion(bad, lost),
        **auxiliary(y, truth, valid),
        **metrics(y, (0, 0, 1, 1), target),
        text=err[valid & chars].mean(),
        stroke=confusion(found & region, target & region)["f1"],
        mse=np.square(err[valid].astype("f")).mean(),
    )


def aggregate(rows):
    summary = {}
    for method in next(iter(rows.values())):
        items = [r[method] for r in rows.values()]
        full = [r for r in items if r["ssim"] is not None]
        tp, fp, fn = [sum(x[k] for x in items) for k in ("tp", "fp", "fn")]
        s = {
            k: float(np.mean([x[k] for x in full]))
            for k in ("mae", "ink", "text", "ssim", "stroke", "edge_f1", "chroma", "ms")
        }
        s.update(
            psnr=10 * np.log10(255**2 / np.mean([x["mse"] for x in full])),
            tp=tp,
            fp=fp,
            fn=fn,
            p=tp / max(1, tp + fp),
            r=tp / max(1, tp + fn),
            f1=2 * tp / max(1, 2 * tp + fp + fn),
        )
        summary[method] = s
        print(
            method,
            *[round(s[k], 4) for k in ("mae", "text", "stroke", "chroma", "f1", "ms")],
            flush=True,
        )
    return summary


def development():
    root = folder("dev")
    data = {}
    refs = {}
    for seed in DEV:
        for name, truth, a, m, lost, chars in cases(seed):
            key = f"{seed}_{name}"
            data[key] = {}
            tiles = [("truth", truth)]
            t = perf_counter()
            for mode, y, bad, extra in variants(a, m):
                ms = 1000 * (perf_counter() - t)
                data[key][mode] = dict(ms=ms, **measure(truth, y, m, bad, lost, chars))
                tiles.append((mode, y))
                t = perf_counter()
            panel(root / (key + ".png"), tiles, 310, 190, 4)
            if name in ("refblur", "refglare", "shadow", "dx1.5", "motion", "mix"):
                shots = []
                refs[key] = {}
                for idx in range(3):
                    y, _, _, _, d = adaptive(a, m, idx)
                    for mode in ("M4", "quality", "median", "loo", "pair"):
                        z = (
                            y
                            if mode == "M4"
                            else consensus(a, m, d["quality"], mode)[0][0]
                        )
                        shots.append((mode + str(idx), z))
                        refs[key].setdefault(mode, []).append(
                            cv.absdiff(z, truth)[chars].mean()
                        )
                panel(root / (key + "_ref.png"), shots, 330, 190, 5)
        dump(root / "data.json", data)
        dump(root / "refs.json", refs)
    dump(root / "summary.json", aggregate(data))


if __name__ == "__main__":
    development()
