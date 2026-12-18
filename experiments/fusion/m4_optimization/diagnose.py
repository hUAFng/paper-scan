"""F001 ROI forensics, without changing the official edge score."""

import json

import cv2 as cv
import numpy as np

from core.fusion.preprocessing import prepare, read_frame
from experiments.fusion.m2_baseline.run import ROI, crop, panel

from .common import M3, aligned, dump, folder, gray, group, inputs


def edges(a, t=130):
    return cv.Canny(a, round(t * 50 / 130), t) > 0


def f1(a, b):
    def hit(x, y):
        return (
            x & (cv.dilate(y.astype("uint8"), np.ones((3, 3), np.uint8)) > 0)
        ).sum() / max(1, x.sum())

    p, r = hit(a, b), hit(b, a)
    return 2 * p * r / max(1e-10, p + r)


def hp(x):
    return x.astype(np.float32) - cv.GaussianBlur(x, (0, 0), 4)


def main():
    out = folder("diagnose")
    d = M3 / group(1)
    meta = json.loads((d / "metrics.json").read_text())
    frames, _, _ = aligned(1)
    norm, _, record = prepare(inputs(1))

    def cut(x):
        return crop(x, ROI[1])

    ref = gray(cut(frames[0]))
    points = cv.goodFeaturesToTrack(ref, 500, 0.015, 5)

    def shift(g):
        q, s, _ = cv.calcOpticalFlowPyrLK(
            ref, g, points, None, winSize=(19, 19), maxLevel=1
        )
        back, ok, _ = cv.calcOpticalFlowPyrLK(
            g, ref, q, None, winSize=(19, 19), maxLevel=1
        )
        valid = (
            (s[:, 0] > 0)
            & (ok[:, 0] > 0)
            & (np.linalg.norm((back - points)[:, 0], axis=1) < 0.5)
        )
        delta = np.linalg.norm((q - points)[:, 0], axis=1)[valid]
        return [len(delta), *np.percentile(delta, [50, 90])] if len(delta) else [0]

    weights = []
    tiles = []
    stats = {}
    overlays = []
    for i, a in enumerate(frames):
        w = (
            cut(cv.imread(str(d / f"{i + 1:02}_weight.png"), -1)).astype("float32")
            / 65535
        )
        weights.append(w)
        H = np.array(meta["registration"][i]["H"])
        single = cv.warpPerspective(
            read_frame(inputs(1)[i])[0],
            H @ np.array(record[i]["matrix"]),
            a.shape[1::-1],
        )
        g = gray(cut(a))
        raw = gray(cut(norm[i]))
        stats[i + 1] = {
            "before_f1": f1(edges(raw), edges(ref)),
            "after_f1": f1(edges(g), edges(ref)),
            "lk": shift(g),
            "mean": g.mean(),
            "weight": w.mean(),
            "single_warp_MAE": cv.absdiff(gray(cut(single)), g).mean(),
            "single_warp_f1": f1(edges(gray(cut(single))), edges(ref)),
        }
        tiles.extend(
            [
                (f"Frame {i + 1}", cut(a)),
                (
                    "Weight",
                    cv.applyColorMap((w * 255).astype("uint8"), cv.COLORMAP_VIRIDIS),
                ),
            ]
        )
        overlays.extend(
            [
                (f"{i + 1} before", cv.merge([ref, raw, ref])),
                (f"{i + 1} after", cv.merge([ref, g, ref])),
            ]
        )
    panel(out / "weights.png", tiles, 560, 200, 2)
    panel(out / "overlay.png", overlays, 560, 200, 2)
    avg = gray(cut(cv.imread(str(d / "average.png"))))
    m = gray(cut(cv.imread(str(d / "weighted.png"))))

    def evaluate(g):
        return [
            int(edges(g).sum()),
            *[f1(edges(g, t), edges(ref)) for t in [90, 110, 130, 150, 170]],
            shift(g),
        ]

    light = np.clip(hp(m) + cv.GaussianBlur(ref, (0, 0), 4), 0, 255).astype("uint8")
    stats["thresholds"] = {
        k: evaluate(g)
        for k, g in [
            ("reference", ref),
            ("average", avg),
            ("weighted", m),
            ("swap_light", light),
        ]
    }
    e = edges(ref)
    variation = (
        sum(cv.magnitude(cv.Sobel(w, -1, 1, 0), cv.Sobel(w, -1, 0, 1)) for w in weights)
        / 8
    )
    stats["gradient_edge_flat"] = [variation[e].mean(), variation[~e].mean()]
    stats["regions"] = []
    zoom = []
    for i in range(3):
        s = slice(i * ref.shape[1] // 3, (i + 1) * ref.shape[1] // 3)
        z = [g[:, s] for g in (ref, avg, m)]
        stats["regions"].append(
            {
                "mean": [g.mean() for g in z],
                "edges": [edges(g).sum() for g in z],
                "f1": [f1(edges(g), edges(z[0])) for g in z],
                "weights": [w[:, s].mean() for w in weights],
            }
        )
        zoom.extend([(k, x) for k, x in zip(["Reference", "Average", "M3"], z)])
    panel(out / "regions.png", zoom, 440, 410)
    dump(out / "diagnosis.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
