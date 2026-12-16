"""Evaluation only. Register page evidence to T01/01, never feed it back to fusion."""

from time import perf_counter

import cv2 as cv
import numpy as np

from experiments.fusion.m2_baseline.run import panel, save

from .common import GROUPS, METHODS, dump, latest, load, new

PAGE = (960, 1358)
TEMPLATE = np.float32([[78, 88], [832, 75], [832, 1141], [89, 1138]])
RECT = np.float32([[0, 0], [959, 0], [959, 1357], [0, 1357]])
BASE = cv.getPerspectiveTransform(TEMPLATE, RECT)


def rectify(x, h, mask=False):
    return cv.warpPerspective(
        x, h, PAGE, flags=cv.INTER_NEAREST if mask else cv.INTER_LINEAR
    )


def features(x):
    g = cv.createCLAHE(3, (8, 8)).apply(cv.cvtColor(x, cv.COLOR_BGR2GRAY))
    h, w = g.shape
    mask = np.zeros_like(g)
    mask[int(0.15 * h) : int(0.88 * h), int(0.18 * w) : int(0.82 * w)] = 255
    return cv.SIFT_create(9000, contrastThreshold=0.015).detectAndCompute(g, mask)


def locate(x, target):
    a, f = features(x)
    b, g = target
    pairs = [
        p
        for p, q in cv.BFMatcher().knnMatch(f, g, k=2)
        if p.distance < 0.74 * q.distance
    ]
    u = np.float32([a[p.queryIdx].pt for p in pairs])
    v = np.float32([b[p.trainIdx].pt for p in pairs])
    H, flag = cv.findHomography(u, v, cv.RANSAC, 3)
    keep = flag.ravel() > 0
    err = np.linalg.norm(
        cv.perspectiveTransform(u[keep, None], H)[:, 0] - v[keep], axis=1
    )
    rect = BASE @ H
    corners = cv.perspectiveTransform(RECT[:, None], np.linalg.inv(rect))[:, 0]
    return {
        "H": rect,
        "inliers": int(keep.sum()),
        "ratio": keep.mean(),
        "p90": np.percentile(err, 90),
        "median": np.median(err),
        "corners": corners,
        "hull": cv.contourArea(cv.convexHull(v[keep])) / (895 * 1200),
    }


def main():
    out = new("geometry")
    audit = latest("audit")
    inputs = latest("images")
    target = features(cv.imread(str(audit / "T01/01.png")))
    for group in GROUPS:
        t = perf_counter()
        d = out / group
        d.mkdir()
        logs = {}
        tiles = []
        for stem in ["01", "02", "03", "04", "05", "reference"]:
            x = cv.imread(str(audit / group / (stem + ".png")))
            row = locate(x, target)
            if group == "T01" and stem == "01":
                row["H"] = BASE
            logs[stem] = row
            view = rectify(x, row["H"])
            save(d / (stem + ".png"), view)
            tiles.append((stem, view))
        dump(d / "geometry.json", logs)
        panel(d / "contact.jpg", tiles, 262, 346, 3)
        print(
            group,
            [
                (k, v["inliers"], round(v["p90"], 2), round(v["hull"], 2))
                for k, v in logs.items()
            ],
            round(perf_counter() - t, 2),
            flush=True,
        )
        if not (inputs / group / "R.json").exists():
            continue
        render(inputs / group, d, logs)


def render(src, d, logs):
    tiles = []
    for k in METHODS + "R":
        info = load(src / (k + ".json"))
        y = None
        if info["ok"]:
            x = cv.imread(str(src / (k + ".png")))
            H = np.asarray(logs[f"{info.get('ref', 0) + 1:02}"]["H"])
            if k == "B":
                h, w = cv.imread(str(src / "A.png")).shape[:2]
                u = np.float32(info["scan"]["corners"]) * np.float32([w, h])
                a, b = x.shape[:2]
                H = H @ cv.getPerspectiveTransform(
                    np.float32([[0, 0], [b - 1, 0], [b - 1, a - 1], [0, a - 1]]), u
                )
            y = rectify(x, H)
            save(d / (k + ".png"), y)
            save(
                d / (k + "_enh.png"), rectify(cv.imread(str(src / (k + "_enh.png"))), H)
            )
        tiles.append((k, y))
    panel(d / "methods.jpg", tiles, 390, 525, 4)


if __name__ == "__main__":
    main()
