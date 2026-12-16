"""Visual evidence in fixed page coordinates. No inference about missing ink."""

import cv2 as cv
import numpy as np

from experiments.fusion.m2_baseline.run import panel
from experiments.fusion.m4_optimization.synthetic import confusion

from .common import GROUPS, METHODS, dump, latest, load, new
from .geometry import rectify
from .ocr_eval import occlusion


def edge_hit(g, r):
    def hit(e, f):
        return (
            e & (cv.dilate(f.astype("uint8"), np.ones((3, 3), np.uint8)) > 0)
        ).sum() / max(1, e.sum())

    def edges(a):
        return cv.Canny(cv.createCLAHE(2, (8, 8)).apply(a), 50, 130) > 0

    x, y = edges(g), edges(r)
    p, q = hit(x, y), hit(y, x)
    return 2 * p * q / max(p + q, 1e-10)


def grid(g):
    # Contrast ridge support at six printed outer/interior horizontal grid lines.
    score = []
    for y in (584, 630, 675, 849, 894, 940, 1056, 1101, 1147):
        x = g[y - 7 : y + 8, 165:798].astype("f")
        score.append(float(((np.median(x, axis=0) - x.min(0)) >= 12).mean()))
    return np.mean(score)


def quality(x, ref):
    g = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
    y = cv.cvtColor(ref, cv.COLOR_BGR2GRAY)
    roi = np.s_[390:550, 177:810]
    paper = np.array(
        [
            np.percentile(g[j : j + 90, i : i + 90], 90)
            for j in range(320, 1199, 90)
            for i in range(120, 760, 90)
        ]
    )
    ab = cv.cvtColor(x, cv.COLOR_BGR2Lab)[:, :, 1:].astype("f")
    ref_ab = cv.cvtColor(ref, cv.COLOR_BGR2Lab)[:, :, 1:].astype("f")
    return {
        "spread": np.ptp(np.percentile(paper, [10, 90])),
        "contrast": np.ptp(np.percentile(g[roi], [2, 95])),
        "edge": edge_hit(g[roi], y[roi]),
        "high": (g[80:-80, 90:-90] >= 245).mean(),
        "figure_chroma_gap": np.abs(ab - ref_ab)[120:320, 350:610].mean(),
        "table_support": grid(g),
        "shadow_gap": abs(
            float(np.percentile(g[390:830, 150:400], 90))
            - float(np.percentile(g[390:830, 575:810], 90))
        ),
        "paper": np.median(paper),
        "lap": cv.Laplacian(g[roi], cv.CV_32F).var(),
        "bgr": x[350:1200, 145:810].mean((0, 1)),
    }


def main():
    out = new("visual")
    for group in GROUPS:
        dest = out / group
        dest.mkdir()
        geo = latest("geometry") / group
        src = latest("images") / group
        H = np.asarray(load(geo / "geometry.json")["01"]["H"])
        ref = cv.imread(str(geo / "reference.png"))
        data = {}
        text = []
        table = []
        focus = []
        boxes = {
            "T01": (155, 385, 820, 553),
            "T02": (124, 390, 491, 685),
            "T03": (132, 550, 511, 682),
            "T04": (140, 450, 605, 683),
            "T05": (170, 485, 825, 1118),
        }
        u, v, U, V = boxes[group]
        for k in ["01", "02", "03", "04", "05", *METHODS, "R", "reference"]:
            path = geo / (k + ".png")
            if not path.exists():
                data[k] = {"failure": True}
                continue
            x = cv.imread(str(path))
            data[k] = quality(x, ref)
            if k not in METHODS + "R" and k != "reference":
                continue
            text.append((k, x[390:550, 160:822]))
            table.append((k, x[550:685, 130:830]))
            focus.append((k, x[v:V, u:U]))
        for title, items in [("text", text), ("table", table), ("focus", focus)]:
            panel(
                dest / (title + ".png"), items, 565, 264 if title == "focus" else 158, 3
            )
        dump(dest / "metrics.json", data)
        masks = {}
        for label, name in [("loss", "G_bad"), ("uncertain", "uncertain")]:
            masks[label] = (
                rectify(cv.imread(str(src / (name + ".png")), 0), H, True) > 0
            )
        masks["union"] = masks["loss"] | masks["uncertain"]
        tiles = []
        truth = occlusion() if group == "T05" else np.zeros_like(masks["loss"])
        for k, m in masks.items():
            view = ref.copy()
            view[m] = (view[m] * 0.45 + [0, 0, 129]).astype("uint8")
            if group == "T05":
                cv.drawContours(
                    view,
                    cv.findContours(
                        truth.astype("uint8"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
                    )[0],
                    -1,
                    (0, 255, 0),
                    3,
                )
            tiles.append((k, view))
        panel(dest / "risks.png", tiles, 390, 510, 3)
        dump(
            dest / "risk.json",
            {
                k: {
                    "fraction": m.mean(),
                    **(confusion(m, truth) if group == "T05" else {}),
                }
                for k, m in masks.items()
            },
        )
        weights = []
        for k in "EFG":
            for i in load(src / (k + ".json"))["indices"]:
                w = cv.imread(str(src / f"{k}_{i}_weight.png"), -1)
                weights.append(
                    (
                        f"{k} {i + 1}",
                        cv.applyColorMap(
                            (rectify(w, H) / 257).astype("uint8"), cv.COLORMAP_TURBO
                        ),
                    )
                )
        panel(dest / "weights.jpg", weights, 232, 302, 5)
        for key in ("shadow", "glare", "structure", "sharpness", "exposure"):
            panel(
                dest / (key + ".jpg"),
                [(p.stem, cv.imread(str(p))) for p in sorted(src.glob(f"?_{key}.png"))],
                245,
                305,
                5,
            )
        print(group, flush=True)


if __name__ == "__main__":
    main()
