"""Run from repository root with python -m experiments.fusion.m2_baseline.run."""

import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2 as c
import numpy as np

from app import scan_one
from core.fusion import fuse_documents
from core.fusion.alignment import LIMITS, features, register
from core.fusion.blending import blend
from core.fusion.preprocessing import prepare
from core.scan import enhance_color

ROOT = Path(__file__).parent
# Normalized text/mark regions on input 01. Avoid table edges for light metrics.
ROI = {
    1: (0.17, 0.67, 0.77, 0.84),
    2: (0.42, 0.40, 0.58, 0.61),
    3: (0.24, 0.54, 0.74, 0.73),
    4: (0.24, 0.43, 0.73, 0.61),
    5: (0.15, 0.49, 0.59, 0.58),
}


def save(p, a):
    if not c.imwrite(str(p), a):
        raise OSError(p)


def panel(path, items, width=420, height=460, cols=3):
    cells = []
    for label, a in items:
        tile = np.full((height + 48, width, 3), 25, np.uint8)
        if a is not None:
            h, w = a.shape[:2]
            s = min((width - 12) / w, (height - 8) / h)
            b = c.resize(
                a,
                None,
                fx=s,
                fy=s,
                interpolation=c.INTER_AREA if s < 1 else c.INTER_CUBIC,
            )
            if b.ndim == 2:
                b = c.cvtColor(b, c.COLOR_GRAY2BGR)
            y = (height - len(b)) // 2 + 43
            x = (width - b.shape[1]) // 2
            tile[y : y + len(b), x : x + b.shape[1]] = b
        c.putText(tile, label, (10, 30), 0, 0.62, (225, 225, 225), 1, c.LINE_AA)
        cells.append(tile)
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    save(
        path,
        np.vstack([np.hstack(cells[i : i + cols]) for i in range(0, len(cells), cols)]),
    )


def crop(a, box):
    h, w = a.shape[:2]
    x, y, X, Y = box
    return a[int(y * h) : int(Y * h), int(x * w) : int(X * w)]


def metrics(a, box, edges):
    g = c.cvtColor(a, c.COLOR_BGR2GRAY)
    roi = crop(g, box)
    bg = np.percentile(crop(g, (0.2, 0.2, 0.8, 0.8)), 90, axis=None)
    tiles = c.resize(
        crop(g, (0.2, 0.2, 0.8, 0.8)), (480, 480), interpolation=c.INTER_AREA
    )
    paper = np.percentile(tiles.reshape(8, 60, 8, 60), 90, axis=(1, 3))
    edge = c.Canny(roi, 50, 130) > 0

    def hit(x, y):
        return float(
            (x & (c.dilate(y.astype("uint8"), np.ones((3, 3), np.uint8)) > 0)).sum()
            / max(1, x.sum())
        )

    p, r = hit(edge, edges), hit(edges, edge)
    return {
        "background": float(bg),
        "spread": float(np.percentile(paper, 90) - np.percentile(paper, 10)),
        "contrast": float(np.percentile(roi, 95) - np.percentile(roi, 5)),
        "dark_strokes": float((roi < 100).mean()),
        "bright": float((roi >= 245).mean()),
        "edge_f1": 2 * p * r / max(p + r, 1e-8),
    }


def run(j, dest):
    folder = next(Path("data/fusion").glob(f"F00{j}_*"))
    out = dest / folder.name
    out.mkdir(parents=True, exist_ok=False)
    paths = [folder / f"{i:02d}.jpg" for i in range(1, 6)]
    originals = [(p.name, c.imread(str(p))) for p in paths + [folder / "reference.jpg"]]
    panel(out / "inputs.jpg", originals)
    inventory = [
        {
            "file": name,
            "shape": a.shape,
            "brightness": float(c.cvtColor(a, c.COLOR_BGR2GRAY).mean()),
            "clip": float((a.max(2) == 255).mean()),
        }
        for name, a in originals
    ]
    del originals
    t = perf_counter()
    a, m, records = prepare(paths)
    log = {
        "input": records,
        "inventory": inventory,
        "limits": LIMITS,
        "roi": ROI[j],
        "opencv": c.__version__,
        "numpy": np.__version__,
        "prepare_ms": (perf_counter() - t) * 1000,
    }
    panel(out / "normalized.jpg", [(p.name, x) for p, x in zip(paths, a)])
    images = {"single": a[0]}
    old, info = scan_one(paths[0])
    log["scan"] = info.get("error", "ok")
    if old is not None:
        save(out / "scan.png", old)
    for method in ["average", "median"]:
        z = fuse_documents(a, method, valid_masks=m)
        log[method] = dict(
            indices=z.frame_indices, ms=z.elapsed_ms, message=z.message, **z.diagnostics
        )
        if not z.success:
            continue
        images[method] = z.image
        save(out / "valid.png", z.valid_mask.astype("uint8") * 255)
        save(out / "unreliable.png", z.unreliable_mask.astype("uint8") * 255)
        for i, w, img in zip(z.frame_indices, z.weight_maps, z.aligned_images):
            save(
                out / f"{method}_weight_{i + 1}.png",
                np.rint(w * 65535).astype("uint16"),
            )
            if method == "average":
                save(out / f"aligned_{i + 1}.png", img)
                save(out / f"mask_{i + 1}.png", (w > 0).astype("uint8") * 255)
    ids = z.frame_indices or list(range(len(a)))
    t = perf_counter()
    images["direct"] = blend([a[i] for i in ids], [m[i] for i in ids], "average")[0]
    log["direct_ms"] = (perf_counter() - t) * 1000
    ref = a[0]
    rf = features(ref, m[0])
    keys = [("01 reference frame", c.drawKeypoints(ref, rf[0][:300], None))]
    for i in range(1, 5):
        trace = {}
        b, _, q = register(a[i], m[i], ref, m[0], rf, trace)
        keys.append((paths[i].name, c.drawKeypoints(a[i], trace["k"][:300], None)))
        for label in ["good", "inliers"]:
            vis = c.drawMatches(
                a[i], trace["k"], ref, trace["l"], trace[label][:80], None, flags=2
            )
            save(out / f"{label}_{i + 1}.jpg", vis)
        before = c.addWeighted(a[i], 0.5, ref, 0.5, 0)
        after = None if b is None else c.addWeighted(b, 0.5, ref, 0.5, 0)
        panel(
            out / f"overlay_{i + 1}.jpg",
            [(paths[i].name, a[i]), ("Before", before), (q["reason"], after)],
            540,
            580,
        )
    panel(out / "features.jpg", keys)
    if z.success:
        selected = list(zip(z.frame_indices, z.aligned_images))
        log["accepted_names"] = [paths[i].name for i, _ in selected]
        panel(
            out / "detail.jpg",
            [(paths[i].name, crop(img, ROI[j])) for i, img in selected]
            + [(k, crop(images[k], ROI[j])) for k in ("average", "median")],
            540,
            230,
            2,
        )

    order = ["single", "direct", "average", "median"]
    edges = c.Canny(c.cvtColor(crop(ref, ROI[j]), c.COLOR_BGR2GRAY), 50, 130) > 0
    log["metrics"] = {}
    log["aligned_metrics"] = {
        paths[i].name: metrics(img, ROI[j], edges)
        for i, img in zip(z.frame_indices, z.aligned_images)
    }
    for k, x in images.items():
        save(out / (k + ".png"), x)
        save(out / (k + "_enhanced.png"), enhance_color(x))
        log["metrics"][k] = metrics(x, ROI[j], edges)
    panel(
        out / "comparison.jpg",
        [(k, images.get(k)) for k in order] + [("Original scan: " + log["scan"], old)],
    )
    panel(
        out / "text.png",
        [(k, crop(images[k], ROI[j])) for k in order if k in images],
        620,
        260,
        2,
    )
    (out / "metrics.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(folder.name, log["scan"], ids, flush=True)


if __name__ == "__main__":
    dest = ROOT / "runs"
    if dest.exists():
        dest = dest / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(dest)
    c.setRNGSeed(42)
    for j in (3, 4, 5, 1, 2):
        run(j, dest)
