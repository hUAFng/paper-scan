"""Run from the repository root. Images and measurements stay under ignored runs/."""

import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from app import scan_one
from core.fusion import fuse_documents
from core.fusion.alignment import LIMITS
from core.fusion.blending import blend
from core.fusion.preprocessing import prepare
from core.fusion.weights import FACTORS, adaptive, combine
from core.scan import enhance_color
from experiments.fusion.m2_baseline.run import ROI, crop, metrics, panel, save

ROOT = Path(__file__).parent


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")


def synthetic(out):
    out.mkdir()
    truth = np.full((300, 500, 3), 220, np.uint8)
    for y in range(25, 300, 30):
        cv.putText(
            truth, "Paper 0123456789 Quality", (8, y), 0, 1, (23, 23, 23), 2, cv.LINE_AA
        )
    save(out / "truth.png", truth)
    ink = truth[:, :, 0] < 100
    save(out / "ink.png", ink.astype("uint8") * 255)
    masks = [np.ones(ink.shape, bool)] * 3
    frames = []
    lost = np.zeros_like(ink)
    lost[90:200, 200:270] = True
    save(out / "lost.png", lost.astype("uint8") * 255)
    for i in range(3):
        a = truth.copy()
        for name, j in [("shadow", i), ("glare", (i + 1) % 3)]:
            region = np.zeros_like(ink)
            region[:, j * 160 + 15 : j * 160 + 115] = True
            a[region] = a[region] * 0.48 if name == "shadow" else 255
            save(out / f"{name}_{i}.png", region.astype("uint8") * 255)
        a[lost] = 255
        frames.append(a)
        save(out / f"input_{i}.png", a)
    pred, _, _, bad, _ = adaptive(frames, masks)
    save(out / "risk.png", bad.astype("uint8") * 255)
    data = {
        "recall": float(bad[lost].mean()),
        "precision": float(lost[bad].mean()) if bad.any() else 0,
    }
    for k, a in [
        ("average", blend(frames, masks, "average")[0]),
        ("median", blend(frames, masks, "median")[0]),
        ("weighted", pred),
    ]:
        save(out / (k + ".png"), a)
        err = np.abs(a.astype(float) - truth)
        data[k] = {
            "mae": float(err.mean()),
            "ink_mae": float(err[ink].mean()),
            "recoverable_mae": float(err[~lost].mean()),
            "psnr": cv.PSNR(a, truth),
        }
    dump(out / "metrics.json", data)
    return data


def experiment(j, root):
    folder = next(Path("data/fusion").glob(f"F00{j}_*"))
    out = root / folder.name
    out.mkdir()
    paths = [folder / f"{i:02d}.jpg" for i in range(1, 6)]
    panel(out / "inputs.jpg", [(p.name, cv.imread(str(p))) for p in paths])
    frames, masks, record = prepare(paths)
    box = ROI[j]
    edge = cv.Canny(cv.cvtColor(crop(frames[0], box), cv.COLOR_BGR2GRAY), 50, 130) > 0
    t = perf_counter()
    old, info = scan_one(paths[0])
    log = {
        "input": record,
        "scan": info.get("error", "ok"),
        "scan_ms": 1000 * (perf_counter() - t),
        "roi": box,
        "metrics": {},
        "total_ms": {},
        "blend_ms": {},
    }
    if old is not None:
        save(out / "scan.png", old)
    results = {"single": frames[0]}
    previous = ROOT.parent / "m2_baseline" / "runs" / folder.name
    for method in ("average", "median", "weighted"):
        z = fuse_documents(frames, method, valid_masks=masks)
        if not z.success:
            raise RuntimeError(z.message)
        if method == "average":
            ids = z.frame_indices
            flags = [w > 0 for w in z.weight_maps]
            geom = z.diagnostics["registration"]
        assert ids == z.frame_indices
        for left, right in zip(geom, z.diagnostics["registration"]):
            assert left["H"] == right["H"]
        if method != "weighted" and (previous / (method + ".png")).exists():
            assert np.array_equal(cv.imread(str(previous / (method + ".png"))), z.image)
        results[method] = z.image
        log["total_ms"][method] = z.elapsed_ms
        log["blend_ms"][method] = z.diagnostics["blend_ms"]
    log.update(
        registration=geom, indices=ids, unreliable=float(z.unreliable_mask.mean())
    )
    maps = z.diagnostics["quality"]
    for i, d, w, m in zip(ids, maps, z.weight_maps, flags):
        for k, x in {**d, "weight": w, "valid": m}.items():
            if k in ("score", "contrast", "brightness"):
                continue
            scaled = x / 255 if k in ("background", "background_gap") else x
            save(
                out / f"{i + 1:02}_{k}.png",
                np.rint(np.clip(scaled, 0, 1) * 65535).astype(np.uint16),
            )
    for k, b in {
        **z.diagnostics["risk"],
        "unreliable": z.unreliable_mask,
        "valid": z.valid_mask,
    }.items():
        save(out / (k + ".png"), b.astype("uint8") * 255)
    log["risk_fraction"] = {
        k: float(b.mean()) for k, b in z.diagnostics["risk"].items()
    }
    log["combine_ms"] = {}
    for skip in ("none", *FACTORS, "all"):
        keys = [] if skip == "all" else [k for k in FACTORS if k != skip]
        t = perf_counter()
        a, _, _ = combine(z.aligned_images, flags, maps, keys)
        log["combine_ms"][skip] = 1000 * (perf_counter() - t)
        if skip == "none":
            assert np.array_equal(a, z.image)
        elif skip == "all":
            assert np.max(cv.absdiff(a, results["average"])) <= 1
        else:
            results["no_" + skip] = a
    for k, a in results.items():
        log["metrics"][k] = metrics(a, box, edge)
        save(out / (k + ".png"), a)
        save(out / (k + "_enhanced.png"), enhance_color(a))
    dump(out / "metrics.json", log)
    panel(
        out / "comparison.jpg",
        [(k, results[k]) for k in ("single", "average", "median", "weighted")]
        + [
            ("Scan: " + log["scan"], old),
            ("Unreliable", z.unreliable_mask.astype("uint8") * 255),
        ],
        500,
        560,
    )
    panel(
        out / "detail.png",
        [
            (k, crop(results[k], box))
            for k in ("single", "average", "median", "weighted")
        ],
        660,
        280,
        2,
    )
    panel(
        out / "ablation.png",
        [
            (k, crop(a, box))
            for k, a in results.items()
            if k not in ("single", "median")
        ],
        540,
        235,
        2,
    )
    panel(
        out / "weights.jpg",
        [
            (
                paths[i].name,
                cv.applyColorMap(np.rint(w * 255).astype("uint8"), cv.COLORMAP_VIRIDIS),
            )
            for i, w in zip(ids, z.weight_maps)
        ],
    )
    return log["metrics"]["weighted"]


if __name__ == "__main__":
    cv.setRNGSeed(42)
    dest = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print(dest, flush=True)
    dump(
        dest / "parameters.json",
        {
            "limits": LIMITS,
            "seed": 42,
            "numpy": np.__version__,
            "opencv": cv.__version__,
            "factors": FACTORS,
        },
    )
    for module in ("illumination", "quality", "weights"):
        source = Path("core/fusion") / (module + ".py")
        (dest / (module + ".txt")).write_bytes(source.read_bytes())
    with (dest / "run.log").open("x") as f:
        for j in (0, 3, 4, 5, 1, 2):
            data = experiment(j, dest) if j else synthetic(dest / "synthetic")
            print(j, data, file=f, flush=True)
            print(j, data, flush=True)
