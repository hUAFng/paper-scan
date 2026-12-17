"""E06. Run from repo root. No truth image participates in recovery."""

import argparse
import csv

import cv2 as cv
import numpy as np

from core.joint import Options, recover
from experiments.fusion.m5_final_evaluation.common import dump, load
from experiments.fusion.m41_advanced.benchmark import peak

from .audit import audit, files, groups, new

methods = {
    "A": {"mode": "original"},
    "B": {"mode": "standard"},
    "Ctrad": {"mode": "dewarp"},
    "Cmodel": {"mode": "dewarp", "dewarp": "model"},
    "Davg": {"mode": "fusion", "fusion": "average"},
    "Dmed": {"mode": "fusion", "fusion": "median"},
    "D": {"mode": "fusion"},
    "Etrad": {"order": "AB"},
    "Emodel": {"order": "AB", "dewarp": "model"},
    "Ftrad": {"order": "BA"},
    "Fmodel": {"order": "BA", "dewarp": "model"},
}


def save(path, img):
    if not cv.imwrite(str(path), img):
        raise OSError(str(path))


def table(file, rows):
    with file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def run_case(out, g, paths, key):
    dest = out / g / key
    dest.mkdir(parents=True)
    opt = Options(**methods[key], rotate180=g == "J01")
    r = recover(paths[:1] if key[0] in "ABC" else paths, opt)
    row = {
        "group": g,
        "method": key,
        "status": r.status,
        "success": r.success,
        "message": r.message,
        "partial": r.partial,
        "frames": r.frame_indices,
        "rejected": r.rejected,
        "peak_process_mib": peak(),
        **r.times,
    }
    extra = {"inputs": r.inputs, "diagnostics": r.diagnostics, "dewarp": {}}
    if r.fusion is not None:
        extra["registration"] = r.fusion.diagnostics.get("registration", [])
        if r.fusion.success and (r.partial or key[0] == "F"):
            save(dest / "fusion.png", r.fusion.image)
    folds = zero = 0
    for i, d in r.dewarps.items():
        extra["dewarp"][i] = {
            "message": d.message,
            "elapsed_ms": d.elapsed_ms,
            "ok": d.success,
            "diag": d.diagnostics,
        }
        if d.success:
            grid = d.grid
            x = np.diff(grid, axis=1)[:-1]
            y = np.diff(grid, axis=0)[:, :-1]
            jac = x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
            folds += int((jac < 0).sum())
            zero += int((jac == 0).sum())
            np.save(dest / f"grid{i}.npy", grid)
            if i in r.propagated:
                z = r.propagated[i]
                save(dest / f"support{i}.png", z.valid.astype(np.uint8) * 255)
                extra["dewarp"][i]["outside"] = int(z.outside.sum())
    row.update(
        folds=folds,
        zero=zero,
        unsafe=sum(r.diagnostics.get("unsafe_pixels", {}).values()),
    )
    if r.success:
        save(dest / "raw.png", r.raw)
        save(dest / "enh.png", r.image)
        overlay = r.image.copy()
        for name, color in [
            ("uncertain_mask", (0, 210, 255)),
            ("unreliable_mask", (0, 0, 255)),
            ("valid_mask", (170, 60, 10)),
        ]:
            mask = getattr(r, name)
            if mask is None:
                continue
            row[name] = float(mask.mean())
            save(dest / (name + ".png"), mask.astype(np.uint8) * 255)
            overlay[~mask if name == "valid_mask" else mask] = color
        save(dest / "overlay.png", cv.addWeighted(overlay, 0.55, r.image, 0.45, 0))
    dump(dest / "diagnostics.json", extra)
    dump(dest / "row.json", row)
    print(g, key, r.status, r.frame_indices, round(r.times["total_ms"]), flush=True)
    return row


def figures(out, names):
    rows = []
    for g in names:
        images = []
        for k in methods:
            d = out / g / k
            row = load(d / "row.json")
            rows.append(row)
            tile = np.full((294, 225, 3), 35, np.uint8)
            if row["success"]:
                a = cv.imread(str(d / "enh.png"))
                scale = min(222 / a.shape[1], 258 / len(a))
                a = cv.resize(a, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
                tile[: len(a), : a.shape[1]] = a
            cv.putText(
                tile, k + " " + row["status"], (2, 280), 0, 0.42, (255, 255, 255)
            )
            images.append(tile)
        images.append(np.zeros_like(tile))
        save(
            out / (g + ".jpg"),
            np.vstack([np.hstack(images[i : i + 4]) for i in (0, 4, 8)]),
        )
    table(out / "results.csv", rows)
    dump(out / "results.json", rows)


def run(out, sets):
    cv.setNumThreads(4)
    for g, paths in sets.items():
        for key in methods:
            run_case(out, g, paths, key)
    figures(out, sets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()
    dest = new("real")
    audit(dest)
    run(dest, {g: files(g) for g in groups})
    if not args.no_ocr:
        from .evaluate import evaluate

        evaluate(dest)
