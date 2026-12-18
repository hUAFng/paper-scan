"""Fixed layout, approximate anchors drawn on input photos only, never fit to scores."""

from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from evaluation.dewarp_metrics import line_straightness
from experiments.fusion.m5_final_evaluation import ocr_eval as ocr
from experiments.fusion.m5_final_evaluation.common import dump, load, sha
from experiments.fusion.m5_final_evaluation.extract_truth import parse

from .audit import groups
from .experiment import save, table
from .recognize import recognize

# Input-only annotations on 360x480 previews. At caption, and centres of
# tables 1,2,3, last line: left and right ordinates across the printed width.
ties = {
    "J01": ([114, 214, 307, 370, 404], [102, 198, 294, 355, 391], 71, 292),
    "J02": ([107, 211, 310, 377, 411], [107, 215, 313, 381, 415], 62, 287),
    "J03": ([140, 231, 316, 383, 416], [139, 237, 327, 392, 427], 65, 286),
    "J04": ([148, 234, 319, 383, 416], [137, 225, 311, 373, 406], 76, 301),
    "J05": ([116, 214, 312, 378, 414], [114, 210, 304, 368, 404], 74, 301),
}
levels = [344, 635, 899, 1106, 1225]
# Brown occluder in each normalized J05 frame (240x320 thumbnails).
polys = np.float32(
    [
        [[81, 117], [172, 62], [221, 159], [133, 219]],
        [[79, 120], [168, 66], [217, 164], [129, 219]],
        [[79, 122], [167, 68], [216, 165], [129, 222]],
        [[81, 121], [166, 69], [215, 162], [130, 218]],
        [[80, 125], [165, 71], [215, 164], [131, 221]],
    ]
)


def layout(g, xy):
    l, r, left, right = ties[g]
    x, y = np.asarray(xy).T
    s = (x - left) / (right - left)
    yy = np.zeros_like(y, dtype=float)
    # interpolate vertical anchors for each x before inverting the mapping
    for i in range(len(l) - 1):
        low = l[i] * (1 - s) + r[i] * s
        high = l[i + 1] * (1 - s) + r[i + 1] * s
        take = ((y >= low) | (i == 0)) & ((y < high) | (i == len(l) - 2))
        yy[take] = levels[i] + (y[take] - low[take]) / (high[take] - low[take]) * (
            levels[i + 1] - levels[i]
        )
    return np.column_stack((142 + s * 676, yy))


def hidden(out):
    root = out / "J05" / "D"
    diag = load(root / "diagnostics.json")
    h, w = cv.imread(str(out / "J05/A/raw.png")).shape[:2]
    boxes = []
    for row, poly in zip(diag["registration"], polys, strict=True):
        if row["H"] is None:
            return None
        pts = cv.perspectiveTransform(
            (poly * np.float32([w / 240, h / 320]))[None], np.array(row["H"])
        )[0]
        mapped = layout("J05", pts * [360 / w, 480 / h])
        boxes.append(
            cv.fillConvexPoly(np.zeros((1358, 960), np.uint8), np.int32(mapped), 1) > 0
        )
    mask = np.logical_and.reduce(boxes)
    save(out / "estimated_hidden.png", mask.astype(np.uint8) * 255)
    return mask


def geometry_scores(gray, boxes):
    residual = []
    table_lines = []
    for poly, _, _ in boxes:
        pts = np.asarray(poly)
        xmin, ymin = np.maximum(0, pts.min(0).astype(int))
        xmax, ymax = pts.max(0).astype(int)
        if xmax - xmin < 0.20 * gray.shape[1] or ymax - ymin < 6:
            continue
        line = []
        for j, col in enumerate(np.array_split(gray[ymin:ymax, xmin:xmax], 12, axis=1)):
            if not col.size:
                continue
            ink = np.maximum(0, np.percentile(col, 90) - col.astype(float) - 25)
            if ink.sum() > 150:
                line.append(
                    [
                        j * (xmax - xmin) / 12,
                        np.average(np.arange(len(col)), weights=ink.sum(1)),
                    ]
                )
        if len(line) >= 7:
            residual.append(line_straightness(np.array(line), len(gray)))
    # Long dark horizontal structures. Curves too broken to fit are N/A.
    bw = cv.adaptiveThreshold(
        gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 31, 12
    )
    horizontal = cv.morphologyEx(bw, cv.MORPH_OPEN, np.ones((1, 17), np.uint8))
    for c in cv.findContours(horizontal, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
        _, _, w, h = cv.boundingRect(c)
        if w > gray.shape[1] * 0.25 and h < 0.05 * len(gray):
            table_lines.append(line_straightness(c[:, 0, :], len(gray)))
    return {
        "baseline_rms": float(np.median(residual)) if residual else None,
        "lines": len(residual),
        "horizontal_rms": float(np.median(table_lines)) if table_lines else None,
        "horizontal_count": len(table_lines),
    }


def photo(a, valid):
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    h, w = gray.shape
    central = valid.copy()
    central[: h // 4] = False
    central[-h // 6 :] = False
    central[:, : w // 5] = False
    central[:, -w // 5 :] = False
    if not central.any():
        return {}
    bg = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    lum = bg[central].astype(float)
    contrast = lum - gray[central]
    grad = cv.Sobel(gray, cv.CV_32F, 1, 0)
    edge = (np.abs(grad) > 70) & central
    double = (
        edge
        & np.roll(edge, 4, axis=1)
        & (np.sign(grad) == np.sign(np.roll(grad, 4, axis=1)))
    )
    return {
        "background_sd": float(lum.std()),
        "dark_fraction": float((lum < 0.8 * np.percentile(lum, 90)).mean()),
        "clipped_fraction": float((gray[central] >= 252).mean()),
        "local_contrast_p95": float(np.percentile(contrast, 95)),
        "chroma_mean": float(np.ptp(a[central], axis=1).mean()),
        "paired_edges_proxy": float(double.sum() / max(1, edge.sum())),
    }


def evaluate(out):
    if not (out / "J05/Fmodel/enh_ocr.json").exists():
        recognize(out)
    regions = hidden(out)
    scores = []
    for g in groups:
        doc = Path("data/joint") / g / "truth/truth.docx"
        if (
            sha(doc)
            != "7022fb686a4b6f4140a829d5e21d9e8a6e34eb6287c0cf85eeaa3fe17f20bab1"
        ):
            raise ValueError("Layout requires the reviewed print document")
        with ZipFile(doc) as z:
            truth = ocr.rows(parse(z.read("word/document.xml"))[0])
        mask = (
            regions
            if g == "J05" and regions is not None
            else np.zeros((1358, 960), bool)
        )
        h, w = cv.imread(str(out / g / "A/raw.png")).shape[:2]
        for row in load(out / "results.json"):
            if row["group"] != g:
                continue
            key = row["method"]
            d = out / g / key
            grid = (
                np.load(d / "grid0.npy", mmap_mode="r")
                if (d / "grid0.npy").exists()
                else None
            )
            H = load(d / "diagnostics.json")["diagnostics"].get("perspective")

            def map_points(p, grid=grid, H=H, g=g, w=w, h=h):
                pts = np.float32(p)
                if grid is not None:
                    pts = grid[
                        np.clip(np.int32(pts[:, 1]), 0, len(grid) - 1),
                        np.clip(np.int32(pts[:, 0]), 0, grid.shape[1] - 1),
                    ]
                elif H is not None:
                    pts = cv.perspectiveTransform(pts[None], np.linalg.inv(H))[0]
                return layout(g, pts * [360 / w, 480 / h])

            for track in ("raw", "enh"):
                rec = load(d / (track + "_ocr.json"))
                boxes = rec["boxes"]
                mapped = [[map_points(p), s, c] for p, s, c in boxes]
                pred = ocr.recognized(mapped)
                metric = {
                    **row,
                    "track": track,
                    "ocr_ms": rec["ms"],
                    "ocr_error": rec["error"],
                }
                for reg in ["page", "body", "table"] + (
                    ["visible", "hidden"] if g == "J05" and regions is not None else []
                ):
                    gt, reading = [
                        ocr.subset(lines, reg, mask) for lines in (truth, pred)
                    ]
                    stats = ocr.distance(gt, reading)
                    metric[reg + "_cer"] = stats["cer"]
                    metric[reg + "_n"] = stats["N"]
                metric["numeric_exact"] = sum(
                    a == b for a, b in zip(ocr.numeric(truth), ocr.numeric(pred))
                )
                if row["success"]:
                    a = cv.imread(str(d / (track + ".png")))
                    valid = cv.imread(str(d / "valid_mask.png"), 0) > 0
                    metric.update(photo(a, valid))
                    ref = cv.imread(str(out / g / "A" / (track + ".png")))
                    yy, xx = np.nonzero(valid[::4, ::4])
                    pts = np.float32(np.column_stack((xx, yy)) * 4)
                    if grid is not None:
                        pts = grid[yy * 4, xx * 4]
                    elif H is not None:
                        pts = cv.perspectiveTransform(pts[None], np.linalg.inv(H))[0]
                    baseline = ref[
                        np.clip(np.rint(pts[:, 1]).astype(int), 0, h - 1),
                        np.clip(np.rint(pts[:, 0]).astype(int), 0, w - 1),
                    ]

                    def chroma(p):
                        return cv.cvtColor(p.reshape(-1, 1, 3), cv.COLOR_BGR2YCrCb)[
                            :, 0, 1:
                        ].astype(float)

                    metric["chroma_mae_vs_input"] = float(
                        abs(chroma(baseline) - chroma(a[4 * yy, 4 * xx])).mean()
                    )
                    metric.update(
                        geometry_scores(cv.cvtColor(a, cv.COLOR_BGR2GRAY), boxes)
                    )
                    metric["edge_boxes"] = sum(
                        int(
                            np.min(p) <= 2
                            or np.max(np.array(p)[:, 0]) >= a.shape[1] - 3
                            or np.max(np.array(p)[:, 1]) >= a.shape[0] - 3
                        )
                        for p, _, _ in boxes
                    )
                    yy, xx = np.nonzero(valid[::4, ::4])
                    page = map_points(np.column_stack((xx, yy)) * 4)
                    coverage = np.zeros((136, 96), np.uint8)
                    ij = np.floor(page / 10).astype(int)
                    i, j = ij.T
                    inside = (i >= 0) & (i < 96) & (j >= 0) & (j < 136)
                    coverage[j[inside], i[inside]] = 1
                    if g == "J05" and regions is not None:
                        take = (
                            inside
                            & mask[
                                np.clip(np.int32(page[:, 1]), 0, 1357),
                                np.clip(np.int32(page[:, 0]), 0, 959),
                            ]
                        )
                        if take.any():
                            for tag in ("unreliable_mask", "uncertain_mask"):
                                if (d / (tag + ".png")).exists():
                                    risk = cv.imread(str(d / (tag + ".png")), 0)
                                    metric["hidden_" + tag] = float(
                                        (risk[yy[take] * 4, xx[take] * 4] > 0).mean()
                                    )
                    metric["page_coverage_proxy"] = float(coverage.mean())
                    metric["print_coverage_proxy"] = float(
                        coverage[34:123, 14:82].mean()
                    )
                scores.append(metric)
        print(g, len(scores), flush=True)
    dump(out / "scores.json", scores)
    table(out / "scores.csv", scores)
