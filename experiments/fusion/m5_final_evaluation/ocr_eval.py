"""Evaluate fixed, manually checked print layout. Never fit regions to OCR scores."""

import csv
import unicodedata
from collections import Counter

import cv2 as cv
import numpy as np

from experiments.fusion.m2_baseline.run import save

from .common import GROUPS, METHODS, dump, latest, load, new

# source block, row centre, start/end of typeset material; table rows handled below
LINES = [
    (1, 344, 373, 589),
    (3, 400, 180, 428),
    (4, 429, 189, 517),
    (5, 458, 189, 517),
    (6, 487, 189, 659),
    (7, 516, 189, 816),
    (7, 545, 147, 315),
    (8, 573, 180, 393),
    (9, 613, 142, 818),
    (9, 657, 142, 818),
    (11, 722, 170, 397),
    (12, 751, 189, 720),
    (13, 780, 189, 816),
    (13, 808, 147, 213),
    (14, 838, 180, 461),
    (15, 876, 157, 805),
    (15, 922, 157, 805),
    (16, 958, 189, 635),
    (17, 987, 189, 816),
    (17, 1016, 147, 213),
    (18, 1045, 180, 493),
    (19, 1084, 157, 805),
    (19, 1129, 157, 805),
    (20, 1165, 189, 635),
    (21, 1194, 189, 816),
    (21, 1225, 147, 213),
]
# Approximate physical quadrilaterals from the five rectified input photographs.
QUADS = [
    [[205, 710], [604, 486], [821, 895], [422, 1111]],
    [[205, 710], [605, 486], [822, 895], [422, 1111]],
    [[205, 710], [609, 485], [826, 895], [422, 1111]],
    [[205, 710], [609, 484], [824, 895], [422, 1110]],
    [[205, 710], [605, 488], [830, 899], [422, 1113]],
]


def occlusion():
    parts = [
        cv.fillConvexPoly(np.zeros((1358, 960), np.uint8), np.int32(q), 1) > 0
        for q in QUADS
    ]
    return np.logical_and.reduce(parts)


def norm(s):
    return "".join(unicodedata.normalize("NFC", s or "").split())


def distance(s, t):
    """Unit cost Wagner–Fischer traceback; prefer diagonals for ties."""
    s, t = norm(s), norm(t)
    n, m = len(s), len(t)
    if not n or not m:
        return {
            "N": n,
            "S": 0,
            "D": n,
            "I": m,
            "errors": n + m,
            "cer": 1.0 if n else None,
        }
    grid = [list(range(m + 1))]
    for i, x in enumerate(s, 1):
        last = grid[-1]
        row = [i]
        for j, y in enumerate(t, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (x != y)))
        grid.append(row)
    i, j = n, m
    sub = delete = insert = 0
    while i or j:
        if i and j and grid[i][j] == grid[i - 1][j - 1] + (s[i - 1] != t[j - 1]):
            sub += int(s[i - 1] != t[j - 1])
            i -= 1
            j -= 1
        elif i and grid[i][j] == grid[i - 1][j] + 1:
            delete += 1
            i -= 1
        else:
            insert += 1
            j -= 1
    return {
        "N": n,
        "S": sub,
        "D": delete,
        "I": insert,
        "errors": grid[n][m],
        "cer": grid[n][m] / n,
    }


def pool(rows):
    c = Counter()
    for row in rows:
        c.update({k: row[k] for k in ("N", "S", "D", "I", "errors")})
    return {**c, "cer": c["errors"] / c["N"] if c["N"] else None}


def points(text, start, end, y):
    widths = np.array(
        [1 if unicodedata.east_asian_width(x) in "WFA" else 0.55 for x in text]
    )
    if not text:
        return []
    centers = start + (end - start) * (widths.cumsum() - 0.5 * widths) / widths.sum()
    return [(x, float(u), int(y)) for x, u in zip(text, centers)]


def rows(blocks):
    result = []
    counts = Counter()
    for idx, y, x0, x1 in LINES:
        b = blocks[idx]
        r = counts[idx]
        counts[idx] += 1
        if "cells" in b:
            cells = b["cells"][r]
            edges = [x0, *np.linspace(260, x1, len(cells))]
            row = []
            for text, u, v in zip(cells, edges, edges[1:]):
                row.extend(points(norm(text), u + 5, v - 5, y))
        else:
            text = ("6." if idx == 3 else "") + norm(b["text"])
            if idx in (7, 13, 17, 21):
                tail = 12 if idx == 7 else 6
                text = text[-tail:] if r else text[:-tail]
            row = points(text, x0, x1, y)
        result.append(row)
    return result


def recognized(boxes):
    grouped = [[] for _ in LINES]
    for poly, text, _ in boxes:
        xy = np.asarray(poly)
        x, y = xy.mean(0)
        if 334 < x < 625 and 100 < y < 319:
            continue
        i = min(range(len(LINES)), key=lambda k: abs(LINES[k][1] - y))
        grouped[i].append(
            (float(x), points(norm(text), xy[:, 0].min(), xy[:, 0].max(), y))
        )
    return [[pt for _, seq in sorted(row) for pt in seq] for row in grouped]


def subset(lines, region, mask):
    tokens = []
    for (idx, y, _, _), row in zip(LINES, lines):
        for c, x, yy in row:
            oc = bool(mask[min(1357, max(0, yy)), min(959, max(0, int(x)))])
            keep = {
                "page": True,
                "caption": idx == 1,
                "titles": idx in (3, 11),
                "body": idx in (4, 5, 6, 7, 12, 13, 16, 17, 20, 21),
                "table_titles": idx in (8, 14, 18),
                "table": idx in (9, 15, 19),
                "numbers": y == 613 and x >= 260,
                "shadow": x < 435 and 390 <= y <= 1050,
                "glare": (y == 613 and 360 < x < 490) or (y == 573 and x < 230),
                "mixed_glare": (y == 613 and 300 < x < 435)
                or (y == 487 and 380 < x < 510),
                "hidden": oc,
                "visible": not oc,
            }[region]
            if keep:
                tokens.append(c)
    return "".join(tokens)


def numeric(lines):
    return [
        "".join(c for c, x, _ in lines[8] if u <= x < v)
        for u, v in zip(np.linspace(260, 818, 14)[:-1], np.linspace(260, 818, 14)[1:])
    ]


def document(group):
    return "DOC_TEST_01" if group in ("T01", "T02", "T05") else "DOC_TEST_02"


def main():
    dest = new("cer")
    occ = occlusion()
    data = []
    for g in GROUPS:
        d = dest / g
        d.mkdir()
        blocks = load(latest("truth") / g / "truth_regions.json")["blocks"]
        truth = rows(blocks)
        gt = subset(truth, "page", occ)
        assert gt == "".join(
            ("6." if b["index"] == 3 else "") + norm(b["text"]) for b in blocks
        )
        dump(
            d / "truth_regions.json",
            {
                "rows": LINES,
                "glyph_centres": truth,
                "covered": QUADS if g == "T05" else [],
            },
        )
        (d / "truth_review.md").write_text(
            "用户已逐字确认正文、图注和表格。补 6.，保留 8.，排除电路图内标识。局部遮挡边界采用估算字符中心，需另行核对。",
            encoding="utf8",
        )
        (d / "truth_extracted.txt").write_text(gt, encoding="utf8")
        if g == "T05":
            ref = cv.imread(str(latest("geometry") / g / "reference.png"))
            ref[occ] = (ref[occ] * 0.6 + [0, 0, 93]).astype("uint8")
            save(d / "occlusion.png", ref)
            (d / "hidden_review.txt").write_text(
                "\n".join(
                    subset([[]] * i + [row], "hidden", occ)
                    for i, row in enumerate(truth)
                ),
                encoding="utf8",
            )
        for suffix in ("", "_enh"):
            for k in METHODS + "R":
                key = k + suffix
                raw = load(latest("ocr") / g / (key + ".json"))
                pred = recognized(raw["boxes"])
                review = {}
                for region in (
                    [
                        "page",
                        "titles",
                        "body",
                        "table",
                        "table_titles",
                        "numbers",
                        "caption",
                    ]
                    + (["shadow"] if g in ("T02", "T04") else [])
                    + (
                        ["glare"]
                        if g == "T03"
                        else ["mixed_glare"]
                        if g == "T04"
                        else []
                    )
                    + (["hidden", "visible"] if g == "T05" else [])
                ):
                    s, t = (subset(x, region, occ) for x in (truth, pred))
                    stats = distance(s, t)
                    if region == "numbers":
                        stats.update(
                            matches=sum(
                                x == y for x, y in zip(numeric(truth), numeric(pred))
                            ),
                            cells=13,
                        )
                    review[region] = {"truth": s, "recognized": t, **stats}
                    data.append(
                        {
                            "group": g,
                            "document": document(g),
                            "method": k,
                            "track": "enh" if suffix else "raw",
                            "region": region,
                            "failure": raw["error"],
                            **stats,
                        }
                    )
                dump(d / (key + ".json"), review)
    dump(dest / "scores.json", data)
    with (dest / "scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in data for k in r))
        )
        w.writeheader()
        w.writerows(data)
    summary = {}
    for track in ("raw", "enh"):
        for unit in ["all", "DOC_TEST_01", "DOC_TEST_02", *GROUPS]:
            for k in METHODS + "R":
                subset_rows = [
                    r
                    for r in data
                    if r["track"] == track
                    and r["method"] == k
                    and unit in ("all", r["group"], r["document"])
                ]
                for region in {r["region"] for r in subset_rows}:
                    summary[f"{track}/{unit}/{k}/{region}"] = pool(
                        r for r in subset_rows if r["region"] == region
                    )
    dump(dest / "summary.json", summary)
    print(
        [
            [round(summary[f"raw/{g}/{k}/page"]["cer"] * 100, 2) for k in METHODS + "R"]
            for g in [*GROUPS, "all"]
        ]
    )


if __name__ == "__main__":
    main()
