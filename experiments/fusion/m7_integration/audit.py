from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from core.fusion.preprocessing import prepare
from experiments.fusion.m5_final_evaluation.common import dump, sha

root = Path(__file__).parent


def new(tag):
    out = root / "runs" / datetime.now().strftime(tag + "-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    return out


def files(g):
    paths = sorted(
        Path("data/joint", g, "inputs").glob("*.jpg"), key=lambda p: int(p.stem)
    )
    if [int(p.stem) for p in paths] != [1, 2, 3, 4, 5]:
        raise ValueError(g + " needs exactly five numbered JPEG inputs")
    return paths


groups = [f"J0{i}" for i in range(1, 6)]


def audit(out):
    rows = []
    sheet = []
    for g in groups:
        folder = Path("data/joint", g)
        truth = folder / "truth"
        photos = files(g) + [truth / "curved.jpg", truth / "flat.jpg"]
        row = []
        for p in photos:
            a = prepare([p], long_side=600)[0][0]
            h, w = a.shape[:2]
            k = min(176 / w, 238 / h)
            b = np.zeros((260, 180, 3), np.uint8)
            c = cv.resize(a, None, fx=k, fy=k, interpolation=cv.INTER_AREA)
            b[: len(c), : c.shape[1]] = c
            cv.putText(b, g + " " + p.stem, (3, 254), 0, 0.5, (255, 255, 255))
            row.append(b)
            rows.append(
                [
                    str(p),
                    sha(p),
                    cv.imread(str(p)).shape,
                    float(a.mean()),
                    float((a >= 254).mean()),
                ]
            )
        sheet.append(np.hstack(row))
        doc = truth / "truth.docx"
        rows.append([str(doc), sha(doc)])
        meta = folder / "metadata.json"
        if not meta.exists():
            dump(
                meta,
                {
                    "id": g,
                    "inputs": [p.name for p in photos[:5]],
                    "anchor": 0,
                    "device": None,
                    "lighting": None,
                    "exposure": None,
                    "curvature": None,
                    "occlusion": None,
                    "note": "template, capture settings unverified",
                },
            )
    cv.imwrite(str(out / "sheet.jpg"), np.vstack(sheet))
    dump(out / "audit.json", rows)
    print(len(rows), len({r[1] for r in rows}))


if __name__ == "__main__":
    audit(new("audit"))
