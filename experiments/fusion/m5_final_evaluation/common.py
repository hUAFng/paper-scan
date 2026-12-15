"""Local-only M5 run directories and immutable manifests."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).parent
DATA = Path("data/fusion_holdout")
GROUPS = ["T01", "T02", "T03", "T04", "T05"]
METHODS = "ABCDEFG"
SHA = "54d2aa30bfcccdb7119077fcbb7934e9a4f3cf36"


def new(name):
    p = ROOT / "runs" / datetime.now().strftime(name + "-%Y%m%d-%H%M%S-%f")
    p.mkdir(parents=True)
    print(p, flush=True)
    return p


def latest(name):
    return max((ROOT / "runs").glob(name + "-*"))


def dump(p, obj):
    p.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        ),
        encoding="utf8",
    )


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def history():
    return {
        str(f): sha(f)
        for d in [
            ROOT.parent / n
            for n in [
                "m2_baseline",
                "adaptive_weights",
                "m4_optimization",
                "m41_advanced",
            ]
        ]
        + [Path("data/fusion"), Path("experiments/baseline")]
        for f in d.rglob("*")
        if f.is_file() and "__pycache__" not in f.parts
    }


def paths(group):
    return [DATA / group / f"{i:02}.jpg" for i in range(1, 6)]


def recommendation(a, m):
    scores = []
    for x, b in zip(a, m):
        g = cv.cvtColor(x, cv.COLOR_BGR2GRAY)
        pts = cv.goodFeaturesToTrack(g, 600, 0.01, 10, mask=b.astype("uint8"))
        cover = (
            0
            if pts is None or len(pts) < 3
            else cv.contourArea(cv.convexHull(pts)) / b.size
        )
        scores.append(
            float(
                np.log1p(cv.Laplacian(g, cv.CV_32F)[b].var())
                + 0.5 * cover
                - 3 * (g[b] >= 245).mean()
                + b.mean()
            )
        )
    return scores


if __name__ == "__main__":
    from core.fusion.preprocessing import prepare

    p = new("history")
    for d in sorted(Path("data/fusion").glob("F00?_*")):
        a, m, _ = prepare([d / f"{i:02}.jpg" for i in range(1, 6)])
        print(d.name, recommendation(a, m), flush=True)
    h = history()
    old = load(
        next((ROOT.parent / "m41_advanced/runs").glob("baseline-*/manifest.json"))
    )
    print(
        len(h),
        sum(h.get(str(Path(k).absolute()), h.get(k)) == v for k, v in old.items()),
        len(old),
        flush=True,
    )
    dump(p / "history.json", h)
