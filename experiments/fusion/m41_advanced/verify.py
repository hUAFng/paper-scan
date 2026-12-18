"""Final frozen evaluation with complete cases, including irrecoverable patches."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from core import fusion
from core.fusion.blending import blend
from core.fusion.weights import adaptive
from core.scan import enhance_color
from experiments.fusion.m2_baseline.run import ROI, crop, panel, save
from experiments.fusion.m4_optimization.common import (
    M2,
    aligned,
    assess,
    dump,
    group,
    profile,
)
from experiments.fusion.m4_optimization.synthetic import trials

from .baseline import ROOT, folder, freeze, manifest, original
from .corpus import TEST, cases
from .evaluate import aggregate, measure
from .screen import auxiliary


def compare(root, streams):
    root.mkdir()
    rows = {}
    references = {}
    for seed, items in streams:
        for name, truth, a, m, lost, *rest in items:
            chars = rest[0] if rest else truth[:, :, 0] < 100
            key = f"{seed}_{name}"
            rows[key] = {}
            shots = [("truth", truth), ("source 0", a[0])]
            for method, fn in (("M4", original), ("M41", adaptive)):
                t = perf_counter()
                y, v, w, bad, d = fn(a, m)
                ms = (perf_counter() - t) * 1000
                assert np.allclose(sum(w), v) and np.all(bad[~v])
                rows[key][method] = dict(
                    ms=ms, **measure(truth, y, m, bad, lost, chars)
                )
                shots.extend(
                    [
                        (method, y),
                        (
                            method + " FP/TP/FN",
                            np.stack(
                                (bad & ~lost, bad & lost, lost & ~bad), axis=2
                            ).astype("uint8")
                            * 255,
                        ),
                    ]
                )
                if method == "M41":
                    save(
                        root / (key + "_uncertain.png"),
                        d["uncertain_mask"].astype("uint8") * 255,
                    )
                if name in ("dx1.5", "refblur", "refglare", "motion", "mix", "shadow"):
                    references.setdefault(key, {})[method] = [
                        cv.absdiff(fn(a, m, i)[0], truth)[chars].mean()
                        for i in range(len(a))
                    ]
            panel(root / (key + ".png"), shots, 350, 215, 3)
    dump(root / "data.json", rows)
    dump(root / "summary.json", aggregate(rows))
    dump(root / "refs.json", references)


def real(out):
    baseline = max((ROOT / "runs").glob("baseline-*"))
    for j in range(1, 6):
        p = out / group(j)
        p.mkdir()
        z, ms = profile(fusion, j)
        a, m, ids = aligned(j)
        assert z.success and ids == z.frame_indices
        assert all(
            np.array_equal(x, y) for x, y in zip(z.aligned_images, a, strict=True)
        )
        old = (
            ROOT.parent / "m4_optimization/runs/real-20261215-111352-989824" / group(j)
        )
        before = cv.imread(str(old / "prefix_5.png"))
        for method in ("average", "median"):
            result = blend(a, m, method)[0]
            assert np.array_equal(
                result, cv.imread(str(M2 / group(j) / (method + ".png")))
            )
        save(p / "M41.png", z.image)
        save(p / "enhanced.png", enhance_color(z.image))
        for k, x in [
            ("risk", z.unreliable_mask),
            ("uncertain", z.diagnostics["uncertain_mask"]),
            ("contributors", z.diagnostics["trusted_count"] / len(ids)),
        ]:
            save(p / (k + ".png"), (x * 255).astype("uint8"))
        panel(
            p / "comparison.png",
            [
                (key, crop(x, ROI[j]))
                for key, x in [
                    ("M4", before),
                    ("M4.1", z.image),
                    (
                        "absdiff x 8",
                        cv.convertScaleAbs(cv.absdiff(before, z.image), alpha=8),
                    ),
                ]
            ],
            570,
            225,
            1,
        )
        log = {
            "ms": ms,
            "ids": ids,
            "risk": z.unreliable_mask.mean(),
            "uncertainty": z.diagnostics["uncertain_mask"].mean(),
            "methods": ["average MATCH", "median MATCH"],
            "delta": cv.absdiff(before, z.image).mean(),
            **assess(z.image, j, a[0]),
            **auxiliary(z.image, a[0], m[0]),
        }
        dump(p / "metrics.json", log)
        print(
            j, log["edge_f1"], log["spread"], log["contrast"], log["bright"], flush=True
        )
        del z
    assert manifest() == json.loads((baseline / "manifest.json").read_text())
    print("integrity OK", flush=True)


if __name__ == "__main__":
    root = folder("final")
    dump(
        root / "freeze.json",
        {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*Path("core/fusion").glob("*.py"), ROOT / "corpus.py"]
        },
    )
    freeze(root)
    real(root)
    compare(root / "historical", [(s, trials(s)) for s in (8671, 9241)])
    compare(root / "prior", [(s, trials(s)) for s in (101, 709, 3127)])
    compare(root / "held", [(s, cases(s)) for s in TEST])
