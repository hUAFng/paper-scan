"""Stress public reference selection separately from fixed-geometry sweeps."""

import cv2 as cv
import numpy as np

from core import fusion
from core.fusion.preprocessing import prepare
from experiments.fusion.m2_baseline.run import panel
from experiments.fusion.m4_optimization.common import dump, gray, inputs

from .baseline import folder, freeze
from .corpus import DEV, cases


def boundary(out):
    # Negative control: exactly the same rendering can be printed intentionally.
    report = {}
    for name, _, a, _, patch, _ in cases(DEV[0]):
        if name not in ("border", "gray"):
            continue
        g = gray(a[0])
        flat = (cv.dilate(g, None) - cv.erode(g, None) < 3) & (g > 55) & (g < 175)
        n, labels, stats, _ = cv.connectedComponentsWithStats(flat.astype("uint8"))
        hint = np.zeros_like(flat)
        for k in range(1, n):
            if stats[k, cv.CC_STAT_AREA] < 0.04 * g.size:
                continue
            component = labels == k
            ring = (
                cv.dilate(component.astype("uint8"), np.ones((7, 7), np.uint8)) > 0
            ) & ~component
            if ring.any() and (g[ring] < 55).mean() > 0.25:
                hint |= component
        report[name] = {
            "occlusion_tp": int((hint & patch).sum()),
            "identical_print_fp": int(hint.sum()),
        }
        panel(
            out / (name + ".png"),
            [("observation", a[0]), ("boundary hint", hint.astype("uint8") * 255)],
            400,
            230,
            2,
        )
    dump(out / "boundary.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    dest = folder("anchors")
    old = freeze(dest)
    boundary(dest)
    for j in range(1, 6):
        rows = []
        tiles = []
        for idx in (0, 2, 4):
            a, m, _ = prepare(inputs(j), reference_index=idx)
            for key, api in [("M4", old), ("M41", fusion)]:
                z = api.fuse_documents(a, reference_index=idx, valid_masks=m)
                rows.append(
                    {
                        "model": key,
                        "index": idx,
                        "ok": z.success,
                        "reason": z.message,
                        "ids": z.frame_indices,
                        "ms": z.elapsed_ms,
                        "risk": z.unreliable_mask.mean() if z else None,
                    }
                )
                tiles.append((f"{key} ref={idx} {z.message}", z.image))
                del z
        dump(dest / f"{j}.json", rows)
        panel(dest / f"{j}.png", tiles, 420, 460, 2)
        print(j, [(r["ok"], r["ids"]) for r in rows], flush=True)
