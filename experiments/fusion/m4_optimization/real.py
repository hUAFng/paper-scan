"""M4 vs immutable M2/M3 results, and predeclared prefix subsets for E05."""

import json

import cv2 as cv
import numpy as np

from core import fusion
from core.scan import enhance_color
from experiments.fusion.m2_baseline.run import ROI, crop, panel, save

from .common import M3, aligned, assess, dump, folder, group, profile


def main():
    root = folder("real")
    for j in (1, 4, 5, 3, 2):
        name = group(j)
        dest = root / name
        dest.mkdir()
        old = M3 / name
        log = json.loads((old / "metrics.json").read_text())
        images = {
            k: cv.imread(str(old / (k + ".png")))
            for k in ("single", "average", "median", "weighted")
        }
        data = {}
        tiles = []
        for n in [5, 2, 3] if j in (4, 5) else [5]:
            z, ms = profile(fusion, j, n)
            assert z.success
            if n == 5:
                assert z.frame_indices == log["indices"]
                a, m, ids = aligned(j)
                assert all(
                    np.array_equal(x, y)
                    for x, y in zip(a, z.aligned_images, strict=True)
                )
                assert all(
                    np.array_equal(x, w > 0)
                    for x, w in zip(m, z.weight_maps, strict=True)
                )
                images["M4"] = z.image
                for i, w, q in zip(ids, z.weight_maps, z.diagnostics["quality"]):
                    for k, x in [("final", w), ("structure", q["structure"])]:
                        save(
                            dest / f"{i + 1}_{k}.png",
                            np.rint(x * 65535).astype("uint16"),
                        )
                save(dest / "risk.png", z.unreliable_mask.astype("uint8") * 255)
            save(dest / f"prefix_{n}.png", z.image)
            tiles.append((str(n) + " frames", crop(z.image, ROI[j])))
            data[n] = dict(
                stages=ms,
                ids=z.frame_indices,
                unreliable=z.unreliable_mask.mean(),
                **assess(z.image, j, images["single"]),
            )
            print(j, n, data[n], flush=True)
            del z
        data["methods"] = {k: assess(x, j, images["single"]) for k, x in images.items()}
        dump(dest / "results.json", data)
        save(dest / "enhanced.png", enhance_color(images["M4"]))
        panel(
            dest / "methods.png",
            [(k, crop(x, ROI[j])) for k, x in images.items()],
            560,
            235,
            2,
        )
        panel(
            dest / "comparison.jpg",
            [("M3", images["weighted"]), ("M4", images["M4"])],
            650,
            750,
            2,
        )
        if len(tiles) > 1:
            panel(dest / "E05.png", sorted(tiles, key=lambda t: t[0]), 680, 260, 1)


if __name__ == "__main__":
    main()
