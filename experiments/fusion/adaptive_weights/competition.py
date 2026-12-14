"""Compare quality exponents on frozen M2 aligned inputs, without reference photos."""

from datetime import datetime
from time import perf_counter

import cv2 as cv

from core.fusion.quality import evaluate
from core.fusion.weights import FACTORS, combine

from .run import ROI, ROOT, crop, dump, metrics, panel


def run():
    dest = ROOT / "runs" / datetime.now().strftime("competition-%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print(dest, flush=True)
    for j in (4, 5):
        folder = next((ROOT.parent / "m2_baseline" / "runs").glob(f"F00{j}_*"))
        images = [cv.imread(str(folder / f"aligned_{i}.png")) for i in range(1, 6)]
        masks = [cv.imread(str(folder / f"mask_{i}.png"), 0) > 0 for i in range(1, 6)]
        maps = evaluate(images, masks)
        edges = (
            cv.Canny(cv.cvtColor(crop(images[0], ROI[j]), cv.COLOR_BGR2GRAY), 50, 130)
            > 0
        )
        tiles = []
        summary = {}
        for p in (0, 0.5, 1, 2):
            t = perf_counter()
            factors = [{k: d[k] ** p for k in FACTORS} for d in maps]
            image, _, _ = combine(images, masks, factors)
            ms = 1000 * (perf_counter() - t)
            row = metrics(image, ROI[j], edges)
            row["ms"] = ms
            summary[str(p)] = row
            tiles.append((f"Exponent {p}", crop(image, ROI[j])))
            print(j, p, row, flush=True)
        panel(dest / (folder.name + ".png"), tiles, 660, 280, 2)
        dump(dest / (folder.name + ".json"), summary)


if __name__ == "__main__":
    run()
