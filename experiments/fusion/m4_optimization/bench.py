"""Untraced alternating benchmark; exclude disk and input preparation."""

from time import perf_counter

import cv2 as cv
import numpy as np

from core import fusion
from core.fusion.preprocessing import prepare

from .common import M3, dump, folder, frozen, group, inputs


def main():
    dest = folder("bench")
    old = frozen(dest)
    data = {}
    for j in (4, 5):
        frames, masks, _ = prepare(inputs(j))
        times = {"M3": [], "M4": []}
        for name in ("M3", "M4", "M4", "M3"):
            api = old if name == "M3" else fusion
            t = perf_counter()
            z = api.fuse_documents(frames, valid_masks=masks)
            times[name].append(1000 * (perf_counter() - t))
            assert z.frame_indices == list(range(5))
            if name == "M3":
                assert np.array_equal(
                    z.image, cv.imread(str(M3 / group(j) / "weighted.png"))
                )
            del z
        data[j] = times
        print(j, times, flush=True)
        dump(dest / "benchmark.json", data)


if __name__ == "__main__":
    main()
