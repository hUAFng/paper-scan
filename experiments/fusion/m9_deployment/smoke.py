"""Check all 17 applicable option combinations against a running synthetic Studio."""

import sys
from itertools import product
from pathlib import Path

from gradio_client import Client
from PIL import Image

from experiments.fusion.m9_deployment.studio import DEWARP, FUSION, MODES, ORDER

if __name__ == "__main__":
    client = Client(sys.argv[1], verbose=False)
    failures = []
    for args in product(MODES, FUSION, DEWARP, ORDER):
        mode, f, d, o = args
        if mode == "多帧融合" and (d != "传统" or o != next(iter(ORDER))):
            continue
        if mode == "曲面展平" and (f != "平均" or o != next(iter(ORDER))):
            continue
        status, *images = client.predict(*args, api_name="/demo")
        print(args, status, flush=True)
        if not all(images):
            failures.append(args)
            continue
        for path in images:
            with Image.open(Path(path)) as im:
                im.verify()
    if failures:
        raise RuntimeError(failures)
