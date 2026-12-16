"""Reproduce on synthetic input only. Run in a fresh process."""

import importlib
import subprocess
import sys
from time import perf_counter
from types import ModuleType

import cv2 as cv
import numpy as np

from core.dewarp.pipeline import dewarp_document
from experiments.fusion.m5_final_evaluation.common import dump, sha

from .evidence import ROOT, A, start
from .geometry import unsafe_pixels
from .joint import recover


def snapshot_backend(root):
    base = root / "core/dewarp"
    names = (
        subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", A, "core/dewarp"]
        )
        .decode()
        .splitlines()
    )
    files = {str(p.relative_to(root).as_posix()) for p in base.rglob("*.py")}
    assert files == {n for n in names if n.endswith(".py")}
    for n in files:
        assert (root / n).read_text(encoding="utf8") == subprocess.check_output(
            ["git", "show", A + ":" + n]
        ).decode().replace("\r\n", "\n")
    package = ModuleType("core.m6_snapshot")
    package.__path__ = [str(base)]
    sys.modules[package.__name__] = package
    return importlib.import_module("core.m6_snapshot.pipeline").dewarp_document


def page():
    img = np.full((400, 600, 3), 250, np.uint8)
    rng = np.random.default_rng(6)
    for y in range(60, 343, 65):
        for x in range(60, 540, 10):
            yy = y + round(28 * np.sin(np.pi * (x - 60) / 480))
            cv.rectangle(img, (x, yy - 3), (x + 7, yy + 3), (20, 20, 20), -1)
            cv.line(
                img,
                (x + 3, yy),
                (x + 3, yy - int(rng.integers(3, 13))),
                (50, 50, 50),
                2,
            )
    other = cv.warpAffine(
        img,
        np.float32([[1, 0, 3], [0, 1, 2]]),
        (600, 400),
        borderMode=cv.BORDER_REPLICATE,
    )
    return [img, other]


def main():
    root = max((ROOT / "runs").glob("preflight-*/manifest.json")).parent / "member_a"
    backend = snapshot_backend(root)
    out = start("probe")
    inputs = page()
    rows = {}
    for name, fn, method in [
        ("local", dewarp_document, "traditional"),
        ("traditional", backend, "traditional"),
        ("model", backend, "model"),
    ]:
        t = perf_counter()
        res = recover(inputs, method=method, backend=fn, output_size=(501, 333))
        f, d, m = res.fusion, res.dewarp, res.masks
        row = rows[name] = {
            "status": res.status,
            "message": res.message,
            "ms": round(1000 * (perf_counter() - t), 2),
        }
        if f is not None:
            row.update(
                frames=f.frame_indices,
                registration=[
                    s["reason"] for s in f.diagnostics.get("registration", [])
                ],
            )
        if res.success:
            # Independent grid direction oracle; never fed to enhancement.
            model = method == "model"
            oracle = cv.remap(
                f.image,
                d.grid,
                None,
                cv.INTER_CUBIC if model else cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE if model else cv.BORDER_CONSTANT,
                borderValue=(255, 255, 255),
            )
            delta = cv.absdiff(oracle, d.image)
            dx = np.diff(d.grid, axis=1)[:-1]
            dy = np.diff(d.grid, axis=0)[:, :-1]
            jac = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
            row.update(
                max_delta=int(delta.max()),
                unsafe_pixels=int(unsafe_pixels(d.grid).sum()),
                negative_cells=int((jac < 0).sum()),
                nonpositive_cells=int((jac <= 0).sum()),
                shape=res.image.shape,
                valid=int(m.valid.sum()),
                outside=int(m.outside.sum()),
                unreliable=int(m.unreliable.sum()),
                uncertain=int(m.uncertain.sum()),
            )
            np.savez_compressed(
                out / (name + ".npz"),
                inputs=inputs,
                fused=f.image,
                grid=d.grid,
                dewarped=d.image,
                enhanced=res.image,
                **vars(m),
            )
        print(name, row, flush=True)
    dump(
        out / "results.json",
        {
            "source": A,
            "python": sys.version,
            "opencv": cv.__version__,
            "numpy": np.__version__,
            "models": {
                p.name: sha(p) for p in (root / "models/uvdoc-grid").glob("*.onnx*")
            },
            "results": rows,
        },
    )
    assert rows["local"]["status"] == "NOT_IMPLEMENTED"
    assert rows["traditional"]["max_delta"] == 0
    assert (
        rows["model"].get("max_delta") == 0
        or rows["model"]["status"] == "DEPENDENCY_MISSING"
    )


if __name__ == "__main__":
    main()
