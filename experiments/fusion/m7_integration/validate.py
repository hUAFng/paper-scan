"""Compare historical, main and joint snapshots without editable installs."""

import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from core.dewarp import uvdoc
from core.joint.geometry import unsafe_pixels
from experiments.fusion.m5_final_evaluation.common import dump

from .audit import new


def git(*args):
    return subprocess.check_output(["git", *args])


def export(out, sha, *names):
    with ZipFile(BytesIO(git("archive", "--format=zip", sha, *names))) as z:
        z.extractall(out)


def geometry():
    rows = []
    for w, h, ow, oh in [
        (501, 333, 501, 333),
        (600, 400, 501, 333),
        (301, 503, 200, 380),
        (800, 1200, 2, 2),
    ]:
        low = uvdoc._identity_grid()
        for shrink in (1, 1.12):
            for old in (True, False):
                grid = (
                    (cv.resize(low, (ow, oh)).astype(float) * shrink + 1)
                    * [(w - 1) / 2, (h - 1) / 2]
                    if old
                    else uvdoc._build_output_grid(low, w, h, ow, oh, shrink)
                )
                ideal = (
                    np.stack(
                        np.meshgrid(np.linspace(-1, 1, ow), np.linspace(-1, 1, oh)),
                        axis=-1,
                    )
                    * shrink
                    + 1
                ) * [(w - 1) / 2, (h - 1) / 2]
                dx = np.diff(grid, axis=1)[:-1]
                dy = np.diff(grid, axis=0)[:, :-1]
                j = dx[..., 0] * dy[..., 1] - dy[..., 0] * dx[..., 1]
                row = {
                    "size": [w, h, ow, oh],
                    "old": old,
                    "shrink": shrink,
                    "max_error": float(abs(grid - ideal).max()),
                    "endpoints": grid[[0, 0, -1, -1], [0, -1, 0, -1]],
                    "finite": bool(np.isfinite(grid).all()),
                    "zero": int((j == 0).sum()),
                    "negative": int((j < 0).sum()),
                    "unsafe": int(unsafe_pixels(grid).sum()),
                    "monotone": bool(
                        (np.diff(grid[..., 0], axis=1) > 0).all()
                        and (np.diff(grid[..., 1], axis=0) > 0).all()
                    ),
                }
                if not old:
                    assert (
                        row["monotone"]
                        and row["finite"]
                        and not row["unsafe"]
                        and row["max_error"] < 0.001
                    )
                rows.append(row)
    for size in [(1, 2), (2, 1), (0, 3), (-1, 5), (True, 5)]:
        try:
            uvdoc.model_dewarp(np.zeros((32, 32, 3), np.uint8), output_size=size)
        except ValueError:
            continue
        raise AssertionError(size)
    return rows


def main():
    out = new("validation")
    rows = geometry()
    dump(out / "grid.json", rows)
    print(rows[0], rows[1], flush=True)

    def run(cwd, label, args):
        code = (
            "import sys,runpy;sys.path.append(sys.argv.pop(1));sys.path.insert(0,'.');"
        )
        p = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                code + args,
                str(Path(sys.prefix) / "Lib/site-packages"),
            ],
            cwd=cwd,
            capture_output=True,
            encoding="utf8",
            check=False,
        )
        (out / (label + ".log")).write_text(
            p.stdout + p.stderr + "\nexit=" + str(p.returncode), encoding="utf8"
        )
        return p

    compare = {}
    for ref in ("2d6aaff", "111a2cf", "joint"):
        cwd = out / ref
        if ref == "joint":
            cwd = Path.cwd()
        else:
            export(
                cwd,
                ref,
                "core",
                "app",
                "evaluation",
                "data/raw",
                "tests",
                "experiments",
                "pyproject.toml",
            )
        results = []
        for pic in sorted(Path("data/raw").glob("*.jpg")):
            p = run(
                cwd,
                ref + pic.stem,
                "sys.argv=['app.cli','data/raw/"
                + pic.name
                + "','--no-gui'];runpy.run_module('app.cli',run_name='__main__')",
            )
            assert p.returncode == int(pic.stem == "1_grid"), p.stderr
            results.append(
                [pic.name, p.returncode, p.stdout.splitlines()[0].split(pic.name)[-1]]
            )
        compare[ref] = results
        print(ref, results, flush=True)
    dump(out / "comparison.json", compare)
    assert compare["111a2cf"] == compare["joint"]
    b = out / "historical"
    export(b, "d4c8117", "core", "experiments/fusion")
    # The historical probe checks the B-only placeholder in its own snapshot.
    # Inject only the version and snapshot location, leaving probe.py unchanged.
    sub = b / "experiments/fusion/m6_joint_preparation/runs/preflight-m7"
    sub.mkdir(parents=True)
    dump(sub / "manifest.json", {"source": "111a2cf"})
    a = sub / "member_a"
    export(a, "111a2cf", "core/dewarp")
    shutil.copytree("models/uvdoc-grid", a / "models/uvdoc-grid")
    p = run(
        b,
        "m6",
        "from experiments.fusion.m6_joint_preparation import probe as p;import os;os.chdir(next(x for x in p.ROOT.parents if (x/'.git').exists()));p.A='111a2cfa4ad3c407ad2bf229c4b9a2b0ccaf39dd';p.main()",
    )
    print(p.stdout, p.stderr, flush=True)
    assert p.returncode == 0
    probe = next(sub.parent.glob("probe-*/results.json"))
    shutil.copyfile(probe, out / "probe.json")


if __name__ == "__main__":
    main()
