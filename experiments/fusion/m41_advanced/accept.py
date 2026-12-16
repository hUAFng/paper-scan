"""Capture regression logs and compare CLI fingerprints to the saved M4 run."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from core.fusion.weights import adaptive
from experiments.fusion.adaptive_weights.run import synthetic
from experiments.fusion.m4_optimization.common import dump
from experiments.fusion.m4_optimization.synthetic import confusion

from .baseline import ROOT, folder, manifest, original


def run(out, label, command, code=0):
    result = subprocess.run(
        [sys.executable, "-m", *command],
        check=False,
        capture_output=True,
        encoding="utf8",
    )
    text = result.stdout + result.stderr
    (out / (label + ".log")).write_text(
        " ".join(command) + "\n" + text + "\nexit=" + str(result.returncode),
        encoding="utf8",
    )
    print(label, result.returncode, result.stdout.strip().splitlines()[-1:], flush=True)
    assert result.returncode == code
    return text


if __name__ == "__main__":
    out = folder("accept")
    run(out, "pytest", ["pytest"])
    run(
        out,
        "ruff",
        [
            "ruff",
            "check",
            "core/fusion",
            "tests/test_fusion_m41.py",
            str(ROOT),
            "--exclude",
            "runs",
        ],
    )
    run(out, "self", ["core.quad", "--self-check"])
    past = next(
        (ROOT.parent / "m4_optimization/runs").glob("accept-*/regression.log")
    ).read_text(encoding="utf-8-sig")
    paths = sorted(Path("data/raw").glob("*.jpg"))
    assert len(paths) == 6
    for p in paths:
        text = run(
            out,
            p.stem,
            ["app.cli", str(p.resolve()), "--no-gui"],
            int(p.name == "1_grid.jpg"),
        )
        first = text.splitlines()[0]
        assert first in past and ("md5=" in first or "reason=detect" in first)
    d = out / "rectangle"
    synthetic(d)
    a = [cv.imread(str(d / f"input_{i}.png")) for i in range(3)]
    truth = cv.imread(str(d / "lost.png"), 0) > 0
    metric = {
        k: confusion(fn(a, [np.ones_like(truth)] * 3)[3], truth)
        for k, fn in (("M4", original), ("M41", adaptive))
    }
    dump(out / "rectangle.json", metric)
    print(metric, flush=True)
    frozen = json.loads(
        (max((ROOT / "runs").glob("final-*")) / "freeze.json").read_text()
    )
    assert all(
        hashlib.sha256(Path(k).read_bytes()).hexdigest() == v for k, v in frozen.items()
    )
    assert manifest() == json.loads(
        (max((ROOT / "runs").glob("baseline-*")) / "manifest.json").read_text()
    )
    print("freeze and integrity OK")
