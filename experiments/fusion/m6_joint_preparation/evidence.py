"""Independent source snapshots and content manifests, without checkout."""

import subprocess
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from experiments.fusion.m5_final_evaluation.common import ROOT as M5
from experiments.fusion.m5_final_evaluation.common import (
    dump,
    history,
    latest,
    load,
    sha,
)

ROOT = Path(__file__).parent
A = "c4ffcf92dcf7a1c8004565ea97035323961e6608"
B = "b92c23651cabae838cacca751d4684ef285ea581"


def start(label):
    out = ROOT / "runs" / datetime.now().strftime(label + "-%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    return out


def inventory():
    old = history()
    assert old == load(latest("history") / "history.json")
    holds = load(latest("audit") / "sha256.json")
    assert all(sha(Path(f)) == digest for f, digest in holds.items())
    more = {
        str(p.relative_to(Path.cwd()) if p.is_absolute() else p): sha(p)
        for base in (M5, Path("data/fusion_holdout"), Path("data/raw"))
        for p in base.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    return {**old, **more}


def snapshot(out):
    raw = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=zip",
            A,
            "core",
            "tests",
            "evaluation",
            "app",
            "data/raw",
            "pyproject.toml",
            "models/README.md",
            "experiments/dewarp",
        ]
    )
    with ZipFile(BytesIO(raw)) as archive:
        archive.extractall(out)
    for name in ["core/contracts.py", "pyproject.toml"]:
        assert (out / name).read_text(encoding="utf8") == subprocess.check_output(
            ["git", "show", B + ":" + name]
        ).decode().replace("\r\n", "\n")


if __name__ == "__main__":
    out = start("preflight")
    snapshot(out / "member_a")
    files = inventory()
    dump(out / "manifest.json", files)
    print(len(files), flush=True)
