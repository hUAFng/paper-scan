"""Local acceptance with the M4 scan baseline and M6 preflight manifest."""

import subprocess
import sys
from pathlib import Path

from experiments.fusion.m5_final_evaluation.common import dump, load

from .evidence import ROOT, inventory, start


def main():
    out = start("accept")

    def call(label, args, code=0):
        p = subprocess.run(
            [sys.executable, "-m", *args],
            capture_output=True,
            encoding="utf8",
            check=False,
        )
        (out / (label + ".log")).write_text(
            p.stdout + p.stderr + "\nexit=" + str(p.returncode), encoding="utf8"
        )
        print(label, p.returncode, p.stdout.splitlines()[-1:], flush=True)
        assert p.returncode == code
        return p.stdout

    call("pytest", ["pytest"])
    call(
        "ruff",
        [
            "ruff",
            "check",
            "core/fusion",
            "tests/test_fusion_m6.py",
            str(ROOT),
            "--exclude",
            "runs",
        ],
    )
    assert "4/4" in call("self", ["core.quad", "--self-check"])
    past = next(
        (ROOT.parent / "m4_optimization/runs").glob("accept-*/regression.log")
    ).read_text(encoding="utf-8-sig")
    pics = sorted(Path("data/raw").glob("*.jpg"))
    assert len(pics) == 6
    for p in pics:
        result = call(
            p.stem,
            ["app.cli", str(p.resolve()), "--no-gui"],
            int(p.name == "1_grid.jpg"),
        )
        assert result.splitlines()[0] in past
    subprocess.run(
        [
            "git",
            "diff",
            "--exit-code",
            "54d2aa30bfcccdb7119077fcbb7934e9a4f3cf36",
            "--",
            "core",
            "app",
            "pyproject.toml",
            ".gitignore",
        ],
        check=True,
    )
    original = max((ROOT / "runs").glob("preflight-*/manifest.json"))
    actual = inventory()
    assert actual == load(original)
    dump(
        out / "integrity.json",
        {"matching_files": len(actual), "baseline": original.parent.name},
    )
    print("integrity", len(actual), flush=True)


if __name__ == "__main__":
    main()
