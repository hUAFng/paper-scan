"""Pass/fail gate, including original files, saved before any holdout image read."""

import subprocess
import sys
from pathlib import Path

from .common import ROOT, SHA, dump, history, latest, load, new, sha


def main():
    out = new("accept")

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
            "tests/test_fusion_m5.py",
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
            SHA,
            "--",
            "core",
            "app",
            "pyproject.toml",
            ".gitignore",
        ],
        check=True,
    )
    current = history()
    assert current == load(latest("history") / "history.json")
    old = load(
        next((ROOT.parent / "m41_advanced/runs").glob("baseline-*/manifest.json"))
    )
    assert all(
        current.get(str(Path(k).absolute()), current.get(k)) == v
        for k, v in old.items()
    )
    files = load(latest("audit") / "sha256.json")
    assert all(sha(Path(k)) == v for k, v in files.items())
    dump(
        out / "integrity.json",
        {"historical": len(current), "prior": len(old), "originals": len(files)},
    )
    print("integrity OK", len(current), len(old), len(files), flush=True)


if __name__ == "__main__":
    main()
