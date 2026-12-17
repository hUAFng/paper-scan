"""Build via a disposable copy of the M8.1 packager without writing its runs/."""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE.parent / "m81_web_validation"


def build(target):
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        (scratch / "deployment").mkdir()
        for item in (
            "package_space.py",
            "deployment/README.spaces.template.md",
            "deployment/requirements.txt",
        ):
            (scratch / item).write_bytes((OLD / item).read_bytes())
        subprocess.run(
            [sys.executable, str(scratch / "package_space.py")], cwd=ROOT, check=True
        )
        with ZipFile(scratch / "runs/space.zip") as old:
            files = {
                name: old.read(name)
                for name in old.namelist()
                if name
                not in (
                    "app/__init__.py",
                    "packages.txt",
                    "README.md",
                    "requirements.txt",
                    "app.py",
                )
            }
    files["app.py"] = (HERE / "studio.py").read_bytes()
    files["README.md"] = (HERE / "README.studio.md").read_bytes()
    files["requirements.txt"] = (HERE / "requirements.txt").read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w") as out:
        for name, data in sorted(files.items()):
            out.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    print(len(files), hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    build(HERE / "runs" / "modelscope.zip")
