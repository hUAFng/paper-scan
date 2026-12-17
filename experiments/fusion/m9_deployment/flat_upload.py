"""Build an alternative for file choosers which discard directory paths."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

LOADER = '''"""Run the verified Paper-Scan source distribution from a private temp directory."""
import hashlib
import io
import runpy
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def start(local=False):
    bundle = Path(__file__).with_name("modelscope.zip").read_bytes()
    if hashlib.sha256(bundle).hexdigest() != "@SHA@":
        raise RuntimeError("Paper-Scan package checksum mismatch")
    with tempfile.TemporaryDirectory(prefix="paper-studio-") as folder:
        with ZipFile(io.BytesIO(bundle)) as archive:
            archive.extractall(folder)
        sys.path.insert(0, folder)
        try:
            entry = runpy.run_path(str(Path(folder) / "app.py"))
            entry["main"](local=local)
        finally:
            sys.path.pop(0)


if __name__ == "__main__":
    start()
'''


def stage(source, dest):
    data = source.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "modelscope.zip").write_bytes(data)
    with ZipFile(source) as archive:
        for name in ("README.md", "requirements.txt", "UVDoc-LICENSE"):
            (dest / name).write_bytes(archive.read(name))
    (dest / "app.py").write_text(LOADER.replace("@SHA@", digest), encoding="utf-8")


if __name__ == "__main__":
    runs = Path(__file__).resolve().parent / "runs"
    stage(runs / "modelscope.zip", runs / "flat")
