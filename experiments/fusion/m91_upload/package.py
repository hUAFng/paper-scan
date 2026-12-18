"""Build from the exact offline M9 release, without walking the workspace."""

import hashlib
import sys
from pathlib import Path
from zipfile import ZipFile

from experiments.fusion.m9_deployment.flat_upload import stage

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "m9_deployment"
SHA = "65f4d9c0aa5752a5eb9c5c0c65049c2c6f8d64999b04b15d90586a8be4a192c2"


def build(out):
    src = BASE / "runs/offline-five/modelscope.zip"
    if hashlib.sha256(src.read_bytes()).hexdigest() != SHA:
        raise ValueError("M9 base checksum mismatch")
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "candidate.zip"
    with ZipFile(src) as old, ZipFile(dest, "x", compression=8) as new:
        for name in old.namelist():
            data = old.read(name)
            if name == "app.py":
                data = b"from experiments.fusion.m91_upload.server import main\nif __name__=='__main__': main()\n"
            elif name == "requirements.txt":
                data += (
                    b"\nfastapi==0.168.1\nuvicorn==0.58.0\nmarkdown-it-py>=4.0,<5\n"
                    b"markupsafe>=3.0,<4\nanyio>=4.4,<5\n"
                )
            elif name == "README.md":
                data = (
                    data.split(b"# Paper-Scan")[0]
                    + "# Paper-Scan M9.1\n仅上传获授权的非敏感文档，服务端临时处理，结束清理。OCR 关闭。模型许可见 UVDoc-LICENSE 和包内 ORIGIN.txt。\n".encode()
                )
            new.writestr(name, data)
        new.write(BASE / "studio.py", "experiments/fusion/m9_deployment/studio.py")
        for name in ("index.html", "server.py"):
            new.write(HERE / name, "experiments/fusion/m91_upload/" + name)
    stage(dest, out / "upload")
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    template = (HERE / "studio_entry.py").read_text(encoding="utf-8")
    (out / "upload/app.py").write_text(
        template.replace("@SHA@", digest), encoding="utf-8", newline="\n"
    )
    print(digest)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
