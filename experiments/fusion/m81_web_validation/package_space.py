"""Build only from tracked production Python files and a short explicit allowlist."""
import subprocess
from pathlib import Path
from zipfile import ZipFile

if __name__ == "__main__":
    folder = Path(__file__).parent
    out = folder / "runs"
    out.mkdir(exist_ok=True)
    files = subprocess.check_output(["git","ls-files","core","app"],text=True).splitlines()
    with ZipFile(out/"space.zip","w") as archive:
        for name in files:
            if name.endswith(".py") and (
                name.startswith(("core/", "app/web/"))
                or name == "app/__init__.py"
            ):
                archive.write(name)
        archive.write(folder/"deployment/README.spaces.template.md","README.md")
        archive.write(folder/"deployment/requirements.txt","requirements.txt")
        archive.write("models/README.md")
        archive.write("experiments/fusion/m81_web_validation/deployment/UVDoc-LICENSE","UVDoc-LICENSE")
        archive.writestr("app.py","from app.web.space_entry import main\nmain()\n")
        archive.writestr("packages.txt","libgl1\nlibglib2.0-0\n")
