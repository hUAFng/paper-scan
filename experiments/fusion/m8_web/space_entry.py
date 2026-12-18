"""Synthetic-only Space. Never mount the local upload UI here."""
import hashlib
import os
from urllib.request import urlopen

REVISION = "39c8284d324446cfbbba3fd0695c2b3358fefaca"
HASHES = {
    "UVDoc_grid.onnx": "044b406398e8accf2b8c896043f22d318221e443bb095c55d184e97f3eb003f7",
    "UVDoc_grid.onnx.data": "3a58a04944e59578200d7b0ed02ccb3ade934e9d88efa21454fbb8b53fa40f02",
}


def initialize(root):
    folder = root / "models" / "uvdoc-grid"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in HASHES.items():
        path = folder / name
        if path.exists():
            data = path.read_bytes()
        else:
            url = f"https://huggingface.co/fredcallagan/uvdoc-grid-onnx/resolve/{REVISION}/{name}"
            with urlopen(url, timeout=90) as response:
                data = response.read(33_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError(f"UVDoc checksum mismatch: {name}")
        if not path.exists():
            with path.open("xb") as file:
                file.write(data)


def main():
    from experiments.fusion.m8_web.web_app import ROOT, example_panel, gr, start_cleanup

    initialize(ROOT)
    start_cleanup()
    with gr.Blocks(delete_cache=(300,1800)) as demo:
        gr.Markdown("# Paper-Scan · 仅限合成示例\n无文档上传和 OCR。风险掩膜可能漏检共同遮挡。")
        example_panel()
    demo.queue(default_concurrency_limit=1,max_size=4).launch(
        server_name="0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1",
        server_port=int(os.environ.get("PORT","7860")), share=False, show_error=False,
        max_threads=4, blocked_paths=[str(ROOT)])


if __name__ == "__main__":
    main()
