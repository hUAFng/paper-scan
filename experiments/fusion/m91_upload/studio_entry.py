"""Expose Gradio configuration for Studio while retaining request-scoped uploads."""

import hashlib
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile


def start(local=False):
    bundle = Path(__file__).with_name("modelscope.zip")
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != "@SHA@":
        raise RuntimeError("Paper-Scan checksum mismatch")
    with tempfile.TemporaryDirectory(prefix="paper91-") as folder:
        with ZipFile(bundle) as archive:
            archive.extractall(folder)
        sys.path.insert(0, folder)
        import gradio as gr
        import uvicorn

        from experiments.fusion.m91_upload import server

        server.cv2.setNumThreads(1)
        ready, notice = server.prepare()
        print(notice, flush=True)
        app = server.create(ready, notice)
        # Studio supplies the outer Gradio frontend. Keep all image data off Gradio.
        index = next(r for r in app.routes if r.path == "/")
        app.add_api_route(
            "/paper/restore",
            next(r.endpoint for r in app.routes if r.path == "/restore"),
            methods=["POST"],
        )
        app.routes.remove(index)
        app.add_api_route("/paper/", index.endpoint, methods=["GET"])
        with gr.Blocks(analytics_enabled=False, title="Paper-Scan") as demo:
            gr.HTML(
                '<iframe title="Paper-Scan" src="/paper/" allow="camera" '
                'style="display:block;width:100%;height:92vh;border:0"></iframe>',
                apply_default_css=False,
            )
        gr.mount_gradio_app(
            app,
            demo,
            path="/",
            max_file_size=0,
            show_error=False,
            blocked_paths=[folder],
            footer_links=[],
            enable_monitoring=False,
        )
        uvicorn.run(
            app,
            host="127.0.0.1" if local else "0.0.0.0",
            port=7892 if local else 7860,
            access_log=False,
        )


if __name__ == "__main__":
    start()
