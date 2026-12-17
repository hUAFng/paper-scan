"""ModelScope synthetic-only application."""

import os
import time
from pathlib import Path

from experiments.fusion.m8_web.evaluation_data import EVALUATION_DATA
from experiments.fusion.m8_web.space_entry import initialize

MODES = {"多帧融合": "fusion", "曲面展平": "dewarp", "联合恢复": "joint"}
FUSION = {"平均": "average", "中值": "median", "自适应 M4.1": "weighted"}
DEWARP = {"传统": "traditional", "UVDoc": "model"}
ORDER = {"BA · 先融合": "BA", "AB · 先展平": "AB"}


def prepare():
    from core.dewarp import uvdoc

    start = time.perf_counter()
    try:
        initialize(uvdoc.ROOT)
        checked = time.perf_counter()
        import onnxruntime as ort

        _, cached, ms = uvdoc._get_session(uvdoc.MODEL_PATH, ort)
        return (
            True,
            f"UVDoc 就绪 · 获取与校验 {(checked - start):.2f} s · 会话加载 {ms:.1f} ms · 缓存 {cached}",
        )
    except Exception as exc:  # noqa: BLE001 - isolate model initialization from the CPU demos
        return (
            False,
            f"UVDoc 不可用（{type(exc).__name__}），仍可使用传统展平和多帧融合。",
        )


def peak():
    if os.name == "posix":
        import resource

        return f" · 进程峰值 RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB"
    return ""


def compute(ready, mode, fusion, dewarp, order):
    from experiments.fusion.m8_web.examples import examples
    from experiments.fusion.m8_web.web_backend import run_task

    try:
        args = {
            "mode": MODES[mode],
            "fusion": FUSION[fusion],
            "dewarp": DEWARP[dewarp],
            "order": ORDER[order],
        }
    except (KeyError, TypeError):
        return "INVALID_INPUT", None, None, None
    if not ready and args["dewarp"] == "model" and args["mode"] != "fusion":
        return "DEPENDENCY_MISSING · UVDoc 未完成校验或初始化", None, None, None
    start = time.perf_counter()
    cpu = time.process_time()
    result = run_task(examples(args["mode"]), ocr="不执行", **args)
    message = (
        f"{result['status']} · 服务端 {time.perf_counter() - start:.2f} s"
        f" · CPU {time.process_time() - cpu:.2f} s" + peak()
    )
    print(args, message, flush=True)
    if not result["ok"]:
        return message, None, None, None
    return message, result["original_gallery"][0][0], result["raw"], result["overlay"]


def evaluation():
    titles = {
        "m5_raw_fullpage_cer_percent": "M5 · 原色整页 CER（%）",
        "m7_e06_fullpage_cer_percent": "M7 · 原色与增强整页 CER（%）",
        "m7_j02_ba_ab_performance": "M7 J02 · 本地热运行中位数与峰值内存",
        "lines": "M7 · 文本行残差（px）",
        "grid": "M7 · 规则网格最大分量误差（px）",
    }
    sections = [
        "五组复用同一印刷内容。共同遮挡可能漏检，行残差下降不保证识别改善。以下为历史实验，非当前云端测速。",
        "M5 T02 纸面背景起伏由 63.1 降至 13.1，左右亮度差由 48 降至 5，相对色度差由 8.41 降至 2.61。",
    ]
    for key, record in EVALUATION_DATA.items():
        rows = record["methods"] if isinstance(record, dict) else record
        lines = [
            "### " + titles[key],
            "| " + " | ".join(rows[0]) + " |",
            "|" + "---|" * len(rows[0]),
        ]
        lines.extend("| " + " | ".join(map(str, row.values())) + " |" for row in rows)
        if isinstance(record, dict):
            lines.extend(
                ["", record["dataset"], record["limitation"], record["source"]]
            )
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def build(ready, notice):
    import gradio as gr

    with gr.Blocks(
        title="Paper-Scan · 文档恢复", delete_cache=(300, 1800), analytics_enabled=False
    ) as demo:
        gr.Markdown("# Paper-Scan · 文档恢复\n仅运行合成样张 · 不接收上传 · 不执行 OCR")
        with gr.Tab("恢复演示"):
            gr.Markdown(
                notice
                + "  \n展平使用单帧，融合与联合使用三帧。单独运行时忽略无关选项。"
            )
            with gr.Row():
                inputs = [
                    gr.Radio(list(opts), value=value, label=label)
                    for opts, value, label in [
                        (MODES, "多帧融合", "任务"),
                        (FUSION, "自适应 M4.1", "融合"),
                        (DEWARP, "传统", "展平"),
                        (ORDER, "BA · 先融合", "联合顺序"),
                    ]
                ]
            button = gr.Button("运行合成示例", variant="primary")
            status = gr.Textbox(label="运行状态与耗时", interactive=False)
            with gr.Row():
                images = [
                    gr.Image(label=name, interactive=False, format="png")
                    for name in ["合成首帧", "恢复结果", "风险叠加"]
                ]
            gr.Markdown("风险标记可能漏检，尤其是所有帧共同遮挡的位置。")

            def run(mode, fusion, dewarp, order):
                return compute(ready, mode, fusion, dewarp, order)

            button.click(run, inputs, [status, *images], api_name="demo")
        with gr.Tab("实验评估"):
            gr.Markdown(evaluation())
    return demo.queue(default_concurrency_limit=1, max_size=4)


def main(local=False):
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    import tempfile

    import cv2

    from experiments.fusion.m8_web import web_backend as backend
    from experiments.fusion.m8_web.web_app import start_cleanup

    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix="paper-m9-") as folder:
        backend.UPLOAD_ROOT = Path(folder) / "inputs"
        backend.OUTPUT_ROOT = Path(folder) / "results"
        start_cleanup()
        ready, notice = prepare()
        print(notice, flush=True)
        build(ready, notice).launch(
            server_name="127.0.0.1" if local else "0.0.0.0",
            server_port=7889 if local else 7860,
            share=False,
            show_error=False,
            max_threads=4,
            max_file_size=0,
            blocked_paths=[str(Path(__file__).resolve().parent), folder],
            footer_links=[],
            enable_monitoring=False,
        )


if __name__ == "__main__":
    main()
