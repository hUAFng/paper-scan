"""Six-page Gradio interface. Run with ``python -m app.web``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Event, Thread

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np
import pandas as pd

import gradio as gr

from .backend import _mask_overlay, cleanup_expired_outputs, run_task
from .evaluation_data import EVALUATION_DATA
from .examples import examples

CSS = """
.gradio-container{width:100%!important;min-width:0!important;max-width:min(100%,1500px)!important;margin:auto!important;box-sizing:border-box!important}
.gradio-container .main,.gradio-container .wrap,.gradio-container main,.gradio-container .column,.gradio-container .tabs,.gradio-container .tabitem{min-width:0!important;max-width:100%!important;box-sizing:border-box!important}
.gradio-container [role=tablist]{flex-wrap:wrap!important;overflow-x:auto}
.gradio-container .row{flex-wrap:wrap!important}
.ps-hero{padding:1.3rem 1.7rem;border-radius:14px;background:#f1f6fb;border:1px solid #d9e5ef}
.ps-hero h1{color:#163c62;margin-bottom:.3rem}.ps-note{color:#526477}
@media(max-width:700px){
  html, body, gradio-app, .gradio-container, .gradio-container .main,
  .gradio-container main, .gradio-container .column, .gradio-container .block,
  .gradio-container .tabs, .gradio-container .tabitem {
    min-width:0!important;max-width:100%!important;box-sizing:border-box!important;
  }
  .gradio-container{width:100%!important;padding:.4rem!important;overflow-wrap:anywhere}
  .gradio-container [role=tablist]{flex-wrap:wrap!important;max-width:100%;overflow-x:auto}
  .gradio-container .row{flex-wrap:wrap!important;min-width:0!important}
  .gradio-container .row>*{flex-basis:100%!important;min-width:0!important;max-width:100%!important}
  .ps-hero{padding:.8rem}
}
"""

def empty_outputs(message="已清空。"):
    """Return type-appropriate cleared values for all shared result components."""
    return (
        message,
        *([None] * 9),  # image and overlay outputs
        *([[]] * 4),  # galleries
        "{}",  # rejected-frame JSON
        "{}",  # diagnostics JSON
        *([None] * 7),  # downloads through diagnostics JSON
        "",  # OCR text
        None,  # OCR download
    )


def render(files, *, mode, fusion="weighted", dewarp="traditional", order="BA",
           reference=1, long_side=1200, shrink=1.0, width=0, height=0,
           rotate180=False, display="原色恢复", ocr="不执行",
           show_invalid=True, show_risk=True, show_uncertain=True, opacity=0.45):
    out = run_task(files, mode=mode, fusion=fusion, dewarp=dewarp, order=order,
                   reference=reference, long_side=long_side, shrink=shrink,
                   width=width, height=height, rotate180=rotate180,
                   display=display, ocr=ocr, show_invalid=show_invalid,
                   show_risk=show_risk, show_uncertain=show_uncertain,
                   overlay_opacity=opacity)
    if not out["ok"]:
        blank = list(empty_outputs(f"**{out['status']}** — {out['message']}"))
        if out.get("partial") is not None:
            blank[5] = out["partial"]
            blank[0] += "\n\n仅融合中间结果可用，展平未完成。"
        return tuple(blank)
    diagnostics = out["diagnostics"]
    banner = (f"**{out['status']}** — {out['message']} · 采用帧 {diagnostics['frame_indices_1_based']} · "
              f"拒绝 {len(out['rejected'])} 张 · 输出 {out['raw'].shape[1]}×{out['raw'].shape[0]} · "
              f"{diagnostics['elapsed_wall_ms']:.0f} ms")
    if not diagnostics["mask_statistics"]["uncertain_available"]:
        banner += "\n\n当前方法未提供不确定性掩膜。"
    if diagnostics["status"] == "LOCAL_RISK":
        banner += "\n\n风险掩膜只表示算法检测到的风险。未标记区域不保证文字正确，也不保证不存在共同遮挡。"
    banner += "\n\n" + " → ".join(diagnostics["order_stages"]) + " · " + diagnostics["ocr"]
    dl = out["downloads"]
    return (banner, out["raw"], out["enhanced"], out["selected"], out["overlay"],
            out["fusion_preview"], out["grid"], out["valid"], out["unreliable"],
            out["uncertain"], out["original_gallery"], out["aligned_gallery"],
            out["weight_gallery"], out["quality_gallery"],
            json.dumps(out["rejected"], ensure_ascii=False, indent=2),
            json.dumps(diagnostics, ensure_ascii=False, indent=2),
            dl.get("raw"), dl.get("enhanced"), dl.get("fusion"),
            dl.get("valid_mask"), dl.get("unreliable_mask"),
            dl.get("uncertain_mask"), dl.get("diagnostics"), out["ocr_text"], dl.get("ocr"))


def select_preview(raw, enhanced, display):
    """Switch cached output in the browser without invoking the recovery pipeline."""
    return enhanced if display == "增强结果" else raw


def _page_message(out):
    if not out["ok"]:
        return f"**{out['status']}** — {out['message']}"
    diag = out["diagnostics"]
    return (f"**{out['status']}** — {out['message']} · 输出 "
            f"{out['raw'].shape[1]}×{out['raw'].shape[0]} · "
            f"{diag['elapsed_wall_ms']:.0f} ms · OCR：{diag['ocr']}")


def render_standard_page(files, selected):
    if selected not in ("原有灰度扫描", "彩色透视校正"):
        return ("扫描方式无效", *([None] * 6))
    out = run_task(files, mode="legacy" if selected == "原有灰度扫描" else "standard",
                   fusion="weighted", dewarp="traditional", order="BA", reference=1,
                   long_side=1200, shrink=1.0, width=0, height=0,
                   rotate180=False, display="原色恢复", ocr="不执行")
    if not out["ok"]:
        return (_page_message(out), None, None, None, None, None, None)
    original = out["original_gallery"][0][0] if out["original_gallery"] else None
    files = out["downloads"]
    return (_page_message(out), original, out["raw"], out["enhanced"],
            files.get("raw"), files.get("enhanced"), files.get("diagnostics"))


def render_dewarp_page(files, dewarp):
    out = run_task(files, mode="dewarp", fusion="weighted", dewarp=dewarp,
                   order="BA", reference=1, long_side=1200, shrink=1.0,
                   width=0, height=0, rotate180=False,
                   display="原色恢复", ocr="不执行")
    if not out["ok"]:
        return (_page_message(out), *([None] * 9))
    original = out["original_gallery"][0][0] if out["original_gallery"] else None
    files = out["downloads"]
    return (_page_message(out), original, out["raw"], out["enhanced"], out["grid"],
            out["valid"], out["unreliable"], files.get("raw"),
            files.get("enhanced"), files.get("diagnostics"))


def render_fusion_page(files, fusion, reference):
    out = run_task(files, mode="fusion", fusion=fusion, dewarp="traditional",
                   order="BA", reference=reference, long_side=1200, shrink=1.0,
                   width=0, height=0, rotate180=False,
                   display="原色恢复", ocr="不执行")
    if not out["ok"]:
        return (_page_message(out), [], [], None, None, None, [], [], "{}", "{}",
                None, None, None)
    files_out = out["downloads"]
    return (_page_message(out), out["original_gallery"], out["aligned_gallery"],
            out["raw"], out["enhanced"], out["overlay"], out["weight_gallery"],
            out["quality_gallery"], json.dumps(out["rejected"], ensure_ascii=False, indent=2),
            json.dumps(out["diagnostics"], ensure_ascii=False, indent=2),
            files_out.get("raw"), files_out.get("fusion"), files_out.get("diagnostics"))


def clear_standard_page():
    return ("已清空。", *([None] * 6))


def clear_dewarp_page():
    return ("已清空。", *([None] * 9))


def clear_fusion_page():
    return ("已清空。", [], [], *([None] * 3), [], [], "{}", "{}", *([None] * 3))


ROOT = Path(__file__).resolve().parents[2]
HEAVY = {"api_name": False, "concurrency_limit": 1, "concurrency_id": "paper-scan-heavy-recovery"}


def joint_callback(files, *values):
    keys = "fusion dewarp order reference long_side shrink width height rotate180 display ocr show_invalid show_risk show_uncertain opacity"
    return render(files, mode="joint", **dict(zip(keys.split(), values, strict=True)))


def start_cleanup():
    stop = Event()

    def sweep():
        while not stop.is_set():
            cleanup_expired_outputs()
            stop.wait(300)

    Thread(target=sweep, daemon=True).start()
    return stop


def demo_callback(mode):
    def compute():
        out = run_task(examples(mode), mode=mode, dewarp="model")
        if not out["ok"]:
            return _page_message(out), None, None
        return _page_message(out), out["original_gallery"][0][0], out["raw"]
    return compute


def example_panel():
    gr.Markdown("### 合成文档演示 · CC0\n正弦弯曲与移动阴影均由程序生成。点击后实时计算，不读取上传区。")
    with gr.Row():
        demos = [gr.Button(name) for name in ("曲面展平示例", "多帧阴影示例", "曲面阴影联合示例")]
    status = gr.Markdown()
    with gr.Row():
        before = gr.Image(label="合成输入 · 首帧", interactive=False)
        after = gr.Image(label="实时恢复", interactive=False)
    for button, mode in zip(demos, ("dewarp", "fusion", "joint")):
        button.click(demo_callback(mode), outputs=[status, before, after], **HEAVY)


def build_app():
    with gr.Blocks(title="Paper-Scan · 复杂文档智能恢复系统", delete_cache=(3600, 1800)) as demo:
        gr.HTML("<header class='ps-hero'><h1>Paper-Scan</h1><strong>复杂文档智能恢复系统</strong><p class='ps-note'>融合非线性几何校正与多帧计算摄影的文档智能恢复系统</p></header>")
        gr.Markdown("风险只表示已检出的异常。未标记区域不保证文字正确。J05 的共同遮挡完全漏检，缺失文字无法恢复。")
        with gr.Tabs():
            with gr.Tab("首页"):
                gr.Markdown("## 几何恢复与光度恢复\n处理弯曲文档时使用非线性展平，处理阴影和反光时使用多帧计算摄影。联合恢复会显示配准、融合、展平的实际路径和风险证据。\n\n**建议**：同一组多帧固定手机与文档，只改变照明。系统不会生成缺失文字。仅供本机使用。任务副本随处理结束释放，下载和上传缓存会暂存，请勿上传敏感文档。")
                example_panel()
            with gr.Tab("普通扫描"):
                gr.Markdown("选择原有灰度扫描或统一彩色透视模式，两者的算法和结果不同。")
                standard_file = gr.File(label="上传一张图片", file_count="single", file_types=["image"], type="binary")
                scan_kind = gr.Radio(["原有灰度扫描", "彩色透视校正"], value="原有灰度扫描", label="扫描方式")
                standard_button = gr.Button("开始扫描", variant="primary")
                standard_clear = gr.Button("清空结果")
                standard_status = gr.Markdown("等待上传图片。")
                with gr.Row():
                    standard_original = gr.Image(label="原始照片", interactive=False)
                    standard_raw = gr.Image(label="原色扫描结果", interactive=False)
                    standard_enhanced = gr.Image(label="增强结果", interactive=False)
                with gr.Row():
                    standard_raw_download = gr.File(label="原色 PNG")
                    standard_enhanced_download = gr.File(label="增强 PNG")
                    standard_diag_download = gr.File(label="诊断 JSON")
            with gr.Tab("曲面展平"):
                dewarp_file = gr.File(label="上传一张弯曲文档", file_count="single", file_types=["image"], type="binary")
                dewarp_method = gr.Radio(["traditional", "model"], value="traditional", label="展平方法")
                dewarp_button = gr.Button("展平", variant="primary")
                dewarp_clear = gr.Button("清空结果")
                dewarp_status = gr.Markdown("等待上传图片。")
                with gr.Row():
                    dewarp_original = gr.Image(label="原始照片", interactive=False)
                    dewarp_raw = gr.Image(label="展平原色结果", interactive=False)
                    dewarp_enhanced = gr.Image(label="展平增强结果", interactive=False)
                with gr.Row():
                    dewarp_grid = gr.Image(label="反向网格坐标")
                    dewarp_valid = gr.Image(label="几何有效区域")
                    dewarp_unreliable = gr.Image(label="不可靠区域")
                with gr.Row():
                    dewarp_raw_download = gr.File(label="原色 PNG")
                    dewarp_enhanced_download = gr.File(label="增强 PNG")
                    dewarp_diag_download = gr.File(label="诊断 JSON")
            with gr.Tab("多帧融合"):
                fusion_files = gr.File(label="按顺序上传同一页2至8张图片", file_count="multiple", file_types=["image"], type="binary", allow_reordering=True)
                fusion_method = gr.Radio(["average", "median", "weighted"], value="weighted", label="融合方法")
                fusion_reference = gr.Number(value=1, label="参考帧（1开始）")
                fusion_button = gr.Button("配准并融合", variant="primary")
                fusion_clear = gr.Button("清空结果")
                fusion_status = gr.Markdown("等待上传多帧图片。")
                fusion_original_gallery = gr.Gallery(label="原始照片和帧编号", columns=4, height=240)
                fusion_aligned_gallery = gr.Gallery(label="配准帧与原始索引", columns=4, height=240)
                with gr.Row():
                    fusion_raw = gr.Image(label="原色融合结果", interactive=False)
                    fusion_enhanced = gr.Image(label="增强结果", interactive=False)
                    fusion_overlay = gr.Image(label="风险叠加（灰=无效，红=不可靠，黄=不确定）", interactive=False)
                fusion_weight_gallery = gr.Gallery(label="归一化权重，统一0–1色标", columns=4, height=260)
                fusion_quality_gallery = gr.Gallery(label="算法提供的质量图", columns=4, height=260)
                fusion_rejected = gr.Code(label="逐帧拒绝原因", language="json")
                fusion_diagnostics = gr.Code(label="诊断摘要", language="json")
                with gr.Row():
                    fusion_raw_download = gr.File(label="原色 PNG")
                    fusion_mid_download = gr.File(label="融合中间 PNG")
                    fusion_diag_download = gr.File(label="诊断 JSON")
            with gr.Tab("联合恢复"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=280):
                        joint_files = gr.File(label="按顺序上传同一曲面文档2至8张图片", file_count="multiple", file_types=["image"], type="binary", allow_reordering=True)
                        joint_reference = gr.Number(value=1, label="参考帧（1开始）")
                        joint_fusion = gr.Radio(["weighted", "average", "median"], value="weighted", label="融合方法")
                        joint_dewarp = gr.Radio(["traditional", "model"], value="model", label="展平方法")
                        joint_order = gr.Radio(["BA", "AB"], value="BA", label="处理顺序", info="BA融合后展平。AB逐帧展平后融合。")
                        with gr.Accordion("高级参数", open=False):
                            long_side = gr.Slider(120, 1200, value=1200, step=40, label="工作长边")
                            shrink = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="UVDoc shrink（模型专用）")
                            with gr.Row():
                                output_width = gr.Number(value=0, label="输出宽（0自动）")
                                output_height = gr.Number(value=0, label="输出高（0自动）")
                            rotate = gr.Checkbox(label="整组旋转180°")
                        display = gr.Radio(["原色恢复", "增强结果"], value="原色恢复", label="主预览")
                        ocr = gr.Radio(["不执行", "识别原色结果", "识别增强结果"], value="不执行", label="可选OCR")
                        show_invalid = gr.Checkbox(value=True, label="显示几何无效区")
                        show_risk = gr.Checkbox(value=True, label="显示不可靠区")
                        show_uncertain = gr.Checkbox(value=True, label="显示不确定区")
                        opacity = gr.Slider(0, 0.8, value=0.45, step=0.05, label="风险图层透明度")
                        joint_button = gr.Button("开始联合恢复", variant="primary")
                        clear_button = gr.Button("清空当前结果")
                    with gr.Column(scale=2, min_width=320):
                        status = gr.Markdown("等待上传图片。")
                        with gr.Row():
                            raw_view = gr.Image(label="原色恢复", interactive=False)
                            enhanced_view = gr.Image(label="增强结果", interactive=False)
                        selected_view = gr.Image(label="主预览（切换不重复运行算法）", interactive=False)
                        overlay_view = gr.Image(label="风险叠加图：灰=无效 红=不可靠 黄=不确定 绿=有效轮廓", interactive=False)
                with gr.Accordion("原始帧、配准帧及中间结果", open=False):
                    original_gallery = gr.Gallery(label="原始照片和帧编号", columns=4, height=280)
                    aligned_gallery = gr.Gallery(label="配准后的帧和原始索引", columns=4, height=280)
                    fusion_view = gr.Image(label="融合中间图（BA为曲面坐标，AB为逐帧展平后的坐标）")
                    grid_view = gr.Image(label="UVDoc反向网格坐标可视化")
                with gr.Accordion("权重、质量图、掩膜和诊断", open=False):
                    weight_gallery = gr.Gallery(label="最终融合权重，固定0–1色标，无效区域为灰色", columns=4, height=300)
                    quality_gallery = gr.Gallery(label="算法实际提供的质量图；不支持的方法不生成替代图", columns=4, height=320)
                    with gr.Row():
                        valid_view = gr.Image(label="有效区域掩膜", format="png")
                        unreliable_view = gr.Image(label="不可靠掩膜", format="png")
                        uncertain_view = gr.Image(label="不确定掩膜（未提供时为空）", format="png")
                    rejected = gr.Code(label="逐帧拒绝原因", language="json")
                    diagnostics = gr.Code(label="精简诊断摘要", language="json")
                    ocr_text = gr.Textbox(label="OCR文本（无人工真值不计算CER）", lines=6)
                with gr.Accordion("结果下载", open=False):
                    with gr.Row():
                        raw_download = gr.File(label="原色PNG")
                        enhanced_download = gr.File(label="增强PNG")
                        fusion_download = gr.File(label="融合中间PNG")
                    with gr.Row():
                        valid_download = gr.File(label="有效掩膜PNG")
                        unreliable_download = gr.File(label="不可靠掩膜PNG")
                        uncertain_download = gr.File(label="不确定掩膜PNG")
                        diagnostic_download = gr.File(label="诊断JSON")
                        ocr_download = gr.File(label="OCR TXT")
            with gr.Tab("实验评估"):
                gr.Markdown("## M5 独立真实集：原色整页 CER\n单位为%。见 M5 七种方法评估。五组采集复用同一印刷文字，非五份独立文档；OCR行框匹配和遮挡边缘分区有不确定性。M4.1 并非所有CER指标最佳。")
                m5_cer = pd.DataFrame([{"方法": row["method"], "CER": row["cer"]} for row in EVALUATION_DATA["m5_raw_fullpage_cer_percent"]["methods"]])
                gr.BarPlot(value=m5_cer, x="方法", y="CER", title="M5 原色整页 CER（%）", x_title="方法", y_title="CER（%）")
                gr.Markdown("## M5 T02 独立阴影场景\n纸面背景起伏 63.1→13.1，左右亮度差 48→5，相对色度差 8.41→2.61。背景均匀度提升没有同步降低该组 OCR 错误。")
                shadow = pd.DataFrame([{"指标":"背景起伏","阶段":"输入","数值":63.1},{"指标":"背景起伏","阶段":"融合","数值":13.1},{"指标":"左右亮度差","阶段":"输入","数值":48},{"指标":"左右亮度差","阶段":"融合","数值":5},{"指标":"相对色度差","阶段":"输入","数值":8.4105},{"指标":"相对色度差","阶段":"融合","数值":2.6081}])
                gr.BarPlot(value=shadow, x="指标", y="数值", color="阶段", title="M5 T02 阴影恢复诊断")
                gr.Markdown("## M7 E06 联合曲面评价\nE06真实采集包含5组、25帧输入、5张参考曲面页和5张平整参考照片。多种联合路径共55个组合，53个有图、2个透视拒绝。五组文字内容相同，不能据此推断文档泛化。几何及光度量为诊断估计。J05共同遮挡没有被不可靠掩膜命中，缺失文字无法恢复。请参阅 `experiments/fusion/m7_integration/JOINT_EXPERIMENT_REPORT.md`。")
                m7_cer_rows = [{"方法": row["method"], "阶段": stage, "CER": row[key]}
                               for row in EVALUATION_DATA["m7_e06_fullpage_cer_percent"]["methods"]
                               for stage, key in (("原色", "raw"), ("增强", "enhanced"))]
                gr.BarPlot(value=pd.DataFrame(m7_cer_rows), x="方法", y="CER", color="阶段",
                           title="M7 E06 原色与增强整页 CER（%）", x_title="方法", y_title="CER（%）")
                performance_rows = [{"路径": row["method"], "热恢复中位数(ms)": row["hot_recovery_median_ms"],
                                     "热端到端中位数(ms)": row["hot_end_to_end_median_ms"],
                                     "峰值工作集(MiB)": row["peak_working_set_mib"]}
                                    for row in EVALUATION_DATA["m7_j02_ba_ab_performance"]["methods"]]
                gr.BarPlot(value=pd.DataFrame(performance_rows), x="路径", y="热恢复中位数(ms)",
                           title="M7 J02 BA/AB 热恢复耗时", x_title="路径", y_title="毫秒")

                gr.Markdown("M2 均值 / 中值 → M3 质量权重 → M4 → M4.1 鲁棒重加权。七种方法在 M5 同一集合上评价，来源 m5_final_evaluation/M5_EVALUATION_REPORT.md。")
                gr.Markdown("M7 J03 光面反光下，单张 UVDoc 原色 CER 高于传统展平。行残差越低越好，但不代表识别更准。")
                gr.BarPlot(value=pd.DataFrame(EVALUATION_DATA["lines"]), x="路径", y="残差",
                           title="M7 文字行归一化 RMS × 10000（五组均值）")
                gr.BarPlot(value=pd.DataFrame(EVALUATION_DATA["grid"]), x="采样", y="误差",
                           title="M7 GRID_VALIDATION_REPORT · 501×333 规则网格最大分量误差（px）")
        output_components = [status, raw_view, enhanced_view, selected_view, overlay_view,
            fusion_view, grid_view, valid_view, unreliable_view, uncertain_view,
            original_gallery, aligned_gallery, weight_gallery, quality_gallery,
            rejected, diagnostics, raw_download, enhanced_download, fusion_download,
            valid_download, unreliable_download, uncertain_download, ocr_text, ocr_download]
        output_components.insert(22, diagnostic_download)

        standard_outputs = [standard_status, standard_original, standard_raw, standard_enhanced,
                            standard_raw_download, standard_enhanced_download, standard_diag_download]
        dewarp_outputs = [dewarp_status, dewarp_original, dewarp_raw, dewarp_enhanced,
                          dewarp_grid, dewarp_valid, dewarp_unreliable,
                          dewarp_raw_download, dewarp_enhanced_download, dewarp_diag_download]
        fusion_outputs = [fusion_status, fusion_original_gallery, fusion_aligned_gallery,
                          fusion_raw, fusion_enhanced, fusion_overlay, fusion_weight_gallery,
                          fusion_quality_gallery, fusion_rejected, fusion_diagnostics,
                          fusion_raw_download, fusion_mid_download, fusion_diag_download]

        standard_button.click(render_standard_page, [standard_file, scan_kind], standard_outputs,
                              api_name=False, concurrency_limit=1,
                              concurrency_id="paper-scan-heavy-recovery")
        dewarp_button.click(render_dewarp_page, [dewarp_file, dewarp_method], dewarp_outputs,
                            api_name=False, concurrency_limit=1,
                            concurrency_id="paper-scan-heavy-recovery")
        fusion_button.click(render_fusion_page, [fusion_files, fusion_method, fusion_reference],
                            fusion_outputs, api_name=False, concurrency_limit=1,
                            concurrency_id="paper-scan-heavy-recovery")

        joint_button.click(joint_callback, [joint_files, joint_fusion, joint_dewarp, joint_order, joint_reference,
             long_side, shrink, output_width, output_height, rotate, display, ocr,
             show_invalid, show_risk, show_uncertain, opacity], output_components, **HEAVY)
        for upload, reset, targets in (
            (standard_file, clear_standard_page, standard_outputs),
            (dewarp_file, clear_dewarp_page, dewarp_outputs),
            (fusion_files, clear_fusion_page, fusion_outputs),
            (joint_files, lambda: empty_outputs(), output_components),
        ):
            upload.change(reset, outputs=targets, api_name=False)
        joint_order.change(lambda order: gr.update(label="融合中间图 · " + (
            "逐帧展平后配准融合" if order == "AB" else "曲面配准融合后再展平")),
            joint_order, fusion_view, api_name=False)
        standard_clear.click(clear_standard_page, outputs=standard_outputs, api_name=False)
        dewarp_clear.click(clear_dewarp_page, outputs=dewarp_outputs, api_name=False)
        fusion_clear.click(clear_fusion_page, outputs=fusion_outputs, api_name=False)

        display.change(select_preview, [raw_view, enhanced_view, display], selected_view, api_name=False)
        overlay_inputs = [raw_view, valid_view, unreliable_view, uncertain_view,
                          show_invalid, show_risk, show_uncertain, opacity]
        def recompute_overlay(image, valid, unreliable, uncertain, invalid_on, risk_on, uncertain_on, alpha):
            if image is None:
                return None
            def mask(value):
                if value is None:
                    return None
                plane = np.asarray(value)
                if plane.ndim == 3:
                    plane = np.any(plane > 127, axis=2)
                else:
                    plane = plane.squeeze() > 127
                return plane

            return _mask_overlay(np.asarray(image, dtype=np.uint8), mask(valid), mask(unreliable),
                                 mask(uncertain), show_invalid=invalid_on, show_risk=risk_on,
                                 show_uncertain=uncertain_on, opacity=alpha)
        for component in (show_invalid, show_risk, show_uncertain, opacity):
            component.change(recompute_overlay, overlay_inputs, overlay_view, api_name=False)
        clear_button.click(empty_outputs, outputs=output_components, api_name=False)
        def cleanup_on_load():
            cleanup_expired_outputs()

        demo.load(cleanup_on_load, inputs=None, outputs=None, api_name=False)
    return demo


def main():
    """Start the local six-page Gradio application."""
    cv2.setNumThreads(1)
    start_cleanup()
    build_app().queue(default_concurrency_limit=1, max_size=4).launch(
        server_name="127.0.0.1", server_port=int(os.environ.get("PAPER_SCAN_SERVER_PORT", "7860")), share=False,
        max_file_size="15mb", show_error=False, max_threads=4,
        theme=gr.themes.Soft(primary_hue="blue"), css=CSS,
        blocked_paths=[str(ROOT)])


if __name__ == "__main__":
    main()
