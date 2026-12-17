"""Run locally with: .venv/Scripts/python.exe -m experiments.fusion.m8_web.web_app"""

from __future__ import annotations

import json

import gradio as gr

from .web_backend import run_task

CSS = """
:root { --ps-blue:#2463a6; }
.gradio-container { max-width: 1500px !important; margin:auto !important; }
.ps-hero { padding:1.4rem 1.8rem; border-radius:16px; background:linear-gradient(120deg,#eef5fc,#f8fafc); border:1px solid #d8e4ef; }
.ps-hero h1 { color:#163c62; margin-bottom:.35rem; }
.ps-note { color:#526477; }
@media(max-width:700px){ .ps-hero{padding:1rem}.gradio-container{padding:.5rem!important} }
"""


def _render(files, mode, fusion, dewarp, order, ref, long_side, shrink, width, height, rotate, display, ocr):
    out = run_task(files, mode=mode, fusion=fusion, dewarp=dewarp, order=order,
                   reference=ref, long_side=long_side, shrink=shrink, width=width,
                   height=height, rotate180=rotate, display=display, ocr=ocr)
    if not out["ok"]:
        partial = out.get("partial")
        banner = f"**{out['status']}** — {out['message']}"
        if partial is not None:
            banner += "\n\n仅融合中间图可用，展平未完成。"
        return (banner, None, None, None, partial, None, None, None, None, None,
                "{}", json.dumps(out.get("diagnostics", {}), ensure_ascii=False, indent=2),
                None, None, None, None, None, None, "", None)
    d = out["diagnostics"]
    banner = f"**{out['status']}** — {out['message']} · 实际采用帧 {d['frame_indices_1_based']} · 拒绝 {len(out['rejected'])} 张 · 输出 {out['raw'].shape[1]}×{out['raw'].shape[0]} · {d['elapsed_wall_ms']:.0f} ms"
    if d["masks"]["uncertain_available"] is False:
        banner += "\n\n黄色不确定区域：当前算法未提供。"
    if d["status"] == "LOCAL_RISK":
        banner += "\n\n风险层只显示算法检测到的风险，未标记不代表内容正确或没有遮挡。"
    dl = out["downloads"]
    return (banner, out["raw"], out["enhanced"], out["selected"], out["fusion_preview"], out["grid"],
            out["valid"], out["unreliable"], out["uncertain"], out["weights"],
            json.dumps(out["rejected"], ensure_ascii=False, indent=2),
            json.dumps(d, ensure_ascii=False, indent=2), dl.get("raw"), dl.get("enhanced"),
            dl.get("valid_mask"), dl.get("unreliable_mask"), dl.get("uncertain_mask"),
            dl.get("diagnostics"), out.get("ocr_text", ""), dl.get("ocr"))


def build_app():
    with gr.Blocks(title="Paper-Scan · 复杂文档智能恢复系统") as demo:
        gr.HTML("<header class='ps-hero'><h1>Paper-Scan</h1><strong>复杂文档智能恢复系统</strong><p class='ps-note'>融合非线性几何校正与多帧计算摄影的文档智能恢复系统</p><p>处理流程：输入校验 → 图像规范化 → 配准与融合 → 曲面展平 → 原色/增强输出及风险诊断</p></header>")
        with gr.Tabs():
            with gr.Tab("首页"):
                gr.Markdown("## 从平面扫描到联合恢复\n面向曲面几何变形、阴影、反光和曝光不均的课程实验平台。算法保留可见信息并报告无法恢复的区域，不生成缺失文字。\n\n**四种模式**：普通扫描、曲面展平、多帧融合、联合恢复。\n\n**快速开始**：选择对应页面，上传自制文档照片，确认帧顺序与参考帧后运行。建议固定文档与手机，多帧之间只改变照明。默认仅在本机 `127.0.0.1` 提供服务，上传内容不写入项目目录，临时副本在处理结束后删除。")
            with gr.Tab("普通扫描"):
                gr.Markdown("原有灰度扫描 `app.scan_one()` 与统一彩色 Standard Scan 分开提供。")
                standard_file = gr.File(label="上传一张图片", file_count="single", file_types=["image"])
                standard_btn = gr.Button("开始扫描", variant="primary")
            with gr.Tab("曲面展平"):
                dewarp_file = gr.File(label="上传一张弯曲文档", file_count="single", file_types=["image"])
                dewarp_method = gr.Radio(["traditional", "model"], value="traditional", label="展平算法")
                dewarp_btn = gr.Button("展平", variant="primary")
            with gr.Tab("多帧融合"):
                fusion_files = gr.File(label="按顺序上传同一页的2至8张照片", file_count="multiple", file_types=["image"])
                fusion_method = gr.Radio(["average", "median", "weighted"], value="weighted", label="融合方法", info="weighted 为冻结的 M4.1 自适应鲁棒融合")
                fusion_ref = gr.Number(value=1, precision=0, label="参考帧编号（从1开始）")
                fusion_btn = gr.Button("配准并融合", variant="primary")
            with gr.Tab("联合恢复"):
                joint_files = gr.File(label="按顺序上传同一曲面文档的2至8张照片", file_count="multiple", file_types=["image"])
                with gr.Row():
                    joint_fusion = gr.Radio(["weighted", "average", "median"], value="weighted", label="融合方法")
                    joint_dewarp = gr.Radio(["traditional", "model"], value="model", label="展平方法")
                    joint_order = gr.Radio(["BA", "AB"], value="BA", label="处理顺序", info="BA先融合后展平，AB先展平后融合")
                joint_ref = gr.Number(value=1, precision=0, label="参考帧编号（从1开始）")
                with gr.Accordion("高级参数", open=False):
                    long_side = gr.Slider(120, 2400, value=1200, step=40, label="工作长边")
                    shrink = gr.Slider(0.5, 1.5, value=1.0, step=0.05, label="UVDoc shrink（仅模型）")
                    with gr.Row():
                        out_width = gr.Number(value=0, precision=0, label="输出宽度（0为自动）")
                        out_height = gr.Number(value=0, precision=0, label="输出高度（0为自动）")
                    rotate = gr.Checkbox(label="整组旋转180°")
                display = gr.Radio(["原色恢复", "增强结果"], value="原色恢复", label="主预览版本")
                ocr = gr.Radio(["不执行", "识别原色结果", "识别增强结果"], value="不执行", label="可选 OCR")
                joint_btn = gr.Button("开始联合恢复", variant="primary")
            with gr.Tab("实验评估"):
                gr.Markdown("""## 可复核的代表性结果

| 实验 | 观测 | 范围与限制 |
|---|---|---|
| M5 T02 阴影 | 背景起伏 63.1→13.1，左右亮度差 48→5，色度差 8.41→2.61 | 指定六张样图的既有基准 |
| M7 UVDoc 网格修复 | 规则网格复测零面积单元 7564→0，受影响像素 9208→0 | 规则网格复测，不代表每张真实模型输入 |
| M5 OCR | 五组原色整页 CER：原始首帧 20.66%，平均 15.12%，中值 17.21%，weighted 16.20% | 该独立真实集，平均融合结果最低；不能外推为普遍结论 |
| M7 E06 | 20/20 联合实拍调用有输出，均为 LOCAL_RISK | 每次采用5帧；J05共同遮挡仍无法恢复 |

### 失败案例与解释

共同遮挡可能不触发风险掩膜。自动找边拒识、传统展平失败和 OCR 误差均保留在对应实验报告中。未提供的测量不会在页面中补造。完整数据及方法见仓库 `experiments/fusion/m5_final_evaluation`、`m7_integration`。""")

        with gr.Row():
            clear = gr.Button("清空结果")
        status = gr.Markdown("等待上传图片。")
        with gr.Row():
            raw_view = gr.Image(label="原色恢复", interactive=False)
            enhanced_view = gr.Image(label="增强结果", interactive=False)
            selected_view = gr.Image(label="主结果", interactive=False)
        with gr.Row():
            fusion_view = gr.Image(label="融合中间图", interactive=False)
            grid_view = gr.Image(label="反向网格坐标可视化（色相=x，亮度=y）", interactive=False)
            valid_view = gr.Image(label="几何有效掩膜（白=有效）", interactive=False)
            unreliable_view = gr.Image(label="不可靠区域掩膜（白=风险）", interactive=False)
            uncertain_view = gr.Image(label="不确定区域掩膜（未提供时为空）", interactive=False)
        weights_view = gr.Gallery(label="融合权重热力图", columns=4, height=220)
        rejected = gr.Code(label="逐帧拒绝原因", language="json")
        diagnostics = gr.Code(label="诊断摘要（不含上传路径）", language="json")
        with gr.Row():
            raw_download = gr.File(label="下载原色 PNG")
            enhanced_download = gr.File(label="下载增强 PNG")
            valid_download = gr.File(label="下载有效掩膜")
            unreliable_download = gr.File(label="下载不可靠掩膜")
            uncertain_download = gr.File(label="下载不确定掩膜")
            json_download = gr.File(label="下载诊断 JSON")
        with gr.Row():
            ocr_text = gr.Textbox(label="OCR 识别文字（无真值时不计算 CER）", lines=6)
            ocr_download = gr.File(label="下载 OCR TXT")
        gr.Markdown("Paper-Scan · 本机实验系统 · 风险掩膜是诊断提示，不构成恢复正确性保证。")

        outputs = [status, raw_view, enhanced_view, selected_view, fusion_view, grid_view, valid_view,
                   unreliable_view, uncertain_view, weights_view, rejected, diagnostics,
                   raw_download, enhanced_download, valid_download, unreliable_download,
                   uncertain_download, json_download, ocr_text, ocr_download]
        # Bind explicit functions so optional UI controls cannot retain stale values across modes.
        standard_btn.click(lambda f: _render(f, "legacy", "weighted", "traditional", "BA", 1, 1200, 1.0, 0, 0, False, "原色恢复", False), standard_file, outputs)
        dewarp_btn.click(lambda f, d: _render(f, "dewarp", "weighted", d, "BA", 1, 1200, 1.0, 0, 0, False, "原色恢复", "不执行"), [dewarp_file, dewarp_method], outputs)
        fusion_btn.click(lambda f, m, r: _render(f, "fusion", m, "traditional", "BA", r, 1200, 1.0, 0, 0, False, "原色恢复", False), [fusion_files, fusion_method, fusion_ref], outputs)
        joint_btn.click(lambda f, fm, dm, o, r, ls, sh, w, h, rot, disp, oc: _render(f, "joint", fm, dm, o, r, ls, sh, w, h, rot, disp, oc), [joint_files, joint_fusion, joint_dewarp, joint_order, joint_ref, long_side, shrink, out_width, out_height, rotate, display, ocr], outputs, concurrency_limit=1)
        clear.click(lambda: ("已清空。", *([None] * 18)), outputs=outputs)
    return demo


if __name__ == "__main__":
    build_app().queue(default_concurrency_limit=1, max_size=8).launch(server_name="127.0.0.1", server_port=7860, share=False, max_file_size="15mb", show_error=False, theme=gr.themes.Soft(primary_hue="blue"), css=CSS)
