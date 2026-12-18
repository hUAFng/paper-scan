# M8.1 网页完善与部署前验收报告

执行日期：2026-12-17（中国标准时间）
分支：feature/web
基线：6f10e9d669b122bf45b0bceacff3697b57101dc8

## 已完成

- 修复 Gradio 清空回调输出数量错误。共享结果 25 个组件，普通扫描、曲面展平、多帧融合分别使用本页输出并支持清空。
- 上传入口使用 Gradio `type="binary"`，后端拒绝服务器路径、路径穿越式输入、损坏图片、动画/多页图片、超大文件和超大像素数。
- OCR 只接受三个明确枚举。关闭 OCR 时不导入 RapidOCR。
- 参数验证拒绝非法枚举、非有限数、非整数编号/尺寸、负数、过大输出和不匹配尺寸。
- 权重热图统一 0–1 色标。原始帧编号、参考帧、接纳帧和实际质量诊断会展示。
- 风险图区分几何无效、不可靠和不确定区域，保留共同遮挡不可恢复声明。
- 通过 `concurrency_id=paper-scan-heavy-recovery` 和 `concurrency_limit=1` 绑定四个重型入口。
- 临时上传副本在任务结束清理，输出按任务目录保存并支持过期清理。Gradio `delete_cache=(3600,1800)` 已配置。

## 实测浏览器结果

本机 Gradio 6.33.1，地址 127.0.0.1。六个页面均可切换。

- 灰度普通扫描：成功，1_shadow.jpg 输出 938×1211，页面显示原图、原色结果、增强结果和下载。
- 彩色透视：对同一张样图明确返回 DETECTION_FAILED，没有用灰度结果冒充成功。
- traditional 展平：成功，状态 LOCAL_RISK，输出 900×1200。
- UVDoc model 展平：成功，输出 900×1200。
- average、median、weighted：均成功。参考帧 2 生效，原始帧编号和质量图可见。
- 清空：普通扫描和多帧融合实际点击后状态、图像、画廊和下载均清空。
- 融合 PNG 下载：实际下载到本机 Downloads\\fusion.png。
- 诊断 JSON 链接已生成。浏览器自动下载等待超时，未将其记为已下载。

## 最终复测

新增三类 CC0 合成实时示例。联合回调 BA/AB 和两种 OCR 实测均可生成结果，浏览器点击首页联合示例返回 LOCAL_RISK。窄屏首页横向溢出修复见 WEB_SCREENSHOTS.md。M5 七方法、T02、M7 E06、规则格修复、文字行残差及 J02 耗时分别取自 M5_EVALUATION_REPORT、JOINT_EXPERIMENT_REPORT 和 GRID_VALIDATION_REPORT。质量图只使用实际诊断。没有独立 Huber 图。

python -m pytest 为 339 passed，6 条既有 NumPy 警告。python -m core.quad --self-check 为 4/4。python -m pip check 正常。python -m ruff check . 保留 20 项历史问题，网页、验收代码及专项测试 Ruff 通过。app.scan_one 六图仅 1_grid 拒识，1_shadow、1_shant、1_shant_avg_light、20261117-2034_raw、2_pair_lite 的 MD5 前缀依次为 86b111aa7ff5、7d7ee6b37381、0ce3592dbb5d、b6f368b4e96b、9fc8b7a6495a。

仅适合本机演示。参见 WEB_BROWSER_TEST_REPORT、WEB_SECURITY_REPORT、WEB_PERFORMANCE_REPORT 和 DEPLOYMENT_GUIDE。跨会话授权、硬超时、并发峰值、缓存全生命周期和 Linux 部署未验收。无公网服务和费用。
