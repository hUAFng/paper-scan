# Deployment readiness

- Python 3.13.5、Gradio 6.33.1、ONNX Runtime 1.32.0、OpenCV 5.1.0.95、NumPy 2.5.5。
- 本地默认 `127.0.0.1`，`share=False`，并发队列限制为1。
- UVDoc 权重仍遵循 `models/README.md`，不提交模型文件。
- 需要把本目录入口迁移到正式 `app/` 前，双方确认 AGENTS.md 的目录归属。
- Hugging Face Spaces 部署尚未执行，仍需确定 CPU 内存预算、权重缓存和超时策略。
