# 网页功能与后端约定（提案）

尚未修改 app/ 或部署服务。建议由双方确认后在独立集成分支连接 Gradio（可选 web 依赖）。前端只交付当前会话的上传 ID，服务端解析成受控临时文件，限制图片数、解码像素和请求时长，结束清理，禁止客户端指定本机路径。

|模式|输入和控制|调用|
|---|---|---|
|Standard Scan|一张，保留既有扫描行为|app.scan_one(path)，保留四角拒识原因|
|Dewarp|一张，traditional 或 model，可选输出宽高|规范化 BGR 后调用 dewarp_document，校验 DewarpResult，模型不可用时显示原因|
|Fusion|2–8 张，锚点，平均 average、中值 median、M4.1 weighted|prepare → fuse_documents，校验 FusionResult，按 frame_indices 关联输入|
|Joint Recovery|2–8 张，锚点，固定 weighted，选择展平方法|按 JOINT_PIPELINE_SPEC 执行，未集成前禁用正式入口|

## 拟议请求和响应

请求字段为 mode、input_ids（有序）、reference_index（从 0 起，UI 显示从 1 起）、fusion_method、dewarp_method、output_size（宽、高）。严格校验枚举、数量、索引、文件解码和输出尺寸预算，参考真值不提供上传槽。切换模式清空旧结果，输入顺序改变后重新确认锚点。

响应提供 success、status、message、partial、image_id、fusion_preview_id、mask_ids、frame_indices、registration、elapsed_ms、diagnostics。耗时由后端单调时钟实测，区分端到端、预处理、融合、展平、掩膜和增强，不把阶段相加当成端到端。诊断仅返回可序列化的摘要，去掉本机路径。配准成功数排除锚点，另列采用总数（含锚点）、拒绝数及逐帧原因。未执行阶段显示未运行。

上方预览缩略图和锚点，下方原图、融合中间图、最终图并排。不同坐标系并排比较，同坐标系才允许滑动叠加。显示有效轮廓、红色不可靠、黄色不确定及各自占比，可独立开关，图例区分无源和共同信息损失。平均和中值未提供不确定性时显示不可用。提供原分辨率结果 PNG、分离掩膜 PNG（0/255）、诊断 JSON 下载。展示层 RGB 转换只做一次。失败时清除最终图与下载，若有经验证的融合中间图，单独标明“仅融合，展平未完成”，不计为联合成功。
