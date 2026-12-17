# 本地证据索引

所有路径相对本目录。runs 仅在本机保存。每次运行新建目录，不覆盖此前实验。

|位置|内容|
|---|---|
|runs/preflight-20261217-010051-787|原件副本、SHA-256 清单|
|runs/audit-20261217-010127-183859|输入清单、sheet.jpg，末两列为曲面与平整参考|
|runs/validation-20261217-010552-919911|M6 复测、规则网格、三个版本六图对照和退出码|
|runs/synthetic-20261217-010653-880598|S01–S08 合成页、原生扫描、方法对照、results.csv 和 results.json|
|runs/real-20261217-010411-095625|J01–J05 实拍对照、scores.csv、scores.json、ocr_config.json、estimated_hidden.png|
|runs/benchmark-20261217-011931-607282|四个独立工作进程的冷启动和五次热运行、runs.csv、median_min_max.json|
|runs/accept-20261217-011056-718|单元测试、自检、Ruff 与 main 对照日志|

各组 JPG 按行依次为 A、B、Ctrad、Cmodel、Davg、Dmed、D、Etrad、Emodel、Ftrad、Fmodel。空位供排版。失败格显示状态。子目录按组和方法组织，raw.png 与 enh.png 是增强前后图。overlay.png 蓝色为几何无效，红色为不可靠，黄色为不确定；重叠时按蓝、红、黄优先。独立掩膜为 0/255 PNG。gridN.npy 是第 N 个原始索引对应的反向网格，BA 使用融合锚点索引。supportN.png 是传播后的有效源。diagnostics.json 保存配准、网格、拒绝原因，row.json 保存方法状态。原始文字识别框和真值仅供本地评价。

重点查看 J01 的倒置校正和透视拒绝、J04 的反光与阴影、J05 的遮挡和透视裁切、S07_shape 的传统展平失败、S08_partial 的中间帧淘汰。
