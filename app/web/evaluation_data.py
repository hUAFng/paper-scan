"""Structured M5/M7 values used by the web evaluation page."""

EVALUATION_DATA = {
    "m5_raw_fullpage_cer_percent": {
        "dataset": "M5 independent real test set, 7 units, 2580 repeated-character observations",
        "limitation": "Five capture groups reuse the same printed text; alignment and occlusion boundaries have uncertainty.",
        "methods": [
            {"method": "首帧", "version": "baseline", "cer": 15.74},
            {"method": "原有扫描", "version": "baseline", "cer": 32.25},
            {"method": "平均融合", "version": "M2", "cer": 17.98},
            {"method": "中值融合", "version": "M2", "cer": 22.83},
            {"method": "M3", "version": "M3", "cer": 19.30},
            {"method": "M4", "version": "M4", "cer": 18.91},
            {"method": "M4.1", "version": "M4.1", "cer": 18.88},
        ],
    },
    "m7_e06_fullpage_cer_percent": {
        "dataset": "M7 E06, five capture groups and 55 method-group combinations, 53 images and two perspective rejections",
        "limitation": "Same printed text across groups; approximate OCR geometry and J05 occlusion boundary; geometry and photometric metrics are diagnostic estimates.",
        "methods": [
            {"method": "A", "raw": 20.66, "enhanced": 24.53},
            {"method": "B", "raw": 55.39, "enhanced": 58.76},
            {"method": "Ctrad", "raw": 21.59, "enhanced": 31.74},
            {"method": "Cmodel", "raw": 29.84, "enhanced": 37.17},
            {"method": "D 平均", "raw": 15.12, "enhanced": 22.21},
            {"method": "D 中值", "raw": 17.21, "enhanced": 22.13},
            {"method": "D weighted", "raw": 16.20, "enhanced": 25.08},
            {"method": "Etrad", "raw": 19.81, "enhanced": 24.77},
            {"method": "Emodel", "raw": 30.78, "enhanced": 34.46},
            {"method": "Ftrad", "raw": 24.11, "enhanced": 27.79},
            {"method": "Fmodel", "raw": 28.29, "enhanced": 27.21},
        ],
    },
    "m7_j02_ba_ab_performance": {
        "dataset": "M7 J02 first-frame anchor, five input frames, weighted fusion, shrink 1.0, serial per-method process; heat values after five warmups",
        "limitation": "Single capture group and five repeated hot runs, not an independent generalization or concurrency benchmark.",
        "methods": [
            {"method": "BA traditional", "hot_recovery_median_ms": 7706, "hot_end_to_end_median_ms": 10175, "peak_working_set_mib": 805.7},
            {"method": "AB traditional", "hot_recovery_median_ms": 6745, "hot_end_to_end_median_ms": 8094, "peak_working_set_mib": 874.9},
            {"method": "BA UVDoc", "hot_recovery_median_ms": 4389, "hot_end_to_end_median_ms": 5690, "peak_working_set_mib": 863.6},
            {"method": "AB UVDoc", "hot_recovery_median_ms": 6974, "hot_end_to_end_median_ms": 8195, "peak_working_set_mib": 934.2},
        ],
    },
}

EVALUATION_DATA["grid"] = [{"采样":"旧像素中心","误差":7.56755},{"采样":"端点对齐","误差":0.00001526}]
EVALUATION_DATA["lines"] = [{"路径": key, "残差": val} for key,val in zip(
    ["首帧","AB 传统","AB UVDoc","BA 传统","BA UVDoc"], [10.69,6.62,6.11,6.40,5.15])]
for name, record in EVALUATION_DATA.items():
    if isinstance(record,dict):
        record["source"] = ("m5_final_evaluation/M5_EVALUATION_REPORT.md" if name.startswith("m5")
                            else "m7_integration/JOINT_EXPERIMENT_REPORT.md")
