"""Aggregate only nontextual metrics and annotate risk/weight evidence locally."""

import cv2 as cv
import numpy as np

from experiments.fusion.m2_baseline.run import panel

from .common import GROUPS, METHODS, dump, latest, load, new
from .geometry import rectify


def physical(g, dest):
    d = latest("images") / g
    geo = latest("geometry") / g
    geom = load(geo / "geometry.json")
    H = np.asarray(geom["01"]["H"])
    images = np.stack(
        [rectify(cv.imread(str(d / f"aligned{i}.png")), H) for i in range(5)]
    )
    grays = np.stack([cv.cvtColor(x, cv.COLOR_BGR2GRAY) for x in images])
    weights = np.stack(
        [
            rectify(cv.imread(str(d / f"G_{i}_weight.png"), -1), H) / 65535
            for i in range(5)
        ]
    )
    crops = np.s_[:, 100:1250, 125:835]
    high = grays[crops] >= 245
    white = high.any(0)
    shadow = grays[crops].max(0).astype("f") - grays[crops].min(0) > 50
    new_obs = {
        "bright_samples": int(high.sum()),
        "bright_unique": int(white.sum()),
        "all_bright": int(high.all(0).sum()),
        "variable_fraction": shadow.mean(),
        "mean_bright_weight": float(weights[crops][high].mean())
        if high.any()
        else None,
    }
    figures = []
    with np.load(d / "quality.npz") as q:
        for i, a in enumerate(images):
            s = rectify(q[f"{i}_shadow"], H)
            f = rectify(q[f"{i}_glare"], H)
            hot = grays[i] >= 245
            area = np.zeros_like(hot)
            area[100:1250, 125:835] = True
            hot &= area
            if hot.any():
                new_obs[f"frame{i + 1}"] = {
                    "high": int(hot.sum()),
                    "shadow_factor": float(s[hot].mean()),
                    "glare_factor": float(f[hot].mean()),
                    "final_weight": float(weights[i][hot].mean()),
                }
            figures.append((str(i + 1), a[365:695, 135:820]))
    panel(dest / f"{g}_sources.png", figures, 535, 255, 3)
    dump(dest / f"{g}.json", new_obs)
    print(g, new_obs["bright_samples"], new_obs["mean_bright_weight"])
    return new_obs


def make():
    out = new("stats")
    scores = load(latest("cer") / "summary.json")
    visuals = {g: load(latest("visual") / g / "metrics.json") for g in GROUPS}
    parts = []

    def table(title, heads, rows):
        parts.extend(
            [
                "## " + title,
                "",
                "|" + "|".join(heads.split()) + "|",
                "|" + "---|" * len(heads.split()),
            ]
        )
        parts.extend("|" + "|".join(str(x) for x in r) + "|" for r in rows)
        parts.append("")

    keys = METHODS + "R"

    def cer(affix, g, r="page"):
        return [f"{100 * scores[f'{affix}/{g}/{k}/{r}']['cer']:.2f}" for k in keys]

    for track in ("raw", "enh"):
        table(
            track + " 整页 CER（%）",
            "单位 A B C D E F G R",
            [
                [g, *cer(track, g)]
                for g in [*GROUPS, "DOC_TEST_01", "DOC_TEST_02", "all"]
            ],
        )
    table(
        "原色整页编辑统计",
        "方法 S D I 总错误 N",
        [
            [
                k,
                *[
                    scores[f"raw/all/{k}/page"][s]
                    for s in ("S", "D", "I", "errors", "N")
                ],
            ]
            for k in keys
        ],
    )
    reg = [
        ("all", x)
        for x in ["titles", "body", "caption", "table_titles", "table", "numbers"]
    ] + [
        ("T02", "shadow"),
        ("T03", "glare"),
        ("T04", "shadow"),
        ("T04", "mixed_glare"),
        ("T05", "hidden"),
        ("T05", "visible"),
    ]
    table(
        "分区 CER（%，跨框字符位置为估算）",
        "区域 N A B C D E F G R",
        [
            [g + "-" + r, scores[f"raw/{g}/A/{r}"]["N"], *cer("raw", g, r)]
            for g, r in reg
        ],
    )
    rows = [
        [
            g,
            *[
                load(latest("cer") / g / (k + ".json"))["numbers"]["matches"]
                for k in keys
            ],
        ]
        for g in GROUPS
    ]
    table(
        "数字单元格完全匹配数（每组 13 格）",
        "分组 A B C D E F G R",
        rows + [["合计", *np.sum([r[1:] for r in rows], axis=0)]],
    )
    table(
        "统一页坐标诊断",
        "组 方法 起伏 对比 边缘F1 高亮% 横线支持率 图示色差 阴影差",
        [
            [
                g,
                k,
                *[
                    round(v[t] * (100 if t == "high" else 1), 4)
                    for t in [
                        "spread",
                        "contrast",
                        "edge",
                        "high",
                        "table_support",
                        "figure_chroma_gap",
                        "shadow_gap",
                    ]
                ],
            ]
            for g in GROUPS
            for k in keys
            for v in [visuals[g][k]]
        ],
    )
    table(
        "推荐帧专项",
        "组 推荐输入 默认错误 推荐错误",
        [
            [
                g,
                1 + load(latest("images") / g / "selection.json")["index"],
                *[scores[f"raw/{g}/{k}/page"]["errors"] for k in "GR"],
            ]
            for g in GROUPS
        ],
    )
    rows = []
    for k in METHODS:
        runs = load(latest("bench") / k / "trials.json")[1:]
        totals = [x["end"] for x in runs]
        rows.append(
            [
                k,
                *[
                    round(float(np.median([x[t] for x in runs])), 3)
                    if t in runs[0]
                    else "—"
                    for t in (
                        "read",
                        "registration",
                        "blend",
                        "enhance",
                        "total",
                        "map",
                        "ocr",
                        "end",
                    )
                ],
                round(min(totals), 3),
                round(max(totals), 3),
                round(max(x["rss"] for x in runs), 1),
            ]
        )
    table(
        "T02 串行性能（秒，峰值为 MiB）",
        "方法 读入 配准 融合 增强 图像合计 映射 OCR 总计 最小 最大 峰值",
        rows,
    )
    rows = []
    for g in GROUPS:
        data = physical(g, out)
        regs = load(latest("images") / g / "G.json")["reg"][1:]
        z = load(latest("geometry") / g / "geometry.json")["reference"]
        ref = visuals[g]["reference"]
        rows.append(
            [
                g,
                round(max(r["shift"] for r in regs), 2),
                round(max(r["error"] for r in regs), 2),
                z["inliers"],
                round(z["p90"], 2),
                round(ref["lap"], 1),
                round(100 * ref["high"], 4),
                data["bright_samples"],
                data["all_bright"],
                round(data["mean_bright_weight"], 3) if data["bright_samples"] else "—",
            ]
        )
    table(
        "参考照片与互补观测检查",
        "组 最大位移 最大均误差 参考内点 P90 清晰度 参考高亮% 高亮样本 全帧高亮 高亮样本均权重",
        rows,
    )
    (out / "tables.md").write_text("\n".join(parts), encoding="utf8")


if __name__ == "__main__":
    make()
