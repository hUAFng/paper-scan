"""Read-only OOXML parser. One pass over interleaved paragraphs and physical cells."""

from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .common import DATA, GROUPS, dump, new, sha

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def parse(xml):
    doc = ET.fromstring(xml)

    def text(el):
        return "".join(t.text or "" for t in el.iter(W + "t"))

    blocks = []
    for i, node in enumerate(doc.find(W + "body")):
        if node.tag == W + "p":
            blocks.append(
                {
                    "index": i,
                    "kind": "paragraph",
                    "text": text(node),
                    "numbered": node.find(".//" + W + "numPr") is not None,
                }
            )
        elif node.tag == W + "tbl":
            rows = []
            for tr in node.findall(W + "tr"):
                row = []
                for cell in tr.findall(W + "tc"):
                    merge = cell.find(".//" + W + "vMerge")
                    row.append(
                        ""
                        if merge is not None and merge.get(W + "val") != "restart"
                        else text(cell)
                    )
                rows.append(row)
            blocks.append(
                {
                    "index": i,
                    "kind": "table",
                    "cells": rows,
                    "text": "\n".join("\t".join(r) for r in rows),
                }
            )
    return blocks, {
        k: len(list(doc.iter(W + k)))
        for k in [
            "drawing",
            "txbxContent",
            "instrText",
            "numPr",
            "br",
            "lastRenderedPageBreak",
            "vMerge",
            "gridSpan",
            "del",
            "ins",
        ]
    }


def main():
    root = new("truth")
    for group in GROUPS:
        p = DATA / group / "truth.docx"
        out = root / group
        out.mkdir()
        with ZipFile(p) as z:
            blocks, flags = parse(z.read("word/document.xml"))
            extras = [
                i
                for i in z.namelist()
                if i.startswith(("word/header", "word/footer", "word/media/"))
            ]
        candidate = "\n".join(b["text"] for b in blocks if b["text"])
        (out / "truth_extracted.txt").write_text(candidate, encoding="utf8")
        dump(
            out / "truth_regions.json",
            {"sha256": sha(p), "blocks": blocks, "flags": flags, "extras": extras},
        )
        (out / "truth_review.md").write_text(
            f"""# {group} 复核
一页。按正文顺序提取，三张表逐行从左至右。XML 统计 {flags}，独立部件 {extras}。
第 3 号块的自动编号在照片显示为 6.，评测时独立补录。第 11 号块的 8. 是正文，不改号。
图中纵排标识和电路字符没有正文编码，从主评价中剔除并单独保存图像。请核对标题编号、希腊字母、罗马数字、引号、表内单位、末行跨页引用及空格外的标点。
候选文件未替换原件。两种纸面同一内容，正式 CER 仍需人工逐字核实。""",
            encoding="utf8",
        )
        print(group, flags, len("".join(candidate.split())))


if __name__ == "__main__":
    main()
