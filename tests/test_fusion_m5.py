"""Test evaluators without accessing private documents or requiring OCR weights."""

import numpy as np
import pytest

from experiments.fusion.m5_final_evaluation.common import recommendation
from experiments.fusion.m5_final_evaluation.extract_truth import parse
from experiments.fusion.m5_final_evaluation.geometry import rectify
from experiments.fusion.m5_final_evaluation.ocr_eval import (
    distance,
    norm,
    numeric,
    occlusion,
    pool,
    recognized,
)


@pytest.mark.parametrize(
    ("s", "t", "ops"),
    [
        ("同步", "同步", (0, 0, 0)),
        ("新旧", "新图", (1, 0, 0)),
        ("ab", "a", (0, 1, 0)),
        ("ab", "cab", (0, 0, 1)),
        ("中文。", "中文.", (1, 0, 0)),
        ("A3", "a4", (2, 0, 0)),
        ("全角１", "全角1", (1, 0, 0)),
        ("文字", "", (0, 2, 0)),
        ("失败", None, (0, 2, 0)),
        ("", "x", (0, 0, 1)),
        ("", "", (0, 0, 0)),
        ("一\r\n二 三", "一二三", (0, 0, 0)),
        ("e\u0301", "é", (0, 0, 0)),
        ("體", "体", (1, 0, 0)),
    ],
)
def test_distance(s, t, ops):
    d = distance(s, t)
    assert (d["S"], d["D"], d["I"]) == ops
    assert d["cer"] == (sum(ops) / len(norm(s)) if s else None)


def test_pooled():
    assert pool([distance("a", "b"), distance("234", "234")])["cer"] == 0.25


def test_doc_order_merge_and_fields():
    blocks, flags = (
        parse("""<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
    <w:p><w:r><w:t>前</w:t><w:t>A</w:t></w:r></w:p>
    <w:tbl><w:tr><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr><w:p><w:r><w:t>1</w:t></w:r></w:p></w:tc></w:tr>
    <w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p><w:r><w:t>重复</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
    <w:p><w:pPr><w:numPr/></w:pPr><w:r><w:instrText>field</w:instrText><w:t>后</w:t></w:r></w:p>
    </w:body></w:document>""")
    )
    assert [norm(b["text"]) for b in blocks] == ["前A", "1", "后"]
    assert flags["instrText"] == 1 and flags["gridSpan"] == 1 and blocks[2]["numbered"]


def test_reading_order():
    boxes = [
        ([[x, 610], [x + 20, 610], [x + 20, 616], [x, 616]], t, 1.0)
        for x, t in [(320, "30"), (270, "0")]
    ]
    assert numeric(recognized(boxes))[:2] == ["0", "30"]


def test_masks_and_recommendation():
    m = occlusion()
    assert m[800, 500] and not m[100, 200]
    assert np.array_equal(rectify(m.astype("uint8"), np.eye(3), True), m)
    x = np.full((128, 128, 3), 100, np.uint8)
    s = recommendation([x, x], [np.ones(x.shape[:2], bool)] * 2)
    assert np.argmax(s) == 0
