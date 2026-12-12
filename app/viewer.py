"""paper-scan 的 PySide6 结果窗：结果图 + 「另存为」+「放弃」。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from . import save_result


def _ask_save_path(parent, suggested: str) -> Path | None:
    """模块级函数，便于 GUI 验收 monkeypatch；取消返回 None。"""
    path, _ = QFileDialog.getSaveFileName(parent, "另存为", suggested, "PNG 图片 (*.png)")
    return Path(path) if path else None


def _to_qimage(img: np.ndarray) -> QImage:
    if img.ndim == 2:
        h, w = img.shape
        qimg = QImage(img.data, w, h, int(img.strides[0]), QImage.Format_Grayscale8)
    elif img.ndim == 3 and img.shape[2] == 3:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format_RGB888)
    else:
        raise ValueError(f"不支持的图像形状：{img.shape}")
    # QImage 不拥有 numpy 内存，必须深拷贝，否则窗口重绘时花屏/崩溃。
    return qimg.copy()


class ResultWindow(QDialog):
    """只包含结果图、另存为、放弃三样东西的模态窗口。"""

    def __init__(self, img: np.ndarray, meta: dict, title: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.img = img
        self.meta = meta
        self.saved_path: Path | None = None

        self._label = QLabel(self)
        self._label.setAlignment(Qt.AlignCenter)
        pixmap = QPixmap.fromImage(_to_qimage(img))
        self._label.setPixmap(
            pixmap.scaled(QSize(1000, 800), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

        save_btn = QPushButton("另存为", self)
        discard_btn = QPushButton("放弃", self)
        save_btn.clicked.connect(self._on_save)
        discard_btn.clicked.connect(self.reject)

        buttons = QHBoxLayout()
        buttons.addWidget(save_btn)
        buttons.addWidget(discard_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self._label)
        layout.addLayout(buttons)

    def _suggested_path(self) -> str:
        src = Path(self.meta.get("input", "."))
        return str(src.parent / f"{src.stem}_scan.png")

    def _on_save(self) -> None:
        target = _ask_save_path(self, self._suggested_path())
        if target is None:          # 对话框取消：不关窗、不写文件
            return
        try:
            self.saved_path = save_result(self.img, target, self.meta)
        except Exception as exc:
            QMessageBox.warning(self, "保存失败", f"{target.name} 保存失败，已跳过：{exc}")
            return
        self.accept()


def show_result(img: np.ndarray, meta: dict, title: str) -> tuple[str, Path | None]:
    """模态显示结果。「另存为」成功 -> ('saved', png_path)；放弃/关窗 -> ('discard', None)。"""
    window = ResultWindow(img, meta, title)
    if window.exec() == QDialog.Accepted and window.saved_path is not None:
        return "saved", window.saved_path
    return "discard", None


def show_skip(path: Path, detail: str) -> None:
    """失败提示：文案含文件名、失败原因（detect 时含「找不到可信四角」）与「已跳过」。"""
    QMessageBox.warning(None, "跳过", f"{path.name}：{detail}\n已跳过")


def show_ignored(n: int) -> None:
    """目录批次超过 5 张时的提示。n <= 0 时调用方不调用。"""
    QMessageBox.information(None, "提示", f"已忽略 {n} 张")
