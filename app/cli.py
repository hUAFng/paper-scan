"""paper-scan 命令行入口：参数解析与调度。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import IMAGE_SUFFIXES, build_meta, iter_inputs, save_result, scan_one

PRODUCT_DIR = Path("runs") / "product"


class _UsageError(Exception):
    """用法错误：main 捕获后统一返回退出码 2。"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paper-scan", description="扫描并校正纸质文档图片")
    parser.add_argument("path", type=Path, help="单张图片，或图片所在目录（只处理前 5 张）")
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="不弹窗，结果写到 runs/product/<stem>/result.png",
    )
    return parser


def _validate(target: Path) -> tuple[list[Path], int, bool]:
    if not target.exists():
        print(f"错误：路径不存在：{target}", file=sys.stderr)
        raise _UsageError
    if target.is_file():
        if target.suffix.lower() not in IMAGE_SUFFIXES:
            print(f"错误：不是图片文件：{target}", file=sys.stderr)
            raise _UsageError
        return [target], 0, False
    if target.is_dir():
        try:
            files, ignored = iter_inputs(target)
        except (FileNotFoundError, ValueError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            raise _UsageError
        return files, ignored, True
    print(f"错误：既不是图片也不是目录：{target}", file=sys.stderr)
    raise _UsageError


def _run_no_gui(files: list[Path], ignored: int) -> int:
    if ignored > 0:
        print(f"ignored={ignored}", flush=True)
        print(f"已忽略 {ignored} 张", flush=True)

    skipped = 0
    for path in files:
        img, info = scan_one(path)
        if img is None:
            skipped += 1
            print(f"skip={path} reason={info.get('error', 'io')}", flush=True)
            print(f"跳过 {path.name}：{info.get('error_detail', '处理失败')}", flush=True)
            continue

        meta = build_meta(path, img, info)
        try:
            save_result(img, PRODUCT_DIR / path.stem / "result.png", meta)
        except Exception as exc:
            skipped += 1
            print(f"skip={path} reason=io", flush=True)
            print(f"跳过 {path.name}：写盘失败：{exc}", flush=True)
            continue

        print(
            f"ok={path} md5={meta['md5']} shape={img.shape[0]}x{img.shape[1]}",
            flush=True,
        )
    return 1 if skipped else 0


def _run_gui(files: list[Path], ignored: int, is_dir: bool) -> int:
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ModuleNotFoundError:
        # PySide6 是可选的桌面依赖，纯算法环境（--no-gui、CI）不装它也正常。
        print(
            '需要 PySide6 才能弹窗看图：pip install -e ".[desktop]"；'
            "或者加 --no-gui 直接跑批处理。",
            file=sys.stderr,
        )
        return 2

    from .viewer import show_ignored, show_result, show_skip

    app = QApplication.instance() or QApplication([])  # noqa: F841 —— 必须持有引用
    if ignored > 0:
        show_ignored(ignored)

    skipped = 0
    for path in files:
        img, info = scan_one(path)
        if img is None:
            skipped += 1
            show_skip(path, info.get("error_detail", "处理失败"))
            continue
        meta = build_meta(path, img, info)
        show_result(img, meta, path.name)

    if is_dir and files and skipped == len(files):
        QMessageBox.information(None, "完成", "本批全部失败，已跳过。")
    return 1 if skipped else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        files, ignored, is_dir = _validate(args.path)
    except _UsageError:
        return 2

    if args.no_gui:
        return _run_no_gui(files, ignored)
    return _run_gui(files, ignored, is_dir)


if __name__ == "__main__":
    sys.exit(main())
