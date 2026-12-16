"""paper-scan 命令行入口：参数解析与调度。"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from . import IMAGE_SUFFIXES, MAX_FILES, build_meta, iter_inputs, save_result, scan_one

PRODUCT_DIR = Path("runs") / "product"
DEWARP_CHOICES = ("traditional", "model")


class _UsageError(Exception):
    """用法错误：main 捕获后统一返回退出码 2。"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paper-scan", description="扫描并校正纸质文档图片")
    parser.add_argument("path", type=Path, help="单张图片，或图片所在目录（只处理前 5 张）")
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="不弹窗，结果写到 runs/product/<stem>/result.png（可用 --out 改根目录）",
    )
    parser.add_argument(
        "--dewarp",
        choices=DEWARP_CHOICES,
        default=None,
        help="透视校正后、增强前加曲面展平：traditional 或 model（默认不加）",
    )
    parser.add_argument(
        "--shrink",
        type=float,
        default=1.0,
        help="仅 --dewarp model 有效：模型网格外扩系数，默认 1.0",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="--no-gui 的输出根目录，默认 runs/product",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="目录输入时处理全部图片（默认只处理前 5 张）",
    )
    return parser


def _check_options(args) -> bool:
    if args.out is not None and not args.no_gui:
        print("错误：--out 只和 --no-gui 一起用", file=sys.stderr)
        return False
    if args.dewarp != "model" and args.shrink != 1.0:
        print("错误：--shrink 只能和 --dewarp model 一起用", file=sys.stderr)
        return False
    if args.dewarp == "model" and (
        not math.isfinite(args.shrink) or args.shrink <= 0
    ):
        print(f"错误：--shrink 必须是正的有限数：{args.shrink}", file=sys.stderr)
        return False
    return True


def _validate(target: Path, all_files: bool = False) -> tuple[list[Path], int, bool]:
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
            files, ignored = iter_inputs(target, None if all_files else MAX_FILES)
        except (FileNotFoundError, ValueError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            raise _UsageError
        return files, ignored, True
    print(f"错误：既不是图片也不是目录：{target}", file=sys.stderr)
    raise _UsageError


def _run_no_gui(
    files: list[Path],
    ignored: int,
    *,
    out_dir: Path | None = None,
    dewarp: str | None = None,
    shrink: float = 1.0,
) -> int:
    if ignored > 0:
        print(f"ignored={ignored}", flush=True)
        print(f"已忽略 {ignored} 张", flush=True)

    out_root = PRODUCT_DIR if out_dir is None else out_dir
    skipped = 0
    for path in files:
        img, info = scan_one(path, dewarp=dewarp, shrink=shrink)
        if img is None:
            skipped += 1
            print(f"skip={path} reason={info.get('error', 'io')}", flush=True)
            print(f"跳过 {path.name}：{info.get('error_detail', '处理失败')}", flush=True)
            continue

        meta = build_meta(path, img, info)
        try:
            save_result(img, out_root / path.stem / "result.png", meta)
        except Exception as exc:
            skipped += 1
            print(f"skip={path} reason=io", flush=True)
            print(f"跳过 {path.name}：写盘失败：{exc}", flush=True)
            continue

        extra = f" dewarp={dewarp}" if dewarp else ""
        print(
            f"ok={path} md5={meta['md5']} shape={img.shape[0]}x{img.shape[1]}{extra}",
            flush=True,
        )
    return 1 if skipped else 0


def _run_gui(
    files: list[Path],
    ignored: int,
    is_dir: bool,
    *,
    dewarp: str | None = None,
    shrink: float = 1.0,
) -> int:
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
        img, info = scan_one(path, dewarp=dewarp, shrink=shrink)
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
    if not _check_options(args):
        return 2
    try:
        files, ignored, is_dir = _validate(args.path, args.all)
    except _UsageError:
        return 2

    if args.no_gui:
        return _run_no_gui(
            files, ignored, out_dir=args.out, dewarp=args.dewarp, shrink=args.shrink
        )
    return _run_gui(
        files, ignored, is_dir, dewarp=args.dewarp, shrink=args.shrink
    )


if __name__ == "__main__":
    sys.exit(main())
