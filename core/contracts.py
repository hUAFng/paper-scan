"""公共算法接口契约 —— PROJECT_PLAN §5 / §5.1 的可执行版本。

两个模块（dewarp / fusion）各自实现，共同返回这里定义的 dataclass，
测试用这里的 check_* / assert_* 校验。改契约 = 改本文件 + 升 CONTRACT_VERSION + 通知对方。

约定（摘自 §5 表格，勿擅自偏离）：
  图像      NumPy ndarray，H×W×3，BGR，uint8，0–255
  内部数值  推荐 float32；输出前转换回 uint8 并裁剪
  尺寸参数  (width, height)；数组 shape 是 (height, width, channels)
  坐标      左上原点，(x, y) = (列, 行)；四角沿用归一化 [0, 1]
  掩膜      H×W bool，True 表示对应语义成立
  变形网格  Hout×Wout×2 float32，最后一维为「输入像素 (x, y)」，即反向采样坐标
  耗时      elapsed_ms，毫秒
  失败      success=False + message + image=None，不伪造成功
  副作用    不原地修改调用方输入，不写死本机路径，不默认落盘

本模块只依赖 numpy，不导入 cv2 / Qt / torch —— §5.1 要求 CPU 基础模式可独立运行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# 契约版本。字段增删或语义变化都要升这里，并在提交说明里写清影响谁。
CONTRACT_VERSION = "1.0"

# 图像约定常量，供各模块引用，避免各自硬编码。
IMAGE_DTYPE = np.uint8
IMAGE_CHANNELS = 3
IMAGE_MIN = 0
IMAGE_MAX = 255
GRID_DTYPE = np.float32

NOT_IMPLEMENTED = "NOT_IMPLEMENTED"


class ContractError(ValueError):
    """输入或返回值不满足契约。契约违规一律抛它，不静默放过。"""


# ------------------------------------------------------------------ 结果对象


@dataclass
class DewarpResult:
    """dewarp_document() 的返回，字段对应 §5「曲面返回字段」。"""

    image: np.ndarray | None = None           # 展平后的彩色图；失败为 None
    grid: np.ndarray | None = None            # (Hout, Wout, 2) float32，输出 → 输入
    valid_mask: np.ndarray | None = None      # (Hout, Wout) bool
    success: bool = False
    message: str = ""
    elapsed_ms: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.success)


@dataclass
class FusionResult:
    """fuse_documents() 的返回，字段对应 §5「融合返回字段」。"""

    image: np.ndarray | None = None            # 参考帧坐标系下的融合图
    valid_mask: np.ndarray | None = None       # 至少存在一个几何有效来源
    unreliable_mask: np.ndarray | None = None  # 所有来源都不可靠；与 valid_mask 不是一回事
    aligned_images: list[np.ndarray] = field(default_factory=list)
    weight_maps: list[np.ndarray] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)  # 上面两个列表对应的原始帧号
    success: bool = False
    message: str = ""
    elapsed_ms: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.success)


# ------------------------------------------------------------------ 输入检查


def check_image(img: Any, name: str = "image") -> np.ndarray:
    """校验并原样返回图像，不做复制 —— 要不要 clone 由调用方决定。"""
    if not isinstance(img, np.ndarray):
        raise ContractError(f"{name} 必须是 np.ndarray，收到 {type(img).__name__}")
    if img.ndim != 3 or img.shape[2] != IMAGE_CHANNELS:
        raise ContractError(f"{name} 形状必须是 H×W×{IMAGE_CHANNELS}，收到 {img.shape}")
    if img.dtype != IMAGE_DTYPE:
        raise ContractError(f"{name} dtype 必须是 {np.dtype(IMAGE_DTYPE)}，收到 {img.dtype}")
    if img.size == 0:
        raise ContractError(f"{name} 是空数组")
    return img


def check_images(images: Any, name: str = "images", min_count: int = 1) -> list[np.ndarray]:
    """融合入口的帧列表检查。单张 ndarray 会被拒绝 —— 融合至少是一组帧。"""
    if isinstance(images, np.ndarray):
        raise ContractError(f"{name} 必须是图像列表，不能直接传单张 ndarray")
    seq = list(images)
    if len(seq) < min_count:
        raise ContractError(f"{name} 至少 {min_count} 张，收到 {len(seq)} 张")
    for i, item in enumerate(seq):
        check_image(item, f"{name}[{i}]")
    return seq


def check_mask(mask: Any, shape_hw: tuple[int, int], name: str = "valid_mask") -> np.ndarray:
    if not isinstance(mask, np.ndarray):
        raise ContractError(f"{name} 必须是 np.ndarray，收到 {type(mask).__name__}")
    if mask.dtype != np.bool_:
        raise ContractError(f"{name} dtype 必须是 bool，收到 {mask.dtype}")
    if tuple(mask.shape) != tuple(shape_hw):
        raise ContractError(f"{name} 形状必须是 {tuple(shape_hw)}，收到 {tuple(mask.shape)}")
    return mask


def check_grid(grid: Any, shape_hw: tuple[int, int], name: str = "grid") -> np.ndarray:
    if not isinstance(grid, np.ndarray):
        raise ContractError(f"{name} 必须是 np.ndarray，收到 {type(grid).__name__}")
    expect = (int(shape_hw[0]), int(shape_hw[1]), 2)
    if grid.shape != expect:
        raise ContractError(f"{name} 形状必须是 {expect}，收到 {grid.shape}")
    if grid.dtype != GRID_DTYPE:
        raise ContractError(f"{name} dtype 必须是 float32，收到 {grid.dtype}")
    if not np.isfinite(grid).all():
        raise ContractError(f"{name} 含 NaN 或 Inf —— 无效区域请用 valid_mask 表达")
    return grid


# ------------------------------------------------------------ 失败与占位返回


def failure(message: str, *, kind: str = "dewarp", diagnostics: dict | None = None,
            elapsed_ms: float = 0.0):
    """统一失败返回：success=False、message 非空、image=None。"""
    cls = DewarpResult if kind == "dewarp" else FusionResult
    return cls(image=None, success=False, message=str(message),
               elapsed_ms=float(elapsed_ms), diagnostics=dict(diagnostics or {}))


def not_implemented(method: str, *, kind: str = "dewarp", **diagnostics):
    """未实现的方法返回明确的 NOT_IMPLEMENTED 失败，不能返回假图（§5 末段）。"""
    return failure(f"{NOT_IMPLEMENTED}: method={method}", kind=kind,
                   diagnostics={"method": method, **diagnostics})


# ------------------------------------------------------------------ 结果检查


def assert_dewarp_result(result: Any) -> DewarpResult:
    """§5.1 第 1 条 + 「不伪造成功」。测试和联调都先用它过一遍。"""
    if not isinstance(result, DewarpResult):
        raise ContractError(f"dewarp 必须返回 DewarpResult，收到 {type(result).__name__}")
    if not result.success:
        if result.image is not None:
            raise ContractError("success=False 时 image 必须为 None（不得伪造成功）")
        if not result.message:
            raise ContractError("失败必须给 message，说明为什么失败")
        return result
    if result.image is None:
        raise ContractError("success=True 但 image 为 None")
    check_image(result.image, "result.image")
    h, w = result.image.shape[:2]
    if result.valid_mask is not None:
        check_mask(result.valid_mask, (h, w), "result.valid_mask")
    if result.grid is not None:
        check_grid(result.grid, (h, w), "result.grid")
    if result.elapsed_ms < 0:
        raise ContractError("elapsed_ms 不能为负")
    return result


def assert_fusion_result(result: Any) -> FusionResult:
    if not isinstance(result, FusionResult):
        raise ContractError(f"fusion 必须返回 FusionResult，收到 {type(result).__name__}")
    if not result.success:
        if result.image is not None:
            raise ContractError("success=False 时 image 必须为 None（不得伪造成功）")
        if not result.message:
            raise ContractError("失败必须给 message，说明为什么失败")
        return result
    if result.image is None:
        raise ContractError("success=True 但 image 为 None")
    check_image(result.image, "result.image")
    h, w = result.image.shape[:2]
    for name, mask in (("result.valid_mask", result.valid_mask),
                       ("result.unreliable_mask", result.unreliable_mask)):
        if mask is not None:
            check_mask(mask, (h, w), name)
    if len(result.aligned_images) != len(result.weight_maps):
        raise ContractError(
            f"aligned_images({len(result.aligned_images)}) 与 "
            f"weight_maps({len(result.weight_maps)}) 数量必须一致")
    for i, img in enumerate(result.aligned_images):
        check_image(img, f"result.aligned_images[{i}]")
        if img.shape[:2] != (h, w):
            raise ContractError(
                f"aligned_images[{i}] 尺寸 {img.shape[:2]} 与融合图 {(h, w)} 不一致")
    for i, wm in enumerate(result.weight_maps):
        if not isinstance(wm, np.ndarray) or wm.dtype != GRID_DTYPE:
            raise ContractError(f"weight_maps[{i}] 必须是 float32 ndarray")
        if wm.shape[:2] != (h, w):
            if wm.ndim == 2:
                raise ContractError(
                    f"weight_maps[{i}] 尺寸 {wm.shape} 与融合图 {(h, w)} 不一致")
    if result.frame_indices and len(result.frame_indices) != len(result.aligned_images):
        raise ContractError(
            f"frame_indices({len(result.frame_indices)}) 必须与对齐帧数 "
            f"({len(result.aligned_images)}) 一致")
    if result.elapsed_ms < 0:
        raise ContractError("elapsed_ms 不能为负")
    return result


# ------------------------------------------------------------------ 元信息


def contract_snapshot() -> dict[str, Any]:
    """把契约版本与关键常量记进实验日志，便于回溯某次结果用的哪版契约。"""
    return {
        "version": CONTRACT_VERSION,
        "image_dtype": np.dtype(IMAGE_DTYPE).name,
        "image_channels": IMAGE_CHANNELS,
        "image_range": [IMAGE_MIN, IMAGE_MAX],
        "grid_dtype": np.dtype(GRID_DTYPE).name,
    }
