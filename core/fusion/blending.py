import numpy as np


def blend(images, masks, method):
    """Equal geometric participation. For median this is not a linear model."""
    if method not in ("average", "median"):
        raise ValueError(method)
    count = np.sum(masks, axis=0, dtype=np.int32)
    valid = count > 0
    denom = np.maximum(count, 1)
    weights = [np.divide(m, denom, dtype=np.float32) for m in masks]
    out = np.zeros_like(images[0])
    # Bound temporary memory; 256 sorts after all valid uint8 channels.
    for y in range(0, len(out), 96):
        sl = slice(y, y + 96)
        stack = np.stack(
            [
                np.where(
                    m[sl, :, None],
                    a[sl].astype(np.uint16),
                    256 if method == "median" else 0,
                )
                for a, m in zip(images, masks, strict=True)
            ]
        )
        if method == "average":
            z = stack.sum(0, dtype=np.uint16) / denom[sl, :, None]
        else:
            stack.sort(axis=0)
            n = denom[sl][None, :, :, None]
            z = (
                np.take_along_axis(stack, (n - 1) // 2, axis=0)[0]
                + np.take_along_axis(stack, n // 2, axis=0)[0]
            ) / 2
        out[sl] = np.rint(z).clip(0, 255).astype(np.uint8)
    out[~valid] = 0
    return out, valid, weights
