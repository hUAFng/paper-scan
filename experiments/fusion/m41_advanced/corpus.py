"""Deterministic synthetic development and disjoint post-freeze tests."""

import cv2 as cv
import numpy as np

DEV = (419, 821)
TEST = (16057, 29741, 39113)


def cases(seed):
    rng = np.random.default_rng(seed)
    final = seed in TEST
    h, w = (207, 331) if final else (185, 307)
    y, x = np.indices((h, w))
    base = 221 + rng.normal(0, 1.4, (h, w)) + 5 * np.sin(x / 27 + y / 43)
    page = np.repeat(base.astype("uint8")[:, :, None], 3, axis=2)
    ink = np.zeros((h, w), np.uint8)
    for k in range(23, h - 4, 25 if final else 27):
        text = "".join(rng.choice(list("Wmg64Paz873Y" if final else "qKhTf3j975L"), 16))
        cv.putText(
            ink,
            text,
            (7, k),
            cv.FONT_HERSHEY_TRIPLEX if final else cv.FONT_HERSHEY_SIMPLEX,
            float(rng.uniform(0.47, 0.71)),
            255,
            1,
            cv.LINE_AA,
        )
    page = cv.subtract(page, cv.merge([np.uint8(ink * 0.78)] * 3))
    cx = int(rng.integers(w // 3, 2 * w // 3))
    u = x - cx
    v = y - h // 2
    patch = ((u + 0.23 * v) / 66) ** (4 if final else 2) + (v / 61) ** (
        4 if final else 2
    ) < 1
    for name in [
        *(f"dx{d}" for d in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)),
        "rotate",
        "project",
        "refblur",
        "refglare",
        "shadow",
        "glare",
        "mix",
        "motion",
        "color",
        "print",
        "hole",
        "clip",
        "blur",
        "gray",
        "border",
        "conflict",
        "clean",
    ]:
        truth = page.copy()
        chars = ink > 100
        if name in ("print", "color"):
            for i, c in enumerate(((39, 38, 146), (142, 62, 43), (16, 16, 16))):
                r = (x > 50 + i * 75) & (x < 100 + i * 75) & (y > 50) & (y < 130)
                truth[r] = c
                chars[r] = False
        frames = [truth.copy() for _ in range(3)]
        masks = [np.ones((h, w), bool) for _ in frames]
        loss = np.zeros((h, w), bool)
        for i, b in enumerate(frames):
            if i and name.startswith("dx"):
                frames[i] = cv.warpAffine(
                    truth,
                    np.float32([[1, 0, float(name[2:]) * (-1) ** i], [0, 1, 0]]),
                    (w, h),
                    borderMode=cv.BORDER_REFLECT,
                )
            if i and name in ("rotate", "project"):
                H = np.vstack(
                    [
                        cv.getRotationMatrix2D((cx, h / 2), 0.85 * (-1) ** i, 1),
                        [0, 0, 1],
                    ]
                )
                if name == "project":
                    H[2, 0] = 0.00003 * (-1) ** i
                b[patch] = cv.warpPerspective(
                    truth, H, (w, h), borderMode=cv.BORDER_REFLECT
                )[patch]
            if name == "refblur" and not i:
                b[:] = cv.GaussianBlur(b, (0, 0), 3)
            if name == "refglare" and not i:
                b[patch] = 255
            if name in ("glare", "shadow", "mix", "motion") and i < 2:
                p = np.roll(patch, 18 * i, axis=1)
                if name == "motion":
                    b[p] = cv.blur(b, (13 - 6 * i, 1))[p]
                elif name == "shadow" or (name == "mix" and not i):
                    b[p] = b[p] * 0.39
                else:
                    b[p] = 255
            if name == "color":
                b[:] = np.clip(
                    truth
                    * np.array([[1.08, 0.98, 0.89], [0.94, 1, 1.07], [1, 1, 1]][i]),
                    0,
                    255,
                )
            if name in ("hole", "clip", "blur", "gray", "border"):
                loss = patch.copy()
                if name == "hole":
                    masks[i][patch] = False
                    b[patch] = i * 115
                elif name == "blur":
                    b[patch] = cv.GaussianBlur(b, (0, 0), 3.8)[patch]
                else:
                    b[patch] = 255 if name == "clip" else 109
                    if name == "border":
                        b[
                            patch
                            & (
                                cv.erode(
                                    patch.astype("uint8"), np.ones((5, 5), np.uint8)
                                )
                                == 0
                            )
                        ] = 41
            if name == "conflict" and i == 2:
                b[patch] = np.roll(truth, 7, axis=1)[patch]
        yield name, truth, frames, masks, loss, chars
