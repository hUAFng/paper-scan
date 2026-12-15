"""Single-factor experiments. All comparisons start after frozen M2 alignment."""

from time import perf_counter

import cv2 as cv
import numpy as np

from core.fusion.illumination import ramp, smooth
from core.fusion.quality import evaluate
from core.fusion.weights import FACTORS, normalize
from experiments.fusion.m2_baseline.run import ROI, crop, panel, save

from .common import aligned, assess, dump, folder, gray, group


def local(x):
    return cv.boxFilter(x, -1, (17, 17))


def residual(a):
    g = gray(a).astype(np.float32)
    return g - cv.GaussianBlur(g, (0, 0), 2)


def structure(images, masks):
    ref = residual(images[0])
    power = local(ref**2)
    out = []
    for a, m in zip(images, masks):
        r = residual(a)
        q = local(r * r)
        corr = local(ref * r) / np.sqrt(power * q + 1)
        safe = cv.erode((m & masks[0]).astype("uint8"), np.ones((27, 27), np.uint8))
        out.append(
            np.exp(
                -3
                * ramp(0.96 - corr, 0, 0.50)
                * ramp(np.minimum(q, power), 9, 64)
                * safe
            )
        )
    return out


def scene(maps):
    paper = ramp(np.maximum.reduce([d["background"] for d in maps]), 135, 205)
    glare = np.maximum.reduce([d["glare_confidence"] for d in maps])
    return [
        np.exp(
            -4 * (0.22 + 0.78 * paper) * (1 - 0.85 * glare) * d["shadow_confidence"]
            - 5 * d["glare_confidence"]
            - 2 * (0.5 + 0.5 * paper) * d["texture_loss"]
        )
        * d["exposure"]
        for d in maps
    ]


def filtered(a, x, m, mode):
    if mode == "bilateral":
        # Use Gaussian fallback wherever the 7x7 neighbourhood contains padding.
        ok = cv.erode(m.astype("uint8"), np.ones((7, 7), np.uint8))
        return np.where(ok, cv.bilateralFilter(x, 7, 0.15, 2), smooth(x, m, 2))
    if mode == "guided":

        def box(z):
            return cv.boxFilter(z, -1, (7, 7))

        g = gray(a).astype(np.float32) / 255
        mu = box(g)
        mean = box(x)
        slope = (box(g * x) - mu * mean) / (box(g * g) - mu * mu + 0.0025)
        y = box(slope) * g + box(mean - mu * slope)
        ok = cv.erode(m.astype("uint8"), np.ones((13, 13), np.uint8))
        return np.where(ok, np.clip(y, 0, 1), smooth(x, m, 2))
    return smooth(x, m, 2)


def fuse(images, masks, maps, mode, rel=None):
    raw = (
        scene(maps)
        if mode.startswith("scene")
        else [
            np.prod(
                [d[k] for k in FACTORS if not (mode == "simple" and k == "exposure")],
                axis=0,
            )
            for d in maps
        ]
    )
    if rel is not None:
        raw = [x * r for x, r in zip(raw, rel)]
    weights, _ = normalize(
        [filtered(a, x * m, m, mode) for a, x, m in zip(images, raw, masks)], masks
    )
    y = sum(
        cv.multiply(a, cv.merge([w] * 3), dtype=cv.CV_32F)
        for a, w in zip(images, weights)
    )
    return np.rint(y).clip(0, 255).astype(np.uint8), weights


def refine(images, masks):
    ref = residual(images[0])
    h, w = ref.shape
    frames = [images[0]]
    flags = [masks[0]]
    log = []
    for a, m in zip(images[1:], masks[1:]):
        ok = cv.erode((m & masks[0]).astype("uint8"), np.ones((27, 27), np.uint8))
        src = residual(a)
        try:
            _, T = cv.findTransformECC(
                ref,
                src,
                np.eye(2, 3, dtype="float32"),
                cv.MOTION_TRANSLATION,
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 12, 1e-4),
                ok,
                3,
            )
        except cv.error:
            frames.append(a)
            flags.append(m)
            log.append({"accepted": False, "reason": "ECC failed"})
            continue

        def warp(x, T=T):
            return cv.warpAffine(
                x, T, (w, h), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )

        b = warp(a)

        def score(r):
            return local(r * ref) / np.sqrt(local(r * r) * local(ref * ref) + 1)

        gain = score(residual(b)) - score(src)
        region = (ok > 0) & (local(ref * ref) > 64)
        improvement = float(gain[region].mean()) if region.any() else 0.0
        take = bool(
            np.linalg.norm(T[:, 2]) < 1.5
            and improvement > 0.005
            and region.mean() > 0.03
        )
        frames.append(b if take else a)
        flags.append(warp(m.astype("float32")) >= 1 if take else m)
        log.append({"accepted": take, "delta": T[:, 2].tolist(), "gain": improvement})
    return frames, flags, log


def run(j, root):
    a, m, ids = aligned(j)
    dest = root / group(j)
    dest.mkdir()
    maps = evaluate(a, m)
    t = perf_counter()
    rel = structure(a, m)
    log = {"structure_ms": 1000 * (perf_counter() - t)}
    for i, x in zip(ids, rel):
        save(dest / f"structure_{i + 1}.png", np.rint(x * 255).astype("uint8"))
    t = perf_counter()
    b, n, info = refine(a, m)
    log.update(ecc_decisions=info, ecc_ms=1000 * (perf_counter() - t))
    edited = any(x["accepted"] for x in info)
    revised = evaluate(b, n) if edited else maps
    tiles = []
    edge = cv.Canny(gray(a[0]), 50, 130) > 0
    roi = ROI[j]
    for name in [
        "fixed",
        "structure",
        "ecc",
        "joint",
        "simple",
        "scene",
        "scene_structure",
        "bilateral",
        "guided",
    ]:
        t = perf_counter()
        images, flags, quality = (
            (b, n, revised) if name in ("ecc", "joint") else (a, m, maps)
        )
        confidence = (
            structure(b, n) if name == "joint" else rel if "structure" in name else None
        )
        y, weights = fuse(images, flags, quality, name, confidence)
        ms = 1000 * (perf_counter() - t)
        if name == "fixed":
            base = y
        variation = (
            sum(
                cv.magnitude(cv.Sobel(x, -1, 1, 0), cv.Sobel(x, -1, 0, 1))
                for x in weights
            )
            / 8
        )
        delta = cv.absdiff(
            cv.cvtColor(y, cv.COLOR_BGR2Lab), cv.cvtColor(base, cv.COLOR_BGR2Lab)
        )
        log[name] = {
            **assess(y, j, a[0]),
            "ms": ms,
            "edge_variation": variation[edge].mean(),
            "flat_variation": variation[~edge].mean(),
            "chroma_delta": delta[:, :, 1:].mean(),
            "p99": np.percentile(variation, 99),
        }
        save(dest / (name + ".png"), y)
        for k, x in zip(ids, weights):
            save(dest / f"{name}_{k + 1}.png", np.rint(255 * x).astype("uint8"))
        tiles.append((name, crop(y, roi)))
    panel(dest / "comparison.png", tiles, 500, 230)
    panel(
        dest / "refinement.png",
        [
            (f"{i + 1} {label}", crop(cv.addWeighted(a[0], 0.5, x, 0.5, 0), roi))
            for i, pair in enumerate(zip(a, b))
            if i
            for label, x in zip(("before", "after"), pair)
        ],
        510,
        180,
        2,
    )
    dump(dest / "variants.json", log)
    print(j, info, flush=True)


if __name__ == "__main__":
    root = folder("variants")
    for j in (1, 5, 4, 3, 2):
        run(j, root)
