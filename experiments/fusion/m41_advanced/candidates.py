"""Post-registration experiments. Never infer geometry from image quality."""

import cv2 as cv
import numpy as np

from core.fusion.illumination import ramp
from core.fusion.weights import combine, normalize
from experiments.fusion.m4_optimization.variants import local, refine, residual


def consensus(a, m, q, mode):
    # A complete 33-pixel footprint surrounds each 17-pixel correlation.
    safe = [cv.erode(x.astype("uint8"), np.ones((33, 33), np.uint8)) > 0 for x in m]
    r = [residual(x) * ok for x, ok in zip(a, safe)]
    power = [local(x * x) for x in r]

    # Isolated lighting steps lack repeated sign changes in both directions.
    def evidence(x, p, d, ok):
        bipolar = np.minimum(local((x > 4).astype("f")), local((x < -4).astype("f")))
        return (
            ok
            * ramp(p, 9, 64)
            * ramp(bipolar, 0.04, 0.14)
            * d["photometric_sharpness"]
            * d["glare"]
            * d["shadow"]
        )

    e = [evidence(*z) for z in zip(r, power, q, safe)]
    total = sum(e)
    center = sum(x * y for x, y in zip(r, e))
    if mode == "median":
        stack = np.sort(
            np.stack([np.where(ok, x, np.inf) for x, ok in zip(r, safe)]), axis=0
        )
        center = np.take_along_axis(
            stack, ((sum(t.astype(int) for t in safe)) // 2)[None], axis=0
        )[0]
        center = np.where(np.isfinite(center), center, 0)
    out = []

    def rho(x, y, p):
        return local(x * y) / np.sqrt(1 + p * local(y * y))

    for i, (x, p, rel, d) in enumerate(zip(r, power, e, q)):
        other = total - rel
        if mode == "pair":
            corr = sum(
                b * rho(x, y, p) for j, (b, y) in enumerate(zip(e, r)) if j != i
            ) / np.maximum(other, 0.001)
        else:
            y = (
                center
                if mode == "median"
                else (
                    (center - rel * x) / np.maximum(other, 0.001)
                    if mode == "loo"
                    else center / np.maximum(total, 0.001)
                )
            )
            corr = rho(x, y, p)
        trust = (
            ramp(other, 0.25, 1)
            * ramp(p, 9, 64)
            * safe[i]
            * (1 - 0.85 * ramp(rel - other, 0, 0.6))
        )
        # Skip neighborhoods with no peer texture, including mask boundaries.
        trust *= cv.erode((other > 0.10).astype("uint8"), np.ones((17, 17), np.uint8))
        s = np.exp(-3 * ramp(0.96 - corr, 0, 0.50) * trust)
        out.append(dict(d, structure=s, sharpness=s * d["photometric_sharpness"]))
    return combine(a, m, out)[:2], [v["structure"] for v in out]


def linear(a, w):
    return (
        np.rint(
            sum(
                cv.multiply(x, cv.merge([y] * 3), dtype=cv.CV_32F) for x, y in zip(a, w)
            )
        )
        .clip(0, 255)
        .astype("uint8")
    )


def robust(a, m, w, mode):
    # Order whole observations by luma; apply one index to all three channels.
    g = np.stack([cv.cvtColor(x, cv.COLOR_BGR2GRAY).astype("f") for x in a])
    order = np.argsort(g, axis=0, kind="stable")
    mass = np.take_along_axis(np.stack(w), order, axis=0)
    mid = np.argmax(np.cumsum(mass, axis=0) >= 0.5, axis=0)
    ix = np.take_along_axis(order, mid[None], axis=0)[0]
    if mode == "wmedian":
        raw = [(ix == i) * ok for i, ok in enumerate(m)]
    else:
        ref = np.take_along_axis(g, ix[None], axis=0)[0]
        err = np.abs(g - ref)
        if mode == "reject":
            raw = np.stack(w) / (1 + (err / 35) ** 2)
        else:
            huber = np.minimum(1, 20 / np.maximum(err, 1))
            if mode == "mix":
                # Large exposure spread or one dominant source favors M4.
                gate = (1 - ramp(np.sum(w * err, axis=0), 12, 50)) * (
                    1 - ramp(np.max(w, axis=0), 0.55, 0.9)
                )
                huber = 1 - gate * (1 - huber)
            raw = w * huber
    ww, _ = normalize(raw, m)
    return linear(a, ww), ww


def color(a, m, q, w):
    ok = [
        mask
        & (d["glare_confidence"] < 0.08)
        & (d["shadow_confidence"] < 0.12)
        & (d["score"] < 4)
        & (x.min(2) > 100)
        & (x.max(2) < 245)
        for x, mask, d in zip(a, m, q)
    ]
    anchor = int(np.argmax([x.sum() for x in ok]))
    ratios = []
    for x, b in zip(a, ok):
        support = b & ok[anchor]
        if support.sum() < max(100, 0.015 * b.size):
            ratios.append(None)
        else:
            ratios.append(
                np.median(a[anchor][support].astype("f") / x[support], axis=0)
            )
    target = (
        np.median([x for x in ratios if x is not None], axis=0)
        if any(x is not None for x in ratios)
        else np.ones(3)
    )
    gains = [
        np.ones(3) if x is None else np.clip(x / target, 0.90, 1.10) for x in ratios
    ]
    corrected = [cv.transform(x, np.diag(g)) for x, g in zip(a, gains)]
    return linear(corrected, w), [x.tolist() for x in gains]


def ecc(a, m, w, q, all_frames=False, source=None):
    # Reuse M4 ECC. Check geometric consistency independently with gradient directions.
    def gradients(x):
        g = cv.cvtColor(x, cv.COLOR_BGR2GRAY).astype("f")
        return cv.Sobel(g, -1, 1, 0), cv.Sobel(g, -1, 0, 1)

    gx, gy = gradients(a[0])
    mag = cv.magnitude(gx, gy)
    b = list(a)
    flags = list(m)
    logs = []
    for i in range(1, len(a)):
        x, y = gradients(a[i])
        valid = cv.erode((m[0] & m[i]).astype("uint8"), np.ones((33, 33), np.uint8)) > 0
        roi = valid & (mag > 45) & (q[0]["glare"] > 0.5) & (q[0]["texture_loss"] < 0.6)

        def score(dx, dy, roi=roi):
            z = (gx * dx + gy * dy) / (mag * np.maximum(cv.magnitude(dx, dy), 15) + 1)
            return float(z[roi].mean()) if roi.any() else 0.0

        s = score(x, y)
        mass = float(w[i][roi].mean()) if roi.any() else 0.0
        run = bool(
            all_frames or (roi.mean() > 0.015 and 0.25 < s < 0.90 and mass > 0.12)
        )
        row = {
            "index": i,
            "coverage": roi.mean(),
            "mass": mass,
            "gradient": s,
            "trigger": run,
            "take": False,
        }
        logs.append(row)
        if not run:
            continue
        images, masks, decision = refine([a[0], a[i]], [m[0], m[i]])
        row.update(decision[0])
        if not row["accepted"]:
            continue
        out, ok = images[1], masks[1]
        row["double_gain"] = score(*gradients(out)) - s
        if source is not None:
            raw, mask, H = source[i]
            T = np.eye(3)
            T[:2, 2] = -np.array(row["delta"])
            H = T @ H
            size = mag.shape[::-1]
            out = cv.warpPerspective(raw, H, size)
            ok = cv.warpPerspective(mask.astype("f"), H, size) >= 1
            row["candidate_H"] = H.tolist()
            row["resampling_mae"] = cv.absdiff(out, images[1])[ok & masks[1]].mean()
        row["gradient_gain"] = score(*gradients(out)) - s
        if row["gradient_gain"] > 0.002 and (ok & m[0]).sum() >= 0.5 * m[0].sum():
            out[~ok] = 0
            b[i], flags[i] = out, ok
            row["take"] = True
    return b, flags, logs
