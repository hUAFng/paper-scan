"""Exact discrete oracles independent of the vectorized implementation."""

import numpy as np

from experiments.fusion.m5_final_evaluation.common import dump

from .evidence import start
from .mask_propagation import propagate


def xy(h, w):
    return np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()


def scenarios():
    g = xy(7, 9)
    yield "identity_odd", g
    for dx, dy in [(1, 0), (-2, 0), (0, 1), (0, -2)]:
        yield f"shift_{dx}_{dy}", g + (np.float32([dx, dy]))
    yield "rotation90", np.rot90(g)
    yield "enlarge", xy(13, 17) / 2
    yield "reduce3", 3 * xy(2, 3) + 1
    yield "subpixel", g + np.float32([0.125, -0.5])


def verify(name, g, out=None):
    valid = np.ones((7, 9), bool)
    risk = np.zeros_like(valid)
    warning = risk.copy()
    valid[2, 3] = False
    risk[0, 0] = True
    warning[5, 8] = True
    gate = np.ones(g.shape[:2], bool)
    gate[0, -1] = False
    result = propagate(valid, risk, warning, g, gate)
    expected = np.zeros((*gate.shape, 4), bool)
    for i, j in np.ndindex(gate.shape):
        x, y = g[i, j]
        outside = not (0 <= x <= 8 and 0 <= y <= 6)
        if outside:
            expected[i, j] = False, True, False, True
            continue
        if name == "reduce3":
            box = np.s_[3 * i : 3 * i + 3, 3 * j : 3 * j + 3]
        else:
            box = np.s_[int(y) : int(np.ceil(y)) + 1, int(x) : int(np.ceil(x)) + 1]
        good = gate[i, j] and valid[box].all()
        expected[i, j] = good, not good or risk[box].any(), warning[box].any(), False
    actual = np.stack(list(vars(result).values()), axis=-1)
    np.testing.assert_array_equal(actual, expected)
    if out:
        np.savez_compressed(
            out / (name + ".npz"),
            grid=g,
            valid=valid,
            risk=risk,
            uncertain=warning,
            gate=gate,
            actual=actual,
            expected=expected,
        )
    return {
        "pixels": int(gate.size),
        "counts": actual.sum((0, 1)).tolist(),
        "mismatches": int((actual != expected).sum()),
    }


if __name__ == "__main__":
    out = start("synthetic")
    dump(out / "checks.json", {name: verify(name, g, out) for name, g in scenarios()})
