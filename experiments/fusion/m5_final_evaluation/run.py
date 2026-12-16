"""Run isolated immutable revisions on the same five inputs. Keep references separate."""

import importlib
import io
import subprocess
import sys
import zipfile
from time import perf_counter

import cv2 as cv
import numpy as np

from app import scan_one
from core.fusion.preprocessing import prepare
from core.scan import enhance_color
from experiments.fusion.m2_baseline.run import save
from experiments.fusion.m41_advanced.benchmark import peak

from .common import GROUPS, METHODS, SHA, dump, new, paths, recommendation

REVISIONS = {"m2": "262deeb", "m3": "f26a81b", "m4": "eaa5f5b", "m41": SHA}


def snapshots(out):
    root = out / "snapshots"
    sys.path.insert(0, str(root))
    apis = {}
    revs = {}
    for key, rev in REVISIONS.items():
        revs[key] = subprocess.check_output(["git", "rev-parse", rev]).decode().strip()
        buf = subprocess.check_output(
            ["git", "archive", "--format=zip", rev, "core/contracts.py", "core/fusion"]
        )
        with zipfile.ZipFile(io.BytesIO(buf)) as z:
            z.extractall(root / key)
        apis[key] = importlib.import_module(key + ".core.fusion").fuse_documents
    dump(out / "versions.json", revs)
    return apis


def calculate(group, key, api, idx=0):
    t = perf_counter()
    files = paths(group)
    if key == "B":
        y, info = scan_one(files[0])
        return (
            y,
            y,
            {
                "ok": y is not None,
                "scan": info,
                "total": perf_counter() - t,
                "peak": peak(),
            },
            None,
        )
    a, m, _ = prepare(files if key != "A" else files[:1], reference_index=idx)
    log = {"read": perf_counter() - t, "ref": idx, "ok": True}
    z = None
    y = a[0]
    if key != "A":
        ver = {"C": "m2", "D": "m2", "E": "m3", "F": "m4", "G": "m41", "R": "m41"}[key]
        method = {"C": "average", "D": "median"}.get(key, "weighted")
        z = api[ver](a, method=method, reference_index=idx, valid_masks=m)
        regs = z.diagnostics.get("registration", [])
        log.update(
            ok=z.success,
            message=z.message,
            indices=z.frame_indices,
            reg=regs,
            registration=sum(x["ms"] for x in regs) / 1000,
            blend=z.diagnostics.get("blend_ms", 0) / 1000,
            api=z.elapsed_ms / 1000,
        )
        y = z.image
    t1 = perf_counter()
    enhanced = enhance_color(y) if y is not None else None
    log.update(enhance=perf_counter() - t1, total=perf_counter() - t, peak=peak())
    return y, enhanced, log, z


def persist(d, key, y, enh, log, z):
    dump(d / (key + ".json"), log)
    if y is None:
        return
    save(d / (key + ".png"), y)
    save(d / (key + "_enh.png"), enh)
    if z is None:
        return
    save(d / (key + "_bad.png"), z.unreliable_mask.astype("uint8") * 255)
    save(d / (key + "_valid.png"), z.valid_mask.astype("uint8") * 255)
    for i, w in zip(z.frame_indices, z.weight_maps):
        save(d / f"{key}_{i}_weight.png", np.rint(w * 65535).astype("uint16"))
    if key == "G":
        save(d / "uncertain.png", z.diagnostics["uncertain_mask"].astype("uint8") * 255)
        for i, q, x in zip(z.frame_indices, z.diagnostics["quality"], z.aligned_images):
            save(d / f"aligned{i}.png", x)
            for k, v in q.items():
                val = np.clip(
                    v.astype("f")
                    * (
                        1
                        if k
                        in [
                            "background",
                            "brightness",
                            "contrast",
                            "score",
                            "background_gap",
                        ]
                        else 255
                    ),
                    0,
                    255,
                ).astype("uint8")
                save(d / f"{i}_{k}.png", cv.applyColorMap(val, cv.COLORMAP_TURBO))
        np.savez(
            d / "quality.npz",
            **{
                f"{i}_{k}": x
                for i, q in zip(z.frame_indices, z.diagnostics["quality"])
                for k, x in q.items()
            },
        )


def main():
    out = new("images")
    apis = snapshots(out)
    for group in GROUPS:
        d = out / group
        d.mkdir()
        a, m, _ = prepare(paths(group))
        scores = recommendation(a, m)
        idx = int(np.argmax(scores))
        dump(d / "selection.json", {"scores": scores, "index": idx})
        for k in METHODS + "R":
            y, enh, log, z = calculate(group, k, apis, idx if k == "R" else 0)
            persist(d, k, y, enh, log, z)
            print(
                group,
                k,
                log["ok"],
                log.get("indices"),
                round(log["total"], 2),
                flush=True,
            )
            del z


if __name__ == "__main__":
    main()
