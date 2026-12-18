"""Read-only image audit, always after the OCR lock."""

import csv

import cv2 as cv

from core.fusion.preprocessing import prepare
from experiments.fusion.m2_baseline.run import panel, save

from .common import DATA, GROUPS, dump, latest, new, paths, sha


def main():
    assert (latest("lock") / "evaluation_config.json").exists()
    dest = new("audit")
    rows = []
    manifest = {}
    for group in GROUPS:
        d = dest / group
        d.mkdir()
        pics = [*paths(group), DATA / group / "reference.jpg"]
        a, m, meta = prepare(pics)
        panels = []
        for im, b, source, p in zip(a, m, meta, pics, strict=True):
            g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            digest = sha(p)
            manifest[str(p)] = digest
            rows.append(
                [
                    group,
                    p.name,
                    digest,
                    p.stat().st_size,
                    *source["shape"],
                    source["exif"],
                    source["extra_clockwise"],
                    round(float(g[b].mean()), 3),
                    round(float((g[b] >= 245).mean()), 6),
                    round(float(cv.Laplacian(g, cv.CV_32F)[b].var()), 3),
                ]
            )
            panels.append((p.name, im))
            save(d / (p.stem + ".png"), im)
        p = DATA / group / "truth.docx"
        manifest[str(p)] = sha(p)
        dump(d / "geometry.json", meta)
        panel(d / "contact.jpg", panels, 335, 405, 3)
        print(group, [(x[4], x[5], x[7], x[8]) for x in rows[-6:]], flush=True)
    with (dest / "inventory.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "group",
                "name",
                "sha256",
                "bytes",
                "H",
                "W",
                "channels",
                "exif",
                "quarter_turn",
                "luminance",
                "high245",
                "laplacian",
            ]
        )
        w.writerows(rows)
    dump(dest / "sha256.json", manifest)
    dev = [
        (p.name, cv.imread(str(p / "aligned_1.png")))
        for p in sorted((dest.parents[2] / "m2_baseline/runs").glob("F00?_*"))
    ]
    panel(dest / "development.jpg", dev, 290, 350, 3)
    print(len({x[2] for x in rows}), len(manifest))


if __name__ == "__main__":
    main()
