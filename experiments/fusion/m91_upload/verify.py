"""Loopback-only matrix. Never send real documents to a remote host."""

import base64
import io
import itertools
import json
import sys
from pathlib import Path

import httpx
from PIL import Image

URL = "http://127.0.0.1:7891/restore"


def matrix():
    yield "fusion", "weighted", "traditional", "BA"
    for f in ["average", "median"]:
        yield "fusion", f, "traditional", "BA"
    for d in ["traditional", "model"]:
        yield "dewarp", "weighted", d, "BA"
        for f, o in itertools.product(["weighted", "average", "median"], ["BA", "AB"]):
            yield "joint", f, d, o


def send(files, mode, f, d, o):
    response = httpx.post(
        URL,
        params={
            "source": "upload" if files else "demo",
            "mode": mode,
            "fusion": f,
            "dewarp": d,
            "order": o,
        },
        headers={
            "Content-Type": "application/octet-stream",
            "X-Frame-Sizes": ",".join(str(len(x)) for x in files),
        },
        content=b"".join(files),
        timeout=150,
        trust_env=False,
    )
    r = response.json()
    if r.get("ok"):
        for name in ["original", "raw", "enhanced", "overlay"]:
            with Image.open(io.BytesIO(base64.b64decode(r[name].split(",")[1]))) as im:
                im.verify()
    record = [
        len(files),
        mode,
        f,
        d,
        o,
        r["status"],
        r.get("seconds"),
        r.get("cpu"),
        len(r.get("more", [])),
        r.get("accepted"),
        r.get("rejected"),
    ]
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return r.get("ok", False)


if __name__ == "__main__":
    photos = [
        x.read_bytes() for x in sorted(Path("data/joint/J02/inputs").glob("*.jpg"))
    ]
    assert len(photos) == 5
    good = True
    for real in [True, False]:
        for mode, f, d, o in matrix():
            if real and mode == "joint" and f != "weighted":
                continue
            n = 1 if mode == "dewarp" else 3
            good &= send(photos[:n] if real else [], mode, f, d, o)
    good &= send(photos, "joint", "weighted", "model", "AB")
    good &= send(photos[:2], "fusion", "average", "traditional", "BA")
    sys.exit(int(not good))
