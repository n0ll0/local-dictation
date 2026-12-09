"""Generate the tray icons from the app's own blob painter.

Pure stdlib + numpy (no Pillow): each state is rasterised by the same
`blob_rgba` function the on-screen overlay uses, encoded as PNG by zlib, and
packed into a multi-size .ico (PNG payload inside an .ico is supported since
Vista). The tray icon and the overlay blob are therefore literally the same
shape - one visual language, not two.

    python design/make_icon.py

Writes appicon.ico plus one .ico per active state next to dictate.py.
"""
from __future__ import annotations

import os
import struct
import sys
import zlib

import numpy as np

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP_DIR)

from feedback import TINTS, blob_rgba  # noqa: E402

SIZES = [16, 20, 24, 32, 48, 64, 128, 256]

# state -> (icon file stem, energy, spin, tooltip)
STATES = {
    "idle":         ("appicon",      0.30, 0.0,
                     "Local dictation - idle, waiting for Ctrl+Alt+T"),
    "listening":    ("appicon-listening", 0.75, 0.0,
                     "Local dictation - listening"),
    "thinking":     ("appicon-thinking",  0.55, 0.9,
                     "Local dictation - transcribing"),
    "unloaded_idle":("appicon-unloaded",   0.20, 0.0,
                     "Local dictation - model unloaded"),
}


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


def encode_png(rgba: np.ndarray) -> bytes:
    """Encode straight-alpha RGBA8 to PNG bytes (stdlib zlib only)."""
    h, w = rgba.shape[:2]
    raw = bytearray()
    for row in rgba:
        raw.append(0)                      # filter type 0 (None)
        raw.extend(row.tobytes())
    return (b"\x89PNG\r\n\x1a\n"
            + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + _png_chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + _png_chunk(b"IEND", b""))


def blob_rgba_straight(size: int, energy: float, spin: float,
                       tint) -> np.ndarray:
    """blob_rgba gives premultiplied BGRA (what UpdateLayeredWindow wants).

    A PNG inside an .ico carries straight alpha, so unpremultiply on the way
    out; otherwise the edges go dark where the blob is most transparent.
    """
    premul = blob_rgba(size, energy, 0.0, spin, tint)
    a = premul[..., 3].astype(np.float32) / 255.0
    rgb = np.where(a[..., None] > 0,
                   premul[..., :3].astype(np.float32) / np.maximum(a[..., None], 1e-6),
                   0.0)
    out = np.empty((size, size, 4), dtype=np.uint8)
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[..., 3] = premul[..., 3]
    return out


def build_ico(images: list[np.ndarray]) -> bytes:
    """Pack RGBA frames into an .ico whose entries carry PNG payloads."""
    payloads = [encode_png(im) for im in images]
    out = bytearray(struct.pack("<HHH", 0, 1, len(payloads)))
    offset = 6 + 16 * len(payloads)
    for im, data in zip(images, payloads):
        w, h = im.shape[1], im.shape[0]
        out += struct.pack("<BBBBHHII",
                           0 if w >= 256 else w,
                           0 if h >= 256 else h,
                           0, 0, 1, 32, len(data), offset)
        offset += len(data)
    for data in payloads:
        out += data
    return bytes(out)


def main() -> None:
    for state, (stem, energy, spin, _tip) in STATES.items():
        # The unloaded state is drawn in gray instead of the app's purple,
        # so it reads as "not available" at a glance.
        if state == "unloaded_idle":
            tint = ((120.0, 120.0, 120.0), (160.0, 160.0, 160.0))
        else:
            tint = TINTS["hidden"] if state == "idle" else TINTS[state]
        frames = [blob_rgba_straight(s, energy, spin, tint) for s in SIZES]
        ico = build_ico(frames)
        path = os.path.join(APP_DIR, stem + ".ico")
        with open(path, "wb") as fh:
            fh.write(ico)
        print(f"wrote {path} ({len(ico)} bytes) state={state}")

    # the tooltips are consumed by feedback.py; keep them in sync here
    lines = [f'"{k}": "{v[3]}",' for k, v in STATES.items()]
    print("tooltips:")
    for line in lines:
        print("   " + line)


if __name__ == "__main__":
    main()
