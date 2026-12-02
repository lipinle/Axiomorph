#!/usr/bin/env python3
"""Render Axiomorph stable and nightly compatibility icons from the canonical SVG.

Stable and Nightly are rendered by this same generator. Every frame is rendered at its own size; nothing is upscaled.

Needs one vector renderer: `resvg` (what icons.sh uses), else a headless Chrome
(`chrome-headless-shell` or `chromium`/`google-chrome`) drawing the SVG on a transparent page at
device scale 1. The `.ico` and `.icns` containers are written here so the set needs no macOS.

Usage: packaging/nightly-icons.py [--renderer auto|resvg|chrome] [--check]

--check verifies the committed files still match assets/app-icon/nightly-provenance.json and that
each PNG/ICO/ICNS member has the size its slot says, without rendering anything.
"""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
ICONS = ROOT / "assets" / "app-icon"
SVG = ICONS / "gridcraft-nightly.svg"
CANONICAL = ROOT / "packaging/linux/io.github.lipinle.axiomorph.svg"
HICOLOR = (16, 24, 32, 48, 64, 128, 256, 512)
SCALABLE = ICONS / "hicolor/scalable/apps/ai.storyteller.gridcraft.svg"
# The macOS tile is the canonical 128-square viewBox widened so the body fills 824 of 1024 px.
MAC_VIEWBOX = 'viewBox="-15.534 -15.534 159.068 159.068"'
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
# The ICNS slots iconutil writes, and macOS still reads.
ICNS_SLOTS = (
    ("icp4", 16), ("icp5", 32), ("ic11", 32), ("icp6", 64), ("ic12", 64), ("ic07", 128),
    ("ic08", 256), ("ic13", 256), ("ic09", 512), ("ic14", 512), ("ic10", 1024),
)
MAC_PNG_SIZES = (16, 32, 64, 128, 256, 512, 1024)
CHROME_NAMES = ("chrome-headless-shell", "chromium", "chromium-browser", "google-chrome", "google-chrome-stable")


def die(message):
    raise SystemExit(f"nightly-icons: {message}")


def renderer_argv(kind):
    if kind in ("auto", "resvg"):
        found = shutil.which("resvg")
        if found:
            return ("resvg", found)
        if kind == "resvg":
            die("resvg not found (brew install resvg / cargo install resvg)")
    for name in CHROME_NAMES:
        found = shutil.which(name)
        if found:
            return ("chrome", found)
    die("no vector renderer found: install resvg, or a headless Chrome")


def render_resvg(resvg, svg_text, size, out):
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "icon.svg"
        source.write_text(svg_text)
        subprocess.run([resvg, "-w", str(size), "-h", str(size), str(source), str(out)], check=True, stdin=subprocess.DEVNULL)


def render_chrome(chrome, svg_text, size, out):
    # The SVG's width/height attributes fix the document size; the page is exactly that.
    start = svg_text.index("<svg")
    end = svg_text.index(">", start)
    tag = svg_text[start:end]
    for attribute in (' width="512"', ' height="512"'):
        tag = tag.replace(attribute, "")
    tag = f'{tag} width="{size}" height="{size}"'
    page = (
        "<!doctype html><html><head><meta charset=\"utf-8\"><style>"
        "html,body{margin:0;padding:0;background:transparent;overflow:hidden}svg{display:block}"
        "</style></head><body>"
        + svg_text[:start] + tag + svg_text[end:]
        + "</body></html>"
    )
    with tempfile.TemporaryDirectory() as work:
        document = Path(work) / "icon.html"
        document.write_text(page)
        subprocess.run(
            [chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
             "--default-background-color=00000000", "--force-device-scale-factor=1",
             f"--window-size={size},{size}", f"--screenshot={out}", document.as_uri()],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


def png_size(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        die("renderer wrote something that is not a PNG")
    return struct.unpack(">II", data[16:24])


def has_alpha(data):
    # IHDR colour type 6 is RGBA; a renderer that dropped alpha would flatten the padding.
    return data[25] == 6


def pack_ico(pngs):
    body = bytearray(struct.pack("<HHH", 0, 1, len(pngs)))
    offset = 6 + 16 * len(pngs)
    for data in pngs:
        width, height = png_size(data)
        if width != height or width > 256:
            die(f"ico frames must be square and at most 256 px, got {width}x{height}")
        body += struct.pack("<BBBBHHII", 0 if width == 256 else width, 0 if width == 256 else width, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    for data in pngs:
        body += data
    return bytes(body)


def pack_icns(members):
    body = bytearray()
    for kind, data in members:
        body += kind.encode("ascii") + struct.pack(">I", len(data) + 8) + data
    return b"icns" + struct.pack(">I", len(body) + 8) + bytes(body)


def mac_svg(svg_text):
    if 'viewBox="0 0 128 128"' not in svg_text:
        die("gridcraft-nightly.svg must keep the canonical 0 0 128 128 viewBox")
    return svg_text.replace('viewBox="0 0 128 128"', MAC_VIEWBOX)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


STABLE_PNGS = {"gridcraft-1024.png": 1024, "gridcraft-macos-512.png": 512,
               **{f"hicolor/{n}x{n}/apps/ai.storyteller.gridcraft.png": n for n in HICOLOR}}
STABLE_FILES = (*STABLE_PNGS, "gridcraft.ico", "gridcraft.icns")
NIGHT_FILES = ("gridcraft-nightly.png", "gridcraft-nightly-1024.png", "gridcraft-nightly.ico", "gridcraft-nightly.icns")


def render_all(kind):
    renderer, program = renderer_argv(kind)
    canonical = CANONICAL.read_text()
    nightly = canonical.replace('fill="#111b30" stroke="#3b4c70"', 'fill="#0b1324" stroke="#3b4c70"')
    if nightly == canonical:
        die("canonical tile colour not found")
    (ICONS / "gridcraft.svg").write_text(canonical)
    SCALABLE.write_text(canonical)
    SVG.write_text(nightly)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        def draw(source, size, name):
            path = work / name
            (render_resvg if renderer == "resvg" else render_chrome)(program, source, size, path)
            data = path.read_bytes()
            if png_size(data) != (size, size) or not has_alpha(data):
                die(f"wrong dimensions or alpha: {name}")
            return data
        for prefix, source, extra in (("gridcraft", canonical, {*HICOLOR, 1024}),
                                      ("gridcraft-nightly", nightly, {256})):
            tile = {n: draw(source, n, f"{prefix}-{n}.png") for n in sorted(set(ICO_SIZES) | extra)}
            mac = {n: draw(mac_svg(source), n, f"{prefix}-mac-{n}.png") for n in MAC_PNG_SIZES}
            (ICONS / f"{prefix}.ico").write_bytes(pack_ico([tile[n] for n in ICO_SIZES]))
            (ICONS / f"{prefix}.icns").write_bytes(pack_icns([(slot, mac[n]) for slot, n in ICNS_SLOTS]))
            if prefix == "gridcraft":
                (ICONS / "gridcraft-1024.png").write_bytes(tile[1024])
                (ICONS / "gridcraft-macos-512.png").write_bytes(mac[512])
                for n in HICOLOR:
                    (ICONS / f"hicolor/{n}x{n}/apps/ai.storyteller.gridcraft.png").write_bytes(tile[n])
            else:
                (ICONS / "gridcraft-nightly.png").write_bytes(tile[256])
                (ICONS / "gridcraft-nightly-1024.png").write_bytes(mac[1024])
    write_provenance(renderer)


def write_provenance(renderer):
    inputs = (CANONICAL, ICONS / "gridcraft.svg", SVG, SCALABLE)
    provenance = {
        "title": "Axiomorph stable and nightly compatibility icons",
        "author": "Axiomorph contributors", "license": "MIT OR Apache-2.0",
        "inputs": [{"path": str(p.relative_to(ROOT)), "sha256": digest(p)} for p in inputs],
        "method": {"kind": "vector render", "renderer": renderer, "generator": "packaging/nightly-icons.py"},
        "outputs": {name: digest(ICONS / name) for name in NIGHT_FILES},
        "stable_outputs": {name: digest(ICONS / name) for name in STABLE_FILES},
        "ico_frame_sizes": list(ICO_SIZES), "icns_png_slots": dict(ICNS_SLOTS),
    }
    (ICONS / "nightly-provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def verify_png(data, size):
    if png_size(data) != (size, size):
        die(f"wrong PNG dimensions: {size}")
    pos, stream = 8, bytearray()
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos+4])[0]
        end = pos + length + 12
        if end > len(data):
            die("truncated PNG")
        part = data[pos+4:end-4]
        if zlib.crc32(part) != struct.unpack(">I", data[end-4:end])[0]:
            die("PNG CRC mismatch")
        if part[:4] == b"IDAT":
            stream.extend(part[4:])
        if part[:4] == b"IEND":
            if end != len(data) or not stream:
                die("incomplete PNG")
            decoder = zlib.decompressobj()
            limit = (size * 8 + 1) * size
            raw = decoder.decompress(stream, limit + 1)
            if len(raw) > limit or not decoder.eof or decoder.unused_data:
                die("invalid PNG stream")
            return
        pos = end
    die("missing PNG end")


def verify_ico(data):
    if struct.unpack("<HHH", data[:6]) != (0, 1, len(ICO_SIZES)):
        die("ICO header mismatch")
    for i, n in enumerate(ICO_SIZES):
        w, h, _, _, _, _, length, off = struct.unpack("<BBBBHHII", data[6+i*16:22+i*16])
        if (w or 256, h or 256) != (n, n) or off < 6+16*len(ICO_SIZES) or off+length > len(data):
            die("ICO frame mismatch")
        verify_png(data[off:off+length], n)


def verify_icns(data):
    if data[:4] != b"icns" or struct.unpack(">I", data[4:8])[0] != len(data):
        die("ICNS header mismatch")
    pos, found, slots = 8, set(), dict(ICNS_SLOTS)
    while pos < len(data):
        kind = data[pos:pos+4].decode("ascii")
        length = struct.unpack(">I", data[pos+4:pos+8])[0]
        if kind in found or kind not in slots or length < 8 or pos+length > len(data):
            die("ICNS slot mismatch")
        verify_png(data[pos+8:pos+length], slots[kind])
        found.add(kind)
        pos += length
    if found != set(slots):
        die("ICNS slots missing")


def check():
    p = json.loads((ICONS / "nightly-provenance.json").read_text())
    outputs = p["outputs"] | p["stable_outputs"]
    if set(outputs) != set(STABLE_FILES) | set(NIGHT_FILES):
        die("provenance file set mismatch")
    for item in p["inputs"]:
        if digest(ROOT / item["path"]) != item["sha256"]:
            die(f"input hash mismatch: {item['path']}")
    for name, expected in outputs.items():
        if digest(ICONS / name) != expected:
            die(f"output hash mismatch: {name}")
    for name, n in (STABLE_PNGS | {"gridcraft-nightly.png": 256, "gridcraft-nightly-1024.png": 1024}).items():
        verify_png((ICONS / name).read_bytes(), n)
    for prefix in ("gridcraft", "gridcraft-nightly"):
        verify_ico((ICONS / f"{prefix}.ico").read_bytes())
        verify_icns((ICONS / f"{prefix}.icns").read_bytes())
    print("Axiomorph compatibility icon hashes and frames verified")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", choices=("auto", "resvg", "chrome"), default="auto")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        return check()
    render_all(args.renderer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
