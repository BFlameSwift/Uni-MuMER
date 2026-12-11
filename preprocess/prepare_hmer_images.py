#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified image preprocessing CLI for Uni-MuMER HMER datasets.

Ports the dataset-specific image standardization steps used to construct the
Uni-MuMER training and evaluation image sets into reusable, path-agnostic
command-line subcommands:

- crohme-pkl       : Unpack CoMER CROHME images.pkl (binary black-bg) -> white-bg JPG
- invert           : Color-invert black-bg bitmaps (CROHME / MNE / CROHME2023) -> white-bg JPG
- hme100k          : Grayscale + fixed-height (H=120) resize + GRAY2RGB (CoMER convention)
- crohme2023-inkml : Render TC11 CROHME2023 InkML traces to white-bg JPG via matplotlib
- mathwriting-inkml: Render MathWriting InkML traces to white-bg RGB PNG via pycairo
                     (follows Google's official mathwriting_code_examples.ipynb)
"""

from __future__ import annotations

import argparse
import io
import math
import os
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, List, Tuple
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover

    def tqdm(iterable, **_kwargs):
        return iterable


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def iter_files(root: Path, exts: Tuple[str, ...]) -> List[Path]:
    files: List[Path] = []
    for dirpath, _, filenames in os.walk(root):
        for fname in sorted(filenames):
            if fname.lower().endswith(exts):
                files.append(Path(dirpath) / fname)
    return sorted(files)


# ---------------------------------------------------------------------------
# 1. CROHME images.pkl -> white-background JPG
# ---------------------------------------------------------------------------
def cmd_crohme_pkl(args: argparse.Namespace) -> None:
    """Unpack CoMER-format images.pkl (0/255 black-bg) to white-bg JPG."""
    import cv2
    import numpy as np
    from PIL import Image

    pkl_path = Path(args.pkl)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with pkl_path.open("rb") as f:
        images = pickle.load(f)

    keys = sorted(images.keys())
    if args.limit > 0:
        keys = keys[: args.limit]

    for key in tqdm(keys, desc="Unpacking CROHME pkl"):
        arr = images[key]
        stem = Path(str(key)).stem
        out_path = out_dir / f"{stem}.jpg"

        if args.exact_two_step:
            # Matches the original two-step pipeline byte-for-byte:
            # Step 1 (generate_jsonl.py): PIL.Image.fromarray(arr).save(*.jpg)
            # Step 2 (invert_image.ipynb): cv2.imread -> cv2.bitwise_not -> cv2.imwrite(*.jpg)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="JPEG")
            decoded = cv2.imdecode(
                np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_UNCHANGED
            )
            inverted = cv2.bitwise_not(decoded)
            cv2.imwrite(str(out_path), inverted)
        else:
            # Cleaner single-pass inversion (avoids double JPEG re-encoding)
            inverted = cv2.bitwise_not(np.asarray(arr, dtype=np.uint8))
            cv2.imwrite(str(out_path), inverted)

    print(f"Done: wrote {len(keys)} images to {out_dir}")


# ---------------------------------------------------------------------------
# 2. Black-bg bitmap -> White-bg JPG (CROHME / MNE / CROHME2023)
# ---------------------------------------------------------------------------
def cmd_invert(args: argparse.Namespace) -> None:
    """Invert black-background images to white-background JPG, preserving size."""
    import cv2

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    files = iter_files(input_dir, IMAGE_EXTS)
    if args.limit > 0:
        files = files[: args.limit]

    processed = 0
    for src in tqdm(files, desc="Inverting images"):
        rel = src.relative_to(input_dir)
        dst = (output_dir / rel).with_suffix(".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"[WARN] Failed to read: {src}")
            continue
        inverted = cv2.bitwise_not(img)
        cv2.imwrite(str(dst), inverted)
        processed += 1

    print(f"Done: inverted {processed}/{len(files)} images into {output_dir}")


# ---------------------------------------------------------------------------
# 3. HME100K fixed-height grayscale -> 3-channel RGB JPG (CoMER convention)
# ---------------------------------------------------------------------------
def cmd_hme100k(args: argparse.Namespace) -> None:
    """Convert raw HME100K images to grayscale, resize to fixed height, save RGB JPG."""
    import cv2

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gray_dir = Path(args.grayscale_dir) if args.grayscale_dir else None
    if gray_dir is not None:
        gray_dir.mkdir(parents=True, exist_ok=True)

    files = iter_files(input_dir, IMAGE_EXTS)
    if args.limit > 0:
        files = files[: args.limit]

    processed = 0
    for src in tqdm(files, desc=f"Processing HME100K (H={args.height})"):
        rel = src.relative_to(input_dir)
        img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        if img is None or img.shape[0] == 0:
            print(f"[WARN] Failed to read: {src}")
            continue

        scale_r = float(args.height) / float(img.shape[0])
        gray_resized = cv2.resize(
            img, None, fx=scale_r, fy=scale_r, interpolation=cv2.INTER_AREA
        )

        if gray_dir is not None:
            g_dst = gray_dir / rel
            g_dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(g_dst), gray_resized)

        rgb_img = cv2.cvtColor(gray_resized, cv2.COLOR_GRAY2RGB)
        dst = output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), rgb_img)
        processed += 1

    print(f"Done: processed {processed}/{len(files)} HME100K images into {output_dir}")


# ---------------------------------------------------------------------------
# 4. CROHME 2023 InkML -> matplotlib white-background JPG
# ---------------------------------------------------------------------------
def parse_crohme_inkml_traces(inkml_path: Path) -> List[List[Tuple[float, float]]]:
    tree = ET.parse(str(inkml_path))
    root = tree.getroot()
    ns = {"ink": "http://www.w3.org/2003/InkML"}
    trace_elems = root.findall(".//ink:trace", ns) or root.findall(".//trace")
    traces: List[List[Tuple[float, float]]] = []
    for elem in trace_elems:
        if not elem.text:
            continue
        pts = []
        for coord in elem.text.strip().split(","):
            parts = coord.strip().split()
            if len(parts) >= 2:
                pts.append((float(parts[0]), float(parts[1])))
        if pts:
            traces.append(pts)
    return traces


def cmd_crohme2023_inkml(args: argparse.Namespace) -> None:
    """Render official TC11 CROHME2023 InkML traces via matplotlib."""
    import cv2
    import matplotlib
    import numpy as np
    from PIL import Image

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    files = iter_files(input_dir, (".inkml",))
    if args.limit > 0:
        files = files[: args.limit]

    processed = 0
    for src in tqdm(files, desc="Rendering CROHME2023 InkML"):
        rel = src.relative_to(input_dir)
        dst = (output_dir / rel).with_suffix(".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)

        traces = parse_crohme_inkml_traces(src)
        if not traces:
            print(f"[WARN] No traces found in: {src}")
            continue

        fig = plt.figure(figsize=(args.fig_width, args.fig_height))
        ax = fig.add_subplot(111)
        for pts in traces:
            t = np.asarray(pts, dtype=np.float64)
            ax.plot(t[:, 0], -t[:, 1], color="black", linewidth=args.linewidth)
        ax.set_aspect("equal")
        ax.axis("off")

        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", dpi=args.dpi)
        plt.close(fig)
        buf.seek(0)

        gray = np.asarray(Image.open(buf).convert("L"), dtype=np.uint8)
        cv2.imwrite(str(dst), gray)
        processed += 1

    print(f"Done: rendered {processed}/{len(files)} CROHME2023 InkML files into {output_dir}")


# ---------------------------------------------------------------------------
# 5. MathWriting InkML -> pycairo white-background RGB PNG (official recipe)
# ---------------------------------------------------------------------------
def parse_mathwriting_inkml(inkml_path: Path) -> List[List[Tuple[float, float]]]:
    with inkml_path.open("r", encoding="utf-8") as f:
        root = ET.fromstring(f.read())
    strokes: List[List[Tuple[float, float]]] = []
    for element in root:
        tag_name = element.tag.split("}", 1)[-1]
        if tag_name == "trace" and element.text:
            pts: List[Tuple[float, float]] = []
            for point in element.text.strip().split(","):
                parts = point.strip().split()
                if len(parts) >= 2:
                    pts.append((float(parts[0]), float(parts[1])))
            if pts:
                strokes.append(pts)
    return strokes


def render_mathwriting_strokes(
    strokes: List[List[Tuple[float, float]]],
    *,
    margin: int = 10,
    stroke_width: float = 3.0,
    stroke_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    background_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Image.Image:
    """Render MathWriting strokes with pycairo (1 pixel per InkML unit).

    Adapted from Google's official MathWriting example notebook
    (Apache License 2.0): mathwriting_code_examples.ipynb.
    """
    import cairo
    from PIL import Image

    xs = [x for s in strokes for x, _ in s]
    ys = [y for s in strokes for _, y in s]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    width = max(1, int(xmax - xmin + 2 * margin))
    height = max(1, int(ymax - ymin + 2 * margin))

    shift_x = -xmin + margin
    shift_y = -ymin + margin

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)
    ctx.set_source_rgb(*background_color)
    ctx.paint()

    ctx.set_source_rgb(*stroke_color)
    ctx.set_line_width(stroke_width)
    ctx.set_line_cap(cairo.LineCap.ROUND)
    ctx.set_line_join(cairo.LineJoin.ROUND)

    for s in strokes:
        if len(s) == 1:
            ctx.arc(
                s[0][0] + shift_x,
                s[0][1] + shift_y,
                stroke_width / 2.0,
                0.0,
                2.0 * math.pi,
            )
            ctx.fill()
        else:
            ctx.move_to(s[0][0] + shift_x, s[0][1] + shift_y)
            for x, y in s[1:]:
                ctx.line_to(x + shift_x, y + shift_y)
            ctx.stroke()

    size = (surface.get_width(), surface.get_height())
    stride = surface.get_stride()
    with surface.get_data() as memory:
        return Image.frombuffer("RGB", size, memory.tobytes(), "raw", "BGRX", stride)


def cmd_mathwriting_inkml(args: argparse.Namespace) -> None:
    """Render official MathWriting InkML traces to RGB PNG via pycairo."""
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    files = iter_files(input_dir, (".inkml",))
    if args.limit > 0:
        files = files[: args.limit]

    processed = 0
    for src in tqdm(files, desc="Rendering MathWriting InkML"):
        rel = src.relative_to(input_dir)
        dst = (output_dir / rel).with_suffix(".png")
        dst.parent.mkdir(parents=True, exist_ok=True)

        strokes = parse_mathwriting_inkml(src)
        if not strokes:
            print(f"[WARN] No strokes found in: {src}")
            continue

        img = render_mathwriting_strokes(
            strokes, margin=args.margin, stroke_width=args.stroke_width
        )
        img.save(str(dst))
        processed += 1

    print(f"Done: rendered {processed}/{len(files)} MathWriting InkML files into {output_dir}")


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Uni-MuMER image preprocessing utilities for HMER datasets."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. crohme-pkl
    p_pkl = sub.add_parser(
        "crohme-pkl",
        help="Unpack CoMER CROHME images.pkl (black-bg binary) to white-bg JPG.",
    )
    p_pkl.add_argument("--pkl", required=True, help="Path to CoMER images.pkl")
    p_pkl.add_argument("--output-dir", required=True, help="Output directory for JPG images")
    p_pkl.add_argument(
        "--exact-two-step",
        action="store_true",
        help="Reproduce the exact two-step (PIL JPEG -> cv2 bitwise_not JPG) bytes of data.zip.",
    )
    p_pkl.add_argument("--limit", type=int, default=0, help="Optional max samples (0 = all)")
    p_pkl.set_defaults(func=cmd_crohme_pkl)

    # 2. invert
    p_inv = sub.add_parser(
        "invert",
        help="Invert black-background bitmaps (CROHME/MNE/CROHME2023) to white-bg JPG.",
    )
    p_inv.add_argument("--input-dir", required=True, help="Input image directory")
    p_inv.add_argument("--output-dir", required=True, help="Output directory for white-bg JPGs")
    p_inv.add_argument("--limit", type=int, default=0, help="Optional max samples (0 = all)")
    p_inv.set_defaults(func=cmd_invert)

    # 3. hme100k
    p_hme = sub.add_parser(
        "hme100k",
        help="Grayscale + resize to fixed height (default H=120, INTER_AREA) + GRAY2RGB.",
    )
    p_hme.add_argument("--input-dir", required=True, help="Raw HME100K image directory")
    p_hme.add_argument("--output-dir", required=True, help="Output directory for RGB JPGs")
    p_hme.add_argument(
        "--grayscale-dir",
        default=None,
        help="Optional directory to also save intermediate 1-channel grayscale images",
    )
    p_hme.add_argument("--height", type=int, default=120, help="Target height in pixels (default: 120)")
    p_hme.add_argument("--limit", type=int, default=0, help="Optional max samples (0 = all)")
    p_hme.set_defaults(func=cmd_hme100k)

    # 4. crohme2023-inkml
    p_c23 = sub.add_parser(
        "crohme2023-inkml",
        help="Render official TC11 CROHME2023 InkML files via matplotlib (W<=515, H<=389).",
    )
    p_c23.add_argument("--input-dir", required=True, help="Directory containing .inkml files")
    p_c23.add_argument("--output-dir", required=True, help="Output directory for white-bg JPGs")
    p_c23.add_argument("--fig-width", type=float, default=6.4, help="matplotlib figsize width (default: 6.4)")
    p_c23.add_argument("--fig-height", type=float, default=4.8, help="matplotlib figsize height (default: 4.8)")
    p_c23.add_argument("--dpi", type=int, default=100, help="matplotlib savefig DPI (default: 100)")
    p_c23.add_argument("--linewidth", type=float, default=2.0, help="Stroke linewidth (default: 2.0)")
    p_c23.add_argument("--limit", type=int, default=0, help="Optional max samples (0 = all)")
    p_c23.set_defaults(func=cmd_crohme2023_inkml)

    # 5. mathwriting-inkml
    p_mw = sub.add_parser(
        "mathwriting-inkml",
        help="Render official MathWriting InkML files via pycairo (1px per InkML unit).",
    )
    p_mw.add_argument("--input-dir", required=True, help="Directory containing .inkml files")
    p_mw.add_argument("--output-dir", required=True, help="Output directory for RGB PNGs")
    p_mw.add_argument("--margin", type=int, default=10, help="Blank margin in pixels (default: 10)")
    p_mw.add_argument("--stroke-width", type=float, default=3.0, help="Stroke width in pixels (default: 3.0)")
    p_mw.add_argument("--limit", type=int, default=0, help="Optional max samples (0 = all)")
    p_mw.set_defaults(func=cmd_mathwriting_inkml)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
