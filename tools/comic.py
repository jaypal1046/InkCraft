"""Layered B/W comic panel composer using InkCraft (C++ accelerated via inkcraft_core)."""

import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from inference import engine as P


def _strokes_to_svg_paths(points, ox=0.0, oy=0.0, sx=1.0, sy=1.0):
    """Convert (N, 3) stroke array into SVG path strings."""
    if len(points) == 0:
        return []
    paths = []
    for a, b in P.strokes(points):
        xy = points[a:b, :2].copy()
        xy[:, 0] = xy[:, 0] * sx + ox
        xy[:, 1] = xy[:, 1] * sy + oy
        if b - a == 1:
            xy = np.concatenate([xy, xy + 0.01])
        paths.append("M" + " L".join(f"{u:.1f} {v:.1f}" for u, v in xy))
    return paths


def _fit_points(points, cx, cy, target_w, target_h, flip=False):
    """Normalize and place (N, 3) points centered at (cx, cy) fitting target box."""
    if len(points) == 0:
        return points
    pts = points.copy()
    if flip:
        pts[:, 0] = -pts[:, 0]
    lo = pts[:, :2].min(0)
    hi = pts[:, :2].max(0)
    span = np.maximum(hi - lo, 1e-6)
    scale = min(target_w / span[0], target_h / span[1])
    mid = (lo + hi) / 2.0
    pts[:, 0] = (pts[:, 0] - mid[0]) * scale + cx
    pts[:, 1] = (pts[:, 1] - mid[1]) * scale + cy
    return pts


def _fx_paths(kind, pw, ph, seed=0):
    """Built-in crisp B/W comic vector effects."""
    rng = np.random.default_rng(seed)
    lines = []
    if kind == "speed_lines":
        cx, cy = pw * 0.5, ph * 0.5
        for _ in range(36):
            ang = rng.uniform(0, 2 * math.pi)
            r0 = rng.uniform(0.32, 0.45) * min(pw, ph)
            r1 = max(pw, ph) * 0.85
            x0, y0 = cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)
            x1, y1 = cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)
            lines.append(f'<path d="M{x0:.1f} {y0:.1f} L{x1:.1f} {y1:.1f}" stroke="#222" stroke-width="1.3"/>')
    elif kind == "impact":
        cx, cy = pw * 0.5, ph * 0.48
        pts = []
        n = 20
        for i in range(n):
            ang = 2 * math.pi * i / n
            r = (0.36 if i % 2 == 0 else 0.18) * min(pw, ph)
            pts.append(f"{cx + r * math.cos(ang):.1f} {cy + r * math.sin(ang):.1f}")
        lines.append(f'<polygon points="{" ".join(pts)}" fill="white" stroke="#111" stroke-width="2.2" stroke-linejoin="round"/>')
    elif kind == "sweat":
        cx, cy = pw * 0.65, ph * 0.25
        lines.append(
            f'<path d="M{cx:.1f} {cy - 14:.1f} Q{cx + 10:.1f} {cy + 4:.1f} {cx:.1f} {cy + 12:.1f} '
            f'Q{cx - 10:.1f} {cy + 4:.1f} {cx:.1f} {cy - 14:.1f} Z" fill="white" stroke="#111" stroke-width="2"/>'
        )
    elif kind == "rain":
        for _ in range(40):
            x0 = rng.uniform(0, pw)
            y0 = rng.uniform(0, ph)
            ln = rng.uniform(14, 28)
            lines.append(f'<path d="M{x0:.1f} {y0:.1f} L{x0 - 4:.1f} {y0 + ln:.1f}" stroke="#555" stroke-width="1.0"/>')
    return lines


def _render_speech_bubble(hand_pen, text, writer, cx, cy, max_w, tail_to=None, style="speech", seed=0):
    """Render handwritten text inside a vector speech/thought/caption bubble."""
    words = hand_pen.write(text, writer=writer, temperature=0.0, seed=seed)
    placed = P.layout(words, line_width=5.5, line_height=0.55, space=0.16)
    if not placed:
        return []
    pts = np.concatenate(placed)
    lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
    span = np.maximum(hi - lo, 1e-4)

    # Scale handwriting to comfortable comic lettering size, clamped to max_w
    scale = min(38.0, (max_w - 28.0) / span[0])
    tw, th = span[0] * scale, span[1] * scale
    bw, bh = max(tw + 26.0, 56.0), max(th + 20.0, 34.0)
    bx, by = cx - bw / 2.0, cy - bh / 2.0

    svg_elems = []
    if style == "caption":
        svg_elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="#fffde7" stroke="#111" stroke-width="2"/>')
    elif style == "sfx":
        pass  # Raw bold handwritten sound effect, no bubble
    else:
        if tail_to is not None:
            tx, ty = tail_to
            dx = tx - cx
            ox1 = max(bx + 12, min(bx + bw - 22, cx + dx * 0.25 - 6))
            ox2 = ox1 + 12
            oy = by + bh - 2 if ty >= cy else by + 2
            svg_elems.append(f'<polygon points="{ox1:.1f},{oy:.1f} {ox2:.1f},{oy:.1f} {tx:.1f},{ty:.1f}" fill="white" stroke="#111" stroke-width="2" stroke-linejoin="round"/>')
        rx = bh * 0.45 if style == "thought" else 14.0
        dash = ' stroke-dasharray="5,4"' if style == "thought" else ""
        svg_elems.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="{rx:.1f}" '
            f'fill="white" stroke="#111" stroke-width="2"{dash}/>'
        )
        if tail_to is not None:
            # Cover inner seam of tail
            svg_elems.append(
                f'<rect x="{bx + 2:.1f}" y="{by + 2:.1f}" width="{bw - 4:.1f}" height="{bh - 4:.1f}" rx="{max(rx - 2, 2):.1f}" fill="white"/>'
            )

    text_ox = cx - tw / 2.0 - lo[0] * scale
    text_oy = cy - th / 2.0 - lo[1] * scale
    sw = 2.6 if style == "sfx" else 1.8
    col = "#111"
    for w_pts in placed:
        for d in _strokes_to_svg_paths(w_pts, ox=text_ox, oy=text_oy, sx=scale, sy=scale):
            svg_elems.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
    return svg_elems


def compose_comic(script, out_path):
    cols = script.get("cols", 2)
    pw = script.get("panel_width", 360)
    ph = script.get("panel_height", 280)
    gap = script.get("gap", 18)
    pad = script.get("pad", 24)
    title_h = 56 if script.get("title") else 0

    hand_pen = P.InkCraft(script.get("hand_model", "hand.npz"))
    sketch_pen = None

    def get_sketch():
        nonlocal sketch_pen
        if sketch_pen is None:
            sketch_pen = P.InkCraft(script.get("sketch_model", "sketch.npz"))
        return sketch_pen

    characters = script.get("characters", {})
    panels = script.get("panels", [])
    rows = (len(panels) + cols - 1) // cols

    total_w = pad * 2 + cols * pw + (cols - 1) * gap
    total_h = pad * 2 + title_h + rows * ph + (rows - 1) * gap

    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total_w} {total_h}" width="{total_w}" height="{total_h}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    # Optional comic title in handwriting
    if script.get("title"):
        title_writer = script.get("title_writer", "sam")
        t_words = hand_pen.write(script["title"], writer=title_writer, temperature=0.0, seed=0)
        t_placed = P.layout(t_words, line_width=14.0)
        if t_placed:
            pts = np.concatenate(t_placed)
            lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
            span = np.maximum(hi - lo, 1e-4)
            scale = min(46.0, (total_w - 2 * pad) / span[0])
            ox = total_w / 2.0 - (span[0] * scale) / 2.0 - lo[0] * scale
            oy = pad + 26.0 - (span[1] * scale) / 2.0 - lo[1] * scale
            for w_pts in t_placed:
                for d in _strokes_to_svg_paths(w_pts, ox=ox, oy=oy, sx=scale, sy=scale):
                    body.append(f'<path d="{d}" fill="none" stroke="#111" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>')

    for idx, panel in enumerate(panels):
        col = idx % cols
        row = idx // cols
        px = pad + col * (pw + gap)
        py = pad + title_h + row * (ph + gap)
        clip_id = f"panel-clip-{idx}"
        body.append(f'<defs><clipPath id="{clip_id}"><rect x="0" y="0" width="{pw}" height="{ph}"/></clipPath></defs>')
        body.append(f'<g transform="translate({px},{py})">')
        body.append(f'<rect x="0" y="0" width="{pw}" height="{ph}" fill="white" stroke="#111" stroke-width="2.5"/>')
        body.append(f'<g clip-path="url(#{clip_id})">')

        # Layer 1: Background / Scene
        bg = panel.get("background")
        if bg:
            rng = np.random.default_rng(bg.get("seed", idx))
            pts = get_sketch().draw(
                bg["prompt"],
                source=bg.get("source", ""),
                temperature=bg.get("temperature", 0.5),
                rng=rng,
                guidance=bg.get("guidance"),
                ink=bg.get("ink"),
                strokes=bg.get("strokes"),
            )
            pts = _fit_points(pts, pw * 0.5, ph * 0.52, pw * 0.9, ph * 0.85)
            bg_col = bg.get("color", "#666")
            bg_sw = bg.get("stroke", 1.3)
            for d in _strokes_to_svg_paths(pts):
                body.append(f'<path d="{d}" fill="none" stroke="{bg_col}" stroke-width="{bg_sw}" stroke-linecap="round" stroke-linejoin="round"/>')

        # Layer 2: Characters & Props (with white ink-halo occlusion mask)
        for elem in panel.get("elements", []):
            ch = characters.get(elem.get("character", ""), {})
            rng = np.random.default_rng(elem.get("seed", idx + 10))
            pts = get_sketch().draw(
                elem["prompt"],
                source=elem.get("source", ch.get("source", "")),
                temperature=elem.get("temperature", 0.5),
                rng=rng,
                guidance=elem.get("guidance"),
                ink=elem.get("ink"),
                strokes=elem.get("strokes"),
            )
            sc = elem.get("scale", 0.5)
            cx = elem.get("x", 0.5) * pw
            cy = elem.get("y", 0.62) * ph
            pts = _fit_points(pts, cx, cy, pw * sc, ph * sc, flip=elem.get("flip", False))
            sw = elem.get("stroke", ch.get("stroke", 2.2))
            col_c = elem.get("color", ch.get("color", "#111"))
            svg_paths = _strokes_to_svg_paths(pts)
            if elem.get("mask", True):
                for d in svg_paths:
                    body.append(f'<path d="{d}" fill="none" stroke="white" stroke-width="{sw + 8.0:.1f}" stroke-linecap="round" stroke-linejoin="round"/>')
            for d in svg_paths:
                body.append(f'<path d="{d}" fill="none" stroke="{col_c}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')

        # Layer 3: FX
        for fx in panel.get("fx", []):
            if isinstance(fx, str):
                body.extend(_fx_paths(fx, pw, ph, seed=idx + 100))
            elif isinstance(fx, dict) and "kind" in fx:
                body.extend(_fx_paths(fx["kind"], pw, ph, seed=fx.get("seed", idx + 100)))

        # Layer 4: Speech Bubbles & Handwritten Dialogue
        for dlg in panel.get("dialogue", []):
            ch = characters.get(dlg.get("character", ""), {})
            writer = dlg.get("writer", ch.get("writer", "sam"))
            cx = dlg.get("x", 0.5) * pw
            cy = dlg.get("y", 0.2) * ph
            max_w = dlg.get("max_width", pw * 0.72)
            tail = dlg.get("tail_to")
            tail_px = (tail[0] * pw, tail[1] * ph) if tail else None
            body.extend(_render_speech_bubble(
                hand_pen,
                dlg["text"],
                writer=writer,
                cx=cx,
                cy=cy,
                max_w=max_w,
                tail_to=tail_px,
                style=dlg.get("style", "speech"),
                seed=dlg.get("seed", idx),
            ))

        body.append("</g>")
        # Redraw crisp panel border on top
        body.append(f'<rect x="0" y="0" width="{pw}" height="{ph}" fill="none" stroke="#111" stroke-width="2.5"/>')
        body.append("</g>")

    body.append("</svg>")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(body))


def main():
    ap = argparse.ArgumentParser(description="Layered B/W comic composer using InkCraft")
    ap.add_argument("script", help="Path to comic JSON script")
    ap.add_argument("--out", default="out/comic.svg", help="Output SVG path")
    args = ap.parse_args()
    with open(args.script, "r", encoding="utf-8") as f:
        script = json.load(f)
    compose_comic(script, args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
