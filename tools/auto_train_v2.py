"""Automated Streaming V2 Trainer:
Downloads batches of open-source colored SVGs (OpenMoji), converts them to V2
(Technique + Shape/Fill + Color), trains with ALWAYS-ON mistake penalization,
deletes raw downloaded files after each batch, and exports a fast C++ .npz model.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import inkcraft as P
import lora as L
import strokes as S
import vision as V
from inference import engine as mini
from tools.comic_v2 import (
    N_STYLE,
    PALETTE,
    SHAPE_FILL,
    SHAPE_FILL_STROKE,
    SHAPE_STROKE,
    TECH_BOLD,
    TECH_HATCH,
    TECH_MED,
    TECH_THIN,
    V2Tokenizer,
    _nearest_color,
    _normalize_styled,
)

OPENMOJI_META_URL = "https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/data/openmoji.json"
OPENMOJI_SVG_URL = "https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/color/svg/{hex}.svg"
TWEMOJI_SVG_URL = "https://raw.githubusercontent.com/jdecked/twemoji/main/assets/svg/{hex}.svg"
OPENPEEPS_TREE_URL = "https://api.github.com/repos/jenshor/open-peeps/git/trees/main?recursive=1"
OPENPEEPS_SVG_URL = "https://raw.githubusercontent.com/jenshor/open-peeps/main/{path}"


# ---------------------------------------------------------------------------
# Pure-Python SVG Path & Shape Flattener (supports M/L/H/V/C/S/Q/T/A/Z)
# ---------------------------------------------------------------------------

def _cubic_bezier(p0, p1, p2, p3, n=8):
    t = np.linspace(0.0, 1.0, n + 1)[1:, None]
    u = 1.0 - t
    return (u ** 3) * p0 + 3 * (u ** 2) * t * p1 + 3 * u * (t ** 2) * p2 + (t ** 3) * p3


def _quad_bezier(p0, p1, p2, n=6):
    t = np.linspace(0.0, 1.0, n + 1)[1:, None]
    u = 1.0 - t
    return (u ** 2) * p0 + 2 * u * t * p1 + (t ** 2) * p2


def _arc_points(start, end, rx, ry, degrees, large, sweep):
    """SVG endpoint-to-center arc conversion, including rotated ellipses."""
    rx, ry = abs(rx), abs(ry)
    if np.allclose(start, end):
        return []
    if not rx or not ry:
        return [end]
    angle = math.radians(degrees)
    c, sn = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -sn], [sn, c]])
    x, y = rot.T @ ((start - end) / 2)
    scale = max(1., math.sqrt((x/rx)**2 + (y/ry)**2))
    rx, ry = rx*scale, ry*scale
    ratio = max(0., (rx*rx*ry*ry - rx*rx*y*y - ry*ry*x*x) /
                max(rx*rx*y*y + ry*ry*x*x, 1e-30))
    factor = (-1 if bool(large) == bool(sweep) else 1) * math.sqrt(ratio)
    center_local = np.array([factor*rx*y/ry, -factor*ry*x/rx])
    center = rot @ center_local + (start+end)/2
    u = (np.array([x,y])-center_local)/[rx,ry]
    v = (-np.array([x,y])-center_local)/[rx,ry]
    theta = math.atan2(u[1], u[0])
    delta = math.atan2(u[0]*v[1]-u[1]*v[0], np.dot(u,v))
    if sweep and delta < 0:
        delta += 2*math.pi
    elif not sweep and delta > 0:
        delta -= 2*math.pi
    t = np.linspace(theta, theta+delta, max(4, math.ceil(abs(delta)*6))+1)[1:]
    points = np.column_stack([rx*np.cos(t), ry*np.sin(t)]) @ rot.T + center
    points[-1] = end
    return points


def _svg_transform(value):
    result = np.eye(3)
    for name, args in re.findall(r"([a-zA-Z]+)\s*\(([^)]*)\)", value or ""):
        v = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", args)]
        m = np.eye(3)
        if name == "matrix" and len(v) == 6:
            a,b,c,d,e,f = v
            m = np.array([[a,c,e],[b,d,f],[0,0,1.]])
        elif name == "translate" and len(v) in (1,2):
            m[:2,2] = [v[0], v[1] if len(v)==2 else 0]
        elif name == "scale" and len(v) in (1,2):
            m[0,0],m[1,1] = v[0],v[-1]
        elif name == "rotate" and len(v) in (1,3):
            a = math.radians(v[0])
            m[:2,:2] = [[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]
            if len(v)==3:
                pivot = np.asarray(v[1:])
                m[:2,2] = pivot-m[:2,:2]@pivot
        elif name in ("skewX","skewY") and len(v)==1:
            m[0,1] = math.tan(math.radians(v[0])) if name=="skewX" else 0
            m[1,0] = math.tan(math.radians(v[0])) if name=="skewY" else 0
        else:
            raise ValueError(f"Unsupported SVG transform {name}")
        result = result @ m
    return result


def _tokenize_svg_d(d):
    return re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", d)


def _flatten_svg_path(d):
    tokens = _tokenize_svg_d(d)
    subpaths = []
    cur = []
    pos = np.zeros(2, dtype=float)
    start = np.zeros(2, dtype=float)
    last_ctrl = None
    cmd = None
    prev_cmd = None
    i = 0

    def num():
        nonlocal i
        v = float(tokens[i])
        i += 1
        return v

    def is_num():
        return i < len(tokens) and not tokens[i].isalpha()

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        elif cmd is None:
            break
        if cmd in ("S", "s") and prev_cmd not in ("C", "c", "S", "s"):
            last_ctrl = None
        if cmd in ("T", "t") and prev_cmd not in ("Q", "q", "T", "t"):
            last_ctrl = None
        prev_cmd = cmd

        if cmd in ("M", "m"):
            if cur:
                subpaths.append(np.array(cur, dtype=float))
                cur = []
            x, y = num(), num()
            pos = np.array([x, y]) if cmd == "M" else (pos + np.array([x, y]))
            start = pos.copy()
            cur.append(pos.copy())
            cmd = "L" if cmd == "M" else "l"
            last_ctrl = None
        elif cmd in ("L", "l"):
            while is_num():
                x, y = num(), num()
                pos = np.array([x, y]) if cmd == "L" else (pos + np.array([x, y]))
                cur.append(pos.copy())
            last_ctrl = None
        elif cmd in ("H", "h"):
            while is_num():
                x = num()
                pos = np.array([x if cmd == "H" else pos[0] + x, pos[1]])
                cur.append(pos.copy())
            last_ctrl = None
        elif cmd in ("V", "v"):
            while is_num():
                y = num()
                pos = np.array([pos[0], y if cmd == "V" else pos[1] + y])
                cur.append(pos.copy())
            last_ctrl = None
        elif cmd in ("C", "c"):
            while is_num():
                x1, y1, x2, y2, x, y = num(), num(), num(), num(), num(), num()
                p1 = np.array([x1, y1]) if cmd == "C" else pos + np.array([x1, y1])
                p2 = np.array([x2, y2]) if cmd == "C" else pos + np.array([x2, y2])
                p3 = np.array([x, y]) if cmd == "C" else pos + np.array([x, y])
                for pt in _cubic_bezier(pos, p1, p2, p3):
                    cur.append(pt)
                last_ctrl = p2
                pos = p3
        elif cmd in ("S", "s"):
            while is_num():
                x2, y2, x, y = num(), num(), num(), num()
                p1 = (2 * pos - last_ctrl) if last_ctrl is not None else pos.copy()
                p2 = np.array([x2, y2]) if cmd == "S" else pos + np.array([x2, y2])
                p3 = np.array([x, y]) if cmd == "S" else pos + np.array([x, y])
                for pt in _cubic_bezier(pos, p1, p2, p3):
                    cur.append(pt)
                last_ctrl = p2
                pos = p3
        elif cmd in ("Q", "q"):
            while is_num():
                x1, y1, x, y = num(), num(), num(), num()
                p1 = np.array([x1, y1]) if cmd == "Q" else pos + np.array([x1, y1])
                p2 = np.array([x, y]) if cmd == "Q" else pos + np.array([x, y])
                for pt in _quad_bezier(pos, p1, p2):
                    cur.append(pt)
                last_ctrl = p1
                pos = p2
        elif cmd in ("T", "t"):
            while is_num():
                x, y = num(), num()
                p1 = (2 * pos - last_ctrl) if last_ctrl is not None else pos.copy()
                p2 = np.array([x, y]) if cmd == "T" else pos + np.array([x, y])
                for pt in _quad_bezier(pos, p1, p2):
                    cur.append(pt)
                last_ctrl = p1
                pos = p2
        elif cmd in ("A", "a"):
            while is_num():
                rx, ry, rot, large, sweep, x, y = num(), num(), num(), num(), num(), num(), num()
                end = np.array([x, y]) if cmd == "A" else pos + np.array([x, y])
                cur.extend(_arc_points(pos, end, rx, ry, rot, large, sweep))
                pos = end
            last_ctrl = None
        elif cmd in ("Z", "z"):
            if cur:
                cur.append(start.copy())
                subpaths.append(np.array(cur, dtype=float))
                cur = []
            pos = start.copy()
            last_ctrl = None
        else:
            break

    if cur:
        subpaths.append(np.array(cur, dtype=float))
    return [sp for sp in subpaths if len(sp) >= 2]


def parse_colored_svg(svg_path, max_strokes=None):
    """Parse an OpenMoji / Twemoji / Open-Peeps SVG into normalized V2 StyledStrokes (inheriting <g> styles)."""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    styled = []

    def resolve_style(elem, parent_style):
        fill, stroke, sw_raw = parent_style
        if "fill" in elem.attrib:
            fill = elem.attrib["fill"]
        if "stroke" in elem.attrib:
            stroke = elem.attrib["stroke"]
        if "stroke-width" in elem.attrib:
            sw_raw = elem.attrib["stroke-width"]
        style_attr = elem.attrib.get("style", "")
        for part in style_attr.split(";"):
            if ":" in part:
                k, v = [x.strip() for x in part.split(":", 1)]
                if k == "fill":
                    fill = v
                elif k == "stroke":
                    stroke = v
                elif k == "stroke-width":
                    sw_raw = v
        return (fill, stroke, sw_raw)

    def to_v2_attrs(st_tuple):
        fill, stroke, sw_raw = st_tuple
        try:
            sw = float(re.sub(r"[^0-9.]", "", str(sw_raw)) or "2")
        except ValueError:
            sw = 2.0
        has_fill = bool(fill and fill.lower() != "none")
        has_stroke = bool(stroke and stroke.lower() != "none")
        if not has_fill and not has_stroke:
            return None
        if has_fill and has_stroke:
            shape, col_str = SHAPE_FILL_STROKE, fill
        elif has_fill:
            shape, col_str = SHAPE_FILL, fill
        else:
            shape, col_str = SHAPE_STROKE, stroke
        tech = TECH_THIN if sw <= 1.4 else (TECH_BOLD if sw >= 3.0 else TECH_MED)
        color = _nearest_color(col_str)
        return tech, shape, color

    def walk(elem, parent_style, parent_transform):
        cur_style = resolve_style(elem, parent_style)
        tag = elem.tag.split("}")[-1]
        if tag in ("defs", "clipPath", "mask", "symbol", "metadata", "title", "desc"):
            return
        if elem.attrib.get("display") == "none" or elem.attrib.get("visibility") == "hidden":
            return
        transform = parent_transform @ _svg_transform(elem.attrib.get("transform"))
        paths = []
        if tag == "path" and "d" in elem.attrib:
            paths = _flatten_svg_path(elem.attrib["d"])
        elif tag == "circle":
            cx, cy, r = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0)), float(elem.attrib.get("r", 0))
            if r > 0:
                t = np.linspace(0, 2 * np.pi, 17)
                paths = [np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])]
        elif tag == "ellipse":
            cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
            rx, ry = float(elem.attrib.get("rx", 0)), float(elem.attrib.get("ry", 0))
            if rx > 0 and ry > 0:
                t = np.linspace(0, 2 * np.pi, 17)
                paths = [np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])]
        elif tag == "rect":
            x, y = float(elem.attrib.get("x", 0)), float(elem.attrib.get("y", 0))
            w, h = float(elem.attrib.get("width", 0)), float(elem.attrib.get("height", 0))
            if w > 0 and h > 0:
                paths = [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]])]
        elif tag in ("polygon", "polyline") and "points" in elem.attrib:
            nums = [float(v) for v in re.findall(r"[-+]?\d*\.?\d+", elem.attrib["points"])]
            if len(nums) >= 4:
                pts = np.array(nums[: len(nums) - len(nums) % 2]).reshape(-1, 2)
                if tag == "polygon":
                    pts = np.vstack([pts, pts[:1]])
                paths = [pts]
        elif tag == "line":
            x1, y1 = float(elem.attrib.get("x1", 0)), float(elem.attrib.get("y1", 0))
            x2, y2 = float(elem.attrib.get("x2", 0)), float(elem.attrib.get("y2", 0))
            paths = [np.array([[x1, y1], [x2, y2]])]

        if paths:
            attrs = to_v2_attrs(cur_style)
            if attrs is not None:
                tech, shape, color = attrs
                for p in paths:
                    p = p @ transform[:2,:2].T + transform[:2,2]
                    if shape != SHAPE_STROKE and not np.allclose(p[0], p[-1]):
                        p = np.vstack([p,p[0]])
                    styled.append((p, tech, shape, color))

        for child in elem:
            walk(child, cur_style, transform)

    walk(root, ("black", "none", "1"), np.eye(3))
    if max_strokes is not None and len(styled) > max_strokes:
        return []
    return _normalize_styled(styled)


def _augment_styled(styled, rng, allow_flip=False):
    """Apply small geometric augmentations (optional h-flip, scale, stretch, rotate, shift) to a V2 drawing."""
    if not styled:
        return styled
    flip = bool(allow_flip and rng.random() < 0.5)
    ang = rng.uniform(-0.14, 0.14)
    ca, sa = math.cos(ang), math.sin(ang)
    sx, sy = rng.uniform(0.90, 1.10), rng.uniform(0.90, 1.10)
    if flip:
        sx = -sx
    dx, dy = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)
    out = []
    for pts, tech, shape, color in styled:
        p = pts - 0.5
        p = np.column_stack([p[:, 0] * sx, p[:, 1] * sy])
        p = np.column_stack([p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca])
        p = p + 0.5 + np.array([dx, dy])
        out.append((p, tech, shape, color))
    return _normalize_styled(out)


# ---------------------------------------------------------------------------
# Open-Source Catalog & Batch Downloader (with auto-delete)
# ---------------------------------------------------------------------------

def _fetch_bytes(url, timeout=12):
    req = urllib.request.Request(url, headers={"User-Agent": "inkcraft"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


_SKIN_TONES = ("1F3FB", "1F3FC", "1F3FD", "1F3FE", "1F3FF")


def _load_openmoji_catalog(cache_path, groups=(
    "animals-nature", "smileys-emotion", "objects", "travel-places",
    "food-drink", "activities", "symbols",
)):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if not os.path.exists(cache_path):
        print("Fetching OpenMoji catalog...", flush=True)
        with open(cache_path, "wb") as f:
            f.write(_fetch_bytes(OPENMOJI_META_URL, timeout=20))
    with open(cache_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    kept = []
    for it in items:
        hx = it.get("hexcode", "")
        if it.get("group") in groups and it.get("annotation") and hx:
            if any(tone in hx.upper() for tone in _SKIN_TONES):
                continue
            # Keep single-codepoint and unique compound emojis (skip skin-tone duplicates).
            kept.append((hx, it["annotation"].lower()))
    return kept


def _load_openpeeps_catalog(cache_path):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if not os.path.exists(cache_path):
        print("Fetching Open-Peeps comic character catalog...", flush=True)
        req = urllib.request.Request(OPENPEEPS_TREE_URL, headers={"User-Agent": "inkcraft"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            open(cache_path, "wb").write(resp.read())
    with open(cache_path, "r", encoding="utf-8") as f:
        tree = json.load(f).get("tree", [])
    kept = []
    prefix = "packages/open_peeps/assets/atoms/"
    for node in tree:
        p = node.get("path", "")
        if p.startswith(prefix) and p.endswith(".svg") and "* None" not in p:
            rel = p[len(prefix) : -4]
            parts = rel.split("/")
            label = " ".join(parts).lower()
            kept.append((p, label))
    return kept


def _build_source_catalogs(staging_root, enabled_sources):
    """Build per-source (url, label, source_name, item_id) lists."""
    catalogs = {}
    if "openmoji" in enabled_sources or "twemoji" in enabled_sources:
        om = _load_openmoji_catalog(os.path.join(staging_root, "openmoji.json"))
        if "openmoji" in enabled_sources:
            catalogs["openmoji"] = [
                (OPENMOJI_SVG_URL.format(hex=hx), lbl, "openmoji", hx) for hx, lbl in om
            ]
        if "twemoji" in enabled_sources:
            catalogs["twemoji"] = [
                (TWEMOJI_SVG_URL.format(hex=hx.lower()), lbl, "twemoji", hx.lower()) for hx, lbl in om
            ]
    if "openpeeps" in enabled_sources:
        op = _load_openpeeps_catalog(os.path.join(staging_root, "openpeeps.json"))
        catalogs["openpeeps"] = [
            (OPENPEEPS_SVG_URL.format(path=urllib.parse.quote(p, safe="/")), lbl, "openpeeps", f"op_{i:04d}")
            for i, (p, lbl) in enumerate(op)
        ]
    return catalogs


def _download_batch_and_extract(batch_items, staging_dir, max_workers=8, timeout=10):
    """Download SVG batch in parallel with timeouts -> extract V2 StyledStrokes -> delete raw SVGs."""
    os.makedirs(staging_dir, exist_ok=True)
    records = []
    errors = 0

    def _one(item):
        url, label, src_name, item_id = item
        svg_file = os.path.join(staging_dir, f"{item_id}.svg")
        try:
            data = _fetch_bytes(url, timeout=timeout)
            with open(svg_file, "wb") as f:
                f.write(data)
            styled = parse_colored_svg(svg_file)
            if styled:
                return {"id": item_id, "label": label, "source": src_name, "styled": styled}
        except Exception:
            return None
        finally:
            if os.path.exists(svg_file):
                os.remove(svg_file)
        return None

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_one, it) for it in batch_items]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    records.append(res)
                else:
                    errors += 1
    finally:
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
    if not records and errors:
        print(f"  [warn] 0/{len(batch_items)} SVGs downloaded (check internet/GitHub connectivity).", flush=True)
    return sorted(records, key=lambda r: r["id"])


# ---------------------------------------------------------------------------
# Always-On Mistake Penalization for V2
# ---------------------------------------------------------------------------

def _v2_mistake_penalty(
    model,
    batch_pool,
    v2_tok,
    lbl_enc,
    dev,
    ref_ink,
    src_id=1,
    n_rollouts=2,
    penalty_weight=0.02,
    tracker=None,
):
    """Generate V2 rollouts, score them in 2D against reference strokes, and penalize below-baseline mistakes."""
    model.eval()
    seqs, ctxs, srcs, scores, reasons = [], [], [], [], []
    rng = np.random.default_rng()

    with torch.inference_mode():
        for _ in range(n_rollouts):
            rec = batch_pool[int(rng.integers(len(batch_pool)))]
            ctx_val = rec["ctx_vec"] if "ctx_vec" in rec else rec["label"]
            ctx_vec = torch.from_numpy(lbl_enc.encode(ctx_val))[None].to(dev)
            idx_t = torch.tensor([[v2_tok.BOS]], device=dev)
            out = model.generate(
                idx_t, ctx_vec, model.cfg.block_size - 1,
                do_sample=True, temperature=0.5, top_k=8,
                end_token=v2_tok.END, pad_token=v2_tok.PAD,
                source=torch.tensor([src_id], device=dev),
            )[0].cpu().numpy()

            gen = out[1:]
            done = bool((gen == v2_tok.END).any())
            if done:
                gen = gen[: int(np.flatnonzero(gen == v2_tok.END)[0])]
            st_list = v2_tok.decode_styled(gen[gen < v2_tok.PAD])
            stks = [p for p, *_ in st_list if len(p) >= 2]
            gen_pts = S.to_points(stks) if stks else np.zeros((0, 3), dtype=np.float32)
            gt_stks = [p for p, *_ in rec["styled"] if len(p) >= 2]
            gt_pts = S.to_points(gt_stks) if gt_stks else np.zeros((0, 3), dtype=np.float32)
            score, reason = V.score_rollout_visual(gen_pts, gt_pts, gen, done, S.ink_length(gt_stks), max(len(gt_stks), 1))

            if len(out) >= 4:
                seqs.append(torch.from_numpy(out))
                ctxs.append(ctx_vec[0])
                srcs.append(src_id)
                scores.append(score)
                reasons.append(reason)

    model.train()
    if tracker is None:
        tracker = V.VisualAdvantageTracker()
    pen = tracker.loss(model, seqs, ctxs, srcs, scores, reasons, pad_id=v2_tok.PAD, weight=penalty_weight)
    mistakes = [r for r in reasons if r is not None]
    return pen, mistakes


# ---------------------------------------------------------------------------
# Weight Transfer from sketch.pt -> LoRA/QLoRA V2 Model
# ---------------------------------------------------------------------------

def _init_from_sketch_ckpt(
    sketch_path,
    v2_tok,
    n_sources,
    dev,
    use_lora=True,
    qlora_bits=0,
    lora_rank=8,
    lora_alpha=16.0,
    adapt_bytes=False,
):
    """Transfer geometric merges, tok_emb, head, and transformer blocks from sketch.pt into Format-3 V2 with LoRA/QLoRA."""
    saved = P.read_checkpoint(sketch_path, device="cpu")
    raw_mcfg = saved["model_config"]
    mcfg = raw_mcfg if isinstance(raw_mcfg, P.ModelConfig) else P.ModelConfig(**raw_mcfg)
    old_n_geo = P.N_BASE + len(saved["merges"])
    assert v2_tok.n_geo == old_n_geo, "sketch transfer requires matching merges"

    mcfg.vocab_size = v2_tok.vocab_size
    mcfg.n_sources = n_sources
    mcfg.pen_pos_jitter = 0
    if adapt_bytes:
        mcfg.context_dim = 0
        mcfg.context_slots = 0
        mcfg.context_width = 0
        mcfg.context_kinds = 0
    model = P.InkTransformer(mcfg)
    sd = dict(saved["model"])

    # Expand tok_emb.weight and head.weight to insert 19 style tokens cleanly between n_geo and PAD/END/WORD/BOS
    for key in ("tok_emb.weight", "head.weight"):
        old_w = sd[key]
        new_w = torch.randn(v2_tok.vocab_size, old_w.shape[1]) * 0.02
        new_w[:old_n_geo] = old_w[:old_n_geo]
        new_w[v2_tok.PAD : v2_tok.BOS + 1] = old_w[old_n_geo : old_n_geo + 4]
        sd[key] = new_w

    old_src = sd["source_emb.weight"]
    if n_sources > old_src.shape[0]:
        extra = torch.randn(n_sources - old_src.shape[0], old_src.shape[1]) * 0.02
        sd["source_emb.weight"] = torch.cat([old_src, extra], dim=0)

    if adapt_bytes:
        for k in list(sd.keys()):
            if k.startswith(("ctx_proj.", "ctx_slot.", "ctx_kind.", "hint_proj.")):
                sd.pop(k, None)

    sd.pop("pen_deltas", None)
    model.load_state_dict(sd, strict=False)
    if use_lora:
        unfreeze = ["tok_emb", "head", "source_emb"] + (["ctx_emb", "ctx_pos_emb"] if adapt_bytes else [])
        info = L.apply_lora(model, rank=lora_rank, alpha=lora_alpha, bits=qlora_bits, unfreeze=tuple(unfreeze))
        mode = f"QLoRA-{info['bits']}bit" if info["bits"] else "LoRA"
        print(f"V2 {mode} (r={info['rank']}, {info['replaced']} layers): {info['trainable_params']:,} trainable params", flush=True)
    else:
        for name, p in model.named_parameters():
            keep = ("tok_emb" in name) or ("head" in name) or ("source_emb" in name) or ("cross_attn" in name)
            if adapt_bytes and ("ctx_emb" in name or "ctx_pos_emb" in name):
                keep = True
            p.requires_grad_(keep)
    return model.to(dev), saved["data_config"], mcfg, list(saved.get("sources") or [""])


def _export_v2_npz(best_pt, best_npz, bits=8):
    mini.export(best_pt, best_npz, bits=bits)
    z = dict(np.load(best_npz))
    meta = json.loads(str(z["meta"]))
    meta["format"] = 3
    z["meta"] = json.dumps(meta)
    np.savez_compressed(best_npz, **z)


def auto_stream_train(
    out_dir="out/comic_v2_auto",
    source_names=("openmoji", "openpeeps", "twemoji"),
    batches=3,
    batch_items=20,
    steps_per_batch=100,
    batch_size=12,
    lr=1e-3,
    penalty_weight=0.02,
    from_sketch=None,
    replay_max=220,
    seed=0,
    use_lora=True,
    qlora_bits=0,
    lora_rank=8,
    lora_alpha=16.0,
    adapt_bytes=False,
    cnn_loss=True,
):
    os.makedirs(out_dir, exist_ok=True)
    staging_root = os.path.join("out", "_staging")
    catalogs = _build_source_catalogs(staging_root, source_names)
    rng = np.random.default_rng(seed)
    source_order = {s: rng.permutation(len(items)) for s, items in catalogs.items()}
    source_cursor = {s: 0 for s in catalogs}
    active_sources = [s for s in source_names if catalogs.get(s)]

    dev = P.resolve_device("auto")
    grid = 0.015
    max_seq = 256
    total_steps = max(1, batches * steps_per_batch)
    train_cfg = P.TrainConfig(
        batch_size=batch_size,
        steps=total_steps,
        learning_rate=lr,
        embedding_lr=lr,
        matrix_lr=min(0.02, max(lr * 4.0, lr)),
        warmup=min(40, max(1, total_steps // 10)),
        warmdown=0.6,
    )

    if from_sketch:
        saved_sk = P.read_checkpoint(from_sketch, device="cpu")
        merges = saved_sk["merges"]
        grid = saved_sk["data_config"]["grid"]
        max_seq = min(saved_sk["data_config"]["max_seq_length"], 320)
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        base_vectors = saved_sk["data_config"].get("vectors", "")
        if adapt_bytes or (base_vectors == "siglip" and not os.path.exists("siglip-text.npz")):
            base_vectors = ""
            adapt_bytes = True
        data_cfg = P.DataConfig(
            dataset=",".join(active_sources), vectors=base_vectors,
            grid=grid, max_seq_length=max_seq, max_text_length=saved_sk["data_config"]["max_text_length"],
            text_end=True, label_drop=0.1, hint=float(saved_sk["data_config"].get("hint", 0.0)),
        )
        base_sources = list(saved_sk.get("sources") or [""])
        sources = base_sources + [s for s in active_sources if s not in base_sources]
        model, _, mcfg, _ = _init_from_sketch_ckpt(
            from_sketch, v2_tok, len(sources), dev,
            use_lora=use_lora, qlora_bits=qlora_bits, lora_rank=lora_rank,
            lora_alpha=lora_alpha, adapt_bytes=adapt_bytes,
        )
        from inference.words import Words
        words_enc = Words("siglip-text.npz") if data_cfg.vectors == "siglip" else None
        lbl_enc = P.Vectors(data_cfg, mcfg.context_width, mcfg.context_kinds) if data_cfg.vectors == "siglip" else P.Labels(data_cfg)
        if words_enc is not None:
            lbl_enc.worded = lambda t: words_enc(t)
        if L.has_lora(model):
            optimizers = L.make_lora_optimizer(model, lr=lr, weight_decay=0.01)
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            optimizers = [torch.optim.AdamW([{"params": params, "lr": lr, "initial_lr": lr}], lr=lr)]
        print(f"Transferred sketch.pt knowledge -> Format-3 V2 ({sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable params)", flush=True)
    else:
        merges = []
        if os.path.exists("sketch.pt"):
            sk_meta = P.read_checkpoint("sketch.pt", device="cpu")
            merges = sk_meta["merges"][:256]
            print(f"Reusing {len(merges)} geometric BPE merges from sketch.pt into fast tiny V2 student", flush=True)
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        data_cfg = P.DataConfig(
            dataset=",".join(active_sources), vectors="", grid=grid,
            max_seq_length=max_seq, max_text_length=32, text_end=True, label_drop=0.1,
        )
        sources = [""] + active_sources
        lbl_enc = P.Labels(data_cfg)
        mcfg = P.ModelConfig(
            n_layer=4, n_head=4, n_embd=160, n_sources=len(sources),
            pen_rotary=True, pen_pos_jitter=0, vocab_size=v2_tok.vocab_size, block_size=max_seq,
            **lbl_enc.model_fields(),
        )
        model = P.InkTransformer(mcfg).to(dev)
        optimizers = P.make_optimizers(model, train_cfg)
        print(f"Initialized fast tiny V2 student ({sum(p.numel() for p in model.parameters()):,} params) | sources={active_sources}", flush=True)

    P.attach_pen_deltas(model, v2_tok)
    visual_loss_fn = V.SoftVisualLoss(canvas_size=48).to(dev) if cnn_loss else None
    spatial_head = V.SpatialAuxHead(mcfg.n_embd, grid_size=16).to(dev) if cnn_loss else None
    if spatial_head is not None:
        optimizers[0].add_param_group({"params": list(spatial_head.parameters()), "lr": lr, "initial_lr": lr, "weight_decay": 0.0})

    replay_train, replay_val = [], []
    best_val = float("inf")
    best_pt = os.path.join(out_dir, "auto_v2_best.pt")
    best_npz = os.path.join(out_dir, "auto_v2_best.npz")
    bits = 6 if mcfg.n_embd >= 512 else 8
    tracker = V.VisualAdvantageTracker()
    penalty_warmup = max(30, total_steps // 6)

    def make_batch(pool, n_b, b_rng, augment=True):
        xs, ys, ctxs, srcs = [], [], [], []
        for _ in range(n_b):
            rec = pool[int(b_rng.integers(len(pool)))]
            st_use = _augment_styled(rec["styled"], b_rng) if augment else rec["styled"]
            toks = v2_tok.encode_styled(st_use)
            x = torch.full((max_seq,), v2_tok.PAD, dtype=torch.long)
            y = torch.full((max_seq,), P.IGNORE_INDEX, dtype=torch.long)
            n = min(len(toks), max_seq - 2)
            x[0] = v2_tok.BOS
            x[1 : n + 1] = torch.from_numpy(toks[:n])
            x[n + 1] = v2_tok.END
            y[: n + 1] = x[1 : n + 2]
            t_str = "" if (augment and b_rng.random() < data_cfg.label_drop) else rec["label"]
            xs.append(x)
            ys.append(y)
            ctxs.append(torch.from_numpy(lbl_enc.encode(t_str)))
            srcs.append(sources.index(rec["source"]))
        xb, yb = torch.stack(xs), torch.stack(ys)
        non_pad = int((xb != v2_tok.PAD).sum(1).max().item())
        t_len = min(max_seq, max(non_pad + 1, 8))
        return xb[:, :t_len], torch.stack(ctxs), yb[:, :t_len], torch.tensor(srcs, dtype=torch.long)

    global_step = 0
    for b_idx in range(batches):
        src_name = active_sources[b_idx % len(active_sources)]
        cat_items = catalogs[src_name]
        cur = source_cursor[src_name]
        ord_arr = source_order[src_name]
        slice_ix = ord_arr[cur : cur + batch_items]
        source_cursor[src_name] = cur + batch_items
        if len(slice_ix) == 0:
            source_cursor[src_name] = 0
            slice_ix = ord_arr[:batch_items]

        batch_items_list = [cat_items[int(k)] for k in slice_ix]
        print(f"\n=== Batch {b_idx + 1}/{batches} [{src_name}]: downloading {len(batch_items_list)} SVGs -> training -> deleting raw SVGs ===", flush=True)
        t_dl = time.time()
        recs = _download_batch_and_extract(batch_items_list, os.path.join(staging_root, f"b{b_idx}"))
        if not recs:
            continue
        for k, r in enumerate(recs):
            (replay_val if k % 6 == 0 else replay_train).append(r)
        if len(replay_train) > replay_max:
            replay_train = replay_train[-replay_max:]
        if len(replay_val) > 40:
            replay_val = replay_val[-40:]
        if not replay_val:
            replay_val = replay_train[:2]

        ref_inks = [S.ink_length([p for p, *_ in r["styled"] if len(p) >= 2]) for r in replay_train[-20:]]
        ref_ink = float(np.mean(ref_inks)) if ref_inks else 1.0
        labels_preview = ", ".join(r["label"] for r in recs[:6])
        print(f"Extracted {len(recs)} V2 drawings in {time.time() - t_dl:.1f}s ({labels_preview}...) | raw SVGs deleted | replay={len(replay_train)}/{len(replay_val)}", flush=True)

        src_id = sources.index(src_name)
        model.train()
        mistakes_seen = []
        t_step = time.time()
        last_print_s = 0
        for s in range(1, steps_per_batch + 1):
            global_step += 1
            x, ctx, y, src = make_batch(replay_train, batch_size, rng, augment=True)
            x, ctx, y, src = x.to(dev), ctx.to(dev), y.to(dev), src.to(dev)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            out = model(x, ctx, targets=y, source=src, return_hidden=(spatial_head is not None))
            logits, loss = out[0], out[1]
            if visual_loss_fn is not None:
                v_loss, gt_canvas = visual_loss_fn(
                    logits, x, y, model.pen_deltas,
                    down_id=P.DOWN, up_id=P.UP, geo_weight=0.06, raster_weight=0.20,
                    style_base=v2_tok.style_base,
                )
                loss = loss + v_loss
                if spatial_head is not None:
                    loss = loss + 0.15 * spatial_head(out[2], y >= 0, gt_canvas)

            if global_step >= penalty_warmup and global_step % 15 == 0:
                pen_loss, m_list = _v2_mistake_penalty(
                    model, replay_train, v2_tok, lbl_enc, dev, ref_ink,
                    src_id=src_id, n_rollouts=2, penalty_weight=penalty_weight, tracker=tracker,
                )
                if m_list:
                    mistakes_seen.extend(m_list)
                if pen_loss is not None:
                    loss = loss + pen_loss

            loss.backward()
            params = [p for p in model.parameters() if p.requires_grad] + (list(spatial_head.parameters()) if spatial_head else [])
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            mult = P.lr_multiplier(global_step, train_cfg)
            for opt in optimizers:
                for g in opt.param_groups:
                    g["lr"] = g["initial_lr"] * mult
                opt.step()

            if s % max(steps_per_batch // 2, 1) == 0 or s == steps_per_batch:
                model.eval()
                with torch.inference_mode():
                    vx, vctx, vy, vsrc = make_batch(replay_val, min(len(replay_val), 8), np.random.default_rng(7), augment=False)
                    _, vloss = model(vx.to(dev), vctx.to(dev), targets=vy.to(dev), source=vsrc.to(dev))
                    val_l = float(vloss.item())
                model.train()
                tag = ""
                if val_l < best_val:
                    best_val = val_l
                    P.save_checkpoint(best_pt, model.cpu(), asdict(data_cfg), v2_tok.merges, step=global_step, sources=sources)
                    model.to(dev)
                    _export_v2_npz(best_pt, best_npz, bits=bits)
                    tag = " | SAVED_BEST"
                pen_str = f" | penalized={len(mistakes_seen)}({','.join(mistakes_seen[-3:])})"
                mistakes_seen.clear()
                print(f"  step {s}/{steps_per_batch} (total {global_step}) | train={loss.item():.4f} val={val_l:.4f}{pen_str}{tag}", flush=True)
                t_step = time.time()
                last_print_s = s
            elif s == 1 or s % 10 == 0:
                dt = time.time() - t_step
                n_done = max(s - last_print_s, 1)
                print(f"  step {s}/{steps_per_batch} (total {global_step}) | train={loss.item():.4f} | {dt / n_done:.2f}s/step", flush=True)
                t_step = time.time()
                last_print_s = s

    if os.path.exists(staging_root):
        shutil.rmtree(staging_root, ignore_errors=True)
    print(f"\nStreaming training complete! C++ model ready -> {best_npz}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Automated multi-source SVG V2 streaming trainer (OpenMoji + Open-Peeps + Twemoji)")
    ap.add_argument("--out", default="out/comic_v2_auto")
    ap.add_argument("--sources", nargs="+", default=["openmoji", "openpeeps", "twemoji"], help="Sources to stream from")
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--batch_items", type=int, default=16)
    ap.add_argument("--steps_per_batch", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--penalty_weight", type=float, default=0.02)
    ap.add_argument("--from_sketch", default=None, help="Optional path to sketch.pt to adapt via LoRA/QLoRA")
    ap.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--qlora_bits", type=int, default=0, choices=[0, 4, 8])
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--adapt_bytes", action="store_true")
    ap.add_argument("--cnn_loss", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    auto_stream_train(
        out_dir=args.out,
        source_names=tuple(args.sources),
        batches=args.batches,
        batch_items=args.batch_items,
        steps_per_batch=args.steps_per_batch,
        batch_size=args.batch_size,
        lr=args.lr,
        penalty_weight=args.penalty_weight,
        from_sketch=args.from_sketch,
        seed=args.seed,
        use_lora=args.lora or args.qlora,
        qlora_bits=4 if args.qlora else args.qlora_bits,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        adapt_bytes=args.adapt_bytes,
        cnn_loss=args.cnn_loss,
    )


if __name__ == "__main__":
    main()
