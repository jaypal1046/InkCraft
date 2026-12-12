"""Automated Streaming V2 Trainer:
Downloads batches of open-source colored SVGs (OpenMoji), converts them to V2
(Technique + Shape/Fill + Color), trains with ALWAYS-ON mistake penalization,
deletes raw downloaded files after each batch, and exports a fast C++ .npz model.
"""

import argparse
import json
import math
import os
import re
import shutil
import sys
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
import strokes as S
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
                # Approximate arc with midpoint + endpoint
                mid = (pos + end) * 0.5
                cur.append(mid)
                cur.append(end.copy())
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


def parse_colored_svg(svg_path, max_strokes=28):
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
            has_stroke = True
            stroke = "#111111"
        if has_fill and has_stroke:
            shape, col_str = SHAPE_FILL_STROKE, fill
        elif has_fill:
            shape, col_str = SHAPE_FILL, fill
        else:
            shape, col_str = SHAPE_STROKE, stroke
        tech = TECH_THIN if sw <= 1.4 else (TECH_BOLD if sw >= 3.0 else TECH_MED)
        color = _nearest_color(col_str)
        return tech, shape, color

    def walk(elem, parent_style):
        cur_style = resolve_style(elem, parent_style)
        tag = elem.tag.split("}")[-1]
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
            tech, shape, color = to_v2_attrs(cur_style)
            for p in paths:
                if len(p) > 20:
                    idx = np.linspace(0, len(p) - 1, 20).astype(int)
                    p = p[idx]
                styled.append((p, tech, shape, color))

        for child in elem:
            walk(child, cur_style)

    walk(root, ("none", "none", "2"))
    if len(styled) > max_strokes:
        styled = styled[:max_strokes]
    return _normalize_styled(styled)


def _augment_styled(styled, rng):
    """Apply small geometric augmentations (scale, stretch, rotate, shift) to a V2 drawing."""
    if not styled:
        return styled
    ang = rng.uniform(-0.14, 0.14)
    ca, sa = math.cos(ang), math.sin(ang)
    sx, sy = rng.uniform(0.90, 1.10), rng.uniform(0.90, 1.10)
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

def _load_openmoji_catalog(cache_path, groups=("animals-nature", "smileys-emotion", "objects", "travel-places")):
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if not os.path.exists(cache_path):
        print("Fetching OpenMoji catalog...", flush=True)
        urllib.request.urlretrieve(OPENMOJI_META_URL, cache_path)
    with open(cache_path, "r", encoding="utf-8") as f:
        items = json.load(f)
    kept = []
    for it in items:
        if it.get("group") in groups and "-" not in it.get("hexcode", "") and it.get("annotation"):
            kept.append((it["hexcode"], it["annotation"].lower()))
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


def _download_batch_and_extract(batch_items, staging_dir):
    """Download SVG batch -> extract V2 StyledStrokes -> delete raw SVGs immediately."""
    os.makedirs(staging_dir, exist_ok=True)
    records = []
    try:
        for url, label, src_name, item_id in batch_items:
            svg_file = os.path.join(staging_dir, f"{item_id}.svg")
            try:
                urllib.request.urlretrieve(url, svg_file)
                styled = parse_colored_svg(svg_file)
                if styled:
                    records.append({"id": item_id, "label": label, "source": src_name, "styled": styled})
            except Exception:
                pass
            finally:
                # Immediately delete raw downloaded image/SVG file after extraction
                if os.path.exists(svg_file):
                    os.remove(svg_file)
    finally:
        if os.path.exists(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
    return records


# ---------------------------------------------------------------------------
# Always-On Mistake Penalization for V2
# ---------------------------------------------------------------------------

def _v2_mistake_penalty(model, batch_pool, v2_tok, lbl_enc, dev, ref_ink, src_id=1, n_rollouts=2, penalty_weight=0.05):
    """Generate V2 rollouts and penalize mistakes (incomplete, collapsed, sparse, over_drawn, stutter)."""
    model.eval()
    bad_seqs, bad_ctxs = [], []
    mistakes = []
    rng = np.random.default_rng()

    with torch.inference_mode():
        for _ in range(n_rollouts):
            rec = batch_pool[int(rng.integers(len(batch_pool)))]
            ctx_vec = torch.from_numpy(lbl_enc.encode(rec["label"]))[None].to(dev)
            idx_t = torch.tensor([[v2_tok.BOS]], device=dev)
            out = model.generate(
                idx_t, ctx_vec, min(model.cfg.block_size - 1, 240),
                do_sample=True, temperature=0.5, top_k=8,
                end_token=v2_tok.END, pad_token=v2_tok.PAD,
                source=torch.tensor([src_id], device=dev),
            )[0].cpu().numpy()

            gen = out[1:]
            done = bool((gen == v2_tok.END).any())
            if done:
                gen = gen[: int(np.flatnonzero(gen == v2_tok.END)[0])]
            draw_toks = gen[gen < v2_tok.PAD]
            st_list = v2_tok.decode_styled(draw_toks)
            stks = [p for p, *_ in st_list if len(p) >= 2]
            ink = S.ink_length(stks) if stks else 0.0
            span = np.ptp(np.concatenate(stks), axis=0) if stks else np.zeros(2)

            stutter, run = False, 1
            for j in range(1, len(gen)):
                run = run + 1 if gen[j] == gen[j - 1] else 1
                if run > 8:
                    stutter = True
                    break

            reason = None
            if not done:
                reason = "incomplete"
            elif not stks or span[0] < 0.05 or span[1] < 0.05:
                reason = "collapsed"
            elif ink < 0.40 * ref_ink:
                reason = "too_sparse"
            elif ink > 2.2 * ref_ink:
                reason = "over_drawn"
            elif stutter:
                reason = "stutter"

            if reason is not None and len(out) >= 4:
                bad_seqs.append(torch.from_numpy(out))
                bad_ctxs.append(ctx_vec[0])
                mistakes.append(reason)

    model.train()
    if not bad_seqs:
        return None, mistakes

    max_len = max(len(s) for s in bad_seqs)
    x_bad = torch.full((len(bad_seqs), max_len - 1), v2_tok.PAD, dtype=torch.long, device=dev)
    y_bad = torch.full((len(bad_seqs), max_len - 1), -1, dtype=torch.long, device=dev)
    for b, s in enumerate(bad_seqs):
        L = len(s) - 1
        x_bad[b, :L] = s[:-1]
        y_bad[b, :L] = s[1:]
    ctx_bad = torch.stack(bad_ctxs).to(dev)
    src_bad = torch.full((len(bad_seqs),), src_id, dtype=torch.long, device=dev)

    logits, _ = model(x_bad, ctx_bad, source=src_bad)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    mask = y_bad >= 0
    tok_lp = log_probs.gather(-1, y_bad.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    avg_lp = (tok_lp * mask).sum() / mask.sum().clamp(min=1)
    penalty = penalty_weight * torch.clamp(avg_lp + 5.0, min=0.0)
    return penalty, mistakes


# ---------------------------------------------------------------------------
# Weight Transfer from sketch.pt (Optional) -> Fast V2 Model
# ---------------------------------------------------------------------------

def _init_from_sketch_ckpt(sketch_path, v2_tok, n_sources, dev):
    """Transfer geometric merges, tok_emb, head, and cross/self-attn knowledge from sketch.pt into Format-3 V2."""
    saved = P.read_checkpoint(sketch_path, device="cpu")
    raw_mcfg = saved["model_config"]
    mcfg = raw_mcfg if isinstance(raw_mcfg, P.ModelConfig) else P.ModelConfig(**raw_mcfg)
    old_n_geo = P.N_BASE + len(saved["merges"])
    assert v2_tok.n_geo == old_n_geo, "sketch transfer requires matching merges"

    mcfg.vocab_size = v2_tok.vocab_size
    mcfg.n_sources = n_sources
    model = P.InkTransformer(mcfg)
    sd = saved["model"]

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

    sd.pop("pen_deltas", None)
    model.load_state_dict(sd, strict=False)
    for name, p in model.named_parameters():
        p.requires_grad_(("tok_emb" in name) or ("head" in name) or ("source_emb" in name) or ("cross_attn" in name))
    return model.to(dev), saved["data_config"], mcfg, list(saved.get("sources") or [""])


def auto_stream_train(
    out_dir="out/comic_v2_auto",
    source_names=("openmoji", "openpeeps", "twemoji"),
    batches=3,
    batch_items=20,
    steps_per_batch=100,
    batch_size=12,
    lr=1e-3,
    penalty_weight=0.05,
    from_sketch=None,
    replay_max=220,
    seed=0,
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

    if from_sketch:
        saved_sk = P.read_checkpoint(from_sketch, device="cpu")
        merges = saved_sk["merges"]
        grid = saved_sk["data_config"]["grid"]
        max_seq = min(saved_sk["data_config"]["max_seq_length"], 320)
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        data_cfg = P.DataConfig(
            dataset=",".join(active_sources), vectors=saved_sk["data_config"].get("vectors", ""),
            grid=grid, max_seq_length=max_seq, max_text_length=saved_sk["data_config"]["max_text_length"],
            text_end=True, label_drop=0.1, hint=float(saved_sk["data_config"].get("hint", 0.0)),
        )
        base_sources = list(saved_sk.get("sources") or [""])
        sources = base_sources + [s for s in active_sources if s not in base_sources]
        model, _, mcfg, _ = _init_from_sketch_ckpt(from_sketch, v2_tok, len(sources), dev)
        from inference.words import Words
        words_enc = Words("siglip-text.npz") if data_cfg.vectors == "siglip" else None
        lbl_enc = P.Vectors(data_cfg, mcfg.context_width, mcfg.context_kinds) if data_cfg.vectors == "siglip" else P.Labels(data_cfg)
        if words_enc is not None:
            lbl_enc.worded = lambda t: words_enc(t)
        optimizers = [torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)]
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
            pen_rotary=True, vocab_size=v2_tok.vocab_size, block_size=max_seq,
            **lbl_enc.model_fields(),
        )
        model = P.InkTransformer(mcfg).to(dev)
        optimizers = P.make_optimizers(model, P.TrainConfig(batch_size=batch_size, steps=batches * steps_per_batch, learning_rate=lr))
        print(f"Initialized fast tiny V2 student ({sum(p.numel() for p in model.parameters()):,} params) | sources={active_sources}", flush=True)

    P.attach_pen_deltas(model, v2_tok)
    replay_train, replay_val = [], []
    best_val = float("inf")
    best_pt = os.path.join(out_dir, "auto_v2_best.pt")
    best_npz = os.path.join(out_dir, "auto_v2_best.npz")
    bits = 6 if mcfg.n_embd >= 512 else 8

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
        print(f"Extracted {len(recs)} V2 drawings ({labels_preview}...) | raw SVGs deleted | replay={len(replay_train)}/{len(replay_val)}", flush=True)

        src_id = sources.index(src_name)
        model.train()
        mistakes_seen = []
        for s in range(1, steps_per_batch + 1):
            global_step += 1
            x, ctx, y, src = make_batch(replay_train, batch_size, rng, augment=True)
            x, ctx, y, src = x.to(dev), ctx.to(dev), y.to(dev), src.to(dev)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            _, loss = model(x, ctx, targets=y, source=src)

            # ALWAYS-ON mistake penalization every 10 steps
            if global_step % 10 == 0:
                pen_loss, m_list = _v2_mistake_penalty(model, replay_train, v2_tok, lbl_enc, dev, ref_ink, src_id=src_id, n_rollouts=2, penalty_weight=penalty_weight)
                if m_list:
                    mistakes_seen.extend(m_list)
                if pen_loss is not None:
                    loss = loss + pen_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in optimizers:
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
                    mini.export(best_pt, best_npz, bits=bits)
                    z = dict(np.load(best_npz))
                    meta = json.loads(str(z["meta"]))
                    meta["format"] = 3
                    z["meta"] = json.dumps(meta)
                    np.savez_compressed(best_npz, **z)
                    tag = " | SAVED_BEST"
                pen_str = f" | penalized={len(mistakes_seen)}({','.join(mistakes_seen[-3:])})"
                mistakes_seen.clear()
                print(f"  step {s}/{steps_per_batch} (total {global_step}) | train={loss.item():.4f} val={val_l:.4f}{pen_str}{tag}", flush=True)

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
    ap.add_argument("--penalty_weight", type=float, default=0.05)
    ap.add_argument("--from_sketch", default=None, help="Optional path to sketch.pt to transfer full 54M weights")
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
    )


if __name__ == "__main__":
    main()
