"""Comic V2 (Format 3): Tiny InkCraft with Technique (line weight/hatch), Shape (fill vs stroke), and Color tokens."""

import argparse
import glob
import json
import os
import re
import sys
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

TECH_THIN, TECH_MED, TECH_BOLD, TECH_HATCH = 0, 1, 2, 3
SHAPE_STROKE, SHAPE_FILL, SHAPE_FILL_STROKE = 0, 1, 2
N_STYLE = 19

PALETTE = [
    ("#111111", (17, 17, 17)),      # 0: black
    ("#ffffff", (255, 255, 255)),   # 1: white
    ("#777777", (119, 119, 119)),   # 2: gray
    ("#d0d0d0", (208, 208, 208)),   # 3: light_gray
    ("#f5cba7", (245, 203, 167)),   # 4: skin
    ("#e74c3c", (231, 76, 60)),     # 5: red
    ("#3498db", (52, 152, 219)),    # 6: blue
    ("#f1c40f", (241, 196, 15)),    # 7: yellow
    ("#2ecc71", (46, 204, 113)),    # 8: green
    ("#8e44ad", (142, 68, 173)),    # 9: purple
    ("#8d5524", (141, 85, 36)),     # 10: brown
    ("#e67e22", (230, 126, 34)),    # 11: orange
]


def _nearest_color(hex_or_name):
    if not hex_or_name or hex_or_name == "none":
        return 0
    s = hex_or_name.strip().lower()
    named = {"black": "#111111", "white": "#ffffff", "gray": "#777777", "grey": "#777777",
             "red": "#e74c3c", "blue": "#3498db", "yellow": "#f1c40f", "green": "#2ecc71",
             "purple": "#8e44ad", "brown": "#8d5524", "orange": "#e67e22"}
    s = named.get(s, s)
    if s.startswith("#") and len(s) == 4:
        s = "#" + "".join(c * 2 for c in s[1:])
    if not (s.startswith("#") and len(s) == 7):
        return 0
    r, g, b = int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)
    dists = [(r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2 for _, (pr, pg, pb) in PALETTE]
    return int(np.argmin(dists))


class V2Tokenizer:
    """Extends ScribeTokenizer with 19 per-stroke style tokens (tech, shape, color) before PAD/END/WORD/BOS."""

    def __init__(self, grid=0.015, merges=()):
        self.geo = P.ScribeTokenizer(grid=grid, merges=merges)
        self.n_geo = P.N_BASE + len(self.geo.merges)
        self.style_base = self.n_geo
        self.PAD = self.n_geo + N_STYLE
        self.END = self.PAD + 1
        self.WORD = self.PAD + 2
        self.BOS = self.PAD + 3
        self.vocab_size = self.BOS + 1
        self.grid = grid
        self.merges = self.geo.merges

    def token_deltas(self):
        deltas = np.zeros((self.vocab_size, 2), dtype=np.int64)
        gd = self.geo.token_deltas()
        deltas[: self.n_geo] = gd[: self.n_geo]
        return deltas

    def encode_styled(self, styled_strokes):
        """Encode list of (pts, tech, shape, color) into V2 token sequence."""
        pts_3 = S.to_points([p for p, *_ in styled_strokes]).astype(np.float32)
        geo_toks = self.geo.encode_word(pts_3)
        out = []
        stroke_idx = 0
        for t in geo_toks:
            t = int(t)
            if t == P.DOWN and stroke_idx < len(styled_strokes):
                _, tech, shape, color = styled_strokes[stroke_idx]
                out.extend([
                    self.style_base + int(tech),
                    self.style_base + 4 + int(shape),
                    self.style_base + 7 + int(color),
                ])
                stroke_idx += 1
            out.append(t)
        return np.array(out, dtype=np.int64)

    def decode_styled(self, tokens):
        """Decode V2 token sequence back into [(pts, tech, shape, color), ...]."""
        out = []
        xy = np.zeros(2, dtype=float)
        down = False
        cur_tech, cur_shape, cur_color = TECH_MED, SHAPE_STROKE, 0
        cur_pts = []
        for t in self.geo.expand(tokens):
            t = int(t)
            if self.style_base <= t < self.style_base + N_STYLE:
                off = t - self.style_base
                if off < 4:
                    cur_tech = off
                elif off < 7:
                    cur_shape = off - 4
                else:
                    cur_color = off - 7
            elif t == P.DOWN:
                down = True
                cur_pts = [xy.copy()]
            elif t == P.UP:
                if down and cur_pts:
                    out.append((np.array(cur_pts) * self.grid, cur_tech, cur_shape, cur_color))
                down = False
            elif 0 <= t < 8:
                xy = xy + P.DIRECTIONS[t]
                if down:
                    cur_pts.append(xy.copy())
        if down and cur_pts:
            out.append((np.array(cur_pts) * self.grid, cur_tech, cur_shape, cur_color))
        return out


def _poly_circle(cx, cy, r, n=18):
    t = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def _poly_ellipse(cx, cy, rx, ry, n=20):
    t = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([cx + rx * np.cos(t), cy + ry * np.sin(t)])


def _poly_arc(cx, cy, r, a0, a1, n=10):
    t = np.linspace(a0, a1, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def _normalize_styled(styled):
    all_pts = [np.asarray(pts, float).reshape(-1, 2) for pts, *_ in styled if len(pts)]
    if not all_pts:
        return []
    cat = np.concatenate(all_pts)
    size = float(np.ptp(cat, 0).max())
    if size <= 1e-6:
        return []
    lo = cat.min(0)
    return [((np.asarray(pts, float) - lo) / size, tech, shape, color) for pts, tech, shape, color in styled if len(pts)]


def _demo_v2_records(variants=24, seed=0):
    """Generate colored, filled, multi-weight comic animals & characters for V2 training."""
    rng = np.random.default_rng(seed)
    records = []
    # 6 distinct comic subjects with technique + shape + color
    kinds = ["fox", "frog", "penguin", "owl", "hero", "house"]
    for v in range(variants):
        for kind in kinds:
            j = lambda pts: pts + rng.normal(0, 0.006, size=pts.shape)
            st = []
            if kind == "fox":
                # Tail (orange cel-shaded), ears, head (orange fill+stroke), white cheeks, thin whiskers/eyes
                st.append((j(np.array([[0.65, 0.68], [0.88, 0.58], [0.86, 0.76], [0.64, 0.78]])), TECH_BOLD, SHAPE_FILL_STROKE, 11))
                st.append((j(_poly_ellipse(0.50, 0.68, 0.16, 0.19)), TECH_BOLD, SHAPE_FILL_STROKE, 11))
                st.append((j(np.array([[0.34, 0.34], [0.30, 0.14], [0.46, 0.28]])), TECH_BOLD, SHAPE_FILL_STROKE, 11))
                st.append((j(np.array([[0.66, 0.34], [0.70, 0.14], [0.54, 0.28]])), TECH_BOLD, SHAPE_FILL_STROKE, 11))
                st.append((j(_poly_ellipse(0.50, 0.38, 0.18, 0.14)), TECH_BOLD, SHAPE_FILL_STROKE, 11))
                st.append((j(_poly_ellipse(0.50, 0.44, 0.11, 0.07)), TECH_THIN, SHAPE_FILL, 1))
                st.append((j(_poly_circle(0.50, 0.45, 0.025, 10)), TECH_THIN, SHAPE_FILL, 0))
                st.append((j(np.array([[0.43, 0.35], [0.43, 0.37]])), TECH_BOLD, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.57, 0.35], [0.57, 0.37]])), TECH_BOLD, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.32, 0.42], [0.40, 0.43]])), TECH_THIN, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.68, 0.42], [0.60, 0.43]])), TECH_THIN, SHAPE_STROKE, 0))
            elif kind == "frog":
                # Green body + head, white belly, big bulging yellow/white eyes + smile
                st.append((j(_poly_ellipse(0.50, 0.66, 0.22, 0.18)), TECH_BOLD, SHAPE_FILL_STROKE, 8))
                st.append((j(_poly_ellipse(0.50, 0.68, 0.14, 0.12)), TECH_THIN, SHAPE_FILL, 1))
                st.append((j(_poly_ellipse(0.50, 0.40, 0.22, 0.14)), TECH_BOLD, SHAPE_FILL_STROKE, 8))
                st.append((j(_poly_circle(0.38, 0.26, 0.07, 14)), TECH_MED, SHAPE_FILL_STROKE, 1))
                st.append((j(_poly_circle(0.62, 0.26, 0.07, 14)), TECH_MED, SHAPE_FILL_STROKE, 1))
                st.append((j(_poly_circle(0.38, 0.26, 0.025, 10)), TECH_THIN, SHAPE_FILL, 0))
                st.append((j(_poly_circle(0.62, 0.26, 0.025, 10)), TECH_THIN, SHAPE_FILL, 0))
                st.append((j(_poly_arc(0.50, 0.38, 0.12, 0.2, np.pi - 0.2)), TECH_MED, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.28, 0.80], [0.22, 0.88], [0.34, 0.88]])), TECH_BOLD, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.72, 0.80], [0.78, 0.88], [0.66, 0.88]])), TECH_BOLD, SHAPE_STROKE, 0))
            elif kind == "penguin":
                # Black/dark body + head, white belly, yellow beak + feet
                st.append((j(_poly_ellipse(0.50, 0.56, 0.20, 0.26)), TECH_BOLD, SHAPE_FILL_STROKE, 6))
                st.append((j(_poly_ellipse(0.50, 0.60, 0.13, 0.19)), TECH_THIN, SHAPE_FILL, 1))
                st.append((j(_poly_circle(0.50, 0.28, 0.14, 18)), TECH_BOLD, SHAPE_FILL_STROKE, 6))
                st.append((j(np.array([[0.45, 0.31], [0.55, 0.31], [0.50, 0.38]])), TECH_MED, SHAPE_FILL_STROKE, 7))
                st.append((j(_poly_circle(0.44, 0.26, 0.025, 10)), TECH_THIN, SHAPE_FILL, 1))
                st.append((j(_poly_circle(0.56, 0.26, 0.025, 10)), TECH_THIN, SHAPE_FILL, 1))
                st.append((j(np.array([[0.38, 0.82], [0.46, 0.82], [0.42, 0.86]])), TECH_MED, SHAPE_FILL_STROKE, 11))
                st.append((j(np.array([[0.54, 0.82], [0.62, 0.82], [0.58, 0.86]])), TECH_MED, SHAPE_FILL_STROKE, 11))
            elif kind == "owl":
                # Brown body, gray/light belly, big yellow eyes, orange beak, hatch feather lines
                st.append((j(_poly_ellipse(0.50, 0.52, 0.22, 0.26)), TECH_BOLD, SHAPE_FILL_STROKE, 10))
                st.append((j(_poly_ellipse(0.50, 0.60, 0.14, 0.16)), TECH_THIN, SHAPE_FILL, 3))
                st.append((j(_poly_circle(0.41, 0.38, 0.07, 14)), TECH_MED, SHAPE_FILL_STROKE, 7))
                st.append((j(_poly_circle(0.59, 0.38, 0.07, 14)), TECH_MED, SHAPE_FILL_STROKE, 7))
                st.append((j(_poly_circle(0.41, 0.38, 0.025, 10)), TECH_THIN, SHAPE_FILL, 0))
                st.append((j(_poly_circle(0.59, 0.38, 0.025, 10)), TECH_THIN, SHAPE_FILL, 0))
                st.append((j(np.array([[0.47, 0.43], [0.53, 0.43], [0.50, 0.49]])), TECH_MED, SHAPE_FILL_STROKE, 11))
                st.append((j(np.array([[0.44, 0.58], [0.56, 0.58]])), TECH_HATCH, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.43, 0.64], [0.57, 0.64]])), TECH_HATCH, SHAPE_STROKE, 0))
            elif kind == "hero":
                # Red cape, blue suit, skin head, solid black hair, thin eyes/smile
                st.append((j(np.array([[0.34, 0.44], [0.22, 0.82], [0.78, 0.82], [0.66, 0.44]])), TECH_BOLD, SHAPE_FILL_STROKE, 5))
                st.append((j(np.array([[0.40, 0.44], [0.60, 0.44], [0.58, 0.72], [0.42, 0.72]])), TECH_BOLD, SHAPE_FILL_STROKE, 6))
                st.append((j(_poly_circle(0.50, 0.28, 0.13, 18)), TECH_BOLD, SHAPE_FILL_STROKE, 4))
                st.append((j(np.array([[0.37, 0.24], [0.42, 0.12], [0.50, 0.16], [0.58, 0.12], [0.63, 0.24]])), TECH_MED, SHAPE_FILL, 0))
                st.append((j(np.array([[0.45, 0.28], [0.45, 0.30]])), TECH_THIN, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.55, 0.28], [0.55, 0.30]])), TECH_THIN, SHAPE_STROKE, 0))
                st.append((j(_poly_arc(0.50, 0.31, 0.05, 0.2, np.pi - 0.2)), TECH_THIN, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.44, 0.72], [0.44, 0.88]])), TECH_BOLD, SHAPE_STROKE, 0))
                st.append((j(np.array([[0.56, 0.72], [0.56, 0.88]])), TECH_BOLD, SHAPE_STROKE, 0))
            else:
                # House: red roof, light-gray/white walls, brown door, blue windows, hatch roof lines
                st.append((j(np.array([[0.24, 0.44], [0.76, 0.44], [0.76, 0.86], [0.24, 0.86]])), TECH_BOLD, SHAPE_FILL_STROKE, 3))
                st.append((j(np.array([[0.18, 0.44], [0.50, 0.16], [0.82, 0.44]])), TECH_BOLD, SHAPE_FILL_STROKE, 5))
                st.append((j(np.array([[0.44, 0.62], [0.56, 0.62], [0.56, 0.86], [0.44, 0.86]])), TECH_MED, SHAPE_FILL_STROKE, 10))
                st.append((j(np.array([[0.30, 0.54], [0.39, 0.54], [0.39, 0.64], [0.30, 0.64]])), TECH_THIN, SHAPE_FILL_STROKE, 6))
                st.append((j(np.array([[0.61, 0.54], [0.70, 0.54], [0.70, 0.64], [0.61, 0.64]])), TECH_THIN, SHAPE_FILL_STROKE, 6))
                st.append((j(np.array([[0.32, 0.34], [0.68, 0.34]])), TECH_HATCH, SHAPE_STROKE, 0))

            normed = _normalize_styled(st)
            records.append({"id": f"{kind}_{v:03d}", "label": kind, "styled": normed})
    return records


def save_v2_svg(drawings, cols, out_path, scale=160.0, pad=0.3):
    """Render styled V2 drawings in Python (for quick preview)."""
    placed = []
    for k, dr in enumerate(drawings):
        all_pts = np.concatenate([pts for pts, *_ in dr if len(pts)]) if dr else np.zeros((0, 2))
        if not len(all_pts):
            continue
        cx, cy = (all_pts.min(0) + all_pts.max(0)) / 2.0
        ox, oy = (k % cols) * 1.3, (k // cols) * 1.3
        placed.append([((pts - [cx, cy]) + [ox, oy], tech, shape, color) for pts, tech, shape, color in dr])
    flat = np.concatenate([pts for dr in placed for pts, *_ in dr])
    lo, hi = flat.min(0) - pad, flat.max(0) + pad
    w, h = (hi - lo) * scale
    widths = [1.2, 2.2, 3.8, 1.0]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}">'
             f'<rect width="100%" height="100%" fill="white"/>']
    for dr in placed:
        for pts, tech, shape, color in dr:
            if not len(pts):
                continue
            xy = (pts - lo) * scale
            col = PALETTE[color][0]
            sw = widths[tech]
            fill = "none" if shape == SHAPE_STROKE else col
            stroke = "none" if shape == SHAPE_FILL else ("#111111" if shape == SHAPE_FILL_STROKE else col)
            dash = ' stroke-dasharray="4,4"' if (tech == TECH_HATCH and shape == SHAPE_STROKE) else ""
            z = " Z" if shape != SHAPE_STROKE else ""
            d = "M" + " L".join(f"{u:.1f} {v:.1f}" for u, v in xy) + z
            parts.append(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{dash}/>')
    parts.append("</svg>")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(parts))


def train_v2_demo(out_dir="out/comic_v2", max_steps=600, eval_every=150, batch_size=16, lr=1e-3):
    """Train a tiny Comic V2 model (Technique + Shape/Fill + Color) and export Format-3 NPZ for C++ pen.exe."""
    os.makedirs(out_dir, exist_ok=True)
    records = _demo_v2_records(variants=24)

    # 1. Learn geometric BPE merges from geometric stroke tokens
    grid = 0.015
    geo_tok = P.ScribeTokenizer(grid=grid)
    raw_seqs = []
    for r in records:
        pts = S.to_points([p for p, *_ in r["styled"]]).astype(np.float32)
        raw_seqs.append(geo_tok.encode_base(pts))
    merges = P.learn_merges(raw_seqs, n_merges=256, min_count=4)
    v2_tok = V2Tokenizer(grid=grid, merges=merges)

    # 2. Split train / val
    rng = np.random.default_rng(0)
    train_recs, val_recs = [], []
    for i, r in enumerate(records):
        (val_recs if i % 10 == 0 else train_recs).append(r)

    max_seq, max_txt = 256, 32
    data_cfg = P.DataConfig(
        dataset="demo_v2", vectors="", grid=grid,
        max_seq_length=max_seq, max_text_length=max_txt,
        text_end=True, label_drop=0.1,
    )
    lbl = P.Labels(data_cfg)
    sources = ["", "comic_v2"]

    def make_batch(pool, n_b, b_rng):
        xs, ys, ctxs, srcs = [], [], [], []
        for _ in range(n_b):
            rec = pool[int(b_rng.integers(len(pool)))]
            toks = v2_tok.encode_styled(rec["styled"])
            x = torch.full((max_seq,), v2_tok.PAD, dtype=torch.long)
            y = torch.full((max_seq,), P.IGNORE_INDEX, dtype=torch.long)
            n = min(len(toks), max_seq - 2)
            x[0] = v2_tok.BOS
            x[1 : n + 1] = torch.from_numpy(toks[:n])
            x[n + 1] = v2_tok.END
            y[: n + 1] = x[1 : n + 2]
            t_str = "" if b_rng.random() < data_cfg.label_drop else rec["label"]
            ctx = torch.from_numpy(lbl.encode(t_str))
            xs.append(x)
            ys.append(y)
            ctxs.append(ctx)
            srcs.append(1)
        x_b, y_b = torch.stack(xs), torch.stack(ys)
        non_pad = int((x_b != v2_tok.PAD).sum(1).max().item())
        t_len = min(max_seq, max(non_pad + 1, 8))
        return x_b[:, :t_len], torch.stack(ctxs), y_b[:, :t_len], torch.tensor(srcs, dtype=torch.long)

    mcfg = P.ModelConfig(
        n_layer=4, n_head=4, n_embd=128, n_sources=len(sources),
        pen_rotary=True, vocab_size=v2_tok.vocab_size, block_size=max_seq,
        **lbl.model_fields(),
    )
    dev = P.resolve_device("auto")
    model = P.InkTransformer(mcfg).to(dev)
    P.attach_pen_deltas(model, v2_tok)
    train_cfg = P.TrainConfig(batch_size=batch_size, steps=max_steps, learning_rate=lr, warmup=min(40, max_steps // 5))
    optimizers = P.make_optimizers(model, train_cfg)

    best_val = float("inf")
    best_pt = os.path.join(out_dir, "comic_v2.pt")
    best_npz = os.path.join(out_dir, "comic_v2.npz")

    for step in range(1, max_steps + 1):
        x, ctx, y, src = make_batch(train_recs, batch_size, rng)
        x, ctx, y, src = x.to(dev), ctx.to(dev), y.to(dev), src.to(dev)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        _, loss = model(x, ctx, targets=y, source=src)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        mult = P.lr_multiplier(step, train_cfg)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g.get("initial_lr", lr) * mult
            opt.step()

        if step % eval_every == 0 or step == max_steps:
            model.eval()
            with torch.inference_mode():
                vx, vctx, vy, vsrc = make_batch(val_recs, 12, np.random.default_rng(42))
                _, vloss = model(vx.to(dev), vctx.to(dev), targets=vy.to(dev), source=vsrc.to(dev))
                val_l = float(vloss.item())
            model.train()
            tag = ""
            if val_l < best_val:
                best_val = val_l
                P.save_checkpoint(best_pt, model.cpu(), asdict(data_cfg), v2_tok.merges, step=step, sources=sources)
                model.to(dev)
                # Export Format-3 NPZ (meta.format = 3)
                mini.export(best_pt, best_npz, bits=8)
                z = dict(np.load(best_npz))
                meta = json.loads(str(z["meta"]))
                meta["format"] = 3
                z["meta"] = json.dumps(meta)
                np.savez_compressed(best_npz, **z)
                tag = " | SAVED_BEST"
            print(f"step {step}/{max_steps} | train={loss.item():.4f} val={val_l:.4f}{tag}", flush=True)

    print(f"Exported Format-3 V2 model -> {best_npz}")


def main():
    ap = argparse.ArgumentParser(description="InkCraft Comic V2: Technique + Shape/Fill + Color")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="Train a tiny V2 colored/filled comic animals & characters model")
    d.add_argument("--out", default="out/comic_v2")
    d.add_argument("--steps", type=int, default=600)
    d.add_argument("--eval_every", type=int, default=150)
    d.add_argument("--batch_size", type=int, default=16)
    d.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    if args.cmd == "demo":
        train_v2_demo(args.out, max_steps=args.steps, eval_every=args.eval_every, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
