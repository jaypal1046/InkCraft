"""InkCraft V3 Trainer: SigLIP text conditioning, real full-body SVGs, filled-polygon loss, and canvas feedback."""

import argparse
import glob
import os
import re
import sys
from dataclasses import asdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import inkcraft as P
import strokes as S
import vision as V
from tools.auto_train_v2 import _augment_styled, parse_colored_svg
from tools.comic_v2 import V2Tokenizer
from tools.kaggle_curriculum import CHAR_SOURCE, TRAIN_POSES, character_batch, fit_tokens, timed_lr_multiplier


class CachedSiglipTextEncoder:
    """Caches normalized SigLIP text embeddings (uses Siglip model or offline siglip-text.npz)."""

    def __init__(self, npz_path: str = "siglip-text.npz", dim: int = None, backend=None):
        self._cache = {}
        self._backend = backend
        self._npz_path = npz_path
        self._dim = dim

    def _get_backend(self):
        if self._backend is not None:
            return self._backend
        if os.path.isfile(self._npz_path):
            from inference.words import Words
            words = Words(self._npz_path)
            self._backend = lambda text: np.asarray(words(text), dtype=np.float32)
        else:
            from vectors import Siglip
            sig = Siglip()
            self._backend = lambda text: np.asarray(sig.texts([text])[0], dtype=np.float32)
        return self._backend

    @property
    def dim(self) -> int:
        if self._dim is None:
            sample = self("cat")
            self._dim = int(sample.shape[-1])
        return self._dim

    def __call__(self, text: str) -> np.ndarray:
        key = (text or "").strip().lower()
        if not key:
            return np.zeros(self.dim, dtype=np.float32)
        if key not in self._cache:
            vec = np.asarray(self._get_backend()(key), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            self._cache[key] = vec / max(norm, 1e-12)
            self._dim = int(vec.shape[0])
        return self._cache[key]


def _label_from_svg_path(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    cleaned = re.sub(r"[_-]+", " ", stem).strip().lower()
    cleaned = re.sub(r"\s+[ab]$", "", cleaned)
    return cleaned or "character"


def load_real_character_svgs(dirs=("data/kenney_green/original",), source: str = CHAR_SOURCE, max_strokes: int = 80):
    """Load real full-body colored SVG character assets preserving fills, outlines, and palette colors."""
    records = []
    for folder in dirs:
        if not folder or not os.path.isdir(folder):
            continue
        for svg_path in sorted(glob.glob(os.path.join(folder, "*.svg"))):
            styled = parse_colored_svg(svg_path, max_strokes=max_strokes)
            if not styled:
                continue
            label = _label_from_svg_path(svg_path)
            records.append({
                "id": f"svg_{os.path.basename(folder)}_{os.path.splitext(os.path.basename(svg_path))[0]}",
                "label": label,
                "source": source,
                "styled": styled,
            })
    return records


def train_v3(
    out_dir: str = "out/inkcraft_v3",
    char_dirs=("data/kenney_green/original",),
    steps: int = 200,
    batch_size: int = 8,
    n_layer: int = 6,
    n_head: int = 8,
    n_embd: int = 256,
    max_seq: int = 640,
    grid: float = 0.015,
    lr: float = 4e-4,
    dropout: float = 0.05,
    pen_pos_jitter: int = 4,
    canvas_feedback: bool = True,
    canvas_prob: float = 0.5,
    fill_weight: float = 0.08,
    siglip_npz: str = "siglip-text.npz",
    text_encoder=None,
    seed: int = 0,
    print_every: int = 20,
    extra_records: list = None,
):
    """Train a fresh InkCraft V3 model with SigLIP text vectors, real SVG characters, fill loss, and canvas feedback."""
    os.makedirs(out_dir, exist_ok=True)
    dev = P.resolve_device("auto")
    use_amp = str(dev).startswith("cuda")
    rng = np.random.default_rng(seed)

    # 1. Build real full-body SVG dataset (+ procedural pose fallback for diversity).
    real_chars = load_real_character_svgs(char_dirs, source=CHAR_SOURCE)
    pool = list(real_chars)
    if extra_records:
        pool.extend(extra_records)
    if not pool:
        pool = character_batch(0, 24, poses=TRAIN_POSES)
    sources = ["", *sorted({r["source"] for r in pool})]

    # 2. Learn geometric BPE merges and filter records that fit max_seq completely.
    geo_tok = P.ScribeTokenizer(grid=grid)
    raw_seqs = [geo_tok.encode_base(S.to_points([p for p, *_ in r["styled"]]).astype(np.float32)) for r in pool]
    merges = P.learn_merges(raw_seqs, n_merges=256, min_count=2)
    v2_tok = V2Tokenizer(grid=grid, merges=merges)
    pool = [r for r in pool if fit_tokens(r, v2_tok, max_seq) is not None]
    if not pool:
        raise RuntimeError("No V3 training records fit within max_seq")

    # 3. SigLIP semantic text conditioning via existing InkTransformer Vectors interface.
    txt_enc = text_encoder if text_encoder is not None else CachedSiglipTextEncoder(npz_path=siglip_npz)
    vec_dim = int(np.asarray(txt_enc("character")).shape[-1])
    data_cfg = P.DataConfig(
        dataset=",".join(sources[1:]),
        vectors="siglip",
        grid=grid,
        max_seq_length=max_seq,
        max_text_length=40,
        text_end=True,
        label_drop=0.1,
    )
    lbl_enc = P.Vectors(data_cfg, dim=vec_dim, kinds=0)
    lbl_enc.worded = lambda t: np.asarray(txt_enc(t), dtype=np.float32)

    mcfg = P.ModelConfig(
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        n_sources=len(sources),
        pen_rotary=True,
        pen_pos_jitter=pen_pos_jitter,
        dropout=dropout,
        canvas_feedback=canvas_feedback,
        cnn_grid=4,
        vocab_size=v2_tok.vocab_size,
        block_size=max_seq,
        **lbl_enc.model_fields(),
    )
    model = P.InkTransformer(mcfg).to(dev)
    P.attach_pen_deltas(model, v2_tok)
    visual_loss_fn = V.SoftVisualLoss(canvas_size=48).to(dev)
    train_cfg = P.TrainConfig(batch_size=batch_size, steps=steps, learning_rate=lr, embedding_lr=lr, warmup=min(40, max(1, steps // 10)))
    optimizers = P.make_optimizers(model, train_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def make_batch(n_b):
        xs, ys, ctxs, srcs = [], [], [], []
        for _ in range(n_b):
            rec = pool[int(rng.integers(len(pool)))]
            st_use = _augment_styled(rec["styled"], rng, allow_flip=False)
            toks = v2_tok.encode_styled(st_use)
            if len(toks) > max_seq - 2:
                toks = fit_tokens(rec, v2_tok, max_seq)
            x = torch.full((max_seq,), v2_tok.PAD, dtype=torch.long)
            y = torch.full((max_seq,), P.IGNORE_INDEX, dtype=torch.long)
            n = len(toks)
            x[0] = v2_tok.BOS
            x[1 : n + 1] = torch.from_numpy(toks[:n])
            x[n + 1] = v2_tok.END
            y[: n + 1] = x[1 : n + 2]
            t_str = "" if rng.random() < data_cfg.label_drop else rec["label"]
            xs.append(x)
            ys.append(y)
            ctxs.append(torch.from_numpy(lbl_enc.encode(t_str)))
            srcs.append(sources.index(rec["source"]))
        xb, yb = torch.stack(xs), torch.stack(ys)
        t_len = min(max_seq, max(int((xb != v2_tok.PAD).sum(1).max().item()) + 1, 8))
        return xb[:, :t_len], torch.stack(ctxs), yb[:, :t_len], torch.tensor(srcs, dtype=torch.long)

    print(
        f"InkCraft V3 | device={dev} | records={len(pool)} (real_svgs={len(real_chars)}) | "
        f"siglip_dim={vec_dim} | canvas_feedback={canvas_feedback} | fill_weight={fill_weight}",
        flush=True,
    )
    model.train()
    for step in range(1, steps + 1):
        x, ctx, y, src = (t.to(dev) for t in make_batch(batch_size))
        canvas_img = None
        if canvas_feedback and x.size(1) >= 8 and rng.random() < canvas_prob:
            # Strictly causal prefix canvas: condition only on x[:, :cut] and train loss on t >= cut.
            lo = max(2, x.size(1) // 4)
            hi = max(lo + 1, (3 * x.size(1)) // 4)
            cut = int(rng.integers(lo, hi))
            canvas_img = V.render_causal_canvas(x[:, :cut], model.pen_deltas, down_id=P.DOWN, up_id=P.UP, size=32)
            y = y.clone()
            y[:, :cut] = P.IGNORE_INDEX

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits, ce = model(x, ctx, targets=y, source=src, canvas_image=canvas_img)
        v_loss, _ = visual_loss_fn(
            logits, x, y, model.pen_deltas,
            down_id=P.DOWN, up_id=P.UP, geo_weight=0.06, raster_weight=0.20,
            style_base=v2_tok.style_base, fill_weight=fill_weight,
        )
        loss = ce + v_loss
        scaler.scale(loss).backward()
        for opt in optimizers:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        mult = timed_lr_multiplier(step, train_cfg.warmup, step, max(steps, 1), decay_start=0.7, min_mult=0.15)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g.get("initial_lr", lr) * mult
            scaler.step(opt)
        scaler.update()

        if step == 1 or step % max(1, print_every) == 0 or step == steps:
            print(f"  v3 step {step}/{steps} | ce={ce.item():.4f} vis={v_loss.item():.4f} lr={lr * mult:.2e}", flush=True)

    ckpt_path = os.path.join(out_dir, "inkcraft_v3.pt")
    P.save_checkpoint(ckpt_path, model.cpu(), asdict(data_cfg), merges, step=steps, sources=sources)
    print(f"Saved V3 checkpoint -> {ckpt_path}", flush=True)
    return ckpt_path


def main():
    ap = argparse.ArgumentParser(description="InkCraft V3 trainer (SigLIP + real SVGs + canvas feedback + fill loss)")
    ap.add_argument("--out", default="out/inkcraft_v3")
    ap.add_argument("--char-dirs", nargs="*", default=["data/kenney_green/original"])
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n_layer", type=int, default=6)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--max_seq", type=int, default=640)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--fill-weight", type=float, default=0.08)
    ap.add_argument("--no-canvas-feedback", action="store_true")
    ap.add_argument("--siglip-npz", default="siglip-text.npz")
    ap.add_argument("--print_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train_v3(
        out_dir=args.out,
        char_dirs=args.char_dirs,
        steps=args.steps,
        batch_size=args.batch_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        max_seq=args.max_seq,
        lr=args.lr,
        fill_weight=args.fill_weight,
        canvas_feedback=not args.no_canvas_feedback,
        siglip_npz=args.siglip_npz,
        print_every=args.print_every,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
