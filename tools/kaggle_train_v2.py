"""InkCraft Kaggle GPU (30h/week) Train-From-Scratch Pipeline (Format-3 V2).

Designed for Kaggle T4 / P100 GPUs:
- Trains a compact ~8.5M-parameter Format-3 V2 model 100% from scratch (no old weights needed).
- Streams open-source datasets (OpenMoji + Open-Peeps + Twemoji + QuickDraw comic/animals),
  deletes raw downloads immediately after each batch, and keeps an in-memory replay buffer.
- Always-on mistake penalization + CUDA AMP mixed precision + resumable checkpoints across sessions.
- Exports quantized inkcraft_v2_best.npz ready for pure C++ inference (inkcraft.exe).
"""

import argparse
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import inkcraft as P
import strokes as S
from inference import engine as mini
from tools.auto_train_v2 import (
    _augment_styled,
    _build_source_catalogs,
    _download_batch_and_extract,
    _v2_mistake_penalty,
)
from tools.comic_v2 import (
    SHAPE_STROKE,
    TECH_BOLD,
    TECH_MED,
    V2Tokenizer,
    _normalize_styled,
)

QUICKDRAW_CATEGORIES = [
    "cat", "dog", "lion", "bear", "rabbit", "tiger", "elephant",
    "owl", "frog", "penguin", "dragon", "castle", "tree", "house",
    "sword", "lightning", "cloud",
]
QUICKDRAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{cat}.ndjson"


def _stream_quickdraw_batch(cat, limit=120):
    """Stream up to `limit` recognized drawings for a QuickDraw category without saving to disk."""
    url = QUICKDRAW_URL.format(cat=urllib.parse.quote(cat))
    records = []
    try:
        with urllib.request.urlopen(url, timeout=25) as resp:
            seen = 0
            while len(records) < limit and seen < limit * 3:
                line = resp.readline()
                if not line:
                    break
                seen += 1
                try:
                    row = json.loads(line.decode("utf-8"))
                except Exception:
                    continue
                if not row.get("recognized", True):
                    continue
                stks = []
                for s in row.get("drawing", []):
                    if len(s[0]) >= 2:
                        pts = np.column_stack([s[0], s[1]]).astype(float)
                        if len(pts) > 20:
                            pts = pts[np.linspace(0, len(pts) - 1, 20).astype(int)]
                        stks.append((pts, TECH_BOLD if len(stks) == 0 else TECH_MED, SHAPE_STROKE, 0))
                normed = _normalize_styled(stks)
                if normed:
                    records.append({
                        "id": f"qd_{cat}_{len(records):04d}",
                        "label": cat,
                        "source": "quickdraw",
                        "styled": normed,
                    })
    except Exception as e:
        print(f"  [warn] QuickDraw '{cat}' skipped: {e}", flush=True)
    return records


def _learn_initial_merges(catalogs, staging_root, grid, n_merges=512):
    """Fetch a small bootstrap sample from all sources, learn fresh V2 geometric BPE merges, then delete raw SVGs."""
    bootstrap = []
    for src_name, items in catalogs.items():
        if items:
            bootstrap.extend(items[:8])
    recs = _download_batch_and_extract(bootstrap, os.path.join(staging_root, "boot"))
    recs.extend(_stream_quickdraw_batch("cat", limit=40))
    recs.extend(_stream_quickdraw_batch("castle", limit=40))
    geo_tok = P.ScribeTokenizer(grid=grid)
    raw_seqs = []
    for r in recs:
        pts_3 = S.to_points([p for p, *_ in r["styled"]]).astype(np.float32)
        raw_seqs.append(geo_tok.encode_base(pts_3))
    merges = P.learn_merges(raw_seqs, n_merges=n_merges, min_count=4)
    print(f"Learned {len(merges)} fresh geometric BPE merges from {len(recs)} bootstrap drawings", flush=True)
    return merges, recs


def train_kaggle_v2(
    out_dir="/kaggle/working/inkcraft_v2",
    batches=120,
    batch_items=24,
    steps_per_batch=150,
    batch_size=32,
    n_layer=8,
    n_head=8,
    n_embd=256,
    max_seq=384,
    grid=0.0125,
    lr=6e-4,
    penalty_weight=0.05,
    replay_max=1200,
    resume_path=None,
    seed=0,
):
    os.makedirs(out_dir, exist_ok=True)
    staging_root = os.path.join(out_dir, "_staging")
    dev = P.resolve_device("auto")
    use_amp = str(dev).startswith("cuda")
    print(f"Device: {dev} | AMP={use_amp} | Target arch: {n_layer}L-{n_head}H-{n_embd}D", flush=True)

    enabled_svg_sources = ("openmoji", "openpeeps", "twemoji")
    catalogs = _build_source_catalogs(staging_root, enabled_svg_sources)
    sources = ["", "openmoji", "openpeeps", "twemoji", "quickdraw"]
    rng = np.random.default_rng(seed)

    latest_pt = os.path.join(out_dir, "ckpt_latest.pt")
    best_pt = os.path.join(out_dir, "inkcraft_v2_best.pt")
    best_npz = os.path.join(out_dir, "inkcraft_v2_best.npz")

    if resume_path is None and os.path.exists(latest_pt):
        resume_path = latest_pt

    replay_train, replay_val = [], []
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from {resume_path}...", flush=True)
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        merges = saved["merges"]
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        data_cfg = P.DataConfig(**saved["data_config"])
        lbl_enc = P.Labels(data_cfg)
        mcfg = P.ModelConfig(**saved["model_config"])
        model = P.InkTransformer(mcfg).to(dev)
        model.load_state_dict(saved["model"])
        global_step = int(saved.get("step", 0))
        best_val = float(saved.get("best_val", float("inf")))
        start_batch = int(saved.get("batch_idx", 0))
        P.attach_pen_deltas(model, v2_tok)
        optimizers = P.make_optimizers(model, P.TrainConfig(batch_size=batch_size, steps=batches * steps_per_batch, learning_rate=lr))
        if "optimizers" in saved:
            for opt, st in zip(optimizers, saved["optimizers"]):
                opt.load_state_dict(st)
    else:
        merges, boot_recs = _learn_initial_merges(catalogs, staging_root, grid, n_merges=512)
        for k, r in enumerate(boot_recs):
            (replay_val if k % 8 == 0 else replay_train).append(r)
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        data_cfg = P.DataConfig(
            dataset=",".join(sources[1:]), vectors="", grid=grid,
            max_seq_length=max_seq, max_text_length=40, text_end=True, label_drop=0.1,
        )
        lbl_enc = P.Labels(data_cfg)
        mcfg = P.ModelConfig(
            n_layer=n_layer, n_head=n_head, n_embd=n_embd, n_sources=len(sources),
            pen_rotary=True, vocab_size=v2_tok.vocab_size, block_size=max_seq,
            **lbl_enc.model_fields(),
        )
        model = P.InkTransformer(mcfg).to(dev)
        P.attach_pen_deltas(model, v2_tok)
        optimizers = P.make_optimizers(model, P.TrainConfig(batch_size=batch_size, steps=batches * steps_per_batch, learning_rate=lr))
        global_step, best_val, start_batch = 0, float("inf"), 0

    print(f"InkCraft V2 model parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    svg_order = {s: rng.permutation(len(items)) for s, items in catalogs.items()}
    svg_cursor = {s: 0 for s in catalogs}
    qd_idx = 0
    stream_cycle = ["openmoji", "openpeeps", "twemoji", "quickdraw"]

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

    t_start = time.time()
    for b_idx in range(start_batch, batches):
        src_name = stream_cycle[b_idx % len(stream_cycle)]
        if src_name == "quickdraw":
            cat = QUICKDRAW_CATEGORIES[qd_idx % len(QUICKDRAW_CATEGORIES)]
            qd_idx += 1
            print(f"\n=== Batch {b_idx + 1}/{batches} [quickdraw:{cat}] ===", flush=True)
            recs = _stream_quickdraw_batch(cat, limit=max(batch_items * 2, 40))
        else:
            items = catalogs[src_name]
            cur = svg_cursor[src_name]
            ord_arr = svg_order[src_name]
            slice_ix = ord_arr[cur : cur + batch_items]
            svg_cursor[src_name] = cur + batch_items
            if len(slice_ix) == 0:
                svg_cursor[src_name] = 0
                slice_ix = ord_arr[:batch_items]
            print(f"\n=== Batch {b_idx + 1}/{batches} [{src_name}]: downloading {len(slice_ix)} SVGs -> deleting raw SVGs ===", flush=True)
            recs = _download_batch_and_extract([items[int(k)] for k in slice_ix], os.path.join(staging_root, f"b{b_idx}"))

        if not recs:
            continue
        for k, r in enumerate(recs):
            (replay_val if k % 8 == 0 else replay_train).append(r)
        if len(replay_train) > replay_max:
            replay_train = replay_train[-replay_max:]
        if len(replay_val) > 120:
            replay_val = replay_val[-120:]
        if not replay_val:
            replay_val = replay_train[:4]

        ref_inks = [S.ink_length([p for p, *_ in r["styled"] if len(p) >= 2]) for r in replay_train[-30:]]
        ref_ink = float(np.mean(ref_inks)) if ref_inks else 1.0
        src_id = sources.index(src_name)

        model.train()
        mistakes_seen = []
        for s in range(1, steps_per_batch + 1):
            global_step += 1
            x, ctx, y, src = make_batch(replay_train, batch_size, rng, augment=True)
            x, ctx, y, src = x.to(dev), ctx.to(dev), y.to(dev), src.to(dev)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                _, loss = model(x, ctx, targets=y, source=src)

            # ALWAYS-ON mistake penalization every 10 steps
            if global_step % 10 == 0:
                pen_loss, m_list = _v2_mistake_penalty(
                    model, replay_train, v2_tok, lbl_enc, dev, ref_ink,
                    src_id=src_id, n_rollouts=2, penalty_weight=penalty_weight,
                )
                if m_list:
                    mistakes_seen.extend(m_list)
                if pen_loss is not None:
                    loss = loss + pen_loss

            scaler.scale(loss).backward()
            for opt in optimizers:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for opt in optimizers:
                scaler.step(opt)
            scaler.update()

            if s % max(steps_per_batch // 2, 1) == 0 or s == steps_per_batch:
                model.eval()
                with torch.inference_mode():
                    vx, vctx, vy, vsrc = make_batch(replay_val, min(len(replay_val), batch_size), np.random.default_rng(7), augment=False)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, vloss = model(vx.to(dev), vctx.to(dev), targets=vy.to(dev), source=vsrc.to(dev))
                    val_l = float(vloss.item())
                model.train()

                tag = ""
                if val_l < best_val:
                    best_val = val_l
                    P.save_checkpoint(best_pt, model.cpu(), asdict(data_cfg), merges, step=global_step, sources=sources)
                    model.to(dev)
                    mini.export(best_pt, best_npz, bits=8)
                    z = dict(np.load(best_npz))
                    meta = json.loads(str(z["meta"]))
                    meta["format"] = 3
                    z["meta"] = json.dumps(meta)
                    np.savez_compressed(best_npz, **z)
                    tag = " | SAVED_BEST"

                # Always save resumable latest checkpoint after each eval
                torch.save({
                    "model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "optimizers": [o.state_dict() for o in optimizers],
                    "model_config": asdict(mcfg),
                    "data_config": asdict(data_cfg),
                    "merges": merges,
                    "sources": sources,
                    "step": global_step,
                    "batch_idx": b_idx + 1,
                    "best_val": best_val,
                }, latest_pt)

                elapsed_m = (time.time() - t_start) / 60.0
                pen_str = f" | penalized={len(mistakes_seen)}({','.join(mistakes_seen[-3:])})"
                mistakes_seen.clear()
                print(
                    f"  step {s}/{steps_per_batch} (total {global_step}, {elapsed_m:.1f}m) | "
                    f"train={loss.item():.4f} val={val_l:.4f}{pen_str}{tag}",
                    flush=True,
                )

    if os.path.exists(staging_root):
        shutil.rmtree(staging_root, ignore_errors=True)
    print(f"\nKaggle training finished! Download C++ model -> {best_npz}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="InkCraft Kaggle GPU (30h/wk) Train-From-Scratch Pipeline")
    ap.add_argument("--out", default="/kaggle/working/inkcraft_v2")
    ap.add_argument("--batches", type=int, default=120)
    ap.add_argument("--batch_items", type=int, default=24)
    ap.add_argument("--steps_per_batch", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--max_seq", type=int, default=384)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--penalty_weight", type=float, default=0.05)
    ap.add_argument("--resume", default=None, help="Path to ckpt_latest.pt to resume across Kaggle sessions")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train_kaggle_v2(
        out_dir=args.out,
        batches=args.batches,
        batch_items=args.batch_items,
        steps_per_batch=args.steps_per_batch,
        batch_size=args.batch_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        max_seq=args.max_seq,
        lr=args.lr,
        penalty_weight=args.penalty_weight,
        resume_path=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
