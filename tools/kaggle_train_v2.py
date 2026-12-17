"""InkCraft Kaggle GPU (30h/week) Train-From-Scratch Pipeline (Format-3 V2).

Designed for Kaggle T4 GPUs:
- Trains a compact ~8.5M-parameter Format-3 V2 model 100% from scratch (no old weights needed).
- Streams open-source datasets (OpenMoji + Open-Peeps + Twemoji + QuickDraw comic/animals),
  deletes raw downloads immediately after each batch, and keeps an in-memory replay buffer.
- Always-on mistake penalization + CUDA AMP mixed precision + resumable checkpoints across sessions.
- Exports quantized inkcraft_v2_best.npz ready for pure C++ inference (inkcraft.exe).
"""

import argparse
from itertools import count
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
import lora as L
import strokes as S
import vision as V
from inference import engine as mini
from tools.auto_train_v2 import (
    _augment_styled,
    _build_source_catalogs,
    _download_batch_and_extract,
    _export_v2_npz,
    _init_from_sketch_ckpt,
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
    penalty_weight=0.02,
    replay_max=1200,
    resume_path=None,
    from_sketch=None,
    use_lora=True,
    qlora_bits=0,
    lora_rank=8,
    lora_alpha=16.0,
    adapt_bytes=True,
    cnn_loss=True,
    print_every=10,
    seed=0,
    max_seconds=None,
    require_cuda=False,
):
    deadline = time.monotonic() + max_seconds if max_seconds is not None else None
    os.makedirs(out_dir, exist_ok=True)
    staging_root = os.path.join(out_dir, "_staging")
    dev = P.resolve_device("auto")
    use_amp = str(dev).startswith("cuda")
    if require_cuda and not use_amp:
        raise RuntimeError("Kaggle did not allocate a CUDA GPU")
    print(f"Device: {dev} | AMP={use_amp}", flush=True)

    enabled_svg_sources = ("openmoji", "openpeeps", "twemoji")
    catalogs = _build_source_catalogs(staging_root, enabled_svg_sources)
    sources = ["", "openmoji", "openpeeps", "twemoji", "quickdraw"]
    rng = np.random.default_rng(seed)

    latest_pt = os.path.join(out_dir, "ckpt_latest.pt")
    best_pt = os.path.join(out_dir, "inkcraft_v2_best.pt")
    best_npz = os.path.join(out_dir, "inkcraft_v2_best.npz")

    if resume_path is None and os.path.exists(latest_pt):
        resume_path = latest_pt
    if resume_path is not None and not os.path.isfile(resume_path):
        raise FileNotFoundError(resume_path)

    total_steps = max(1, batches * steps_per_batch)
    muon_half = bool(use_amp and torch.cuda.is_bf16_supported())
    train_cfg = P.TrainConfig(
        batch_size=batch_size,
        steps=total_steps,
        learning_rate=lr,
        embedding_lr=lr,
        matrix_lr=min(0.02, max(lr * 4.0, lr)),
        warmup=min(100, max(1, total_steps // 15)),
        warmdown=0.6,
        muon_half=muon_half,
    )

    lora_cfg = None
    replay_train, replay_val = [], []
    saved = {}
    if resume_path and os.path.exists(resume_path):
        print(f"Resuming from {resume_path}...", flush=True)
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        merges = saved["merges"]
        data_cfg = P.DataConfig(**saved["data_config"])
        grid = data_cfg.grid
        sources = list(saved.get("sources") or sources)
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        mcfg = P.ModelConfig(**saved["model_config"])
        mcfg.pen_pos_jitter = 0
        if data_cfg.vectors == "siglip":
            from inference.words import Words
            words_enc = Words("siglip-text.npz")
            lbl_enc = P.Vectors(data_cfg, mcfg.context_width, mcfg.context_kinds)
            lbl_enc.worded = lambda t: words_enc(t)
        else:
            lbl_enc = P.Labels(data_cfg)
        model = P.InkTransformer(mcfg).to(dev)
        lora_cfg = saved.get("lora_cfg")
        if lora_cfg:
            L.apply_lora(model, rank=lora_cfg["rank"], alpha=lora_cfg["alpha"], bits=lora_cfg["bits"], unfreeze=tuple(lora_cfg["unfreeze"]))
        model.load_state_dict(saved["model"])
        global_step = int(saved.get("step", 0))
        best_val = float(saved.get("best_val", float("inf")))
        start_batch = int(saved.get("batch_idx", 0))
        max_seq = data_cfg.max_seq_length
        replay_train = saved.get("replay_train", [])
        replay_val = saved.get("replay_val", [])
        P.attach_pen_deltas(model, v2_tok)
        spatial_head = V.SpatialAuxHead(mcfg.n_embd, grid_size=16).to(dev) if cnn_loss else None
        if spatial_head is not None and "spatial_head" in saved:
            spatial_head.load_state_dict(saved["spatial_head"])
        if L.has_lora(model):
            optimizers = L.make_lora_optimizer(model, lr=lr, weight_decay=0.01)
        else:
            optimizers = P.make_optimizers(model, train_cfg)
        if spatial_head is not None:
            optimizers[0].add_param_group({"params": list(spatial_head.parameters()), "lr": lr, "initial_lr": lr, "weight_decay": 0.0})
        if "optimizers" in saved:
            for opt, st in zip(optimizers, saved["optimizers"]):
                opt.load_state_dict(st)
    elif from_sketch and os.path.exists(from_sketch):
        saved_sk = P.read_checkpoint(from_sketch, device="cpu")
        merges = saved_sk["merges"]
        grid = saved_sk["data_config"]["grid"]
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        base_sources = list(saved_sk.get("sources") or [""])
        sources = base_sources + [s for s in sources[1:] if s not in base_sources]
        base_vectors = saved_sk["data_config"].get("vectors", "")
        if adapt_bytes or (base_vectors == "siglip" and not os.path.exists("siglip-text.npz")):
            base_vectors = ""
            adapt_bytes = True
        data_cfg = P.DataConfig(
            dataset=",".join(sources[1:]), vectors=base_vectors, grid=grid,
            max_seq_length=max_seq, max_text_length=saved_sk["data_config"]["max_text_length"],
            text_end=True, label_drop=0.1,
        )
        model, _, mcfg, _ = _init_from_sketch_ckpt(
            from_sketch, v2_tok, len(sources), dev,
            use_lora=use_lora, qlora_bits=qlora_bits, lora_rank=lora_rank,
            lora_alpha=lora_alpha, adapt_bytes=adapt_bytes,
        )
        if L.has_lora(model):
            unfreeze = ["tok_emb", "head", "source_emb"] + (["ctx_emb", "ctx_pos_emb"] if adapt_bytes else [])
            lora_cfg = {"rank": lora_rank, "alpha": lora_alpha, "bits": qlora_bits, "unfreeze": unfreeze}
        from inference.words import Words
        words_enc = Words("siglip-text.npz") if data_cfg.vectors == "siglip" else None
        lbl_enc = P.Vectors(data_cfg, mcfg.context_width, mcfg.context_kinds) if data_cfg.vectors == "siglip" else P.Labels(data_cfg)
        if words_enc is not None:
            lbl_enc.worded = lambda t: words_enc(t)
        P.attach_pen_deltas(model, v2_tok)
        spatial_head = V.SpatialAuxHead(mcfg.n_embd, grid_size=16).to(dev) if cnn_loss else None
        optimizers = L.make_lora_optimizer(model, lr=lr, weight_decay=0.01) if L.has_lora(model) else [
            torch.optim.AdamW([{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "initial_lr": lr}], lr=lr)
        ]
        if spatial_head is not None:
            optimizers[0].add_param_group({"params": list(spatial_head.parameters()), "lr": lr, "initial_lr": lr, "weight_decay": 0.0})
        global_step, best_val, start_batch = 0, float("inf"), 0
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
            pen_rotary=True, pen_pos_jitter=0, vocab_size=v2_tok.vocab_size, block_size=max_seq,
            **lbl_enc.model_fields(),
        )
        model = P.InkTransformer(mcfg).to(dev)
        P.attach_pen_deltas(model, v2_tok)
        spatial_head = V.SpatialAuxHead(mcfg.n_embd, grid_size=16).to(dev) if cnn_loss else None
        optimizers = P.make_optimizers(model, train_cfg)
        if spatial_head is not None:
            optimizers[0].add_param_group({"params": list(spatial_head.parameters()), "lr": lr, "initial_lr": lr, "weight_decay": 0.0})
        global_step, best_val, start_batch = 0, float("inf"), 0

    visual_loss_fn = V.SoftVisualLoss(canvas_size=48).to(dev) if cnn_loss else None
    tracker = V.VisualAdvantageTracker()
    penalty_warmup = max(60, total_steps // 10)
    print(
        f"InkCraft V2 arch: {mcfg.n_layer}L-{mcfg.n_head}H-{mcfg.n_embd}D | "
        f"trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )
    if str(dev) == "cpu" and mcfg.n_embd >= 512 and batch_size >= 16:
        print(
            f"  [note] Running 52M model with batch_size={batch_size} on CPU will be very slow (~15-25s/step). "
            f"Run on Kaggle GPU or pass --batch_size 2..4 locally.",
            flush=True,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp and saved.get("scaler"):
        scaler.load_state_dict(saved["scaler"])

    svg_order = {s: rng.permutation(len(items)) for s, items in catalogs.items()}
    stream_cycle = ["openmoji", "openpeeps", "twemoji", "quickdraw"]
    if "rng_state" in saved:
        rng.bit_generator.state = saved["rng_state"]
    start_step = int(saved.get("batch_step", 0))
    if start_step and saved.get("steps_per_batch") != steps_per_batch:
        raise ValueError("Resume a partial batch with the same --steps_per_batch")
    initial_step = global_step
    del saved

    def save_latest(batch_idx, batch_step):
        state = {
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "optimizers": [o.state_dict() for o in optimizers],
            "model_config": asdict(mcfg),
            "data_config": asdict(data_cfg),
            "merges": merges,
            "sources": sources,
            "step": global_step,
            "batch_idx": batch_idx,
            "batch_step": batch_step,
            "steps_per_batch": steps_per_batch,
            "best_val": best_val,
            "replay_train": replay_train,
            "replay_val": replay_val,
            "rng_state": rng.bit_generator.state,
            "scaler": scaler.state_dict(),
        }
        if lora_cfg is not None:
            state["lora_cfg"] = lora_cfg
        if spatial_head is not None:
            state["spatial_head"] = {k: v.cpu() for k, v in spatial_head.state_dict().items()}
        torch.save(state, latest_pt + ".tmp")
        os.replace(latest_pt + ".tmp", latest_pt)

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
    batch_indices = count(start_batch) if deadline is not None else range(start_batch, batches)
    for b_idx in batch_indices:
        if deadline is not None and time.monotonic() >= deadline:
            break
        src_name = stream_cycle[b_idx % len(stream_cycle)]
        cycle = b_idx // len(stream_cycle)
        batch_step = start_step if b_idx == start_batch else 0
        t_dl = time.time()
        if batch_step:
            recs = []
            print(f"Resuming batch {b_idx + 1} from step {batch_step}", flush=True)
        elif src_name == "quickdraw":
            cat = QUICKDRAW_CATEGORIES[cycle % len(QUICKDRAW_CATEGORIES)]
            print(f"\n=== Batch {b_idx + 1}/{batches} [quickdraw:{cat}] ===", flush=True)
            recs = _stream_quickdraw_batch(cat, limit=max(batch_items * 2, 40))
        else:
            items = catalogs[src_name]
            ord_arr = svg_order[src_name]
            slots = max(1, (len(ord_arr) + batch_items - 1) // batch_items)
            cur = (cycle % slots) * batch_items
            slice_ix = ord_arr[cur : cur + batch_items]
            print(f"\n=== Batch {b_idx + 1}/{batches} [{src_name}]: downloading {len(slice_ix)} SVGs -> deleting raw SVGs ===", flush=True)
            recs = _download_batch_and_extract([items[int(k)] for k in slice_ix], os.path.join(staging_root, f"b{b_idx}"))

        if not recs and not batch_step:
            print(f"  [skip] Batch {b_idx + 1} extracted 0 drawings ({time.time() - t_dl:.1f}s)", flush=True)
            continue
        for k, r in enumerate(recs):
            (replay_val if k % 8 == 0 and len(recs) > 1 else replay_train).append(r)
        if len(replay_train) > replay_max:
            replay_train = replay_train[-replay_max:]
        if len(replay_val) > 120:
            replay_val = replay_val[-120:]
        if not replay_val:
            replay_val = replay_train[:4]
        print(f"  Extracted {len(recs)} V2 drawings in {time.time() - t_dl:.1f}s | replay={len(replay_train)}/{len(replay_val)}", flush=True)

        ref_inks = [S.ink_length([p for p, *_ in r["styled"] if len(p) >= 2]) for r in replay_train[-30:]]
        ref_ink = float(np.mean(ref_inks)) if ref_inks else 1.0
        src_id = sources.index(src_name)

        model.train()
        mistakes_seen = []
        t_step = time.time()
        for s in range(batch_step + 1, steps_per_batch + 1):
            global_step += 1
            x, ctx, y, src = make_batch(replay_train, batch_size, rng, augment=True)
            x, ctx, y, src = x.to(dev), ctx.to(dev), y.to(dev), src.to(dev)
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(x, ctx, targets=y, source=src, return_hidden=(spatial_head is not None))
                logits, loss = out[0], out[1]
            if visual_loss_fn is not None:
                v_loss, gt_canvas = visual_loss_fn(logits, x, y, model.pen_deltas, down_id=P.DOWN, up_id=P.UP, geo_weight=0.06, raster_weight=0.20)
                loss = loss + v_loss
                if spatial_head is not None:
                    loss = loss + 0.15 * spatial_head(out[2].float(), y >= 0, gt_canvas)

            # Warmup-gated 2D visual-advantage shaping
            if global_step >= penalty_warmup and global_step % 15 == 0:
                pen_loss, m_list = _v2_mistake_penalty(
                    model, replay_train, v2_tok, lbl_enc, dev, ref_ink,
                    src_id=src_id, n_rollouts=2, penalty_weight=penalty_weight, tracker=tracker,
                )
                if m_list:
                    mistakes_seen.extend(m_list)
                if pen_loss is not None:
                    loss = loss + pen_loss

            scaler.scale(loss).backward()
            for opt in optimizers:
                scaler.unscale_(opt)
            params = [p for p in model.parameters() if p.requires_grad] + (list(spatial_head.parameters()) if spatial_head else [])
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            mult = (min(1.0, (global_step + 1) / train_cfg.warmup) if deadline is not None
                    else P.lr_multiplier(global_step, train_cfg))
            for opt in optimizers:
                for g in opt.param_groups:
                    g["lr"] = g.get("initial_lr", lr) * mult
                scaler.step(opt)
            scaler.update()

            if s == 1 or (print_every > 0 and s % print_every == 0):
                dt = time.time() - t_step
                per_step = dt if s == 1 else dt / print_every
                t_step = time.time()
                print(f"  step {s}/{steps_per_batch} (total {global_step}) | train={loss.item():.4f} | {per_step:.2f}s/step", flush=True)

            time_up = deadline is not None and time.monotonic() >= deadline
            if time_up or s % max(steps_per_batch // 2, 1) == 0 or s == steps_per_batch:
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
                    _export_v2_npz(best_pt, best_npz, bits=6 if mcfg.n_embd >= 512 else 8)
                    tag = " | SAVED_BEST"

                batch_done = s == steps_per_batch
                save_latest(b_idx + int(batch_done), 0 if batch_done else s)

                elapsed_m = (time.time() - t_start) / 60.0
                pen_str = f" | penalized={len(mistakes_seen)}({','.join(mistakes_seen[-3:])})"
                mistakes_seen.clear()
                print(
                    f"  step {s}/{steps_per_batch} (total {global_step}, {elapsed_m:.1f}m) | "
                    f"train={loss.item():.4f} val={val_l:.4f}{pen_str}{tag}",
                    flush=True,
                )
            if time_up:
                break

    if deadline is not None and global_step == initial_step:
        raise RuntimeError("Timed session completed without a training step. Check the data sources and time limit.")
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
    ap.add_argument("--penalty_weight", type=float, default=0.02)
    ap.add_argument("--resume", default=None, help="Path to ckpt_latest.pt to resume across Kaggle sessions")
    ap.add_argument("--from_sketch", default=None, help="Optional sketch.pt checkpoint to adapt via LoRA/QLoRA")
    ap.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--qlora_bits", type=int, default=0, choices=[0, 4, 8])
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--adapt_bytes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cnn_loss", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--print_every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=int, help="Keep training until this many seconds have elapsed")
    ap.add_argument("--require-cuda", action="store_true")
    args = ap.parse_args()
    if args.max_seconds is not None and args.max_seconds <= 0:
        ap.error("--max-seconds must be positive")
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
        from_sketch=args.from_sketch,
        use_lora=args.lora or args.qlora,
        qlora_bits=4 if args.qlora else args.qlora_bits,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        adapt_bytes=args.adapt_bytes,
        cnn_loss=args.cnn_loss,
        print_every=args.print_every,
        seed=args.seed,
        max_seconds=args.max_seconds,
        require_cuda=args.require_cuda,
    )


if __name__ == "__main__":
    main()
