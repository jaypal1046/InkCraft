"""InkCraft Kaggle GPU (30h/week) Train-From-Scratch Pipeline (Format-3 V2).

Designed for Kaggle T4 GPUs:
- Trains a compact ~8.5M-parameter Format-3 V2 model 100% from scratch (no old weights needed).
- Streams open-source datasets (OpenMoji + Twemoji + QuickDraw) and original full-body rigs,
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
import torch.distributed as dist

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
    save_v2_svg,
)
from tools.kaggle_curriculum import (CHAR_SOURCE, character_batch, character_holdout,
    svg_holdout, record_key, dedupe, fit_tokens, balanced_pick, benchmark_sample,
    trim_replay, timed_lr_multiplier, TRAIN_POSES, SKETCH_PROMPTS, ICON_PROMPTS)

QUICKDRAW_CATEGORIES = [
    "cat", "dog", "lion", "bear", "rabbit", "tiger", "elephant",
    "owl", "frog", "penguin", "dragon", "castle", "tree", "house",
    "sword", "lightning", "cloud",
    "bird", "fish", "horse", "monkey", "duck", "butterfly", "bee",
    "spider", "shark", "whale", "turtle", "snake", "car", "bicycle",
    "airplane", "boat", "train", "bus", "rocket", "sun", "moon",
    "star", "mountain", "flower", "cactus", "apple", "crown", "hat",
    "umbrella", "book", "chair",
]
QUICKDRAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/{cat}.ndjson"
_FLIP_UNSAFE_WORDS = (
    "left", "right", "arrow", "clock", "watch", "letter", "number",
    "flag", "keycap", "sign", "button", "symbol", "o’clock", "thirty",
)


def _can_flip_label(label: str) -> bool:
    low = (label or "").lower()
    return not any(w in low for w in _FLIP_UNSAFE_WORDS)


def _stream_quickdraw_batch(cat, limit=120, offset=0):
    """Stream up to `limit` recognized drawings for a QuickDraw category without saving to disk."""
    url = QUICKDRAW_URL.format(cat=urllib.parse.quote(cat))
    records = []
    try:
        with urllib.request.urlopen(url, timeout=25) as resp:
            seen = accepted = 0
            while len(records) < limit and seen < (offset + limit) * 4:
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
                    accepted += 1
                    if accepted <= offset:
                        continue
                    records.append({
                        "id": f"qd_{cat}_{row.get('key_id', accepted)}",
                        "label": cat,
                        "source": "quickdraw",
                        "styled": normed,
                    })
    except Exception as e:
        print(f"  [warn] QuickDraw '{cat}' skipped: {e}", flush=True)
    return records


def _ddp_broadcast_obj(obj, rank, world_size):
    if world_size <= 1:
        return obj
    box = [obj if rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _ddp_broadcast_module(module, world_size):
    if world_size <= 1 or module is None:
        return
    with torch.no_grad():
        for t in list(module.parameters()) + list(module.buffers()):
            dist.broadcast(t.data, src=0)


def _ddp_avg_grads(params, world_size):
    if world_size <= 1 or not params:
        return
    with torch.no_grad():
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        flat = torch.cat([p.grad.detach().reshape(-1) for p in params])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world_size)
        for p, avg in zip(params, flat.split([p.numel() for p in params])):
            p.grad.copy_(avg.view_as(p))


def _learn_initial_merges(catalogs, staging_root, grid, n_merges=512):
    """Fetch a small bootstrap sample from all sources, learn fresh V2 geometric BPE merges, then delete raw SVGs."""
    bootstrap = []
    for src_name, items in catalogs.items():
        if items:
            bootstrap.extend(items[:8])
    recs = _download_batch_and_extract(bootstrap, os.path.join(staging_root, "boot"))
    recs.extend(character_batch(0, 24))
    recs.extend(_stream_quickdraw_batch("cat", limit=40, offset=8))
    recs.extend(_stream_quickdraw_batch("castle", limit=40, offset=8))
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
    batch_size=16,
    n_layer=8,
    n_head=8,
    n_embd=256,
    max_seq=640,
    grid=0.0125,
    lr=6e-4,
    penalty_weight=0.02,
    penalty_every=60,
    replay_max=6000,
    char_weight=0.10,
    dropout=0.05,
    pen_pos_jitter=4,
    ema_decay=0.995,
    ema_every=10,
    lr_half_life=150_000,
    rewind_stale_steps=0,
    resume_path=None,
    from_sketch=None,
    use_lora=True,
    qlora_bits=0,
    lora_rank=8,
    lora_alpha=16.0,
    adapt_bytes=True,
    cnn_loss=True,
    siglip_eval=False,
    eval_guidance=None,
    eval_seeds=(5, 19),
    print_every=10,
    seed=0,
    max_seconds=None,
    require_cuda=False,
):
    session_start = time.monotonic()
    deadline = session_start + max_seconds if max_seconds is not None else None
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = rank == 0
    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dev = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            dev = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        use_amp = dev.type == "cuda"
    else:
        dev = P.resolve_device("auto")
        use_amp = str(dev).startswith("cuda")
    if require_cuda and not use_amp:
        raise RuntimeError("Kaggle did not allocate a CUDA GPU")
    if is_main:
        os.makedirs(out_dir, exist_ok=True)
        print(f"Device: {dev} | AMP={use_amp} | world_size={world_size}", flush=True)
    staging_root = os.path.join(out_dir, "_staging")

    enabled_svg_sources = ("openmoji", "twemoji")
    if is_main:
        all_catalogs = _build_source_catalogs(staging_root, enabled_svg_sources)
        catalogs = {name: [item for item in items if not svg_holdout(item)]
                    for name, items in all_catalogs.items()}
        holdout_catalogs = {name: [item for item in items if svg_holdout(item)]
                            for name, items in all_catalogs.items()}
    else:
        catalogs, holdout_catalogs = {}, {}
    sources = ["", "openmoji", "openpeeps", "twemoji", "quickdraw"]
    rng = np.random.default_rng(seed + rank)

    latest_pt = os.path.join(out_dir, "ckpt_latest.pt")
    best_pt = os.path.join(out_dir, "inkcraft_v2_best.pt")
    best_npz = os.path.join(out_dir, "inkcraft_v2_best.npz")
    metrics_path = os.path.join(out_dir, "metrics.jsonl")

    def append_metrics(entry):
        if not is_main:
            return
        row = {"ts": round(time.time(), 1), **entry}
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")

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
    curriculum_version = 3
    migrated = False
    if resume_path and os.path.exists(resume_path):
        if is_main:
            print(f"Resuming from {resume_path}...", flush=True)
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        merges = saved["merges"]
        data_cfg = P.DataConfig(**saved["data_config"])
        grid = data_cfg.grid
        sources = list(saved.get("sources") or sources)
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        mcfg = P.ModelConfig(**saved["model_config"])
        mcfg.pen_pos_jitter = pen_pos_jitter
        mcfg.dropout = dropout
        # Rotary positions have no learned length-dependent weights; preserve all weights.
        max_seq = max(max_seq, data_cfg.max_seq_length)
        mcfg.block_size = data_cfg.max_seq_length = max_seq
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
        if saved.get("curriculum_version") == curriculum_version:
            replay_train = saved.get("replay_train", [])
            replay_val = saved.get("replay_val", [])
        else:
            # Old validation was rolling and contained atom-only characters. Do not
            # carry its score, replay or partial batch into the new data protocol.
            best_val = float("inf")
            start_batch += int(bool(saved.get("batch_step", 0)))
            saved["batch_step"] = 0
            migrated = True
            if is_main:
                print("Migrating v1 checkpoint: preserving weights and optimizer, rebuilding replay/validation", flush=True)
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
        # Optional self-healing rewind: if ckpt_latest drifted far past the best saved checkpoint
        # without beating it (e.g. Version 5: 197k vs 85k), recover best weights & reset stale moments.
        if rewind_stale_steps and os.path.isfile(best_pt) and not L.has_lora(model):
            prior = torch.load(best_pt, map_location="cpu", weights_only=False)
            prior_step = prior.get("step")
            if prior_step is not None and (global_step - int(prior_step)) > int(rewind_stale_steps):
                cur_sd = model.state_dict()
                pri_sd = prior.get("model", {})
                if set(cur_sd.keys()) == set(pri_sd.keys()) and all(cur_sd[k].shape == pri_sd[k].shape for k in cur_sd):
                    model.load_state_dict({k: v.to(dev) for k, v in pri_sd.items()})
                    global_step = int(prior_step)
                    saved.pop("ema_model", None)
                    saved["ema_updates"] = 0
                    if L.has_lora(model):
                        optimizers = L.make_lora_optimizer(model, lr=lr, weight_decay=0.01)
                    else:
                        optimizers = P.make_optimizers(model, train_cfg)
                    if spatial_head is not None:
                        optimizers[0].add_param_group({"params": list(spatial_head.parameters()), "lr": lr, "initial_lr": lr, "weight_decay": 0.0})
                    if is_main:
                        print(
                            f"Rewound stale checkpoint from step {saved.get('step')} -> best step {global_step} "
                            f"(reset optimizer moments and EMA)",
                            flush=True,
                        )
            del prior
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
        mcfg.block_size = max_seq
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
        if is_main:
            merges, boot_recs = _learn_initial_merges(catalogs, staging_root, grid, n_merges=512)
        else:
            merges, boot_recs = None, None
        merges, boot_recs = _ddp_broadcast_obj((merges, boot_recs), rank, world_size)
        replay_train.extend(boot_recs)
        v2_tok = V2Tokenizer(grid=grid, merges=merges)
        data_cfg = P.DataConfig(
            dataset=",".join(sources[1:]), vectors="", grid=grid,
            max_seq_length=max_seq, max_text_length=40, text_end=True, label_drop=0.1,
        )
        lbl_enc = P.Labels(data_cfg)
        mcfg = P.ModelConfig(
            n_layer=n_layer, n_head=n_head, n_embd=n_embd, n_sources=len(sources),
            pen_rotary=True, pen_pos_jitter=pen_pos_jitter, dropout=dropout,
            vocab_size=v2_tok.vocab_size, block_size=max_seq,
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
    siglip_scorer = V.SiglipVisualScorer() if (siglip_eval and is_main) else None
    tracker = V.VisualAdvantageTracker()
    penalty_warmup = max(60, total_steps // 10)
    _ddp_broadcast_module(model, world_size)
    _ddp_broadcast_module(spatial_head, world_size)
    if is_main:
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

    if not replay_val:
        if is_main:
            replay_val = character_holdout()
            for name, items in holdout_catalogs.items():
                # Prioritize named icon prompts, then use deterministic reserve candidates.
                ordered = sorted(items, key=lambda item: (item[1] not in ICON_PROMPTS, item[3]))
                recs = _download_batch_and_extract(ordered[:36], os.path.join(staging_root, f"val_{name}"))
                replay_val.extend(sorted(recs, key=lambda r: (r["label"] not in ICON_PROMPTS, record_key(r)))[:12])
            for cat in dict.fromkeys((*SKETCH_PROMPTS, *QUICKDRAW_CATEGORIES[:8])):
                replay_val.extend(_stream_quickdraw_batch(cat, limit=2))
        replay_val = _ddp_broadcast_obj(replay_val, rank, world_size)
    def fitting(records):
        return [r for r in dedupe(records) if fit_tokens(r, v2_tok, max_seq) is not None]
    replay_val = fitting(replay_val)
    replay_train = fitting(replay_train)
    val_keys = {record_key(r) for r in replay_val}
    val_groups = {name: [r for r in replay_val if r["source"] == name] for name in sources[1:]}
    if any(not group for group in val_groups.values()):
        raise RuntimeError("Fixed validation lacks a source; retry when all datasets are reachable")
    if is_main:
        print("Fixed validation counts:", {name: len(group) for name, group in val_groups.items()}, flush=True)
    # Order is a function of the source catalog, not of restored augmentation RNG.
    svg_order = {s: np.random.default_rng(seed).permutation(len(items)) for s, items in catalogs.items()}
    stream_cycle = ["openmoji", "openpeeps", "twemoji", "quickdraw"]
    if "rng_state" in saved and is_main:
        rng.bit_generator.state = saved["rng_state"]
    start_step = int(saved.get("batch_step", 0))
    if start_step and saved.get("steps_per_batch") != steps_per_batch:
        raise ValueError("Resume a partial batch with the same --steps_per_batch")
    use_ema = ema_decay > 0 and not L.has_lora(model)
    ema_state = None
    ema_updates = 0
    if use_ema:
        raw_ema = saved.get("ema_model")
        if raw_ema is not None:
            ema_state = {
                k: v.detach().float().clone() if v.is_floating_point() else v.detach().clone()
                for k, v in raw_ema.items()
            }
            ema_updates = int(saved.get("ema_updates", 0))
        else:
            ema_state = {
                k: v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
    initial_step = global_step
    del saved

    def update_ema():
        nonlocal ema_updates
        if not use_ema:
            return
        ema_updates += 1
        d = min(ema_decay ** ema_every, (1.0 + ema_updates) / (10.0 + ema_updates))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k in ema_state and ema_state[k].is_floating_point():
                    ema_state[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)
                else:
                    ema_state[k] = v.detach().cpu().clone()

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
            "curriculum_version": curriculum_version,
            "replay_train": replay_train,
            "replay_val": replay_val,
            "rng_state": rng.bit_generator.state,
            "scaler": scaler.state_dict(),
        }
        if ema_state is not None:
            state["ema_model"] = ema_state
            state["ema_updates"] = ema_updates
        if lora_cfg is not None:
            state["lora_cfg"] = lora_cfg
        if spatial_head is not None:
            state["spatial_head"] = {k: v.cpu() for k, v in spatial_head.state_dict().items()}
        torch.save(state, latest_pt + ".tmp")
        os.replace(latest_pt + ".tmp", latest_pt)

    def make_batch(pool, n_b, b_rng, augment=True, exact=False):
        xs, ys, ctxs, srcs = [], [], [], []
        for j in range(n_b):
            rec = pool[j] if exact else balanced_pick(pool, b_rng, character_weight=char_weight)
            allow_flip = augment and _can_flip_label(rec["label"])
            st_use = _augment_styled(rec["styled"], b_rng, allow_flip=allow_flip) if augment else rec["styled"]
            toks = v2_tok.encode_styled(st_use)
            if len(toks) > max_seq - 2:
                toks = fit_tokens(rec, v2_tok, max_seq)
            if toks is None or len(toks) == 0:
                raise RuntimeError(f"Unusable training record {record_key(rec)}")
            x = torch.full((max_seq,), v2_tok.PAD, dtype=torch.long)
            y = torch.full((max_seq,), P.IGNORE_INDEX, dtype=torch.long)
            n = len(toks)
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

    def evaluate(generate=False, eval_step=None):
        model.eval()
        losses = {}
        with torch.inference_mode():
            for name, group in val_groups.items():
                total, tokens = 0., 0
                for start in range(0, len(group), batch_size):
                    part = group[start:start+batch_size]
                    vx, vc, vy, vs = make_batch(part, len(part), np.random.default_rng(7), augment=False, exact=True)
                    count_tokens = int((vy != P.IGNORE_INDEX).sum())
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, loss = model(vx.to(dev), vc.to(dev), targets=vy.to(dev), source=vs.to(dev))
                    total += float(loss) * count_tokens
                    tokens += count_tokens
                losses[name] = total / tokens
            mean_loss = float(np.mean(list(losses.values())))
            if not generate:
                return mean_loss, None
            sample = benchmark_sample(val_groups)
            ctx = torch.stack([torch.from_numpy(lbl_enc.encode(r["label"])) for r in sample]).to(dev)
            src = torch.tensor([sources.index(r["source"]) for r in sample], device=dev)
            guidance = (2.0 if data_cfg.label_drop > 0 else 1.0) if eval_guidance is None else float(eval_guidance)
            blank = torch.from_numpy(lbl_enc.encode(""))[None].to(dev) if guidance != 1.0 else None
            seeds = tuple(int(s) for s in (eval_seeds or (5,)))
            rows, drawings, pred_styleds = [], [], []
            for seed_idx, ev_seed in enumerate(seeds):
                with torch.amp.autocast("cuda", enabled=use_amp):
                    generated = model.generate(torch.full((len(sample), 1), v2_tok.BOS, device=dev, dtype=torch.long),
                        ctx, max_seq - 1, temperature=.5, top_k=8, end_token=v2_tok.END,
                        pad_token=v2_tok.PAD, source=src, guidance=guidance, blank=blank,
                        generator=torch.Generator(device=dev).manual_seed(ev_seed))
                seed_styleds = []
                for rec, out in zip(sample, generated.cpu().numpy()):
                    gen = out[1:]
                    ends = np.flatnonzero(gen == v2_tok.END)
                    done = bool(len(ends))
                    gen = gen[:ends[0]] if done else gen
                    styled = v2_tok.decode_styled(gen[gen < v2_tok.PAD])
                    seed_styleds.append(styled)
                    gt = [p for p, *_ in rec["styled"]]
                    pred = [p for p, *_ in styled if len(p) >= 2]
                    pred_pts = S.to_points(pred) if pred else np.zeros((0, 3), np.float32)
                    score, reason = V.score_rollout_visual(pred_pts, S.to_points(gt), gen, done, S.ink_length(gt), len(gt))
                    rows.append({"source": rec["source"], "prompt": rec["label"], "reference": rec["id"],
                                 "seed": ev_seed, "score": score, "ended": done, "issue": reason})
                    if seed_idx == 0:
                        drawings.extend([rec["styled"], styled])
                pred_styleds.append(seed_styleds)
            siglip_summary = None
            if siglip_scorer is not None:
                try:
                    t_sims, r_sims = [], []
                    for seed_idx, seed_styleds in enumerate(pred_styleds):
                        sem = siglip_scorer.score_drawings(
                            seed_styleds, [r["label"] for r in sample], [r["styled"] for r in sample]
                        )
                        offset = seed_idx * len(sample)
                        for j, s in enumerate(sem):
                            rows[offset + j]["siglip_text"] = s["text_sim"]
                            rows[offset + j]["siglip_ref"] = s["ref_sim"]
                            t_sims.append(s["text_sim"])
                            if s["ref_sim"] is not None:
                                r_sims.append(s["ref_sim"])
                    siglip_summary = {
                        "text_sim": float(np.mean(t_sims)),
                        "ref_sim": float(np.mean(r_sims)) if r_sims else None,
                    }
                except Exception as exc:
                    print(f"  [warn] SigLIP eval skipped: {exc}", flush=True)
            metrics = {}
            for name in val_groups:
                part = [r for r in rows if r["source"] == name]
                metrics[name] = {"count": len(part), "visual_proxy": float(np.mean([r["score"] for r in part])),
                                 "completion_rate": float(np.mean([r["ended"] for r in part]))}
            visual = float(np.mean([m["visual_proxy"] for m in metrics.values()]))
            completion = float(np.mean([m["completion_rate"] for m in metrics.values()]))
            combined = mean_loss + (1 - visual) + .5 * (1 - completion)
            report = {"step": global_step if eval_step is None else eval_step, "curriculum_version": curriculum_version,
                      "val_loss": losses, "macro_loss": mean_loss, "visual_proxy": visual,
                      "completion_rate": completion, "selection_score": combined, "guidance": guidance,
                      "seeds": list(seeds), "by_source": metrics, "samples": rows}
            if siglip_summary is not None:
                report["siglip"] = siglip_summary
            print("Fixed generated evaluation:", json.dumps(report), flush=True)
            save_v2_svg(drawings, 2, os.path.join(out_dir, "evaluation.svg"))
            with open(os.path.join(out_dir, "evaluation.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            append_metrics({
                "kind": "eval",
                "step": report["step"],
                "macro_loss": round(mean_loss, 5),
                "visual_proxy": round(visual, 5),
                "completion_rate": round(completion, 5),
                "selection_score": round(combined, 5),
                "guidance": guidance,
                "seeds": list(seeds),
                **({"siglip": siglip_summary} if siglip_summary is not None else {}),
            })
            return mean_loss, combined

    # Compare the previous best export with the new protocol before changing it.
    # Preserve the previous best weights if a new candidate is worse.
    if migrated and os.path.isfile(best_pt) and not L.has_lora(model):
        if is_main:
            training_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            prior = torch.load(best_pt, map_location="cpu", weights_only=False)
            model.load_state_dict(prior["model"])
            _, best_val = evaluate(generate=True, eval_step=prior.get("step"))
            for ext in ("json", "svg"):
                shutil.copy2(os.path.join(out_dir, f"evaluation.{ext}"), os.path.join(out_dir, f"best-evaluation.{ext}"))
                shutil.copy2(os.path.join(out_dir, f"evaluation.{ext}"), os.path.join(out_dir, f"baseline-evaluation.{ext}"))
            model.load_state_dict(training_weights)
            del training_weights, prior
            print(f"Previous best checkpoint benchmark: {best_val:.4f}", flush=True)
        best_val = _ddp_broadcast_obj(best_val, rank, world_size)

    t_start = time.time()
    batch_indices = count(start_batch) if deadline is not None else range(start_batch, batches)
    for b_idx in batch_indices:
        stop_now = bool(deadline is not None and time.monotonic() >= deadline) if is_main else False
        if _ddp_broadcast_obj(stop_now, rank, world_size):
            break
        src_name = stream_cycle[b_idx % len(stream_cycle)]
        cycle = b_idx // len(stream_cycle)
        batch_step = start_step if b_idx == start_batch else 0
        t_dl = time.time()
        if is_main:
            if batch_step:
                recs = []
                print(f"Resuming batch {b_idx + 1} from step {batch_step}", flush=True)
            elif src_name == CHAR_SOURCE:
                recs = character_batch(cycle + 1, batch_items, poses=TRAIN_POSES)
                print(f"\n=== Batch {b_idx + 1} [full-body characters]: {len(recs)} original pose-labelled drawings ===", flush=True)
            elif src_name == "quickdraw":
                cat = QUICKDRAW_CATEGORIES[cycle % len(QUICKDRAW_CATEGORIES)]
                b_label = f"{b_idx + 1}" if deadline is not None else f"{b_idx + 1}/{batches}"
                print(f"\n=== Batch {b_label} [quickdraw:{cat}] ===", flush=True)
                recs = _stream_quickdraw_batch(cat, limit=max(batch_items * 2, 40),
                                                offset=8 + ((cycle // len(QUICKDRAW_CATEGORIES)) % 32) * max(batch_items * 2, 40))
            else:
                items = catalogs[src_name]
                ord_arr = svg_order[src_name]
                slots = max(1, (len(ord_arr) + batch_items - 1) // batch_items)
                cur = (cycle % slots) * batch_items
                slice_ix = ord_arr[cur : cur + batch_items]
                b_label = f"{b_idx + 1}" if deadline is not None else f"{b_idx + 1}/{batches}"
                print(f"\n=== Batch {b_label} [{src_name}]: downloading {len(slice_ix)} SVGs -> deleting raw SVGs ===", flush=True)
                recs = _download_batch_and_extract([items[int(k)] for k in slice_ix], os.path.join(staging_root, f"b{b_idx}"))
        else:
            recs = []
        recs = _ddp_broadcast_obj(recs, rank, world_size)

        if not recs and not batch_step:
            if is_main:
                print(f"  [skip] Batch {b_idx + 1} extracted 0 drawings ({time.time() - t_dl:.1f}s)", flush=True)
            continue
        incoming = [r for r in fitting(recs) if record_key(r) not in val_keys]
        if recs and not incoming:
            if is_main:
                print("  [skip] No complete training sequences fit the token budget", flush=True)
            continue
        replay_train = dedupe(replay_train + incoming)
        # Keep label diversity per source so busy streams never evict older categories.
        limit = max(1, replay_max // (len(sources) - 1))
        replay_train = trim_replay(replay_train, sources[1:], limit)
        if not replay_train:
            continue
        if is_main:
            print(f"  Extracted {len(recs)} V2 drawings in {time.time() - t_dl:.1f}s | replay={len(replay_train)}/{len(replay_val)}", flush=True)

        src_pool = [r for r in replay_train if r["source"] == src_name]
        ref_inks = [S.ink_length([p for p, *_ in r["styled"] if len(p) >= 2]) for r in src_pool[-30:]]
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
                v_loss, gt_canvas = visual_loss_fn(
                    logits, x, y, model.pen_deltas,
                    down_id=P.DOWN, up_id=P.UP, geo_weight=0.06, raster_weight=0.20,
                    style_base=v2_tok.style_base,
                )
                loss = loss + v_loss
                if spatial_head is not None:
                    loss = loss + 0.15 * spatial_head(out[2].float(), y >= 0, gt_canvas)

            # Warmup-gated 2D visual-advantage shaping
            if src_pool and penalty_every > 0 and global_step >= penalty_warmup and global_step % penalty_every == 0:
                pen_loss, m_list = _v2_mistake_penalty(
                    model, src_pool, v2_tok, lbl_enc, dev, ref_ink,
                    src_id=src_id, n_rollouts=max(1, 2 // world_size), penalty_weight=penalty_weight, tracker=tracker,
                )
                if m_list:
                    mistakes_seen.extend(m_list)
                if pen_loss is not None:
                    loss = loss + pen_loss

            scaler.scale(loss).backward()
            params = [p for p in model.parameters() if p.requires_grad] + (list(spatial_head.parameters()) if spatial_head else [])
            _ddp_avg_grads(params, world_size)
            for opt in optimizers:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            mult = (timed_lr_multiplier(global_step, train_cfg.warmup, time.monotonic() - session_start,
                                        max_seconds, half_life_steps=lr_half_life)
                    if deadline is not None
                    else P.lr_multiplier(global_step, train_cfg))
            for opt in optimizers:
                for g in opt.param_groups:
                    g["lr"] = g.get("initial_lr", lr) * mult
                scaler.step(opt)
            scaler.update()
            if ema_every > 0 and global_step % ema_every == 0:
                update_ema()

            if is_main and (s == 1 or (print_every > 0 and s % print_every == 0)):
                dt = time.time() - t_step
                per_step = dt if s == 1 else dt / print_every
                t_step = time.time()
                print(f"  step {s}/{steps_per_batch} (total {global_step}) | train={loss.item():.4f} | {per_step:.2f}s/step", flush=True)

            time_up = bool(deadline is not None and time.monotonic() >= deadline) if is_main else False
            time_up = _ddp_broadcast_obj(time_up, rank, world_size)
            if time_up or s % max(steps_per_batch // 2, 1) == 0 or s == steps_per_batch:
                if is_main:
                    check_samples = time_up or not np.isfinite(best_val) or (b_idx % 10 == 0 and s == steps_per_batch)
                    backup = None
                    if ema_state is not None and ema_updates > 0:
                        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        model.load_state_dict({k: v.to(dev) for k, v in ema_state.items()})
                    try:
                        val_l, combined = evaluate(generate=check_samples)
                        tag = ""
                        if combined is not None and combined < best_val:
                            best_val = combined
                            P.save_checkpoint(best_pt, model.cpu(), asdict(data_cfg), merges, step=global_step, sources=sources)
                            model.to(dev)
                            _export_v2_npz(best_pt, best_npz, bits=6 if mcfg.n_embd >= 512 else 8)
                            shutil.copy2(os.path.join(out_dir, "evaluation.json"), os.path.join(out_dir, "best-evaluation.json"))
                            shutil.copy2(os.path.join(out_dir, "evaluation.svg"), os.path.join(out_dir, "best-evaluation.svg"))
                            tag = " | SAVED_BEST (fixed loss + visual proxy)"
                    finally:
                        if backup is not None:
                            model.load_state_dict(backup)
                            del backup
                    model.train()

                    batch_done = s == steps_per_batch
                    save_latest(b_idx + int(batch_done), 0 if batch_done else s)

                    elapsed_m = (time.time() - t_start) / 60.0
                    append_metrics({
                        "kind": "val",
                        "step": global_step,
                        "batch_idx": b_idx + 1,
                        "elapsed_m": round(elapsed_m, 2),
                        "train_loss": round(float(loss.item()), 5),
                        "val_loss": round(float(val_l), 5),
                        "lr": float(lr * mult),
                        "replay_train": len(replay_train),
                        "replay_val": len(replay_val),
                        "saved_best": bool(tag),
                    })
                    pen_str = f" | penalized={len(mistakes_seen)}({','.join(mistakes_seen[-3:])})"
                    mistakes_seen.clear()
                    print(
                        f"  step {s}/{steps_per_batch} (total {global_step}, {elapsed_m:.1f}m) | "
                        f"train={loss.item():.4f} val={val_l:.4f} lr={lr * mult:.2e}{pen_str}{tag}",
                        flush=True,
                    )
                else:
                    mistakes_seen.clear()
                if world_size > 1:
                    dist.barrier()
            if time_up:
                break

    if deadline is not None and global_step == initial_step:
        raise RuntimeError("Timed session completed without a training step. Check the data sources and time limit.")
    if is_main:
        if os.path.exists(staging_root):
            shutil.rmtree(staging_root, ignore_errors=True)
        print(f"\nKaggle training finished! Download C++ model -> {best_npz}", flush=True)
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description="InkCraft Kaggle GPU (30h/wk) Train-From-Scratch Pipeline")
    ap.add_argument("--out", default="/kaggle/working/inkcraft_v2")
    ap.add_argument("--batches", type=int, default=120)
    ap.add_argument("--batch_items", type=int, default=24)
    ap.add_argument("--steps_per_batch", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--n_layer", type=int, default=8)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--max_seq", type=int, default=640)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--penalty_weight", type=float, default=0.02)
    ap.add_argument("--penalty_every", type=int, default=60, help="Run rollout mistake shaping every N steps (0 disables)")
    ap.add_argument("--replay_max", type=int, default=6000, help="Total label-balanced replay buffer size across sources")
    ap.add_argument("--char-weight", type=float, default=0.10, help="Sampling share for procedural character rigs in balanced_pick")
    ap.add_argument("--rewind-stale-steps", type=int, default=0, help="If >0 and resume is >N steps past inkcraft_v2_best.pt, rewind to best weights")
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--pen_pos_jitter", type=int, default=4)
    ap.add_argument("--ema_decay", type=float, default=0.995, help="EMA decay per step (0 disables)")
    ap.add_argument("--ema_every", type=int, default=10)
    ap.add_argument("--lr_half_life", type=int, default=150_000, help="Cross-session global LR half-life in steps (0 disables)")
    ap.add_argument("--resume", default=None, help="Path to ckpt_latest.pt to resume across Kaggle sessions")
    ap.add_argument("--from_sketch", default=None, help="Optional sketch.pt checkpoint to adapt via LoRA/QLoRA")
    ap.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--qlora_bits", type=int, default=0, choices=[0, 4, 8])
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--adapt_bytes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--cnn_loss", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--siglip-eval", action="store_true", help="Score generated RGB drawings with SigLIP during evaluation")
    ap.add_argument("--eval-guidance", type=float, default=None, help="CFG guidance scale for generated eval (default 2.0 when label_drop > 0)")
    ap.add_argument("--eval-seeds", default="5,19", help="Comma-separated RNG seeds for generated eval averaging")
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
        penalty_every=args.penalty_every,
        replay_max=args.replay_max,
        char_weight=args.char_weight,
        rewind_stale_steps=args.rewind_stale_steps,
        dropout=args.dropout,
        pen_pos_jitter=args.pen_pos_jitter,
        ema_decay=args.ema_decay,
        ema_every=args.ema_every,
        lr_half_life=args.lr_half_life,
        resume_path=args.resume,
        from_sketch=args.from_sketch,
        use_lora=args.lora or args.qlora,
        qlora_bits=4 if args.qlora else args.qlora_bits,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        adapt_bytes=args.adapt_bytes,
        cnn_loss=args.cnn_loss,
        siglip_eval=args.siglip_eval,
        eval_guidance=args.eval_guidance,
        eval_seeds=tuple(int(s.strip()) for s in args.eval_seeds.split(",") if s.strip()) or (5,),
        print_every=args.print_every,
        seed=args.seed,
        max_seconds=args.max_seconds,
        require_cuda=args.require_cuda,
    )


if __name__ == "__main__":
    main()
