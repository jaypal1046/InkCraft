"""Prepare character stroke datasets (from SVGs or demo poses) and train/fine-tune InkCraft for consistent characters."""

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


def _parse_svg_paths(svg_path):
    """Extract polyline strokes from simple SVG <path d='M... L...'> and <polyline> elements."""
    tree = ET.parse(svg_path)
    root = tree.getroot()
    out = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "path" and "d" in elem.attrib:
            # Split into subpaths on M/m
            d = elem.attrib["d"]
            for sub in re.split(r"(?=[Mm])", d.strip()):
                sub = sub.strip()
                if not sub:
                    continue
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", sub)]
                if len(nums) >= 4:
                    pts = np.array(nums[: len(nums) - len(nums) % 2], dtype=float).reshape(-1, 2)
                    out.append(pts)
        elif tag in ("polyline", "polygon") and "points" in elem.attrib:
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", elem.attrib["points"])]
            if len(nums) >= 4:
                pts = np.array(nums[: len(nums) - len(nums) % 2], dtype=float).reshape(-1, 2)
                if tag == "polygon":
                    pts = np.vstack([pts, pts[:1]])
                out.append(pts)
    return out


def _circle(cx, cy, r, n=18):
    t = np.linspace(0, 2 * np.pi, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def _arc(cx, cy, r, a0, a1, n=10):
    t = np.linspace(a0, a1, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def _demo_character_records(name, variants=24, seed=0):
    """Generate synthetic pose/expression stroke variations for a character (hero or buddy)."""
    rng = np.random.default_rng(seed)
    poses = ["standing", "happy", "running", "shocked"]
    records = []
    for v in range(variants):
        for pose in poses:
            jitter = lambda s: s + rng.normal(0, 0.008, size=s.shape)
            strokes = []
            if name == "hero":
                # Round head + spiky hair + cape/body
                strokes.append(jitter(_circle(0.5, 0.25, 0.14)))
                strokes.append(jitter(np.array([[0.38, 0.14], [0.43, 0.05], [0.5, 0.12], [0.57, 0.05], [0.62, 0.14]])))
                # Eyes
                strokes.append(jitter(np.array([[0.45, 0.23], [0.45, 0.25]])))
                strokes.append(jitter(np.array([[0.55, 0.23], [0.55, 0.25]])))
                # Expression
                if pose == "happy":
                    strokes.append(jitter(_arc(0.5, 0.28, 0.06, 0.2, np.pi - 0.2)))
                elif pose == "shocked":
                    strokes.append(jitter(_circle(0.5, 0.31, 0.035, 12)))
                else:
                    strokes.append(jitter(np.array([[0.46, 0.31], [0.54, 0.31]])))
                # Body & limbs
                lean = 0.08 if pose == "running" else 0.0
                strokes.append(jitter(np.array([[0.5, 0.39], [0.5 - lean, 0.68]])))
                if pose == "happy":
                    strokes.append(jitter(np.array([[0.35, 0.38], [0.5, 0.48], [0.65, 0.38]])))
                elif pose == "running":
                    strokes.append(jitter(np.array([[0.36, 0.55], [0.5, 0.48], [0.66, 0.42]])))
                else:
                    strokes.append(jitter(np.array([[0.36, 0.55], [0.5, 0.48], [0.64, 0.55]])))
                strokes.append(jitter(np.array([[0.4 - lean, 0.9], [0.5 - lean, 0.68], [0.62 + lean, 0.9]])))
            else:
                # Buddy: boxy robot head + antenna + visor
                strokes.append(jitter(np.array([[0.36, 0.14], [0.64, 0.14], [0.64, 0.36], [0.36, 0.36], [0.36, 0.14]])))
                strokes.append(jitter(np.array([[0.5, 0.14], [0.5, 0.05]])))
                strokes.append(jitter(_circle(0.5, 0.04, 0.02, 10)))
                strokes.append(jitter(np.array([[0.40, 0.23], [0.60, 0.23]])))
                if pose == "happy":
                    strokes.append(jitter(_arc(0.5, 0.27, 0.05, 0.2, np.pi - 0.2)))
                elif pose == "shocked":
                    strokes.append(jitter(_circle(0.5, 0.30, 0.03, 12)))
                else:
                    strokes.append(jitter(np.array([[0.44, 0.30], [0.56, 0.30]])))
                # Boxy torso + legs
                strokes.append(jitter(np.array([[0.38, 0.38], [0.62, 0.38], [0.62, 0.68], [0.38, 0.68], [0.38, 0.38]])))
                if pose == "running":
                    strokes.append(jitter(np.array([[0.32, 0.88], [0.44, 0.68]])))
                    strokes.append(jitter(np.array([[0.56, 0.68], [0.70, 0.86]])))
                else:
                    strokes.append(jitter(np.array([[0.43, 0.68], [0.43, 0.90]])))
                    strokes.append(jitter(np.array([[0.57, 0.68], [0.57, 0.90]])))

            normed = S.normalize(strokes)
            records.append({
                "id": f"{name}_{pose}_{v:03d}",
                "label": pose,
                "strokes": normed,
            })
    return records


def _trace_skeleton_strokes(mask, min_pts=3, simplify_tol=2.0):
    """Trace a 2D boolean skeleton/ink mask into simplified (N, 2) polylines."""
    from skimage.morphology import skeletonize

    skel = skeletonize(mask)
    ys, xs = np.nonzero(skel)
    unvisited = set(zip(ys.tolist(), xs.tolist()))
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    strokes = []

    while unvisited:
        # Prefer endpoints (degree <= 1) as start points for cleaner strokes
        start = None
        for pt in unvisited:
            deg = sum((pt[0] + dy, pt[1] + dx) in unvisited for dy, dx in nbrs)
            if deg <= 1:
                start = pt
                break
        if start is None:
            start = next(iter(unvisited))

        path = [start]
        unvisited.remove(start)
        cur = start
        while True:
            nxt = None
            for dy, dx in nbrs:
                cand = (cur[0] + dy, cur[1] + dx)
                if cand in unvisited:
                    nxt = cand
                    break
            if nxt is None:
                break
            unvisited.remove(nxt)
            path.append(nxt)
            cur = nxt

        if len(path) >= min_pts:
            pts = np.array([[p[1], p[0]] for p in path], dtype=float)
            keep = S.corners(pts, simplify_tol)
            pts = pts[keep]
            if len(pts) >= 2:
                strokes.append(pts)
    return strokes


def build_parquet_from_image(
    img_path,
    out_parquet,
    labels=None,
    rows=1,
    cols=1,
    crop_bottom=0.0,
    threshold=180,
    repeat=6,
    preview_svg=None,
):
    """Extract B/W ink strokes from a single image or R x C grid into a .sketch.parquet dataset."""
    from PIL import Image

    img = Image.open(img_path).convert("L")
    arr = np.asarray(img)
    if crop_bottom > 0.0:
        arr = arr[: int(arr.shape[0] * (1.0 - crop_bottom)), :]

    H, W = arr.shape
    cell_h, cell_w = H // rows, W // cols
    rng = np.random.default_rng(0)
    records = []
    preview_drawings = []

    idx = 0
    for r in range(rows):
        for c in range(cols):
            cell = arr[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            mask = cell < threshold
            stks = _trace_skeleton_strokes(mask)
            normed = S.normalize(stks)
            if not normed:
                idx += 1
                continue
            label = labels[idx] if (labels and idx < len(labels)) else f"character_{idx + 1}"
            preview_drawings.append(S.to_points(normed))
            for rep in range(repeat):
                if rep == 0:
                    s_use = normed
                else:
                    s_use = S.normalize([s + rng.normal(0, 0.004, size=s.shape) for s in normed])
                records.append({"id": f"char_{idx:02d}_{rep:02d}", "label": label, "strokes": s_use})
            idx += 1

    if not records:
        raise SystemExit(f"No ink strokes extracted from {img_path}")
    os.makedirs(os.path.dirname(os.path.abspath(out_parquet)), exist_ok=True)
    S.save_strokes(records, out_parquet)
    print(f"Extracted {idx} cells ({len(records)} records) -> {out_parquet}")
    if preview_svg and preview_drawings:
        mini.svg(mini.sheet(preview_drawings, cols), preview_svg, stroke=1.6, color="#111")
        print(f"Saved extraction preview -> {preview_svg}")


def build_parquet_from_svgs(svg_dir, out_parquet):
    """Convert a folder of <label>_001.svg files into a .sketch.parquet dataset."""
    files = sorted(glob.glob(os.path.join(svg_dir, "*.svg")))
    if not files:
        raise SystemExit(f"No .svg files found in {svg_dir}")
    records = []
    for idx, fp in enumerate(files):
        stem = os.path.splitext(os.path.basename(fp))[0]
        label = re.sub(r"[_-]?\d+$", "", stem).replace("_", " ").strip() or stem
        strokes = _parse_svg_paths(fp)
        normed = S.normalize(strokes)
        if normed:
            records.append({"id": f"{stem}_{idx:04d}", "label": label, "strokes": normed})
    os.makedirs(os.path.dirname(os.path.abspath(out_parquet)), exist_ok=True)
    S.save_strokes(records, out_parquet)
    print(f"Saved {len(records)} drawings -> {out_parquet}")


def _ensure_siglip_vectors(paths):
    """Create <stem>.vectors.parquet using siglip-text.npz if missing."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import vectors as V
    from inference.words import Words

    missing = [p for p in paths if not V.fresh(p, quiet=True)]
    if not missing:
        return
    words = Words("siglip-text.npz")
    cache = {}
    for p in missing:
        f = S.StrokeFile(p)
        labels = [f.tables["label"][j] for j in f.cols["label"]]
        vecs = []
        for lbl in labels:
            if lbl not in cache:
                cache[lbl] = words(lbl).astype(np.float32)
            vecs.append(cache[lbl])
        arr = np.stack(vecs)
        dim = arr.shape[1]
        pa_vec = pa.FixedSizeListArray.from_arrays(pa.array(arr.ravel(), type=pa.float32()), dim)
        meta = {
            b"order": str(V.order(f)).encode(),
            b"said": json.dumps({"image": V.said(f, "image"), "label": V.said(f, "label")}).encode(),
        }
        ids = [f.tables["id"][j] for j in f.cols["id"]]
        table = pa.table({"id": ids, "image": pa_vec, "label": pa_vec}).replace_schema_metadata(meta)
        out_p = V.table_path(p)
        pq.write_table(table, out_p)
        print(f"Generated SigLIP vectors -> {out_p}")


def train_characters(
    parquets,
    out_dir,
    base_checkpoint=None,
    steps=300,
    batch_size=16,
    n_layer=4,
    n_head=4,
    n_embd=128,
    lr=1e-3,
    grid=0.02,
    max_seq_length=160,
    freeze_backbone=False,
    device="auto",
):
    os.makedirs(out_dir, exist_ok=True)
    dev = P.resolve_device(device)
    spec = ",".join(parquets)

    # Use byte-level context (vectors="") by default so no SigLIP/transformers dependency is needed at inference.
    data_cfg = P.DataConfig(
        dataset=spec,
        vectors="",
        grid=grid,
        max_seq_length=max_seq_length,
        max_text_length=32,
        text_end=True,
        label_drop=0.1,
        holdout=10,
        augment=0.5,
    )

    merges = None
    sources = None
    base_saved = None
    if base_checkpoint:
        base_saved = P.read_checkpoint(base_checkpoint, device="cpu")
        merges = base_saved["merges"]
        base_sources = list(base_saved.get("sources") or [""])
        new_names = [P.name_of(p) for p, _ in P.dataset_specs(spec)]
        sources = base_sources + [n for n in new_names if n not in base_sources]
        data_cfg.grid = base_saved["data_config"]["grid"]
        data_cfg.max_seq_length = base_saved["data_config"]["max_seq_length"]
        data_cfg.max_text_length = base_saved["data_config"]["max_text_length"]
        data_cfg.text_end = base_saved["data_config"].get("text_end", True)
        data_cfg.vectors = base_saved["data_config"].get("vectors", "")

    if data_cfg.vectors == "siglip":
        _ensure_siglip_vectors([p for p, _ in P.dataset_specs(spec)])

    train_ds, test_ds, stroke_tok = P.sketch_datasets(data_cfg, merges=merges, sources=sources)

    if base_saved is not None:
        raw_mcfg = base_saved["model_config"]
        mcfg = raw_mcfg if isinstance(raw_mcfg, P.ModelConfig) else P.ModelConfig(**raw_mcfg)
        mcfg.n_sources = len(train_ds.sources)
        model = P.InkTransformer(mcfg)
        sd = base_saved["model"]
        old_emb = sd["source_emb.weight"]
        if len(train_ds.sources) > old_emb.shape[0]:
            extra = torch.randn(len(train_ds.sources) - old_emb.shape[0], old_emb.shape[1]) * 0.02
            sd["source_emb.weight"] = torch.cat([old_emb, extra], dim=0)
        model.load_state_dict(sd, strict=False)
        if freeze_backbone:
            for name, p in model.named_parameters():
                keep = ("source_emb" in name) or ("cross_attn" in name) or ("head" in name)
                p.requires_grad_(keep)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Fine-tuning {trainable:,} params (backbone frozen)")
    else:
        mcfg = P.fit(
            P.ModelConfig(
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                n_sources=len(train_ds.sources),
                pen_rotary=True,
                vocab_size=stroke_tok.vocab_size,
                block_size=data_cfg.max_seq_length,
            ),
            train_ds,
        )
        model = P.InkTransformer(mcfg)

    P.attach_pen_deltas(model, stroke_tok)
    model.to(dev)
    model.train()

    train_cfg = P.TrainConfig(batch_size=batch_size, steps=steps, learning_rate=lr, warmup=min(30, steps // 5))
    if freeze_backbone:
        optimizers = [torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)]
    else:
        optimizers = P.make_optimizers(model, train_cfg)

    for step in range(1, steps + 1):
        x, ctx, y, src = train_ds.batch(range((step - 1) * batch_size, step * batch_size))
        # Trim batch to longest non-pad sequence for much faster CPU fine-tuning
        non_pad = (x != stroke_tok.PAD).sum(dim=1).max().item()
        t_len = min(x.shape[1], max(int(non_pad) + 1, 8))
        x, y = x[:, :t_len], y[:, :t_len]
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

        if step == 1 or step % 10 == 0 or step == steps:
            print(f"step {step}/{steps} | loss {loss.item():.4f}", flush=True)

    ckpt_path = os.path.join(out_dir, "characters.pt")
    npz_path = os.path.join(out_dir, "characters.npz")
    P.save_checkpoint(ckpt_path, model.cpu(), asdict(data_cfg), stroke_tok.merges, step=steps, sources=train_ds.sources)
    bits = 6 if (base_saved is not None and mcfg.n_embd >= 512) else 8
    mini.export(ckpt_path, npz_path, bits=bits)
    print(f"Exported checkpoint -> {ckpt_path}")
    print(f"Exported C++-ready model -> {npz_path}")


def _evaluate_creation(model, train_ds, test_ds, stroke_tok, dev, n_val_batches=4, n_samples=4):
    """Evaluate held-out loss + generation quality pointers (completion, ink, strokes)."""
    model.eval()
    val_losses = []
    with torch.inference_mode():
        for b in range(n_val_batches):
            x, ctx, y, src = test_ds.batch(range(b * 8, (b + 1) * 8))
            non_pad = (x != stroke_tok.PAD).sum(dim=1).max().item()
            t_len = min(x.shape[1], max(int(non_pad) + 1, 8))
            x, y = x[:, :t_len].to(dev), y[:, :t_len].to(dev)
            _, loss = model(x, ctx.to(dev), targets=y, source=src.to(dev))
            val_losses.append(loss.item())
    val_loss = float(np.mean(val_losses))

    # Measure ground-truth ink & stroke count from dataset
    gt_inks, gt_strokes = [], []
    for idx in train_ds.indices[:20]:
        pts = train_ds.bank_points[idx]
        stks = S.to_strokes(pts)
        if stks:
            gt_inks.append(S.ink_length(stks))
            gt_strokes.append(len(stks))
    ref_ink = float(np.mean(gt_inks)) if gt_inks else 1.0
    ref_strokes = float(np.mean(gt_strokes)) if gt_strokes else 1.0

    # Generate sample creations and check quality pointers
    done_count, gen_inks, gen_strokes, valid_boxes = 0, [], [], 0
    sample_prompts = ["standing", "happy", "running", "shocked"]
    src_names = [s for s in train_ds.sources if s] or [""]
    with torch.inference_mode():
        for k in range(n_samples):
            src_name = src_names[k % len(src_names)]
            prompt = sample_prompts[k % len(sample_prompts)]
            sid = P.source_id(train_ds, src_name)
            ctx_vec = torch.from_numpy(train_ds.encode_text(prompt))[None].to(dev)
            idx_t = torch.tensor([[stroke_tok.BOS]], device=dev)
            out = model.generate(
                idx_t, ctx_vec, min(160, model.cfg.block_size - 1),
                do_sample=True, temperature=0.4, top_k=5,
                end_token=stroke_tok.END, pad_token=stroke_tok.PAD,
                source=torch.tensor([sid], device=dev),
            )[0, 1:].cpu().numpy()
            if (out == stroke_tok.END).any():
                done_count += 1
                out = out[: int(np.flatnonzero(out == stroke_tok.END)[0])]
            out = out[out < stroke_tok.PAD]
            pts = stroke_tok.decode(out)
            stks = S.to_strokes(pts) if len(pts) else []
            if stks:
                gen_inks.append(S.ink_length(stks))
                gen_strokes.append(len(stks))
                all_xy = np.concatenate(stks)
                span = np.ptp(all_xy, axis=0)
                if span[0] > 0.05 and span[1] > 0.05:
                    valid_boxes += 1

    done_rate = done_count / max(n_samples, 1)
    avg_ink = float(np.mean(gen_inks)) if gen_inks else 0.0
    avg_strokes = float(np.mean(gen_strokes)) if gen_strokes else 0.0
    ink_ratio = avg_ink / max(ref_ink, 1e-4)
    stroke_ratio = avg_strokes / max(ref_strokes, 1e-4)
    box_rate = valid_boxes / max(n_samples, 1)

    model.train()
    return {
        "val_loss": val_loss,
        "done_rate": done_rate,
        "ink_ratio": ink_ratio,
        "stroke_ratio": stroke_ratio,
        "box_rate": box_rate,
    }


def _mistake_penalty_loss(model, train_ds, stroke_tok, dev, ref_ink, ref_strokes, n_rollouts=2, penalty_weight=0.05):
    """Generate rollouts and penalize mistakes (incomplete, sparse, over-drawn, or stuttering) via negative-reward loss."""
    model.eval()
    bad_seqs, bad_ctxs, bad_srcs = [], [], []
    mistakes = []
    rng = np.random.default_rng()

    with torch.inference_mode():
        for _ in range(n_rollouts):
            idx = int(rng.choice(train_ds.indices))
            label = train_ds.bank_texts[idx]
            sid = int(train_ds.source_ids[idx])
            ctx_vec = torch.from_numpy(train_ds.encode_text(label))[None].to(dev)
            idx_t = torch.tensor([[stroke_tok.BOS]], device=dev)
            out = model.generate(
                idx_t, ctx_vec, min(model.cfg.block_size - 1, 240),
                do_sample=True, temperature=0.5, top_k=8,
                end_token=stroke_tok.END, pad_token=stroke_tok.PAD,
                source=torch.tensor([sid], device=dev),
            )[0].cpu().numpy()

            gen = out[1:]
            done = bool((gen == stroke_tok.END).any())
            if done:
                gen = gen[: int(np.flatnonzero(gen == stroke_tok.END)[0])]
            draw_toks = gen[gen < stroke_tok.PAD]
            pts = stroke_tok.decode(draw_toks)
            stks = S.to_strokes(pts) if len(pts) else []
            ink = S.ink_length(stks) if stks else 0.0
            span = np.ptp(np.concatenate(stks), axis=0) if stks else np.zeros(2)

            # Check for repeating/stuttering tokens (> 8 identical in a row)
            stutter = False
            run = 1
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
            elif ink < 0.50 * ref_ink:
                reason = "too_sparse"
            elif ink > 1.85 * ref_ink or len(stks) > 2.0 * ref_strokes:
                reason = "over_drawn"
            elif stutter:
                reason = "stutter"

            if reason is not None and len(out) >= 4:
                bad_seqs.append(torch.from_numpy(out))
                bad_ctxs.append(ctx_vec[0])
                bad_srcs.append(sid)
                mistakes.append(reason)

    model.train()
    if not bad_seqs:
        return None, mistakes

    # Compute unlikelihood penalty: push down log-prob of mistake sequences (clamped for stability)
    max_len = max(len(s) for s in bad_seqs)
    x_bad = torch.full((len(bad_seqs), max_len - 1), stroke_tok.PAD, dtype=torch.long, device=dev)
    y_bad = torch.full((len(bad_seqs), max_len - 1), -1, dtype=torch.long, device=dev)
    for b, s in enumerate(bad_seqs):
        L = len(s) - 1
        x_bad[b, :L] = s[:-1]
        y_bad[b, :L] = s[1:]
    ctx_bad = torch.stack(bad_ctxs).to(dev)
    src_bad = torch.tensor(bad_srcs, dtype=torch.long, device=dev)

    logits, _ = model(x_bad, ctx_bad, source=src_bad)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    mask = y_bad >= 0
    safe_y = y_bad.clamp(min=0)
    tok_lp = log_probs.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
    # Maximize (1 - p) / minimize +log_prob on bad tokens, scaled gently
    avg_lp = (tok_lp * mask).sum() / mask.sum().clamp(min=1)
    penalty = penalty_weight * torch.clamp(avg_lp + 5.0, min=0.0)
    return penalty, mistakes


def loop_train_characters(
    parquets,
    out_dir,
    base_checkpoint=None,
    max_steps=600,
    eval_every=50,
    patience=3,
    batch_size=16,
    n_layer=4,
    n_head=4,
    n_embd=128,
    lr=1e-3,
    grid=0.02,
    max_seq_length=160,
    freeze_backbone=False,
    penalize=False,
    penalty_weight=0.05,
    device="auto",
):
    """Closed-loop training: trains, evaluates quality pointers, saves best checkpoint, and stops early when ready."""
    os.makedirs(out_dir, exist_ok=True)
    dev = P.resolve_device(device)
    spec = ",".join(parquets)

    data_cfg = P.DataConfig(
        dataset=spec, vectors="", grid=grid, max_seq_length=max_seq_length,
        max_text_length=32, text_end=True, label_drop=0.1, holdout=10, augment=0.5,
    )
    merges, sources, base_saved = None, None, None
    if base_checkpoint:
        base_saved = P.read_checkpoint(base_checkpoint, device="cpu")
        merges = base_saved["merges"]
        base_sources = list(base_saved.get("sources") or [""])
        new_names = [P.name_of(p) for p, _ in P.dataset_specs(spec)]
        sources = base_sources + [n for n in new_names if n not in base_sources]
        data_cfg.grid = base_saved["data_config"]["grid"]
        data_cfg.max_seq_length = base_saved["data_config"]["max_seq_length"]
        data_cfg.max_text_length = base_saved["data_config"]["max_text_length"]
        data_cfg.text_end = base_saved["data_config"].get("text_end", True)
        data_cfg.vectors = base_saved["data_config"].get("vectors", "")

    if data_cfg.vectors == "siglip":
        _ensure_siglip_vectors([p for p, _ in P.dataset_specs(spec)])

    train_ds, test_ds, stroke_tok = P.sketch_datasets(data_cfg, merges=merges, sources=sources)

    if base_saved is not None:
        raw_mcfg = base_saved["model_config"]
        mcfg = raw_mcfg if isinstance(raw_mcfg, P.ModelConfig) else P.ModelConfig(**raw_mcfg)
        mcfg.n_sources = len(train_ds.sources)
        model = P.InkTransformer(mcfg)
        sd = base_saved["model"]
        old_emb = sd["source_emb.weight"]
        if len(train_ds.sources) > old_emb.shape[0]:
            extra = torch.randn(len(train_ds.sources) - old_emb.shape[0], old_emb.shape[1]) * 0.02
            sd["source_emb.weight"] = torch.cat([old_emb, extra], dim=0)
        model.load_state_dict(sd, strict=False)
        if freeze_backbone:
            for name, p in model.named_parameters():
                p.requires_grad_(("source_emb" in name) or ("cross_attn" in name) or ("head" in name))
    else:
        mcfg = P.fit(
            P.ModelConfig(
                n_layer=n_layer, n_head=n_head, n_embd=n_embd, n_sources=len(train_ds.sources),
                pen_rotary=True, vocab_size=stroke_tok.vocab_size, block_size=data_cfg.max_seq_length,
            ),
            train_ds,
        )
        model = P.InkTransformer(mcfg)

    P.attach_pen_deltas(model, stroke_tok)
    model.to(dev)
    model.train()

    train_cfg = P.TrainConfig(batch_size=batch_size, steps=max_steps, learning_rate=lr, warmup=min(30, max_steps // 5))
    optimizers = (
        [torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)]
        if freeze_backbone else P.make_optimizers(model, train_cfg)
    )

    best_val = float("inf")
    stale_evals = 0
    bits = 6 if (base_saved is not None and mcfg.n_embd >= 512) else 8
    best_pt = os.path.join(out_dir, "characters_best.pt")
    best_npz = os.path.join(out_dir, "characters_best.npz")

    # Reference ink & stroke stats for mistake penalization
    gt_inks, gt_strokes = [], []
    for idx in train_ds.indices[:30]:
        stks = S.to_strokes(train_ds.bank_points[idx])
        if stks:
            gt_inks.append(S.ink_length(stks))
            gt_strokes.append(len(stks))
    ref_ink = float(np.mean(gt_inks)) if gt_inks else 1.0
    ref_strokes = float(np.mean(gt_strokes)) if gt_strokes else 1.0
    mistake_log = []

    for step in range(1, max_steps + 1):
        x, ctx, y, src = train_ds.batch(range((step - 1) * batch_size, step * batch_size))
        non_pad = (x != stroke_tok.PAD).sum(dim=1).max().item()
        t_len = min(x.shape[1], max(int(non_pad) + 1, 8))
        x, y = x[:, :t_len].to(dev), y[:, :t_len].to(dev)
        ctx, src = ctx.to(dev), src.to(dev)

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        _, loss = model(x, ctx, targets=y, source=src)

        if penalize and step % 10 == 0:
            pen_loss, m_list = _mistake_penalty_loss(
                model, train_ds, stroke_tok, dev, ref_ink, ref_strokes,
                n_rollouts=2, penalty_weight=penalty_weight,
            )
            if m_list:
                mistake_log.extend(m_list)
            if pen_loss is not None:
                loss = loss + pen_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        mult = P.lr_multiplier(step, train_cfg)
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = g.get("initial_lr", lr) * mult
            opt.step()

        if step % eval_every == 0 or step == max_steps:
            m = _evaluate_creation(model, train_ds, test_ds, stroke_tok, dev)
            # Determine quality pointer / feedback
            issues = []
            if m["done_rate"] < 0.75:
                issues.append("incomplete_strokes(need_more_training)")
            if m["ink_ratio"] < 0.55:
                issues.append("too_sparse(need_more_training)")
            elif m["ink_ratio"] > 1.75:
                issues.append("over_drawn(check_data_or_lr)")
            if m["box_rate"] < 0.75:
                issues.append("collapsed_shape(need_more_training)")

            improved = m["val_loss"] < best_val - 1e-3
            if improved:
                best_val = m["val_loss"]
                stale_evals = 0
                P.save_checkpoint(best_pt, model.cpu(), asdict(data_cfg), stroke_tok.merges, step=step, sources=train_ds.sources)
                model.to(dev)
                mini.export(best_pt, best_npz, bits=bits)
                tag = "SAVED_BEST"
            else:
                stale_evals += 1
                tag = f"NO_VAL_IMPROVE({stale_evals}/{patience})"
                if m["val_loss"] > best_val + 0.15:
                    issues.append("overfitting(add_more_drawings_or_stop)")

            status = "GOOD_CREATION" if not issues else ", ".join(issues)
            pen_info = f" | penalized={len(mistake_log)}({','.join(mistake_log[-4:])})" if penalize else ""
            mistake_log.clear()
            print(
                f"step {step}/{max_steps} | train={loss.item():.4f} val={m['val_loss']:.4f} | "
                f"done={m['done_rate']:.0%} ink={m['ink_ratio']:.2f}x strokes={m['stroke_ratio']:.2f}x box={m['box_rate']:.0%} | "
                f"{tag} | pointer: {status}{pen_info}",
                flush=True,
            )
            if not issues and stale_evals >= patience:
                print(f"Stopping early at step {step}: creation pointers pass and val_loss converged.", flush=True)
                break
            if stale_evals >= patience + 2:
                print(f"Stopping early at step {step}: val_loss stopped improving (best={best_val:.4f}).", flush=True)
                break

    print(f"Best checkpoint -> {best_pt}")
    print(f"Best C++ model  -> {best_npz}")


def test_character_grid(npz_path, source, prompts, n=4, temperature=0.5, seed=0, guidance=None, out_path="character_grid.svg"):
    """Render a pose x seed test sheet for a character."""
    import time
    print(f"Loading {npz_path}...", flush=True)
    pen = mini.InkCraft(npz_path)
    rng = np.random.default_rng(seed)
    total = len(prompts) * n
    drawings = []
    idx = 0
    for prompt in prompts:
        for k in range(n):
            idx += 1
            t0 = time.time()
            print(f"[{idx}/{total}] drawing '{prompt}' (seed {k})...", flush=True)
            drawings.append(pen.draw(prompt, source=source, temperature=temperature, rng=rng, guidance=guidance))
            print(f"  done in {time.time() - t0:.1f}s", flush=True)
    mini.svg(mini.sheet(drawings, n), out_path, stroke=1.8, color="#111")
    print(f"Rendered {len(drawings)} drawings ({len(prompts)} poses x {n} seeds) -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Prepare character datasets & train InkCraft characters")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="Generate demo hero & buddy datasets and train a character model")
    d.add_argument("--out", default="data/characters", help="Output directory")
    d.add_argument("--steps", type=int, default=200)
    d.add_argument("--batch_size", type=int, default=16)

    p = sub.add_parser("pack", help="Pack a folder of SVGs into a .sketch.parquet character dataset")
    p.add_argument("--svg_dir", required=True)
    p.add_argument("--out", required=True, help="e.g. data/characters/hero.sketch.parquet")

    pi = sub.add_parser("pack-img", help="Extract B/W ink strokes from a PNG/JPG image (or grid) into .sketch.parquet")
    pi.add_argument("--image", required=True)
    pi.add_argument("--out", required=True)
    pi.add_argument("--rows", type=int, default=1)
    pi.add_argument("--cols", type=int, default=1)
    pi.add_argument("--labels", default="", help="Comma-separated labels for grid cells")
    pi.add_argument("--crop_bottom", type=float, default=0.0, help="Fraction of bottom height to crop (e.g. 0.09 for watermarks)")
    pi.add_argument("--repeat", type=int, default=6)
    pi.add_argument("--preview", default=None, help="Optional SVG path to preview extracted strokes")

    t = sub.add_parser("train", help="Train or fine-tune on one or more .sketch.parquet character files")
    t.add_argument("--data", nargs="+", required=True, help="Paths to <character>.sketch.parquet files")
    t.add_argument("--out", default="out/characters")
    t.add_argument("--base", default=None, help="Optional base .pt checkpoint to fine-tune from (e.g. sketch.pt)")
    t.add_argument("--steps", type=int, default=300)
    t.add_argument("--batch_size", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--grid", type=float, default=0.02)
    t.add_argument("--max_seq_length", type=int, default=160)
    t.add_argument("--freeze_backbone", action="store_true", help="Only train source_emb, cross_attn, and head (fast on CPU)")

    g = sub.add_parser("test", help="Render a pose x seed test grid for a trained character")
    g.add_argument("--model", default="out/characters/characters_best.npz")
    g.add_argument("--source", default="hero")
    g.add_argument("--prompts", default="standing|happy|running|shocked")
    g.add_argument("--n", type=int, default=4)
    g.add_argument("--temperature", type=float, default=0.5)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--guidance", type=float, default=None, help="1.0 is 2x faster; default uses model's CFG")
    g.add_argument("--out", default="out/character_grid.svg")

    lp = sub.add_parser("loop", help="Closed-loop training with validation, creation quality pointers, and best-checkpoint saving")
    lp.add_argument("--data", nargs="+", required=True, help="Paths to <character>.sketch.parquet files")
    lp.add_argument("--out", default="out/characters")
    lp.add_argument("--base", default=None, help="Optional base .pt checkpoint to fine-tune from")
    lp.add_argument("--max_steps", type=int, default=600)
    lp.add_argument("--eval_every", type=int, default=50)
    lp.add_argument("--patience", type=int, default=3)
    lp.add_argument("--batch_size", type=int, default=16)
    lp.add_argument("--lr", type=float, default=1e-3)
    lp.add_argument("--grid", type=float, default=0.02)
    lp.add_argument("--max_seq_length", type=int, default=160)
    lp.add_argument("--freeze_backbone", action="store_true")
    lp.add_argument("--penalize", action="store_true", help="Penalize mistakes (incomplete/sparse/over-drawn/stutter) during training")
    lp.add_argument("--penalty_weight", type=float, default=0.05)

    args = ap.parse_args()
    if args.cmd == "pack":
        build_parquet_from_svgs(args.svg_dir, args.out)
    elif args.cmd == "pack-img":
        lbls = [s.strip() for s in args.labels.split(",") if s.strip()] if args.labels else None
        build_parquet_from_image(
            args.image,
            args.out,
            labels=lbls,
            rows=args.rows,
            cols=args.cols,
            crop_bottom=args.crop_bottom,
            repeat=args.repeat,
            preview_svg=args.preview,
        )
    elif args.cmd == "demo":
        os.makedirs(args.out, exist_ok=True)
        h_path = os.path.join(args.out, "hero.sketch.parquet")
        b_path = os.path.join(args.out, "buddy.sketch.parquet")
        S.save_strokes(_demo_character_records("hero"), h_path)
        S.save_strokes(_demo_character_records("buddy"), b_path)
        print(f"Created demo character datasets: {h_path}, {b_path}")
        train_characters([h_path, b_path], args.out, steps=args.steps, batch_size=args.batch_size)
    elif args.cmd == "train":
        train_characters(
            args.data,
            args.out,
            base_checkpoint=args.base,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            grid=args.grid,
            max_seq_length=args.max_seq_length,
            freeze_backbone=args.freeze_backbone,
        )
    elif args.cmd == "test":
        test_character_grid(
            args.model,
            args.source,
            args.prompts.split("|"),
            n=args.n,
            temperature=args.temperature,
            seed=args.seed,
            guidance=args.guidance,
            out_path=args.out,
        )
    elif args.cmd == "loop":
        loop_train_characters(
            args.data,
            args.out,
            base_checkpoint=args.base,
            max_steps=args.max_steps,
            eval_every=args.eval_every,
            patience=args.patience,
            batch_size=args.batch_size,
            lr=args.lr,
            grid=args.grid,
            max_seq_length=args.max_seq_length,
            freeze_backbone=args.freeze_backbone,
            penalize=args.penalize,
            penalty_weight=args.penalty_weight,
        )


if __name__ == "__main__":
    main()
