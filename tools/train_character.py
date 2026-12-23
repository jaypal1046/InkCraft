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
import lora as L
import strokes as S
import vision as V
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
            drawing_id = f"char_{idx:02d}"
            for rep in range(repeat):
                if rep == 0:
                    s_use = normed
                else:
                    s_use = S.normalize([s + rng.normal(0, 0.004, size=s.shape) for s in normed])
                records.append({"id": f"{drawing_id}_{rep:02d}", "drawing_id": drawing_id,
                                "label": label, "strokes": s_use})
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


def check_character_data(dataset, preview=None):
    cfg = dataset.cfg
    drawings = [dataset.bank_points[i] for i in range(len(dataset.bank_texts))]
    if not drawings:
        raise SystemExit("The character dataset contains no drawings.")
    lengths = [len(tokens) for tokens in dataset.stroke_tok.encode_many(drawings)]
    budget = cfg.max_seq_length - 2
    print(f"{len(drawings)} drawings, {max(lengths)} maximum stroke tokens, {budget} available.")
    if preview:
        mini.svg(mini.sheet(drawings, min(4, len(drawings))), preview, stroke=1.6, color="#111")
        print(f"Reference strokes -> {preview}")

    invalid = []
    for label, length in zip(dataset.bank_texts, lengths):
        if not label or not label.strip():
            invalid.append("Drawing has an empty prompt.")
        elif len(label.encode("utf-8")) > cfg.max_text_length:
            invalid.append(f"{label!r}: prompt exceeds {cfg.max_text_length} UTF-8 bytes.")
        if length > budget or not length:
            invalid.append(f"{label!r}: {length} stroke tokens, expected 1 to {budget}.")
    if invalid:
        details = "\n".join(invalid[:10])
        raise SystemExit(f"{len(invalid)} dataset problems. Review the drawings and token budget.\n{details}")


def read_character_base(path):
    saved = P.read_checkpoint(path, device="cpu")
    expected_vocab = P.ScribeTokenizer(merges=saved["merges"]).vocab_size
    if saved["model_config"].vocab_size != expected_vocab:
        raise SystemExit("The base checkpoint uses a different stroke vocabulary. Use line-art weights here; "
                         "Format 3 weights belong to the V2 trainer.")
    return saved


def _sample_epoch_batch(ds, batch_size, rng, ref_cache=None, cnn_cond=False, order_state=None):
    """Draw a stratified shuffled batch (visiting every drawing evenly) plus optional 2D CNN reference images."""
    if order_state is None:
        order_state = {"pool": np.zeros(0, dtype=int), "pos": 0}
    chosen = []
    for _ in range(batch_size):
        if order_state["pos"] >= len(order_state["pool"]):
            order_state["pool"] = rng.permutation(ds.indices)
            order_state["pos"] = 0
        chosen.append(int(order_state["pool"][order_state["pos"]]))
        order_state["pos"] += 1

    words = []
    for idx in chosen:
        pts = ds.bank_points[idx]
        if ds.augment:
            altering = ds.cfg.stroke_swap or ds.cfg.stroke_reverse or ds.cfg.loop_start
            pts = P.augment(P.alter(pts, ds.cfg, rng) if altering else pts, ds.cfg, rng, not ds.hand, None)
        words.append(pts)

    tokens = ds.stroke_tok.encode_many(words)
    items = []
    for idx, tok, pts in zip(chosen, tokens, words):
        told = ds.bank_texts[idx]
        if not ds.augment:
            told = ds.told.of(idx, told)
        elif rng.random() < ds.cfg.label_drop or not told:
            told = ""
        else:
            told = ds.told.of(idx, told, rng)
        hints = [v if rng.random() < ds.cfg.hint else None for v in P.measure(pts)] if (ds.augment and ds.cfg.hint > 0) else []
        items.append(ds.make_item(tok, ds.encode_text(told, *hints), int(ds.source_ids[idx])))

    xb, ctxb, yb, srcb = (torch.stack(t) for t in zip(*items))
    non_pad = int((xb != ds.stroke_tok.PAD).sum(dim=1).max().item())
    t_len = min(xb.shape[1], max(non_pad + 1, 8))
    xb, yb = xb[:, :t_len], yb[:, :t_len]

    ref_imgs = None
    if cnn_cond:
        if ref_cache is None:
            ref_cache = {}
        # Map each source_id to available training indices for pose-invariant character reference sampling
        by_src = {}
        for i in ds.indices:
            by_src.setdefault(int(ds.source_ids[i]), []).append(int(i))
        refs = []
        for idx in chosen:
            if ds.augment and rng.random() < ds.cfg.label_drop:
                refs.append(np.zeros((3, 64, 64), dtype=np.float32))
                continue
            sid = int(ds.source_ids[idx])
            cands = [j for j in by_src.get(sid, [idx]) if j != idx] or [idx]
            ref_idx = int(cands[int(rng.integers(len(cands)))])
            if ref_idx not in ref_cache:
                ref_cache[ref_idx] = V.rasterize_points_np(ds.bank_points[ref_idx], size=64, channels=3)
            refs.append(ref_cache[ref_idx])
        ref_imgs = torch.from_numpy(np.stack(refs))

    return xb, ctxb, yb, srcb, ref_imgs, chosen


def _load_ref_image_tensor(ref_path, size=64):
    """Load an SVG, image (PNG/JPG), or .sketch.parquet as a (1, 3, 64, 64) CNN reference tensor."""
    if not ref_path:
        return None
    ext = os.path.splitext(ref_path)[1].lower()
    if ext == ".svg":
        normed = S.normalize(_parse_svg_paths(ref_path))
        if not normed:
            return None
        arr = V.rasterize_points_np(P.centred(normed), size=size, channels=3)
        return torch.from_numpy(arr)[None]
    if ref_path.endswith(".sketch.parquet"):
        f = S.StrokeFile(ref_path)
        arr = V.rasterize_points_np(P.centred(f.strokes(0)), size=size, channels=3)
        return torch.from_numpy(arr)[None]
    from PIL import Image
    gray = 1.0 - (np.asarray(Image.open(ref_path).convert("L").resize((size, size)), dtype=np.float32) / 255.0)
    gray = np.clip((gray - 0.15) / 0.85, 0.0, 1.0)
    arr = np.stack([gray, gray, gray], axis=0).astype(np.float32)
    return torch.from_numpy(arr)[None]


def _setup_character_training(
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
    use_lora=None,
    qlora_bits=0,
    lora_rank=8,
    lora_alpha=16.0,
    full_finetune=False,
    adapt_bytes=False,
    cnn_cond=False,
    cnn_loss=True,
    device="auto",
    overfit=False,
    holdout=10,
    augment=0.5,
    label_drop=0.1,
):
    """Shared dataset, LoRA/QLoRA model, optimizer, and CNN auxiliary setup for train & loop."""
    os.makedirs(out_dir, exist_ok=True)
    dev = P.resolve_device(device)
    spec = ",".join(parquets)

    data_cfg = P.DataConfig(
        dataset=spec,
        vectors="",
        grid=grid,
        max_seq_length=max_seq_length,
        max_text_length=32,
        text_end=True,
        label_drop=0.0 if overfit else label_drop,
        holdout=0 if overfit else holdout,
        max_words=1,
        augment=0.0 if overfit else augment,
    )

    merges = None
    sources = None
    base_saved = None
    if base_checkpoint:
        base_saved = read_character_base(base_checkpoint)
        merges = base_saved["merges"]
        base_sources = list(base_saved.get("sources") or [""])
        new_names = [P.name_of(p) for p, _ in P.dataset_specs(spec)]
        sources = base_sources + [n for n in new_names if n not in base_sources]
        data_cfg.grid = base_saved["data_config"]["grid"]
        data_cfg.max_seq_length = base_saved["data_config"]["max_seq_length"]
        data_cfg.max_text_length = base_saved["data_config"]["max_text_length"]
        data_cfg.text_end = base_saved["data_config"].get("text_end", True)
        base_vectors = base_saved["data_config"].get("vectors", "")
        if adapt_bytes or (base_vectors == "siglip" and not os.path.exists("siglip-text.npz")):
            if base_vectors == "siglip" and not adapt_bytes:
                print("siglip-text.npz not found; adapting byte context embeddings instead.", flush=True)
            data_cfg.vectors = ""
            adapt_bytes = True
        else:
            data_cfg.vectors = base_vectors

    if data_cfg.vectors == "siglip":
        _ensure_siglip_vectors([p for p, _ in P.dataset_specs(spec)])

    train_ds, test_ds, stroke_tok = P.sketch_datasets(data_cfg, merges=merges, sources=sources)
    if overfit:
        print(f"Overfit check on {dev}: all supplied examples are training targets.")
        check_character_data(train_ds, os.path.join(out_dir, "reference.svg"))
        torch.manual_seed(data_cfg.seed)

    # Small datasets collapse when source_dropout blanks the only character IDs too often
    src_drop = 0.0 if (overfit or len(train_ds.indices) <= 30) else 0.05

    if base_saved is not None:
        raw_mcfg = base_saved["model_config"]
        mcfg = raw_mcfg if isinstance(raw_mcfg, P.ModelConfig) else P.ModelConfig(**raw_mcfg)
        mcfg.n_sources = len(train_ds.sources)
        mcfg.pen_pos_jitter = 0
        mcfg.source_dropout = src_drop
        if adapt_bytes:
            mcfg.context_dim = 0
            mcfg.context_slots = 0
            mcfg.context_width = 0
            mcfg.context_kinds = 0
        if cnn_cond:
            mcfg.cnn_cond = True
        model = P.InkTransformer(mcfg)
        sd = dict(base_saved["model"])
        old_emb = sd["source_emb.weight"]
        if len(train_ds.sources) > old_emb.shape[0]:
            extra = torch.randn(len(train_ds.sources) - old_emb.shape[0], old_emb.shape[1]) * 0.02
            sd["source_emb.weight"] = torch.cat([old_emb, extra], dim=0)
        if adapt_bytes:
            for k in list(sd.keys()):
                if k.startswith(("ctx_proj.", "ctx_slot.", "ctx_kind.", "hint_proj.")):
                    sd.pop(k, None)
        model.load_state_dict(sd, strict=False)

        if use_lora is None:
            use_lora = (not freeze_backbone) and (not full_finetune)

        if use_lora:
            unfreeze = ["source_emb"]
            if mcfg.cnn_cond:
                unfreeze.append("ref_cnn")
            if adapt_bytes:
                unfreeze.extend(["ctx_emb", "ctx_pos_emb"])
            info = L.apply_lora(
                model,
                rank=lora_rank,
                alpha=lora_alpha,
                dropout=0.0 if overfit else 0.05,
                bits=qlora_bits,
                unfreeze=tuple(unfreeze),
            )
            mode = f"QLoRA-{info['bits']}bit" if info["bits"] else "LoRA"
            print(
                f"{mode} (r={info['rank']}, {info['replaced']} layers): "
                f"{info['trainable_params']:,} / {info['total_params']:,} trainable params",
                flush=True,
            )
        elif freeze_backbone:
            for name, p in model.named_parameters():
                keep = ("source_emb" in name) or ("cross_attn" in name) or ("head" in name) or ("ref_cnn" in name)
                if adapt_bytes and ("ctx_emb" in name or "ctx_pos_emb" in name):
                    keep = True
                p.requires_grad_(keep)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Fine-tuning {trainable:,} params (backbone frozen)", flush=True)
    else:
        mcfg = P.fit(
            P.ModelConfig(
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                n_sources=len(train_ds.sources),
                pen_rotary=True,
                pen_pos_jitter=0,
                source_dropout=src_drop,
                cnn_cond=cnn_cond,
                vocab_size=stroke_tok.vocab_size,
                block_size=data_cfg.max_seq_length,
            ),
            train_ds,
        )
        model = P.InkTransformer(mcfg)
        if use_lora:
            unfreeze = ["source_emb", "tok_emb", "ctx_emb", "ctx_pos_emb", "head"] + (["ref_cnn"] if cnn_cond else [])
            info = L.apply_lora(model, rank=lora_rank, alpha=lora_alpha, bits=qlora_bits, unfreeze=tuple(unfreeze))
            print(f"LoRA enabled on model: {info['trainable_params']:,} trainable params", flush=True)

    P.attach_pen_deltas(model, stroke_tok)
    model.to(dev)
    model.train()

    visual_loss_fn = V.SoftVisualLoss(canvas_size=48).to(dev) if cnn_loss else None
    spatial_head = V.SpatialAuxHead(mcfg.n_embd, grid_size=16).to(dev) if cnn_loss else None

    # Properly scale AdamW + Muon learning rates (higher matrix_lr for from-scratch models vs gentle for fine-tuning)
    warmup = min(30, max(1, steps // 5))
    mat_mult = 10.0 if base_saved is None else 3.0
    emb_mult = 3.0 if base_saved is None else 1.5
    train_cfg = P.TrainConfig(
        batch_size=batch_size,
        steps=steps,
        learning_rate=lr,
        embedding_lr=min(6e-3, lr * emb_mult),
        matrix_lr=min(0.025, max(lr * mat_mult, lr)),
        warmup=warmup,
        warmdown=0.6,
    )
    if L.has_lora(model):
        optimizers = L.make_lora_optimizer(model, lr=lr, weight_decay=0.0 if overfit else 0.01)
    elif freeze_backbone:
        params = [p for p in model.parameters() if p.requires_grad]
        optimizers = [torch.optim.AdamW([{"params": params, "lr": lr, "initial_lr": lr}], lr=lr)]
    else:
        optimizers = P.make_optimizers(model, train_cfg)
    if spatial_head is not None:
        optimizers[0].add_param_group({"params": list(spatial_head.parameters()), "lr": lr, "initial_lr": lr, "weight_decay": 0.0})

    return {
        "dev": dev,
        "data_cfg": data_cfg,
        "mcfg": mcfg,
        "train_ds": train_ds,
        "test_ds": test_ds,
        "stroke_tok": stroke_tok,
        "model": model,
        "base_saved": base_saved,
        "train_cfg": train_cfg,
        "optimizers": optimizers,
        "visual_loss_fn": visual_loss_fn,
        "spatial_head": spatial_head,
    }


def _forward_with_visual_loss(
    model,
    x,
    ctx,
    y,
    src,
    ref_imgs,
    stroke_tok,
    visual_loss_fn=None,
    spatial_head=None,
    geo_weight=0.06,
    raster_weight=0.20,
    spatial_weight=0.15,
):
    """Run InkTransformer forward pass plus 2D trajectory, soft-raster CNN, and spatial map auxiliary losses."""
    need_hidden = spatial_head is not None
    out = model(x, ctx, targets=y, source=src, ref_image=ref_imgs, return_hidden=need_hidden)
    logits, ce_loss = out[0], out[1]
    loss = ce_loss
    if visual_loss_fn is not None:
        v_loss, gt_canvas = visual_loss_fn(
            logits,
            x,
            y,
            model.pen_deltas,
            down_id=stroke_tok.DOWN,
            up_id=stroke_tok.UP,
            geo_weight=geo_weight,
            raster_weight=raster_weight,
        )
        loss = loss + v_loss
        if spatial_head is not None:
            hidden = out[2]
            s_loss = spatial_head(hidden, y >= 0, gt_canvas)
            loss = loss + spatial_weight * s_loss
    return logits, ce_loss, loss


def _step_optimizers(model, optimizers, step, train_cfg, extra_params=()):
    params = [p for p in model.parameters() if p.requires_grad] + list(extra_params)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    mult = P.lr_multiplier(step, train_cfg)
    for opt in optimizers:
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * mult
            if isinstance(opt, P.Muon):
                g["momentum"] = 0.85 + 0.10 * min(1.0, step / 300)
        opt.step()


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
    overfit=False,
    use_lora=None,
    qlora_bits=0,
    lora_rank=8,
    lora_alpha=16.0,
    full_finetune=False,
    adapt_bytes=False,
    cnn_cond=False,
    cnn_loss=True,
    geo_weight=0.06,
    raster_weight=0.20,
    spatial_weight=0.15,
):
    ctx_env = _setup_character_training(
        parquets,
        out_dir,
        base_checkpoint=base_checkpoint,
        steps=steps,
        batch_size=batch_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        lr=lr,
        grid=grid,
        max_seq_length=max_seq_length,
        freeze_backbone=freeze_backbone,
        use_lora=use_lora,
        qlora_bits=qlora_bits,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        full_finetune=full_finetune,
        adapt_bytes=adapt_bytes,
        cnn_cond=cnn_cond,
        cnn_loss=cnn_loss,
        device=device,
        overfit=overfit,
    )
    dev = ctx_env["dev"]
    data_cfg = ctx_env["data_cfg"]
    mcfg = ctx_env["mcfg"]
    train_ds = ctx_env["train_ds"]
    stroke_tok = ctx_env["stroke_tok"]
    model = ctx_env["model"]
    base_saved = ctx_env["base_saved"]
    train_cfg = ctx_env["train_cfg"]
    optimizers = ctx_env["optimizers"]
    visual_loss_fn = ctx_env["visual_loss_fn"]
    spatial_head = ctx_env["spatial_head"]

    rng = np.random.default_rng(data_cfg.seed)
    ref_cache = {}
    order_state = {"pool": np.zeros(0, dtype=int), "pos": 0}

    for step in range(1, steps + 1):
        x, ctx, y, src, ref_imgs, _ = _sample_epoch_batch(
            train_ds, batch_size, rng, ref_cache=ref_cache, cnn_cond=mcfg.cnn_cond, order_state=order_state
        )
        x, ctx, y, src = x.to(dev), ctx.to(dev), y.to(dev), src.to(dev)
        if ref_imgs is not None:
            ref_imgs = ref_imgs.to(dev)

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        _, ce_loss, loss = _forward_with_visual_loss(
            model, x, ctx, y, src, ref_imgs, stroke_tok,
            visual_loss_fn=visual_loss_fn, spatial_head=spatial_head,
            geo_weight=geo_weight, raster_weight=raster_weight, spatial_weight=spatial_weight,
        )
        loss.backward()
        _step_optimizers(model, optimizers, step, train_cfg, spatial_head.parameters() if spatial_head else ())

        if step == 1 or step % 10 == 0 or step == steps:
            print(f"step {step}/{steps} | loss {loss.item():.4f} (ce {ce_loss.item():.4f})", flush=True)

    ckpt_path = os.path.join(out_dir, "characters.pt")
    npz_path = os.path.join(out_dir, "characters.npz")
    P.save_checkpoint(ckpt_path, model.cpu(), asdict(data_cfg), stroke_tok.merges, step=steps, sources=train_ds.sources)
    bits = 6 if (base_saved is not None and mcfg.n_embd >= 512) else 8
    mini.export(ckpt_path, npz_path, bits=bits)
    print(f"Exported checkpoint -> {ckpt_path}")
    print(f"Exported C++-ready model -> {npz_path}")


def _evaluate_creation(model, test_ds, stroke_tok, dev, train_ds=None, n_val_batches=4, n_samples=5):
    """Evaluate held-out loss + 2D visual quality pointers (completion, ink, strokes, bbox, 2D overlap)."""
    model.eval()
    ref_bank = {}
    if model.cfg.cnn_cond:
        pool = train_ds if train_ds is not None else test_ds
        for i in pool.indices:
            sid = int(pool.source_ids[i])
            if sid not in ref_bank:
                ref_bank[sid] = V.rasterize_points_np(pool.bank_points[i], size=64, channels=3)

    eval_batches = min(n_val_batches, max(1, (len(test_ds.indices) + 7) // 8))
    val_losses = []
    with torch.inference_mode():
        for b in range(eval_batches):
            x, ctx, y, src = test_ds.batch(range(b * 8, (b + 1) * 8))
            non_pad = (x != stroke_tok.PAD).sum(dim=1).max().item()
            t_len = min(x.shape[1], max(int(non_pad) + 1, 8))
            x, y = x[:, :t_len].to(dev), y[:, :t_len].to(dev)
            ref_img = None
            if model.cfg.cnn_cond:
                ref_img = torch.from_numpy(
                    np.stack([ref_bank.get(int(s), np.zeros((3, 64, 64), dtype=np.float32)) for s in src.tolist()])
                ).to(dev)
            _, loss = model(x, ctx.to(dev), targets=y, source=src.to(dev), ref_image=ref_img)
            val_losses.append(loss.item())
    val_loss = float(np.mean(val_losses))

    examples = [int(part.indices[0]) for part in test_ds.parts.values() if len(part.indices)]
    first_per_source = set(examples)
    examples.extend(int(i) for i in test_ds.indices if i not in first_per_source)
    examples = examples[:n_samples]
    gt_inks, gt_strokes, gt_lens = [], [], []
    for idx in examples:
        pts = test_ds.bank_points[idx]
        gt_lens.append(len(stroke_tok.encode_word(pts)))
        stks = S.to_strokes(pts)
        if stks:
            gt_inks.append(S.ink_length(stks))
            gt_strokes.append(len(stks))
    ref_ink = float(np.mean(gt_inks)) if gt_inks else 1.0
    ref_strokes = float(np.mean(gt_strokes)) if gt_strokes else 1.0
    max_eval_toks = min(model.cfg.block_size - 1, max(int(max(gt_lens or [256]) * 1.4) + 32, 320))

    done_count, gen_inks, gen_strokes, valid_boxes, ious = 0, [], [], 0, []
    with torch.inference_mode():
        for idx in examples:
            sid = int(test_ds.source_ids[idx])
            prompt = test_ds.bank_texts[idx]
            ctx_vec = torch.from_numpy(test_ds.encode_text(test_ds.told.of(idx, prompt)))[None].to(dev)
            idx_t = torch.tensor([[stroke_tok.BOS]], device=dev)
            ref_img = None
            if model.cfg.cnn_cond:
                ref_arr = ref_bank.get(sid, np.zeros((3, 64, 64), dtype=np.float32))
                ref_img = torch.from_numpy(ref_arr)[None].to(dev)
            out = model.generate(
                idx_t, ctx_vec, max_eval_toks,
                do_sample=True, temperature=0.4, top_k=5,
                end_token=stroke_tok.END, pad_token=stroke_tok.PAD,
                source=torch.tensor([sid], device=dev),
                ref_image=ref_img,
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
                ious.append(V.raster_iou(pts, test_ds.bank_points[idx], size=48))
            else:
                ious.append(0.0)

    done_rate = done_count / max(len(examples), 1)
    avg_ink = float(np.mean(gen_inks)) if gen_inks else 0.0
    avg_strokes = float(np.mean(gen_strokes)) if gen_strokes else 0.0
    ink_ratio = avg_ink / max(ref_ink, 1e-4)
    stroke_ratio = avg_strokes / max(ref_strokes, 1e-4)
    box_rate = valid_boxes / max(len(examples), 1)
    avg_iou = float(np.mean(ious)) if ious else 0.0

    model.train()
    return {
        "val_loss": val_loss,
        "done_rate": done_rate,
        "ink_ratio": ink_ratio,
        "stroke_ratio": stroke_ratio,
        "box_rate": box_rate,
        "raster_iou": avg_iou,
    }


def _mistake_penalty_loss(
    model,
    train_ds,
    stroke_tok,
    dev,
    ref_ink,
    ref_strokes,
    n_rollouts=2,
    penalty_weight=0.02,
    tracker=None,
    ref_cache=None,
):
    """Generate rollouts, score them in 2D against target shapes, and penalize below-baseline mistakes."""
    model.eval()
    seqs, ctxs, srcs, scores, reasons = [], [], [], [], []
    ref_imgs = [] if model.cfg.cnn_cond else None
    rng = np.random.default_rng()
    if ref_cache is None:
        ref_cache = {}

    with torch.inference_mode():
        for _ in range(n_rollouts):
            idx = int(rng.choice(train_ds.indices))
            label = train_ds.bank_texts[idx]
            sid = int(train_ds.source_ids[idx])
            ctx_vec = torch.from_numpy(train_ds.encode_text(train_ds.told.of(idx, label)))[None].to(dev)
            idx_t = torch.tensor([[stroke_tok.BOS]], device=dev)
            ref_t = None
            if model.cfg.cnn_cond:
                if idx not in ref_cache:
                    ref_cache[idx] = V.rasterize_points_np(train_ds.bank_points[idx], size=64, channels=3)
                ref_t = torch.from_numpy(ref_cache[idx])[None].to(dev)
            out = model.generate(
                idx_t, ctx_vec, min(model.cfg.block_size - 1, 240),
                do_sample=True, temperature=0.5, top_k=8,
                end_token=stroke_tok.END, pad_token=stroke_tok.PAD,
                source=torch.tensor([sid], device=dev),
                ref_image=ref_t,
            )[0].cpu().numpy()

            gen = out[1:]
            done = bool((gen == stroke_tok.END).any())
            if done:
                gen = gen[: int(np.flatnonzero(gen == stroke_tok.END)[0])]
            pts = stroke_tok.decode(gen[gen < stroke_tok.PAD])
            score, reason = V.score_rollout_visual(pts, train_ds.bank_points[idx], gen, done, ref_ink, ref_strokes)
            if len(out) >= 4:
                seqs.append(torch.from_numpy(out))
                ctxs.append(ctx_vec[0])
                srcs.append(sid)
                scores.append(score)
                reasons.append(reason)
                if ref_imgs is not None:
                    ref_imgs.append(ref_t[0])

    model.train()
    if tracker is None:
        tracker = V.VisualAdvantageTracker()
    pen_loss = tracker.loss(
        model, seqs, ctxs, srcs, scores, reasons,
        pad_id=stroke_tok.PAD, ref_imgs=ref_imgs, weight=penalty_weight,
    )
    mistakes = [r for r in reasons if r is not None]
    return pen_loss, mistakes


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
    penalty_weight=0.02,
    device="auto",
    use_lora=None,
    qlora_bits=0,
    lora_rank=8,
    lora_alpha=16.0,
    full_finetune=False,
    adapt_bytes=False,
    cnn_cond=False,
    cnn_loss=True,
    geo_weight=0.06,
    raster_weight=0.20,
    spatial_weight=0.15,
):
    """Closed-loop training: LoRA/QLoRA + CNN visual losses + quality-gated checkpoint saving."""
    ctx_env = _setup_character_training(
        parquets,
        out_dir,
        base_checkpoint=base_checkpoint,
        steps=max_steps,
        batch_size=batch_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        lr=lr,
        grid=grid,
        max_seq_length=max_seq_length,
        freeze_backbone=freeze_backbone,
        use_lora=use_lora,
        qlora_bits=qlora_bits,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        full_finetune=full_finetune,
        adapt_bytes=adapt_bytes,
        cnn_cond=cnn_cond,
        cnn_loss=cnn_loss,
        device=device,
        overfit=False,
    )
    dev = ctx_env["dev"]
    data_cfg = ctx_env["data_cfg"]
    mcfg = ctx_env["mcfg"]
    train_ds = ctx_env["train_ds"]
    test_ds = ctx_env["test_ds"]
    if not len(test_ds.indices):
        raise SystemExit("Validation needs held-out drawings. Add more original drawings before running loop training.")
    stroke_tok = ctx_env["stroke_tok"]
    model = ctx_env["model"]
    base_saved = ctx_env["base_saved"]
    train_cfg = ctx_env["train_cfg"]
    optimizers = ctx_env["optimizers"]
    visual_loss_fn = ctx_env["visual_loss_fn"]
    spatial_head = ctx_env["spatial_head"]

    best_score = float("inf")
    best_val = float("inf")
    stale_evals = 0
    bits = 6 if (base_saved is not None and mcfg.n_embd >= 512) else 8
    best_pt = os.path.join(out_dir, "characters_best.pt")
    best_npz = os.path.join(out_dir, "characters_best.npz")

    gt_inks, gt_strokes = [], []
    for idx in train_ds.indices[:30]:
        stks = S.to_strokes(train_ds.bank_points[idx])
        if stks:
            gt_inks.append(S.ink_length(stks))
            gt_strokes.append(len(stks))
    ref_ink = float(np.mean(gt_inks)) if gt_inks else 1.0
    ref_strokes = float(np.mean(gt_strokes)) if gt_strokes else 1.0
    mistake_log = []
    tracker = V.VisualAdvantageTracker()
    penalty_warmup = max(60, min(150, max_steps // 4))

    rng = np.random.default_rng(data_cfg.seed)
    ref_cache = {}
    order_state = {"pool": np.zeros(0, dtype=int), "pos": 0}

    for step in range(1, max_steps + 1):
        x, ctx, y, src, ref_imgs, _ = _sample_epoch_batch(
            train_ds, batch_size, rng, ref_cache=ref_cache, cnn_cond=mcfg.cnn_cond, order_state=order_state
        )
        x, ctx, y, src = x.to(dev), ctx.to(dev), y.to(dev), src.to(dev)
        if ref_imgs is not None:
            ref_imgs = ref_imgs.to(dev)

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        _, ce_loss, loss = _forward_with_visual_loss(
            model, x, ctx, y, src, ref_imgs, stroke_tok,
            visual_loss_fn=visual_loss_fn, spatial_head=spatial_head,
            geo_weight=geo_weight, raster_weight=raster_weight, spatial_weight=spatial_weight,
        )

        # Wait until model passes initial warmup before applying rollout advantage shaping
        if penalize and step >= penalty_warmup and step % 15 == 0:
            pen_loss, m_list = _mistake_penalty_loss(
                model, train_ds, stroke_tok, dev, ref_ink, ref_strokes,
                n_rollouts=2, penalty_weight=penalty_weight, tracker=tracker, ref_cache=ref_cache,
            )
            if m_list:
                mistake_log.extend(m_list)
            if pen_loss is not None:
                loss = loss + pen_loss

        loss.backward()
        _step_optimizers(model, optimizers, step, train_cfg, spatial_head.parameters() if spatial_head else ())

        if (step == 1 or step % 20 == 0) and step % eval_every != 0 and step != max_steps:
            print(f"  step {step}/{max_steps} | loss {loss.item():.4f} (ce {ce_loss.item():.4f})", flush=True)

        if step % eval_every == 0 or step == max_steps:
            m = _evaluate_creation(model, test_ds, stroke_tok, dev, train_ds=train_ds)
            issues = []
            if m["done_rate"] < 0.75:
                issues.append("incomplete_strokes(need_more_training)")
            if m["ink_ratio"] < 0.55:
                issues.append("too_sparse(need_more_training)")
            elif m["ink_ratio"] > 1.75:
                issues.append("over_drawn(check_data_or_lr)")
            if m["box_rate"] < 0.75:
                issues.append("collapsed_shape(need_more_training)")

            # Composite selection balances held-out NLL with 2D silhouette overlap & completion
            comp_score = m["val_loss"] - 0.5 * m["done_rate"] - 0.5 * m["raster_iou"]
            improved = comp_score < best_score - 1e-3
            if improved:
                best_score = comp_score
                best_val = min(best_val, m["val_loss"])
                stale_evals = 0
                P.save_checkpoint(best_pt, model.cpu(), asdict(data_cfg), stroke_tok.merges, step=step, sources=train_ds.sources)
                model.to(dev)
                mini.export(best_pt, best_npz, bits=bits)
                tag = "SAVED_BEST"
            else:
                stale_evals += 1
                tag = f"NO_VAL_IMPROVE({stale_evals}/{patience})"
                if m["val_loss"] > best_val + 0.25:
                    issues.append("overfitting(add_more_drawings_or_stop)")

            status = "GOOD_CREATION" if not issues else ", ".join(issues)
            pen_info = f" | penalized={len(mistake_log)}({','.join(mistake_log[-4:])})" if penalize else ""
            mistake_log.clear()
            print(
                f"step {step}/{max_steps} | train={loss.item():.4f} val={m['val_loss']:.4f} | "
                f"done={m['done_rate']:.0%} iou={m['raster_iou']:.2f} ink={m['ink_ratio']:.2f}x "
                f"strokes={m['stroke_ratio']:.2f}x box={m['box_rate']:.0%} | "
                f"{tag} | pointer: {status}{pen_info}",
                flush=True,
            )
            if not issues and stale_evals >= patience:
                print(f"Stopping early at step {step}: creation pointers pass and val converged.", flush=True)
                break
            if stale_evals >= patience + 2:
                print(f"Stopping early at step {step}: validation stopped improving (best_val={best_val:.4f}).", flush=True)
                break

    print(f"Best checkpoint -> {best_pt}")
    print(f"Best C++ model  -> {best_npz}")


def test_character_grid(
    model_path,
    source,
    prompts,
    n=4,
    temperature=0.5,
    seed=0,
    guidance=None,
    out_path="character_grid.svg",
    ref_path=None,
):
    """Render a pose x seed test sheet from an exported .npz or PyTorch .pt checkpoint."""
    import time
    if not os.path.isfile(model_path):
        raise SystemExit(f"Local model file not found: {model_path}\n"
                         "Run train or loop first, then pass the exported .npz or .pt file to --model.")
    print(f"Loading {model_path}...", flush=True)
    drawings = []
    total = len(prompts) * n
    idx = 0

    if model_path.endswith(".pt"):
        dev = P.resolve_device("cpu")
        model, ds, cfg, _ = P.load_for_sampling(model_path, dev)
        P.attach_pen_deltas(model, ds.stroke_tok)
        ref_t = _load_ref_image_tensor(ref_path) if model.cfg.cnn_cond else None
        g = (2.0 if cfg.label_drop > 0 else 1.0) if guidance is None else guidance
        sid = P.source_id(ds, source)
        blank = torch.from_numpy(ds.encode_text(""))[None].to(dev)
        torch.manual_seed(seed)
        for prompt in prompts:
            for k in range(n):
                idx += 1
                t0 = time.time()
                print(f"[{idx}/{total}] drawing '{prompt}' (seed {k})...", flush=True)
                out = model.generate(
                    torch.tensor([[ds.stroke_tok.BOS]], device=dev),
                    torch.from_numpy(ds.encode_text(prompt))[None].to(dev),
                    cfg.max_seq_length - 1,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    end_token=ds.stroke_tok.END,
                    pad_token=ds.stroke_tok.PAD,
                    source=torch.tensor([sid], device=dev),
                    guidance=g,
                    blank=blank,
                    ref_image=ref_t.to(dev) if ref_t is not None else None,
                )[0, 1:].cpu().numpy()
                drawings.append(ds.stroke_tok.decode(out))
                print(f"  done in {time.time() - t0:.1f}s", flush=True)
    else:
        pen = mini.InkCraft(model_path)
        rng = np.random.default_rng(seed)
        for prompt in prompts:
            for k in range(n):
                idx += 1
                t0 = time.time()
                print(f"[{idx}/{total}] drawing '{prompt}' (seed {k})...", flush=True)
                drawings.append(pen.draw(prompt, source=source, temperature=temperature, rng=rng, guidance=guidance))
                print(f"  done in {time.time() - t0:.1f}s", flush=True)
    mini.svg(mini.sheet(drawings, n), out_path, stroke=1.8, color="#111")
    print(f"Rendered {len(drawings)} drawings ({len(prompts)} poses x {n} seeds) -> {out_path}", flush=True)


def _add_training_flags(parser):
    parser.add_argument("--lora", action=argparse.BooleanOptionalAction, default=None,
                        help="Use LoRA adapters (auto-enabled with --base unless --freeze_backbone/--full_finetune)")
    parser.add_argument("--qlora", action="store_true", help="Shortcut for 4-bit QLoRA (--lora --qlora_bits 4)")
    parser.add_argument("--qlora_bits", type=int, default=0, choices=[0, 4, 8],
                        help="Quantize frozen base weights to 4-bit or 8-bit during LoRA training")
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--full_finetune", action="store_true", help="Update all base weights instead of LoRA")
    parser.add_argument("--adapt_bytes", action="store_true",
                        help="With --base sketch.pt, adapt byte-level prompt embeddings instead of SigLIP")
    parser.add_argument("--cnn_cond", action="store_true",
                        help="Attach a 2D StrokeCNN reference image encoder to cross-attention")
    parser.add_argument("--cnn_loss", action=argparse.BooleanOptionalAction, default=True,
                        help="Use 2D trajectory + soft-rasterized CNN visual + spatial map losses")
    parser.add_argument("--geo_weight", type=float, default=0.06)
    parser.add_argument("--raster_weight", type=float, default=0.20)
    parser.add_argument("--spatial_weight", type=float, default=0.15)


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

    inspect = sub.add_parser("inspect", help="Check character prompts and token lengths, with an optional SVG preview")
    inspect.add_argument("--data", nargs="+", required=True)
    inspect.add_argument("--grid", type=float, default=0.02)
    inspect.add_argument("--max_seq_length", type=int, default=160)
    inspect.add_argument("--preview")
    inspect.add_argument("--overfit", action="store_true", help="Use the vocabulary for training on all supplied drawings")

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
    t.add_argument("--overfit", action="store_true", help="Check and fit a tiny clean dataset with augmentation and holdout disabled")
    _add_training_flags(t)

    g = sub.add_parser("test", help="Render a pose x seed test grid for a trained character")
    g.add_argument("--model", default="out/characters/characters_best.npz")
    g.add_argument("--source", default="hero")
    g.add_argument("--prompts", default="standing|happy|running|shocked")
    g.add_argument("--n", type=int, default=4)
    g.add_argument("--temperature", type=float, default=0.5)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--guidance", type=float, default=None, help="1.0 is 2x faster; default uses model's CFG")
    g.add_argument("--ref", default=None, help="Optional reference .svg/.png/.parquet for --cnn_cond .pt models")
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
    lp.add_argument("--penalize", action="store_true", help="Apply 2D visual-advantage shaping on generated rollouts")
    lp.add_argument("--penalty_weight", type=float, default=0.02)
    _add_training_flags(lp)

    args = ap.parse_args()
    if args.cmd == "pack":
        build_parquet_from_svgs(args.svg_dir, args.out)
    elif args.cmd == "inspect":
        cfg = P.DataConfig(dataset=",".join(args.data), grid=args.grid, max_seq_length=args.max_seq_length,
                           max_text_length=32, holdout=0 if args.overfit else 10, max_words=1,
                           augment=0.0 if args.overfit else 0.5)
        train_ds, _, _ = P.sketch_datasets(cfg)
        check_character_data(train_ds, args.preview)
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
        ql_bits = 4 if args.qlora else args.qlora_bits
        use_lora = True if args.qlora else args.lora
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
            overfit=args.overfit,
            use_lora=use_lora,
            qlora_bits=ql_bits,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            full_finetune=args.full_finetune,
            adapt_bytes=args.adapt_bytes,
            cnn_cond=args.cnn_cond,
            cnn_loss=args.cnn_loss,
            geo_weight=args.geo_weight,
            raster_weight=args.raster_weight,
            spatial_weight=args.spatial_weight,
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
            ref_path=args.ref,
        )
    elif args.cmd == "loop":
        ql_bits = 4 if args.qlora else args.qlora_bits
        use_lora = True if args.qlora else args.lora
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
            use_lora=use_lora,
            qlora_bits=ql_bits,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            full_finetune=args.full_finetune,
            adapt_bytes=args.adapt_bytes,
            cnn_cond=args.cnn_cond,
            cnn_loss=args.cnn_loss,
            geo_weight=args.geo_weight,
            raster_weight=args.raster_weight,
            spatial_weight=args.spatial_weight,
        )


if __name__ == "__main__":
    main()
