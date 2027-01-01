"""DDP-ready Rectified Flow Matching trainer for InkCraft ImageGen (VAE + SigLIP + DiT)."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
import json
import math
import os
import sys
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from image_gen.components import (
    DEFAULT_DATASETS,
    DEFAULT_TEXT_ENCODER,
    EVAL_SIGLIP_MODEL,
    FrozenSiglipText,
    FrozenVAE,
    PrefetchIterator,
    make_text_encoder,
    save_image_grid,
    stream_captioned_batches,
)
from image_gen.dit import DiT, DiTConfig, flow_matching_loss, sample_flow

DEFAULT_PROMPTS = [
    "a cute orange cat sitting on a wooden table",
    "a cartoon superhero jumping in the sky",
    "a red house with a blue roof and green trees",
    "a smiling dog face on a bright yellow background",
    "a snowy mountain lake at sunset",
    "a fresh red apple with a green leaf",
    "an owl perched on a tree branch at night",
    "a futuristic robot walking in a city street",
]


def _lr_mult(step: int, warmup: int, local_steps: int = 0, resumed: bool = False,
             half_life_steps: int = 200_000, floor_mult: float = 0.2, resume_warmup: int = 50):
    warm = min(1.0, (step + 1) / max(1, warmup))
    if resumed and resume_warmup > 0 and local_steps < resume_warmup:
        # Gentle ramp on resume so AdamW moments re-align without shocking weights.
        warm *= 0.1 + 0.9 * ((local_steps + 1) / float(resume_warmup))
    g_decay = max(floor_mult, 0.5 ** (max(0, step) / float(half_life_steps))) if half_life_steps else 1.0
    return warm * g_decay


def _encode_conditioning(text_enc, prompts: list, dev: torch.device):
    if hasattr(text_enc, "encode_tokens"):
        emb, mask = text_enc.encode_tokens(prompts)
        return emb.to(dev, dtype=torch.float32), mask.to(dev, dtype=torch.bool)
    return text_enc.encode(prompts).to(dev, dtype=torch.float32), None


def train_image_gen(
    out_dir: str = "out/image_gen",
    dataset: str = ",".join(DEFAULT_DATASETS),
    image_key: str = "image",
    text_key: str = "caption",
    vae_id: str = "madebyollin/sdxl-vae-fp16-fix",
    text_encoder_id: str = DEFAULT_TEXT_ENCODER,
    image_size: int = 256,
    batch_size: int = 8,
    grad_accum: int = 1,
    steps: int = 1000,
    max_seconds: int = None,
    hidden_size: int = 512,
    depth: int = 12,
    num_heads: int = 8,
    patch_size: int = 2,
    lr: float = 2e-4,
    warmup: int = 200,
    ema_decay: float = 0.995,
    ema_every: int = 10,
    sample_every: int = 250,
    sample_steps: int = 24,
    guidance: float = 4.5,
    t_shift: float = 1.0,
    save_every: int = 250,
    save_best: bool = False,
    print_every: int = 20,
    prefetch: int = 2,
    resume_path: str = None,
    seed: int = 0,
    vae=None,
    text_encoder=None,
    batch_iter=None,
    prompts=None,
):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    start_t = time.monotonic()
    deadline = start_t + max_seconds if max_seconds is not None else None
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
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=20))
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"

    if is_main:
        os.makedirs(out_dir, exist_ok=True)
    latest_pt = os.path.join(out_dir, "ckpt_latest.pt")
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    if resume_path is None and os.path.isfile(latest_pt):
        resume_path = latest_pt

    vae = vae if vae is not None else FrozenVAE(model_id=vae_id, device=dev)
    text_enc = text_encoder if text_encoder is not None else make_text_encoder(text_encoder_id, device=dev)
    # Defer SigLIP2 eval scorer loading until first eval so startup can't fail on eval-only download.
    eval_scorer = text_enc if hasattr(text_enc, "encode_images") else None
    eval_scorer_failed = False
    text_dim = int(text_enc.dim)
    latent_ch = int(vae.latent_channels)
    latent_size = image_size // 8
    eval_prompts = list(prompts or DEFAULT_PROMPTS)

    saved = torch.load(resume_path, map_location="cpu", weights_only=False) if (resume_path and os.path.isfile(resume_path)) else {}
    target_arch = DiTConfig().arch_version
    if saved:
        old_cfg = saved.get("config", {})
        old_ver = int(old_cfg.get("arch_version", 1))
        old_enc = str(old_cfg.get("text_encoder", "google/siglip2-so400m-patch14-224"))
        old_tdim = int(old_cfg.get("text_dim", text_dim))
        if old_ver != target_arch or old_tdim != text_dim or old_enc != text_encoder_id:
            if is_main:
                print(
                    f"[upgrade] Incompatible checkpoint (arch=v{old_ver}, enc={old_enc}, dim={old_tdim}; "
                    f"need arch=v{target_arch}, enc={text_encoder_id}, dim={text_dim}); starting fresh V{target_arch} run.",
                    flush=True,
                )
                if os.path.isfile(metrics_path):
                    archive_path = os.path.join(out_dir, f"metrics_v{old_ver}_archive.jsonl")
                    os.replace(metrics_path, archive_path)
            saved = {}
    cfg = DiTConfig(**saved["config"]) if "config" in saved else DiTConfig(
        in_channels=latent_ch,
        patch_size=patch_size,
        hidden_size=hidden_size,
        depth=depth,
        num_heads=num_heads,
        text_dim=text_dim,
        text_encoder=text_encoder_id,
    )
    torch.manual_seed(seed + rank)
    raw_model = DiT(cfg).to(dev)
    if "model" in saved:
        raw_model.load_state_dict(saved["model"])
    if world_size > 1:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if dev.type == "cuda" else {}
        model = DDP(raw_model, **ddp_kwargs)
    else:
        model = raw_model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01)
    if "optimizer" in saved:
        opt.load_state_dict(saved["optimizer"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp and "scaler" in saved:
        scaler.load_state_dict(saved["scaler"])

    global_step = int(saved.get("step", 0))
    resumed = global_step > 0
    ema_updates = int(saved.get("ema_updates", 0))
    best_siglip_sim = float(saved.get("best_siglip_sim", float("-inf")))
    best_step = int(saved.get("best_step", 0))
    grad_accum = max(1, int(grad_accum))
    if "ema_model" in saved:
        ema_state = {k: v.detach().float().clone() if v.is_floating_point() else v.detach().clone()
                     for k, v in saved["ema_model"].items()}
    else:
        ema_state = {k: v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()
                     for k, v in raw_model.state_dict().items()}
    del saved

    if is_main:
        n_params = sum(p.numel() for p in raw_model.parameters())
        eff_batch = batch_size * world_size * grad_accum
        print(
            f"ImageGen DiT v{cfg.arch_version} ({cfg.depth}L-{cfg.num_heads}H-{cfg.hidden_size}D) | params={n_params:,} | "
            f"text={cfg.text_encoder} (dim={cfg.text_dim}) | "
            f"device={dev} | world_size={world_size} | eff_batch={eff_batch} (bs={batch_size}x{world_size}x{grad_accum}) | "
            f"t_shift={t_shift} | img={image_size}px -> latent={latent_ch}x{latent_size}x{latent_size}",
            flush=True,
        )

    def update_ema():
        nonlocal ema_updates
        ema_updates += 1
        d = min(ema_decay ** ema_every, (1.0 + ema_updates) / (10.0 + ema_updates))
        with torch.no_grad():
            for k, v in raw_model.state_dict().items():
                if ema_state[k].is_floating_point():
                    ema_state[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)
                else:
                    ema_state[k] = v.detach().cpu().clone()

    def _build_ckpt_state():
        return {
            "config": asdict(cfg),
            "model": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
            "ema_model": ema_state,
            "ema_updates": ema_updates,
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "step": global_step,
            "best_siglip_sim": best_siglip_sim,
            "best_step": best_step,
        }

    def save_ckpt(path: str = latest_pt):
        if not is_main:
            return
        torch.save(_build_ckpt_state(), path + ".tmp")
        os.replace(path + ".tmp", path)

    def sample_and_save(step_num: int):
        nonlocal best_siglip_sim, best_step, eval_scorer, eval_scorer_failed
        if not is_main:
            return
        backup = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        if ema_updates > 0:
            raw_model.load_state_dict({k: v.to(dev) for k, v in ema_state.items()})
        try:
            eval_emb, eval_mask = _encode_conditioning(text_enc, eval_prompts, dev)
            # Softer CFG while undertrained avoids harsh color clipping in early previews.
            eval_guidance = min(float(guidance), 3.0) if step_num < 10_000 else float(guidance)
            gen = torch.Generator(device=dev).manual_seed(42)
            with torch.amp.autocast("cuda", enabled=use_amp):
                lat = sample_flow(
                    raw_model, (len(eval_prompts), latent_ch, latent_size, latent_size),
                    eval_emb, steps=sample_steps, guidance=eval_guidance,
                    text_mask=eval_mask, t_shift=t_shift, generator=gen,
                )
            imgs = vae.decode(lat)
            save_image_grid(imgs, eval_prompts, os.path.join(out_dir, "samples.png"), cols=4)
            siglip_sim = None
            per_prompt = None
            is_best = False
            if eval_scorer is None and not eval_scorer_failed:
                try:
                    eval_scorer = FrozenSiglipText(model_id=EVAL_SIGLIP_MODEL, device=dev)
                except Exception as exc:
                    eval_scorer_failed = True
                    print(f"  [warn] SigLIP eval scorer unavailable ({exc}); continuing without eval score.", flush=True)
            if eval_scorer is not None and hasattr(eval_scorer, "encode_images"):
                try:
                    img_vecs = eval_scorer.encode_images(imgs).float().cpu()
                    txt_vecs = eval_scorer.encode(eval_prompts).float().cpu()
                    txt_vecs = txt_vecs / txt_vecs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    sims = (img_vecs * txt_vecs).sum(dim=-1).tolist()
                    siglip_sim = float(sum(sims) / max(len(sims), 1))
                    per_prompt = {p: round(float(s), 4) for p, s in zip(eval_prompts, sims)}
                    if siglip_sim > best_siglip_sim:
                        best_siglip_sim = siglip_sim
                        best_step = step_num
                        is_best = True
                except Exception as exc:
                    print(f"  [warn] SigLIP image-text eval skipped: {exc}", flush=True)
            row = {"ts": round(time.time(), 1), "kind": "eval", "step": step_num}
            if siglip_sim is not None:
                row["siglip_text_sim"] = round(siglip_sim, 5)
                row["is_best"] = is_best
                row["best_siglip_sim"] = round(best_siglip_sim, 5)
                row["best_step"] = best_step
                row["per_prompt"] = per_prompt
                tag = " *BEST*" if is_best else ""
                print(f"  eval step {step_num} | siglip_text_sim={siglip_sim:.4f}{tag}", flush=True)
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(row) + "\n")
            if is_best and save_best:
                save_ckpt(os.path.join(out_dir, "ckpt_best.pt"))
        finally:
            raw_model.load_state_dict(backup)
            del backup
        raw_model.train()

    stream_seed = int(seed) + rank + global_step
    if batch_iter is not None:
        stream = batch_iter
        prefetcher = None
    else:
        raw_stream = stream_captioned_batches(
            dataset_name=dataset, image_key=image_key, text_key=text_key,
            image_size=image_size, batch_size=batch_size, seed=stream_seed, random_crop=True,
        )
        prefetcher = PrefetchIterator(raw_stream, maxsize=prefetch) if prefetch > 0 else None
        stream = prefetcher if prefetcher is not None else raw_stream
    model.train()
    local_steps = 0
    bad_streak = 0
    t_log = time.monotonic()
    running = 0.0
    n_run = 0

    try:
        while deadline is not None or local_steps < steps:
            stop = bool(deadline is not None and time.monotonic() >= deadline) if is_main else False
            if world_size > 1:
                box = [stop]
                dist.broadcast_object_list(box, src=0)
                stop = box[0]
            if stop:
                break

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for micro_idx in range(grad_accum):
                # Retry locally if a single image/text encode yields NaN/Inf (keeps DDP ranks aligned).
                x0 = txt_emb = txt_mask = None
                for _ in range(4):
                    rgb_batch, captions = next(stream)
                    with torch.no_grad():
                        cand_x0 = vae.encode(rgb_batch).to(dev, dtype=torch.float32)
                        cand_emb, cand_mask = _encode_conditioning(text_enc, captions, dev)
                    if torch.isfinite(cand_x0).all() and torch.isfinite(cand_emb).all():
                        x0, txt_emb, txt_mask = cand_x0, cand_emb, cand_mask
                        break
                    if is_main:
                        print("  [warn] non-finite latent/text batch skipped; retrying.", flush=True)
                if x0 is None:
                    raise RuntimeError("Encountered 4 consecutive non-finite latent/text batches.")
                is_sync = micro_idx == grad_accum - 1
                sync_ctx = nullcontext() if (world_size <= 1 or is_sync) else model.no_sync()
                with sync_ctx:
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        micro_loss = flow_matching_loss(
                            model, x0, txt_emb, text_mask=txt_mask, t_shift=t_shift
                        ) / float(grad_accum)
                    scaler.scale(micro_loss).backward()
                step_loss += float(micro_loss.item())

            scaler.unscale_(opt)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
            is_bad = not (math.isfinite(step_loss) and math.isfinite(grad_norm))
            if world_size > 1:
                flag = torch.tensor([1 if is_bad else 0], device=dev, dtype=torch.int32)
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                is_bad = bool(flag.item())
            if is_bad:
                bad_streak += 1
                if is_main:
                    print(f"  [warn] non-finite step (loss={step_loss}, gnorm={grad_norm}, streak={bad_streak}); skipping update.", flush=True)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if bad_streak >= 20:
                    raise RuntimeError("Aborting after 20 consecutive non-finite optimizer steps.")
                continue
            bad_streak = 0
            mult = _lr_mult(global_step, warmup, local_steps=local_steps, resumed=resumed)
            for g in opt.param_groups:
                g["lr"] = lr * mult
            scaler.step(opt)
            scaler.update()

            global_step += 1
            local_steps += 1
            running += step_loss
            n_run += 1
            if ema_every > 0 and global_step % ema_every == 0:
                update_ema()

            if is_main and (local_steps == 1 or local_steps % max(1, print_every) == 0):
                dt = time.monotonic() - t_log
                t_log = time.monotonic()
                avg_l = running / max(n_run, 1)
                running, n_run = 0.0, 0
                per_s = dt if local_steps == 1 else dt / max(1, print_every)
                print(f"  step {global_step} | flow_loss={avg_l:.4f} | lr={lr * mult:.2e} | {per_s:.2f}s/step", flush=True)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"ts": round(time.time(), 1), "step": global_step, "flow_loss": round(avg_l, 5), "lr": lr * mult}) + "\n")

            if sample_every > 0 and local_steps % sample_every == 0:
                sample_and_save(global_step)
                if world_size > 1:
                    dist.barrier()
            if save_every > 0 and local_steps % save_every == 0:
                save_ckpt()
                if world_size > 1:
                    dist.barrier()

        save_ckpt()
        sample_and_save(global_step)
    finally:
        if prefetcher is not None:
            prefetcher.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    if is_main:
        print(f"ImageGen finished at step {global_step} -> {latest_pt}", flush=True)
    return latest_pt


def main():
    ap = argparse.ArgumentParser(description="InkCraft ImageGen (VAE + SigLIP + DiT + Flow Matching)")
    ap.add_argument("--out", default="out/image_gen")
    ap.add_argument("--dataset", default=",".join(DEFAULT_DATASETS), help="Comma-separated HuggingFace streaming image-caption datasets")
    ap.add_argument("--image-key", default="image")
    ap.add_argument("--text-key", default="caption")
    ap.add_argument("--vae-id", default="madebyollin/sdxl-vae-fp16-fix")
    ap.add_argument("--text-encoder", default=DEFAULT_TEXT_ENCODER, help="google/flan-t5-large, google/flan-t5-base, or google/siglip2-so400m-patch14-224")
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--max-seconds", type=int, default=None)
    ap.add_argument("--hidden-size", type=int, default=512)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--patch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sample-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--save-best", action="store_true")
    ap.add_argument("--t-shift", type=float, default=1.0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--print-every", type=int, default=20)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    train_image_gen(
        out_dir=args.out, dataset=args.dataset, image_key=args.image_key, text_key=args.text_key,
        vae_id=args.vae_id, text_encoder_id=args.text_encoder,
        image_size=args.image_size, batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        steps=args.steps, max_seconds=args.max_seconds, hidden_size=args.hidden_size,
        depth=args.depth, num_heads=args.num_heads, patch_size=args.patch_size,
        lr=args.lr, sample_every=args.sample_every, save_every=args.save_every,
        save_best=args.save_best, t_shift=args.t_shift, prefetch=args.prefetch,
        print_every=args.print_every, resume_path=args.resume, seed=args.seed,
    )


if __name__ == "__main__":
    main()
