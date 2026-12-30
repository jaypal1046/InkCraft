"""Generate PNG images locally from an InkCraft ImageGen DiT checkpoint."""

import argparse
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from image_gen.components import FrozenVAE, make_text_encoder, save_image_grid
from image_gen.dit import DiT, DiTConfig, sample_flow


def generate_images(
    ckpt_path: str,
    prompts: list,
    out_path: str = "out/image_gen/local_sample.png",
    image_size: int = 256,
    steps: int = 16,
    guidance: float = 4.5,
    method: str = "heun",
    t_shift: float = 1.0,
    seed: int = 42,
    use_raw: bool = False,
    vae_id: str = "madebyollin/sdxl-vae-fp16-fix",
    device: str = None,
    vae=None,
    text_encoder=None,
):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = dev.type == "cuda"
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = DiTConfig(**saved["config"])
    target_arch = DiTConfig().arch_version
    saved_arch = int(saved.get("config", {}).get("arch_version", 1))
    if saved_arch != target_arch:
        raise RuntimeError(f"Checkpoint {ckpt_path} is arch_version={saved_arch}, expected {target_arch}.")
    model = DiT(cfg).to(dev).eval()
    weights = saved["model"] if (use_raw or "ema_model" not in saved) else saved["ema_model"]
    model.load_state_dict({k: v.to(dev) for k, v in weights.items()})
    step = saved.get("step", "?")
    source = "raw" if (use_raw or "ema_model" not in saved) else "EMA"
    print(f"Loaded {ckpt_path} (step={step}, {source} weights) on {dev}", flush=True)

    vae = vae if vae is not None else FrozenVAE(model_id=vae_id, device=dev)
    text_enc = text_encoder if text_encoder is not None else make_text_encoder(cfg.text_encoder, device=dev)
    if hasattr(text_enc, "encode_tokens"):
        emb, mask = text_enc.encode_tokens(prompts)
        emb = emb.to(dev)
        mask = mask.to(dev)
    else:
        emb = text_enc.encode(prompts).to(dev)
        mask = None
    latent_size = image_size // 8
    gen = torch.Generator(device=dev).manual_seed(seed)

    print(f"Sampling {len(prompts)} image(s) at {image_size}px ({steps} steps, guidance={guidance})...", flush=True)
    with torch.amp.autocast("cuda", enabled=use_amp):
        lat = sample_flow(
            model,
            (len(prompts), cfg.in_channels, latent_size, latent_size),
            emb,
            steps=steps,
            guidance=guidance,
            text_mask=mask,
            method=method,
            t_shift=t_shift,
            generator=gen,
        )
    imgs = vae.decode(lat)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    save_image_grid(imgs, prompts, out_path, cols=min(4, len(imgs)))
    print(f"Saved -> {out_path}", flush=True)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="out/image_gen/ckpt_latest.pt")
    ap.add_argument("--prompts", default="a cute orange cat|a snowy mountain lake at sunset")
    ap.add_argument("--out", default="out/image_gen/local_sample.png")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--guidance", type=float, default=4.5)
    ap.add_argument("--method", choices=("heun", "euler"), default="heun")
    ap.add_argument("--t-shift", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-raw", action="store_true", help="Use raw weights instead of EMA weights")
    ap.add_argument("--vae-id", default="madebyollin/sdxl-vae-fp16-fix")
    args = ap.parse_args()
    prompts = [p.strip() for p in args.prompts.split("|") if p.strip()]
    generate_images(
        ckpt_path=args.ckpt,
        prompts=prompts,
        out_path=args.out,
        image_size=args.size,
        steps=args.steps,
        guidance=args.guidance,
        method=args.method,
        t_shift=args.t_shift,
        seed=args.seed,
        use_raw=args.use_raw,
        vae_id=args.vae_id,
    )


if __name__ == "__main__":
    main()
