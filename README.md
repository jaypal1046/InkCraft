# InkCraft ImageGen

Compact, clean **Latent DiT + Rectified Flow Matching** text-to-image trainer built to train continuously on Kaggle `GPU T4 x2` DDP sessions.

*(The earlier PenGPT stroke/handwriting codebase is preserved under git tag `archive/pengpt-v2`.)*

---

## Project Layout

```text
.github/workflows/image-gen-training.yml   # Daily Kaggle T4x2 trigger (01:17 IST)
image_gen/
  __init__.py      # Package exports
  dit.py           # 2D-RoPE DiT, adaLN-Zero, masked text pooling, Flow Matching + Heun/Euler CFG sampler
  components.py    # Frozen SDXL VAE, SigLIP2 encoder + bounded LRU caches, streaming datasets, grid saver
  train.py         # DDP trainer (grad accumulation, smooth global LR, EMA, resume, SigLIP eval)
  sample.py        # Local CPU/CUDA PNG generator CLI
tools/
  launch_image_gen.py   # Packages image_gen/, manages Kaggle dataset checkpoints, pushes runs
tests/
  test_image_gen.py     # Unit tests (no GPU or downloads required)
```

---

## Architecture & Defaults

- **VAE:** `madebyollin/sdxl-vae-fp16-fix` (`256×256×3` ↔ `32×32×4` latents)
- **Text encoder:** `google/flan-t5-large` bidirectional encoder-only LLM (`T5EncoderModel`, FP32-safe on T4 at `~1.36 GB` VRAM, per-token L2-normalized `(B, 128, 1024)` + valid mask; configurable via `--text-encoder`, with lazy `SigLIP2` kept on rank 0 only for `siglip_text_sim` eval)
- **Backbone:** DiT **v2** — `12L / 8H / 512D`, `patch_size=2`, **SwiGLU** MLP, **adaLN-Zero gated cross-attention**, 2D RoPE, fused-friendly `RMSNorm` + `QK-Norm` (`arch_version=2`)
- **Training:** Rectified Flow Matching + logit-normal `t` + resolution `t_shift`, native PyTorch `DDP` (`no_sync` grad accumulation, effective batch `64` = `8 × 2 × 4`), bounded background prefetch thread, aspect-safe random crop + flip augmentation, EMA decay `0.995`, smooth global LR decay with 50-step resume ramp, session-rotated stream seed, best-`siglip_text_sim` tracking
- **Streaming datasets:**
  - `jxie/coco_captions` (MS-COCO Parquet)
  - `pixparse/cc12m-wds` (CC12M WebDataset `.tar`, `2,176` shards)
  - `brivangl/midjourney-v6-llava` (Midjourney v6 Parquet, `40k` rows)
  - `OpenDatasets/dalle-3-dataset` (DALL-E 3 Parquet, `19k` rows)

---

## Commands

Run tests locally (no cache files):

```powershell
python -B -m pytest tests/ -p no:cacheprovider -v
```

Generate images from a checkpoint:

```powershell
python image_gen/sample.py --ckpt out/image_gen/ckpt_latest.pt --prompts "a snowy mountain lake at sunset|a fresh red apple with a green leaf" --steps 16 --size 256 --out out/image_gen/local_sample.png
```

Automated training runs via GitHub Actions (`.github/workflows/image-gen-training.yml`) daily at `01:17 IST` (`3h 50m` train / `4h 05m` timeout on `GPU T4 x2`), checkpointing to the private Kaggle dataset `inkcraft-image-gen-checkpoints`.

### Daytime Google Colab Runner

Paste into a single Colab cell (with T4 GPU enabled and `KAGGLE_API_TOKEN` in Colab Secrets):

```python
import os
from google.colab import userdata

for k in ("KAGGLE_API_TOKEN", "HF_TOKEN", "GITHUB_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
    try:
        v = userdata.get(k)
        if v:
            os.environ[k] = v
    except Exception:
        pass

os.environ["IG_MAX_SECONDS"] = "3600"      # 1 hr per batch (auto-syncs to Kaggle after EACH hour!)
os.environ["IG_SYNC_DATASET"] = "1"        # set "0" for test-only without touching Kaggle
os.environ["IG_ALLOW_V2_FRESH"] = "1"      # batch 1 only when replacing old v1 Kaggle checkpoint
os.environ["IG_INSPECT_ONLY"] = "0"

for batch in range(1, 4):                  # change 4 -> 2 for 1 hr, 3 for 2 hr, 5 for 4 hr
    print(f"\n================ INKCRAFT IMAGEGEN V2 — BATCH {batch}/3 (1 hr) ================\n")
    !curl -fsSL https://raw.githubusercontent.com/jaypal1046/InkCraft/main/tools/run_colab_day_training.sh -o /tmp/run_colab.sh && bash /tmp/run_colab.sh
    os.environ["IG_ALLOW_V2_FRESH"] = "0"  # always normal resume for batches 2+
```
