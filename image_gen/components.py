"""Frozen pretrained VAE, SigLIP text encoder wrapper, streaming dataset, and PNG contact sheet."""

from collections import OrderedDict
import gc
import io
import math
import queue
import random
import threading
import time
import numpy as np
from PIL import Image, ImageDraw
import torch


class FrozenVAE:
    """Lazy wrapper around a pretrained diffusers AutoencoderKL (SDXL/SD VAE)."""

    def __init__(self, model_id: str = "madebyollin/sdxl-vae-fp16-fix", device=None):
        self.model_id = model_id
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self._vae = None

    def _load(self):
        if self._vae is None:
            from diffusers import AutoencoderKL
            self._vae = AutoencoderKL.from_pretrained(
                self.model_id, torch_dtype=self.dtype, low_cpu_mem_usage=True,
            ).to(self.device).eval()
            for p in self._vae.parameters():
                p.requires_grad_(False)
            gc.collect()
        return self._vae

    @property
    def scaling_factor(self) -> float:
        return float(self._load().config.scaling_factor)

    @property
    def latent_channels(self) -> int:
        return int(self._load().config.latent_channels)

    @torch.no_grad()
    def encode(self, rgb_m1_1: torch.Tensor) -> torch.Tensor:
        """Encode (B, 3, H, W) images in [-1, 1] -> scaled latents (B, C, H/8, W/8)."""
        vae = self._load()
        x = rgb_m1_1.to(device=self.device, dtype=self.dtype)
        dist = vae.encode(x).latent_dist
        return dist.sample() * vae.config.scaling_factor

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> list:
        """Decode scaled latents (B, C, H/8, W/8) -> list of PIL.Image RGB."""
        vae = self._load()
        z = (latents.to(device=self.device, dtype=self.dtype) / vae.config.scaling_factor)
        imgs = vae.decode(z).sample.clamp(-1.0, 1.0)
        imgs = ((imgs + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        return [Image.fromarray(arr, mode="RGB") for arr in imgs]


SIGLIP_MODEL = "google/siglip2-so400m-patch14-224"
EVAL_SIGLIP_MODEL = "google/siglip-base-patch16-224"
SIGLIP_TOKENS = 64


class _SiglipBackend:
    """Minimal lazy HuggingFace SigLIP/SigLIP2 wrapper."""

    def __init__(self, name: str = SIGLIP_MODEL, device=None):
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float32 if str(self.dev) == "cpu" else torch.float16
        self.model = AutoModel.from_pretrained(name, dtype=dtype, low_cpu_mem_usage=True).to(self.dev).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        gc.collect()

    def unit(self, out):
        t = (out if torch.is_tensor(out) else out.pooler_output).float()
        return (t / t.norm(dim=-1, keepdim=True).clamp_min(1e-12)).cpu().numpy().astype(np.float16)

    def texts(self, texts: list, batch: int = 256):
        with torch.inference_mode():
            chunks = []
            for k in range(0, len(texts), batch):
                ids = self.tokenizer(
                    [t.lower() for t in texts[k : k + batch]],
                    padding="max_length", truncation=True, max_length=SIGLIP_TOKENS,
                    return_tensors="pt",
                )["input_ids"].to(self.dev)
                chunks.append(self.unit(self.model.get_text_features(input_ids=ids)))
            return np.concatenate(chunks, axis=0)


DEFAULT_TEXT_ENCODER = "google/flan-t5-large"
T5_MAX_TOKENS = 128


class FrozenT5Text:
    """Bounded LRU-cached bidirectional T5 encoder (e.g. google/flan-t5-large, d_model=1024).

    Runs in FP32 even on T4 CUDA GPUs (~1.36 GB VRAM for encoder-only flan-t5-large)
    because T5 MLP activations can overflow FP16 on Turing GPUs without BF16.
    """

    def __init__(self, model_id: str = DEFAULT_TEXT_ENCODER, backend=None, device=None,
                 max_length: int = T5_MAX_TOKENS, max_token_cache: int = 256):
        self.model_id = str(model_id)
        self._backend = backend
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_length = int(max_length)
        self._max_token_cache = int(max_token_cache)
        self._tok_cache = OrderedDict()
        self._dim = None

    def _get(self):
        if self._backend is None:
            from transformers import AutoTokenizer, T5EncoderModel

            tok = AutoTokenizer.from_pretrained(self.model_id)
            model = T5EncoderModel.from_pretrained(
                self.model_id, dtype=torch.float32, low_cpu_mem_usage=True,
            ).to(self._device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            gc.collect()
            self._backend = (tok, model)
        return self._backend

    @property
    def dim(self) -> int:
        if self._dim is None:
            seq, _ = self.encode_tokens(["a photo"])
            self._dim = int(seq.shape[-1])
        return self._dim

    def _tok_cache_put(self, key: str, seq_fp16: np.ndarray, mask: np.ndarray):
        self._tok_cache[key] = (seq_fp16, mask)
        self._tok_cache.move_to_end(key)
        while self._max_token_cache > 0 and len(self._tok_cache) > self._max_token_cache:
            self._tok_cache.popitem(last=False)

    def encode_tokens(self, prompts: list, max_length: int = None, batch: int = 32):
        """Return per-token L2-normalized T5 states (B, L, D) float32 and valid mask (B, L) bool."""
        ml = int(max_length or self.max_length)
        keys = [(p or "").strip() for p in prompts]
        missing = []
        for k in keys:
            if k in self._tok_cache:
                self._tok_cache.move_to_end(k)
            else:
                missing.append(k)
        if missing:
            unique = list(dict.fromkeys(missing))
            tok, model = self._get()
            with torch.no_grad():
                for k0 in range(0, len(unique), batch):
                    chunk = unique[k0 : k0 + batch]
                    toks = tok(
                        chunk,
                        padding="max_length",
                        truncation=True,
                        max_length=ml,
                        return_tensors="pt",
                    )
                    ids = toks["input_ids"].to(self._device)
                    attn = toks.get("attention_mask")
                    if attn is None:
                        pad_id = getattr(tok, "pad_token_id", None)
                        attn = (ids != int(pad_id)).long() if pad_id is not None else torch.ones_like(ids)
                    else:
                        attn = attn.to(self._device)
                    mask_np = attn.bool().cpu().numpy()
                    for r in range(mask_np.shape[0]):
                        if not mask_np[r].any():
                            mask_np[r, 0] = True
                            attn[r, 0] = 1
                    hs = model(input_ids=ids, attention_mask=attn).last_hidden_state.float()
                    hs = torch.nan_to_num(hs, nan=0.0, posinf=0.0, neginf=0.0)
                    hs = hs / hs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    hs_np = hs.cpu().numpy().astype(np.float16)
                    for k, seq, m in zip(chunk, hs_np, mask_np):
                        self._tok_cache_put(k, seq, m)
        seqs = np.stack([self._tok_cache[k][0] for k in keys], axis=0).astype(np.float32)
        masks = np.stack([self._tok_cache[k][1] for k in keys], axis=0)
        self._dim = int(seqs.shape[-1])
        return torch.from_numpy(seqs), torch.from_numpy(masks)

    def encode(self, prompts: list) -> torch.Tensor:
        """Masked mean-pooled embedding (B, D) for compatibility with pooled callers."""
        seqs, masks = self.encode_tokens(prompts)
        m = masks.float().unsqueeze(-1)
        pooled = (seqs * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return pooled / pooled.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def make_text_encoder(model_id: str = DEFAULT_TEXT_ENCODER, device=None):
    """Build either a T5 encoder (default flan-t5-large) or SigLIP/SigLIP2 text encoder."""
    mid = str(model_id or DEFAULT_TEXT_ENCODER).strip()
    if "siglip" in mid.lower():
        return FrozenSiglipText(model_id=mid, device=device)
    return FrozenT5Text(model_id=mid, device=device)


class FrozenSiglipText:
    """Bounded LRU-cached SigLIP/SigLIP2 text/image encoder."""

    def __init__(self, model_id: str = SIGLIP_MODEL, backend=None, device=None, max_cache: int = 4096, max_token_cache: int = 512):
        self.model_id = str(model_id)
        self._backend = backend
        self._device = str(device) if device is not None else None
        self._max_cache = int(max_cache)
        self._max_token_cache = int(max_token_cache)
        self._cache = OrderedDict()
        self._tok_cache = OrderedDict()
        self._dim = None

    def _get(self):
        if self._backend is None:
            self._backend = _SiglipBackend(name=self.model_id, device=self._device)
        return self._backend

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.encode(["a photo"]).shape[-1])
        return self._dim

    def _cache_put(self, key: str, vec: np.ndarray):
        self._cache[key] = vec
        self._cache.move_to_end(key)
        while self._max_cache > 0 and len(self._cache) > self._max_cache:
            self._cache.popitem(last=False)

    def encode(self, prompts: list) -> torch.Tensor:
        keys = [(p or "").strip().lower() for p in prompts]
        missing = []
        for k in keys:
            if k in self._cache:
                self._cache.move_to_end(k)
            else:
                missing.append(k)
        if missing:
            unique = list(dict.fromkeys(missing))
            vecs = np.asarray(self._get().texts(unique), dtype=np.float32)
            for k, v in zip(unique, vecs):
                norm = max(float(np.linalg.norm(v)), 1e-12)
                self._cache_put(k, v / norm)
        arr = np.stack([self._cache[k] for k in keys], axis=0)
        self._dim = int(arr.shape[-1])
        return torch.from_numpy(arr)

    def _tok_cache_put(self, key: str, seq_fp16: np.ndarray, mask: np.ndarray):
        self._tok_cache[key] = (seq_fp16, mask)
        self._tok_cache.move_to_end(key)
        while self._max_token_cache > 0 and len(self._tok_cache) > self._max_token_cache:
            self._tok_cache.popitem(last=False)

    def encode_tokens(self, prompts: list, max_length: int = 64, batch: int = 32):
        """Return per-token L2-normalized text states (B, L, D) float32 and valid mask (B, L) bool."""
        keys = [(p or "").strip().lower() for p in prompts]
        missing = []
        for k in keys:
            if k in self._tok_cache:
                self._tok_cache.move_to_end(k)
            else:
                missing.append(k)
        if missing:
            unique = list(dict.fromkeys(missing))
            enc = self._get()
            if hasattr(enc, "model") and hasattr(enc.model, "text_model") and hasattr(enc, "tokenizer"):
                tok_fn = enc.tokenizer
                torch_mod = getattr(enc, "torch", torch)
                with torch_mod.no_grad():
                    for k0 in range(0, len(unique), batch):
                        chunk = unique[k0 : k0 + batch]
                        toks = tok_fn(
                            chunk,
                            padding="max_length",
                            truncation=True,
                            max_length=max_length,
                            return_tensors="pt",
                        )
                        ids = toks["input_ids"].to(enc.dev)
                        attn = toks.get("attention_mask")
                        if attn is not None:
                            attn_dev = attn.to(enc.dev)
                            mask_np = attn.bool().cpu().numpy()
                        else:
                            pad_id = getattr(tok_fn, "pad_token_id", None)
                            if pad_id is not None:
                                valid = ids != int(pad_id)
                            else:
                                valid = torch_mod.ones_like(ids, dtype=torch_mod.bool)
                            attn_dev = valid.long()
                            mask_np = valid.cpu().numpy()
                        # Guarantee at least one valid token per row so softmax never sees all-False.
                        for r in range(mask_np.shape[0]):
                            if not mask_np[r].any():
                                mask_np[r, 0] = True
                                attn_dev[r, 0] = 1
                        out = enc.model.text_model(input_ids=ids, attention_mask=attn_dev)
                        hs = out.last_hidden_state.float()
                        hs = hs / hs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                        hs_np = hs.cpu().numpy().astype(np.float16)
                        for k, seq, m in zip(chunk, hs_np, mask_np):
                            self._tok_cache_put(k, seq, m)
            else:
                vecs = np.asarray(enc.texts(unique), dtype=np.float32)
                for k, v in zip(unique, vecs):
                    norm = max(float(np.linalg.norm(v)), 1e-12)
                    self._tok_cache_put(k, (v / norm)[None, :].astype(np.float16), np.ones(1, dtype=bool))
        seqs = np.stack([self._tok_cache[k][0] for k in keys], axis=0).astype(np.float32)
        masks = np.stack([self._tok_cache[k][1] for k in keys], axis=0)
        self._dim = int(seqs.shape[-1])
        return torch.from_numpy(seqs), torch.from_numpy(masks)

    def encode_images(self, images: list, size: int = 224, batch: int = 16) -> torch.Tensor:
        """Encode list of RGB PIL images to unit-normalized SigLIP vectors."""
        enc = self._get()
        if hasattr(enc, "rgb_images"):
            arr = np.asarray(enc.rgb_images(images), dtype=np.float32)
            norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
            return torch.from_numpy(arr / norms)
        rgb = np.stack([np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.float32) for im in images], axis=0)
        outs = []
        with enc.torch.no_grad():
            x = enc.torch.from_numpy(rgb).to(enc.dev).to(enc.model.dtype).div(127.5).sub(1).permute(0, 3, 1, 2)
            for k in range(0, len(x), batch):
                outs.append(enc.unit(enc.model.get_image_features(pixel_values=x[k : k + batch])))
        return torch.from_numpy(np.concatenate(outs, axis=0).astype(np.float32))


def preprocess_pil(img: Image.Image, size: int = 256, random_crop: bool = False, hflip_prob: float = 0.5) -> torch.Tensor:
    """Crop & resize PIL image to (3, size, size) float32 tensor in [-1, 1].

    When random_crop=True (training), samples a mild scale (0.8-1.0) and position along
    both axes instead of always cutting at dead center, plus random horizontal flip.
    """
    img = img.convert("RGB")
    w, h = img.size
    short = min(w, h)
    if random_crop:
        side = max(1, int(round(short * random.uniform(0.8, 1.0))))
        left = random.randint(0, max(0, w - side))
        top = random.randint(0, max(0, h - side))
        img = img.crop((left, top, left + side, top + side))
        if hflip_prob > 0 and random.random() < hflip_prob:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
    else:
        left = (w - short) // 2
        top = (h - short) // 2
        img = img.crop((left, top, left + short, top + short))
    img = img.resize((size, size), Image.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


DEFAULT_DATASETS = (
    "jxie/coco_captions",
    "pixparse/cc12m-wds",
    "brivangl/midjourney-v6-llava",
    "OpenDatasets/dalle-3-dataset",
)


def parse_dataset_list(dataset_spec) -> list:
    if isinstance(dataset_spec, (list, tuple)):
        return [str(s).strip() for s in dataset_spec if str(s).strip()]
    return [s.strip() for s in str(dataset_spec).split(",") if s.strip()]


def _extract_sample(row: dict, image_key: str, text_key: str):
    """Extract (PIL.Image, caption str) from Parquet or WebDataset rows."""
    img = row.get(image_key)
    if img is None:
        for alt in ("image", "jpg", "jpeg", "png", "webp"):
            if row.get(alt) is not None:
                img = row[alt]
                break
    if isinstance(img, (bytes, bytearray)):
        try:
            img = Image.open(io.BytesIO(img))
            img.load()
        except Exception:
            return None, None
    elif isinstance(img, dict) and img.get("bytes"):
        try:
            img = Image.open(io.BytesIO(img["bytes"]))
            img.load()
        except Exception:
            return None, None

    cap = row.get(text_key)
    if not cap:
        for alt in ("caption", "txt", "prompt", "synthetic_caption", "llava", "captions"):
            if row.get(alt):
                cap = row[alt]
                break
    if not cap and isinstance(row.get("json"), dict):
        cap = row["json"].get("caption") or row["json"].get("text")
    if isinstance(cap, list):
        cap = cap[0] if cap else ""
    if img is None or not cap or not isinstance(img, Image.Image) or min(img.size) < 64:
        return None, None
    text = str(cap).strip()
    if len(text) < 8:
        return None, None
    lower = text.lower()
    if len(text.split()) < 3 and any(lower.endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp", ".gif")):
        return None, None
    return img, text


def _release_stream_memory():
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass


def _iter_source(dataset_name: str, split: str, image_key: str, text_key: str, image_size: int,
                 shuffle_buffer: int, seed: int, random_crop: bool = True):
    from datasets import load_dataset

    backoff = 2.0
    while True:
        ds = None
        try:
            ds = load_dataset(dataset_name, split=split, streaming=True)
            if shuffle_buffer > 0:
                ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
            for row in ds:
                img, cap = _extract_sample(row, image_key, text_key)
                if img is None:
                    continue
                try:
                    out_t = preprocess_pil(img, size=image_size, random_crop=random_crop)
                    backoff = 2.0
                    yield out_t, cap
                except Exception:
                    continue
            seed += 1
        except Exception as exc:
            print(f"  [warn] stream '{dataset_name}' interrupted ({exc}); retrying in {backoff:.0f}s...", flush=True)
            seed += 1
            time.sleep(backoff)
            backoff = min(60.0, backoff * 2.0)
            yield None
        finally:
            del ds
            _release_stream_memory()


def stream_captioned_batches(
    dataset_name=",".join(DEFAULT_DATASETS),
    split: str = "train",
    image_key: str = "image",
    text_key: str = "caption",
    image_size: int = 256,
    batch_size: int = 16,
    shuffle_buffer: int = 16,
    seed: int = 0,
    random_crop: bool = True,
    samples_per_source: int = 2048,
):
    """Stream balanced (RGB tensor [-1,1], caption str) batches across 1+ HuggingFace datasets.

    Keeps only one dataset stream open at a time (rotating every `samples_per_source` images)
    with a small shuffle buffer so Colab free tier (12.7 GB RAM) and 2-rank Kaggle DDP stay lean.
    """
    names = parse_dataset_list(dataset_name) or list(DEFAULT_DATASETS)
    chunk_size = max(batch_size, int(samples_per_source))
    imgs, caps = [], []
    round_idx = 0
    while True:
        name = names[round_idx % len(names)]
        src_seed = int(seed) + round_idx * 101
        round_idx += 1
        src = _iter_source(
            name, split, image_key, text_key, image_size,
            shuffle_buffer, src_seed, random_crop=random_crop,
        )
        got = 0
        try:
            while got < chunk_size:
                item = next(src)
                if item is None:
                    break
                img_t, cap = item
                imgs.append(img_t)
                caps.append(cap)
                got += 1
                if len(imgs) == batch_size:
                    yield torch.stack(imgs, dim=0), caps
                    imgs, caps = [], []
        finally:
            try:
                src.close()
            except Exception:
                pass
            del src
            _release_stream_memory()


class PrefetchIterator:
    """Bounded background-thread prefetcher to overlap streaming decode with GPU steps."""

    def __init__(self, source_iter, maxsize: int = 2):
        self._source = source_iter
        self._q = queue.Queue(maxsize=max(1, int(maxsize)))
        self._stop = threading.Event()
        self._sentinel = object()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            for item in self._source:
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if self._stop.is_set():
                    break
        except BaseException as exc:
            while not self._stop.is_set():
                try:
                    self._q.put(exc, timeout=0.2)
                    break
                except queue.Full:
                    continue
        finally:
            while not self._stop.is_set():
                try:
                    self._q.put(self._sentinel, timeout=0.2)
                    break
                except queue.Full:
                    continue

    def __iter__(self):
        return self

    def __next__(self):
        item = self._q.get()
        if item is self._sentinel:
            raise StopIteration
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass


def save_image_grid(images: list, prompts: list, out_path: str, cols: int = 4, pad: int = 8, label_h: int = 22):
    """Save a crisp labeled PNG contact sheet."""
    if not images:
        return
    w, h = images[0].size
    cols = max(1, min(cols, len(images)))
    rows = math.ceil(len(images) / cols)
    canvas = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + label_h + pad) + pad), (245, 245, 248))
    draw = ImageDraw.Draw(canvas)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + label_h + pad)
        canvas.paste(img.convert("RGB"), (x, y))
        max_chars = max(12, w // 7)
        label = (prompts[i] if i < len(prompts) else "")[:max_chars]
        draw.text((x + 2, y + h + 4), label, fill=(30, 30, 35))
    canvas.save(out_path)
