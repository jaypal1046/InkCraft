import json
import numpy as np
from PIL import Image
import torch

from image_gen import DiT, DiTConfig, flow_matching_loss, sample_flow
from image_gen.components import DEFAULT_DATASETS, FrozenSiglipText, parse_dataset_list, preprocess_pil, save_image_grid
from image_gen.train import train_image_gen


def test_dit_2d_rope_resolution_flexible_and_text_modes():
    cfg = DiTConfig(in_channels=4, patch_size=2, hidden_size=64, depth=2, num_heads=4, text_dim=32)
    model = DiT(cfg)

    # Pooled text (B, D) at 16x16 latent (128x128 RGB)
    x16 = torch.randn(2, 4, 16, 16)
    t = torch.rand(2)
    txt_pooled = torch.randn(2, 32)
    v16 = model(x16, t, txt_pooled)
    assert v16.shape == x16.shape

    # Same model handles 32x32 latent (256x256 RGB) + sequence text (B, L, D)
    x32 = torch.randn(2, 4, 32, 32)
    txt_seq = torch.randn(2, 5, 32)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[1, 3:] = False
    v32 = model(x32, t, txt_seq, text_mask=mask)
    assert v32.shape == x32.shape

    # Masked padding tokens must not affect pooled conditioning or cross-attention.
    txt_seq_pert = txt_seq.clone()
    txt_seq_pert[1, 3:] = torch.randn(2, 32) * 50.0
    v32_pert = model(x32, t, txt_seq_pert, text_mask=mask)
    assert torch.allclose(v32, v32_pert, atol=1e-5)

    # Dropped CFG branch must be independent of prompt content and padding mask.
    drop_all = torch.ones(2, dtype=torch.bool)
    mask_alt = torch.ones(2, 5, dtype=torch.bool)
    mask_alt[0, 1:] = False
    v_drop1 = model(x32, t, txt_seq, text_mask=mask, drop_mask=drop_all)
    v_drop2 = model(x32, t, txt_seq_pert, text_mask=mask_alt, drop_mask=drop_all)
    assert torch.allclose(v_drop1, v_drop2, atol=1e-5)


def test_flow_matching_loss_and_sampler():
    torch.manual_seed(0)
    cfg = DiTConfig(in_channels=4, patch_size=2, hidden_size=64, depth=2, num_heads=4, text_dim=16)
    model = DiT(cfg)
    x0 = torch.randn(2, 4, 8, 8)
    txt = torch.randn(2, 16)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    # With adaLN-Zero on all 3 block branches + final_ada, step 1 updates final_proj;
    # step 2 updates final_ada + x_embed; step 3 flows grads through text_proj + cross_attn.
    for step_i in range(3):
        opt.zero_grad()
        loss = flow_matching_loss(model, x0, txt, label_drop=0.0 if step_i == 2 else 0.5)
        assert torch.isfinite(loss) and loss.item() > 0
        loss.backward()
        if step_i == 0:
            assert model.final_proj.weight.grad is not None and model.final_proj.weight.grad.abs().sum() > 0
        opt.step()
    assert model.x_embed.weight.grad is not None and model.x_embed.weight.grad.abs().sum() > 0
    assert model.text_proj.weight.grad is not None and model.text_proj.weight.grad.abs().sum() > 0
    assert model.final_proj.weight.grad is not None

    # Native DDP safety: every parameter (including null_text at index 0) must receive a grad
    # even when label_drop=0.0 (all-False drop_mask).
    opt.zero_grad()
    loss_nodrop = flow_matching_loss(model, x0, txt, label_drop=0.0)
    loss_nodrop.backward()
    unused = [i for i, p in enumerate(model.parameters()) if p.grad is None]
    assert unused == [], f"Unused parameters without grad: {unused}"

    gen = torch.Generator().manual_seed(7)
    s_heun = sample_flow(model, (2, 4, 8, 8), txt, steps=4, guidance=3.0, method="heun", generator=gen)
    s_euler = sample_flow(model, (2, 4, 8, 8), txt, steps=4, guidance=1.0, method="euler", generator=gen)
    assert s_heun.shape == (2, 4, 8, 8) and torch.isfinite(s_heun).all()
    assert s_euler.shape == (2, 4, 8, 8) and torch.isfinite(s_euler).all()


def test_components_preprocess_cache_and_grid(tmp_path):
    raw = Image.new("RGB", (80, 60), (220, 80, 40))
    t = preprocess_pil(raw, size=64)
    assert t.shape == (3, 64, 64) and t.min() >= -1.0 and t.max() <= 1.0

    calls = []

    class FakeSig:
        def texts(self, prompts):
            calls.extend(prompts)
            return np.stack([np.ones(8, dtype=np.float32) * (i + 1) for i in range(len(prompts))], axis=0)

        def rgb_images(self, images):
            return np.ones((len(images), 8), dtype=np.float32)

    enc = FrozenSiglipText(backend=FakeSig(), max_cache=2, max_token_cache=2)
    e1 = enc.encode(["Red Cat", "red cat", "blue dog"])
    e2 = enc.encode(["RED CAT"])
    assert e1.shape == (3, 8) and torch.allclose(e1[0], e1[1]) and torch.allclose(e1[0], e2[0])
    assert len(calls) == 2
    enc.encode(["green bird"])
    assert len(enc._cache) == 2 and "red cat" in enc._cache and "blue dog" not in enc._cache
    img_v = enc.encode_images([raw, raw])
    assert img_v.shape == (2, 8) and torch.allclose(img_v.norm(dim=-1), torch.ones(2))

    # Fallback encode_tokens works cleanly when backend only exposes .texts()
    toks_fb, mask_fb = enc.encode_tokens(["red cat", "green bird"])
    assert toks_fb.shape == (2, 1, 8) and mask_fb.shape == (2, 1) and mask_fb.all()

    # Full token-sequence path with fake SigLIP text_model + LRU bound + per-token L2 norm
    class FakeOut:
        def __init__(self, hs):
            self.last_hidden_state = hs

    class FakeTextModel:
        def __call__(self, input_ids, attention_mask):
            B, L = input_ids.shape
            hs = torch.arange(1, B * L * 6 + 1, dtype=torch.float32).view(B, L, 6)
            return FakeOut(hs)

    class FakeTokBackend:
        dev = "cpu"
        torch = torch
        model = type("M", (), {"text_model": FakeTextModel()})()

        def tokenizer(self, texts, padding, truncation, max_length, return_tensors):
            B = len(texts)
            ids = torch.zeros(B, 4, dtype=torch.long)
            attn = torch.zeros(B, 4, dtype=torch.long)
            for i, txt in enumerate(texts):
                n = max(1, min(4, len(txt.split())))
                ids[i, :n] = 1
                attn[i, :n] = 1
            return {"input_ids": ids, "attention_mask": attn}

    tenc = FrozenSiglipText(backend=FakeTokBackend(), max_token_cache=2)
    tseq, tmask = tenc.encode_tokens(["a red cat", "dog"], max_length=4)
    assert tseq.shape == (2, 4, 6) and tmask.shape == (2, 4)
    assert tmask[0].tolist() == [True, True, True, False]
    assert tmask[1].tolist() == [True, False, False, False]
    assert torch.allclose(tseq.norm(dim=-1), torch.ones(2, 4), atol=1e-4)
    tenc.encode_tokens(["blue sky"])
    assert len(tenc._tok_cache) == 2

    out_png = tmp_path / "grid.png"
    save_image_grid([raw, raw, raw], ["a", "b", "c"], str(out_png), cols=2)
    assert out_png.exists() and Image.open(out_png).size[0] > 80


def test_train_image_gen_smoke_and_resume(tmp_path):
    class FakeVAE:
        latent_channels = 4

        def encode(self, rgb):
            # Downsample 8x via simple average pooling + pad to 4 channels.
            z = torch.nn.functional.avg_pool2d(rgb, 8)
            return torch.cat([z, z[:, :1]], dim=1)

        def decode(self, lat):
            rgb = lat[:, :3].clamp(-1.0, 1.0)
            rgb = torch.nn.functional.interpolate(rgb, scale_factor=8, mode="nearest")
            arr = ((rgb + 1.0) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            return [Image.fromarray(a, mode="RGB") for a in arr]

    class FakeTxt:
        dim = 16

        def encode(self, prompts):
            out = []
            for p in prompts:
                rng = np.random.default_rng(sum(ord(c) for c in p))
                out.append(rng.normal(size=16).astype(np.float32))
            return torch.from_numpy(np.stack(out, axis=0))

        def encode_images(self, images):
            vecs = np.ones((len(images), 16), dtype=np.float32)
            return torch.from_numpy(vecs / np.linalg.norm(vecs, axis=-1, keepdims=True))

    def fake_stream():
        while True:
            yield torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0), ["orange cat", "red apple"]

    out_dir = tmp_path / "ig_run"
    ckpt = train_image_gen(
        out_dir=str(out_dir), image_size=64, batch_size=2, steps=4,
        hidden_size=64, depth=2, num_heads=4, patch_size=2,
        ema_every=2, sample_every=4, save_every=4, sample_steps=2, print_every=2,
        vae=FakeVAE(), text_encoder=FakeTxt(), batch_iter=fake_stream(),
        prompts=["orange cat", "red apple"],
    )
    assert (out_dir / "samples.png").exists()
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines()]
    train_rows = [r for r in rows if "flow_loss" in r]
    eval_rows = [r for r in rows if r.get("kind") == "eval"]
    assert len(train_rows) >= 2 and all(np.isfinite(r["flow_loss"]) for r in train_rows)
    assert eval_rows and all("siglip_text_sim" in r and np.isfinite(r["siglip_text_sim"]) for r in eval_rows)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert state["step"] == 4 and state["ema_updates"] == 2

    # Resume for 2 more steps with grad_accum=2 and verify global_step advances cleanly to 6.
    ckpt2 = train_image_gen(
        out_dir=str(out_dir), image_size=64, batch_size=2, grad_accum=2, steps=2,
        hidden_size=64, depth=2, num_heads=4, patch_size=2,
        ema_every=2, sample_every=2, save_every=2, sample_steps=2, print_every=1,
        vae=FakeVAE(), text_encoder=FakeTxt(), batch_iter=fake_stream(),
        prompts=["orange cat", "red apple"],
    )
    state2 = torch.load(ckpt2, map_location="cpu", weights_only=False)
    assert state2["step"] == 6 and state2["ema_updates"] == 3


def test_lr_schedule_has_no_session_sawtooth():
    from image_gen.train import _lr_mult

    # Fresh run smoothly warms up and decays monotonically (no end-of-session plunge).
    vals = [_lr_mult(s, warmup=200, local_steps=s, resumed=False) for s in (0, 199, 20000, 60000, 100000)]
    assert vals[0] < vals[1] and vals[1] > vals[2] > vals[3] > vals[4]

    # Resume gently ramps from 0.1x up to the global curve without exceeding it.
    g_at_100k = _lr_mult(100000, warmup=200, local_steps=1000, resumed=True)
    r0 = _lr_mult(100000, warmup=200, local_steps=0, resumed=True)
    r50 = _lr_mult(100000, warmup=200, local_steps=50, resumed=True)
    assert 0.0 < r0 < r50 and abs(r50 - g_at_100k) < 1e-6


def test_default_multi_source_dataset_parsing():
    from image_gen.components import _extract_sample
    import io

    assert len(DEFAULT_DATASETS) == 4
    assert "reach-vb/pokemon-blip-captions" not in DEFAULT_DATASETS
    assert "pixparse/cc12m-wds" in DEFAULT_DATASETS
    assert "OpenDatasets/dalle-3-dataset" in DEFAULT_DATASETS
    assert parse_dataset_list(",".join(DEFAULT_DATASETS)) == list(DEFAULT_DATASETS)
    assert parse_dataset_list("  a/one , b/two , ") == ["a/one", "b/two"]

    # WebDataset row with JPEG bytes + txt caption
    im = Image.new("RGB", (96, 96), (40, 120, 200))
    buf = io.BytesIO()
    im.save(buf, format="JPEG")
    out_im, out_cap = _extract_sample({"jpg": buf.getvalue(), "txt": "Red Square at dusk in Moscow."}, "image", "caption")
    assert out_im is not None and out_cap == "Red Square at dusk in Moscow."

    # WebDataset fallback to json["caption"] and filename rejection
    out_im2, out_cap2 = _extract_sample({"jpg": im, "json": {"caption": "Photography lenses on a wooden table."}}, "image", "caption")
    assert out_im2 is not None and "Photography lenses" in out_cap2
    bad_im, bad_cap = _extract_sample({"image": im, "prompt": "TowerBridge.jpg"}, "image", "caption")
    assert bad_im is None and bad_cap is None


def test_sample_cli_helper_generates_png(tmp_path):
    from image_gen.sample import generate_images

    cfg = DiTConfig(in_channels=4, patch_size=2, hidden_size=32, depth=1, num_heads=4, text_dim=8)
    model = DiT(cfg)
    ckpt = tmp_path / "tiny.pt"
    torch.save({"config": cfg.__dict__, "model": model.state_dict(), "ema_model": model.state_dict(), "step": 5}, ckpt)

    class FakeVAE:
        def decode(self, lat):
            return [Image.new("RGB", (64, 64), (100, 150, 200)) for _ in range(lat.size(0))]

    class FakeTxt:
        def encode(self, prompts):
            return torch.randn(len(prompts), 8)

    out_png = tmp_path / "out.png"
    res = generate_images(str(ckpt), ["cat", "dog"], out_path=str(out_png), image_size=64, steps=2,
                          guidance=2.0, vae=FakeVAE(), text_encoder=FakeTxt())
    assert res == str(out_png) and out_png.exists()


def test_v2_arch_t_shift_prefetch_and_arch_guard(tmp_path):
    from image_gen.components import PrefetchIterator
    from image_gen.dit import _shift_timestep

    # Resolution-aware flow shift: shift=1 is identity, shift=3 moves t=0.5 -> 0.75
    t = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(_shift_timestep(t, 1.0), t)
    assert torch.allclose(_shift_timestep(t, 3.0), torch.tensor([0.0, 0.75, 1.0]))

    # V2 block has SwiGLU + 9-way adaLN modulation (self-attn, cross-attn, MLP)
    cfg = DiTConfig()
    assert cfg.arch_version == 2
    model_v2 = DiT(cfg)
    n_params = sum(p.numel() for p in model_v2.parameters())
    assert 65_000_000 < n_params < 90_000_000
    assert model_v2.blocks[0].ada_ln[-1].out_features == 9 * cfg.hidden_size

    # PrefetchIterator preserves order and closes cleanly
    pf = PrefetchIterator(iter([1, 2, 3, 4]), maxsize=2)
    assert list(pf) == [1, 2, 3, 4]
    pf.close()

    # Random crop & flip augmentation stays in [-1, 1] with exact shape
    raw = Image.new("RGB", (120, 80), (10, 200, 100))
    t_aug = preprocess_pil(raw, size=64, random_crop=True, hflip_prob=0.5)
    assert t_aug.shape == (3, 64, 64) and t_aug.min() >= -1.0 and t_aug.max() <= 1.0

    # Incompatible arch_version=1 checkpoint is safely ignored & old metrics archived
    out_dir = tmp_path / "upgrade_test"
    out_dir.mkdir()
    (out_dir / "metrics.jsonl").write_text('{"step": 100, "flow_loss": 0.9}\n', encoding="utf-8")
    old_ckpt = out_dir / "ckpt_latest.pt"
    torch.save({"config": {"in_channels": 4, "patch_size": 2, "hidden_size": 64, "depth": 2, "num_heads": 4, "text_dim": 16}, "step": 100}, old_ckpt)

    class FakeVAE:
        latent_channels = 4
        def encode(self, rgb):
            z = torch.nn.functional.avg_pool2d(rgb, 8)
            return torch.cat([z, z[:, :1]], dim=1)
        def decode(self, lat):
            return [Image.new("RGB", (64, 64), (50, 100, 150)) for _ in range(lat.size(0))]

    class FakeTxt:
        dim = 16
        def encode(self, prompts):
            return torch.ones(len(prompts), 16)
        def encode_images(self, images):
            return torch.ones(len(images), 16) / 4.0

    def fake_stream():
        while True:
            yield torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0), ["cat", "dog"]

    ckpt_new = train_image_gen(
        out_dir=str(out_dir), image_size=64, batch_size=2, steps=2,
        hidden_size=64, depth=2, num_heads=4, patch_size=2,
        sample_every=2, save_every=2, save_best=True, sample_steps=2, print_every=1, prefetch=0,
        vae=FakeVAE(), text_encoder=FakeTxt(), batch_iter=fake_stream(), prompts=["cat", "dog"],
    )
    assert (out_dir / "metrics_v1_archive.jsonl").exists()
    assert (out_dir / "ckpt_best.pt").exists()
    st = torch.load(ckpt_new, map_location="cpu", weights_only=False)
    assert st["step"] == 2 and st["config"]["arch_version"] == 2 and st["best_step"] == 2


def test_frozen_t5_text_encoder_and_factory():
    from image_gen.components import DEFAULT_TEXT_ENCODER, FrozenT5Text, make_text_encoder

    assert DEFAULT_TEXT_ENCODER == "google/flan-t5-large"
    assert isinstance(make_text_encoder("google/flan-t5-large"), FrozenT5Text)
    assert isinstance(make_text_encoder("google/siglip2-so400m-patch14-224"), FrozenSiglipText)

    class FakeOut:
        def __init__(self, hs):
            self.last_hidden_state = hs

    class FakeT5Model:
        def __call__(self, input_ids, attention_mask):
            B, L = input_ids.shape
            hs = torch.arange(1, B * L * 8 + 1, dtype=torch.float32).view(B, L, 8)
            hs[0, 0, 0] = float("nan")  # verify nan_to_num safety
            return FakeOut(hs)

    def fake_tok(texts, padding, truncation, max_length, return_tensors):
        B = len(texts)
        ids = torch.zeros(B, 5, dtype=torch.long)
        attn = torch.zeros(B, 5, dtype=torch.long)
        for i, txt in enumerate(texts):
            n = max(1, min(5, len(txt.split())))
            ids[i, :n] = 1
            attn[i, :n] = 1
        return {"input_ids": ids, "attention_mask": attn}

    enc = FrozenT5Text(backend=(fake_tok, FakeT5Model()), device="cpu", max_length=5, max_token_cache=2)
    seq, mask = enc.encode_tokens(["three red apples on table", "cat"])
    assert seq.shape == (2, 5, 8) and mask.shape == (2, 5)
    assert torch.isfinite(seq).all()
    assert mask[0].tolist() == [True, True, True, True, True]
    assert mask[1].tolist() == [True, False, False, False, False]
    assert torch.allclose(seq.norm(dim=-1), torch.ones(2, 5), atol=1e-3)

    pooled = enc.encode(["cat", "three red apples on table"])
    assert pooled.shape == (2, 8) and torch.allclose(pooled.norm(dim=-1), torch.ones(2), atol=1e-4)

    # LRU bound respected
    enc.encode_tokens(["blue sky"])
    assert len(enc._tok_cache) == 2


def test_train_skips_nonfinite_latent_batch(tmp_path):
    calls = {"n": 0}

    class FlakyVAE:
        latent_channels = 4
        def encode(self, rgb):
            calls["n"] += 1
            z = torch.nn.functional.avg_pool2d(rgb, 8)
            out = torch.cat([z, z[:, :1]], dim=1)
            if calls["n"] == 1:
                out[0, 0, 0, 0] = float("nan")
            return out
        def decode(self, lat):
            return [Image.new("RGB", (64, 64), (10, 20, 30)) for _ in range(lat.size(0))]

    class FakeTxt:
        dim = 16
        def encode(self, prompts):
            return torch.ones(len(prompts), 16)
        def encode_images(self, images):
            return torch.ones(len(images), 16) / 4.0

    def fake_stream():
        while True:
            yield torch.randn(2, 3, 64, 64).clamp(-1.0, 1.0), ["cat", "dog"]

    ckpt = train_image_gen(
        out_dir=str(tmp_path / "nan_guard"), image_size=64, batch_size=2, steps=1,
        hidden_size=64, depth=2, num_heads=4, patch_size=2,
        sample_every=1, save_every=1, sample_steps=2, print_every=1, prefetch=0,
        vae=FlakyVAE(), text_encoder=FakeTxt(), batch_iter=fake_stream(), prompts=["cat", "dog"],
    )
    assert calls["n"] == 2
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert st["step"] == 1 and all(torch.isfinite(v).all() for v in st["model"].values())
