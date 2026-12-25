from dataclasses import asdict
import numpy as np
import torch

import inkcraft as P
import lora as L
import strokes as S
import vision as V
from inference import engine as mini
from tools import train_character as TC


def _house():
    return [
        np.array([[0.0, 1.0], [0.0, 0.4], [1.0, 0.4], [1.0, 1.0], [0.0, 1.0]]),
        np.array([[0.0, 0.4], [0.5, 0.0], [1.0, 0.4]]),
        np.array([[0.4, 1.0], [0.4, 0.7], [0.6, 0.7], [0.6, 1.0]]),
    ]


def test_lora_and_qlora_preserve_forward_and_merge_cleanly(tmp_path):
    torch.manual_seed(0)
    st = P.ScribeTokenizer(grid=0.02, merges=[(0, 0, 10), (2, 2, 11)])
    cfg = P.ModelConfig(
        n_layer=2, n_head=2, n_embd=32, n_sources=3, pen_rotary=True, pen_pos_jitter=0,
        vocab_size=st.vocab_size, block_size=32, context_vocab_size=258, context_block_size=16,
    )
    base = P.InkTransformer(cfg).eval()
    for p in base.parameters():
        if p.ndim == 2:
            torch.nn.init.normal_(p, std=0.2)
    P.attach_pen_deltas(base, st)

    x = torch.tensor([[st.BOS, st.DOWN, 0, 10, st.UP, st.END]])
    ctx = torch.randint(1, 200, (1, 16))
    src = torch.tensor([1])
    with torch.inference_mode():
        ref_logits, _ = base(x, ctx, source=src)

    # FP32 LoRA starts identically at step 0 (B=0)
    m_fp = P.InkTransformer(cfg)
    m_fp.load_state_dict(base.state_dict())
    info_fp = L.apply_lora(m_fp, rank=4, alpha=8.0, dropout=0.0, bits=0)
    assert info_fp["replaced"] == 16  # 8 Linears per block * 2 blocks
    assert info_fp["trainable_params"] < info_fp["total_params"] * 0.25
    m_fp.eval()
    with torch.inference_mode():
        fp_logits, _ = m_fp(x, ctx, source=src)
    assert torch.allclose(ref_logits, fp_logits, atol=1e-5)

    # 4-bit QLoRA packs weights to uint8 and learns + merges back cleanly for C++/NumPy export
    m_q4 = P.InkTransformer(cfg)
    m_q4.load_state_dict(base.state_dict())
    info_q4 = L.apply_lora(m_q4, rank=4, alpha=8.0, dropout=0.0, bits=4)
    assert info_q4["bits"] == 4
    q_mod = m_q4.blocks[0].attn.q
    assert q_mod.qweight.dtype == torch.uint8 and q_mod.qweight.shape == (32, 16)

    m_q4.train()
    opt = L.make_lora_optimizer(m_q4, lr=1e-2)[0]
    y = torch.tensor([[st.DOWN, 0, 10, st.UP, st.END, -1]])
    for _ in range(5):
        opt.zero_grad()
        _, loss = m_q4(x, ctx, targets=y, source=src)
        loss.backward()
        opt.step()

    m_q4.eval()
    with torch.inference_mode():
        adapted_logits, _ = m_q4(x, ctx, source=src)

    pt_path = tmp_path / "merged.pt"
    npz_path = tmp_path / "merged.npz"
    P.save_checkpoint(pt_path, m_q4, asdict(P.DataConfig(max_seq_length=32, max_text_length=15)), st.merges, step=5, sources=["", "a", "b"])
    loaded_model, _ = P.load_checkpoint(pt_path)
    loaded_model.eval()
    with torch.inference_mode():
        reloaded_logits, _ = loaded_model(x, ctx, source=src)
    assert torch.allclose(adapted_logits, reloaded_logits, atol=1e-5)

    mini.export(pt_path, npz_path, bits=8)
    pen = mini.InkCraft(npz_path)
    assert pen.raw("hi", "a", guidance=1.0)[0].size > 0


def test_soft_visual_loss_and_spatial_head_backprop_gradients():
    torch.manual_seed(1)
    st = P.ScribeTokenizer(grid=0.02)
    pts = P.centred(_house())
    toks = st.encode_word(pts)
    x = torch.tensor([[st.BOS, *toks]])
    y = torch.tensor([[*toks, st.END]])

    logits = torch.randn(1, x.size(1), st.vocab_size, requires_grad=True)
    hidden = torch.randn(1, x.size(1), 32, requires_grad=True)
    pen_deltas = torch.as_tensor(st.token_deltas())

    vis_fn = V.SoftVisualLoss(canvas_size=32)
    spatial_head = V.SpatialAuxHead(32, grid_size=8)
    v_loss, gt_canvas = vis_fn(logits, x, y, pen_deltas, down_id=st.DOWN, up_id=st.UP)
    s_loss = spatial_head(hidden, y >= 0, gt_canvas)
    total = v_loss + s_loss
    total.backward()

    assert torch.isfinite(total) and total.item() > 0
    assert gt_canvas.shape == (1, 1, 32, 32) and gt_canvas.max() > 0.1
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0


def test_cnn_conditioned_transformer_forward_and_generate(tmp_path):
    torch.manual_seed(2)
    st = P.ScribeTokenizer(grid=0.02)
    cfg = P.ModelConfig(
        n_layer=2, n_head=2, n_embd=32, n_sources=2, pen_rotary=True, pen_pos_jitter=0,
        cnn_cond=True, cnn_channels=3, cnn_grid=4,
        vocab_size=st.vocab_size, block_size=32, context_vocab_size=258, context_block_size=16,
    )
    model = P.InkTransformer(cfg)
    P.attach_pen_deltas(model, st)
    ref_np = V.rasterize_points_np(P.centred(_house()), size=64, channels=3)
    ref_t = torch.from_numpy(ref_np)[None]
    x = torch.tensor([[st.BOS, st.DOWN, 0, 2, st.UP]])
    y = torch.tensor([[st.DOWN, 0, 2, st.UP, st.END]])
    ctx = torch.randint(1, 200, (1, 16))
    src = torch.tensor([1])

    logits, loss, hidden = model(x, ctx, targets=y, source=src, ref_image=ref_t, return_hidden=True)
    assert logits.shape == (1, 5, st.vocab_size) and hidden.shape == (1, 5, 32)
    loss.backward()
    assert model.ref_cnn.conv1[0].weight.grad is not None

    out = model.generate(
        torch.tensor([[st.BOS]]), ctx, 12, do_sample=False,
        end_token=st.END, pad_token=st.PAD, source=src,
        guidance=2.0, blank=torch.zeros_like(ctx), ref_image=ref_t,
    )
    assert out.shape[0] == 1 and out.shape[1] >= 2

    ckpt = tmp_path / "cnn.pt"
    P.save_checkpoint(ckpt, model, asdict(P.DataConfig(max_seq_length=32, max_text_length=15, label_drop=0.1)), st.merges, step=1, sources=["", "hero"])
    reloaded, _ = P.load_checkpoint(ckpt)
    assert reloaded.cfg.cnn_cond


def test_train_character_qlora_and_cnn_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    recs_a = []
    recs_b = []
    for k in range(12):
        jitter = [s + rng.normal(0, 0.004, s.shape) for s in _house()]
        recs_a.append({"id": f"a_{k}", "drawing_id": f"d_{k}", "label": "house", "strokes": S.normalize(jitter)})
        recs_b.append({"id": f"b_{k}", "drawing_id": f"e_{k}", "label": "hut", "strokes": S.normalize(jitter)})

    pq_a = str(tmp_path / "alpha.sketch.parquet")
    pq_b = str(tmp_path / "beta.sketch.parquet")
    S.save_strokes(recs_a, pq_a)
    S.save_strokes(recs_b, pq_b)

    # 1. Train base line-art model with CNN visual losses
    base_dir = tmp_path / "base_run"
    TC.train_characters([pq_a], str(base_dir), steps=8, batch_size=2, n_layer=2, n_head=2, n_embd=32, grid=0.02, max_seq_length=160, overfit=True)
    assert (base_dir / "characters.pt").exists() and (base_dir / "characters.npz").exists()

    # 2. Adapt onto new source with 4-bit QLoRA + CNN reference conditioning + closed-loop visual advantage
    adapt_dir = tmp_path / "qlora_cnn_loop"
    TC.loop_train_characters(
        [pq_b], str(adapt_dir),
        base_checkpoint=str(base_dir / "characters.pt"),
        max_steps=10, eval_every=5, batch_size=2, lr=5e-4,
        use_lora=True, qlora_bits=4, lora_rank=4, lora_alpha=8.0,
        cnn_cond=True, cnn_loss=True, penalize=True,
    )
    assert (adapt_dir / "characters_best.pt").exists() and (adapt_dir / "characters_best.npz").exists()

    grid_svg = tmp_path / "grid.svg"
    TC.test_character_grid(str(adapt_dir / "characters_best.pt"), "beta", ["hut"], n=1, temperature=0.0, out_path=str(grid_svg), ref_path=pq_b)
    assert grid_svg.exists()


def test_v2_sketch_qlora_transfer_and_format3_export(tmp_path):
    from tools.auto_train_v2 import _export_v2_npz, _init_from_sketch_ckpt, _v2_mistake_penalty
    from tools.comic_v2 import SHAPE_FILL_STROKE, TECH_BOLD, V2Tokenizer, _normalize_styled

    st = P.ScribeTokenizer(grid=0.02, merges=[(0, 0, 10), (2, 2, 11)])
    cfg = P.ModelConfig(
        n_layer=2, n_head=2, n_embd=32, n_sources=2, pen_rotary=True, pen_pos_jitter=0,
        vocab_size=st.vocab_size, block_size=256, context_vocab_size=258, context_block_size=16,
    )
    base = P.InkTransformer(cfg)
    P.attach_pen_deltas(base, st)
    base_pt = tmp_path / "base_line.pt"
    P.save_checkpoint(base_pt, base, asdict(P.DataConfig(grid=0.02, max_seq_length=256, max_text_length=15)), st.merges, step=1, sources=["", "a"])

    v2_tok = V2Tokenizer(grid=0.02, merges=st.merges)
    model, _, mcfg, _ = _init_from_sketch_ckpt(
        str(base_pt), v2_tok, n_sources=3, dev=torch.device("cpu"),
        use_lora=True, qlora_bits=4, lora_rank=4, lora_alpha=8.0, adapt_bytes=True,
    )
    P.attach_pen_deltas(model, v2_tok)
    assert L.has_lora(model) and mcfg.vocab_size == v2_tok.vocab_size

    styled = _normalize_styled([(_house()[0], TECH_BOLD, SHAPE_FILL_STROKE, 5)])
    toks = v2_tok.encode_styled(styled)
    x = torch.tensor([[v2_tok.BOS, *toks]])
    y = torch.tensor([[*toks, v2_tok.END]])
    data_cfg = P.DataConfig(dataset="v2", vectors="", grid=0.02, max_seq_length=256, max_text_length=15, text_end=True, label_drop=0.1)
    lbl = P.Labels(data_cfg)
    ctx = torch.from_numpy(lbl.encode("house"))[None]
    src = torch.tensor([2])

    vis_fn = V.SoftVisualLoss(canvas_size=32)
    logits, ce = model(x, ctx, targets=y, source=src)
    v_loss, _ = vis_fn(logits, x, y, model.pen_deltas, down_id=P.DOWN, up_id=P.UP)
    (ce + v_loss).backward()

    pen_loss, _ = _v2_mistake_penalty(
        model, [{"label": "house", "styled": styled}], v2_tok, lbl, torch.device("cpu"), ref_ink=2.0, src_id=2, n_rollouts=1
    )
    assert pen_loss is None or torch.isfinite(pen_loss)

    out_pt = tmp_path / "v2.pt"
    out_npz = tmp_path / "v2.npz"
    P.save_checkpoint(out_pt, model, asdict(data_cfg), v2_tok.merges, step=1, sources=["", "a", "b"])
    _export_v2_npz(str(out_pt), str(out_npz), bits=8)
    z = np.load(out_npz)
    import json
    assert json.loads(str(z["meta"]))["format"] == 3


def test_download_batch_and_extract_parallel_and_timeout(tmp_path, monkeypatch, capsys):
    from tools import auto_train_v2 as AT

    svg_bytes = (
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        b'<path d="M15 20 L85 20 L85 80 L15 80 Z" fill="#e53935" stroke="#111111" stroke-width="4"/>'
        b"</svg>"
    )
    seen_timeouts = []

    def fake_fetch(url, timeout=12):
        seen_timeouts.append(timeout)
        if "timeout" in url:
            raise TimeoutError("simulated timeout")
        return svg_bytes

    monkeypatch.setattr(AT, "_fetch_bytes", fake_fetch)

    staging = tmp_path / "b0"
    recs = AT._download_batch_and_extract(
        [
            ("https://example.invalid/ok1.svg", "cat", "openmoji", "1f431"),
            ("https://example.invalid/timeout.svg", "dog", "openmoji", "1f436"),
            ("https://example.invalid/ok2.svg", "bird", "openmoji", "1f426"),
        ],
        str(staging),
        max_workers=2,
        timeout=3,
    )
    assert len(recs) == 2
    assert all(t == 3 for t in seen_timeouts)
    assert not staging.exists()

    recs_fail = AT._download_batch_and_extract(
        [
            ("https://example.invalid/timeout1.svg", "a", "openmoji", "0001"),
            ("https://example.invalid/timeout2.svg", "b", "openmoji", "0002"),
        ],
        str(tmp_path / "b_fail"),
        max_workers=2,
        timeout=2,
    )
    assert recs_fail == []
    out = capsys.readouterr().out
    assert "0/2 SVGs downloaded" in out


def test_kaggle_train_v2_cpu_smoke(tmp_path, monkeypatch, capsys):
    from tools import auto_train_v2 as AT
    from tools import kaggle_train_v2 as KV2
    from tools.comic_v2 import SHAPE_FILL_STROKE, TECH_BOLD, _normalize_styled

    svg_bytes = (
        b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        b'<path d="M15 20 L85 20 L85 80 L15 80 Z" fill="#e53935" stroke="#111111" stroke-width="4"/>'
        b"</svg>"
    )
    monkeypatch.setattr(AT, "_fetch_bytes", lambda url, timeout=12: svg_bytes)
    monkeypatch.setattr(
        KV2,
        "_build_source_catalogs",
        lambda staging_root, enabled: {
            "openmoji": [(f"https://example.invalid/om_{i}.svg", "house", "openmoji", f"om_{i}") for i in range(40)],
            "twemoji": [(f"https://example.invalid/tw_{i}.svg", "star", "twemoji", f"tw_{i}") for i in range(40)],
        },
    )
    sample_styled = _normalize_styled([(_house()[0], TECH_BOLD, SHAPE_FILL_STROKE, 2)])
    monkeypatch.setattr(
        KV2,
        "_stream_quickdraw_batch",
        lambda cat, limit=40, offset=0: [
            {"id": f"qd_{cat}_{i}", "label": cat, "source": "quickdraw", "styled": sample_styled}
            for i in range(offset, offset + min(4, limit))
        ],
    )

    out_dir = tmp_path / "kv2_smoke"
    KV2.train_kaggle_v2(
        out_dir=str(out_dir),
        batches=1,
        batch_items=3,
        steps_per_batch=2,
        batch_size=2,
        n_layer=1,
        n_head=2,
        n_embd=32,
        max_seq=640,
        print_every=1,
    )
    assert (out_dir / "inkcraft_v2_best.pt").exists()
    assert (out_dir / "inkcraft_v2_best.npz").exists()
    assert (out_dir / "ckpt_latest.pt").exists()
    assert not (out_dir / "_staging").exists()
    out = capsys.readouterr().out
    assert "InkCraft V2 arch: 1L-2H-32D" in out
    assert "Extracted " in out
    assert "step 1/2" in out
    assert "SAVED_BEST" in out
    # Simulate an older checkpoint and ensure migration benchmarks the old best
    # before continuing with the same model and optimizer state.
    state = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    state.pop("curriculum_version")
    torch.save(state, out_dir / "ckpt_latest.pt")
    KV2.train_kaggle_v2(out_dir=str(out_dir), batches=2, batch_items=6, steps_per_batch=2,
                       batch_size=2, max_seq=640, print_every=1)
    resumed = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert resumed["step"] == 4 and resumed["curriculum_version"] == 3
    assert (out_dir / "baseline-evaluation.json").exists()
    assert (out_dir / "best-evaluation.json").exists()
    import json
    best_eval = json.loads((out_dir / "best-evaluation.json").read_text(encoding="utf-8"))
    assert best_eval.get("guidance") == 2.0
    assert best_eval.get("seeds") == [5, 19]
    assert {row.get("seed") for row in best_eval["samples"]} == {5, 19}
    metrics_lines = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(r["kind"] == "eval" for r in metrics_lines) and any(r["kind"] == "val" for r in metrics_lines)

    # Simulate a drifted checkpoint far past inkcraft_v2_best.pt and confirm stale rewind recovers best step.
    drifted = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    drifted["step"] = 100
    drifted["batch_step"] = 0
    torch.save(drifted, out_dir / "ckpt_latest.pt")
    best_step = torch.load(out_dir / "inkcraft_v2_best.pt", map_location="cpu", weights_only=False)["step"]
    KV2.train_kaggle_v2(
        out_dir=str(out_dir), batches=3, batch_items=6, steps_per_batch=2,
        batch_size=2, max_seq=640, rewind_stale_steps=10, print_every=1,
    )
    rewound = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert rewound["step"] == best_step + 2
    assert "Rewound stale checkpoint from step 100" in capsys.readouterr().out


def test_rasterize_points_channels_and_styled_rgb():
    from tools.comic_v2 import PALETTE, SHAPE_FILL_STROKE, SHAPE_STROKE, TECH_BOLD, _normalize_styled

    assert list(V.PALETTE_RGB) == [rgb for _, rgb in PALETTE]
    pts = P.centred(_house())
    r2 = V.rasterize_points_np(pts, size=32, channels=2)
    r3 = V.rasterize_points_np(pts, size=32, channels=3)
    assert r2.shape == (2, 32, 32) and r3.shape == (3, 32, 32)
    assert np.allclose(r2, r3[:2])

    # Filled red square should produce red pixels on a white background
    styled = _normalize_styled([
        (_house()[0], TECH_BOLD, SHAPE_FILL_STROKE, 5),
        (_house()[1], TECH_BOLD, SHAPE_STROKE, 6),
    ])
    rgb = V.rasterize_styled_rgb(styled, size=64)
    assert rgb.shape == (64, 64, 3) and rgb.dtype == np.uint8
    assert (rgb[0, 0] == np.array([255, 255, 255])).all()
    red_px = (rgb[..., 0] > 200) & (rgb[..., 1] < 120) & (rgb[..., 2] < 120)
    assert red_px.sum() > 50


def test_soft_visual_loss_global_and_v2_color_style_gradients():
    from tools.comic_v2 import SHAPE_FILL_STROKE, TECH_BOLD, V2Tokenizer, _normalize_styled

    v2_tok = V2Tokenizer(grid=0.02)
    styled = _normalize_styled([(_house()[0], TECH_BOLD, SHAPE_FILL_STROKE, 5)])  # red
    toks = v2_tok.encode_styled(styled)
    x = torch.tensor([[v2_tok.BOS, *toks]])
    y = torch.tensor([[*toks, v2_tok.END]])
    pen_deltas = torch.as_tensor(v2_tok.token_deltas())
    vis_fn = V.SoftVisualLoss(canvas_size=32)

    logits = torch.randn(1, x.size(1), v2_tok.vocab_size, requires_grad=True)
    v_loss, gt_canvas = vis_fn(
        logits, x, y, pen_deltas, down_id=P.DOWN, up_id=P.UP, style_base=v2_tok.style_base
    )
    v_loss.backward()
    assert torch.isfinite(v_loss) and gt_canvas.shape == (1, 1, 32, 32)
    sb = v2_tok.style_base
    assert logits.grad[..., :P.DOWN].abs().sum() > 0
    assert logits.grad[..., sb : sb + 4].abs().sum() > 0
    assert logits.grad[..., sb + 4 : sb + 7].abs().sum() > 0
    assert logits.grad[..., sb + 7 : sb + 19].abs().sum() > 0

    # Predicting orange (11) for red (5) should have lower RGB style loss than blue (6)
    def loss_with_color(col_idx):
        lg = torch.full((1, x.size(1), v2_tok.vocab_size), -6.0)
        for t_i in range(x.size(1)):
            lg[0, t_i, y[0, t_i]] = 6.0
        col_pos = int((y[0] == sb + 7 + 5).nonzero()[0].item())
        lg[0, col_pos, sb + 7 + 5] = -6.0
        lg[0, col_pos, sb + 7 + col_idx] = 6.0
        val, _ = vis_fn(lg, x, y, pen_deltas, down_id=P.DOWN, up_id=P.UP, style_base=sb, style_weight=0.5)
        return val.item()

    assert loss_with_color(11) < loss_with_color(6)


def test_siglip_visual_scorer_with_mock_encoder():
    from tools.comic_v2 import SHAPE_FILL_STROKE, TECH_BOLD, _normalize_styled

    class FakeEnc:
        def rgb_images(self, imgs):
            # Unit vector derived from mean normalized RGB of each rendered drawing
            vecs = np.stack([img.mean(axis=(0, 1)) for img in imgs], axis=0).astype(np.float32)
            return vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)

        def texts(self, prompts):
            return np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(prompts), 1))

    red_sq = _normalize_styled([(_house()[0], TECH_BOLD, SHAPE_FILL_STROKE, 5)])
    blue_sq = _normalize_styled([(_house()[0], TECH_BOLD, SHAPE_FILL_STROKE, 6)])
    scorer = V.SiglipVisualScorer(encoder=FakeEnc(), size=64)
    res = scorer.score_drawings([red_sq, blue_sq], ["red house", "blue house"], [red_sq, red_sq])
    assert len(res) == 2
    assert res[0]["ref_sim"] > 0.999
    assert res[0]["text_sim"] > res[1]["text_sim"]


def test_visual_advantage_tracker_rewards_good_and_penalizes_bad():
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = type("Cfg", (), {"block_size": 16})()
            self.logits = torch.nn.Parameter(torch.zeros(1, 3, 6))

        def forward(self, x, ctx, source=None):
            return self.logits.expand(x.size(0), -1, -1), None

    seq = torch.tensor([0, 1, 2, 3])
    ctx = torch.zeros(4)

    # Strong clean rollout (score > baseline + margin, no issue) should increase target token log-probs.
    m_good = TinyModel()
    t_good = V.VisualAdvantageTracker()
    loss_good = t_good.loss(m_good, [seq], [ctx], [1], [0.90], [None], pad_id=5, weight=0.1)
    assert loss_good is not None and loss_good.item() > 0
    loss_good.backward()
    assert m_good.logits.grad[0, 0, 1].item() < 0  # gradient descent increases logit of token 1

    # Bad rollout (reason set) should decrease target token log-probs.
    m_bad = TinyModel()
    t_bad = V.VisualAdvantageTracker()
    loss_bad = t_bad.loss(m_bad, [seq], [ctx], [1], [0.20], ["stutter"], pad_id=5, weight=0.1)
    assert loss_bad is not None and loss_bad.item() > 0
    loss_bad.backward()
    assert m_bad.logits.grad[0, 0, 1].item() > 0  # gradient descent decreases logit of token 1

