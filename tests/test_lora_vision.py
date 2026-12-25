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

