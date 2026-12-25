import numpy as np
import torch

import inkcraft as P
import vision as V
from tools.comic_v2 import SHAPE_FILL_STROKE, TECH_BOLD, V2Tokenizer, _normalize_styled
from tools.train_v3 import CachedSiglipTextEncoder, load_real_character_svgs, train_v3


def _square_pts():
    return np.array([[-0.6, -0.6], [0.6, -0.6], [0.6, 0.6], [-0.6, 0.6], [-0.6, -0.6]], dtype=np.float32)


def test_splat_filled_regions_lights_polygon_interior():
    vis = V.SoftVisualLoss(canvas_size=32)
    xy = torch.tensor(_square_pts(), dtype=torch.float32).unsqueeze(0).requires_grad_(True)
    x_tokens = torch.tensor([[P.DOWN, 0, 2, 4, 6]])
    pen_down = torch.ones((1, 5), dtype=torch.bool)
    fill_w = torch.ones((1, 5), dtype=torch.float32, requires_grad=True)

    filled = vis.splat_filled_regions(xy, x_tokens, pen_down, fill_w, down_id=P.DOWN, n_fan=4, size=32)
    assert filled.shape == (1, 1, 32, 32)
    # Interior center (16, 16) should be clearly activated despite only perimeter vertices.
    assert filled[0, 0, 14:18, 14:18].mean().item() > 0.05
    filled.sum().backward()
    assert xy.grad is not None and xy.grad.abs().sum() > 0
    assert fill_w.grad is not None and fill_w.grad.abs().sum() > 0


def test_render_causal_canvas_and_closed_loop_generate(tmp_path):
    st = P.ScribeTokenizer(grid=0.02)
    cfg = P.ModelConfig(
        n_layer=2, n_head=2, n_embd=32, n_sources=2, pen_rotary=True, pen_pos_jitter=0,
        canvas_feedback=True, cnn_grid=4,
        vocab_size=st.vocab_size, block_size=32, context_vocab_size=258, context_block_size=16,
    )
    model = P.InkTransformer(cfg)
    P.attach_pen_deltas(model, st)

    empty = V.render_causal_canvas(torch.zeros((1, 0), dtype=torch.long), model.pen_deltas, P.DOWN, P.UP, size=32)
    assert empty.shape == (1, 1, 32, 32) and empty.abs().sum().item() == 0

    x = torch.tensor([[st.BOS, st.DOWN, 0, 0, 2, 2, st.UP]])
    y = torch.tensor([[st.DOWN, 0, 0, 2, 2, st.UP, st.END]])
    can = V.render_causal_canvas(x[:, :5], model.pen_deltas, P.DOWN, P.UP, size=32)
    assert can.shape == (1, 1, 32, 32) and can.max().item() > 0.05

    ctx = torch.randint(1, 128, (1, 16))
    src = torch.tensor([1])
    _, loss = model(x, ctx, targets=y, source=src, canvas_image=can)
    loss.backward()
    assert model.canvas_cnn.conv1[0].weight.grad is not None

    out = model.generate(
        torch.tensor([[st.BOS]]), ctx, 10, do_sample=False,
        end_token=st.END, pad_token=st.PAD, source=src,
        guidance=2.0, blank=torch.zeros_like(ctx), canvas_feedback_every=4,
    )
    assert out.shape[0] == 1 and out.shape[1] >= 2

    ckpt = tmp_path / "v3_cf.pt"
    P.save_checkpoint(ckpt, model, {"max_seq_length": 32, "max_text_length": 15, "label_drop": 0.1}, st.merges, step=1, sources=["", "a"])
    reloaded, _ = P.load_checkpoint(ckpt)
    assert reloaded.cfg.canvas_feedback is True


def test_load_real_character_svgs_kenney_green():
    recs = load_real_character_svgs(("data/kenney_green/original",))
    assert len(recs) >= 5
    assert all(r["styled"] and r["label"].startswith("character green") for r in recs)


def test_cached_siglip_and_train_v3_smoke(tmp_path):
    calls = []

    def fake_backend(text):
        calls.append(text)
        rng = np.random.default_rng(sum(ord(c) for c in text))
        return rng.normal(size=16).astype(np.float32)

    enc = CachedSiglipTextEncoder(backend=fake_backend)
    v1 = enc("Jumping Hero")
    v2 = enc("jumping hero")
    assert np.allclose(v1, v2) and abs(np.linalg.norm(v1) - 1.0) < 1e-5
    assert len(calls) == 1

    # Use a compact filled square so smoke runs fast on CPU while exercising fill_weight & canvas_feedback.
    sample = [{"id": f"sq_{i}", "label": "red square", "source": "openpeeps",
               "styled": _normalize_styled([(_square_pts(), TECH_BOLD, SHAPE_FILL_STROKE, 5)])}
              for i in range(4)]
    out_dir = tmp_path / "v3_smoke"
    ckpt = train_v3(
        out_dir=str(out_dir),
        char_dirs=(),
        extra_records=sample,
        steps=4,
        batch_size=2,
        n_layer=1,
        n_head=2,
        n_embd=32,
        max_seq=256,
        canvas_feedback=True,
        canvas_prob=1.0,
        fill_weight=0.08,
        text_encoder=enc,
        print_every=2,
    )
    loaded, meta = P.load_checkpoint(ckpt)
    assert loaded.cfg.canvas_feedback is True
    assert loaded.cfg.context_slots == 1 and loaded.cfg.context_width == 16
    assert meta["data_config"]["vectors"] == "siglip"
