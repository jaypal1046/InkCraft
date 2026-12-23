"""2D stroke rasterization, StrokeCNN visual encoder, and differentiable 2D/CNN losses for InkCraft."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import strokes as S


def rasterize_points_np(points, size: int = 64, pad: float = 0.08, channels: int = 3) -> np.ndarray:
    """Render (N, 3) stroke points into a (C, size, size) float32 image in [0, 1].

    Channel 0: crisp antialiased ink strokes.
    Channel 1: soft Gaussian halo for smooth spatial proximity.
    Channel 2: stroke start & progression map (early strokes -> late strokes).
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    stks = S.to_strokes(pts)
    if not stks:
        return np.zeros((channels, size, size), dtype=np.float32)

    all_xy = np.concatenate(stks, axis=0)
    lo = all_xy.min(0)
    span = float(np.ptp(all_xy, 0).max())
    if span < 1e-6:
        return np.zeros((channels, size, size), dtype=np.float32)

    scale = (size * (1.0 - 2.0 * pad)) / span
    extent = np.ptp(all_xy, 0) * scale
    offset = (size - extent) * 0.5 - lo * scale

    gy, gx = np.mgrid[0:size, 0:size].astype(np.float32)
    ink = np.zeros((size, size), dtype=np.float32)
    glow = np.zeros((size, size), dtype=np.float32)
    prog = np.zeros((size, size), dtype=np.float32)

    sigma_ink = max(0.75, size / 64.0)
    sigma_glow = max(2.2, size / 20.0)
    inv_ink2 = 1.0 / (2.0 * sigma_ink * sigma_ink)
    inv_glow2 = 1.0 / (2.0 * sigma_glow * sigma_glow)

    n_stks = max(len(stks), 1)
    for si, s in enumerate(stks):
        q = s.astype(np.float32) * scale + offset
        if len(q) == 1:
            q = np.vstack([q, q + 1e-3])
        a = q[:-1]
        b = q[1:]
        ab = b - a
        ab2 = np.sum(ab * ab, axis=1).clip(min=1e-6)
        # Vectorized distance from every grid pixel to all segments in stroke
        px = gx[:, :, None] - a[None, None, :, 0]
        py = gy[:, :, None] - a[None, None, :, 1]
        t = np.clip((px * ab[None, None, :, 0] + py * ab[None, None, :, 1]) / ab2[None, None, :], 0.0, 1.0)
        dx = px - t * ab[None, None, :, 0]
        dy = py - t * ab[None, None, :, 1]
        d2 = np.min(dx * dx + dy * dy, axis=2)

        s_ink = np.exp(-d2 * inv_ink2)
        s_glow = np.exp(-d2 * inv_glow2)
        ink = np.maximum(ink, s_ink)
        glow = np.maximum(glow, s_glow)

        weight = 0.25 + 0.75 * ((si + 1) / n_stks)
        prog = np.maximum(prog, s_ink * weight)
        # Emphasize stroke start point
        d2_start = (gx - q[0, 0]) ** 2 + (gy - q[0, 1]) ** 2
        prog = np.maximum(prog, np.exp(-d2_start / (2.0 * (1.2 * sigma_ink) ** 2)))

    if channels == 1:
        return ink[None].astype(np.float32)
    return np.stack([ink, glow, prog], axis=0)[:channels].astype(np.float32)


def raster_iou(points_a, points_b, size: int = 48) -> float:
    """Compute soft 2D silhouette overlap (Dice / IoU-like score in [0, 1]) between two drawings."""
    a = rasterize_points_np(points_a, size=size, channels=2)[1]
    b = rasterize_points_np(points_b, size=size, channels=2)[1]
    denom = float(a.sum() + b.sum())
    if denom < 1e-6:
        return 0.0
    inter = float(np.minimum(a, b).sum())
    return float(np.clip(2.0 * inter / denom, 0.0, 1.0))


class StrokeCNN(nn.Module):
    """2D Convolutional encoder: Input -> Conv+Norm+Pool feature maps -> 2D spatial tokens."""

    def __init__(self, in_channels: int = 3, out_dim: int = 128, grid: int = 4):
        super().__init__()
        self.grid = int(grid)
        self.out_dim = int(out_dim)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.MaxPool2d(2),
        )
        ng = next(g for g in (8, 4, 2, 1) if out_dim % g == 0)
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, out_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(ng, out_dim),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((self.grid, self.grid)),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, self.grid * self.grid, out_dim) * 0.02)

    def forward_maps(self, img: torch.Tensor):
        f1 = self.conv1(img)
        f2 = self.conv2(f1)
        f3 = self.conv3(f2)
        f4 = self.conv4(f3)
        return [f1, f2, f3, f4]

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Return (B, grid*grid, out_dim) normalized spatial feature tokens."""
        f4 = self.forward_maps(img)[-1]
        tokens = f4.flatten(2).transpose(1, 2) + self.pos_emb
        return F.rms_norm(tokens, (tokens.size(-1),))


class SpatialAuxHead(nn.Module):
    """Training-only auxiliary head predicting the 16x16 2D ink occupancy map from Transformer hidden states."""

    def __init__(self, n_embd: int, grid_size: int = 16):
        super().__init__()
        self.grid_size = int(grid_size)
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd, bias=False),
            nn.SiLU(),
            nn.Linear(n_embd, self.grid_size * self.grid_size),
        )

    def forward(self, hidden: torch.Tensor, valid_mask: torch.Tensor, gt_canvas: torch.Tensor) -> torch.Tensor:
        w = valid_mask.float().unsqueeze(-1)
        pooled = (hidden * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        pred_logits = self.net(pooled).view(-1, 1, self.grid_size, self.grid_size)
        target = F.adaptive_avg_pool2d(gt_canvas, (self.grid_size, self.grid_size)).clamp(0.0, 1.0)
        target = (target > 0.12).float()
        return F.binary_cross_entropy_with_logits(pred_logits, target)


def _gaussian_kernel(size: int = 5, sigma: float = 1.2) -> torch.Tensor:
    ax = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    xx, yy = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    return (k / k.sum()).view(1, 1, size, size)


def _oriented_kernels() -> torch.Tensor:
    """Fixed 2D edge/curve filter bank (Sobel X/Y, diagonals, Laplacian) for zero-collapse CNN perceptual loss."""
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
    ky = kx.t()
    kd1 = torch.tensor([[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]]) / 4.0
    kd2 = torch.tensor([[2.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, -2.0]]) / 4.0
    klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
    kavg = torch.ones(3, 3) / 9.0
    return torch.stack([kavg, kx, ky, kd1, kd2, klap], dim=0).unsqueeze(1)


class SoftVisualLoss(nn.Module):
    """Differentiable 2D trajectory + soft-rasterized CNN/multi-scale visual loss computed directly from token logits."""

    def __init__(self, canvas_size: int = 48):
        super().__init__()
        self.canvas_size = int(canvas_size)
        self.register_buffer("gauss", _gaussian_kernel(5, 1.25))
        self.register_buffer("filters", _oriented_kernels())

    def splat_trajectory(self, xy: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Differentiably splat (B, T, 2) coordinates in [-1, 1] onto (B, 1, H, W) via bilinear weights + Gaussian blur."""
        B, T, _ = xy.shape
        H = W = self.canvas_size
        px = ((xy[..., 0] + 1.0) * 0.5 * (W - 1)).clamp(0.0, W - 1.001)
        py = ((xy[..., 1] + 1.0) * 0.5 * (H - 1)).clamp(0.0, H - 1.001)

        x0 = px.floor().long()
        y0 = py.floor().long()
        x1 = (x0 + 1).clamp(max=W - 1)
        y1 = (y0 + 1).clamp(max=H - 1)
        fx = px - x0.float()
        fy = py - y0.float()

        w00 = weights * (1.0 - fx) * (1.0 - fy)
        w10 = weights * fx * (1.0 - fy)
        w01 = weights * (1.0 - fx) * fy
        w11 = weights * fx * fy

        flat = xy.new_zeros(B, H * W)
        flat.scatter_add_(1, y0 * W + x0, w00)
        flat.scatter_add_(1, y0 * W + x1, w10)
        flat.scatter_add_(1, y1 * W + x0, w01)
        flat.scatter_add_(1, y1 * W + x1, w11)
        canvas = torch.tanh(flat.view(B, 1, H, W))
        return F.conv2d(canvas, self.gauss.to(canvas.dtype), padding=2)

    def cnn_features(self, canvas: torch.Tensor):
        f = self.filters.to(canvas.dtype)
        m1 = F.conv2d(canvas, f, padding=1)
        p1 = F.avg_pool2d(m1, 2)
        m2 = F.conv2d(p1[:, :1], f, padding=1)
        p2 = F.avg_pool2d(m2, 2)
        return canvas, m1, p1, m2, p2

    def forward(
        self,
        logits: torch.Tensor,
        x_tokens: torch.Tensor,
        targets: torch.Tensor,
        pen_deltas: torch.Tensor,
        down_id: int = 8,
        up_id: int = 9,
        geo_weight: float = 0.08,
        raster_weight: float = 0.25,
    ):
        """Compute differentiable 2D step/drift loss + soft-rasterized CNN feature loss + return gt_canvas."""
        valid = targets >= 0
        if not valid.any():
            z = logits.sum() * 0.0
            return z, z.new_zeros(logits.size(0), 1, self.canvas_size, self.canvas_size)

        safe_y = targets.clamp(min=0)
        deltas_f = pen_deltas.float()
        probs = F.softmax(logits.float(), dim=-1)
        pred_d = torch.matmul(probs, deltas_f)
        gt_d = deltas_f[safe_y]

        # 1. Per-step 2D displacement loss (direction + magnitude aware)
        step_loss = F.smooth_l1_loss(pred_d[valid], gt_d[valid], beta=0.5)

        # 2. Local multi-step cumulative trajectory drift loss (horizons 8 and 16)
        B, T, _ = pred_d.shape
        v_mask = valid.unsqueeze(-1).float()
        pred_dm = pred_d * v_mask
        gt_dm = gt_d * v_mask
        drift_loss = step_loss * 0.0
        for win in (8, 16):
            pad_t = (win - (T % win)) % win
            p_pad = F.pad(pred_dm, (0, 0, 0, pad_t)).view(B, -1, win, 2)
            g_pad = F.pad(gt_dm, (0, 0, 0, pad_t)).view(B, -1, win, 2)
            m_pad = F.pad(v_mask, (0, 0, 0, pad_t)).view(B, -1, win, 1)
            p_cum = p_pad.cumsum(dim=2) * m_pad
            g_cum = g_pad.cumsum(dim=2) * m_pad
            n_v = m_pad.sum().clamp_min(1.0)
            drift_loss = drift_loss + F.smooth_l1_loss(p_cum, g_cum, beta=1.0, reduction="sum") / (2.0 * n_v)

        # 3. Track exact pen-down mask from input sequence so only drawing ink is rasterized
        is_down = (x_tokens == down_id).int() - (x_tokens == up_id).int()
        pen_down = (is_down.cumsum(dim=1) > 0) & valid

        # Anchor each 12-step window at true gt_xy start so 2D raster loss stays stable & local
        gt_xy = gt_dm.cumsum(dim=1)
        win = 12
        pad_t = (win - (T % win)) % win
        p_w = F.pad(pred_dm, (0, 0, 0, pad_t)).view(B, -1, win, 2)
        g_w = F.pad(gt_dm, (0, 0, 0, pad_t)).view(B, -1, win, 2)
        gt_starts = F.pad(gt_xy, (0, 0, 1, pad_t))[:, :-1].view(B, -1, win, 2)[:, :, :1, :]
        pred_xy = (gt_starts + p_w.cumsum(dim=2)).view(B, -1, 2)[:, :T, :]
        gt_xy_anc = (gt_starts + g_w.cumsum(dim=2)).view(B, -1, 2)[:, :T, :]

        # Normalize to [-0.85, 0.85] per drawing using ground-truth bounding box
        with torch.no_grad():
            inf_mask = (~valid).unsqueeze(-1)
            g_min = gt_xy.masked_fill(inf_mask, 1e6).amin(dim=1, keepdim=True)
            g_max = gt_xy.masked_fill(inf_mask, -1e6).amax(dim=1, keepdim=True)
            empty = (valid.sum(dim=1, keepdim=True) == 0).unsqueeze(-1)
            g_min = torch.where(empty, torch.zeros_like(g_min), g_min)
            g_max = torch.where(empty, torch.ones_like(g_max), g_max)
            center = 0.5 * (g_min + g_max)
            scale = (g_max - g_min).amax(dim=-1, keepdim=True).clamp_min(8.0) * 0.59

        pred_norm = ((pred_xy - center) / scale).clamp(-0.98, 0.98)
        gt_norm = ((gt_xy_anc - center) / scale).clamp(-0.98, 0.98)
        ink_w = pen_down.float()

        pred_canvas = self.splat_trajectory(pred_norm, ink_w)
        with torch.no_grad():
            gt_canvas = self.splat_trajectory(gt_norm, ink_w)

        p_feats = self.cnn_features(pred_canvas)
        with torch.no_grad():
            g_feats = self.cnn_features(gt_canvas)

        feat_loss = sum(F.l1_loss(pf, gf) for pf, gf in zip(p_feats, g_feats)) / len(p_feats)
        # Differentiable soft Dice loss on the blurred canvas
        inter = (pred_canvas * gt_canvas).sum(dim=(1, 2, 3))
        union = (pred_canvas + gt_canvas).sum(dim=(1, 2, 3)).clamp_min(1e-4)
        dice_loss = (1.0 - (2.0 * inter / union)).mean()

        total_visual = geo_weight * (step_loss + 0.5 * drift_loss) + raster_weight * (feat_loss + 0.5 * dice_loss)
        return total_visual, gt_canvas.detach()


def score_rollout_visual(
    gen_points: np.ndarray,
    gt_points: np.ndarray,
    gen_tokens: np.ndarray,
    done: bool,
    ref_ink: float,
    ref_strokes: float,
) -> tuple:
    """Score a generated rollout in [0, 1] using 2D silhouette overlap, completion, and stroke sanity."""
    stks = S.to_strokes(gen_points) if len(gen_points) else []
    ink = S.ink_length(stks) if stks else 0.0
    all_xy = np.concatenate(stks, axis=0) if stks else np.zeros((0, 2), dtype=np.float32)
    span = np.ptp(all_xy, axis=0) if len(all_xy) else np.zeros(2)
    out_of_bounds = bool(stks and (all_xy.min() < -0.25 or all_xy.max() > 1.25 or float(span.max()) > 1.35))

    stutter, run = False, 1
    for j in range(1, len(gen_tokens)):
        run = run + 1 if gen_tokens[j] == gen_tokens[j - 1] else 1
        if run > 8:
            stutter = True
            break

    reason = None
    if not done:
        reason = "incomplete"
    elif not stks or span[0] < 0.08 or span[1] < 0.08:
        reason = "collapsed"
    elif out_of_bounds:
        reason = "out_of_bounds"
    elif ink < 0.45 * ref_ink:
        reason = "too_sparse"
    elif ink > 2.0 * ref_ink or (ref_strokes > 0 and len(stks) > 2.2 * ref_strokes):
        reason = "over_drawn"
    elif stutter:
        reason = "stutter"

    iou = raster_iou(gen_points, gt_points, size=48) if stks else 0.0
    ink_err = abs(math.log(max(ink, 1e-4) / max(ref_ink, 1e-4)))
    ink_score = math.exp(-ink_err)
    score = (
        0.25 * float(done)
        + 0.15 * float(bool(stks) and span[0] >= 0.08 and span[1] >= 0.08)
        + 0.45 * iou
        + 0.15 * ink_score
    )
    if out_of_bounds:
        score *= 0.4
    if stutter:
        score *= 0.5
    return float(np.clip(score, 0.0, 1.0)), reason


class VisualAdvantageTracker:
    """Centered advantage-based rollout scorer (only penalizes below-baseline mistakes after warmup)."""

    def __init__(self, momentum: float = 0.9):
        self.baseline = 0.45
        self.momentum = momentum

    def loss(
        self,
        model,
        seqs: list,
        ctxs: list,
        srcs: list,
        scores: list,
        reasons: list,
        pad_id: int,
        ref_imgs: list = None,
        weight: float = 0.02,
    ):
        if not seqs:
            return None
        mean_s = float(np.mean(scores))
        advs = [float(np.clip(s - self.baseline, -0.5, 0.5)) for s in scores]
        self.baseline = self.momentum * self.baseline + (1.0 - self.momentum) * mean_s

        # Only backpropagate through rollouts with meaningful negative advantage (mistakes)
        bad_idx = [i for i, (a, r) in enumerate(zip(advs, reasons)) if a < -0.05 or r is not None]
        if not bad_idx:
            return None

        sel_seqs = [seqs[i] for i in bad_idx]
        sel_ctxs = [ctxs[i] for i in bad_idx]
        sel_srcs = [srcs[i] for i in bad_idx]
        sel_advs = [min(advs[i], -0.05) if reasons[i] is not None else advs[i] for i in bad_idx]

        dev = next(model.parameters()).device
        max_len = min(max(len(s) for s in sel_seqs), model.cfg.block_size + 1)
        x_b = torch.full((len(sel_seqs), max_len - 1), pad_id, dtype=torch.long, device=dev)
        y_b = torch.full((len(sel_seqs), max_len - 1), -1, dtype=torch.long, device=dev)
        for b, s in enumerate(sel_seqs):
            L = min(len(s) - 1, max_len - 1)
            x_b[b, :L] = s[:L]
            y_b[b, :L] = s[1 : L + 1]
        ctx_b = torch.stack(sel_ctxs).to(dev)
        src_b = torch.tensor(sel_srcs, dtype=torch.long, device=dev)
        ref_b = torch.stack([ref_imgs[i] for i in bad_idx]).to(dev) if ref_imgs is not None else None

        kwargs = {"source": src_b}
        if ref_b is not None:
            kwargs["ref_image"] = ref_b
        logits, _ = model(x_b, ctx_b, **kwargs)
        log_probs = F.log_softmax(logits, dim=-1)
        mask = y_b >= 0
        tok_lp = log_probs.gather(-1, y_b.clamp(min=0).unsqueeze(-1)).squeeze(-1)

        # Target mistakes gently: focus on tail of incomplete sequences or high-confidence bad tokens
        seq_lp = (tok_lp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        adv_t = torch.tensor(sel_advs, dtype=seq_lp.dtype, device=dev)
        # Positive loss when seq_lp is high and adv_t is negative -> push down bad rollout likelihood safely
        pen = (-adv_t * torch.clamp(seq_lp + 4.0, min=0.0)).mean()
        return weight * pen
