"""2D stroke rasterization, StrokeCNN visual encoder, and differentiable 2D/CNN losses for InkCraft."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import strokes as S

# Matches tools/comic_v2.py PALETTE, TECH_*, and SHAPE_* token ordering.
PALETTE_RGB = (
    (17, 17, 17),      # 0: black
    (255, 255, 255),   # 1: white
    (119, 119, 119),   # 2: gray
    (208, 208, 208),   # 3: light_gray
    (245, 203, 167),   # 4: skin
    (231, 76, 60),     # 5: red
    (52, 152, 219),    # 6: blue
    (241, 196, 15),    # 7: yellow
    (46, 204, 113),    # 8: green
    (142, 68, 173),    # 9: purple
    (141, 85, 36),     # 10: brown
    (230, 126, 34),    # 11: orange
)
TECH_WIDTHS = (0.6, 1.0, 1.5, 0.5)   # THIN, MED, BOLD, HATCH
SHAPE_FILL_FLAG = (0.0, 1.0, 1.0)    # STROKE, FILL, FILL_STROKE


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
    need_glow = channels >= 2
    need_prog = channels >= 3
    prog = np.zeros((size, size), dtype=np.float32) if need_prog else None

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
        ink = np.maximum(ink, s_ink)
        if need_glow:
            glow = np.maximum(glow, np.exp(-d2 * inv_glow2))
        if need_prog:
            weight = 0.25 + 0.75 * ((si + 1) / n_stks)
            prog = np.maximum(prog, s_ink * weight)
            # Emphasize stroke start point
            d2_start = (gx - q[0, 0]) ** 2 + (gy - q[0, 1]) ** 2
            prog = np.maximum(prog, np.exp(-d2_start / (2.0 * (1.2 * sigma_ink) ** 2)))

    if channels == 1:
        return ink[None].astype(np.float32)
    if channels == 2:
        return np.stack([ink, glow], axis=0).astype(np.float32)
    return np.stack([ink, glow, prog], axis=0)[:channels].astype(np.float32)


def rasterize_styled_rgb(styled_strokes, size: int = 224, pad: float = 0.08) -> np.ndarray:
    """Render V2 styled strokes [(pts, tech, shape, color), ...] to an (H, W, 3) uint8 RGB image on white."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (size, size), (255, 255, 255))
    valid = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p, *_ in styled_strokes if len(p)]
    if not valid:
        return np.asarray(img, dtype=np.uint8)

    all_xy = np.concatenate(valid, axis=0)
    lo = all_xy.min(0)
    span = float(np.ptp(all_xy, 0).max())
    if span < 1e-6:
        return np.asarray(img, dtype=np.uint8)

    scale = (size * (1.0 - 2.0 * pad)) / span
    extent = np.ptp(all_xy, 0) * scale
    offset = (size - extent) * 0.5 - lo * scale

    draw = ImageDraw.Draw(img)
    base_w = max(1.0, size / 96.0)
    widths = [max(1, round(base_w * w)) for w in (0.65, 1.15, 2.0, 0.55)]
    for pts, tech, shape, color in styled_strokes:
        if len(pts) == 0:
            continue
        q = np.asarray(pts, dtype=np.float32).reshape(-1, 2) * scale + offset
        coords = [(float(x), float(y)) for x, y in q]
        col = PALETTE_RGB[int(color) % len(PALETTE_RGB)]
        sw = widths[int(tech) % len(widths)]
        sh = int(shape)
        if sh != 0 and len(coords) >= 3:
            outline = PALETTE_RGB[0] if sh == 2 else None
            draw.polygon(coords, fill=col, outline=outline, width=sw if outline else 0)
        elif sh != 1 and len(coords) >= 2:
            if int(tech) == 3:
                for i in range(0, len(coords) - 1, 2):
                    draw.line(coords[i : i + 2], fill=col, width=sw)
            else:
                draw.line(coords, fill=col, width=sw, joint="curve")
    return np.asarray(img, dtype=np.uint8)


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
    """Differentiable 2D segment-splatted visual loss (local + global layout + optional V2 color/fill/width)."""

    def __init__(self, canvas_size: int = 48):
        super().__init__()
        self.canvas_size = int(canvas_size)
        self.register_buffer("gauss", _gaussian_kernel(5, 1.25))
        self.register_buffer("filters", _oriented_kernels())
        self.register_buffer("palette_rgb", torch.tensor(PALETTE_RGB, dtype=torch.float32) / 255.0)
        self.register_buffer("tech_widths", torch.tensor(TECH_WIDTHS, dtype=torch.float32))
        self.register_buffer("shape_fill", torch.tensor(SHAPE_FILL_FLAG, dtype=torch.float32))

    def splat_segments(self, xy: torch.Tensor, weights: torch.Tensor, n_sub: int = 3, size: int = None) -> torch.Tensor:
        """Differentiably splat line segments (xy: B,T,2 in [-1,1]; weights: B,T or B,T,C) onto (B,C,H,W)."""
        single_ch = weights.ndim == 2
        w = weights.unsqueeze(-1) if single_ch else weights
        B, T, C = w.shape
        H = W = int(self.canvas_size if size is None else size)

        if T >= 2 and n_sub > 1:
            u = torch.linspace(1.0 / n_sub, 1.0, n_sub, device=xy.device, dtype=xy.dtype)
            p0 = xy[:, :-1].unsqueeze(2)
            p1 = xy[:, 1:].unsqueeze(2)
            seg_xy = (p0 + (p1 - p0) * u.view(1, 1, n_sub, 1)).reshape(B, (T - 1) * n_sub, 2)
            seg_w = (w[:, 1:].unsqueeze(2) / n_sub).expand(-1, -1, n_sub, -1).reshape(B, (T - 1) * n_sub, C)
            pts = torch.cat([xy[:, :1], seg_xy], dim=1)
            pts_w = torch.cat([w[:, :1], seg_w], dim=1)
        else:
            pts, pts_w = xy, w

        px = ((pts[..., 0] + 1.0) * 0.5 * (W - 1)).clamp(0.0, W - 1.001)
        py = ((pts[..., 1] + 1.0) * 0.5 * (H - 1)).clamp(0.0, H - 1.001)

        x0 = px.floor().long()
        y0 = py.floor().long()
        x1 = (x0 + 1).clamp(max=W - 1)
        y1 = (y0 + 1).clamp(max=H - 1)
        fx = (px - x0.float()).unsqueeze(-1)
        fy = (py - y0.float()).unsqueeze(-1)

        w00 = pts_w * (1.0 - fx) * (1.0 - fy)
        w10 = pts_w * fx * (1.0 - fy)
        w01 = pts_w * (1.0 - fx) * fy
        w11 = pts_w * fx * fy

        flat = xy.new_zeros(B, C, H * W)
        flat.scatter_add_(2, (y0 * W + x0).unsqueeze(1).expand(-1, C, -1), w00.transpose(1, 2))
        flat.scatter_add_(2, (y0 * W + x1).unsqueeze(1).expand(-1, C, -1), w10.transpose(1, 2))
        flat.scatter_add_(2, (y1 * W + x0).unsqueeze(1).expand(-1, C, -1), w01.transpose(1, 2))
        flat.scatter_add_(2, (y1 * W + x1).unsqueeze(1).expand(-1, C, -1), w11.transpose(1, 2))
        canvas = torch.tanh(flat.view(B, C, H, W))
        kernel = self.gauss.to(canvas.dtype).expand(C, 1, -1, -1)
        return F.conv2d(canvas, kernel, padding=2, groups=C)

    def splat_trajectory(self, xy: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Backwards-compatible 1-channel differentiable segment splat onto (B, 1, H, W)."""
        return self.splat_segments(xy, weights, n_sub=3, size=self.canvas_size)

    def splat_filled_regions(
        self,
        xy: torch.Tensor,
        x_tokens: torch.Tensor,
        pen_down: torch.Tensor,
        fill_weights: torch.Tensor,
        down_id: int = 8,
        n_fan: int = 3,
        size: int = None,
    ) -> torch.Tensor:
        """Differentiably approximate filled stroke interiors via radial fan splats toward each stroke centroid."""
        B, T, _ = xy.shape
        H = W = int(self.canvas_size if size is None else size)
        active = pen_down.float() * fill_weights.clamp(0.0, 1.0)
        if not (active > 0).any():
            return xy.new_zeros(B, 1, H, W)

        # Group points by stroke index (incremented at each DOWN token).
        stroke_id = (x_tokens == down_id).long().cumsum(dim=1).clamp(min=0)
        max_s = int(stroke_id.max().item()) + 1
        a_mask = (active > 0).float().unsqueeze(-1)
        sum_xy = xy.new_zeros(B, max_s, 2)
        cnt = xy.new_zeros(B, max_s, 1)
        sid_2 = stroke_id.unsqueeze(-1).expand(-1, -1, 2)
        sid_1 = stroke_id.unsqueeze(-1)
        sum_xy.scatter_add_(1, sid_2, xy * a_mask)
        cnt.scatter_add_(1, sid_1, a_mask)
        centroids = (sum_xy / cnt.clamp_min(1.0)).gather(1, sid_2)

        # Radial fan samples between each boundary vertex and its stroke centroid.
        t_vals = torch.linspace(0.25, 0.80, n_fan, device=xy.device, dtype=xy.dtype).view(1, 1, n_fan, 1)
        fan_xy = (xy.unsqueeze(2) + (centroids - xy).unsqueeze(2) * t_vals).reshape(B, T * n_fan, 2)
        fan_w = active.unsqueeze(-1).expand(-1, -1, n_fan).reshape(B, T * n_fan)

        # Splat directly as interior occupancy points (no extra segment bridging across gaps).
        px = ((fan_xy[..., 0] + 1.0) * 0.5 * (W - 1)).clamp(0.0, W - 1.001)
        py = ((fan_xy[..., 1] + 1.0) * 0.5 * (H - 1)).clamp(0.0, H - 1.001)
        x0, y0 = px.floor().long(), py.floor().long()
        x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
        fx, fy = px - x0.float(), py - y0.float()

        flat = xy.new_zeros(B, H * W)
        flat.scatter_add_(1, y0 * W + x0, fan_w * (1.0 - fx) * (1.0 - fy))
        flat.scatter_add_(1, y0 * W + x1, fan_w * fx * (1.0 - fy))
        flat.scatter_add_(1, y1 * W + x0, fan_w * (1.0 - fx) * fy)
        flat.scatter_add_(1, y1 * W + x1, fan_w * fx * fy)
        canvas = torch.tanh(flat.view(B, 1, H, W))
        return F.conv2d(canvas, self.gauss.to(canvas.dtype), padding=2)

    def _style_loss_and_weights(self, logits_f: torch.Tensor, x_tokens: torch.Tensor, safe_y: torch.Tensor,
                                valid: torch.Tensor, style_base: int):
        """Return (direct_style_loss, gt_5ch_weights, pred_5ch_weights) for V2 tech/shape/color tokens."""
        B, T = x_tokens.shape
        dev = x_tokens.device
        pos = torch.arange(T, device=dev).expand(B, T)
        sb = int(style_base)

        def active_attr(tokens, lo, hi, table, default_idx):
            mask = (tokens >= lo) & (tokens < hi)
            last = torch.where(mask, pos, -1).cummax(dim=1).values
            idx = torch.where(last >= 0, tokens.gather(1, last.clamp(min=0)) - lo, default_idx)
            return table[idx]

        rgb_tbl = self.palette_rgb.to(logits_f.dtype)
        wid_tbl = self.tech_widths.to(logits_f.dtype)
        fill_tbl = self.shape_fill.to(logits_f.dtype)

        gt_wid = active_attr(x_tokens, sb, sb + 4, wid_tbl, 1)
        gt_fill = active_attr(x_tokens, sb + 4, sb + 7, fill_tbl, 0)
        gt_rgb = active_attr(x_tokens, sb + 7, sb + 19, rgb_tbl, 0)

        def expected_and_direct(lo, hi, table, default_val, beta=0.1):
            sub_probs = F.softmax(logits_f[..., lo:hi], dim=-1)
            pred_val = torch.matmul(sub_probs, table)
            t_mask = valid & (safe_y >= lo) & (safe_y < hi)
            loss = logits_f.sum() * 0.0
            if t_mask.any():
                gt_t = table[(safe_y[t_mask] - lo).clamp(0, hi - lo - 1)]
                loss = F.smooth_l1_loss(pred_val[t_mask], gt_t, beta=beta)
            last = torch.where(t_mask, pos, -1).cummax(dim=1).values
            has = last >= 0
            idx = last.clamp(min=0)
            if pred_val.ndim == 3:
                gathered = pred_val.gather(1, idx.unsqueeze(-1).expand(-1, -1, pred_val.size(-1)))
                prop = torch.where(has.unsqueeze(-1), gathered, default_val.view(1, 1, -1))
            else:
                gathered = pred_val.gather(1, idx)
                prop = torch.where(has, gathered, default_val)
            return loss, prop

        l_wid, p_wid = expected_and_direct(sb, sb + 4, wid_tbl, wid_tbl[1], beta=0.2)
        l_fill, p_fill = expected_and_direct(sb + 4, sb + 7, fill_tbl, fill_tbl[0], beta=0.15)
        l_rgb, p_rgb = expected_and_direct(sb + 7, sb + 19, rgb_tbl, rgb_tbl[0], beta=0.1)

        gt_5 = torch.cat([gt_wid.unsqueeze(-1), gt_rgb * gt_wid.unsqueeze(-1), (gt_fill * gt_wid).unsqueeze(-1)], dim=-1)
        pred_5 = torch.cat([p_wid.unsqueeze(-1), p_rgb * p_wid.unsqueeze(-1), (p_fill * p_wid).unsqueeze(-1)], dim=-1)
        return (l_wid + l_fill + l_rgb) / 3.0, gt_5, pred_5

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
        global_weight: float = 0.10,
        style_base: int = None,
        style_weight: float = 0.10,
        fill_weight: float = 0.08,
    ):
        """Compute local + global differentiable 2D segment/CNN loss (+ optional V2 style/color/fill) & gt_canvas."""
        valid = targets >= 0
        if not valid.any():
            z = logits.sum() * 0.0
            return z, z.new_zeros(logits.size(0), 1, self.canvas_size, self.canvas_size)

        safe_y = targets.clamp(min=0)
        logits_f = logits.float()
        deltas_f = pen_deltas.float()
        probs = F.softmax(logits_f, dim=-1)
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

        # Anchor each 12-step window at true gt_xy start so local 2D raster loss stays stable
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

        pred_canvas = self.splat_segments(pred_norm, ink_w, n_sub=3, size=self.canvas_size)
        with torch.no_grad():
            gt_canvas = self.splat_segments(gt_norm, ink_w, n_sub=3, size=self.canvas_size)

        p_feats = self.cnn_features(pred_canvas)
        with torch.no_grad():
            g_feats = self.cnn_features(gt_canvas)

        feat_loss = sum(F.l1_loss(pf, gf) for pf, gf in zip(p_feats, g_feats)) / len(p_feats)
        inter = (pred_canvas * gt_canvas).sum(dim=(1, 2, 3))
        union = (pred_canvas + gt_canvas).sum(dim=(1, 2, 3)).clamp_min(1e-4)
        dice_loss = (1.0 - (2.0 * inter / union)).mean()

        total_visual = geo_weight * (step_loss + 0.5 * drift_loss) + raster_weight * (feat_loss + 0.5 * dice_loss)

        # 4. Global unanchored low-res layout loss (catches full-drawing drift/misplaced limbs)
        if global_weight > 0:
            low_res = max(8, self.canvas_size // 2)
            pred_xy_global = pred_dm.cumsum(dim=1)
            p_glob_norm = ((pred_xy_global - center) / scale).clamp(-0.98, 0.98)
            g_glob_norm = ((gt_xy - center) / scale).clamp(-0.98, 0.98)
            p_glob = self.splat_segments(p_glob_norm, ink_w, n_sub=2, size=low_res)
            with torch.no_grad():
                g_glob = self.splat_segments(g_glob_norm, ink_w, n_sub=2, size=low_res)
            g_inter = (p_glob * g_glob).sum(dim=(1, 2, 3))
            g_union = (p_glob + g_glob).sum(dim=(1, 2, 3)).clamp_min(1e-4)
            glob_loss = F.l1_loss(p_glob, g_glob) + 0.5 * (1.0 - (2.0 * g_inter / g_union)).mean()
            total_visual = total_visual + global_weight * glob_loss

        # 5. Optional V2 style/color/fill/thickness visual loss + interior filled-polygon loss
        if style_base is not None and style_weight > 0 and logits_f.size(-1) >= int(style_base) + 19:
            direct_style, gt_5, pred_5 = self._style_loss_and_weights(logits_f, x_tokens, safe_y, valid, style_base)
            mask_u = ink_w.unsqueeze(-1)
            p_style = self.splat_segments(pred_norm, pred_5 * mask_u, n_sub=2, size=self.canvas_size)
            with torch.no_grad():
                g_style = self.splat_segments(gt_norm, gt_5 * mask_u, n_sub=2, size=self.canvas_size)
            total_visual = total_visual + style_weight * (direct_style + F.l1_loss(p_style, g_style))
            if fill_weight > 0:
                gt_fill_w = (gt_5[..., 4] / gt_5[..., 0].clamp_min(1e-4)).clamp(0.0, 1.0)
                pred_fill_w = (pred_5[..., 4] / pred_5[..., 0].clamp_min(1e-4)).clamp(0.0, 1.0)
                if (gt_fill_w * ink_w > 0).any():
                    p_fill = self.splat_filled_regions(pred_norm, x_tokens, pen_down, pred_fill_w, down_id=down_id)
                    with torch.no_grad():
                        g_fill = self.splat_filled_regions(gt_norm, x_tokens, pen_down, gt_fill_w, down_id=down_id)
                    f_inter = (p_fill * g_fill).sum(dim=(1, 2, 3))
                    f_union = (p_fill + g_fill).sum(dim=(1, 2, 3)).clamp_min(1e-4)
                    fill_loss = F.l1_loss(p_fill, g_fill) + 0.5 * (1.0 - (2.0 * f_inter / f_union)).mean()
                    total_visual = total_visual + fill_weight * fill_loss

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
    """Centered advantage-based rollout shaper (rewards strong rollouts and penalizes mistakes safely)."""

    def __init__(self, momentum: float = 0.9, pos_margin: float = 0.05, neg_margin: float = 0.05):
        self.baseline = 0.45
        self.momentum = momentum
        self.pos_margin = float(pos_margin)
        self.neg_margin = float(neg_margin)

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

        sel_idx, sel_advs = [], []
        for i, (a, r) in enumerate(zip(advs, reasons)):
            if a < -self.neg_margin or r is not None:
                sel_idx.append(i)
                sel_advs.append(min(a, -self.neg_margin) if r is not None else a)
            elif a > self.pos_margin and r is None:
                sel_idx.append(i)
                sel_advs.append(a)
        if not sel_idx:
            return None

        sel_seqs = [seqs[i] for i in sel_idx]
        sel_ctxs = [ctxs[i] for i in sel_idx]
        sel_srcs = [srcs[i] for i in sel_idx]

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
        ref_b = torch.stack([ref_imgs[i] for i in sel_idx]).to(dev) if ref_imgs is not None else None

        kwargs = {"source": src_b}
        if ref_b is not None:
            kwargs["ref_image"] = ref_b
        logits, _ = model(x_b, ctx_b, **kwargs)
        log_probs = F.log_softmax(logits, dim=-1)
        mask = y_b >= 0
        denom = mask.sum(dim=1).clamp_min(1)
        tok_lp = log_probs.gather(-1, y_b.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        seq_lp = (tok_lp * mask).sum(dim=1) / denom

        # Bounded asymmetric shaping:
        # - bad (adv < 0): push seq_lp down toward -4.0 (never drives logits to -inf)
        # - good (adv > 0): push seq_lp up toward -0.15 (never over-sharpens / collapses)
        adv_t = torch.tensor(sel_advs, dtype=seq_lp.dtype, device=dev)
        neg_term = torch.clamp(-adv_t, min=0.0) * torch.clamp(seq_lp + 4.0, min=0.0, max=4.0)
        pos_term = torch.clamp(adv_t, min=0.0) * torch.clamp(-seq_lp - 0.15, min=0.0, max=4.0)

        # Entropy floor guard to prevent degenerate repetitive loops during rollout shaping
        ent = -(log_probs.exp() * log_probs).sum(dim=-1)
        ent_mean = (ent * mask).sum(dim=1) / denom
        ent_guard = 0.05 * torch.clamp(0.10 - ent_mean, min=0.0)

        return weight * (neg_term + pos_term + ent_guard).mean()


class SiglipVisualScorer:
    """Lazy-loaded SigLIP scorer comparing rendered RGB drawings against text prompts & reference images."""

    def __init__(self, encoder=None, size: int = 224, prompt_template: str = "a cartoon drawing of {label}"):
        self._encoder = encoder
        self.size = int(size)
        self.prompt_template = prompt_template

    def _get_encoder(self):
        if self._encoder is None:
            from vectors import Siglip
            self._encoder = Siglip()
        return self._encoder

    def _encode_rgb(self, rgb_images: list, batch: int = 32) -> np.ndarray:
        enc = self._get_encoder()
        if hasattr(enc, "rgb_images"):
            return np.asarray(enc.rgb_images(rgb_images), dtype=np.float32)
        arr = np.stack(rgb_images, axis=0)
        outs = []
        with enc.torch.inference_mode():
            x = enc.torch.from_numpy(arr).to(enc.dev).to(enc.model.dtype).div(127.5).sub(1).permute(0, 3, 1, 2)
            for k in range(0, len(x), batch):
                outs.append(enc.unit(enc.model.get_image_features(pixel_values=x[k : k + batch])))
        return np.concatenate(outs, axis=0).astype(np.float32)

    def score_drawings(self, styled_list: list, labels: list, ref_styled_list: list = None) -> list:
        """Return per-sample {'text_sim': float, 'ref_sim': float | None} cosine similarities in [-1, 1]."""
        if not styled_list:
            return []
        enc = self._get_encoder()
        pred_imgs = [rasterize_styled_rgb(st, size=self.size) for st in styled_list]
        pred_vecs = self._encode_rgb(pred_imgs)
        prompts = [self.prompt_template.format(label=lbl) for lbl in labels]
        text_vecs = np.asarray(enc.texts(prompts), dtype=np.float32)
        text_sims = np.sum(pred_vecs * text_vecs, axis=-1)

        ref_sims = [None] * len(styled_list)
        if ref_styled_list is not None:
            ref_imgs = [rasterize_styled_rgb(st, size=self.size) for st in ref_styled_list]
            ref_vecs = self._encode_rgb(ref_imgs)
            ref_sims = [float(v) for v in np.sum(pred_vecs * ref_vecs, axis=-1)]

        return [{"text_sim": float(ts), "ref_sim": rs} for ts, rs in zip(text_sims, ref_sims)]


@torch.no_grad()
def render_causal_canvas(
    tokens: torch.Tensor,
    pen_deltas: torch.Tensor,
    down_id: int = 8,
    up_id: int = 9,
    size: int = 32,
) -> torch.Tensor:
    """Fast GPU ink-so-far rasterizer: maps a token prefix (B, T) to a normalized (B, 1, size, size) canvas."""
    B, T = tokens.shape
    H = W = int(size)
    if T == 0:
        return tokens.new_zeros((B, 1, H, W), dtype=torch.float32)

    xy = pen_deltas[tokens].float().cumsum(dim=1)
    is_down = (tokens == down_id).int() - (tokens == up_id).int()
    ink = (is_down.cumsum(dim=1) > 0).float()

    # Fixed generous canvas normalization so partial strokes stay stable as more strokes arrive.
    has_ink = ink.any(dim=1)
    lo = xy.amin(dim=1, keepdim=True)
    hi = xy.amax(dim=1, keepdim=True)
    center = 0.5 * (lo + hi)
    span = (hi - lo).amax(dim=-1, keepdim=True).clamp_min(16.0) * 0.58
    norm = ((xy - center) / span).clamp(-0.95, 0.95)

    px = ((norm[..., 0] + 1.0) * 0.5 * (W - 1)).clamp(0.0, W - 1.001)
    py = ((norm[..., 1] + 1.0) * 0.5 * (H - 1)).clamp(0.0, H - 1.001)
    x0, y0 = px.floor().long(), py.floor().long()
    x1, y1 = (x0 + 1).clamp(max=W - 1), (y0 + 1).clamp(max=H - 1)
    fx, fy = px - x0.float(), py - y0.float()

    flat = xy.new_zeros(B, H * W)
    flat.scatter_add_(1, y0 * W + x0, ink * (1.0 - fx) * (1.0 - fy))
    flat.scatter_add_(1, y0 * W + x1, ink * fx * (1.0 - fy))
    flat.scatter_add_(1, y1 * W + x0, ink * (1.0 - fx) * fy)
    flat.scatter_add_(1, y1 * W + x1, ink * fx * fy)
    canvas = torch.tanh(flat.view(B, 1, H, W))
    gauss = _gaussian_kernel(5, 1.1).to(device=canvas.device, dtype=canvas.dtype)
    out = F.conv2d(canvas, gauss, padding=2)
    return out * has_ink.float().view(B, 1, 1, 1)
