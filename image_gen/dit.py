"""2D-RoPE Diffusion Transformer (DiT) with adaLN-Zero and Rectified Flow Matching.

Same core math as Flux / SD3 / Imagen 3, cleanly scaled so you can start at
50M params on Kaggle T4x2 (256x256) and scale width/depth/resolution later with zero rewrite.
"""

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DiTConfig:
    in_channels: int = 4          # Frozen VAE latent channels (4 for SD/SDXL VAE, 16 for Flux VAE)
    patch_size: int = 2           # Latent patch size (32x32 latent / 2 = 16x16 = 256 tokens)
    hidden_size: int = 512        # Model width (512D/12L ≈ 81M params w/ SwiGLU + gated cross-attn)
    depth: int = 12               # Number of DiT blocks
    num_heads: int = 8            # Attention heads (must divide hidden_size, head_dim divisible by 4)
    mlp_ratio: float = 4.0        # SwiGLU hidden ratio (effective width = 2/3 * mlp_ratio * hidden_size)
    text_dim: int = 1024          # Pretrained text embedding width (flan-t5-large=1024, siglip2=1152)
    text_encoder: str = "google/flan-t5-large"
    dropout: float = 0.0
    cfg_drop_prob: float = 0.1    # Probability of dropping text conditioning during training
    arch_version: int = 2         # 1 = GELU + ungated cross-attn, 2 = SwiGLU + adaLN-gated cross-attn


class _RMSNorm(nn.Module):
    """Fused-friendly RMSNorm that matches input dtype under FP16/BF16 autocast."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)


class SwiGLU(nn.Module):
    """SwiGLU FFN matching Flux / SD3 / LLaMA."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        raw = int(dim * mlp_ratio * 2.0 / 3.0)
        hidden = max(64, ((raw + 63) // 64) * 64)
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


def _shift_timestep(t: torch.Tensor, shift: float = 1.0) -> torch.Tensor:
    """Resolution-aware Rectified Flow timestep shift (SD3 / Flux). shift=1.0 is identity."""
    if shift == 1.0:
        return t
    return (shift * t) / (1.0 + (shift - 1.0) * t)


def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _rope_1d(pos: torch.Tensor, dim: int, base: float = 10000.0):
    half = dim // 2
    freq = base ** -(torch.arange(0, half, device=pos.device, dtype=torch.float32) / max(half, 1))
    ang = pos.float().unsqueeze(-1) * freq
    return ang.cos(), ang.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, N, D) where D is even
    d = x.size(-1) // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def build_2d_rope(h: int, w: int, head_dim: int, device: torch.device):
    """Build resolution-independent 2D rotary embeddings split evenly across Y and X axes."""
    half = head_dim // 2
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device),
        torch.arange(w, device=device),
        indexing="ij",
    )
    cy, sy = _rope_1d(yy.reshape(-1), half)
    cx, sx = _rope_1d(xx.reshape(-1), half)
    cos = torch.cat([cy, cx], dim=-1)[None, None]  # (1, 1, H*W, head_dim/2)
    sin = torch.cat([sy, sx], dim=-1)[None, None]
    return cos, sin


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding -> 2-layer SiLU MLP."""

    def __init__(self, hidden_size: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = int(freq_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t in [0, 1], shape (B,)
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=t.device, dtype=torch.float32) / max(half, 1)
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            cos, sin = rope[0].to(q.dtype), rope[1].to(q.dtype)
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, N, C))


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, dim * 2, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, ctx_mask: torch.Tensor = None) -> torch.Tensor:
        B, N, C = x.shape
        S = ctx.size(1)
        q = self.q_norm(self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2))
        k, v = self.kv(ctx).chunk(2, dim=-1)
        k = self.k_norm(k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if ctx_mask is not None:
            # ctx_mask: (B, S) True = valid token
            safe = ctx_mask | ~ctx_mask.any(dim=-1, keepdim=True)
            attn_mask = safe[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, N, C))


class DiTBlock(nn.Module):
    """adaLN-Zero DiT block: self-attn (2D RoPE) -> gated text cross-attn -> SwiGLU MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.attn = SelfAttention(dim, num_heads, dropout=dropout)
        self.cross_attn = CrossAttention(dim, num_heads, dropout=dropout)
        self.mlp = SwiGLU(dim, mlp_ratio=mlp_ratio, dropout=dropout)
        # 9 modulation vectors: self-attn (3), cross-attn (3), MLP (3)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 9 * dim))
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, ctx: torch.Tensor, rope, ctx_mask=None) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_ca, scale_ca, gate_ca, shift_mlp, scale_mlp, gate_mlp = self.ada_ln(cond).chunk(9, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(_modulate(_rms_norm(x), shift_msa, scale_msa), rope=rope)
        x = x + gate_ca.unsqueeze(1) * self.cross_attn(_modulate(_rms_norm(x), shift_ca, scale_ca), ctx, ctx_mask=ctx_mask)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(_modulate(_rms_norm(x), shift_mlp, scale_mlp))
        return x


class DiT(nn.Module):
    """Resolution-flexible latent DiT predicting Rectified Flow velocity v = noise - x_0."""

    def __init__(self, cfg: DiTConfig):
        super().__init__()
        assert cfg.hidden_size % cfg.num_heads == 0, "hidden_size must be divisible by num_heads"
        assert (cfg.hidden_size // cfg.num_heads) % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        self.cfg = cfg
        p = cfg.patch_size
        self.x_embed = nn.Conv2d(cfg.in_channels, cfg.hidden_size, kernel_size=p, stride=p)
        self.t_embed = TimestepEmbedder(cfg.hidden_size)
        self.text_proj = nn.Linear(cfg.text_dim, cfg.hidden_size)
        self.null_text = nn.Parameter(torch.zeros(1, 1, cfg.hidden_size))
        self.blocks = nn.ModuleList(
            DiTBlock(cfg.hidden_size, cfg.num_heads, cfg.mlp_ratio, cfg.dropout)
            for _ in range(cfg.depth)
        )
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden_size, 2 * cfg.hidden_size))
        self.final_proj = nn.Linear(cfg.hidden_size, p * p * cfg.in_channels)
        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def _prepare_text(self, text_emb: torch.Tensor, text_mask: torch.Tensor = None):
        # Accept either pooled (B, text_dim) or sequence (B, L, text_dim).
        if text_emb.ndim == 2:
            text_seq = text_emb.unsqueeze(1)
            mask = None
        else:
            text_seq = text_emb
            mask = text_mask
        ctx = self.text_proj(text_seq.to(self.text_proj.weight.dtype))
        if mask is not None:
            m = mask.to(dtype=ctx.dtype).unsqueeze(-1)
            denom = m.sum(dim=1).clamp_min(1.0)
            pooled = (ctx * m).sum(dim=1) / denom
        else:
            pooled = ctx.mean(dim=1)
        return ctx, pooled

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor = None,
        drop_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Predict velocity v for latent x_t: (B, C, H, W) at timestep t: (B,) in [0, 1]."""
        B, C, H, W = x_t.shape
        p = self.cfg.patch_size
        assert H % p == 0 and W % p == 0, f"latent ({H}x{W}) must be divisible by patch_size {p}"
        gh, gw = H // p, W // p

        tokens = self.x_embed(x_t).flatten(2).transpose(1, 2)  # (B, gh*gw, D)
        ctx, pooled = self._prepare_text(text_emb, text_mask=text_mask)
        if drop_mask is not None and drop_mask.any():
            null = self.null_text.expand(B, ctx.size(1), -1).to(ctx.dtype)
            d = drop_mask.view(B, 1, 1)
            ctx = torch.where(d, null, ctx)
            pooled = torch.where(drop_mask.view(B, 1), self.null_text[:, 0, :].expand(B, -1).to(pooled.dtype), pooled)
            if text_mask is not None:
                text_mask = torch.where(drop_mask.view(B, 1), torch.ones_like(text_mask), text_mask)
        else:
            # Keep null_text in the autograd graph so native DDP never sees an unused parameter.
            ctx = ctx + (0.0 * self.null_text.to(ctx.dtype))

        cond = self.t_embed(t) + pooled
        rope = build_2d_rope(gh, gw, self.cfg.hidden_size // self.cfg.num_heads, x_t.device)
        for block in self.blocks:
            tokens = block(tokens, cond, ctx, rope, ctx_mask=text_mask)

        shift, scale = self.final_ada(cond).chunk(2, dim=-1)
        out = self.final_proj(_modulate(_rms_norm(tokens), shift, scale))
        # Unpatchify (B, gh*gw, p*p*C) -> (B, C, H, W)
        out = out.view(B, gh, gw, p, p, C).permute(0, 5, 1, 3, 2, 4).contiguous()
        return out.view(B, C, H, W)


def flow_matching_loss(
    model: DiT,
    x0: torch.Tensor,
    text_emb: torch.Tensor,
    text_mask: torch.Tensor = None,
    label_drop: float = None,
    logit_normal_std: float = 1.0,
    t_shift: float = 1.0,
) -> torch.Tensor:
    """Rectified Flow Matching MSE loss with logit-normal timestep sampling (SD3 / Flux)."""
    B = x0.size(0)
    raw_model = model.module if hasattr(model, "module") else model
    drop_p = raw_model.cfg.cfg_drop_prob if label_drop is None else float(label_drop)
    t = torch.sigmoid(torch.randn(B, device=x0.device, dtype=torch.float32) * logit_normal_std)
    t = _shift_timestep(t, shift=float(t_shift))
    noise = torch.randn_like(x0)
    t_b = t.view(B, 1, 1, 1).to(x0.dtype)
    x_t = (1.0 - t_b) * x0 + t_b * noise
    target_v = noise - x0
    drop_mask = torch.rand(B, device=x0.device) < drop_p if drop_p > 0 else None
    pred_v = model(x_t, t, text_emb, text_mask=text_mask, drop_mask=drop_mask)
    return F.mse_loss(pred_v.float(), target_v.float())


@torch.inference_mode()
def sample_flow(
    model: DiT,
    shape: tuple,
    text_emb: torch.Tensor,
    steps: int = 28,
    guidance: float = 4.5,
    text_mask: torch.Tensor = None,
    method: str = "heun",
    t_shift: float = 1.0,
    generator: torch.Generator = None,
) -> torch.Tensor:
    """Integrate Rectified Flow ODE from t=1 (noise) to t=0 (clean latent) with CFG."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    B = shape[0]
    x = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    text_emb = text_emb.to(device=device, dtype=dtype)
    if text_mask is not None:
        text_mask = text_mask.to(device=device)
    ts = _shift_timestep(torch.linspace(1.0, 0.0, int(steps) + 1, device=device, dtype=torch.float32), shift=float(t_shift))
    drop_all = torch.ones(B, device=device, dtype=torch.bool)
    keep_all = torch.zeros(B, device=device, dtype=torch.bool)

    def velocity(cur_x: torch.Tensor, t_val: float) -> torch.Tensor:
        t_vec = torch.full((B,), t_val, device=device, dtype=torch.float32)
        if guidance == 1.0:
            return model(cur_x, t_vec, text_emb, text_mask=text_mask, drop_mask=keep_all)
        x_2 = torch.cat([cur_x, cur_x], dim=0)
        t_2 = torch.cat([t_vec, t_vec], dim=0)
        emb_2 = torch.cat([text_emb, text_emb], dim=0)
        d_2 = torch.cat([keep_all, drop_all], dim=0)
        m_2 = torch.cat([text_mask, text_mask], dim=0) if text_mask is not None else None
        v_cond, v_uncond = model(x_2, t_2, emb_2, text_mask=m_2, drop_mask=d_2).chunk(2, dim=0)
        return v_uncond + guidance * (v_cond - v_uncond)

    for i in range(int(steps)):
        t0, t1 = float(ts[i].item()), float(ts[i + 1].item())
        dt = t1 - t0  # negative
        v0 = velocity(x, t0)
        if method == "heun" and i < int(steps) - 1:
            x_euler = x + v0 * dt
            v1 = velocity(x_euler, t1)
            x = x + 0.5 * (v0 + v1) * dt
        else:
            x = x + v0 * dt

    model.train(was_training)
    return x
