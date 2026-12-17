"""Pure-PyTorch LoRA & QLoRA adapters for InkTransformer (with lossless weight merging for C++/NumPy export)."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_TARGETS = (
    "attn.q",
    "attn.kv",
    "attn.proj",
    "cross_attn.q",
    "cross_attn.kv",
    "cross_attn.proj",
    "fc",
    "fc_out",
)


def quantize_base_weight(weight: torch.Tensor, bits: int):
    """Quantize a 2D weight matrix row-wise to 4-bit packed uint8 or 8-bit int8."""
    w = weight.detach().float()
    if bits == 4 and w.ndim == 2 and w.shape[1] % 2 == 0:
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.round(w / scale).clamp(-8, 7).to(torch.int8)
        lo = (q[:, 0::2] + 8).to(torch.uint8)
        hi = (q[:, 1::2] + 8).to(torch.uint8)
        packed = lo | (hi << 4)
        return packed, scale.to(torch.float16), 4
    if bits in (4, 8):
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        return q, scale.to(torch.float32), 8
    return w.clone(), None, 0


def dequantize_base_weight(qweight: torch.Tensor, scale: torch.Tensor, bits: int, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize a stored 4-bit, 8-bit, or float base weight to the requested dtype."""
    if bits == 4:
        lo = (qweight & 0x0F).to(torch.int8) - 8
        hi = ((qweight >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((lo, hi), dim=-1).reshape(qweight.shape[0], -1)
        return unpacked.to(dtype) * scale.to(dtype)
    if bits == 8:
        return qweight.to(dtype) * scale.to(dtype)
    return qweight.to(dtype)


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper around nn.Linear with optional 4-bit/8-bit QLoRA base quantization."""

    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05, bits: int = 0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        qweight, scale, actual_bits = quantize_base_weight(linear.weight, int(bits))
        self.bits = actual_bits
        self.register_buffer("qweight", qweight)
        if scale is not None:
            self.register_buffer("qscale", scale)
        else:
            self.qscale = None

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.bias = None

        dev = linear.weight.device
        dt = linear.weight.dtype if linear.weight.is_floating_point() else torch.float32
        self.lora_A = nn.Parameter(torch.empty(self.rank, self.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self._eval_w = None

    def train(self, mode: bool = True):
        if mode:
            self._eval_w = None
        return super().train(mode)

    def base_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_base_weight(self.qweight, self.qscale, self.bits, dtype)

    def merged_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        w = self.base_weight(dtype)
        delta = (self.lora_B.to(dtype) @ self.lora_A.to(dtype)) * self.scaling
        return w + delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            if self._eval_w is None or self._eval_w.dtype != x.dtype or self._eval_w.device != x.device:
                with torch.no_grad():
                    self._eval_w = self.merged_weight(x.dtype)
            return F.linear(x, self._eval_w, self.bias.to(x.dtype) if self.bias is not None else None)
        base = F.linear(x, self.base_weight(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        lora = F.linear(F.linear(self.drop(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling
        return base + lora


def _set_submodule(root: nn.Module, path: str, module: nn.Module):
    parent_path, _, leaf = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, leaf, module)


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    bits: int = 0,
    targets: tuple = DEFAULT_TARGETS,
    unfreeze: tuple = ("source_emb",),
    train_norms: bool = False,
):
    """Freeze base model, inject LoRA/QLoRA adapters on matching Linear layers, and unfreeze small adaptation weights."""
    orig_total = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad_(False)

    replaced = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if any(name == t or name.endswith(f".{t}") for t in targets):
            wrapped = LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout, bits=bits)
            _set_submodule(model, name, wrapped)
            replaced.append(name)

    for name, p in model.named_parameters():
        if any(u in name for u in unfreeze):
            p.requires_grad_(True)
        elif train_norms and ("norm" in name or "resid_scale" in name or "x0_scale" in name):
            p.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "replaced": len(replaced),
        "trainable_params": trainable,
        "total_params": orig_total,
        "bits": int(bits),
        "rank": int(rank),
    }


def has_lora(model: nn.Module) -> bool:
    return any(isinstance(m, LoRALinear) for m in model.modules())


@torch.no_grad()
def merged_state_dict(model: nn.Module, drop_prefixes: tuple = ("spatial_head.",)) -> dict:
    """Return a plain InkTransformer state_dict with all LoRA adapters folded into standard Linear weights."""
    sd = {}
    lora_prefixes = set()
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            lora_prefixes.add(name + ".")
            sd[f"{name}.weight"] = mod.merged_weight(torch.float32).cpu()
            if mod.bias is not None:
                sd[f"{name}.bias"] = mod.bias.detach().float().cpu()

    for key, val in model.state_dict().items():
        if any(key.startswith(p) for p in drop_prefixes):
            continue
        if any(key.startswith(lp) for lp in lora_prefixes):
            continue
        sd[key] = val.detach().cpu()
    return sd


def make_lora_optimizer(model: nn.Module, lr: float = 5e-4, weight_decay: float = 0.01):
    """Build an AdamW optimizer over trainable LoRA + adapter params without decaying embeddings/norms/biases."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name and "lora_A" not in name and "lora_B" not in name:
            decay.append(p)
        elif "lora_A" in name or "lora_B" in name:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "lr": lr, "initial_lr": lr})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "lr": lr, "initial_lr": lr})
    return [torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.99), eps=1e-8)]
