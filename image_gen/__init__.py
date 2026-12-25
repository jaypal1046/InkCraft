"""Scalable latent Flow-Matching image generator (VAE + SigLIP + DiT)."""

from .dit import DiT, DiTConfig, flow_matching_loss, sample_flow

__all__ = ["DiT", "DiTConfig", "flow_matching_loss", "sample_flow"]
