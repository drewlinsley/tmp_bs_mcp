"""
EEG Encoder v3 — Scaled Transformer for Next-Patch Prediction.

Key changes from v2:
  - Grouped Query Attention (GQA) with configurable KV head ratio
  - SwiGLU FFN with 8/3 expansion ratio
  - RoPE with base=500,000 for better long-range encoding
  - Scaled initialisation: residual projections use 1/sqrt(2*N_layers)
  - Optional register tokens (learnable scratch-pad tokens)
  - Deeper & wider defaults: 1536D / 24H / 24L (~200M params)
  - Keeps SpatialPatchEmbedding and PredictionHead pinned from v2
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.core import EEGConfig
from models.spatial_rope import Spatial2DRoPE
from models.variable_channel_embedding import VariableSpatialPatchEmbedding
from models.common import RMSNorm


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 500_000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self._precompute_cache(max_seq_len)

    def _precompute_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos()[None, None, :, :])
        self.register_buffer('sin_cached', emb.sin()[None, None, :, :])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.shape[2]
        if seq_len > self.cos_cached.shape[2]:
            self._precompute_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, :],
            self.sin_cached[:, :, :seq_len, :],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(q, k, cos, sin):
    return (q * cos + _rotate_half(q) * sin,
            k * cos + _rotate_half(k) * sin)


# ---------------------------------------------------------------------------
# Grouped Query Attention
# ---------------------------------------------------------------------------

class GQAttention(nn.Module):
    """Pre-norm Grouped Query Attention with QK-Norm and RoPE."""

    def __init__(
        self,
        dim: int,
        n_heads: int = 24,
        n_kv_heads: int = 6,
        dropout: float = 0.1,
        use_qk_norm: bool = True,
        use_rope: bool = True,
        rope_base: float = 500_000.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads  # repetitions per KV head

        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        self.use_rope = use_rope
        if use_rope:
            self.rope = RotaryPositionalEmbedding(self.head_dim, base=rope_base)

        self.dropout_p = dropout

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.use_rope:
            cos, sin = self.rope(q)
            # RoPE only applied to Q heads and corresponding KV heads
            # Expand cos/sin for Q heads
            q = q * cos + _rotate_half(q) * sin
            # For KV heads, take every n_rep-th slice of cos/sin
            cos_kv = cos[:, :self.n_kv_heads, :, :]
            sin_kv = sin[:, :self.n_kv_heads, :, :]
            k = k * cos_kv + _rotate_half(k) * sin_kv

        # Repeat KV heads to match Q heads
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).reshape(B, T, self.dim)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# SwiGLU FFN with configurable multiplier
# ---------------------------------------------------------------------------

class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, multiplier: float = 8.0 / 3.0, dropout: float = 0.1):
        super().__init__()
        hidden = int(dim * multiplier)
        # Round to nearest multiple of 128 for GPU efficiency
        hidden = ((hidden + 127) // 128) * 128
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


# ---------------------------------------------------------------------------
# Transformer Block v3
# ---------------------------------------------------------------------------

class TransformerBlockV3(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        dropout: float = 0.1,
        ffn_multiplier: float = 8.0 / 3.0,
        use_qk_norm: bool = True,
        use_rope: bool = True,
        rope_base: float = 500_000.0,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = GQAttention(
            dim, n_heads, n_kv_heads, dropout, use_qk_norm, use_rope, rope_base,
        )
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, multiplier=ffn_multiplier, dropout=dropout)

    def forward(self, x: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), is_causal=is_causal)
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Spatial Patch Embedding (pinned from v2)
# ---------------------------------------------------------------------------

class SpatialPatchEmbedding(nn.Module):
    """Spatial-aware patch embedding using 2D RoPE — pinned from v2."""

    def __init__(
        self,
        n_channels: int = 19,
        patch_size: int = 32,
        hidden_dim: int = 768,
        n_heads: int = 4,
        n_reference_types: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // n_heads

        self.channel_embed = nn.Linear(patch_size, hidden_dim)

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.n_heads = n_heads

        self.spatial_rope = Spatial2DRoPE(
            head_dim=self.head_dim,
            n_reference_types=n_reference_types,
            use_reference_conditioning=True,
        )

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.norm = RMSNorm(hidden_dim)
        self.dropout_p = dropout

    def forward(
        self,
        patches: torch.Tensor,
        channel_mask: Optional[torch.Tensor] = None,
        reference_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, C, P = patches.shape
        device = patches.device

        x = self.channel_embed(patches)
        x = x.view(B * N, C, self.hidden_dim)

        qkv = self.qkv(x).reshape(B * N, C, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        if reference_type_ids is not None:
            ref_ids_expanded = reference_type_ids.repeat_interleave(N)
        else:
            ref_ids_expanded = None
        q, k = self.spatial_rope(q, k, ref_ids_expanded)

        if channel_mask is not None:
            mask_expanded = channel_mask.repeat_interleave(N, dim=0)
            attn_mask_bool = (mask_expanded < 0.5).unsqueeze(1).unsqueeze(2)
            attn_mask = torch.zeros(B * N, 1, C, C, device=device, dtype=q.dtype)
            attn_mask.masked_fill_(attn_mask_bool.expand(-1, -1, C, -1), float('-inf'))

            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.dropout_p if self.training else 0.0,
                is_causal=False,
            )

        out = out.transpose(1, 2).reshape(B * N, C, self.hidden_dim)
        out = self.out_proj(out)
        out = self.norm(out)

        if channel_mask is not None:
            mask_pool = channel_mask.repeat_interleave(N, dim=0).unsqueeze(-1)
            out = out * mask_pool
            out = out.sum(dim=1) / (mask_pool.sum(dim=1) + 1e-8)
        else:
            out = out.mean(dim=1)

        return out.view(B, N, self.hidden_dim)


# ---------------------------------------------------------------------------
# Prediction Head (pinned from v2)
# ---------------------------------------------------------------------------

class PredictionHead(nn.Module):
    """SwiGLU residual block + projection — pinned from v2."""

    def __init__(self, hidden_dim: int, patch_dim: int):
        super().__init__()
        self.norm = RMSNorm(hidden_dim)
        self.up = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.gate = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.down = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.out_norm = RMSNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, patch_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.up(h)) * self.gate(h)
        h = self.down(h)
        x = x + h
        return self.proj(self.out_norm(x))


# ---------------------------------------------------------------------------
# Feature Prediction Head (new for v3)
# ---------------------------------------------------------------------------

class FeaturePredictionHead(nn.Module):
    """SwiGLU residual block + projection for EEG feature prediction.

    Predicts per-channel features: 5 band powers + 3 Hjorth + 1 variance = 9
    Output shape: (B, N, C*9) = (B, N, 171)
    Matches PredictionHead architecture for sufficient capacity.
    """

    def __init__(self, hidden_dim: int, n_channels: int, n_features: int = 9):
        super().__init__()
        self.n_channels = n_channels
        self.n_features = n_features
        out_dim = n_channels * n_features
        self.norm = RMSNorm(hidden_dim)
        self.up = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.gate = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.down = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.out_norm = RMSNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.up(h)) * self.gate(h)
        h = self.down(h)
        x = x + h
        return self.proj(self.out_norm(x))


# ---------------------------------------------------------------------------
# Multi-Token Prediction Module (DeepSeek/Nemotron-style)
# ---------------------------------------------------------------------------

class MTPModule(nn.Module):
    """One depth of multi-step prediction.

    Takes the previous depth's hidden states and the ground-truth next-patch
    embedding, concatenates (after RMSNorm), projects back to hidden_dim,
    runs through one transformer layer, then reuses the shared prediction heads.
    """

    def __init__(self, hidden_dim: int, n_heads: int, n_kv_heads: int,
                 dropout: float, ffn_multiplier: float, rope_base: float):
        super().__init__()
        self.norm_hidden = RMSNorm(hidden_dim)
        self.norm_embed = RMSNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.block = TransformerBlockV3(
            dim=hidden_dim, n_heads=n_heads, n_kv_heads=n_kv_heads,
            dropout=dropout, ffn_multiplier=ffn_multiplier,
            use_qk_norm=True, use_rope=True, rope_base=rope_base,
        )

    def forward(self, hidden: torch.Tensor, patch_embeds: torch.Tensor,
                is_causal: bool = True) -> torch.Tensor:
        """
        Args:
            hidden: (B, N, D) hidden states from previous depth
            patch_embeds: (B, N, D) embedded ground-truth patches at offset k
            is_causal: whether to use causal masking
        Returns:
            (B, N, D) hidden states for this depth
        """
        h = torch.cat([self.norm_hidden(hidden), self.norm_embed(patch_embeds)], dim=-1)
        h = self.proj(h)
        return self.block(h, is_causal=is_causal)


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------

class EEGEncoderV3(nn.Module):
    """
    EEG Encoder v3 for next-patch prediction with feature losses.

    Scaled transformer with GQA, SwiGLU 8/3, RoPE base=500k, scaled init.
    Optional register tokens for working memory.
    """

    def __init__(
        self,
        n_channels: int = 19,
        hidden_dim: int = 1536,
        n_heads: int = 24,
        n_kv_heads: int = 6,
        n_layers: int = 24,
        dropout: float = 0.1,
        patch_size: int = 32,
        ffn_multiplier: float = 8.0 / 3.0,
        rope_base: float = 500_000.0,
        use_qk_norm: bool = True,
        use_rope: bool = True,
        use_condition_encoding: bool = True,
        condition_cache_path: str = 'data/condition_embeddings.pt',
        max_channels: int = None,
        use_spatial_rope: bool = True,
        n_registers: int = 0,
        use_modality_tokens: bool = False,
        mtp_depths: int = 0,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.max_channels = max_channels or n_channels
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.n_layers = n_layers
        self.mtp_depths = mtp_depths
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.patch_dim = self.max_channels * patch_size
        self.use_condition_encoding = use_condition_encoding
        self.use_spatial_rope = use_spatial_rope
        self.use_variable_channels = (self.max_channels > 19 and use_spatial_rope)
        self.causal_mode = True
        self.condition_cache = None
        self.n_registers = n_registers
        self.gradient_checkpointing = False

        # Patch embedding — spatial attention over channels
        if use_spatial_rope:
            if self.use_variable_channels:
                # Variable-channel mode: takes (x, y) coords as input
                # Scale heads by hidden_dim to keep head_dim ~64
                spatial_n_heads = max(2, hidden_dim // 64)
                self.patch_embed = VariableSpatialPatchEmbedding(
                    max_channels=self.max_channels,
                    patch_size=patch_size,
                    hidden_dim=hidden_dim,
                    n_heads=spatial_n_heads,
                    dropout=dropout,
                )
            else:
                # Fixed 19-channel mode — keep n_heads=4 for checkpoint compat
                self.patch_embed = SpatialPatchEmbedding(
                    n_channels=self.max_channels,
                    patch_size=patch_size,
                    hidden_dim=hidden_dim,
                    n_heads=4,
                    dropout=dropout,
                )
        else:
            self.patch_embed = nn.Linear(self.patch_dim, hidden_dim)

        # Register tokens (optional learnable scratch-pad)
        if n_registers > 0:
            self.register_tokens = nn.Parameter(
                torch.randn(1, n_registers, hidden_dim) * 0.02
            )

        # Modality marker tokens: <experiment>, <eeg>
        self.use_modality_tokens = use_modality_tokens
        if use_modality_tokens:
            self.experiment_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            self.eeg_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            self.n_prefix = 3 + n_registers  # <experiment> + cond + <eeg> + registers
        else:
            self.n_prefix = n_registers

        # Transformer blocks with GQA
        self.blocks = nn.ModuleList([
            TransformerBlockV3(
                dim=hidden_dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                dropout=dropout,
                ffn_multiplier=ffn_multiplier,
                use_qk_norm=use_qk_norm,
                use_rope=use_rope,
                rope_base=rope_base,
            )
            for _ in range(n_layers)
        ])

        # Final norm
        self.norm = RMSNorm(hidden_dim)

        # Next-patch prediction head (pinned from v2)
        self.next_patch_head = PredictionHead(hidden_dim, self.patch_dim)

        # Feature prediction head (new for v3)
        self.feature_head = FeaturePredictionHead(
            hidden_dim, self.max_channels, n_features=9,
        )

        # Multi-token prediction modules (DeepSeek/Nemotron-style)
        if mtp_depths > 0:
            # Shared MTP module applied recursively (Nemotron approach)
            self.mtp_module = MTPModule(
                hidden_dim=hidden_dim, n_heads=n_heads, n_kv_heads=n_kv_heads,
                dropout=dropout, ffn_multiplier=ffn_multiplier, rope_base=rope_base,
            )
            self.mtp_norm = RMSNorm(hidden_dim)

        # Condition encoding
        self._condition_cache_device = None  # Track which device the cache is on
        if use_condition_encoding:
            cache_path = Path(condition_cache_path)
            if cache_path.exists():
                print(f"Loading cached condition embeddings from: {cache_path}")
                cache = torch.load(cache_path, map_location='cpu', weights_only=False)
                self.condition_cache = cache['embeddings']
                cond_hidden_size = cache['hidden_size']
                print(f"Loaded {len(self.condition_cache)} cached conditions (dim={cond_hidden_size})")
                self.condition_proj = nn.Linear(cond_hidden_size, hidden_dim)
            else:
                print(f"Warning: Condition cache not found at {cache_path}")
                self.use_condition_encoding = False

        # Scaled initialisation
        self._init_weights()

    def _init_weights(self):
        """Apply scaled init: residual projections get 1/sqrt(2*N_layers)."""
        residual_std = 0.02 / math.sqrt(2 * self.n_layers)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Scale down residual projections
        for block in self.blocks:
            torch.nn.init.trunc_normal_(block.attn.out_proj.weight, std=residual_std)
            torch.nn.init.trunc_normal_(block.ffn.w2.weight, std=residual_std)

    def patchify(self, eeg: torch.Tensor, flatten: bool = True) -> torch.Tensor:
        B, C, T = eeg.shape
        n_patches = T // self.patch_size
        eeg = eeg[:, :, :n_patches * self.patch_size]
        patches = eeg.view(B, C, n_patches, self.patch_size).permute(0, 2, 1, 3)
        if flatten:
            patches = patches.reshape(B, n_patches, -1)
        return patches

    def encode_condition(self, condition_keys, device):
        if not self.use_condition_encoding or self.condition_cache is None:
            return None
        # Move cache to device once (avoids CPU→GPU copy every forward pass)
        if self._condition_cache_device != device:
            self.condition_cache = {k: v.to(device) for k, v in self.condition_cache.items()}
            self._condition_cache_device = device
        embeddings = []
        for dataset, recording_state in condition_keys:
            key_str = f"{dataset}|{recording_state}"
            if key_str in self.condition_cache:
                embed = self.condition_cache[key_str]
            else:
                key_str = f"{dataset}|default"
                if key_str in self.condition_cache:
                    embed = self.condition_cache[key_str]
                else:
                    import warnings
                    warnings.warn(f"No condition embedding for {dataset}|{recording_state}, using arbitrary fallback")
                    embed = list(self.condition_cache.values())[0]
            embeddings.append(embed)
        cond_embeds = torch.stack(embeddings)
        return self.condition_proj(cond_embeds.float())

    def encode(
        self,
        eeg: torch.Tensor,
        condition_keys=None,
        channel_mask=None,
        reference_type_ids=None,
        channel_coords=None,
    ) -> Dict[str, torch.Tensor]:
        if self.use_spatial_rope:
            patches = self.patchify(eeg, flatten=False)
            if self.use_variable_channels:
                x = self.patch_embed(
                    patches, channel_mask=channel_mask,
                    channel_coords=channel_coords,
                    reference_type_ids=reference_type_ids,
                )
            else:
                x = self.patch_embed(patches, channel_mask=channel_mask, reference_type_ids=reference_type_ids)
        else:
            patches = self.patchify(eeg, flatten=True)
            x = self.patch_embed(patches)

        B = x.shape[0]

        if self.use_modality_tokens:
            # Build discrete condition token
            if condition_keys is not None and self.use_condition_encoding:
                cond_tok = self.encode_condition(condition_keys, device=x.device)
                if cond_tok is not None:
                    cond_tok = cond_tok.unsqueeze(1)  # (B, 1, D)
                else:
                    cond_tok = torch.zeros(B, 1, self.hidden_dim, device=x.device, dtype=x.dtype)
            else:
                cond_tok = torch.zeros(B, 1, self.hidden_dim, device=x.device, dtype=x.dtype)

            # Expand learnable marker tokens
            exp_tok = self.experiment_token.expand(B, -1, -1).to(x.dtype)   # (B, 1, D)
            eeg_tok = self.eeg_token.expand(B, -1, -1).to(x.dtype)         # (B, 1, D)

            # Assemble prefix: [<experiment>, condition, <eeg>, registers...]
            prefix_parts = [exp_tok, cond_tok, eeg_tok]
            if self.n_registers > 0:
                regs = self.register_tokens.expand(B, -1, -1).to(x.dtype)
                prefix_parts.append(regs)

            prefix = torch.cat(prefix_parts, dim=1)  # (B, 3+R, D)
            x = torch.cat([prefix, x], dim=1)        # (B, 3+R+N, D)
        else:
            # Legacy mode: condition as bias + register prepend
            if condition_keys is not None and self.use_condition_encoding:
                cond_tokens = self.encode_condition(condition_keys, device=x.device)
                if cond_tokens is not None:
                    x = x + cond_tokens.unsqueeze(1)

            if self.n_registers > 0:
                regs = self.register_tokens.expand(B, -1, -1).to(x.dtype)
                x = torch.cat([regs, x], dim=1)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch_checkpoint(block, x, self.causal_mode, use_reentrant=False)
            else:
                x = block(x, is_causal=self.causal_mode)

        # Strip prefix tokens before returning
        if self.n_prefix > 0:
            x = x[:, self.n_prefix:, :]

        hidden = self.norm(x)
        return {'hidden': hidden}

    def forward(
        self,
        eeg: torch.Tensor,
        condition_keys=None,
        channel_mask=None,
        reference_type_ids=None,
        channel_coords=None,
    ) -> Dict[str, torch.Tensor]:
        if channel_mask is not None:
            eeg = eeg * channel_mask.unsqueeze(-1)

        target_patches = self.patchify(eeg, flatten=True)

        enc_out = self.encode(
            eeg, condition_keys=condition_keys,
            channel_mask=channel_mask, reference_type_ids=reference_type_ids,
            channel_coords=channel_coords,
        )
        hidden = enc_out['hidden']

        next_patch_pred = self.next_patch_head(hidden[:, :-1, :])
        feature_pred = self.feature_head(hidden[:, :-1, :])

        result = {
            'hidden': hidden,
            'predictions': next_patch_pred,
            'feature_predictions': feature_pred,
            'targets': target_patches,
            'channel_mask': channel_mask,
        }

        # Multi-token prediction (training only)
        if self.mtp_depths > 0 and self.training:
            # Embed ground-truth patches for MTP input
            if self.use_spatial_rope:
                if self.use_variable_channels:
                    gt_embeds = self.patch_embed(
                        self.patchify(eeg, flatten=False),
                        channel_mask=channel_mask, channel_coords=channel_coords,
                        reference_type_ids=reference_type_ids,
                    )
                else:
                    gt_embeds = self.patch_embed(
                        self.patchify(eeg, flatten=False),
                        channel_mask=channel_mask, reference_type_ids=reference_type_ids,
                    )
            else:
                gt_embeds = self.patch_embed(target_patches)

            mtp_preds = []
            mtp_feat_preds = []
            h = hidden  # depth 0 = main encoder output
            for k in range(self.mtp_depths):
                # h[:, :-1] predicts position i+1; for depth k we need gt embed at i+k+1
                # Shift: use gt_embeds[:, k+1:] as patch input, h[:, :-(k+1)] as hidden
                offset = k + 1
                N = h.shape[1]
                if N <= offset + 1:
                    break  # not enough patches
                h_trunc = h[:, :N - offset, :]
                e_trunc = gt_embeds[:, offset:N, :]
                h_mtp = self.mtp_module(h_trunc, e_trunc, is_causal=self.causal_mode)
                h_mtp = self.mtp_norm(h_mtp)
                # Predict patch at position i+k+2 from position i
                mtp_preds.append(self.next_patch_head(h_mtp[:, :-1, :]))
                mtp_feat_preds.append(self.feature_head(h_mtp[:, :-1, :]))
                h = h_mtp  # chain for next depth

            result['mtp_predictions'] = mtp_preds
            result['mtp_feature_predictions'] = mtp_feat_preds

        return result
