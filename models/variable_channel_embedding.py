"""
Variable-channel spatial patch embedding (Option C).

Handles any number of EEG channels by using 3D coordinate-based spatial RoPE.
Each dataset provides its own channel set; the model attends over whatever
channels are present. Random channel masking during training teaches robustness
to any subset.

Key differences from fixed 19-channel SpatialPatchEmbedding:
  - max_channels parameter (default 64) instead of fixed 19
  - Channel coordinates looked up dynamically from channel_names
  - Spatial RoPE uses per-sample coordinate tensors (not a fixed buffer)
  - Channel mask determines which positions are active
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.core import EEGConfig
from models.common import RMSNorm


class VariableSpatial2DRoPE(nn.Module):
    """2D RoPE that takes channel coordinates as input (not fixed buffer).

    Unlike Spatial2DRoPE which has a fixed 19-channel position buffer,
    this version accepts (x, y) coordinates per channel per sample,
    enabling variable channel counts across the batch.
    """

    def __init__(self, head_dim: int, n_reference_types: int = 7,
                 base: float = 10000.0, use_reference_conditioning: bool = True):
        super().__init__()
        self.head_dim = head_dim
        self.use_reference_conditioning = use_reference_conditioning

        quarter_dim = head_dim // 4
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE")

        inv_freq = 1.0 / (base ** (torch.arange(0, quarter_dim, dtype=torch.float32) / quarter_dim))
        self.register_buffer('inv_freq', inv_freq)

        if use_reference_conditioning:
            self.reference_freq_scale = nn.Parameter(torch.ones(n_reference_types, 2))
            self.reference_rotation_offset = nn.Parameter(torch.zeros(n_reference_types, head_dim))

    def forward(self, q, k, channel_coords, reference_type_ids=None):
        """
        Args:
            q, k: (batch, n_heads, n_channels, head_dim)
            channel_coords: (batch, n_channels, 2) — (x, y) per channel
            reference_type_ids: (batch,) — reference type per sample
        """
        batch_size, n_heads, n_channels, head_dim = q.shape
        device = q.device
        dtype = q.dtype

        if reference_type_ids is None:
            reference_type_ids = torch.full((batch_size,), 2, dtype=torch.long, device=device)

        x_pos = channel_coords[:, :, 0]  # (batch, n_channels)
        y_pos = channel_coords[:, :, 1]  # (batch, n_channels)

        if self.use_reference_conditioning:
            freq_scale = self.reference_freq_scale[reference_type_ids]  # (batch, 2)
            freq_scale_x = freq_scale[:, 0:1]  # (batch, 1)
            freq_scale_y = freq_scale[:, 1:2]  # (batch, 1)
        else:
            freq_scale_x = torch.ones(batch_size, 1, device=device)
            freq_scale_y = torch.ones(batch_size, 1, device=device)

        # (batch, n_channels, quarter_dim)
        freqs_x = torch.einsum('bn,d->bnd', x_pos, self.inv_freq.to(dtype)) * freq_scale_x.unsqueeze(-1)
        freqs_y = torch.einsum('bn,d->bnd', y_pos, self.inv_freq.to(dtype)) * freq_scale_y.unsqueeze(-1)

        # Combine x and y — independent encoding per axis
        # First quarter_dim dims encode x, second quarter_dim dims encode y
        freqs = torch.cat([freqs_x, freqs_y], dim=-1)  # (batch, n_channels, head_dim//2)

        cos_freqs = freqs.cos().unsqueeze(1)  # (batch, 1, n_channels, head_dim//2)
        sin_freqs = freqs.sin().unsqueeze(1)

        # Expand to full head_dim by repeating
        cos_full = cos_freqs.repeat(1, 1, 1, 2)[:, :, :, :head_dim]
        sin_full = sin_freqs.repeat(1, 1, 1, 2)[:, :, :, :head_dim]

        # Apply rotation
        def rotate_half(x):
            x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
            return torch.cat([-x2, x1], dim=-1)

        q_rotated = q * cos_full + rotate_half(q) * sin_full
        k_rotated = k * cos_full + rotate_half(k) * sin_full

        if self.use_reference_conditioning:
            ref_offset = self.reference_rotation_offset[reference_type_ids]  # (batch, head_dim)
            q_rotated = q_rotated + ref_offset.unsqueeze(1).unsqueeze(2)

        return q_rotated, k_rotated


class VariableSpatialPatchEmbedding(nn.Module):
    """Spatial-aware patch embedding supporting variable channel counts.

    Input: (B, N_patches, max_channels, patch_size) with channel_mask (B, max_channels)
    Output: (B, N_patches, hidden_dim)

    Channels are identified by their (x, y) scalp coordinates via channel_coords.
    Attention is computed only over present channels (masked by channel_mask).
    """

    def __init__(
        self,
        max_channels: int = 64,
        patch_size: int = 32,
        hidden_dim: int = 768,
        n_heads: int = 4,
        n_reference_types: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.max_channels = max_channels
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // n_heads
        self.n_heads = n_heads

        self.channel_embed = nn.Linear(patch_size, hidden_dim)
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.spatial_rope = VariableSpatial2DRoPE(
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
        channel_coords: Optional[torch.Tensor] = None,
        reference_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            patches: (B, N, C, P) — C can be any number up to max_channels
            channel_mask: (B, C) — 1 for present, 0 for absent
            channel_coords: (B, C, 2) — (x, y) scalp coordinates per channel
            reference_type_ids: (B,) — reference type per sample
        """
        B, N, C, P = patches.shape
        device = patches.device

        # Embed each channel's patch
        x = self.channel_embed(patches)  # (B, N, C, D)
        x = x.view(B * N, C, self.hidden_dim)

        # QKV projection
        qkv = self.qkv(x).reshape(B * N, C, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)  # (B*N, heads, C, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply spatial RoPE with coordinates
        if channel_coords is not None and reference_type_ids is not None:
            # Expand coords for each patch: (B, C, 2) → (B*N, C, 2)
            coords_expanded = channel_coords.repeat_interleave(N, dim=0)
            ref_expanded = reference_type_ids.repeat_interleave(N)
            q, k = self.spatial_rope(q, k, coords_expanded, ref_expanded)

        # Channel mask → attention mask
        if channel_mask is not None:
            mask_expanded = channel_mask.repeat_interleave(N, dim=0)  # (B*N, C)
            attn_mask_bool = (mask_expanded < 0.5).unsqueeze(1).unsqueeze(2)  # (B*N, 1, 1, C)
            attn_mask = torch.zeros(B * N, 1, C, C, device=device, dtype=q.dtype)
            attn_mask.masked_fill_(attn_mask_bool.expand(-1, -1, C, -1), float('-inf'))

            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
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

        # Pool over channels (masked mean)
        if channel_mask is not None:
            mask_pool = channel_mask.repeat_interleave(N, dim=0).unsqueeze(-1)  # (B*N, C, 1)
            out = out * mask_pool
            out = out.sum(dim=1) / (mask_pool.sum(dim=1) + 1e-8)
        else:
            out = out.mean(dim=1)

        return out.view(B, N, self.hidden_dim)


def get_channel_coords_tensor(channel_names: List[str], device='cpu') -> torch.Tensor:
    """Convert channel names to (N, 2) coordinate tensor.

    Looks up each channel in EEGConfig.CHANNEL_COORDS.
    Unknown channels get (0, 0) coordinates.
    """
    coords = []
    for ch in channel_names:
        if ch in EEGConfig.CHANNEL_COORDS:
            coords.append(EEGConfig.CHANNEL_COORDS[ch])
        else:
            # Try common aliases
            aliases = {'T7': 'T3', 'T8': 'T4', 'P7': 'T5', 'P8': 'T6'}
            alias = aliases.get(ch, ch)
            if alias in EEGConfig.CHANNEL_COORDS:
                coords.append(EEGConfig.CHANNEL_COORDS[alias])
            else:
                coords.append((0.0, 0.0))  # Unknown position
    return torch.tensor(coords, dtype=torch.float32, device=device)
