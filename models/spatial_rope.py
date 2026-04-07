"""
2D Rotary Position Embeddings with Reference Conditioning for EEG

This module implements spatial positional encoding for EEG data that:
1. Uses 2D (x, y) scalp coordinates for each of the 19 EEG channels
2. Applies rotary position embeddings based on spatial relationships
3. Modulates the rotation based on EEG reference type (mastoid, FCz, average, etc.)

Key insight: Different reference electrodes create different spatial patterns in the data.
Rather than forcing all data to a common reference (which loses information), we let the
model learn reference-aware spatial attention patterns.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from utils.core import EEGConfig
from models.common import RMSNorm


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to Q and K."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Spatial2DRoPE(nn.Module):
    """
    2D Rotary Position Embedding for EEG with Reference Conditioning.

    Maps 19 EEG channels to their (x, y) scalp coordinates and applies
    rotary embeddings. Reference type modulates the rotation frequencies,
    allowing the model to learn different spatial relationships for different
    reference schemes.

    The core idea:
    - Standard RoPE: rotation angle = position * frequency
    - 2D RoPE: rotation angle = (x * freq_x) + (y * freq_y)
    - Reference-conditioned: frequencies are scaled by reference type

    This is applied to the channel dimension, not the temporal dimension.
    For full EEG encoding, combine with temporal RoPE.
    """

    def __init__(
        self,
        head_dim: int,
        n_reference_types: int = 7,
        base: float = 10000.0,
        use_reference_conditioning: bool = True,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.n_reference_types = n_reference_types
        self.base = base
        self.use_reference_conditioning = use_reference_conditioning

        # We split head_dim into 4 parts: x_sin, x_cos, y_sin, y_cos
        # Each part gets head_dim // 4 dimensions
        quarter_dim = head_dim // 4
        if head_dim % 4 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE")

        # Base frequencies for x and y dimensions
        inv_freq = 1.0 / (base ** (torch.arange(0, quarter_dim, dtype=torch.float32) / quarter_dim))
        self.register_buffer('inv_freq', inv_freq)

        # Channel positions from EEGConfig (normalized to ~[-1, 1])
        # Standard 19-channel 10-20 montage
        channel_coords = torch.tensor(
            [EEGConfig.CHANNEL_COORDS[ch] for ch in EEGConfig.STANDARD_CHANNELS],
            dtype=torch.float32
        )  # (19, 2)
        self.register_buffer('channel_positions', channel_coords)

        if use_reference_conditioning:
            # Learnable frequency scaling per reference type
            # Shape: (n_reference_types, 2) - scale for x and y frequencies
            self.reference_freq_scale = nn.Parameter(torch.ones(n_reference_types, 2))

            # Learnable rotation offset per reference type
            # This adds a reference-specific bias to the rotation
            self.reference_rotation_offset = nn.Parameter(
                torch.zeros(n_reference_types, head_dim)
            )

    def get_reference_type_id(self, reference_name: str) -> int:
        """Convert reference name to type ID."""
        return EEGConfig.REFERENCE_TYPES.get(reference_name, EEGConfig.REFERENCE_TYPES['unknown'])

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        reference_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply 2D spatial RoPE with reference conditioning.

        Args:
            q: Query tensor of shape (batch, n_heads, n_channels, head_dim)
            k: Key tensor of shape (batch, n_heads, n_channels, head_dim)
            reference_type_ids: Reference type IDs of shape (batch,)
                If None, uses reference type 2 (average) as default.

        Returns:
            q_rotated, k_rotated: Rotated query and key tensors
        """
        batch_size, n_heads, n_channels, head_dim = q.shape
        device = q.device
        dtype = q.dtype

        # Default to average reference if not specified
        if reference_type_ids is None:
            reference_type_ids = torch.full(
                (batch_size,), 2, dtype=torch.long, device=device
            )

        # Get (x, y) positions for all channels
        x_pos = self.channel_positions[:, 0]  # (n_channels,)
        y_pos = self.channel_positions[:, 1]  # (n_channels,)

        # Get reference-specific frequency scaling
        if self.use_reference_conditioning:
            freq_scale = self.reference_freq_scale[reference_type_ids]  # (batch, 2)
            freq_scale_x = freq_scale[:, 0:1]  # (batch, 1)
            freq_scale_y = freq_scale[:, 1:2]  # (batch, 1)
        else:
            freq_scale_x = torch.ones(batch_size, 1, device=device)
            freq_scale_y = torch.ones(batch_size, 1, device=device)

        # Compute position-frequency products
        # inv_freq: (quarter_dim,)
        # x_pos: (n_channels,)
        # Result: (n_channels, quarter_dim)
        freqs_x = torch.outer(x_pos, self.inv_freq.to(dtype))  # (n_channels, quarter_dim)
        freqs_y = torch.outer(y_pos, self.inv_freq.to(dtype))  # (n_channels, quarter_dim)

        # Apply reference-specific scaling
        # freq_scale_x: (batch, 1) -> (batch, 1, 1)
        # freqs_x: (n_channels, quarter_dim) -> (1, n_channels, quarter_dim)
        # Result: (batch, n_channels, quarter_dim)
        freqs_x = freqs_x.unsqueeze(0) * freq_scale_x.unsqueeze(-1)
        freqs_y = freqs_y.unsqueeze(0) * freq_scale_y.unsqueeze(-1)

        # Combine x and y frequencies — independent encoding per axis
        # First quarter_dim dims encode x, second quarter_dim dims encode y
        freqs = torch.cat([freqs_x, freqs_y], dim=-1)  # (batch, n_channels, head_dim//2)

        # Create rotation matrix components (cos, sin)
        # Duplicate to match head_dim: [cos, cos] for the full rotation
        cos_freqs = torch.cos(freqs)  # (batch, n_channels, head_dim//2)
        sin_freqs = torch.sin(freqs)  # (batch, n_channels, head_dim//2)

        # Reshape for broadcasting with attention heads
        # q shape: (batch, n_heads, n_channels, head_dim)
        # cos/sin shape: (batch, 1, n_channels, head_dim//2) -> need to repeat for full head_dim
        cos_freqs = cos_freqs.unsqueeze(1).repeat(1, 1, 1, 2)  # (batch, 1, n_channels, head_dim)
        sin_freqs = sin_freqs.unsqueeze(1).repeat(1, 1, 1, 2)  # (batch, 1, n_channels, head_dim)

        # Apply rotation
        q_rotated, k_rotated = apply_rotary_pos_emb(q, k, cos_freqs.to(dtype), sin_freqs.to(dtype))

        # Add reference-specific rotation offset
        if self.use_reference_conditioning:
            ref_offset = self.reference_rotation_offset[reference_type_ids]  # (batch, head_dim)
            ref_offset = ref_offset.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, head_dim)
            q_rotated = q_rotated + ref_offset

        return q_rotated, k_rotated


class TemporalRoPE(nn.Module):
    """
    Standard 1D Rotary Position Embedding for temporal dimension.

    Applied to patch/time positions in the EEG sequence.
    """

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len

        # Compute inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

        # Precompute cos/sin embeddings
        self._precompute_cache(max_seq_len)

    def _precompute_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer('cos_cached', emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer('sin_cached', emb.sin()[None, None, :, :], persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        seq_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply temporal RoPE.

        Args:
            q, k: Shape (batch, n_heads, seq_len, head_dim)
            seq_len: Optional sequence length override

        Returns:
            q_rotated, k_rotated: Rotated tensors
        """
        if seq_len is None:
            seq_len = q.shape[2]

        # Extend cache if needed
        if seq_len > self.cos_cached.shape[2]:
            self._precompute_cache(seq_len)

        cos = self.cos_cached[:, :, :seq_len, :].to(q.dtype)
        sin = self.sin_cached[:, :, :seq_len, :].to(q.dtype)

        return apply_rotary_pos_emb(q, k, cos, sin)


class SpatialTemporalRoPE(nn.Module):
    """
    Combined Spatial (2D) and Temporal (1D) RoPE for EEG.

    For a sequence where each position represents a specific (channel, time) pair,
    this applies both spatial and temporal rotary embeddings.

    The key insight is that EEG has two positional dimensions:
    1. Spatial: Which channel (electrode position on scalp)
    2. Temporal: When in the recording

    This module handles the case where the sequence is structured as:
    [ch0_t0, ch1_t0, ..., ch18_t0, ch0_t1, ch1_t1, ..., ch18_t1, ...]
    i.e., channels interleaved within time steps.
    """

    def __init__(
        self,
        head_dim: int,
        n_reference_types: int = 7,
        max_seq_len: int = 2048,
        base: float = 10000.0,
        spatial_weight: float = 0.5,  # Balance between spatial and temporal
    ):
        super().__init__()
        self.head_dim = head_dim
        self.spatial_weight = spatial_weight

        # Split head_dim between spatial and temporal
        # Each gets half, then split further for sin/cos
        self.spatial_dim = head_dim // 2
        self.temporal_dim = head_dim - self.spatial_dim

        # Ensure dimensions are even for rotation
        if self.spatial_dim % 4 != 0:
            # Adjust to make spatial_dim divisible by 4
            self.spatial_dim = (self.spatial_dim // 4) * 4
            self.temporal_dim = head_dim - self.spatial_dim

        if self.spatial_dim > 0:
            self.spatial_rope = Spatial2DRoPE(
                head_dim=self.spatial_dim,
                n_reference_types=n_reference_types,
                base=base,
            )

        if self.temporal_dim > 0:
            self.temporal_rope = TemporalRoPE(
                dim=self.temporal_dim,
                max_seq_len=max_seq_len,
                base=base,
            )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        channel_indices: torch.Tensor,
        time_indices: torch.Tensor,
        reference_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply combined spatial and temporal RoPE.

        Args:
            q, k: Shape (batch, n_heads, seq_len, head_dim)
            channel_indices: Which channel each position corresponds to (batch, seq_len)
            time_indices: Which time step each position corresponds to (batch, seq_len)
            reference_type_ids: Reference type IDs (batch,)

        Returns:
            q_rotated, k_rotated: Rotated tensors
        """
        batch_size, n_heads, seq_len, head_dim = q.shape

        # Split into spatial and temporal parts
        q_spatial = q[..., :self.spatial_dim]
        q_temporal = q[..., self.spatial_dim:]
        k_spatial = k[..., :self.spatial_dim]
        k_temporal = k[..., self.spatial_dim:]

        # Apply spatial RoPE if we have spatial dimensions
        if self.spatial_dim > 0:
            # Rearrange by channel for spatial RoPE
            # This is complex - for now, apply spatial RoPE per unique channel
            q_spatial_rot, k_spatial_rot = self.spatial_rope(
                q_spatial, k_spatial, reference_type_ids
            )
        else:
            q_spatial_rot, k_spatial_rot = q_spatial, k_spatial

        # Apply temporal RoPE
        if self.temporal_dim > 0:
            q_temporal_rot, k_temporal_rot = self.temporal_rope(
                q_temporal, k_temporal, seq_len
            )
        else:
            q_temporal_rot, k_temporal_rot = q_temporal, k_temporal

        # Combine
        q_rotated = torch.cat([q_spatial_rot, q_temporal_rot], dim=-1)
        k_rotated = torch.cat([k_spatial_rot, k_temporal_rot], dim=-1)

        return q_rotated, k_rotated


class SpatialAttention(nn.Module):
    """
    Multi-Head Attention with 2D Spatial RoPE for EEG.

    This attention operates on channels as positions (not time patches).
    Each channel has a 2D position on the scalp, and the attention learns
    spatial relationships modulated by the reference type.

    Use this for cross-channel attention within a time window.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        n_reference_types: int = 7,
        dropout: float = 0.1,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = self.head_dim ** -0.5

        if hidden_dim % n_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by n_heads ({n_heads})")

        # QKV projection
        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        # 2D Spatial RoPE
        self.spatial_rope = Spatial2DRoPE(
            head_dim=self.head_dim,
            n_reference_types=n_reference_types,
        )

        # QK normalization
        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        reference_type_ids: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply spatial attention.

        Args:
            x: Input tensor of shape (batch, n_channels, hidden_dim)
               where n_channels = 19 for standard EEG
            reference_type_ids: Reference type IDs of shape (batch,)
            mask: Optional attention mask

        Returns:
            Output tensor of shape (batch, n_channels, hidden_dim)
        """
        B, N, D = x.shape

        # QKV projection
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)  # Each: (B, N, n_heads, head_dim)
        q = q.transpose(1, 2)  # (B, n_heads, N, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # QK normalization
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Apply 2D spatial RoPE
        q, k = self.spatial_rope(q, k, reference_type_ids)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn.masked_fill(mask, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Output
        out = attn @ v  # (B, n_heads, N, head_dim)
        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.out_proj(out)

        return out


class SpatialTransformerBlock(nn.Module):
    """
    Transformer block with 2D Spatial RoPE for EEG.

    Pre-norm architecture with RMSNorm and SwiGLU FFN.
    """

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        n_reference_types: int = 7,
        dropout: float = 0.1,
        use_qk_norm: bool = True,
    ):
        super().__init__()

        self.norm1 = RMSNorm(hidden_dim)
        self.attn = SpatialAttention(
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_reference_types=n_reference_types,
            dropout=dropout,
            use_qk_norm=use_qk_norm,
        )

        self.norm2 = RMSNorm(hidden_dim)

        # SwiGLU FFN
        hidden_ff = hidden_dim * 4
        self.w1 = nn.Linear(hidden_dim, hidden_ff, bias=False)
        self.w2 = nn.Linear(hidden_ff, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, hidden_ff, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        reference_type_ids: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input of shape (batch, n_channels, hidden_dim)
            reference_type_ids: Reference type IDs of shape (batch,)
            mask: Optional attention mask
        """
        # Pre-norm attention with spatial RoPE
        x = x + self.attn(self.norm1(x), reference_type_ids, mask)

        # Pre-norm SwiGLU FFN
        h = self.norm2(x)
        x = x + self.dropout(self.w2(F.silu(self.w1(h)) * self.w3(h)))

        return x


class SpatialChannelEncoder(nn.Module):
    """
    Encode EEG channels with spatial awareness.

    This encoder treats each channel as a position with 2D coordinates.
    It processes each time window across all channels, learning spatial
    relationships that are modulated by the reference type.

    Input: (batch, n_channels, time_samples)
    Output: (batch, n_windows, hidden_dim)
    """

    def __init__(
        self,
        n_channels: int = 19,
        hidden_dim: int = 768,
        n_heads: int = 12,
        n_layers: int = 2,  # Fewer layers for spatial processing
        n_reference_types: int = 7,
        window_size: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.n_channels = n_channels
        self.hidden_dim = hidden_dim
        self.window_size = window_size

        # Per-channel embedding (window_size -> hidden_dim)
        self.channel_embed = nn.Linear(window_size, hidden_dim)

        # Spatial transformer blocks
        self.spatial_blocks = nn.ModuleList([
            SpatialTransformerBlock(
                hidden_dim=hidden_dim,
                n_heads=n_heads,
                n_reference_types=n_reference_types,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        # Pool across channels to get window representation
        self.channel_pool = nn.Sequential(
            RMSNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        reference_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode EEG with spatial awareness.

        Args:
            x: Input EEG of shape (batch, n_channels, time_samples)
            reference_type_ids: Reference type IDs of shape (batch,)

        Returns:
            Encoded representation of shape (batch, n_windows, hidden_dim)
        """
        batch_size, n_channels, total_samples = x.shape
        n_windows = total_samples // self.window_size

        # Reshape to windows: (batch, n_channels, n_windows, window_size)
        x = x[:, :, :n_windows * self.window_size]
        x = x.view(batch_size, n_channels, n_windows, self.window_size)

        # Process each window with spatial attention
        outputs = []
        for w in range(n_windows):
            # Get window: (batch, n_channels, window_size)
            window = x[:, :, w, :]

            # Embed each channel: (batch, n_channels, hidden_dim)
            window = self.channel_embed(window)

            # Apply spatial transformer blocks
            for block in self.spatial_blocks:
                window = block(window, reference_type_ids)

            # Pool across channels: (batch, hidden_dim)
            window = window.mean(dim=1)  # Mean pooling
            window = self.channel_pool(window)
            outputs.append(window)

        # Stack windows: (batch, n_windows, hidden_dim)
        return torch.stack(outputs, dim=1)


def get_reference_type_tensor(
    reference_names: list,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Convert a list of reference names to type IDs.

    Args:
        reference_names: List of reference name strings (e.g., ['A1-A2', 'FCz', 'average'])
        device: Target device

    Returns:
        Tensor of shape (batch,) with reference type IDs
    """
    ids = [EEGConfig.REFERENCE_TYPES.get(name, EEGConfig.REFERENCE_TYPES['unknown'])
           for name in reference_names]
    tensor = torch.tensor(ids, dtype=torch.long)
    if device is not None:
        tensor = tensor.to(device)
    return tensor
