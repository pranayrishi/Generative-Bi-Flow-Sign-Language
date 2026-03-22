"""
FSQ Autoencoder (Finite Scalar Quantization)

Implements the FSQ Autoencoder from SignViP for compressing
multi-condition embeddings into discrete tokens.

Reference: Mentzer et al. "Finite Scalar Quantization: VQ-VAE Made Simple"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict, List, Any
from dataclasses import dataclass
from einops import rearrange, repeat
import math


@dataclass
class FSQConfig:
    """Configuration for FSQ Autoencoder."""
    # Input/output dimensions
    input_dim: int = 512  # Multi-condition embedding dim
    latent_dim: int = 256
    
    # FSQ quantization levels per dimension
    # Example: [8, 6, 5] means 8*6*5 = 240 codebook entries
    levels: List[int] = None  # Will default to [8, 8, 8, 5, 5, 5] = 64000 codes
    
    # Architecture
    hidden_dim: int = 512
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    
    # Training
    commitment_weight: float = 0.25
    
    def __post_init__(self):
        if self.levels is None:
            self.levels = [8, 8, 8, 5, 5, 5]  # ~64K codes


class FSQQuantizer(nn.Module):
    """
    Finite Scalar Quantization layer.
    
    Quantizes each dimension independently to a finite set of levels,
    creating an implicit codebook without explicit embedding lookup.
    """
    
    def __init__(self, levels: List[int]):
        super().__init__()
        self.levels = levels
        self.num_dims = len(levels)
        
        # Register levels as buffer
        self.register_buffer(
            '_levels',
            torch.tensor(levels, dtype=torch.float32)
        )
        
        # Compute total codebook size
        self.codebook_size = math.prod(levels)
        
        # Precompute offsets for index conversion
        offsets = [1]
        for l in levels[:-1]:
            offsets.append(offsets[-1] * l)
        self.register_buffer(
            '_offsets',
            torch.tensor(offsets, dtype=torch.long)
        )
    
    def bound(self, z: Tensor) -> Tensor:
        """Bound z to [-1, 1] using tanh."""
        return torch.tanh(z)
    
    def quantize(self, z: Tensor) -> Tensor:
        """
        Quantize continuous values to discrete levels.
        
        Args:
            z: Input tensor of shape (..., num_dims) in [-1, 1]
        Returns:
            Quantized tensor of same shape
        """
        # Scale from [-1, 1] to [0, L-1]
        half_levels = (self._levels - 1) / 2
        z_scaled = (z + 1) * half_levels
        
        # Round to nearest integer
        z_quantized = torch.round(z_scaled)
        
        # Scale back to [-1, 1]
        z_quantized = z_quantized / half_levels - 1
        
        return z_quantized
    
    def forward(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Quantize with straight-through estimator.
        
        Args:
            z: Input tensor of shape (..., num_dims)
        Returns:
            Quantized tensor (same shape)
            Indices tensor of shape (...,)
        """
        # Bound to [-1, 1]
        z_bounded = self.bound(z)
        
        # Quantize
        z_quantized = self.quantize(z_bounded)
        
        # Straight-through estimator: forward uses quantized, backward uses continuous
        z_out = z_bounded + (z_quantized - z_bounded).detach()
        
        # Compute indices
        indices = self.encode_indices(z_quantized)
        
        return z_out, indices
    
    def encode_indices(self, z_quantized: Tensor) -> Tensor:
        """
        Convert quantized values to codebook indices.
        
        Args:
            z_quantized: Quantized tensor of shape (..., num_dims)
        Returns:
            Indices of shape (...,)
        """
        # Scale from [-1, 1] to [0, L-1]
        half_levels = (self._levels - 1) / 2
        z_int = ((z_quantized + 1) * half_levels).long()
        
        # Compute combined index
        indices = (z_int * self._offsets).sum(dim=-1)
        
        return indices
    
    def decode_indices(self, indices: Tensor) -> Tensor:
        """
        Convert codebook indices back to quantized values.
        
        Args:
            indices: Index tensor of shape (...,)
        Returns:
            Quantized values of shape (..., num_dims)
        """
        # Extract per-dimension indices
        z_int = []
        remaining = indices
        
        for i, (level, offset) in enumerate(zip(self.levels, self._offsets.tolist())):
            if i == len(self.levels) - 1:
                z_int.append(remaining)
            else:
                next_offset = self._offsets[i + 1].item()
                z_int.append(remaining % next_offset // offset)
                remaining = remaining // next_offset * next_offset
        
        # Alternative simpler computation
        z_int = []
        remaining = indices.clone()
        for i, level in enumerate(self.levels):
            z_int.append(remaining % level)
            remaining = remaining // level
        
        z_int = torch.stack(z_int, dim=-1).float()
        
        # Scale to [-1, 1]
        half_levels = (self._levels - 1) / 2
        z_quantized = z_int / half_levels - 1
        
        return z_quantized


class FSQEncoder(nn.Module):
    """Encoder for FSQ Autoencoder."""
    
    def __init__(self, config: FSQConfig):
        super().__init__()
        self.config = config
        
        # Input projection
        self.input_proj = nn.Linear(config.input_dim, config.hidden_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.num_encoder_layers,
        )
        
        # Output projection to FSQ dimensions
        self.output_proj = nn.Linear(config.hidden_dim, len(config.levels))
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Multi-condition embedding of shape (B, T, input_dim)
        Returns:
            Pre-quantization features of shape (B, T, num_fsq_dims)
        """
        h = self.input_proj(x)
        h = self.transformer(h)
        z = self.output_proj(h)
        return z


class FSQDecoder(nn.Module):
    """Decoder for FSQ Autoencoder."""
    
    def __init__(self, config: FSQConfig):
        super().__init__()
        self.config = config
        
        # Input projection from FSQ dimensions
        self.input_proj = nn.Linear(len(config.levels), config.hidden_dim)
        
        # Transformer decoder
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation='gelu',
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            decoder_layer,
            num_layers=config.num_decoder_layers,
        )
        
        # Output projection
        self.output_proj = nn.Linear(config.hidden_dim, config.input_dim)
    
    def forward(self, z: Tensor) -> Tensor:
        """
        Args:
            z: Quantized features of shape (B, T, num_fsq_dims)
        Returns:
            Reconstructed embedding of shape (B, T, input_dim)
        """
        h = self.input_proj(z)
        h = self.transformer(h)
        x_recon = self.output_proj(h)
        return x_recon


class FSQAutoencoder(nn.Module):
    """
    Complete FSQ Autoencoder for multi-condition embedding compression.
    
    Compresses continuous multi-condition embeddings into discrete tokens
    using Finite Scalar Quantization.
    """
    
    def __init__(self, config: Optional[FSQConfig] = None):
        super().__init__()
        self.config = config or FSQConfig()
        
        # Encoder and decoder
        self.encoder = FSQEncoder(self.config)
        self.decoder = FSQDecoder(self.config)
        
        # FSQ quantizer
        self.quantizer = FSQQuantizer(self.config.levels)
    
    @property
    def codebook_size(self) -> int:
        """Return total codebook size."""
        return self.quantizer.codebook_size
    
    def encode(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Encode multi-condition embeddings to discrete tokens.
        
        Args:
            x: Multi-condition embedding of shape (B, T, input_dim)
        Returns:
            Quantized features of shape (B, T, num_fsq_dims)
            Token indices of shape (B, T)
        """
        z = self.encoder(x)
        z_quantized, indices = self.quantizer(z)
        return z_quantized, indices
    
    def decode(self, z: Tensor) -> Tensor:
        """
        Decode quantized features to embeddings.
        
        Args:
            z: Quantized features of shape (B, T, num_fsq_dims)
        Returns:
            Reconstructed embedding of shape (B, T, input_dim)
        """
        return self.decoder(z)
    
    def decode_indices(self, indices: Tensor) -> Tensor:
        """
        Decode from discrete token indices.
        
        Args:
            indices: Token indices of shape (B, T)
        Returns:
            Reconstructed embedding of shape (B, T, input_dim)
        """
        z = self.quantizer.decode_indices(indices)
        return self.decode(z)
    
    def forward(
        self,
        x: Tensor,
        return_indices: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Full forward pass: encode -> quantize -> decode.
        
        Args:
            x: Multi-condition embedding of shape (B, T, input_dim)
            return_indices: If True, also return token indices
        Returns:
            Reconstructed embedding of shape (B, T, input_dim)
            Optionally: Token indices of shape (B, T)
        """
        z_quantized, indices = self.encode(x)
        x_recon = self.decode(z_quantized)
        
        if return_indices:
            return x_recon, indices
        return x_recon
    
    def compute_loss(
        self,
        x: Tensor,
        x_recon: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute FSQ autoencoder loss.
        
        Args:
            x: Original embedding
            x_recon: Reconstructed embedding
        Returns:
            Total loss
            Dict of loss components
        """
        # Reconstruction loss
        recon_loss = F.mse_loss(x_recon, x)
        
        # For FSQ, we don't have separate commitment loss like VQ-VAE
        # since quantization is applied per-dimension independently
        
        losses = {
            'reconstruction': recon_loss,
            'total': recon_loss,
        }
        
        return recon_loss, losses


class FSQWithVocab(nn.Module):
    """
    FSQ Autoencoder with vocabulary embedding for token prediction.
    
    Useful for training token translators that predict FSQ tokens.
    """
    
    def __init__(
        self,
        fsq_autoencoder: FSQAutoencoder,
        freeze_fsq: bool = True,
    ):
        super().__init__()
        self.fsq = fsq_autoencoder
        
        if freeze_fsq:
            for param in self.fsq.parameters():
                param.requires_grad = False
        
        # Token embedding (for prediction tasks)
        self.token_embedding = nn.Embedding(
            self.fsq.codebook_size,
            self.fsq.config.input_dim,
        )
        
        # Initialize from FSQ decoder if possible
        self._init_token_embedding()
    
    def _init_token_embedding(self):
        """Initialize token embeddings from FSQ decoder."""
        with torch.no_grad():
            # Sample all possible indices
            all_indices = torch.arange(self.fsq.codebook_size)
            
            # This might be too large for memory, so we batch it
            batch_size = min(1000, self.fsq.codebook_size)
            embeddings = []
            
            for i in range(0, self.fsq.codebook_size, batch_size):
                batch_indices = all_indices[i:i + batch_size]
                batch_embeddings = self.fsq.decode_indices(
                    batch_indices.unsqueeze(1)  # (batch, 1)
                ).squeeze(1)
                embeddings.append(batch_embeddings)
            
            all_embeddings = torch.cat(embeddings, dim=0)
            self.token_embedding.weight.data = all_embeddings
    
    def get_token_embedding(self, indices: Tensor) -> Tensor:
        """
        Get embeddings for token indices.
        
        Args:
            indices: Token indices of shape (B, T)
        Returns:
            Token embeddings of shape (B, T, input_dim)
        """
        return self.token_embedding(indices)
    
    def encode_to_tokens(self, x: Tensor) -> Tensor:
        """
        Encode embeddings to discrete tokens.
        
        Args:
            x: Multi-condition embedding of shape (B, T, input_dim)
        Returns:
            Token indices of shape (B, T)
        """
        _, indices = self.fsq.encode(x)
        return indices
    
    def decode_from_tokens(self, indices: Tensor) -> Tensor:
        """
        Decode tokens to embeddings.
        
        Args:
            indices: Token indices of shape (B, T)
        Returns:
            Embeddings of shape (B, T, input_dim)
        """
        return self.fsq.decode_indices(indices)
