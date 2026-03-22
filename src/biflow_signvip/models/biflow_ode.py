"""
Bi-Flow ODE Model

Implements the Generative Video Bi-flow approach (Liu & Ritschel, 2025) with:
- Forward flow: Direct frame-to-frame mapping
- Denoising flow: Error correction via controlled noise injection
- Joint ODE: Weighted combination controlled by interpolation parameter α
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict, Any, Callable, List
from dataclasses import dataclass
from enum import Enum
import math

from torchdiffeq import odeint, odeint_adjoint
from einops import rearrange, repeat, einsum


class ODESolverType(Enum):
    """Available ODE solver types."""
    EULER = "euler"
    HEUN = "heun"
    RK4 = "rk4"
    MIDPOINT = "midpoint"
    DOPRI5 = "dopri5"  # Adaptive
    DOPRI8 = "dopri8"  # Adaptive
    ADAPTIVE_HEUN = "adaptive_heun"


@dataclass
class BiFlowConfig:
    """Configuration for Bi-Flow ODE model."""
    # Model dimensions
    hidden_dim: int = 512
    latent_dim: int = 256
    condition_dim: int = 512
    num_heads: int = 8
    num_layers: int = 6
    dropout: float = 0.1
    
    # Bi-flow parameters
    alpha_schedule: str = "cosine"  # "linear", "cosine", "learned"
    noise_injection_level: float = 0.3  # epsilon for denoising flow
    min_alpha: float = 0.0
    max_alpha: float = 1.0
    
    # ODE solver parameters
    solver_type: str = "euler"
    num_steps: int = 10
    rtol: float = 1e-5
    atol: float = 1e-5
    
    # Video parameters
    frame_channels: int = 3
    frame_height: int = 256
    frame_width: int = 256
    num_frames: int = 64
    
    # Temporal parameters
    use_temporal_attention: bool = True
    temporal_window: int = 8


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal position embedding for timesteps and frame indices."""
    
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
    
    def forward(self, t: Tensor) -> Tensor:
        """
        Args:
            t: Tensor of shape (B,) or (B, T)
        Returns:
            Embedding of shape (B, dim) or (B, T, dim)
        """
        device = t.device
        half_dim = self.dim // 2
        
        freqs = torch.exp(
            -math.log(self.max_period) * 
            torch.arange(half_dim, device=device) / half_dim
        )
        
        if t.dim() == 1:
            args = t[:, None] * freqs[None, :]
        else:
            args = t[..., None] * freqs[None, None, :]
        
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        if self.dim % 2:
            embedding = F.pad(embedding, (0, 1))
        
        return embedding


class AdaptiveLayerNorm(nn.Module):
    """Adaptive Layer Normalization conditioned on timestep embedding."""
    
    def __init__(self, dim: int, condition_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.scale_shift = nn.Linear(condition_dim, dim * 2)
        
        nn.init.zeros_(self.scale_shift.weight)
        nn.init.zeros_(self.scale_shift.bias)
    
    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        """
        Args:
            x: Input tensor of shape (B, ..., dim)
            condition: Condition tensor of shape (B, condition_dim)
        Returns:
            Normalized tensor of same shape as x
        """
        x = self.norm(x)
        scale, shift = self.scale_shift(condition).chunk(2, dim=-1)
        
        # Broadcast scale and shift to match x dimensions
        while scale.dim() < x.dim():
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        
        return x * (1 + scale) + shift


class TemporalSelfAttention(nn.Module):
    """Self-attention across temporal dimension."""
    
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.causal = causal
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: Input of shape (B, T, dim)
            mask: Optional attention mask of shape (T, T)
        Returns:
            Output of shape (B, T, dim)
        """
        B, T, C = x.shape
        
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if self.causal:
            causal_mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=1
            )
            attn = attn.masked_fill(causal_mask, float('-inf'))
        
        if mask is not None:
            attn = attn.masked_fill(mask, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        out = self.proj(out)
        
        return out


class CrossAttention(nn.Module):
    """Cross-attention for conditioning on multi-condition embeddings."""
    
    def __init__(
        self,
        dim: int,
        condition_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(condition_dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        condition: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: Input of shape (B, T, dim)
            condition: Condition of shape (B, S, condition_dim)
            mask: Optional attention mask
        Returns:
            Output of shape (B, T, dim)
        """
        B, T, C = x.shape
        S = condition.shape[1]
        
        q = self.q(x).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(condition).reshape(B, S, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            attn = attn.masked_fill(mask, float('-inf'))
        
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        out = self.proj(out)
        
        return out


class FeedForward(nn.Module):
    """Feed-forward network with GELU activation."""
    
    def __init__(
        self,
        dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
    
    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class BiFlowTransformerBlock(nn.Module):
    """Transformer block for bi-flow model with temporal and cross attention."""
    
    def __init__(
        self,
        dim: int,
        condition_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        use_temporal_attention: bool = True,
    ):
        super().__init__()
        self.use_temporal_attention = use_temporal_attention
        
        # Adaptive layer norms
        self.norm1 = AdaptiveLayerNorm(dim, dim)
        self.norm2 = AdaptiveLayerNorm(dim, dim)
        self.norm3 = AdaptiveLayerNorm(dim, dim)
        
        # Attention layers
        if use_temporal_attention:
            self.temporal_attn = TemporalSelfAttention(dim, num_heads, dropout)
        
        self.cross_attn = CrossAttention(dim, condition_dim, num_heads, dropout)
        self.ff = FeedForward(dim, dropout=dropout)
    
    def forward(
        self,
        x: Tensor,
        condition: Tensor,
        time_emb: Tensor,
    ) -> Tensor:
        """
        Args:
            x: Input of shape (B, T, dim)
            condition: Multi-condition embedding of shape (B, S, condition_dim)
            time_emb: Time embedding of shape (B, dim)
        Returns:
            Output of shape (B, T, dim)
        """
        if self.use_temporal_attention:
            x = x + self.temporal_attn(self.norm1(x, time_emb))
        
        x = x + self.cross_attn(self.norm2(x, time_emb), condition)
        x = x + self.ff(self.norm3(x, time_emb))
        
        return x


class BiFlowVelocityNet(nn.Module):
    """
    Neural network that predicts velocity vectors for the bi-flow ODE.
    
    Predicts both:
    - Forward flow velocity (frame-to-frame progression)
    - Denoising velocity (error correction)
    """
    
    def __init__(self, config: BiFlowConfig):
        super().__init__()
        self.config = config
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(config.latent_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        
        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        
        # Frame position embedding
        self.frame_pos_embed = nn.Parameter(
            torch.randn(1, config.num_frames, config.hidden_dim) * 0.02
        )
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            BiFlowTransformerBlock(
                dim=config.hidden_dim,
                condition_dim=config.condition_dim,
                num_heads=config.num_heads,
                dropout=config.dropout,
                use_temporal_attention=config.use_temporal_attention,
            )
            for _ in range(config.num_layers)
        ])
        
        # Output projections for forward and denoising velocities
        self.forward_flow_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        
        self.denoising_flow_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, config.latent_dim),
        )
        
        # Learnable alpha if using learned schedule
        if config.alpha_schedule == "learned":
            self.alpha_net = nn.Sequential(
                nn.Linear(config.hidden_dim, config.hidden_dim // 4),
                nn.GELU(),
                nn.Linear(config.hidden_dim // 4, 1),
                nn.Sigmoid(),
            )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stability."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def get_alpha(
        self,
        t: Tensor,
        time_emb: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute interpolation parameter alpha based on schedule.
        
        Args:
            t: Timestep in [0, 1]
            time_emb: Optional time embedding for learned schedule
        Returns:
            Alpha value in [min_alpha, max_alpha]
        """
        config = self.config
        
        if config.alpha_schedule == "linear":
            alpha = t
        elif config.alpha_schedule == "cosine":
            alpha = 0.5 * (1 - torch.cos(math.pi * t))
        elif config.alpha_schedule == "learned" and time_emb is not None:
            alpha = self.alpha_net(time_emb).squeeze(-1)
        else:
            alpha = t
        
        # Scale to [min_alpha, max_alpha]
        alpha = config.min_alpha + alpha * (config.max_alpha - config.min_alpha)
        
        return alpha
    
    def forward(
        self,
        x: Tensor,
        t: Tensor,
        condition: Tensor,
        return_components: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        """
        Predict combined velocity for bi-flow ODE.
        
        Args:
            x: Latent state of shape (B, T, latent_dim)
            t: Timestep in [0, 1] of shape (B,)
            condition: Multi-condition embedding of shape (B, S, condition_dim)
            return_components: If True, return individual flow components
        
        Returns:
            Combined velocity of shape (B, T, latent_dim)
            Optionally: dict with forward_velocity, denoising_velocity, alpha
        """
        B, T, _ = x.shape
        
        # Project input
        h = self.input_proj(x)
        
        # Add positional embedding
        h = h + self.frame_pos_embed[:, :T, :]
        
        # Time embedding
        time_emb = self.time_embed(t)
        
        # Transformer blocks
        for block in self.blocks:
            h = block(h, condition, time_emb)
        
        # Predict flow components
        v_forward = self.forward_flow_head(h)
        v_denoise = self.denoising_flow_head(h)
        
        # Compute alpha
        alpha = self.get_alpha(t, time_emb)
        
        # Expand alpha for broadcasting
        while alpha.dim() < v_forward.dim():
            alpha = alpha.unsqueeze(-1)
        
        # Combined velocity: α * v_forward + (1-α) * v_denoise
        v_combined = alpha * v_forward + (1 - alpha) * v_denoise
        
        if return_components:
            components = {
                "forward_velocity": v_forward,
                "denoising_velocity": v_denoise,
                "alpha": alpha.squeeze(),
            }
            return v_combined, components
        
        return v_combined


class BiFlowODEFunc(nn.Module):
    """ODE function wrapper for torchdiffeq."""
    
    def __init__(
        self,
        velocity_net: BiFlowVelocityNet,
        condition: Tensor,
    ):
        super().__init__()
        self.velocity_net = velocity_net
        self.condition = condition
        self.nfe = 0  # Neural function evaluations counter
    
    def forward(self, t: Tensor, x: Tensor) -> Tensor:
        """
        ODE function: dx/dt = v(x, t, condition)
        
        Args:
            t: Current time (scalar)
            x: Current state of shape (B, T, latent_dim)
        Returns:
            Velocity of shape (B, T, latent_dim)
        """
        self.nfe += 1
        
        # Expand t to batch dimension
        batch_size = x.shape[0]
        t_batch = t.expand(batch_size)
        
        return self.velocity_net(x, t_batch, self.condition)


class BiFlowODE(nn.Module):
    """
    Complete Bi-Flow ODE model for video generation.
    
    Implements the joint ODE as specified in Liu & Ritschel (2025):
    - Forward flow: Direct frame-to-frame mapping
    - Denoising flow: Error correction
    - Joint output: Weighted combination controlled by α
    """
    
    def __init__(self, config: BiFlowConfig):
        super().__init__()
        self.config = config
        self.velocity_net = BiFlowVelocityNet(config)
        
        # Frame encoder/decoder for latent space
        self.frame_encoder = self._build_frame_encoder()
        self.frame_decoder = self._build_frame_decoder()
    
    def _build_frame_encoder(self) -> nn.Module:
        """Build convolutional encoder for frames."""
        config = self.config
        
        return nn.Sequential(
            nn.Conv2d(config.frame_channels, 64, 4, 2, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.GroupNorm(8, 512),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(512 * 16, config.latent_dim),
        )
    
    def _build_frame_decoder(self) -> nn.Module:
        """Build convolutional decoder for frames."""
        config = self.config
        
        class FrameDecoder(nn.Module):
            def __init__(self, latent_dim, frame_channels, frame_height, frame_width):
                super().__init__()
                self.frame_height = frame_height
                self.frame_width = frame_width
                self.net = nn.Sequential(
                    nn.Linear(latent_dim, 512 * 16),
                    nn.Unflatten(1, (512, 4, 4)),
                    nn.ConvTranspose2d(512, 256, 4, 2, 1),
                    nn.GroupNorm(8, 256),
                    nn.GELU(),
                    nn.ConvTranspose2d(256, 128, 4, 2, 1),
                    nn.GroupNorm(8, 128),
                    nn.GELU(),
                    nn.ConvTranspose2d(128, 64, 4, 2, 1),
                    nn.GroupNorm(8, 64),
                    nn.GELU(),
                    nn.ConvTranspose2d(64, frame_channels, 4, 2, 1),
                    nn.Tanh(),
                )
            
            def forward(self, x):
                out = self.net(x)
                # Resize to target dimensions
                out = F.interpolate(out, size=(self.frame_height, self.frame_width), mode='bilinear', align_corners=False)
                return out
        
        return FrameDecoder(config.latent_dim, config.frame_channels, config.frame_height, config.frame_width)
    
    def encode_frames(self, frames: Tensor) -> Tensor:
        """
        Encode video frames to latent space.
        
        Args:
            frames: Video frames of shape (B, T, C, H, W)
        Returns:
            Latent representations of shape (B, T, latent_dim)
        """
        B, T, C, H, W = frames.shape
        frames_flat = rearrange(frames, 'b t c h w -> (b t) c h w')
        latents_flat = self.frame_encoder(frames_flat)
        latents = rearrange(latents_flat, '(b t) d -> b t d', b=B, t=T)
        return latents
    
    def decode_latents(self, latents: Tensor) -> Tensor:
        """
        Decode latents to video frames.
        
        Args:
            latents: Latent representations of shape (B, T, latent_dim)
        Returns:
            Video frames of shape (B, T, C, H, W)
        """
        B, T, D = latents.shape
        latents_flat = rearrange(latents, 'b t d -> (b t) d')
        frames_flat = self.frame_decoder(latents_flat)
        C, H, W = frames_flat.shape[1:]
        frames = rearrange(frames_flat, '(b t) c h w -> b t c h w', b=B, t=T)
        return frames
    
    def solve_ode(
        self,
        x0: Tensor,
        condition: Tensor,
        num_steps: Optional[int] = None,
        solver: Optional[str] = None,
        return_trajectory: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Solve the bi-flow ODE from t=0 to t=1.
        
        Args:
            x0: Initial latent state of shape (B, T, latent_dim)
            condition: Multi-condition embedding of shape (B, S, condition_dim)
            num_steps: Number of ODE solver steps (overrides config)
            solver: ODE solver type (overrides config)
            return_trajectory: If True, return full trajectory
        
        Returns:
            Final latent state of shape (B, T, latent_dim)
            Optionally: Full trajectory of shape (num_steps+1, B, T, latent_dim)
        """
        config = self.config
        num_steps = num_steps or config.num_steps
        solver = solver or config.solver_type
        
        # Create ODE function
        ode_func = BiFlowODEFunc(self.velocity_net, condition)
        
        # Time points for integration
        t = torch.linspace(0, 1, num_steps + 1, device=x0.device)
        
        # Map solver names to torchdiffeq compatible names
        solver_map = {"heun": "heun3", "heun2": "heun2", "heun3": "heun3"}
        solver = solver_map.get(solver, solver)
        
        # Solve ODE
        if solver in ["dopri5", "dopri8", "adaptive_heun"]:
            # Adaptive solvers
            trajectory = odeint(
                ode_func,
                x0,
                t,
                method=solver,
                rtol=config.rtol,
                atol=config.atol,
            )
        else:
            # Fixed-step solvers
            trajectory = odeint(
                ode_func,
                x0,
                t,
                method=solver,
            )
        
        # Get NFE count
        self._last_nfe = ode_func.nfe
        
        if return_trajectory:
            return trajectory[-1], trajectory
        
        return trajectory[-1]
    
    def forward(
        self,
        frames: Tensor,
        condition: Tensor,
        noise_level: Optional[float] = None,
        return_loss_components: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        """
        Forward pass for training.
        
        Args:
            frames: Video frames of shape (B, T, C, H, W)
            condition: Multi-condition embedding of shape (B, S, condition_dim)
            noise_level: Noise injection level (overrides config)
            return_loss_components: If True, return individual loss components
        
        Returns:
            Reconstructed frames of shape (B, T, C, H, W)
            Optionally: Dict with loss components
        """
        config = self.config
        noise_level = noise_level if noise_level is not None else config.noise_injection_level
        
        # Encode frames to latents
        latents = self.encode_frames(frames)
        
        # Add noise for denoising flow training
        noise = torch.randn_like(latents) * noise_level
        noisy_latents = latents + noise
        
        # Solve ODE to denoise/generate
        output_latents = self.solve_ode(noisy_latents, condition)
        
        # Decode to frames
        output_frames = self.decode_latents(output_latents)
        
        if return_loss_components:
            components = {
                "latents": latents,
                "noisy_latents": noisy_latents,
                "output_latents": output_latents,
                "noise": noise,
            }
            return output_frames, components
        
        return output_frames
    
    def generate(
        self,
        initial_frame: Tensor,
        condition: Tensor,
        num_frames: int,
        num_steps: Optional[int] = None,
        solver: Optional[str] = None,
        noise_perturbation: float = 0.1,
    ) -> Tensor:
        """
        Generate video frames autoregressively.
        
        Args:
            initial_frame: Starting frame of shape (B, C, H, W)
            condition: Multi-condition embedding of shape (B, S, condition_dim)
            num_frames: Number of frames to generate
            num_steps: ODE solver steps per frame
            solver: ODE solver type
            noise_perturbation: Small noise added to initial state
        
        Returns:
            Generated frames of shape (B, num_frames, C, H, W)
        """
        B = initial_frame.shape[0]
        device = initial_frame.device
        
        # Encode initial frame
        initial_latent = self.frame_encoder(initial_frame)
        
        # Add small noise perturbation
        initial_latent = initial_latent + torch.randn_like(initial_latent) * noise_perturbation
        
        # Generate frames autoregressively
        generated_frames = [initial_frame.unsqueeze(1)]
        current_latent = initial_latent.unsqueeze(1)  # (B, 1, latent_dim)
        
        for i in range(num_frames - 1):
            # Solve ODE for next frame
            next_latent = self.solve_ode(
                current_latent,
                condition,
                num_steps=num_steps,
                solver=solver,
            )
            
            # Decode to frame
            next_frame = self.decode_latents(next_latent)
            generated_frames.append(next_frame)
            
            # Update for next iteration
            current_latent = next_latent
        
        # Concatenate all frames
        return torch.cat(generated_frames, dim=1)
    
    @property
    def last_nfe(self) -> int:
        """Return the NFE count from last solve_ode call."""
        return getattr(self, '_last_nfe', 0)


class BiFlowLoss(nn.Module):
    """
    Loss function for bi-flow training.
    
    Combines:
    - Reconstruction loss
    - Temporal consistency loss
    - Velocity regularization
    """
    
    def __init__(
        self,
        recon_weight: float = 1.0,
        temporal_weight: float = 0.5,
        velocity_weight: float = 0.1,
        perceptual_weight: float = 0.1,
    ):
        super().__init__()
        self.recon_weight = recon_weight
        self.temporal_weight = temporal_weight
        self.velocity_weight = velocity_weight
        self.perceptual_weight = perceptual_weight
        
        # Perceptual loss (VGG-based) - initialized lazily
        self._perceptual_loss = None
    
    @property
    def perceptual_loss(self):
        """Lazy load perceptual loss."""
        if self._perceptual_loss is None:
            try:
                import lpips
                self._perceptual_loss = lpips.LPIPS(net='vgg')
            except ImportError:
                self._perceptual_loss = None
        return self._perceptual_loss
    
    def reconstruction_loss(
        self,
        pred: Tensor,
        target: Tensor,
    ) -> Tensor:
        """L1 + L2 reconstruction loss."""
        l1_loss = F.l1_loss(pred, target)
        l2_loss = F.mse_loss(pred, target)
        return l1_loss + 0.5 * l2_loss
    
    def temporal_consistency_loss(
        self,
        pred: Tensor,
        target: Tensor,
    ) -> Tensor:
        """
        Temporal consistency loss measuring frame-to-frame smoothness.
        
        Args:
            pred: Predicted frames of shape (B, T, C, H, W)
            target: Target frames of shape (B, T, C, H, W)
        """
        # Frame differences
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        
        # L2 loss on temporal gradients
        return F.mse_loss(pred_diff, target_diff)
    
    def velocity_regularization(
        self,
        velocity: Tensor,
    ) -> Tensor:
        """Regularize velocity magnitude for stability."""
        return torch.mean(velocity ** 2)
    
    def forward(
        self,
        pred_frames: Tensor,
        target_frames: Tensor,
        velocity: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute total loss.
        
        Args:
            pred_frames: Predicted frames of shape (B, T, C, H, W)
            target_frames: Target frames of shape (B, T, C, H, W)
            velocity: Optional velocity tensor for regularization
        
        Returns:
            Total loss (scalar)
            Dict of individual loss components
        """
        losses = {}
        
        # Reconstruction loss
        losses['reconstruction'] = self.reconstruction_loss(pred_frames, target_frames)
        
        # Temporal consistency loss
        losses['temporal'] = self.temporal_consistency_loss(pred_frames, target_frames)
        
        # Velocity regularization
        if velocity is not None:
            losses['velocity'] = self.velocity_regularization(velocity)
        else:
            losses['velocity'] = torch.tensor(0.0, device=pred_frames.device)
        
        # Perceptual loss (optional, compute on subset for efficiency)
        if self.perceptual_loss is not None and self.perceptual_weight > 0:
            B, T, C, H, W = pred_frames.shape
            # Sample frames for perceptual loss
            sample_idx = torch.linspace(0, T-1, min(T, 8)).long()
            pred_sample = pred_frames[:, sample_idx]
            target_sample = target_frames[:, sample_idx]
            
            pred_flat = rearrange(pred_sample, 'b t c h w -> (b t) c h w')
            target_flat = rearrange(target_sample, 'b t c h w -> (b t) c h w')
            
            losses['perceptual'] = self.perceptual_loss(pred_flat, target_flat).mean()
        else:
            losses['perceptual'] = torch.tensor(0.0, device=pred_frames.device)
        
        # Total weighted loss
        total_loss = (
            self.recon_weight * losses['reconstruction'] +
            self.temporal_weight * losses['temporal'] +
            self.velocity_weight * losses['velocity'] +
            self.perceptual_weight * losses['perceptual']
        )
        
        losses['total'] = total_loss
        
        return total_loss, losses
