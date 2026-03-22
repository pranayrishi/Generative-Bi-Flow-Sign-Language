"""
Attention Map Visualization

Visualize which conditioning tokens influence each generated frame.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Optional, List, Tuple
import torch
from torch import Tensor


def visualize_attention_maps(
    attention_weights: Tensor,
    frame_indices: Optional[List[int]] = None,
    condition_labels: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    title: str = "Cross-Attention Weights",
) -> plt.Figure:
    """
    Visualize cross-attention weights between frames and conditions.
    
    Args:
        attention_weights: Attention weights of shape (T, S) or (B, H, T, S)
        frame_indices: Specific frame indices to show
        condition_labels: Labels for condition tokens
        output_path: Optional path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    if isinstance(attention_weights, Tensor):
        attention_weights = attention_weights.cpu().numpy()
    
    # Handle multi-head attention
    if attention_weights.ndim == 4:
        # Average over batch and heads
        attention_weights = attention_weights.mean(axis=(0, 1))
    elif attention_weights.ndim == 3:
        # Average over heads
        attention_weights = attention_weights.mean(axis=0)
    
    T, S = attention_weights.shape
    
    # Sample frames if too many
    if frame_indices is None:
        if T > 16:
            frame_indices = np.linspace(0, T-1, 16).astype(int)
        else:
            frame_indices = list(range(T))
    
    attention_subset = attention_weights[frame_indices, :]
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    im = ax.imshow(attention_subset, aspect='auto', cmap='viridis')
    
    # Set labels
    ax.set_xlabel('Condition Token Index', fontsize=12)
    ax.set_ylabel('Frame Index', fontsize=12)
    
    # Y-axis labels (frame indices)
    ax.set_yticks(range(len(frame_indices)))
    ax.set_yticklabels([f't={i}' for i in frame_indices])
    
    # X-axis labels (condition tokens)
    if condition_labels:
        if len(condition_labels) <= 20:
            ax.set_xticks(range(len(condition_labels)))
            ax.set_xticklabels(condition_labels, rotation=45, ha='right', fontsize=8)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Attention Weight', fontsize=10)
    
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_attention_animation(
    attention_weights: Tensor,
    frames: Tensor,
    output_path: str,
    fps: int = 10,
    title: str = "Attention Over Time",
) -> str:
    """
    Create animation showing attention weights evolving over time.
    
    Args:
        attention_weights: Attention weights of shape (T, S)
        frames: Video frames of shape (T, C, H, W)
        output_path: Output video path
        fps: Frames per second
        title: Animation title
    
    Returns:
        Path to saved animation
    """
    if isinstance(attention_weights, Tensor):
        attention_weights = attention_weights.cpu().numpy()
    if isinstance(frames, Tensor):
        frames = frames.cpu().numpy()
    
    # Handle batch dimension
    if attention_weights.ndim > 2:
        attention_weights = attention_weights.mean(axis=tuple(range(attention_weights.ndim - 2)))
    
    T, S = attention_weights.shape
    
    # Prepare frames
    if frames.shape[1] == 3:  # (T, C, H, W)
        frames = np.transpose(frames, (0, 2, 3, 1))
    frames = ((frames + 1) * 0.5).clip(0, 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    def init():
        axes[0].set_title('Generated Frame')
        axes[1].set_title('Attention Distribution')
        return []
    
    def animate(t):
        axes[0].clear()
        axes[1].clear()
        
        # Show frame
        axes[0].imshow(frames[t])
        axes[0].set_title(f'Frame {t+1}/{T}')
        axes[0].axis('off')
        
        # Show attention
        axes[1].bar(range(S), attention_weights[t], color='steelblue', alpha=0.7)
        axes[1].set_xlabel('Condition Token')
        axes[1].set_ylabel('Attention Weight')
        axes[1].set_title(f'Attention at Frame {t+1}')
        axes[1].set_ylim(0, attention_weights.max() * 1.1)
        
        fig.suptitle(title, fontsize=14)
        return []
    
    anim = FuncAnimation(fig, animate, init_func=init,
                        frames=T, interval=1000/fps, blit=True)
    
    anim.save(output_path, writer='ffmpeg', fps=fps)
    plt.close()
    
    return output_path


def visualize_layer_attention(
    layer_attentions: List[Tensor],
    output_path: Optional[str] = None,
    title: str = "Layer-wise Attention Patterns",
) -> plt.Figure:
    """
    Visualize attention patterns across different transformer layers.
    
    Args:
        layer_attentions: List of attention tensors, one per layer
        output_path: Optional path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    n_layers = len(layer_attentions)
    
    fig, axes = plt.subplots(2, (n_layers + 1) // 2, figsize=(4*((n_layers+1)//2), 8))
    axes = axes.flatten()
    
    for i, attn in enumerate(layer_attentions):
        if isinstance(attn, Tensor):
            attn = attn.cpu().numpy()
        
        # Average over batch and heads if needed
        while attn.ndim > 2:
            attn = attn.mean(axis=0)
        
        im = axes[i].imshow(attn, aspect='auto', cmap='viridis')
        axes[i].set_title(f'Layer {i+1}', fontsize=11)
        axes[i].set_xlabel('Key')
        axes[i].set_ylabel('Query')
        plt.colorbar(im, ax=axes[i], fraction=0.046)
    
    # Hide unused axes
    for i in range(n_layers, len(axes)):
        axes[i].set_visible(False)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_attention_heatmap_grid(
    attention_maps: List[Tensor],
    frame_images: Tensor,
    output_path: Optional[str] = None,
    title: str = "Attention Heatmap Overlay",
) -> plt.Figure:
    """
    Create grid showing attention heatmaps overlaid on frames.
    
    Args:
        attention_maps: List of attention tensors
        frame_images: Video frames
        output_path: Optional path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    n_frames = min(len(attention_maps), 8)
    
    fig, axes = plt.subplots(2, n_frames, figsize=(2.5*n_frames, 5))
    
    for i in range(n_frames):
        frame = frame_images[i]
        attn = attention_maps[i]
        
        if isinstance(frame, Tensor):
            frame = frame.cpu().numpy()
        if isinstance(attn, Tensor):
            attn = attn.cpu().numpy()
        
        if frame.shape[0] == 3:
            frame = np.transpose(frame, (1, 2, 0))
        frame = ((frame + 1) * 0.5).clip(0, 1)
        
        # Reshape attention to spatial if needed
        if attn.ndim == 1:
            side = int(np.sqrt(len(attn)))
            if side * side == len(attn):
                attn = attn.reshape(side, side)
            else:
                attn = attn.reshape(1, -1)
        
        # Show original frame
        axes[0, i].imshow(frame)
        axes[0, i].set_title(f't={i}', fontsize=10)
        axes[0, i].axis('off')
        
        # Show attention overlay
        axes[1, i].imshow(frame)
        
        # Resize attention to frame size
        from scipy.ndimage import zoom
        h, w = frame.shape[:2]
        attn_resized = zoom(attn, (h/attn.shape[0], w/attn.shape[1]))
        
        axes[1, i].imshow(attn_resized, alpha=0.6, cmap='hot')
        axes[1, i].axis('off')
    
    axes[0, 0].set_ylabel('Frame', fontsize=11)
    axes[1, 0].set_ylabel('+ Attention', fontsize=11)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig
