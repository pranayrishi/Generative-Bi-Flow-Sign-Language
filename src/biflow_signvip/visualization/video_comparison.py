"""
Video Comparison Visualization

Create side-by-side video comparisons and frame grids for
qualitative evaluation.
"""

import torch
import numpy as np
from torch import Tensor
from typing import Optional, List, Tuple, Union
from pathlib import Path
import cv2


def create_comparison_video(
    generated_video: Tensor,
    ground_truth_video: Tensor,
    output_path: str,
    baseline_video: Optional[Tensor] = None,
    fps: int = 25,
    labels: Optional[List[str]] = None,
) -> str:
    """
    Create side-by-side comparison video.
    
    Args:
        generated_video: Generated frames (T, C, H, W) or (B, T, C, H, W)
        ground_truth_video: Ground truth frames
        output_path: Output video path
        baseline_video: Optional baseline model output
        fps: Frames per second
        labels: Labels for each video column
    
    Returns:
        Path to saved video
    """
    # Handle batch dimension
    if generated_video.dim() == 5:
        generated_video = generated_video[0]
    if ground_truth_video.dim() == 5:
        ground_truth_video = ground_truth_video[0]
    if baseline_video is not None and baseline_video.dim() == 5:
        baseline_video = baseline_video[0]
    
    # Convert to numpy (T, H, W, C)
    def to_numpy(tensor: Tensor) -> np.ndarray:
        if tensor.shape[1] == 3:  # (T, C, H, W) -> (T, H, W, C)
            tensor = tensor.permute(0, 2, 3, 1)
        frames = tensor.cpu().numpy()
        frames = ((frames + 1) * 127.5).clip(0, 255).astype(np.uint8)
        return frames
    
    gen_frames = to_numpy(generated_video)
    gt_frames = to_numpy(ground_truth_video)
    
    T, H, W, C = gen_frames.shape
    
    # Determine layout
    if baseline_video is not None:
        base_frames = to_numpy(baseline_video)
        num_cols = 3
        videos = [gt_frames, gen_frames, base_frames]
        default_labels = ['Ground Truth', 'Bi-Flow', 'Baseline']
    else:
        num_cols = 2
        videos = [gt_frames, gen_frames]
        default_labels = ['Ground Truth', 'Bi-Flow']
    
    labels = labels or default_labels
    
    # Create output video
    out_width = W * num_cols
    out_height = H + 40  # Extra space for labels
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_width, out_height))
    
    for t in range(T):
        # Create frame with label space
        combined = np.zeros((out_height, out_width, 3), dtype=np.uint8)
        
        # Add video frames
        for i, video in enumerate(videos):
            x_start = i * W
            combined[40:, x_start:x_start+W] = cv2.cvtColor(video[t], cv2.COLOR_RGB2BGR)
            
            # Add label
            cv2.putText(
                combined, labels[i],
                (x_start + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
            )
            
            # Add frame number
            cv2.putText(
                combined, f'Frame {t+1}/{T}',
                (10, out_height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
            )
        
        out.write(combined)
    
    out.release()
    return output_path


def create_side_by_side_frames(
    videos: List[Tensor],
    labels: List[str],
    output_path: str,
    frame_indices: Optional[List[int]] = None,
    num_frames: int = 8,
) -> str:
    """
    Create grid of frames for qualitative comparison.
    
    Args:
        videos: List of video tensors
        labels: Labels for each video
        output_path: Output image path
        frame_indices: Specific frame indices to show
        num_frames: Number of frames to sample if indices not provided
    
    Returns:
        Path to saved image
    """
    import matplotlib.pyplot as plt
    
    # Sample frames
    T = videos[0].shape[1] if videos[0].dim() == 5 else videos[0].shape[0]
    
    if frame_indices is None:
        frame_indices = np.linspace(0, T-1, num_frames).astype(int)
    
    num_videos = len(videos)
    num_cols = len(frame_indices)
    
    fig, axes = plt.subplots(num_videos, num_cols, figsize=(2*num_cols, 2*num_videos))
    
    if num_videos == 1:
        axes = axes.reshape(1, -1)
    if num_cols == 1:
        axes = axes.reshape(-1, 1)
    
    for i, (video, label) in enumerate(zip(videos, labels)):
        if video.dim() == 5:
            video = video[0]
        
        for j, t in enumerate(frame_indices):
            frame = video[t]
            if frame.shape[0] == 3:  # (C, H, W) -> (H, W, C)
                frame = frame.permute(1, 2, 0)
            
            frame = frame.cpu().numpy()
            frame = ((frame + 1) * 0.5).clip(0, 1)
            
            axes[i, j].imshow(frame)
            axes[i, j].axis('off')
            
            if j == 0:
                axes[i, j].set_ylabel(label, fontsize=12)
            if i == 0:
                axes[i, j].set_title(f't={t}', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def create_failure_case_grid(
    failure_examples: List[Tuple[Tensor, Tensor, str]],
    output_path: str,
    title: str = "Failure Case Analysis",
) -> str:
    """
    Create grid showing failure cases with descriptions.
    
    Args:
        failure_examples: List of (generated, ground_truth, description) tuples
        output_path: Output image path
        title: Grid title
    
    Returns:
        Path to saved image
    """
    import matplotlib.pyplot as plt
    
    n_examples = len(failure_examples)
    fig, axes = plt.subplots(n_examples, 3, figsize=(12, 4*n_examples))
    
    if n_examples == 1:
        axes = axes.reshape(1, -1)
    
    for i, (generated, ground_truth, description) in enumerate(failure_examples):
        # Sample middle frame
        if generated.dim() == 4:
            t = generated.shape[0] // 2
            gen_frame = generated[t]
            gt_frame = ground_truth[t]
        else:
            gen_frame = generated
            gt_frame = ground_truth
        
        if gen_frame.shape[0] == 3:
            gen_frame = gen_frame.permute(1, 2, 0)
            gt_frame = gt_frame.permute(1, 2, 0)
        
        gen_frame = ((gen_frame.cpu().numpy() + 1) * 0.5).clip(0, 1)
        gt_frame = ((gt_frame.cpu().numpy() + 1) * 0.5).clip(0, 1)
        
        # Compute difference
        diff = np.abs(gen_frame - gt_frame)
        
        axes[i, 0].imshow(gt_frame)
        axes[i, 0].set_title('Ground Truth')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(gen_frame)
        axes[i, 1].set_title('Generated')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(diff, cmap='hot')
        axes[i, 2].set_title(f'Error\n{description}')
        axes[i, 2].axis('off')
    
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def create_cherry_picked_grid(
    best_examples: List[Tuple[Tensor, Tensor, float]],
    output_path: str,
    title: str = "Best Generation Examples",
    metric_name: str = "Score",
) -> str:
    """
    Create grid showing best generation examples.
    
    Args:
        best_examples: List of (generated, ground_truth, score) tuples
        output_path: Output image path
        title: Grid title
        metric_name: Name of the quality metric
    
    Returns:
        Path to saved image
    """
    import matplotlib.pyplot as plt
    
    n_examples = len(best_examples)
    fig, axes = plt.subplots(n_examples, 2, figsize=(8, 4*n_examples))
    
    if n_examples == 1:
        axes = axes.reshape(1, -1)
    
    for i, (generated, ground_truth, score) in enumerate(best_examples):
        # Sample middle frame
        if generated.dim() == 4:
            t = generated.shape[0] // 2
            gen_frame = generated[t]
            gt_frame = ground_truth[t]
        else:
            gen_frame = generated
            gt_frame = ground_truth
        
        if gen_frame.shape[0] == 3:
            gen_frame = gen_frame.permute(1, 2, 0)
            gt_frame = gt_frame.permute(1, 2, 0)
        
        gen_frame = ((gen_frame.cpu().numpy() + 1) * 0.5).clip(0, 1)
        gt_frame = ((gt_frame.cpu().numpy() + 1) * 0.5).clip(0, 1)
        
        axes[i, 0].imshow(gt_frame)
        axes[i, 0].set_title('Ground Truth')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(gen_frame)
        axes[i, 1].set_title(f'Generated ({metric_name}: {score:.3f})')
        axes[i, 1].axis('off')
    
    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path
