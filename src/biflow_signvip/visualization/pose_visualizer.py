"""
Pose Visualization Tools

Visualize pose sequences, joint trajectories, and smoothness curves
for sign language motion analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Optional, List, Tuple, Dict
from pathlib import Path
import torch
from torch import Tensor


# OpenPose body keypoint connections
BODY_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Right arm
    (1, 5), (5, 6), (6, 7),  # Left arm
    (1, 8), (8, 9), (9, 10),  # Right leg
    (1, 11), (11, 12), (12, 13),  # Left leg
    (0, 14), (14, 16),  # Right eye
    (0, 15), (15, 17),  # Left eye
    (1, 18),  # Torso
]

# Hand keypoint connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
]


def visualize_pose_sequence(
    poses: Tensor,
    output_path: str,
    fps: int = 25,
    connections: Optional[List[Tuple[int, int]]] = None,
    title: str = "Pose Sequence",
) -> str:
    """
    Create animation of pose sequence.
    
    Args:
        poses: Pose keypoints of shape (T, num_joints, 2) or (T, num_joints, 3)
        output_path: Output video/gif path
        fps: Frames per second
        connections: Joint connections to draw
        title: Animation title
    
    Returns:
        Path to saved animation
    """
    if isinstance(poses, Tensor):
        poses = poses.cpu().numpy()
    
    T, num_joints, dim = poses.shape
    connections = connections or BODY_CONNECTIONS
    
    # Filter valid connections
    valid_connections = [(i, j) for i, j in connections 
                        if i < num_joints and j < num_joints]
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    def init():
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect('equal')
        ax.set_title(title)
        return []
    
    def animate(t):
        ax.clear()
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect('equal')
        ax.set_title(f'{title} - Frame {t+1}/{T}')
        
        pose = poses[t]
        
        # Draw connections
        for i, j in valid_connections:
            ax.plot([pose[i, 0], pose[j, 0]], 
                   [pose[i, 1], pose[j, 1]], 
                   'b-', linewidth=2, alpha=0.7)
        
        # Draw joints
        ax.scatter(pose[:, 0], pose[:, 1], c='red', s=50, zorder=5)
        
        return []
    
    anim = FuncAnimation(fig, animate, init_func=init, 
                        frames=T, interval=1000/fps, blit=True)
    
    if output_path.endswith('.gif'):
        anim.save(output_path, writer='pillow', fps=fps)
    else:
        anim.save(output_path, writer='ffmpeg', fps=fps)
    
    plt.close()
    return output_path


def plot_joint_trajectories(
    poses: Tensor,
    joint_indices: List[int],
    output_path: Optional[str] = None,
    joint_names: Optional[List[str]] = None,
    title: str = "Joint Trajectories",
) -> plt.Figure:
    """
    Plot trajectories of specific joints over time.
    
    Args:
        poses: Pose keypoints of shape (T, num_joints, 2/3)
        joint_indices: Indices of joints to plot
        output_path: Optional path to save figure
        joint_names: Names for each joint
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    if isinstance(poses, Tensor):
        poses = poses.cpu().numpy()
    
    T = poses.shape[0]
    times = np.arange(T)
    
    n_joints = len(joint_indices)
    fig, axes = plt.subplots(n_joints, 2, figsize=(12, 3*n_joints))
    
    if n_joints == 1:
        axes = axes.reshape(1, -1)
    
    colors = plt.cm.tab10(np.linspace(0, 1, n_joints))
    
    for i, joint_idx in enumerate(joint_indices):
        name = joint_names[i] if joint_names else f'Joint {joint_idx}'
        
        trajectory = poses[:, joint_idx, :]
        
        # X coordinate
        axes[i, 0].plot(times, trajectory[:, 0], color=colors[i], linewidth=2)
        axes[i, 0].set_ylabel(f'{name}\nX', fontsize=10)
        axes[i, 0].grid(True, alpha=0.3)
        
        # Y coordinate
        axes[i, 1].plot(times, trajectory[:, 1], color=colors[i], linewidth=2)
        axes[i, 1].set_ylabel('Y', fontsize=10)
        axes[i, 1].grid(True, alpha=0.3)
        
        if i == n_joints - 1:
            axes[i, 0].set_xlabel('Frame', fontsize=12)
            axes[i, 1].set_xlabel('Frame', fontsize=12)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_smoothness_curves(
    poses: Tensor,
    output_path: Optional[str] = None,
    title: str = "Motion Smoothness Analysis",
) -> plt.Figure:
    """
    Create plots showing velocity, acceleration, and jerk profiles.
    
    Args:
        poses: Pose keypoints of shape (T, num_joints, dim)
        output_path: Optional path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    if isinstance(poses, Tensor):
        poses = poses.cpu().numpy()
    
    T, num_joints, dim = poses.shape
    
    # Compute derivatives
    velocity = np.diff(poses, axis=0)
    acceleration = np.diff(velocity, axis=0)
    jerk = np.diff(acceleration, axis=0)
    
    # Compute magnitudes (average across joints and dimensions)
    vel_mag = np.sqrt((velocity ** 2).sum(axis=-1)).mean(axis=-1)
    acc_mag = np.sqrt((acceleration ** 2).sum(axis=-1)).mean(axis=-1)
    jerk_mag = np.sqrt((jerk ** 2).sum(axis=-1)).mean(axis=-1)
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Velocity
    axes[0].plot(vel_mag, 'b-', linewidth=2, label='Velocity')
    axes[0].fill_between(range(len(vel_mag)), vel_mag, alpha=0.3)
    axes[0].set_ylabel('Velocity Magnitude', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Acceleration
    axes[1].plot(acc_mag, 'g-', linewidth=2, label='Acceleration')
    axes[1].fill_between(range(len(acc_mag)), acc_mag, alpha=0.3, color='green')
    axes[1].set_ylabel('Acceleration Magnitude', fontsize=12)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Jerk (smoothness indicator)
    axes[2].plot(jerk_mag, 'r-', linewidth=2, label='Jerk')
    axes[2].fill_between(range(len(jerk_mag)), jerk_mag, alpha=0.3, color='red')
    axes[2].set_ylabel('Jerk Magnitude', fontsize=12)
    axes[2].set_xlabel('Frame', fontsize=12)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    # Add statistics
    stats_text = (
        f'Mean Velocity: {vel_mag.mean():.4f}\n'
        f'Mean Acceleration: {acc_mag.mean():.4f}\n'
        f'Mean Jerk: {jerk_mag.mean():.4f} (lower = smoother)'
    )
    fig.text(0.98, 0.02, stats_text, fontsize=10, 
             ha='right', va='bottom', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def compare_pose_smoothness(
    poses_list: List[Tensor],
    labels: List[str],
    output_path: Optional[str] = None,
    title: str = "Motion Smoothness Comparison",
) -> plt.Figure:
    """
    Compare smoothness metrics between multiple pose sequences.
    
    Args:
        poses_list: List of pose tensors
        labels: Labels for each sequence
        output_path: Optional path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(poses_list)))
    
    for i, (poses, label) in enumerate(zip(poses_list, labels)):
        if isinstance(poses, Tensor):
            poses = poses.cpu().numpy()
        
        velocity = np.diff(poses, axis=0)
        acceleration = np.diff(velocity, axis=0)
        jerk = np.diff(acceleration, axis=0)
        
        vel_mag = np.sqrt((velocity ** 2).sum(axis=-1)).mean(axis=-1)
        acc_mag = np.sqrt((acceleration ** 2).sum(axis=-1)).mean(axis=-1)
        jerk_mag = np.sqrt((jerk ** 2).sum(axis=-1)).mean(axis=-1)
        
        axes[0].plot(vel_mag, color=colors[i], linewidth=2, label=label, alpha=0.8)
        axes[1].plot(acc_mag, color=colors[i], linewidth=2, label=label, alpha=0.8)
        axes[2].plot(jerk_mag, color=colors[i], linewidth=2, label=label, alpha=0.8)
    
    axes[0].set_title('Velocity')
    axes[0].set_xlabel('Frame')
    axes[0].set_ylabel('Magnitude')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title('Acceleration')
    axes[1].set_xlabel('Frame')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].set_title('Jerk (Smoothness)')
    axes[2].set_xlabel('Frame')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def visualize_hand_detail(
    left_hand: Tensor,
    right_hand: Tensor,
    output_path: Optional[str] = None,
    frame_idx: int = 0,
    title: str = "Hand Detail Visualization",
) -> plt.Figure:
    """
    Detailed visualization of hand poses.
    
    Args:
        left_hand: Left hand keypoints (T, 21, 3) or (21, 3)
        right_hand: Right hand keypoints (T, 21, 3) or (21, 3)
        output_path: Optional path to save figure
        frame_idx: Frame index to visualize (if temporal)
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    if isinstance(left_hand, Tensor):
        left_hand = left_hand.cpu().numpy()
    if isinstance(right_hand, Tensor):
        right_hand = right_hand.cpu().numpy()
    
    # Handle temporal dimension
    if left_hand.ndim == 3:
        left_hand = left_hand[frame_idx]
    if right_hand.ndim == 3:
        right_hand = right_hand[frame_idx]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    for ax, hand, name in [(axes[0], left_hand, 'Left Hand'), 
                           (axes[1], right_hand, 'Right Hand')]:
        # Draw connections
        for i, j in HAND_CONNECTIONS:
            if i < len(hand) and j < len(hand):
                ax.plot([hand[i, 0], hand[j, 0]], 
                       [hand[i, 1], hand[j, 1]], 
                       'b-', linewidth=2, alpha=0.7)
        
        # Draw joints with color gradient (fingertip to palm)
        colors = plt.cm.viridis(np.linspace(0, 1, len(hand)))
        ax.scatter(hand[:, 0], hand[:, 1], c=colors, s=100, zorder=5)
        
        # Label fingertips
        fingertip_indices = [4, 8, 12, 16, 20]
        fingertip_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
        
        for idx, finger_name in zip(fingertip_indices, fingertip_names):
            if idx < len(hand):
                ax.annotate(finger_name, hand[idx, :2], 
                           textcoords="offset points", xytext=(5, 5), fontsize=8)
        
        ax.set_title(name, fontsize=12)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig
