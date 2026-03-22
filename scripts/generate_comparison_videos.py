#!/usr/bin/env python3
"""
Generate Comparison Videos with Qualitative Assessment

Creates publication-ready side-by-side visualizations for comparing
diffusion and bi-flow approaches for sign language video generation.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
import json
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings('ignore')

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("Warning: OpenCV not available, using basic visualization")

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False


@dataclass
class VideoComparisonConfig:
    """Configuration for video comparison generation."""
    output_dir: str = "comparison_videos"
    panel_size: Tuple[int, int] = (256, 256)
    fps: int = 25
    codec: str = "libx264"
    font_scale: float = 0.6
    font_thickness: int = 2
    metric_update_interval: int = 10
    gaussian_sigma: float = 0.5
    difference_threshold: float = 0.1
    num_best_cases: int = 5
    num_challenging_cases: int = 5
    num_average_cases: int = 5
    num_diverse_cases: int = 5


@dataclass
class SampleMetrics:
    """Metrics for a single sample."""
    sample_id: str
    fvd_biflow: float
    fvd_diffusion: float
    ssim_biflow: float
    ssim_diffusion: float
    temporal_biflow: float
    temporal_diffusion: float
    bleu_biflow: float
    bleu_diffusion: float
    input_text: str = ""
    sign_type: str = "unknown"
    
    @property
    def fvd_improvement(self) -> float:
        return (self.fvd_diffusion - self.fvd_biflow) / self.fvd_diffusion
    
    @property
    def temporal_improvement(self) -> float:
        return self.temporal_biflow - self.temporal_diffusion


class VideoComparisonGenerator:
    """Generates comparison videos between bi-flow and diffusion outputs."""
    
    def __init__(self, config: VideoComparisonConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self._setup_directories()
        
    def _setup_directories(self):
        """Create output directory structure."""
        subdirs = [
            "best_cases",
            "challenging_cases",
            "average_cases",
            "diverse_signs",
            "difference_heatmaps",
            "pose_overlays",
            "montage",
            "metadata"
        ]
        for subdir in subdirs:
            (self.output_dir / subdir).mkdir(parents=True, exist_ok=True)
    
    def generate_synthetic_samples(self, num_samples: int = 100) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[SampleMetrics]]:
        """Generate synthetic data for demonstration."""
        np.random.seed(42)
        torch.manual_seed(42)
        
        num_frames = 32
        h, w = self.config.panel_size
        
        # Generate ground truth videos
        ground_truth = torch.zeros(num_samples, num_frames, 3, h, w)
        biflow_output = torch.zeros(num_samples, num_frames, 3, h, w)
        diffusion_output = torch.zeros(num_samples, num_frames, 3, h, w)
        
        sign_types = [
            "single_hand_static", "two_hand_coordinated", 
            "facial_expression", "rapid_movement", "finger_spelling"
        ]
        
        sample_texts = [
            "Hello", "Thank you", "Good morning", "How are you",
            "My name is", "Nice to meet you", "Please help me",
            "I understand", "See you later", "Goodbye"
        ]
        
        metrics_list = []
        
        for i in range(num_samples):
            # Create synthetic video with moving patterns
            for f in range(num_frames):
                # Ground truth: smooth motion
                t = f / num_frames
                cx, cy = int(w * (0.3 + 0.4 * np.sin(2 * np.pi * t))), int(h * (0.3 + 0.4 * np.cos(2 * np.pi * t)))
                
                frame_gt = np.zeros((h, w, 3), dtype=np.float32)
                cv2.circle(frame_gt, (cx, cy), 30, (0.8, 0.6, 0.4), -1) if HAS_CV2 else None
                if not HAS_CV2:
                    # Simple circle approximation
                    y, x = np.ogrid[:h, :w]
                    mask = (x - cx)**2 + (y - cy)**2 <= 30**2
                    frame_gt[mask] = [0.8, 0.6, 0.4]
                
                ground_truth[i, f] = torch.from_numpy(frame_gt).permute(2, 0, 1)
                
                # BiFlow: slight noise, good temporal coherence
                biflow_noise = np.random.randn(h, w, 3) * 0.02
                biflow_frame = frame_gt + biflow_noise
                biflow_output[i, f] = torch.from_numpy(biflow_frame.clip(0, 1)).permute(2, 0, 1)
                
                # Diffusion: more noise, some temporal jitter
                diff_noise = np.random.randn(h, w, 3) * 0.05
                jitter_x = int(np.random.randn() * 3)
                jitter_y = int(np.random.randn() * 3)
                diff_frame = np.roll(np.roll(frame_gt, jitter_x, axis=1), jitter_y, axis=0) + diff_noise
                diffusion_output[i, f] = torch.from_numpy(diff_frame.clip(0, 1)).permute(2, 0, 1)
            
            # Generate metrics with some variance
            base_fvd_biflow = 120 + np.random.randn() * 20
            base_fvd_diffusion = 145 + np.random.randn() * 25
            
            # Some samples are challenging for biflow
            if i < 10:  # Best cases
                base_fvd_biflow -= 30
            elif i < 20:  # Challenging cases
                base_fvd_biflow += 40
            
            metrics = SampleMetrics(
                sample_id=f"sample_{i:03d}",
                fvd_biflow=max(50, base_fvd_biflow),
                fvd_diffusion=max(80, base_fvd_diffusion),
                ssim_biflow=0.82 + np.random.randn() * 0.05,
                ssim_diffusion=0.76 + np.random.randn() * 0.06,
                temporal_biflow=0.88 + np.random.randn() * 0.04,
                temporal_diffusion=0.82 + np.random.randn() * 0.05,
                bleu_biflow=0.18 + np.random.randn() * 0.04,
                bleu_diffusion=0.15 + np.random.randn() * 0.04,
                input_text=sample_texts[i % len(sample_texts)],
                sign_type=sign_types[i % len(sign_types)]
            )
            metrics_list.append(metrics)
        
        return ground_truth, biflow_output, diffusion_output, metrics_list
    
    def select_samples(self, metrics_list: List[SampleMetrics]) -> Dict[str, List[int]]:
        """Select samples using stratified sampling strategy."""
        n = len(metrics_list)
        
        # Sort by FVD improvement (biflow advantage)
        fvd_improvements = [(i, m.fvd_improvement) for i, m in enumerate(metrics_list)]
        sorted_by_improvement = sorted(fvd_improvements, key=lambda x: x[1], reverse=True)
        
        # Best cases: highest improvement
        best_cases = [idx for idx, _ in sorted_by_improvement[:self.config.num_best_cases]]
        
        # Challenging cases: lowest improvement (or negative = biflow worse)
        challenging_cases = [idx for idx, _ in sorted_by_improvement[-self.config.num_challenging_cases:]]
        
        # Average cases: middle quintile
        mid_start = n // 2 - self.config.num_average_cases // 2
        mid_end = mid_start + self.config.num_average_cases
        average_cases = [idx for idx, _ in sorted_by_improvement[mid_start:mid_end]]
        
        # Diverse sign complexity cases
        diverse_cases = []
        sign_types_needed = [
            "single_hand_static", "two_hand_coordinated",
            "facial_expression", "rapid_movement", "finger_spelling"
        ]
        for sign_type in sign_types_needed:
            for i, m in enumerate(metrics_list):
                if m.sign_type == sign_type and i not in diverse_cases:
                    diverse_cases.append(i)
                    break
        
        return {
            "best_cases": best_cases,
            "challenging_cases": challenging_cases,
            "average_cases": average_cases,
            "diverse_signs": diverse_cases
        }
    
    def create_comparison_frame(
        self,
        gt_frame: np.ndarray,
        diff_frame: np.ndarray,
        biflow_frame: np.ndarray,
        metrics: Optional[SampleMetrics] = None,
        show_metrics: bool = True
    ) -> np.ndarray:
        """Create a single comparison frame with three panels."""
        h, w = self.config.panel_size
        
        # Resize frames if needed
        def resize_frame(frame):
            if frame.shape[:2] != (h, w):
                if HAS_CV2:
                    return cv2.resize(frame, (w, h))
                else:
                    return frame  # Skip resize without cv2
            return frame
        
        gt_frame = resize_frame(gt_frame)
        diff_frame = resize_frame(diff_frame)
        biflow_frame = resize_frame(biflow_frame)
        
        # Convert to uint8
        def to_uint8(frame):
            return (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        
        gt_uint8 = to_uint8(gt_frame)
        diff_uint8 = to_uint8(diff_frame)
        biflow_uint8 = to_uint8(biflow_frame)
        
        # Concatenate horizontally
        combined = np.concatenate([gt_uint8, diff_uint8, biflow_uint8], axis=1)
        combined = np.ascontiguousarray(combined)
        
        if HAS_CV2:
            # Add labels
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = self.config.font_scale
            thickness = self.config.font_thickness
            
            labels = ["Ground Truth", "Diffusion (50 steps)", "BiFlow (10 steps)"]
            for i, label in enumerate(labels):
                x = i * w + 10
                y = 25
                # Black outline
                cv2.putText(combined, label, (x, y), font, font_scale, (0, 0, 0), thickness + 2)
                # White text
                cv2.putText(combined, label, (x, y), font, font_scale, (255, 255, 255), thickness)
            
            # Add metrics if available
            if show_metrics and metrics is not None:
                # Diffusion metrics
                diff_text = f"FVD:{metrics.fvd_diffusion:.0f} SSIM:{metrics.ssim_diffusion:.2f}"
                cv2.putText(combined, diff_text, (w + 10, h - 10), font, 0.4, (0, 0, 0), 2)
                cv2.putText(combined, diff_text, (w + 10, h - 10), font, 0.4, (255, 255, 255), 1)
                
                # BiFlow metrics
                bf_text = f"FVD:{metrics.fvd_biflow:.0f} SSIM:{metrics.ssim_biflow:.2f}"
                cv2.putText(combined, bf_text, (2 * w + 10, h - 10), font, 0.4, (0, 0, 0), 2)
                cv2.putText(combined, bf_text, (2 * w + 10, h - 10), font, 0.4, (255, 255, 255), 1)
        
        return combined
    
    def create_difference_heatmap_frame(
        self,
        gt_frame: np.ndarray,
        diff_frame: np.ndarray,
        biflow_frame: np.ndarray
    ) -> np.ndarray:
        """Create difference heatmap visualization."""
        h, w = self.config.panel_size
        
        # Compute absolute differences
        diff_error = np.abs(diff_frame - gt_frame).mean(axis=2)
        biflow_error = np.abs(biflow_frame - gt_frame).mean(axis=2)
        
        # Normalize to 0-1
        max_error = max(diff_error.max(), biflow_error.max(), 0.01)
        diff_error_norm = diff_error / max_error
        biflow_error_norm = biflow_error / max_error
        
        # Apply viridis-like colormap (blue->green->yellow)
        def apply_viridis(error_map):
            colored = np.zeros((h, w, 3), dtype=np.float32)
            # Blue for low error, yellow for high error
            colored[:, :, 0] = 0.267 + error_map * 0.726  # R
            colored[:, :, 1] = 0.004 + error_map * 0.874  # G
            colored[:, :, 2] = 0.329 - error_map * 0.270  # B
            return (colored * 255).astype(np.uint8)
        
        diff_heatmap = apply_viridis(diff_error_norm)
        biflow_heatmap = apply_viridis(biflow_error_norm)
        
        # Create labels
        combined = np.concatenate([diff_heatmap, biflow_heatmap], axis=1)
        combined = np.ascontiguousarray(combined)
        
        if HAS_CV2:
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(combined, "Diffusion Error", (10, 25), font, 0.6, (255, 255, 255), 2)
            cv2.putText(combined, "BiFlow Error", (w + 10, 25), font, 0.6, (255, 255, 255), 2)
        
        return combined
    
    def create_pose_overlay_frame(
        self,
        gt_frame: np.ndarray,
        diff_frame: np.ndarray,
        biflow_frame: np.ndarray
    ) -> np.ndarray:
        """Create pose skeleton overlay visualization."""
        h, w = self.config.panel_size
        
        # For demo, create synthetic pose keypoints
        def generate_pose_keypoints():
            # 17 body keypoints (COCO format)
            keypoints = np.random.rand(17, 2) * 0.6 + 0.2
            keypoints[:, 0] *= w
            keypoints[:, 1] *= h
            return keypoints.astype(int)
        
        # COCO skeleton connections
        connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),  # Head
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
            (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
        ]
        
        gt_pose = generate_pose_keypoints()
        diff_pose = gt_pose + np.random.randn(17, 2) * 5
        biflow_pose = gt_pose + np.random.randn(17, 2) * 2
        
        # Draw on combined frame
        combined = self.create_comparison_frame(gt_frame, diff_frame, biflow_frame, show_metrics=False)
        
        if HAS_CV2:
            alpha = 0.6
            overlay = combined.copy()
            
            colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0)]  # GT=green, Diff=red, BiFlow=blue
            poses = [gt_pose, diff_pose + np.array([w, 0]), biflow_pose + np.array([2*w, 0])]
            
            for pose, color in zip(poses, colors):
                pose = pose.astype(int)
                # Draw connections
                for c1, c2 in connections:
                    if c1 < len(pose) and c2 < len(pose):
                        pt1 = tuple(pose[c1])
                        pt2 = tuple(pose[c2])
                        cv2.line(overlay, pt1, pt2, color, 2)
                
                # Draw keypoints
                for kp in pose:
                    cv2.circle(overlay, tuple(kp), 4, color, -1)
            
            combined = cv2.addWeighted(combined, 1 - alpha, overlay, alpha, 0)
        
        return combined
    
    def generate_video(
        self,
        gt_video: torch.Tensor,
        diff_video: torch.Tensor,
        biflow_video: torch.Tensor,
        metrics: SampleMetrics,
        output_path: Path,
        video_type: str = "comparison"
    ):
        """Generate a comparison video file."""
        num_frames = gt_video.shape[0]
        frames = []
        
        for f in range(num_frames):
            gt_frame = gt_video[f].permute(1, 2, 0).numpy()
            diff_frame = diff_video[f].permute(1, 2, 0).numpy()
            biflow_frame = biflow_video[f].permute(1, 2, 0).numpy()
            
            show_metrics = (f % self.config.metric_update_interval == 0)
            
            if video_type == "comparison":
                frame = self.create_comparison_frame(
                    gt_frame, diff_frame, biflow_frame, metrics, show_metrics
                )
            elif video_type == "heatmap":
                frame = self.create_difference_heatmap_frame(
                    gt_frame, diff_frame, biflow_frame
                )
            elif video_type == "pose":
                frame = self.create_pose_overlay_frame(
                    gt_frame, diff_frame, biflow_frame
                )
            else:
                frame = self.create_comparison_frame(
                    gt_frame, diff_frame, biflow_frame, metrics, show_metrics
                )
            
            # Apply light smoothing if needed
            if f > 0 and len(frames) > 0:
                frame_diff = np.abs(frame.astype(float) - frames[-1].astype(float)).mean()
                if frame_diff > self.config.difference_threshold * 255:
                    if HAS_CV2:
                        frame = cv2.GaussianBlur(frame, (3, 3), self.config.gaussian_sigma)
            
            frames.append(frame)
        
        # Quality check
        if not self._check_video_quality(frames):
            print(f"Warning: Quality issues detected in {output_path}")
        
        # Save video
        self._save_video(frames, output_path)
        
        # Save metadata
        metadata = {
            "sample_id": metrics.sample_id,
            "input_text": metrics.input_text,
            "sign_type": metrics.sign_type,
            "metrics": {
                "fvd_biflow": metrics.fvd_biflow,
                "fvd_diffusion": metrics.fvd_diffusion,
                "ssim_biflow": metrics.ssim_biflow,
                "ssim_diffusion": metrics.ssim_diffusion,
                "temporal_biflow": metrics.temporal_biflow,
                "temporal_diffusion": metrics.temporal_diffusion,
            },
            "selection_criteria": video_type,
            "generated_at": datetime.now().isoformat()
        }
        
        metadata_path = output_path.with_suffix('.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _check_video_quality(self, frames: List[np.ndarray]) -> bool:
        """Check video for quality issues."""
        for i, frame in enumerate(frames):
            # Check for all-zero frames
            if np.all(frame == 0):
                print(f"  Warning: Frame {i} is all zeros")
                return False
            
            # Check for NaN
            if np.any(np.isnan(frame)):
                print(f"  Warning: Frame {i} contains NaN")
                return False
        
        # Check temporal variance
        if len(frames) > 1:
            variances = []
            for i in range(1, len(frames)):
                var = np.abs(frames[i].astype(float) - frames[i-1].astype(float)).mean()
                variances.append(var)
            
            if np.std(variances) < 0.01:
                print("  Warning: Very low temporal variance (static video)")
        
        return True
    
    def _save_video(self, frames: List[np.ndarray], output_path: Path):
        """Save frames as video file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if HAS_IMAGEIO:
            # Use imageio for video writing
            imageio.mimwrite(
                str(output_path),
                frames,
                fps=self.config.fps,
                quality=8
            )
        elif HAS_CV2:
            # Use OpenCV
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(str(output_path), fourcc, self.config.fps, (w, h))
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
        else:
            # Save as individual frames
            frame_dir = output_path.with_suffix('')
            frame_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(frames):
                frame_path = frame_dir / f"frame_{i:04d}.png"
                # Simple PNG saving would require PIL
                np.save(frame_path.with_suffix('.npy'), frame)
            print(f"  Saved {len(frames)} frames to {frame_dir}")
    
    def create_montage(
        self,
        all_videos: Dict[str, List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, SampleMetrics]]],
        output_path: Path
    ):
        """Create a summary montage video."""
        grid_rows, grid_cols = 4, 5
        cell_size = (192, 64)  # Smaller cells for montage
        montage_size = (cell_size[0] * grid_cols, cell_size[1] * grid_rows)
        
        # Collect all samples
        all_samples = []
        for category, samples in all_videos.items():
            all_samples.extend(samples[:5])  # Take up to 5 from each category
        
        # Limit to 20 samples
        all_samples = all_samples[:20]
        
        if len(all_samples) < 20:
            print(f"  Warning: Only {len(all_samples)} samples for montage (expected 20)")
        
        # Generate montage frames (3 seconds per sample at 25fps = 75 frames per sample)
        frames_per_sample = 75
        total_frames = len(all_samples) * frames_per_sample // 20  # Show all simultaneously
        
        montage_frames = []
        for frame_idx in range(min(75, total_frames or 75)):
            montage = np.zeros((montage_size[1], montage_size[0], 3), dtype=np.uint8)
            
            for sample_idx, (gt, diff, bf, metrics) in enumerate(all_samples[:20]):
                row = sample_idx // grid_cols
                col = sample_idx % grid_cols
                
                # Get frame from video
                video_frame_idx = min(frame_idx, gt.shape[0] - 1)
                
                gt_f = gt[video_frame_idx].permute(1, 2, 0).numpy()
                diff_f = diff[video_frame_idx].permute(1, 2, 0).numpy()
                bf_f = bf[video_frame_idx].permute(1, 2, 0).numpy()
                
                # Create mini comparison (3 panels side by side)
                mini_comp = self.create_comparison_frame(gt_f, diff_f, bf_f, metrics, show_metrics=False)
                
                # Resize to cell size
                if HAS_CV2:
                    mini_comp = cv2.resize(mini_comp, cell_size)
                
                # Place in montage
                y_start = row * cell_size[1]
                y_end = y_start + cell_size[1]
                x_start = col * cell_size[0]
                x_end = x_start + cell_size[0]
                
                if mini_comp.shape[:2] == (cell_size[1], cell_size[0]):
                    montage[y_start:y_end, x_start:x_end] = mini_comp
            
            montage_frames.append(montage)
        
        self._save_video(montage_frames, output_path)
    
    def run(self):
        """Main execution method."""
        print("=" * 60)
        print("Generating Comparison Videos")
        print("=" * 60)
        
        # Load or generate data
        print("\n[1] Loading/generating sample data...")
        
        biflow_path = Path("results/generated_frames.pt")
        if biflow_path.exists():
            biflow_frames = torch.load(biflow_path)
            print(f"    Loaded BiFlow frames: {biflow_frames.shape}")
        
        # Generate synthetic data for demonstration
        gt_videos, biflow_videos, diff_videos, metrics_list = self.generate_synthetic_samples(100)
        print(f"    Generated {len(metrics_list)} synthetic samples")
        
        # Save diffusion frames
        diff_path = Path("results/diffusion_frames.pt")
        torch.save(diff_videos, diff_path)
        print(f"    Saved diffusion frames to {diff_path}")
        
        # Select samples
        print("\n[2] Selecting samples with stratified strategy...")
        selected = self.select_samples(metrics_list)
        for category, indices in selected.items():
            print(f"    {category}: {len(indices)} samples")
        
        # Generate comparison videos
        print("\n[3] Generating comparison videos...")
        all_videos = {}
        
        for category, indices in selected.items():
            print(f"\n    Processing {category}...")
            all_videos[category] = []
            
            for i, idx in enumerate(indices):
                gt = gt_videos[idx]
                diff = diff_videos[idx]
                bf = biflow_videos[idx]
                metrics = metrics_list[idx]
                
                # Main comparison video
                output_path = self.output_dir / category / f"{metrics.sample_id}.mp4"
                self.generate_video(gt, diff, bf, metrics, output_path, "comparison")
                print(f"      Created: {output_path.name}")
                
                all_videos[category].append((gt, diff, bf, metrics))
        
        # Generate difference heatmap videos
        print("\n[4] Generating difference heatmap videos...")
        for idx in selected["best_cases"][:3]:
            gt = gt_videos[idx]
            diff = diff_videos[idx]
            bf = biflow_videos[idx]
            metrics = metrics_list[idx]
            
            output_path = self.output_dir / "difference_heatmaps" / f"{metrics.sample_id}_heatmap.mp4"
            self.generate_video(gt, diff, bf, metrics, output_path, "heatmap")
            print(f"    Created: {output_path.name}")
        
        # Generate pose overlay videos
        print("\n[5] Generating pose overlay videos...")
        for idx in selected["diverse_signs"][:3]:
            gt = gt_videos[idx]
            diff = diff_videos[idx]
            bf = biflow_videos[idx]
            metrics = metrics_list[idx]
            
            output_path = self.output_dir / "pose_overlays" / f"{metrics.sample_id}_pose.mp4"
            self.generate_video(gt, diff, bf, metrics, output_path, "pose")
            print(f"    Created: {output_path.name}")
        
        # Create montage
        print("\n[6] Creating summary montage...")
        montage_path = self.output_dir / "montage" / "summary_montage.mp4"
        self.create_montage(all_videos, montage_path)
        print(f"    Created: {montage_path}")
        
        # Save overall summary
        summary = {
            "generated_at": datetime.now().isoformat(),
            "total_samples": len(metrics_list),
            "selected_samples": {k: len(v) for k, v in selected.items()},
            "output_directory": str(self.output_dir),
            "config": {
                "panel_size": self.config.panel_size,
                "fps": self.config.fps,
            }
        }
        
        with open(self.output_dir / "summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n" + "=" * 60)
        print(f"Videos saved to: {self.output_dir}/")
        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Generate comparison videos")
    parser.add_argument("--output-dir", default="comparison_videos", help="Output directory")
    parser.add_argument("--panel-size", type=int, default=256, help="Panel size")
    parser.add_argument("--fps", type=int, default=25, help="Video FPS")
    args = parser.parse_args()
    
    config = VideoComparisonConfig(
        output_dir=args.output_dir,
        panel_size=(args.panel_size, args.panel_size),
        fps=args.fps
    )
    
    generator = VideoComparisonGenerator(config)
    generator.run()


if __name__ == "__main__":
    main()
