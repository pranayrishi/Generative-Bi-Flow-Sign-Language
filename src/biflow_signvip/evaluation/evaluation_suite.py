"""
Comprehensive Evaluation Suite

Orchestrates all evaluation metrics and produces comprehensive reports
for comparing bi-flow vs diffusion approaches.
"""

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
from datetime import datetime
from collections import defaultdict
import numpy as np

from biflow_signvip.evaluation.metrics import (
    SemanticMetrics,
    VideoQualityMetrics,
    TemporalCoherenceMetrics,
    EfficiencyMetrics,
)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation suite."""
    # Metrics to compute
    compute_semantic: bool = True
    compute_video_quality: bool = True
    compute_temporal: bool = True
    compute_efficiency: bool = True
    
    # Evaluation settings
    batch_size: int = 8
    num_samples: Optional[int] = None  # None = use all
    num_workers: int = 4
    
    # Output settings
    output_dir: str = "evaluation_results"
    save_predictions: bool = True
    save_visualizations: bool = True
    
    # Comparison settings
    compare_with_baseline: bool = True
    baseline_model_path: Optional[str] = None
    
    # Device
    device: str = "cuda"


class EvaluationSuite:
    """
    Comprehensive evaluation suite for sign language video generation.
    
    Evaluates:
    - Semantic fidelity (BLEU, ROUGE, METEOR)
    - Video quality (FVD, FID, LPIPS, PSNR, SSIM)
    - Temporal coherence (flow, pose, hand smoothness)
    - Efficiency (FPS, NFE, memory, FLOPs)
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[EvaluationConfig] = None,
        baseline_model: Optional[nn.Module] = None,
    ):
        self.model = model
        self.config = config or EvaluationConfig()
        self.baseline_model = baseline_model
        
        self.device = self.config.device
        self.model.to(self.device).eval()
        if baseline_model:
            self.baseline_model.to(self.device).eval()
        
        # Initialize metric modules
        self.semantic_metrics = SemanticMetrics(device=self.device)
        self.video_quality_metrics = VideoQualityMetrics(device=self.device)
        self.temporal_metrics = TemporalCoherenceMetrics(device=self.device)
        self.efficiency_metrics = EfficiencyMetrics(device=self.device)
        
        # Output directory
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.results = defaultdict(list)
        self.baseline_results = defaultdict(list)
    
    @torch.no_grad()
    def generate_samples(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        num_samples: Optional[int] = None,
    ) -> Tuple[List[Tensor], List[Tensor], List[str]]:
        """
        Generate video samples from model.
        
        Args:
            model: Model to generate from
            dataloader: DataLoader with test data
            num_samples: Max samples to generate
        
        Returns:
            generated_videos: List of generated video tensors
            ground_truth_videos: List of ground truth tensors
            texts: List of input texts
        """
        generated_videos = []
        ground_truth_videos = []
        texts = []
        
        total = 0
        for batch in dataloader:
            if num_samples and total >= num_samples:
                break
            
            # Move to device
            batch = {k: v.to(self.device) if torch.is_tensor(v) else v 
                    for k, v in batch.items()}
            
            # Generate
            if hasattr(model, 'generate_from_text'):
                # Full pipeline
                output, _ = model.generate_from_text(
                    input_ids=batch['input_ids'],
                    initial_frame=batch['initial_frame'],
                    attention_mask=batch.get('attention_mask'),
                )
            elif hasattr(model, 'generate'):
                output = model.generate(
                    initial_frame=batch['initial_frame'],
                    condition=batch.get('conditions'),
                    num_frames=batch.get('num_frames', 64),
                )
            else:
                output = model(batch)
            
            generated_videos.append(output.cpu())
            
            if 'frames' in batch:
                ground_truth_videos.append(batch['frames'].cpu())
            
            if 'text' in batch:
                texts.extend(batch['text'])
            
            total += output.shape[0]
        
        return generated_videos, ground_truth_videos, texts
    
    def evaluate_semantic(
        self,
        generated_videos: List[Tensor],
        ground_truth_texts: List[str],
    ) -> Dict[str, float]:
        """Evaluate semantic fidelity metrics."""
        all_videos = torch.cat(generated_videos, dim=0)
        return self.semantic_metrics.compute_all(all_videos, ground_truth_texts)
    
    def evaluate_video_quality(
        self,
        generated_videos: List[Tensor],
        ground_truth_videos: List[Tensor],
    ) -> Dict[str, float]:
        """Evaluate video quality metrics."""
        gen_all = torch.cat(generated_videos, dim=0)
        gt_all = torch.cat(ground_truth_videos, dim=0)
        return self.video_quality_metrics.compute_all(gt_all, gen_all)
    
    def evaluate_temporal(
        self,
        generated_videos: List[Tensor],
        ground_truth_videos: Optional[List[Tensor]] = None,
        poses: Optional[List[Tensor]] = None,
        hand_keypoints: Optional[List[Tensor]] = None,
    ) -> Dict[str, float]:
        """Evaluate temporal coherence metrics."""
        gen_all = torch.cat(generated_videos, dim=0)
        gt_all = torch.cat(ground_truth_videos, dim=0) if ground_truth_videos else None
        poses_all = torch.cat(poses, dim=0) if poses else None
        hands_all = torch.cat(hand_keypoints, dim=0) if hand_keypoints else None
        
        return self.temporal_metrics.compute_all(
            gen_all, gt_all, poses_all, hands_all
        )
    
    def evaluate_efficiency(
        self,
        model: nn.Module,
        sample_batch: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """Evaluate efficiency metrics."""
        return self.efficiency_metrics.compute_all(model, sample_batch)
    
    def run_evaluation(
        self,
        test_dataloader: DataLoader,
        include_baseline: bool = True,
    ) -> Dict[str, Any]:
        """
        Run full evaluation suite.
        
        Args:
            test_dataloader: DataLoader for test set
            include_baseline: Whether to also evaluate baseline model
        
        Returns:
            Complete evaluation results
        """
        results = {
            'timestamp': datetime.now().isoformat(),
            'config': vars(self.config),
            'biflow': {},
            'baseline': {},
            'comparison': {},
        }
        
        print("Generating samples from bi-flow model...")
        gen_videos, gt_videos, texts = self.generate_samples(
            self.model, test_dataloader, self.config.num_samples
        )
        
        # Get sample batch for efficiency metrics
        sample_batch = next(iter(test_dataloader))
        sample_batch = {k: v.to(self.device) if torch.is_tensor(v) else v 
                       for k, v in sample_batch.items()}
        
        # Evaluate bi-flow model
        print("Evaluating bi-flow model...")
        
        if self.config.compute_semantic and texts:
            print("  Computing semantic metrics...")
            results['biflow']['semantic'] = self.evaluate_semantic(gen_videos, texts)
        
        if self.config.compute_video_quality and gt_videos:
            print("  Computing video quality metrics...")
            results['biflow']['video_quality'] = self.evaluate_video_quality(gen_videos, gt_videos)
        
        if self.config.compute_temporal:
            print("  Computing temporal coherence metrics...")
            results['biflow']['temporal'] = self.evaluate_temporal(gen_videos, gt_videos)
        
        if self.config.compute_efficiency:
            print("  Computing efficiency metrics...")
            results['biflow']['efficiency'] = self.evaluate_efficiency(self.model, sample_batch)
        
        # Evaluate baseline if provided
        if include_baseline and self.baseline_model is not None:
            print("\nGenerating samples from baseline model...")
            baseline_gen, _, _ = self.generate_samples(
                self.baseline_model, test_dataloader, self.config.num_samples
            )
            
            print("Evaluating baseline model...")
            
            if self.config.compute_semantic and texts:
                results['baseline']['semantic'] = self.evaluate_semantic(baseline_gen, texts)
            
            if self.config.compute_video_quality and gt_videos:
                results['baseline']['video_quality'] = self.evaluate_video_quality(baseline_gen, gt_videos)
            
            if self.config.compute_temporal:
                results['baseline']['temporal'] = self.evaluate_temporal(baseline_gen, gt_videos)
            
            if self.config.compute_efficiency:
                results['baseline']['efficiency'] = self.evaluate_efficiency(
                    self.baseline_model, sample_batch
                )
            
            # Compute comparison
            results['comparison'] = self._compute_comparison(
                results['biflow'], results['baseline']
            )
        
        # Save results
        self._save_results(results)
        
        # Generate visualizations
        if self.config.save_visualizations:
            self._generate_visualizations(results, gen_videos, gt_videos)
        
        return results
    
    def _compute_comparison(
        self,
        biflow_results: Dict,
        baseline_results: Dict,
    ) -> Dict[str, Any]:
        """Compute comparison metrics between bi-flow and baseline."""
        comparison = {}
        
        for category in ['semantic', 'video_quality', 'temporal', 'efficiency']:
            if category in biflow_results and category in baseline_results:
                comparison[category] = {}
                
                for metric in biflow_results[category]:
                    biflow_val = biflow_results[category][metric]
                    baseline_val = baseline_results[category].get(metric, 0)
                    
                    # Compute difference and percentage change
                    diff = biflow_val - baseline_val
                    pct_change = (diff / (baseline_val + 1e-8)) * 100
                    
                    comparison[category][metric] = {
                        'biflow': biflow_val,
                        'baseline': baseline_val,
                        'difference': diff,
                        'percent_change': pct_change,
                        'biflow_better': self._is_improvement(metric, diff),
                    }
        
        return comparison
    
    def _is_improvement(self, metric: str, difference: float) -> bool:
        """Determine if difference represents an improvement."""
        # Metrics where lower is better
        lower_better = ['fvd', 'fid', 'lpips', 'inference_time', 'nfe', 
                       'memory_allocated_mb', 'pose_jerk_mean']
        
        if any(m in metric.lower() for m in lower_better):
            return difference < 0
        return difference > 0
    
    def _save_results(self, results: Dict):
        """Save evaluation results to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results
        json_path = self.output_dir / f"evaluation_{timestamp}.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nResults saved to {json_path}")
    
    def _generate_visualizations(
        self,
        results: Dict,
        generated_videos: List[Tensor],
        ground_truth_videos: Optional[List[Tensor]],
    ):
        """Generate visualization outputs."""
        # Import visualization utilities
        try:
            from biflow_signvip.visualization import (
                create_comparison_video,
                create_metrics_radar_chart,
                create_temporal_plot,
            )
            
            vis_dir = self.output_dir / "visualizations"
            vis_dir.mkdir(exist_ok=True)
            
            # Create comparison videos
            if ground_truth_videos:
                create_comparison_video(
                    generated_videos[0],
                    ground_truth_videos[0],
                    vis_dir / "comparison.mp4",
                )
            
            # Create metrics radar chart
            if 'comparison' in results:
                create_metrics_radar_chart(
                    results['comparison'],
                    vis_dir / "metrics_radar.png",
                )
        except ImportError:
            print("Visualization utilities not available, skipping visualizations")
    
    def run_cross_dataset_evaluation(
        self,
        datasets: Dict[str, DataLoader],
    ) -> Dict[str, Dict]:
        """
        Run evaluation across multiple datasets.
        
        Args:
            datasets: Dict mapping dataset name to DataLoader
        
        Returns:
            Results for each dataset
        """
        all_results = {}
        
        for name, dataloader in datasets.items():
            print(f"\n{'='*50}")
            print(f"Evaluating on {name}")
            print('='*50)
            
            all_results[name] = self.run_evaluation(
                dataloader,
                include_baseline=self.baseline_model is not None,
            )
        
        # Compute cross-dataset statistics
        all_results['cross_dataset_summary'] = self._compute_cross_dataset_summary(all_results)
        
        return all_results
    
    def _compute_cross_dataset_summary(
        self,
        all_results: Dict[str, Dict],
    ) -> Dict[str, Any]:
        """Compute summary statistics across datasets."""
        summary = {}
        
        # Aggregate metrics across datasets
        for dataset_name, results in all_results.items():
            if dataset_name == 'cross_dataset_summary':
                continue
            
            for model_type in ['biflow', 'baseline']:
                if model_type not in results:
                    continue
                
                if model_type not in summary:
                    summary[model_type] = defaultdict(list)
                
                for category, metrics in results[model_type].items():
                    for metric, value in metrics.items():
                        summary[model_type][f"{category}/{metric}"].append(value)
        
        # Compute mean and std
        for model_type in summary:
            for metric in list(summary[model_type].keys()):
                values = summary[model_type][metric]
                summary[model_type][metric] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                }
        
        return dict(summary)
    
    def generate_report(
        self,
        results: Dict,
        output_path: Optional[str] = None,
    ) -> str:
        """
        Generate a formatted evaluation report.
        
        Args:
            results: Evaluation results
            output_path: Optional path to save report
        
        Returns:
            Formatted report string
        """
        lines = []
        lines.append("=" * 80)
        lines.append("BIFLOW-SIGNVIP EVALUATION REPORT")
        lines.append("=" * 80)
        lines.append(f"Generated: {results.get('timestamp', datetime.now().isoformat())}")
        lines.append("")
        
        # Bi-flow results
        if 'biflow' in results:
            lines.append("-" * 40)
            lines.append("BI-FLOW MODEL RESULTS")
            lines.append("-" * 40)
            
            for category, metrics in results['biflow'].items():
                lines.append(f"\n{category.upper()}:")
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        lines.append(f"  {metric}: {value:.4f}")
                    else:
                        lines.append(f"  {metric}: {value}")
        
        # Baseline results
        if 'baseline' in results and results['baseline']:
            lines.append("\n" + "-" * 40)
            lines.append("BASELINE MODEL RESULTS")
            lines.append("-" * 40)
            
            for category, metrics in results['baseline'].items():
                lines.append(f"\n{category.upper()}:")
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        lines.append(f"  {metric}: {value:.4f}")
                    else:
                        lines.append(f"  {metric}: {value}")
        
        # Comparison
        if 'comparison' in results and results['comparison']:
            lines.append("\n" + "=" * 40)
            lines.append("COMPARISON (BI-FLOW vs BASELINE)")
            lines.append("=" * 40)
            
            for category, metrics in results['comparison'].items():
                lines.append(f"\n{category.upper()}:")
                for metric, data in metrics.items():
                    better = "✓" if data['biflow_better'] else "✗"
                    pct = data['percent_change']
                    lines.append(f"  {metric}: {pct:+.2f}% {better}")
        
        report = "\n".join(lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
        
        return report
