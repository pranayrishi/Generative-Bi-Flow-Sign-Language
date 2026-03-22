"""
Ablation Study Framework

Systematic ablation studies for:
- ODE solver steps
- Noise injection levels
- Interpolation schedules
- ODE solver types
- Conditioning mechanism strength
"""

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, List, Tuple, Callable
from dataclasses import dataclass, field
from pathlib import Path
import json
import itertools
from datetime import datetime
from collections import defaultdict
import numpy as np
from tqdm import tqdm

from biflow_signvip.evaluation.evaluation_suite import EvaluationSuite, EvaluationConfig


@dataclass
class AblationConfig:
    """Configuration for ablation studies."""
    # ODE steps ablation
    ode_steps_values: List[int] = field(default_factory=lambda: [1, 3, 5, 10, 20, 50])
    
    # Noise injection ablation
    noise_epsilon_values: List[float] = field(default_factory=lambda: [0.0, 0.1, 0.3, 0.5, 0.7, 1.0])
    
    # Alpha interpolation ablation
    alpha_schedules: List[str] = field(default_factory=lambda: ["linear", "cosine", "learned"])
    alpha_min_values: List[float] = field(default_factory=lambda: [0.0, 0.2, 0.4])
    alpha_max_values: List[float] = field(default_factory=lambda: [0.6, 0.8, 1.0])
    
    # ODE solver ablation
    ode_solvers: List[str] = field(default_factory=lambda: ["euler", "heun", "rk4", "dopri5"])
    
    # Conditioning strength ablation
    condition_strength_values: List[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    
    # Evaluation settings
    num_samples_per_config: int = 100
    metrics_to_compute: List[str] = field(default_factory=lambda: [
        "fvd", "fid", "lpips", "ssim", "psnr",
        "flow_consistency", "pose_stability",
        "fps", "nfe", "memory_allocated_mb"
    ])
    
    # Output
    output_dir: str = "ablation_results"
    save_intermediate: bool = True
    
    # Device
    device: str = "cuda"


class AblationStudy:
    """
    Comprehensive ablation study framework.
    
    Systematically varies hyperparameters to understand their impact
    on generation quality and efficiency.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[AblationConfig] = None,
        eval_config: Optional[EvaluationConfig] = None,
    ):
        self.model = model
        self.config = config or AblationConfig()
        self.eval_config = eval_config or EvaluationConfig()
        
        self.device = self.config.device
        self.model.to(self.device)
        
        # Initialize evaluation suite
        self.eval_suite = EvaluationSuite(model, self.eval_config)
        
        # Output directory
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Results storage
        self.results = {}
    
    def _modify_model_config(
        self,
        param_name: str,
        param_value: Any,
    ):
        """Temporarily modify model configuration."""
        # Handle nested config access
        if hasattr(self.model, 'config'):
            if hasattr(self.model.config, param_name):
                setattr(self.model.config, param_name, param_value)
        
        if hasattr(self.model, 'biflow'):
            if hasattr(self.model.biflow, 'config'):
                if hasattr(self.model.biflow.config, param_name):
                    setattr(self.model.biflow.config, param_name, param_value)
    
    def run_ode_steps_ablation(
        self,
        dataloader: DataLoader,
    ) -> Dict[int, Dict[str, float]]:
        """
        Ablation study on number of ODE solver steps.
        
        Args:
            dataloader: Test data loader
        
        Returns:
            Results for each step count
        """
        print("\n" + "="*60)
        print("ODE STEPS ABLATION STUDY")
        print("="*60)
        
        results = {}
        
        for num_steps in tqdm(self.config.ode_steps_values, desc="ODE Steps"):
            print(f"\nEvaluating with {num_steps} ODE steps...")
            
            # Modify model config
            self._modify_model_config('num_steps', num_steps)
            
            # Run evaluation
            eval_results = self._run_single_evaluation(dataloader)
            eval_results['num_steps'] = num_steps
            
            results[num_steps] = eval_results
            
            # Save intermediate results
            if self.config.save_intermediate:
                self._save_intermediate(f"ode_steps_{num_steps}", eval_results)
        
        self.results['ode_steps'] = results
        return results
    
    def run_noise_level_ablation(
        self,
        dataloader: DataLoader,
    ) -> Dict[float, Dict[str, float]]:
        """
        Ablation study on noise injection level (epsilon).
        
        Args:
            dataloader: Test data loader
        
        Returns:
            Results for each epsilon value
        """
        print("\n" + "="*60)
        print("NOISE INJECTION LEVEL ABLATION STUDY")
        print("="*60)
        
        results = {}
        
        for epsilon in tqdm(self.config.noise_epsilon_values, desc="Epsilon"):
            print(f"\nEvaluating with epsilon={epsilon}...")
            
            # Modify model config
            self._modify_model_config('noise_injection_level', epsilon)
            
            # Run evaluation
            eval_results = self._run_single_evaluation(dataloader)
            eval_results['epsilon'] = epsilon
            
            results[epsilon] = eval_results
            
            if self.config.save_intermediate:
                self._save_intermediate(f"noise_eps_{epsilon}", eval_results)
        
        self.results['noise_level'] = results
        return results
    
    def run_alpha_schedule_ablation(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, Dict[str, float]]:
        """
        Ablation study on alpha interpolation schedule.
        
        Args:
            dataloader: Test data loader
        
        Returns:
            Results for each schedule configuration
        """
        print("\n" + "="*60)
        print("ALPHA SCHEDULE ABLATION STUDY")
        print("="*60)
        
        results = {}
        
        # Test different schedules
        for schedule in self.config.alpha_schedules:
            print(f"\nEvaluating alpha schedule: {schedule}")
            
            self._modify_model_config('alpha_schedule', schedule)
            
            eval_results = self._run_single_evaluation(dataloader)
            eval_results['schedule'] = schedule
            
            results[schedule] = eval_results
        
        # Test different min/max alpha values
        for alpha_min, alpha_max in itertools.product(
            self.config.alpha_min_values,
            self.config.alpha_max_values
        ):
            if alpha_min >= alpha_max:
                continue
            
            key = f"alpha_{alpha_min}_{alpha_max}"
            print(f"\nEvaluating alpha range: [{alpha_min}, {alpha_max}]")
            
            self._modify_model_config('min_alpha', alpha_min)
            self._modify_model_config('max_alpha', alpha_max)
            
            eval_results = self._run_single_evaluation(dataloader)
            eval_results['alpha_min'] = alpha_min
            eval_results['alpha_max'] = alpha_max
            
            results[key] = eval_results
        
        self.results['alpha_schedule'] = results
        return results
    
    def run_ode_solver_ablation(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, Dict[str, float]]:
        """
        Ablation study comparing different ODE solvers.
        
        Args:
            dataloader: Test data loader
        
        Returns:
            Results for each solver
        """
        print("\n" + "="*60)
        print("ODE SOLVER ABLATION STUDY")
        print("="*60)
        
        results = {}
        
        for solver in tqdm(self.config.ode_solvers, desc="Solvers"):
            print(f"\nEvaluating solver: {solver}")
            
            self._modify_model_config('solver_type', solver)
            
            eval_results = self._run_single_evaluation(dataloader)
            eval_results['solver'] = solver
            
            results[solver] = eval_results
            
            if self.config.save_intermediate:
                self._save_intermediate(f"solver_{solver}", eval_results)
        
        self.results['ode_solver'] = results
        return results
    
    def run_conditioning_strength_ablation(
        self,
        dataloader: DataLoader,
    ) -> Dict[float, Dict[str, float]]:
        """
        Ablation study on conditioning mechanism strength.
        
        Args:
            dataloader: Test data loader
        
        Returns:
            Results for each conditioning strength
        """
        print("\n" + "="*60)
        print("CONDITIONING STRENGTH ABLATION STUDY")
        print("="*60)
        
        results = {}
        
        for strength in tqdm(self.config.condition_strength_values, desc="Cond Strength"):
            print(f"\nEvaluating conditioning strength: {strength}")
            
            # Modify conditioning (this would need model-specific implementation)
            self._modify_model_config('condition_strength', strength)
            
            eval_results = self._run_single_evaluation(dataloader)
            eval_results['condition_strength'] = strength
            
            results[strength] = eval_results
        
        self.results['conditioning_strength'] = results
        return results
    
    def _run_single_evaluation(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, float]:
        """Run evaluation for a single configuration."""
        results = {}
        
        # Generate samples
        self.model.eval()
        gen_videos, gt_videos, texts = self.eval_suite.generate_samples(
            self.model, dataloader, self.config.num_samples_per_config
        )
        
        # Compute specified metrics
        if gt_videos:
            # Video quality metrics
            quality_metrics = self.eval_suite.video_quality_metrics.compute_all(
                torch.cat(gt_videos, dim=0),
                torch.cat(gen_videos, dim=0)
            )
            results.update({k: v for k, v in quality_metrics.items() 
                          if k in self.config.metrics_to_compute})
        
        # Temporal metrics
        temporal_metrics = self.eval_suite.temporal_metrics.compute_all(
            torch.cat(gen_videos, dim=0),
            torch.cat(gt_videos, dim=0) if gt_videos else None
        )
        results.update({k: v for k, v in temporal_metrics.items() 
                       if k in self.config.metrics_to_compute})
        
        # Efficiency metrics
        sample_batch = next(iter(dataloader))
        sample_batch = {k: v.to(self.device) if torch.is_tensor(v) else v 
                       for k, v in sample_batch.items()}
        
        efficiency_metrics = self.eval_suite.efficiency_metrics.compute_all(
            self.model, sample_batch
        )
        results.update({k: v for k, v in efficiency_metrics.items() 
                       if k in self.config.metrics_to_compute})
        
        return results
    
    def _save_intermediate(self, name: str, results: Dict):
        """Save intermediate results."""
        path = self.output_dir / f"{name}.json"
        with open(path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
    
    def run_all_ablations(
        self,
        dataloader: DataLoader,
    ) -> Dict[str, Dict]:
        """
        Run all ablation studies.
        
        Args:
            dataloader: Test data loader
        
        Returns:
            Complete ablation results
        """
        print("\n" + "="*80)
        print("RUNNING COMPLETE ABLATION STUDY SUITE")
        print("="*80)
        
        all_results = {
            'timestamp': datetime.now().isoformat(),
            'config': vars(self.config),
        }
        
        # Run each ablation study
        all_results['ode_steps'] = self.run_ode_steps_ablation(dataloader)
        all_results['noise_level'] = self.run_noise_level_ablation(dataloader)
        all_results['alpha_schedule'] = self.run_alpha_schedule_ablation(dataloader)
        all_results['ode_solver'] = self.run_ode_solver_ablation(dataloader)
        all_results['conditioning_strength'] = self.run_conditioning_strength_ablation(dataloader)
        
        # Compute summary statistics
        all_results['summary'] = self._compute_summary(all_results)
        
        # Save complete results
        self._save_complete_results(all_results)
        
        return all_results
    
    def _compute_summary(self, all_results: Dict) -> Dict:
        """Compute summary statistics across ablations."""
        summary = {}
        
        for ablation_name in ['ode_steps', 'noise_level', 'alpha_schedule', 
                              'ode_solver', 'conditioning_strength']:
            if ablation_name not in all_results:
                continue
            
            ablation_results = all_results[ablation_name]
            
            # Find best configuration for each metric
            summary[ablation_name] = {
                'best_configs': {},
                'metric_ranges': {},
            }
            
            for metric in self.config.metrics_to_compute:
                values = []
                configs = []
                
                for config_key, results in ablation_results.items():
                    if metric in results:
                        values.append(results[metric])
                        configs.append(config_key)
                
                if values:
                    # Determine if lower or higher is better
                    lower_better = metric in ['fvd', 'fid', 'lpips', 'nfe', 
                                              'inference_time_mean', 'memory_allocated_mb']
                    
                    if lower_better:
                        best_idx = np.argmin(values)
                    else:
                        best_idx = np.argmax(values)
                    
                    summary[ablation_name]['best_configs'][metric] = {
                        'config': configs[best_idx],
                        'value': values[best_idx],
                    }
                    
                    summary[ablation_name]['metric_ranges'][metric] = {
                        'min': min(values),
                        'max': max(values),
                        'mean': np.mean(values),
                        'std': np.std(values),
                    }
        
        return summary
    
    def _save_complete_results(self, results: Dict):
        """Save complete ablation results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"ablation_complete_{timestamp}.json"
        
        with open(path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nComplete ablation results saved to {path}")
    
    def generate_ablation_report(
        self,
        results: Optional[Dict] = None,
        output_path: Optional[str] = None,
    ) -> str:
        """Generate formatted ablation study report."""
        results = results or self.results
        
        lines = []
        lines.append("="*80)
        lines.append("ABLATION STUDY REPORT")
        lines.append("="*80)
        
        for ablation_name, ablation_results in results.items():
            if ablation_name in ['timestamp', 'config', 'summary']:
                continue
            
            lines.append(f"\n{'='*40}")
            lines.append(f"{ablation_name.upper().replace('_', ' ')} ABLATION")
            lines.append("="*40)
            
            for config_key, metrics in ablation_results.items():
                lines.append(f"\n  Configuration: {config_key}")
                for metric, value in metrics.items():
                    if isinstance(value, float):
                        lines.append(f"    {metric}: {value:.4f}")
                    else:
                        lines.append(f"    {metric}: {value}")
        
        # Summary
        if 'summary' in results:
            lines.append("\n" + "="*40)
            lines.append("SUMMARY - BEST CONFIGURATIONS")
            lines.append("="*40)
            
            for ablation_name, summary_data in results['summary'].items():
                lines.append(f"\n{ablation_name}:")
                for metric, best in summary_data.get('best_configs', {}).items():
                    lines.append(f"  {metric}: {best['config']} ({best['value']:.4f})")
        
        report = "\n".join(lines)
        
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
        
        return report
    
    def find_pareto_optimal(
        self,
        results: Dict,
        quality_metric: str = 'fvd',
        efficiency_metric: str = 'nfe',
    ) -> List[Tuple[Any, Dict]]:
        """
        Find Pareto-optimal configurations.
        
        Args:
            results: Ablation results
            quality_metric: Quality metric (lower is better)
            efficiency_metric: Efficiency metric (lower is better)
        
        Returns:
            List of Pareto-optimal (config, metrics) pairs
        """
        points = []
        
        for ablation_results in results.values():
            if isinstance(ablation_results, dict):
                for config, metrics in ablation_results.items():
                    if isinstance(metrics, dict):
                        if quality_metric in metrics and efficiency_metric in metrics:
                            points.append((
                                config,
                                metrics[quality_metric],
                                metrics[efficiency_metric],
                                metrics
                            ))
        
        # Find Pareto frontier
        pareto_optimal = []
        
        for i, (config, q, e, metrics) in enumerate(points):
            is_dominated = False
            
            for j, (_, q2, e2, _) in enumerate(points):
                if i != j:
                    # Check if point j dominates point i
                    if q2 <= q and e2 <= e and (q2 < q or e2 < e):
                        is_dominated = True
                        break
            
            if not is_dominated:
                pareto_optimal.append((config, metrics))
        
        return pareto_optimal
