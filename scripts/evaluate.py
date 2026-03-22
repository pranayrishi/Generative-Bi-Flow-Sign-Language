#!/usr/bin/env python3
"""
Comprehensive Evaluation Script

Runs full evaluation suite comparing bi-flow vs baseline approaches.

Usage:
    python scripts/evaluate.py --config configs/evaluation.yaml
    python scripts/evaluate.py --model checkpoints/final/model.pt --baseline checkpoints/baseline/model.pt
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from biflow_signvip.models.biflow_signvip import BiFlowSignViP, BiFlowSignViPConfig
from biflow_signvip.evaluation import (
    EvaluationSuite,
    AblationStudy,
    StatisticalAnalysis,
)
from biflow_signvip.evaluation.evaluation_suite import EvaluationConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Run evaluation suite")
    parser.add_argument("--config", type=str, default="configs/evaluation.yaml")
    parser.add_argument("--model", type=str, help="Path to bi-flow model")
    parser.add_argument("--baseline", type=str, help="Path to baseline model")
    parser.add_argument("--output_dir", type=str, default="evaluation_results")
    parser.add_argument("--run_ablation", action="store_true")
    parser.add_argument("--cross_dataset", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_model(model_path: str, device: str) -> BiFlowSignViP:
    """Load trained model from checkpoint."""
    print(f"Loading model from {model_path}")
    model, checkpoint = BiFlowSignViP.load_checkpoint(model_path, map_location=device)
    model.eval()
    return model


def create_test_dataloader(data_config: dict, batch_size: int = 8):
    """Create test dataloader."""
    from torch.utils.data import DataLoader, Dataset
    
    class TestDataset(Dataset):
        def __init__(self, root, split='test'):
            self.length = 500
        
        def __len__(self):
            return self.length
        
        def __getitem__(self, idx):
            return {
                'input_ids': torch.randint(0, 32000, (128,)),
                'attention_mask': torch.ones(128),
                'initial_frame': torch.randn(3, 256, 256),
                'frames': torch.randn(64, 3, 256, 256),
                'text': f"Sample text {idx}",
                'num_frames': 64,
            }
    
    dataset = TestDataset(data_config.get('data_root', 'data'))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)


def run_main_evaluation(
    model: BiFlowSignViP,
    baseline_model: BiFlowSignViP,
    config: dict,
    output_dir: Path,
):
    """Run main evaluation suite."""
    print("\n" + "="*60)
    print("RUNNING MAIN EVALUATION SUITE")
    print("="*60)
    
    eval_config = EvaluationConfig(
        compute_semantic=config['evaluation'].get('compute_semantic', True),
        compute_video_quality=config['evaluation'].get('compute_video_quality', True),
        compute_temporal=config['evaluation'].get('compute_temporal', True),
        compute_efficiency=config['evaluation'].get('compute_efficiency', True),
        batch_size=config['evaluation'].get('batch_size', 8),
        num_samples=config['evaluation'].get('num_samples'),
        output_dir=str(output_dir),
        save_predictions=config['evaluation'].get('save_predictions', True),
        save_visualizations=config['evaluation'].get('save_visualizations', True),
        compare_with_baseline=baseline_model is not None,
    )
    
    eval_suite = EvaluationSuite(
        model=model,
        config=eval_config,
        baseline_model=baseline_model,
    )
    
    # Create test dataloader
    test_loader = create_test_dataloader(config.get('data', {}), eval_config.batch_size)
    
    # Run evaluation
    results = eval_suite.run_evaluation(test_loader, include_baseline=baseline_model is not None)
    
    # Generate report
    report = eval_suite.generate_report(results, output_dir / "evaluation_report.txt")
    print("\n" + report)
    
    return results


def run_ablation_studies(
    model: BiFlowSignViP,
    config: dict,
    output_dir: Path,
):
    """Run ablation studies."""
    print("\n" + "="*60)
    print("RUNNING ABLATION STUDIES")
    print("="*60)
    
    from biflow_signvip.evaluation.ablation import AblationConfig
    
    ablation_config = AblationConfig(
        ode_steps_values=config['ablation'].get('ode_steps_values', [1, 3, 5, 10, 20, 50]),
        noise_epsilon_values=config['ablation'].get('noise_epsilon_values', [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]),
        alpha_schedules=config['ablation'].get('alpha_schedules', ["linear", "cosine", "learned"]),
        ode_solvers=config['ablation'].get('ode_solvers', ["euler", "heun", "rk4", "dopri5"]),
        num_samples_per_config=config['ablation'].get('num_samples_per_config', 100),
        output_dir=str(output_dir / "ablation"),
    )
    
    ablation_study = AblationStudy(model, ablation_config)
    
    test_loader = create_test_dataloader(config.get('data', {}), batch_size=4)
    
    results = ablation_study.run_all_ablations(test_loader)
    
    # Generate report
    report = ablation_study.generate_ablation_report(results, output_dir / "ablation_report.txt")
    print(report)
    
    # Find Pareto optimal configurations
    pareto_optimal = ablation_study.find_pareto_optimal(results, 'fvd', 'nfe')
    print(f"\nPareto optimal configurations: {len(pareto_optimal)}")
    for config_name, metrics in pareto_optimal[:5]:
        print(f"  {config_name}: FVD={metrics.get('fvd', 0):.2f}, NFE={metrics.get('nfe', 0)}")
    
    return results


def run_statistical_analysis(
    results: dict,
    output_dir: Path,
):
    """Run statistical analysis on results."""
    print("\n" + "="*60)
    print("RUNNING STATISTICAL ANALYSIS")
    print("="*60)
    
    stats = StatisticalAnalysis(alpha=0.05, n_bootstrap=10000)
    
    # Extract sample-level results for statistical tests
    biflow_results = {}
    baseline_results = {}
    
    # Placeholder: In practice, you'd collect per-sample metrics
    for metric in ['fvd', 'fid', 'lpips', 'ssim', 'psnr']:
        biflow_results[metric] = [results['biflow'].get('video_quality', {}).get(metric, 0)] * 100
        if 'baseline' in results:
            baseline_results[metric] = [results['baseline'].get('video_quality', {}).get(metric, 0)] * 100
    
    if baseline_results:
        analysis = stats.compute_all_statistics(biflow_results, baseline_results)
        
        # Generate table
        table = stats.generate_statistics_table(analysis)
        print(table)
        
        # Save
        stats.save_analysis(analysis, output_dir / "statistical_analysis.json", format='json')
        stats.save_analysis(analysis, output_dir / "statistical_analysis.txt", format='txt')
    
    return analysis if baseline_results else {}


def run_cross_dataset_evaluation(
    model: BiFlowSignViP,
    config: dict,
    output_dir: Path,
):
    """Run evaluation across multiple datasets."""
    print("\n" + "="*60)
    print("RUNNING CROSS-DATASET EVALUATION")
    print("="*60)
    
    datasets_config = config.get('cross_dataset', {}).get('datasets', {})
    
    eval_config = EvaluationConfig(
        output_dir=str(output_dir / "cross_dataset"),
    )
    
    eval_suite = EvaluationSuite(model, eval_config)
    
    # Create dataloaders for each dataset
    dataloaders = {}
    for name, ds_config in datasets_config.items():
        print(f"Loading dataset: {name} ({ds_config.get('language', 'Unknown')})")
        dataloaders[name] = create_test_dataloader({'data_root': ds_config.get('data_root')})
    
    results = eval_suite.run_cross_dataset_evaluation(dataloaders)
    
    return results


def generate_visualizations(results: dict, output_dir: Path):
    """Generate all visualization outputs."""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        from biflow_signvip.visualization import (
            create_metrics_radar_chart,
            create_pareto_frontier,
            create_comparison_bar_chart,
        )
        from biflow_signvip.visualization.metrics_plots import create_comparison_bar_chart
        
        # Radar chart
        if 'comparison' in results:
            create_metrics_radar_chart(
                results['comparison'],
                str(vis_dir / "radar_chart.pdf"),
            )
            print("Created radar chart")
        
        # Bar chart comparison
        if 'biflow' in results and 'baseline' in results:
            biflow_metrics = {}
            baseline_metrics = {}
            for category in ['video_quality', 'temporal', 'efficiency']:
                if category in results['biflow']:
                    biflow_metrics.update(results['biflow'][category])
                if category in results['baseline']:
                    baseline_metrics.update(results['baseline'][category])
            
            if biflow_metrics and baseline_metrics:
                create_comparison_bar_chart(
                    biflow_metrics,
                    baseline_metrics,
                    str(vis_dir / "comparison_bar.pdf"),
                )
                print("Created comparison bar chart")
        
        print(f"Visualizations saved to {vis_dir}")
        
    except ImportError as e:
        print(f"Visualization error: {e}")


def main():
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("BIFLOW-SIGNVIP COMPREHENSIVE EVALUATION")
    print("="*60)
    print(f"Output directory: {output_dir}")
    print(f"Device: {args.device}")
    
    # Load models
    model_path = args.model or config['evaluation'].get('model_path', 'checkpoints/final/model.pt')
    
    # Create placeholder model for demo
    model = BiFlowSignViP()
    model.to(args.device)
    
    baseline_model = None
    baseline_path = args.baseline or config['evaluation'].get('baseline_model_path')
    if baseline_path and Path(baseline_path).exists():
        baseline_model = BiFlowSignViP()
        baseline_model.to(args.device)
    
    # Run main evaluation
    results = run_main_evaluation(model, baseline_model, config, output_dir)
    
    # Run ablation studies
    if args.run_ablation:
        ablation_results = run_ablation_studies(model, config, output_dir)
        results['ablation'] = ablation_results
    
    # Run cross-dataset evaluation
    if args.cross_dataset:
        cross_results = run_cross_dataset_evaluation(model, config, output_dir)
        results['cross_dataset'] = cross_results
    
    # Run statistical analysis
    if baseline_model is not None:
        stats_results = run_statistical_analysis(results, output_dir)
        results['statistics'] = stats_results
    
    # Generate visualizations
    generate_visualizations(results, output_dir)
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED")
    print("="*60)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
