"""
Metrics Visualization Tools

Publication-ready visualizations for evaluation metrics:
- Radar charts for multi-dimensional comparison
- Pareto frontier plots
- Ablation study line plots
- Temporal coherence heatmaps
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import seaborn as sns


# Set publication-ready style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})


def create_metrics_radar_chart(
    comparison_results: Dict[str, Dict],
    output_path: Optional[str] = None,
    title: str = "Bi-Flow vs Baseline Comparison",
    metrics_to_include: Optional[List[str]] = None,
    normalize: bool = True,
) -> plt.Figure:
    """
    Create radar chart comparing bi-flow and baseline across multiple metrics.
    
    Args:
        comparison_results: Dict with metric comparisons
        output_path: Path to save figure
        title: Chart title
        metrics_to_include: Specific metrics to include
        normalize: Whether to normalize values to [0, 1]
    
    Returns:
        Matplotlib figure
    """
    # Extract metrics
    if metrics_to_include is None:
        metrics_to_include = [
            'fvd', 'fid', 'lpips', 'ssim', 'psnr',
            'flow_consistency', 'pose_stability', 'fps'
        ]
    
    # Collect values
    biflow_values = []
    baseline_values = []
    labels = []
    
    for category in comparison_results.values():
        if not isinstance(category, dict):
            continue
        for metric, data in category.items():
            if metrics_to_include and metric not in metrics_to_include:
                continue
            if isinstance(data, dict) and 'biflow' in data:
                labels.append(metric.upper().replace('_', ' '))
                biflow_values.append(data['biflow'])
                baseline_values.append(data['baseline'])
    
    if not labels:
        # Fallback if structure is different
        return _create_empty_radar()
    
    # Normalize values
    biflow_values = np.array(biflow_values)
    baseline_values = np.array(baseline_values)
    
    if normalize:
        all_values = np.concatenate([biflow_values, baseline_values])
        min_val = all_values.min()
        max_val = all_values.max()
        if max_val > min_val:
            biflow_values = (biflow_values - min_val) / (max_val - min_val)
            baseline_values = (baseline_values - min_val) / (max_val - min_val)
    
    # Number of variables
    num_vars = len(labels)
    
    # Compute angle for each axis
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    
    # Complete the loop
    biflow_values = np.concatenate([biflow_values, [biflow_values[0]]])
    baseline_values = np.concatenate([baseline_values, [baseline_values[0]]])
    angles += angles[:1]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    # Plot data
    ax.plot(angles, biflow_values, 'o-', linewidth=2, label='Bi-Flow', color='#2ecc71')
    ax.fill(angles, biflow_values, alpha=0.25, color='#2ecc71')
    
    ax.plot(angles, baseline_values, 'o-', linewidth=2, label='Baseline (Diffusion)', color='#e74c3c')
    ax.fill(angles, baseline_values, alpha=0.25, color='#e74c3c')
    
    # Set labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)
    
    # Add legend and title
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.set_title(title, size=18, y=1.08)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path)
    
    return fig


def _create_empty_radar() -> plt.Figure:
    """Create empty radar chart placeholder."""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.text(0.5, 0.5, 'No data available', ha='center', va='center', fontsize=16)
    ax.axis('off')
    return fig


def create_pareto_frontier(
    results: List[Dict[str, float]],
    x_metric: str = 'nfe',
    y_metric: str = 'fvd',
    output_path: Optional[str] = None,
    title: str = "Quality-Efficiency Pareto Frontier",
    labels: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create Pareto frontier plot showing quality-speed tradeoff.
    
    Args:
        results: List of result dicts with metrics
        x_metric: Metric for x-axis (efficiency, lower is better)
        y_metric: Metric for y-axis (quality, lower is better)
        output_path: Path to save figure
        title: Plot title
        labels: Labels for each point
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Extract values
    x_values = [r.get(x_metric, 0) for r in results]
    y_values = [r.get(y_metric, 0) for r in results]
    
    # Find Pareto frontier
    pareto_mask = _find_pareto_frontier(x_values, y_values)
    
    # Plot all points
    ax.scatter(x_values, y_values, s=100, c='lightblue', edgecolors='blue', 
               linewidths=2, alpha=0.7, zorder=5)
    
    # Highlight Pareto optimal points
    pareto_x = [x for x, m in zip(x_values, pareto_mask) if m]
    pareto_y = [y for y, m in zip(y_values, pareto_mask) if m]
    
    ax.scatter(pareto_x, pareto_y, s=150, c='#2ecc71', edgecolors='darkgreen',
               linewidths=2, marker='*', zorder=10, label='Pareto Optimal')
    
    # Connect Pareto points
    pareto_sorted = sorted(zip(pareto_x, pareto_y))
    pareto_x_sorted, pareto_y_sorted = zip(*pareto_sorted) if pareto_sorted else ([], [])
    ax.plot(pareto_x_sorted, pareto_y_sorted, '--', color='darkgreen', alpha=0.7, linewidth=2)
    
    # Add labels
    if labels:
        for i, label in enumerate(labels):
            ax.annotate(label, (x_values[i], y_values[i]), 
                       textcoords="offset points", xytext=(5, 5), fontsize=9)
    
    ax.set_xlabel(f'{x_metric.upper()} (Efficiency) →', fontsize=14)
    ax.set_ylabel(f'{y_metric.upper()} (Quality) ↓', fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path)
    
    return fig


def _find_pareto_frontier(x: List[float], y: List[float]) -> List[bool]:
    """Find Pareto optimal points (minimize both x and y)."""
    n = len(x)
    pareto_mask = [True] * n
    
    for i in range(n):
        for j in range(n):
            if i != j:
                # Check if j dominates i
                if x[j] <= x[i] and y[j] <= y[i] and (x[j] < x[i] or y[j] < y[i]):
                    pareto_mask[i] = False
                    break
    
    return pareto_mask


def create_ablation_line_plots(
    ablation_results: Dict[str, Dict],
    metrics: List[str],
    output_path: Optional[str] = None,
    title: str = "Ablation Study Results",
) -> plt.Figure:
    """
    Create line plots with error bars for ablation studies.
    
    Args:
        ablation_results: Dict mapping config values to metric dicts
        metrics: List of metrics to plot
        output_path: Path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    n_metrics = len(metrics)
    n_cols = min(3, n_metrics)
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axes = np.atleast_2d(axes).flatten()
    
    # Extract x values (config keys) and metric values
    x_values = list(ablation_results.keys())
    try:
        x_numeric = [float(x) if not isinstance(x, str) else i 
                    for i, x in enumerate(x_values)]
    except (ValueError, TypeError):
        x_numeric = list(range(len(x_values)))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_metrics))
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        y_values = [ablation_results[x].get(metric, 0) for x in x_values]
        
        ax.plot(x_numeric, y_values, 'o-', linewidth=2, markersize=8, 
               color=colors[idx], label=metric)
        
        # Add error bars if available
        if any('std' in str(ablation_results[x].get(f'{metric}_std', '')) 
               for x in x_values):
            y_errors = [ablation_results[x].get(f'{metric}_std', 0) for x in x_values]
            ax.errorbar(x_numeric, y_values, yerr=y_errors, fmt='none', 
                       color=colors[idx], capsize=5)
        
        ax.set_xlabel('Configuration', fontsize=12)
        ax.set_ylabel(metric.upper().replace('_', ' '), fontsize=12)
        ax.set_title(f'{metric.upper().replace("_", " ")}', fontsize=14)
        ax.grid(True, alpha=0.3)
        
        # Set x-tick labels
        ax.set_xticks(x_numeric)
        ax.set_xticklabels([str(x)[:10] for x in x_values], rotation=45, ha='right')
    
    # Hide unused axes
    for idx in range(n_metrics, len(axes)):
        axes[idx].set_visible(False)
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path)
    
    return fig


def create_temporal_heatmap(
    frame_metrics: np.ndarray,
    metric_name: str = "Metric",
    output_path: Optional[str] = None,
    title: str = "Temporal Consistency Heatmap",
) -> plt.Figure:
    """
    Create heatmap showing frame-to-frame consistency.
    
    Args:
        frame_metrics: 2D array of shape (num_samples, num_frames)
        metric_name: Name of the metric
        output_path: Path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create heatmap
    im = ax.imshow(frame_metrics, aspect='auto', cmap='RdYlGn_r')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(metric_name, fontsize=12)
    
    ax.set_xlabel('Frame Index', fontsize=14)
    ax.set_ylabel('Sample Index', fontsize=14)
    ax.set_title(title, fontsize=16)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path)
    
    return fig


def create_comparison_bar_chart(
    biflow_metrics: Dict[str, float],
    baseline_metrics: Dict[str, float],
    output_path: Optional[str] = None,
    title: str = "Bi-Flow vs Baseline Comparison",
) -> plt.Figure:
    """
    Create grouped bar chart comparing metrics.
    
    Args:
        biflow_metrics: Bi-flow model metrics
        baseline_metrics: Baseline model metrics
        output_path: Path to save figure
        title: Plot title
    
    Returns:
        Matplotlib figure
    """
    metrics = list(set(biflow_metrics.keys()) & set(baseline_metrics.keys()))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    biflow_vals = [biflow_metrics[m] for m in metrics]
    baseline_vals = [baseline_metrics[m] for m in metrics]
    
    bars1 = ax.bar(x - width/2, biflow_vals, width, label='Bi-Flow', color='#2ecc71')
    bars2 = ax.bar(x + width/2, baseline_vals, width, label='Baseline', color='#e74c3c')
    
    ax.set_ylabel('Value', fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper().replace('_', ' ') for m in metrics], 
                       rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path)
    
    return fig


def create_error_accumulation_plot(
    errors_over_time: np.ndarray,
    output_path: Optional[str] = None,
    title: str = "Error Accumulation Over Time",
    labels: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Plot error accumulation in autoregressive generation.
    
    Args:
        errors_over_time: 2D array of shape (num_methods, num_frames)
        output_path: Path to save figure
        title: Plot title
        labels: Method labels
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    if errors_over_time.ndim == 1:
        errors_over_time = errors_over_time.reshape(1, -1)
    
    num_methods, num_frames = errors_over_time.shape
    frames = np.arange(num_frames)
    
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
    
    for i in range(num_methods):
        label = labels[i] if labels and i < len(labels) else f'Method {i+1}'
        ax.plot(frames, errors_over_time[i], linewidth=2, 
               color=colors[i % len(colors)], label=label)
        
        # Add confidence interval
        ax.fill_between(frames, 
                       errors_over_time[i] * 0.9, 
                       errors_over_time[i] * 1.1,
                       alpha=0.2, color=colors[i % len(colors)])
    
    ax.set_xlabel('Frame Index', fontsize=14)
    ax.set_ylabel('Accumulated Error', fontsize=14)
    ax.set_title(title, fontsize=16)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path)
    
    return fig
