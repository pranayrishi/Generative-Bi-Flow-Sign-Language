"""
Statistical Analysis Module

Comprehensive statistical analysis for evaluation results:
- Paired t-tests
- Effect size (Cohen's d)
- Confidence intervals (bootstrapping)
- Correlation analysis
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import warnings


@dataclass
class StatisticalTestResult:
    """Container for statistical test results."""
    test_name: str
    statistic: float
    p_value: float
    effect_size: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None
    significant: bool = False
    interpretation: str = ""


class StatisticalAnalysis:
    """
    Statistical analysis tools for evaluation results.
    """
    
    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 10000,
        random_seed: int = 42,
    ):
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        np.random.seed(random_seed)
    
    def paired_t_test(
        self,
        biflow_samples: np.ndarray,
        baseline_samples: np.ndarray,
        metric_name: str = "metric",
    ) -> StatisticalTestResult:
        """
        Perform paired t-test between bi-flow and baseline results.
        
        Args:
            biflow_samples: Sample values from bi-flow model
            baseline_samples: Sample values from baseline model
            metric_name: Name of the metric being tested
        
        Returns:
            StatisticalTestResult with t-statistic and p-value
        """
        # Ensure same length
        n = min(len(biflow_samples), len(baseline_samples))
        biflow_samples = biflow_samples[:n]
        baseline_samples = baseline_samples[:n]
        
        # Perform paired t-test
        t_stat, p_value = stats.ttest_rel(biflow_samples, baseline_samples)
        
        # Compute effect size (Cohen's d for paired samples)
        diff = biflow_samples - baseline_samples
        effect_size = self.cohens_d_paired(diff)
        
        # Determine significance
        significant = p_value < self.alpha
        
        # Interpretation
        if significant:
            if np.mean(diff) > 0:
                interpretation = f"Bi-flow significantly higher on {metric_name}"
            else:
                interpretation = f"Bi-flow significantly lower on {metric_name}"
        else:
            interpretation = f"No significant difference on {metric_name}"
        
        return StatisticalTestResult(
            test_name="Paired t-test",
            statistic=t_stat,
            p_value=p_value,
            effect_size=effect_size,
            significant=significant,
            interpretation=interpretation,
        )
    
    def cohens_d_paired(self, differences: np.ndarray) -> float:
        """
        Calculate Cohen's d for paired samples.
        
        Args:
            differences: Array of differences between paired samples
        
        Returns:
            Cohen's d effect size
        """
        mean_diff = np.mean(differences)
        std_diff = np.std(differences, ddof=1)
        
        if std_diff == 0:
            return 0.0
        
        return mean_diff / std_diff
    
    def cohens_d_independent(
        self,
        group1: np.ndarray,
        group2: np.ndarray,
    ) -> float:
        """
        Calculate Cohen's d for independent samples.
        
        Args:
            group1: First group samples
            group2: Second group samples
        
        Returns:
            Cohen's d effect size
        """
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
        
        if pooled_std == 0:
            return 0.0
        
        return (np.mean(group1) - np.mean(group2)) / pooled_std
    
    def interpret_effect_size(self, d: float) -> str:
        """
        Interpret Cohen's d effect size.
        
        Args:
            d: Cohen's d value
        
        Returns:
            Interpretation string
        """
        d_abs = abs(d)
        
        if d_abs < 0.2:
            magnitude = "negligible"
        elif d_abs < 0.5:
            magnitude = "small"
        elif d_abs < 0.8:
            magnitude = "medium"
        else:
            magnitude = "large"
        
        direction = "positive" if d > 0 else "negative"
        
        return f"{magnitude} {direction} effect (d={d:.3f})"
    
    def bootstrap_confidence_interval(
        self,
        samples: np.ndarray,
        statistic_func: callable = np.mean,
        confidence_level: float = 0.95,
    ) -> Tuple[float, float]:
        """
        Compute bootstrap confidence interval.
        
        Args:
            samples: Sample values
            statistic_func: Function to compute statistic (default: mean)
            confidence_level: Confidence level (default: 0.95)
        
        Returns:
            (lower_bound, upper_bound) tuple
        """
        n = len(samples)
        bootstrap_stats = []
        
        for _ in range(self.n_bootstrap):
            # Resample with replacement
            resample = np.random.choice(samples, size=n, replace=True)
            bootstrap_stats.append(statistic_func(resample))
        
        bootstrap_stats = np.array(bootstrap_stats)
        
        # Compute percentile confidence interval
        alpha = 1 - confidence_level
        lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
        upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))
        
        return (lower, upper)
    
    def bootstrap_difference_ci(
        self,
        biflow_samples: np.ndarray,
        baseline_samples: np.ndarray,
        confidence_level: float = 0.95,
    ) -> Tuple[float, Tuple[float, float]]:
        """
        Compute bootstrap confidence interval for difference between groups.
        
        Args:
            biflow_samples: Bi-flow sample values
            baseline_samples: Baseline sample values
            confidence_level: Confidence level
        
        Returns:
            (mean_difference, (lower_ci, upper_ci))
        """
        n = min(len(biflow_samples), len(baseline_samples))
        biflow_samples = biflow_samples[:n]
        baseline_samples = baseline_samples[:n]
        
        bootstrap_diffs = []
        
        for _ in range(self.n_bootstrap):
            # Resample indices
            indices = np.random.choice(n, size=n, replace=True)
            biflow_resample = biflow_samples[indices]
            baseline_resample = baseline_samples[indices]
            
            diff = np.mean(biflow_resample) - np.mean(baseline_resample)
            bootstrap_diffs.append(diff)
        
        bootstrap_diffs = np.array(bootstrap_diffs)
        
        mean_diff = np.mean(biflow_samples) - np.mean(baseline_samples)
        alpha = 1 - confidence_level
        lower = np.percentile(bootstrap_diffs, 100 * alpha / 2)
        upper = np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2))
        
        return mean_diff, (lower, upper)
    
    def correlation_analysis(
        self,
        metrics_data: Dict[str, np.ndarray],
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute correlation matrix between different metrics.
        
        Args:
            metrics_data: Dict mapping metric names to sample arrays
        
        Returns:
            Correlation matrix as nested dict
        """
        metric_names = list(metrics_data.keys())
        n_metrics = len(metric_names)
        
        correlations = {}
        
        for i, metric1 in enumerate(metric_names):
            correlations[metric1] = {}
            
            for j, metric2 in enumerate(metric_names):
                samples1 = metrics_data[metric1]
                samples2 = metrics_data[metric2]
                
                # Ensure same length
                n = min(len(samples1), len(samples2))
                samples1 = samples1[:n]
                samples2 = samples2[:n]
                
                # Pearson correlation
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r, p = stats.pearsonr(samples1, samples2)
                
                correlations[metric1][metric2] = {
                    'correlation': r if not np.isnan(r) else 0.0,
                    'p_value': p if not np.isnan(p) else 1.0,
                }
        
        return correlations
    
    def compute_all_statistics(
        self,
        biflow_results: Dict[str, List[float]],
        baseline_results: Dict[str, List[float]],
    ) -> Dict[str, Any]:
        """
        Compute comprehensive statistics for all metrics.
        
        Args:
            biflow_results: Dict of metric -> sample values for bi-flow
            baseline_results: Dict of metric -> sample values for baseline
        
        Returns:
            Complete statistical analysis results
        """
        analysis = {
            'summary_statistics': {},
            'paired_tests': {},
            'effect_sizes': {},
            'confidence_intervals': {},
            'correlations': {},
        }
        
        # Process each metric
        for metric in biflow_results.keys():
            biflow_samples = np.array(biflow_results[metric])
            
            # Summary statistics for bi-flow
            analysis['summary_statistics'][f'biflow_{metric}'] = {
                'mean': float(np.mean(biflow_samples)),
                'std': float(np.std(biflow_samples)),
                'median': float(np.median(biflow_samples)),
                'q25': float(np.percentile(biflow_samples, 25)),
                'q75': float(np.percentile(biflow_samples, 75)),
                'min': float(np.min(biflow_samples)),
                'max': float(np.max(biflow_samples)),
            }
            
            # Bootstrap CI for bi-flow mean
            ci = self.bootstrap_confidence_interval(biflow_samples)
            analysis['confidence_intervals'][f'biflow_{metric}'] = {
                'mean': float(np.mean(biflow_samples)),
                'ci_lower': float(ci[0]),
                'ci_upper': float(ci[1]),
            }
            
            # Comparison with baseline if available
            if metric in baseline_results:
                baseline_samples = np.array(baseline_results[metric])
                
                # Summary statistics for baseline
                analysis['summary_statistics'][f'baseline_{metric}'] = {
                    'mean': float(np.mean(baseline_samples)),
                    'std': float(np.std(baseline_samples)),
                    'median': float(np.median(baseline_samples)),
                    'q25': float(np.percentile(baseline_samples, 25)),
                    'q75': float(np.percentile(baseline_samples, 75)),
                    'min': float(np.min(baseline_samples)),
                    'max': float(np.max(baseline_samples)),
                }
                
                # Paired t-test
                test_result = self.paired_t_test(
                    biflow_samples, baseline_samples, metric
                )
                
                analysis['paired_tests'][metric] = {
                    'test_name': test_result.test_name,
                    't_statistic': float(test_result.statistic),
                    'p_value': float(test_result.p_value),
                    'significant': test_result.significant,
                    'interpretation': test_result.interpretation,
                }
                
                # Effect size
                effect_size = test_result.effect_size
                analysis['effect_sizes'][metric] = {
                    'cohens_d': float(effect_size),
                    'interpretation': self.interpret_effect_size(effect_size),
                }
                
                # Bootstrap CI for difference
                mean_diff, diff_ci = self.bootstrap_difference_ci(
                    biflow_samples, baseline_samples
                )
                analysis['confidence_intervals'][f'difference_{metric}'] = {
                    'mean_difference': float(mean_diff),
                    'ci_lower': float(diff_ci[0]),
                    'ci_upper': float(diff_ci[1]),
                }
        
        # Correlation analysis
        analysis['correlations'] = self.correlation_analysis(biflow_results)
        
        return analysis
    
    def generate_statistics_table(
        self,
        analysis: Dict[str, Any],
        metrics: Optional[List[str]] = None,
    ) -> str:
        """
        Generate formatted statistics table.
        
        Args:
            analysis: Statistical analysis results
            metrics: Optional list of metrics to include
        
        Returns:
            Formatted table string
        """
        lines = []
        
        # Header
        lines.append("=" * 100)
        lines.append("STATISTICAL ANALYSIS RESULTS")
        lines.append("=" * 100)
        
        # Summary statistics table
        lines.append("\nSUMMARY STATISTICS")
        lines.append("-" * 100)
        lines.append(f"{'Metric':<25} {'Mean':>12} {'Std':>12} {'Median':>12} {'IQR':>15}")
        lines.append("-" * 100)
        
        for key, stats in analysis['summary_statistics'].items():
            iqr = f"[{stats['q25']:.4f}, {stats['q75']:.4f}]"
            lines.append(
                f"{key:<25} {stats['mean']:>12.4f} {stats['std']:>12.4f} "
                f"{stats['median']:>12.4f} {iqr:>15}"
            )
        
        # Paired tests table
        if analysis.get('paired_tests'):
            lines.append("\n\nPAIRED T-TESTS (Bi-flow vs Baseline)")
            lines.append("-" * 100)
            lines.append(f"{'Metric':<25} {'t-stat':>10} {'p-value':>12} {'Significant':>12} {'Interpretation':<30}")
            lines.append("-" * 100)
            
            for metric, test in analysis['paired_tests'].items():
                sig = "Yes" if test['significant'] else "No"
                lines.append(
                    f"{metric:<25} {test['t_statistic']:>10.4f} {test['p_value']:>12.6f} "
                    f"{sig:>12} {test['interpretation']:<30}"
                )
        
        # Effect sizes table
        if analysis.get('effect_sizes'):
            lines.append("\n\nEFFECT SIZES (Cohen's d)")
            lines.append("-" * 80)
            lines.append(f"{'Metric':<25} {'Cohens d':>12} {'Interpretation':<40}")
            lines.append("-" * 80)
            
            for metric, effect in analysis['effect_sizes'].items():
                lines.append(
                    f"{metric:<25} {effect['cohens_d']:>12.4f} {effect['interpretation']:<40}"
                )
        
        # Confidence intervals table
        if analysis.get('confidence_intervals'):
            lines.append("\n\nCONFIDENCE INTERVALS (95%)")
            lines.append("-" * 80)
            lines.append(f"{'Metric':<30} {'Mean':>12} {'95% CI':>25}")
            lines.append("-" * 80)
            
            for metric, ci in analysis['confidence_intervals'].items():
                ci_str = f"[{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]"
                mean_val = ci.get('mean', ci.get('mean_difference', 0))
                lines.append(f"{metric:<30} {mean_val:>12.4f} {ci_str:>25}")
        
        return "\n".join(lines)
    
    def save_analysis(
        self,
        analysis: Dict[str, Any],
        output_path: str,
        format: str = 'json',
    ):
        """
        Save statistical analysis results.
        
        Args:
            analysis: Analysis results
            output_path: Output file path
            format: Output format ('json' or 'txt')
        """
        import json
        
        if format == 'json':
            with open(output_path, 'w') as f:
                json.dump(analysis, f, indent=2, default=str)
        else:
            table = self.generate_statistics_table(analysis)
            with open(output_path, 'w') as f:
                f.write(table)
