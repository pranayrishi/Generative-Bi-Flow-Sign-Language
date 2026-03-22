"""
BiFlow-SignViP Visualization Tools

Publication-ready visualizations:
- Side-by-side video comparisons
- Temporal evolution plots
- Error accumulation analysis
- Attention map visualizations
- Performance radar charts
- Pareto frontier plots
"""

from biflow_signvip.visualization.video_comparison import (
    create_comparison_video,
    create_side_by_side_frames,
)
from biflow_signvip.visualization.metrics_plots import (
    create_metrics_radar_chart,
    create_pareto_frontier,
    create_ablation_line_plots,
    create_temporal_heatmap,
)
from biflow_signvip.visualization.pose_visualizer import (
    visualize_pose_sequence,
    plot_joint_trajectories,
    create_smoothness_curves,
)
from biflow_signvip.visualization.attention_maps import (
    visualize_attention_maps,
    create_attention_animation,
)

__all__ = [
    "create_comparison_video",
    "create_side_by_side_frames",
    "create_metrics_radar_chart",
    "create_pareto_frontier",
    "create_ablation_line_plots",
    "create_temporal_heatmap",
    "visualize_pose_sequence",
    "plot_joint_trajectories",
    "create_smoothness_curves",
    "visualize_attention_maps",
    "create_attention_animation",
]
