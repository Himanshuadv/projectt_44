"""
Generate all plots from experiment results.
"""

import argparse
import logging
import os
from pathlib import Path
import pandas as pd
from eval.plotting import plot_pareto, plot_timeseries, plot_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Generate plots from results')
    parser.add_argument('--results', type=str, required=True,
                        help='Path to results CSV')
    parser.add_argument('--output-dir', type=str, default='eval/figures',
                        help='Output directory for plots')

    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Load results
    results = pd.read_csv(args.results)
    logger.info(f"Loaded {len(results)} results")

    # Generate plots
    logger.info("Generating Pareto frontier plot...")
    plot_pareto(results, os.path.join(args.output_dir, 'pareto_frontier.png'))

    logger.info("Generating metrics comparison plot...")
    metric_cols = ['slo_miss_mean', 'energy_mean', 'throttle_mean', 'latency_mean']
    plot_metrics(results, metric_cols, os.path.join(args.output_dir, 'metrics_comparison.png'))

    logger.info("Plots generated successfully!")


if __name__ == '__main__':
    main()
