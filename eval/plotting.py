"""
Visualization utilities for results.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import List, Dict, Any
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def plot_pareto(results: pd.DataFrame, output_path: str = None):
    """Plot Pareto frontier of energy vs SLO miss."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Group by controller type if available
    if 'controller' in results.columns:
        controllers = results['controller'].unique()
        colors = plt.cm.Set1(np.linspace(0, 1, len(controllers)))

        for i, controller in enumerate(controllers):
            subset = results[results['controller'] == controller]
            ax.scatter(subset['energy_mean'], subset['slo_miss_mean'],
                       s=100, label=controller, color=colors[i], alpha=0.7)
            ax.errorbar(subset['energy_mean'], subset['slo_miss_mean'],
                        xerr=subset['energy_std'], yerr=subset['slo_miss_std'],
                        fmt='none', color=colors[i], alpha=0.3, capsize=3)
    else:
        ax.scatter(results['energy_mean'], results['slo_miss_mean'],
                   s=100, alpha=0.7)
        ax.errorbar(results['energy_mean'], results['slo_miss_mean'],
                    xerr=results['energy_std'], yerr=results['slo_miss_std'],
                    fmt='none', alpha=0.3, capsize=3)

    ax.set_xlabel('Energy Consumed (Wh)', fontsize=12, fontweight='bold')
    ax.set_ylabel('SLO Miss Rate', fontsize=12, fontweight='bold')
    ax.set_title('Energy vs SLO Tradeoff', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    plt.show()


def plot_timeseries(env_history: List[Dict[str, Any]], output_path: str = None):
    """Plot time series of key metrics."""
    steps = [h['step'] for h in env_history]
    queue_lens = [h['queue_len'] for h in env_history]
    n_replicas = [h['n_replicas'] for h in env_history]
    powers = [h['power'] for h in env_history]
    rewards = [h['reward'] for h in env_history]

    fig, axes = plt.subplots(4, 1, figsize=(14, 10))

    axes[0].plot(steps, queue_lens, 'b-', linewidth=2, label='Queue Length')
    axes[0].set_ylabel('Queue Length', fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, n_replicas, 'g-', linewidth=2, label='Replicas')
    axes[1].set_ylabel('Replica Count', fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, powers, 'r-', linewidth=2, label='Power')
    axes[2].set_ylabel('Power (W)', fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(steps, rewards, 'orange', linewidth=2, label='Reward')
    axes[3].set_xlabel('Step', fontweight='bold')
    axes[3].set_ylabel('Reward', fontweight='bold')
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    plt.show()


def plot_metrics(results: pd.DataFrame, metric_cols: List[str], output_path: str = None):
    """Plot bar chart of metrics by controller."""
    fig, axes = plt.subplots(1, len(metric_cols), figsize=(15, 5))

    if not isinstance(axes, np.ndarray):
        axes = [axes]

    for i, metric in enumerate(metric_cols):
        if metric in results.columns:
            if 'controller' in results.columns:
                data = results.groupby('controller')[metric].mean()
                data.plot(kind='bar', ax=axes[i], color='steelblue')
            else:
                data = results[metric]
                axes[i].bar(range(len(data)), data, color='steelblue')

            axes[i].set_title(metric, fontweight='bold')
            axes[i].set_ylabel('Value', fontweight='bold')
            axes[i].tick_params(axis='x', rotation=45)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {output_path}")
    plt.show()
