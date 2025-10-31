"""
Main experiment runner: orchestrates training and evaluation.
"""

import argparse
import logging
import os
import numpy as np
from pathlib import Path
from train.trainer import Trainer
from train.configs import load_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Run RL experiment for edge thermal control')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to config file')
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Output directory')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456],
                        help='Random seeds')

    args = parser.parse_args()

    Path(args.output_dir).mkdir(exist_ok=True)

    config = load_config(args.config)
    logger.info(f"Loaded config from {args.config}")

    for seed in args.seeds:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Running experiment with seed {seed}")
        logger.info(f"{'=' * 60}")

        config['environment']['seed'] = seed
        np.random.seed(seed)

        trainer = Trainer(
            env_config=config['environment'],
            agent_type=config['training']['agent_type'],
            agent_config=config['training'].get(config['training']['agent_type'], {})
        )

        logger.info(f"Training {config['training']['agent_type']} agent...")
        trainer.train(total_timesteps=config['training']['total_timesteps'])

        logger.info("Evaluating agent...")
        results = trainer.evaluate(num_episodes=config['evaluation']['num_episodes'])
        results['seed'] = seed
        results['agent_type'] = config['training']['agent_type']

        logger.info(f"Results: {results}")

        agent_path = os.path.join(args.output_dir, f"agent_seed{seed}")
        trainer.save_agent(agent_path)


if __name__ == '__main__':
    main()
