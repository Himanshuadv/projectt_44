"""
Configuration management.
"""

import yaml
import json
from typing import Dict, Any


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML or JSON."""
    if config_path.endswith('.yaml') or config_path.endswith('.yml'):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    elif config_path.endswith('.json'):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        raise ValueError("Config must be YAML or JSON")

    return config


def save_config(config: Dict[str, Any], path: str):
    """Save configuration."""
    if path.endswith('.yaml') or path.endswith('.yml'):
        with open(path, 'w') as f:
            yaml.dump(config, f)
    elif path.endswith('.json'):
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
