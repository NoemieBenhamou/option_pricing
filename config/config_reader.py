"""Configuration reader module for Option Calculator."""

import json
import yaml
from pathlib import Path
from typing import Dict, Any


class ConfigReader:
    """Read and parse configuration files for option pricing."""
    
    def __init__(self, config_path: str):
        """
        Initialize configuration reader.
        
        Args:
            config_path: Path to configuration file (JSON or YAML)
        """
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    def read(self) -> Dict[str, Any]:
        """
        Read configuration file and return parsed content.
        
        Returns:
            Dictionary containing configuration parameters
        """
        suffix = self.config_path.suffix.lower()
        
        with open(self.config_path, 'r') as f:
            if suffix == '.json':
                config = json.load(f)
            elif suffix in ['.yaml', '.yml']:
                config = yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported configuration file format: {suffix}")
        
        # Convert all keys to lowercase for consistency
        config = {k.lower(): v for k, v in config.items()}
        
        # Handle date conversion if maturity_date is provided instead of time_to_expiry
        if 'maturity_date' in config and 'time_to_expiry' not in config:
            from datetime import datetime
            maturity = datetime.fromisoformat(config['maturity_date'])
            today = datetime.now()
            config['time_to_expiry'] = (maturity - today).days / 365.25
        
        return config
