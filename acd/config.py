"""Configuration management for ACD."""

import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class ACDConfig:
    """ACD configuration."""
    
    def __init__(self, config_dict: Dict[str, Any]):
        self.config = config_dict
        
        # LLM config
        llm_config = config_dict.get("llm", {})
        self.model_name = llm_config.get("model_name", "Qwen/Qwen2.5-7B-Instruct")
        self.temperature = llm_config.get("temperature", 0.7)
        self.seed = llm_config.get("seed", 42)
        
        # ACD config
        acd_config = config_dict.get("acd", {})
        self.max_experiments_per_trial = acd_config.get("max_experiments_per_trial", 3)
        self.seeds = acd_config.get("seeds", [0, 1])
        self.evidence_window_size = acd_config.get("evidence_window_size", 10)
        self.evidence_stride = acd_config.get("evidence_stride", 5)
        self.top_m_suspects = acd_config.get("top_m_suspects", 10)
        self.top_k_hypotheses = acd_config.get("top_k_hypotheses", 3)
        
        # Verification thresholds
        verification_config = acd_config.get("verification", {})
        self.validated_delta_threshold = verification_config.get("validated_delta_threshold", 0.15)
        self.validated_specificity_threshold = verification_config.get("validated_specificity_threshold", 0.10)
        self.validated_stability_threshold = verification_config.get("validated_stability_threshold", 0.20)
        self.partial_delta_threshold = verification_config.get("partial_delta_threshold", 0.08)
        self.partial_specificity_threshold = verification_config.get("partial_specificity_threshold", 0.05)
        
        # Minimality config
        minimality_config = acd_config.get("minimality", {})
        self.max_length_delta_percent = minimality_config.get("max_length_delta_percent", 15)
        
        # Dataset config
        dataset_config = config_dict.get("dataset", {})
        self.dataset_name = dataset_config.get("name", "Kevin355/Who_and_When")
        self.dataset_split = dataset_config.get("split", "train")
        self.include_correct = dataset_config.get("include_correct", False)
        self.max_examples = dataset_config.get("max_examples")
        self.dataset_configs = dataset_config.get("configs", ["Algorithm-Generated", "Hand-Crafted"])
        self.include_gold = dataset_config.get("include_gold", True)
        
        # Output config
        output_config = config_dict.get("output", {})
        self.output_dir = Path(output_config.get("output_dir", "outputs_acd"))
        self.cache_dir = Path(output_config.get("cache_dir", "cache_acd")) if output_config.get("cache_dir") else None
    
    @classmethod
    def from_file(cls, config_path: str) -> "ACDConfig":
        """Load config from YAML file."""
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(config_dict)
    
    @classmethod
    def default(cls) -> "ACDConfig":
        """Create default configuration."""
        default_dict = {
            "llm": {
                "model_name": "Qwen/Qwen2.5-7B-Instruct",
                "temperature": 0.7,
                "seed": 42
            },
            "acd": {
                "max_experiments_per_trial": 3,
                "seeds": [0, 1],
                "evidence_window_size": 10,
                "evidence_stride": 5,
                "top_m_suspects": 10,
                "top_k_hypotheses": 3,
                "verification": {
                    "validated_delta_threshold": 0.15,
                    "validated_specificity_threshold": 0.10,
                    "validated_stability_threshold": 0.20,
                    "partial_delta_threshold": 0.08,
                    "partial_specificity_threshold": 0.05
                },
                "minimality": {
                    "max_length_delta_percent": 15
                }
            },
            "dataset": {
                "name": "Kevin355/Who_and_When",
                "split": "train",
                "include_correct": False,
                "configs": ["Algorithm-Generated", "Hand-Crafted"],
                "include_gold": True
            },
            "output": {
                "output_dir": "outputs_acd"
            }
        }
        return cls(default_dict)

