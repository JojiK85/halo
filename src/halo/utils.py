"""
Utility functions for logging, seeding, memory profiling, and config loading.
"""
import os
import yaml
import torch
import random
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

def setup_logger(name: str = "halo_qwen", log_file: str = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
    return logger

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_yaml_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def get_vram_gb(device_idx: int = 0) -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0}
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(device_idx) / (1024**3), 2),
        "reserved_gb": round(torch.cuda.memory_reserved(device_idx) / (1024**3), 2),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(device_idx) / (1024**3), 2)
    }
