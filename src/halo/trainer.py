"""
Custom Trainer wrapper for HALO-Qwen.
Handles training step execution, logging, and checkpoint saving.
"""
import os
import torch
import logging
from transformers import Trainer
from halo_qwen.utils import get_vram_gb

logger = logging.getLogger(__name__)

class HaloTrainer(Trainer):
    """Custom Trainer logging GPU VRAM usage and managing checkpoints safely."""
    
    def log(self, logs: dict, iterator=None) -> None:
        super().log(logs)
        if torch.cuda.is_available():
            mem = get_vram_gb(0)
            logger.info(
                f"[Step {self.state.global_step}] "
                f"VRAM Allocated: {mem['allocated_gb']} GB | "
                f"Reserved: {mem['reserved_gb']} GB | "
                f"Max: {mem['max_allocated_gb']} GB"
            )
            
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss
