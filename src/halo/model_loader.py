"""
Model loader for HALO-Qwen.
Handles 4-bit QLoRA loading of Qwen2.5-VL-7B-Instruct with PEFT LoRA adapter configuration.
"""
import torch
import logging
from typing import Tuple, Dict, Any, Optional
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

logger = logging.getLogger(__name__)

def build_qlora_model(
    model_path: str,
    target_gpu: int = 0,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    target_modules: Optional[list] = None
) -> Tuple[Any, Any]:
    """
    Load Qwen2.5-VL in 4-bit NormalFloat and attach LoRA adapter.
    Ensures memory fits comfortably within 27 GB VRAM.
    """
    if target_modules is None:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    logger.info(f"Loading base model from {model_path} onto GPU {target_gpu} (4-bit)...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map={"": target_gpu},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True
    )

    peft_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return model, processor
