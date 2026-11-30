"""
Multimodal Data Collator for HALO-Qwen.
Handles batching of image tokens, prompts, and assistant response targets for Qwen2.5-VL.
"""
import torch
from typing import Dict, Any, List
from qwen_vl_utils import process_vision_info

class HaloDataCollator:
    """Collate multimodal examples and mask prompt tokens so loss is computed only on target JSON."""
    
    def __init__(self, processor, max_length: int = 2048):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = []
        all_images = []
        
        for item in batch:
            messages = item["messages"]
            # Apply chat template
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)
            
            # Extract images
            image_inputs, _ = process_vision_info(messages)
            if image_inputs is not None:
                all_images.extend(image_inputs)

        # Process with official Qwen2.5-VL processor
        if len(all_images) > 0:
            inputs = self.processor(
                text=texts,
                images=all_images,
                padding=True,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True
            )
        else:
            inputs = self.processor(
                text=texts,
                padding=True,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True
            )

        labels = inputs["input_ids"].clone()
        
        # Mask prompt tokens with -100:
        # Find where assistant turns begin (<|im_start|>assistant\n)
        for i, item in enumerate(batch):
            prompt_msgs = [m for m in item["messages"] if m["role"] != "assistant"]
            prompt_text = self.processor.apply_chat_template(
                prompt_msgs,
                tokenize=False,
                add_generation_prompt=True
            )
            # Tokenize prompt alone
            prompt_ids = self.processor.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            prompt_len = min(len(prompt_ids), labels.shape[1])
            labels[i, :prompt_len] = -100

        # Mask padding tokens
        if "attention_mask" in inputs:
            labels[inputs["attention_mask"] == 0] = -100

        inputs["labels"] = labels
        return inputs
