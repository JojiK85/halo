#!/usr/bin/env python3
"""
========================================================================================
HALO-Qwen: Complete Unified Full SFT (All 138k Records + 100% Category Coverage)
========================================================================================
Trains from scratch on 100% of the HalLoc Dataset:
- Caption Train (~58k records)
- VQA Train (Objects, Attributes, Scenes ~56k records)
- VQA Train (Relationships 12,303 records - NOW 100% INCLUDED: exclude_review_required=False!)
- Total: ~138,415 records!

Checkpointing Strategy:
- Saves checkpoint every 1,000 steps (checkpoint-1000, 2000, 3000, ..., 8000, epoch end).
- eval_strategy="no" during training for maximum, uninterrupted GPU speed.
- Post-training validation sweep benchmarks every saved checkpoint on the complete validation set.
========================================================================================
"""

import os
import sys
import json
import random
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set
from collections import Counter
from PIL import Image

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("train_halo_qwen_unified_full")

SYSTEM_PROMPT = (
    "You are an expert multimodal hallucination detector and editor. "
    "Given an image and a candidate description or answer, your task is to:\n"
    "1. Detect whether the text contains hallucinations unsupported by the image.\n"
    "2. If hallucinated, localize each erroneous text span with exact character offsets ('start', 'end'), "
    "classify its error type into one of: 'object', 'attribute', 'relationship', 'scene', "
    "and provide a minimally corrected version that preserves all supported content.\n"
    "3. If fully truthful, decide 'preserve' with empty hallucinations.\n"
    "Output your response strictly as valid JSON matching the requested schema."
)

VALID_CATEGORIES = {"object", "attribute", "relationship", "scene"}
VALID_DECISIONS = {"correct", "preserve"}


def format_user_prompt(record: Dict[str, Any]) -> str:
    task = str(record.get("task", "caption")).lower()
    raw_prompt = str(record.get("prompt", "")).replace("<image>", "").strip()
    input_text = str(record.get("input_text", ""))

    if task == "vqa":
        task_label = "Task: Visual Question Answering (VQA)"
        body = (
            f"Question: {raw_prompt}\n"
            f"Candidate Answer: \"{input_text}\"\n\n"
            "Determine whether the candidate answer contains visual hallucinations unsupported by the image. "
            "Output strictly valid JSON with keys 'decision', 'hallucinations', and 'corrected_text'."
        )
    else:
        task_label = "Task: Image Captioning"
        instruction = raw_prompt if raw_prompt else "Describe the key elements depicted in this image."
        body = (
            f"Instruction: {instruction}\n"
            f"Candidate Caption: \"{input_text}\"\n\n"
            "Determine whether the candidate caption contains visual hallucinations unsupported by the image. "
            "Output strictly valid JSON with keys 'decision', 'hallucinations', and 'corrected_text'."
        )
    return f"{task_label}\n{body}"


def validate_and_serialize_record(
    repair_target: Any,
    input_text: Any,
    exclude_review_required: bool = False  # Set to False: INCLUDE all 12,303 VQA relationships!
) -> Dict[str, Any]:
    try:
        if not isinstance(repair_target, dict) or not isinstance(input_text, str):
            return {"status": "invalid_type", "error": "Invalid field types"}

        raw_decision = repair_target.get("decision")
        if not isinstance(raw_decision, str):
            return {"status": "invalid_decision_type", "error": "decision must be str"}

        decision = raw_decision.lower().strip()
        if decision not in VALID_DECISIONS:
            return {"status": "invalid_decision", "error": f"Invalid decision: '{decision}'"}

        raw_spans = repair_target.get("hallucination_spans")
        if not isinstance(raw_spans, list):
            return {"status": "invalid_spans_type", "error": "spans must be list"}

        corrected_text = repair_target.get("corrected_text")
        if not isinstance(corrected_text, str):
            return {"status": "invalid_corrected_text_type", "error": "corrected_text must be str"}

        if decision == "preserve":
            if len(raw_spans) > 0 or corrected_text != input_text:
                return {"status": "invalid_preserve", "error": "Preserve record mismatch"}
            return {
                "status": "valid",
                "decision": "preserve",
                "target_json": json.dumps({"decision": "preserve", "hallucinations": [], "corrected_text": input_text}, ensure_ascii=False),
                "categories": [],
                "spans_count": 0
            }

        if len(corrected_text.strip()) == 0 or len(raw_spans) == 0:
            return {"status": "invalid_empty_correct", "error": "Empty correct record"}

        if corrected_text == input_text:
            return {"status": "suspicious_identical_correction", "error": "Identical correction"}

        if exclude_review_required:
            for s in raw_spans:
                if isinstance(s, dict) and s.get("review_required") is True:
                    return {"status": "excluded_review_required_record", "error": "review_required"}

        clean_spans = []
        admitted_categories = []
        text_len = len(input_text)

        for idx, s in enumerate(raw_spans):
            if not isinstance(s, dict):
                return {"status": "invalid_span_element", "error": f"Span {idx} not dict"}

            raw_cat = s.get("category")
            if not isinstance(raw_cat, str):
                return {"status": "invalid_category", "error": "Category not str"}
            cat = raw_cat.lower().strip()
            if cat not in VALID_CATEGORIES:
                return {"status": "invalid_category", "error": f"Invalid category '{cat}'"}

            start = s.get("start")
            end = s.get("end")
            if isinstance(start, bool) or isinstance(end, bool) or not (isinstance(start, int) and isinstance(end, int)):
                return {"status": "invalid_offset_type", "error": "Non-int offsets"}

            if not (0 <= start < end <= text_len):
                return {"status": "invalid_offset_bounds", "error": f"Bounds error: [{start}:{end}]"}

            expected_text = s.get("text")
            if not isinstance(expected_text, str):
                return {"status": "invalid_span_text", "error": "Span text not str"}

            actual_slice = input_text[start:end]
            if actual_slice != expected_text:
                return {"status": "span_text_mismatch", "error": f"Mismatch [{start}:{end}]"}

            clean_spans.append({
                "category": cat,
                "component": str(s.get("component", "")),
                "text": expected_text,
                "start": start,
                "end": end,
                "group_id": str(s.get("group_id", "")),
                "relationship_role": str(s.get("relationship_role", "")),
                "correction": str(s.get("correction", ""))
            })
            admitted_categories.append(cat)

        return {
            "status": "valid",
            "decision": "correct",
            "target_json": json.dumps({
                "decision": "correct",
                "hallucinations": clean_spans,
                "corrected_text": corrected_text
            }, ensure_ascii=False),
            "categories": admitted_categories,
            "spans_count": len(clean_spans)
        }
    except Exception as e:
        return {"status": "exception", "error": str(e)}


class HaloMultimodalDatasetUnified(Dataset):
    def __init__(
        self,
        task_files: Dict[str, str],
        image_dir: str,
        seed: int = 42,
        audit_output_path: Optional[str] = None
    ):
        super().__init__()
        self.image_dir = Path(image_dir)
        self.seed = seed
        self.records: List[Dict[str, Any]] = []
        self.category_counts: Counter = Counter()
        self.decision_counts: Counter = Counter()

        for task_name in ["caption", "vqa"]:
            file_path = task_files[task_name]
            p = Path(file_path)
            if not p.exists():
                raise FileNotFoundError(f"Missing file: {p}")

            with open(p, "r", encoding="utf-8") as f:
                lines = f.readlines()

            logger.info(f"Loaded {len(lines)} raw lines for task '{task_name}' from {p}")
            task_admitted = 0

            for line_idx, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue

                res = validate_and_serialize_record(
                    repair_target=rec.get("repair_target"),
                    input_text=rec.get("input_text", ""),
                    exclude_review_required=False  # 100% INCLUDED!
                )
                if res["status"] != "valid":
                    continue

                img_id = rec.get("image_id")
                img_path = str(self.image_dir / f"{img_id}.jpg")
                if not os.path.exists(img_path):
                    continue

                self.records.append({
                    "id": rec.get("id", f"{task_name}_{line_idx}"),
                    "image_id": img_id,
                    "task": task_name,
                    "image_path": img_path,
                    "prompt": rec.get("prompt", ""),
                    "input_text": rec.get("input_text", ""),
                    "target_json": res["target_json"]
                })
                self.decision_counts[res["decision"]] += 1
                for c in res.get("categories", []):
                    self.category_counts[c] += 1
                task_admitted += 1

            logger.info(f"Task '{task_name}' admitted: {task_admitted} records.")

        rng = random.Random(seed)
        rng.shuffle(self.records)
        logger.info(f"TOTAL UNIFIED RECORDS: {len(self.records)} (shuffled with seed={seed})")
        logger.info(f"Decisions: {dict(self.decision_counts)}")
        logger.info(f"Categories: {dict(self.category_counts)}")

        if audit_output_path:
            out_p = Path(audit_output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            report = {
                "total_records": len(self.records),
                "decisions": dict(self.decision_counts),
                "categories": dict(self.category_counts)
            }
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.records[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        user_prompt_text = format_user_prompt(item)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt_text}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": item["target_json"]}]}
        ]
        return {
            "id": item["id"],
            "image_id": item["image_id"],
            "task": item["task"],
            "image": image,
            "messages": messages,
            "target_json": item["target_json"]
        }


class HaloUnifiedCollator:
    def __init__(self, processor, max_length: int = 2048):
        self.processor = processor
        self.max_length = max_length
        self.asst_header_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        item = batch[0]
        messages = item["messages"]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs if image_inputs else None,
            padding=False,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True
        )
        labels = inputs["input_ids"].clone()
        seq = labels[0].tolist()
        hlen = len(self.asst_header_ids)
        header_positions = [i for i in range(len(seq) - hlen) if seq[i:i + hlen] == self.asst_header_ids]
        if not header_positions:
            resp_start = len(seq) // 2
        else:
            resp_start = header_positions[-1] + hlen

        labels[0, :resp_start] = -100
        inputs["labels"] = labels
        return inputs


def main():
    parser = argparse.ArgumentParser(description="HALO-Qwen Complete Unified Training")
    parser.add_argument("--model-path", type=str, default="/mnt/rpp_disk/joji/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--dataset-dir", type=str, default="/mnt/rpp_disk/joji/dataset/HalLoc/repair_format_v3")
    parser.add_argument("--image-dir", type=str, default="/mnt/rpp_disk/joji/dataset/VisualGenome/images")
    parser.add_argument("--output-dir", type=str, default="/mnt/rpp_disk/joji/checkpoints_unified_full")
    parser.add_argument("--best-adapter-dir", type=str, default="/mnt/rpp_disk/joji/best_adapter_unified_full")
    parser.add_argument("--audit-dir", type=str, default="/home/ub/sam/aravind/joji/HALO-Qwen/reports")

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint directory to resume from, or True for latest")
    parser.add_argument("--confirm-training", action="store_true")
    args = parser.parse_args()

    if not args.confirm_training:
        logger.error("Pass --confirm-training to execute.")
        sys.exit(1)

    device = torch.device(f"cuda:{args.gpu}")
    logger.info(f"Loading Base Model {args.model_path} on GPU {args.gpu}...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=512 * 28 * 28)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map={"": args.gpu},
        torch_dtype=torch.bfloat16
    )
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(base_model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    train_files = {
        "caption": f"{args.dataset_dir}/caption_train_repair.jsonl",
        "vqa": f"{args.dataset_dir}/vqa_train_repair.jsonl"
    }
    audit_file = f"{args.audit_dir}/train_unified_full_audit.json"

    logger.info("Initializing 100% Complete Unified Dataset...")
    train_dataset = HaloMultimodalDatasetUnified(
        task_files=train_files,
        image_dir=args.image_dir,
        seed=42,
        audit_output_path=audit_file
    )
    collator = HaloUnifiedCollator(processor)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        weight_decay=0.01,
        logging_steps=args.logging_steps,
        eval_strategy="no",               # Fast uninterrupted training!
        save_strategy="steps",            # Save every 1000 steps
        save_steps=args.save_steps,
        save_total_limit=None,            # Keep ALL checkpoints for final sweep!
        num_train_epochs=args.epochs,
        bf16=True,
        fp16=False,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=True,
        report_to="none",
        remove_unused_columns=False
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator
    )

    logger.info("Starting Complete Unified Full SFT Training...")
    resume_arg = args.resume
    if resume_arg and str(resume_arg).lower() in ("true", "1", "auto"):
        # Check if output_dir actually has any checkpoint-* folders
        existing_checkpoints = [d for d in out_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")] if out_dir.exists() else []
        if existing_checkpoints:
            resume_arg = True
            logger.info(f"Found {len(existing_checkpoints)} existing checkpoints. Resuming from latest!")
        else:
            resume_arg = None
            logger.info("No prior checkpoints found in output_dir. Starting fresh training from step 0!")
    trainer.train(resume_from_checkpoint=resume_arg)

    final_dir = Path(args.best_adapter_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving final adapter to {final_dir}...")
    trainer.model.save_pretrained(str(final_dir))
    processor.save_pretrained(str(final_dir))
    logger.info("TRAINING COMPLETE! Now ready for final validation sweep across all checkpoints.")


if __name__ == "__main__":
    main()
