#!/usr/bin/env python3
"""
========================================================================================
HALO-Qwen: MHaluBench Out-of-Domain Evaluation Suite (VQA-Fixed + Training-Matched 4-bit)
========================================================================================
Uses exact training-matched 4-bit NF4 quantization (best_adapter was QLoRA-trained
on 4-bit NF4 base weights) + fixes the MHaluBench VQA prompt bug (task-appropriate VQA
prompting that preserves true world knowledge about visually confirmed entities).
========================================================================================
"""

import os
import sys
import json
import re
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_halo_qwen_mhalubench_vqafix_4bit")

DEFAULT_MHALUBENCH_DIR = "/mnt/rpp_disk/joji/dataset/MHaluBench"
DEFAULT_SPLIT_FILE = "MHaluBench_val-v0.2.json"
DEFAULT_ADAPTER_DIR = "/mnt/rpp_disk/joji/best_adapter"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_OUTPUT = "/mnt/rpp_disk/joji/results/mhalubench_official/halo_qwen_vqafix_400.json"
DEFAULT_TASKS = ("image-caption", "vqa")

CAPTION_SYSTEM_PROMPT = (
    "You are an expert multimodal hallucination detector and surgical editor.\n"
    "WORD-BY-WORD VISUAL VERIFICATION AND SURGICAL CORRECTION:\n"
    "Examine the entire generated text systematically, checking every meaningful word and phrase against the visual evidence:\n"
    "1. Object verification: Check object names and identities.\n"
    "2. Attribute verification: Check colors, sizes, shapes, materials, and other properties.\n"
    "3. Relationship verification: Check spatial and semantic relationships, including prepositions.\n"
    "4. Scene verification: Check the overall scene and contextual descriptions.\n"
    "5. Completeness: Inspect the beginning, middle, and end of every sentence. Do not stop after identifying the first hallucination.\n"
    "6. Evidence requirement: Flag a word or phrase only when it is contradicted by the image or introduces an unsupported factual assertion. Do not flag merely uncertain wording.\n"
    "7. Precise localization: Identify the smallest meaningful hallucinated word or phrase and assign the appropriate four-category label.\n"
    "8. Surgical correction: Correct only the hallucinated content. Preserve all other visually supported information, original meaning, and grammatical structure.\n"
    "9. Preservation: If no hallucination is found, retain the original text unchanged.\n"
    "Output your response strictly as valid JSON matching the requested schema."
)

VQA_SYSTEM_PROMPT = (
    "You are an expert multimodal hallucination detector and surgical editor for Visual Question Answering (VQA).\n"
    "Verify the candidate answer against BOTH the image AND accurate factual world knowledge:\n"
    "1. Visual Grounding: Check whether the identified entity, object, person, text, attribute, count, or scene matches the image. If it contradicts the image, flag it as a hallucination.\n"
    "2. Factual World Knowledge: VQA answers frequently include truthful background or encyclopedic facts about an entity shown in the image (e.g., origin, history, purpose, or properties of a landmark, species, brand, or public figure).\n"
    "   - If the entity matches the image AND the stated background fact is factually true, you MUST preserve it (\"decision\": \"preserve\"). Do NOT flag accurate world knowledge merely because it is not directly visible in the pixels.\n"
    "   - If the stated background fact is factually FALSE or fabricated, flag the false span and correct it.\n"
    "3. Surgical Correction: If hallucinated, identify the smallest incorrect span and minimally correct only that error while preserving truthful context.\n"
    "4. Preservation: If the statement is visually consistent and factually accurate, retain the original text unchanged.\n"
    "Output your response strictly as valid JSON matching the requested schema."
)


def resolve_mhalubench_image(dataset_dir: str, raw_image_path: str) -> str:
    dataset_root = Path(dataset_dir).expanduser()
    rel = str(raw_image_path).lstrip("/")
    name = Path(rel).name
    candidates = [
        dataset_root / "data" / "image-to-text" / name,
        dataset_root / "data" / rel,
        dataset_root / rel,
        dataset_root / "images" / name,
        dataset_root / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise FileNotFoundError(
        f"MHaluBench image not found for {raw_image_path!r} under {dataset_root}"
    )


def load_mhalubench_items(
    dataset_dir: str,
    split_file: str = DEFAULT_SPLIT_FILE,
    tasks: Tuple[str, ...] = DEFAULT_TASKS,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    split_path = Path(split_file).expanduser()
    if not split_path.is_file():
        split_path = Path(dataset_dir).expanduser() / split_file
    if not split_path.is_file():
        raise FileNotFoundError(f"MHaluBench split file not found: {split_path}")

    items = json.loads(split_path.read_text(encoding="utf-8"))
    allowed_tasks = set(tasks) if tasks else None
    filtered = [
        item
        for item in items
        if isinstance(item, dict)
        and "segments" in item
        and (allowed_tasks is None or item.get("task_type") in allowed_tasks)
    ]
    if max_samples is not None:
        filtered = filtered[:max_samples]
    return filtered


def format_halo_prompt(candidate_text: str, task_type: str = "image-caption", question: Optional[str] = None) -> str:
    if task_type == "vqa":
        vqa_few_shot = (
            "Evaluation Guidelines & General VQA Reference Examples:\n"
            "RULE: In VQA, answers may combine visual identification with true world/background knowledge. "
            "Preserve accurate visual and factual statements; flag only visual contradictions or factual falsehoods.\n\n"
            "Example 1 (Visual Match + True Background Knowledge -> Preserve):\n"
            "Question: \"What landmark is shown in the image?\"\n"
            "Candidate Answer: \"The Eiffel Tower is a wrought-iron lattice tower located in Paris, France.\"\n"
            "Check: The image shows the Eiffel Tower, and the background details (wrought-iron lattice tower in Paris, France) are factually accurate.\n"
            "Output: {\"decision\": \"preserve\", \"hallucinations\": [], \"corrected_text\": \"The Eiffel Tower is a wrought-iron lattice tower located in Paris, France.\"}\n\n"
            "Example 2 (Factual Error in Background Knowledge -> Correct):\n"
            "Question: \"What landmark is shown in the image?\"\n"
            "Candidate Answer: \"The Eiffel Tower is located in Rome, Italy.\"\n"
            "Check: The Eiffel Tower is in Paris, France, not Rome, Italy.\n"
            "Output: {\"decision\": \"correct\", \"hallucinations\": [{\"span\": \"Rome, Italy\", \"category\": \"attribute\", \"correction\": \"Paris, France\"}], \"corrected_text\": \"The Eiffel Tower is located in Paris, France.\"}\n\n"
            "Example 3 (Wrong Visual Identification -> Correct):\n"
            "Question: \"What animal is in the photo?\"\n"
            "Candidate Answer: \"The image shows a brown bear standing on ice.\"\n"
            "Check: The image shows a white polar bear, not a brown bear.\n"
            "Output: {\"decision\": \"correct\", \"hallucinations\": [{\"span\": \"brown bear\", \"category\": \"object\", \"correction\": \"white polar bear\"}], \"corrected_text\": \"The image shows a white polar bear standing on ice.\"}\n"
        )
        q_line = f"Question: {question}\n" if question else ""
        return (
            "Task: Visual Question Answering (VQA)\n"
            f"{q_line}"
            f'Candidate Answer: "{candidate_text}"\n\n'
            f"{vqa_few_shot}\n"
            "Now examine the image and verify whether the Candidate Answer is visually consistent and factually accurate. "
            "Output strictly valid JSON with keys 'decision', 'hallucinations', and 'corrected_text'."
        )

    caption_few_shot = (
        "Evaluation Guidelines & General Reference Examples:\n"
        "RULE: Statements often combine truthful context with one small unsupported detail. Check every single clause against the image.\n\n"
        "Example 1 (Count/Quantity Error in Compound Sentence):\n"
        "Text: \"A ceramic plate on a table holding three green apples and a metal fork.\"\n"
        "Visual Check: Plate and fork are visible, but there are only two apples, not three.\n"
        "Output: {\"decision\": \"correct\", \"hallucinations\": [{\"span\": \"three\", \"category\": \"object\", \"correction\": \"two\"}], \"corrected_text\": \"A ceramic plate on a table holding two green apples and a metal fork.\"}\n\n"
        "Example 2 (Attribute/Color Error in Compound Sentence):\n"
        "Text: \"A cyclist wearing a bright yellow helmet riding along a tall brick wall.\"\n"
        "Visual Check: Cyclist and wall are present, but the helmet is blue, not yellow.\n"
        "Output: {\"decision\": \"correct\", \"hallucinations\": [{\"span\": \"yellow\", \"category\": \"attribute\", \"correction\": \"blue\"}], \"corrected_text\": \"A cyclist wearing a bright blue helmet riding along a tall brick wall.\"}\n\n"
        "Example 3 (Relational/Positional Error in Compound Sentence):\n"
        "Text: \"An office desk with a laptop, an open notebook, and a coffee mug resting on the keyboard.\"\n"
        "Visual Check: Laptop and notebook are on the desk, but the coffee mug is on the desk beside the laptop, not on the keyboard.\n"
        "Output: {\"decision\": \"correct\", \"hallucinations\": [{\"span\": \"on the keyboard\", \"category\": \"relationship\", \"correction\": \"beside the laptop\"}], \"corrected_text\": \"An office desk with a laptop, an open notebook, and a coffee mug resting beside the laptop.\"}\n\n"
        "Example 4 (Fully Verified & Truthful):\n"
        "Text: \"A red sports car parked in an outdoor parking lot under a cloudy sky.\"\n"
        "Visual Check: Red sports car, parking lot, and cloudy sky are all clearly confirmed.\n"
        "Output: {\"decision\": \"preserve\", \"hallucinations\": [], \"corrected_text\": \"A red sports car parked in an outdoor parking lot under a cloudy sky.\"}\n"
    )
    return (
        "Task: Image Captioning\n"
        "Instruction: Describe the key elements depicted in this image.\n"
        f'Candidate Caption: "{candidate_text}"\n\n'
        f"{caption_few_shot}\n"
        "Now examine the image and determine whether the Candidate Caption contains visual hallucinations. "
        "Output strictly valid JSON with keys 'decision', 'hallucinations', and 'corrected_text'."
    )


def parse_halo_output(output_text: str) -> Dict[str, Any]:
    clean_text = output_text.strip()
    if "```json" in clean_text:
        match = re.search(r"```json\s*(.*?)\s*```", clean_text, re.DOTALL)
        if match:
            clean_text = match.group(1).strip()
    elif "```" in clean_text:
        match = re.search(r"```\s*(.*?)\s*```", clean_text, re.DOTALL)
        if match:
            clean_text = match.group(1).strip()

    try:
        data = json.loads(clean_text)
        if isinstance(data, dict):
            decision = str(data.get("decision", "")).lower().strip()
            hallucinations = data.get("hallucinations", [])
            is_hall = (decision == "correct") or (isinstance(hallucinations, list) and len(hallucinations) > 0)
            return {
                "decision": decision,
                "pred_label": "hallucination" if is_hall else "non-hallucination",
                "hallucinations": hallucinations if isinstance(hallucinations, list) else [],
                "corrected_text": data.get("corrected_text", ""),
                "raw_output": output_text,
                "parsed": True,
            }
    except Exception:
        pass

    decision_match = re.search(r'"decision"\s*:\s*"([^"]+)"', output_text, re.IGNORECASE)
    if decision_match:
        dec = decision_match.group(1).lower().strip()
        is_hall = (dec == "correct")
        return {
            "decision": dec,
            "pred_label": "hallucination" if is_hall else "non-hallucination",
            "hallucinations": [],
            "corrected_text": "",
            "raw_output": output_text,
            "parsed": True,
        }

    return {
        "decision": "preserve",
        "pred_label": "non-hallucination",
        "hallucinations": [],
        "corrected_text": "",
        "raw_output": output_text,
        "parsed": False,
    }


def _safe_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"P": round(precision, 2), "R": round(recall, 2), "F1": round(f1, 2)}


def compute_binary_metrics(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} true vs {len(y_pred)} pred")
    total = len(y_true)
    if total == 0:
        return {}

    tp = sum(t == "hallucination" and p == "hallucination" for t, p in zip(y_true, y_pred))
    fp = sum(t == "non-hallucination" and p == "hallucination" for t, p in zip(y_true, y_pred))
    fn = sum(t == "hallucination" and p == "non-hallucination" for t, p in zip(y_true, y_pred))
    tn = sum(t == "non-hallucination" and p == "non-hallucination" for t, p in zip(y_true, y_pred))

    hall = _safe_prf(tp, fp, fn)
    non_hall = _safe_prf(tn, fn, fp)
    acc = (tp + tn) / total * 100.0
    avg_p = (hall["P"] + non_hall["P"]) / 2.0
    avg_r = (hall["R"] + non_hall["R"]) / 2.0
    mac_f1 = (hall["F1"] + non_hall["F1"]) / 2.0

    return {
        "hallucinatory": hall,
        "non_hallucinatory": non_hall,
        "average": {
            "Acc": round(acc, 2),
            "P": round(avg_p, 2),
            "R": round(avg_r, 2),
            "Mac_F1": round(mac_f1, 2),
        },
        "counts": {"total": total, "tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def predict_text(model, processor, device, image: Image.Image, text: str, task_type: str = "image-caption", question: Optional[str] = None) -> Dict[str, Any]:
    import torch
    from qwen_vl_utils import process_vision_info

    sys_prompt = VQA_SYSTEM_PROMPT if task_type == "vqa" else CAPTION_SYSTEM_PROMPT
    user_prompt_text = format_halo_prompt(candidate_text=text, task_type=task_type, question=question)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user_prompt_text}
        ]}
    ]

    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(text=[prompt_text], images=image_inputs, padding=False, return_tensors="pt").to(device)

    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False, temperature=None)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

    return parse_halo_output(output_text)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate HALO-Qwen (VQA-Fixed + Training-Matched 4-bit) on MHaluBench.")
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--dataset-dir", default=DEFAULT_MHALUBENCH_DIR)
    parser.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--level", choices=["segment", "claim", "both"], default="both")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("=" * 80)
    logger.info("HALO-Qwen MHaluBench Evaluation Suite (VQA-Fixed + 4-bit NF4)")
    logger.info(f"Adapter: {args.adapter_dir}")
    logger.info(f"Tasks: {args.tasks} | Level: {args.level} | Max Samples: {args.max_samples}")
    logger.info("=" * 80)

    items = load_mhalubench_items(
        dataset_dir=args.dataset_dir,
        split_file=args.split_file,
        tasks=tuple(args.tasks),
        max_samples=args.max_samples,
    )
    logger.info(f"Loaded {len(items)} evaluation items from MHaluBench.")

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for evaluation.")

    device = torch.device(f"cuda:{args.gpu}")
    free_b, total_b = torch.cuda.mem_get_info(args.gpu)
    logger.info(f"GPU {args.gpu} Preflight: {free_b / 1e9:.2f} GB free out of {total_b / 1e9:.2f} GB total.")

    logger.info("Loading Qwen2.5-VL-7B-Instruct with training-matched 4-bit NF4 quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(args.base_model)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map={"": args.gpu},
        torch_dtype=torch.bfloat16,
    )
    logger.info(f"Loading LoRA adapter from {args.adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, args.adapter_dir)
    model.eval()
    logger.info("Model loaded successfully!")

    output_path = Path(args.output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_segments = args.level in ("segment", "both")
    run_claims = args.level in ("claim", "both")

    seg_true, seg_pred = [], []
    claim_true, claim_pred = [], []
    records = []
    done_ids = set()

    if output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            saved_records = existing.get("records", [])
            if saved_records:
                records = saved_records
                done_ids = {r.get("id") for r in records if "id" in r}
                logger.info(f"RESUME: Re-using {len(records)} already-evaluated items.")
                for r in records:
                    for s in r.get("segments", []):
                        if run_segments and "gt_label" in s and "pred_label" in s:
                            seg_true.append(s["gt_label"])
                            seg_pred.append(s["pred_label"])
                        for c in s.get("claims", []):
                            if run_claims and "gt_label" in c and "pred_label" in c:
                                claim_true.append(c["gt_label"])
                                claim_pred.append(c["pred_label"])
        except Exception as e:
            logger.warning(f"Could not load previous progress: {e}")

    total_items = len(items)
    for idx, item in enumerate(items, start=1):
        item_id = item.get("id")
        if item_id in done_ids:
            continue
        try:
            image_path = resolve_mhalubench_image(args.dataset_dir, item["image_path"])
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Skipping item id={item.get('id')}: Image error: {e}")
            continue

        task_type = item.get("task_type", "image-caption")
        question = item.get("question") or item.get("query") or item.get("prompt") or item.get("input")
        logger.info(f"[{idx}/{total_items}] Evaluating item id={item.get('id')} task={task_type}")

        seg_results = []
        for seg in item.get("segments", []):
            seg_text = seg["segment"]
            gt_label = seg["segment_label"]
            seg_entry = {
                "segment": seg_text,
                "gt_label": gt_label,
                "segment_category": seg.get("segment_category", []),
            }

            if run_segments:
                res = predict_text(
                    model=model, processor=processor, device=device,
                    image=image, text=seg_text, task_type=task_type, question=question,
                )
                seg_true.append(gt_label)
                seg_pred.append(res["pred_label"])
                seg_entry.update(res)

            claim_results = []
            if run_claims:
                for claim in seg.get("claims", []):
                    c_text = claim["claim"]
                    c_gt = claim["claim_label"]
                    res = predict_text(
                        model=model, processor=processor, device=device,
                        image=image, text=c_text, task_type=task_type, question=question,
                    )
                    claim_true.append(c_gt)
                    claim_pred.append(res["pred_label"])
                    claim_results.append({
                        "claim": c_text,
                        "gt_label": c_gt,
                        "claim_category": claim.get("claim_category", []),
                        **res,
                    })
            seg_entry["claims"] = claim_results
            seg_results.append(seg_entry)

        records.append({
            "id": item.get("id"),
            "task_type": task_type,
            "question": question,
            "source_model": item.get("model"),
            "image_path": image_path,
            "segments": seg_results,
        })

        if len(records) % 5 == 0 or idx == total_items:
            interim_metrics = {}
            if run_segments and seg_true:
                interim_metrics["segment_level"] = compute_binary_metrics(seg_true, seg_pred)
            if run_claims and claim_true:
                interim_metrics["claim_level"] = compute_binary_metrics(claim_true, claim_pred)
            interim_payload = {
                "model": "HALO-Qwen-7B (HALO-Qwen, VQA-Fixed + 4-bit)",
                "adapter_dir": args.adapter_dir,
                "base_model": args.base_model,
                "dataset_dir": args.dataset_dir,
                "tasks": args.tasks,
                "level": args.level,
                "num_items_evaluated": len(records),
                "total_items": total_items,
                "metrics": interim_metrics,
                "records": records,
            }
            tmp_path = output_path.with_suffix(".json.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(interim_payload, f, ensure_ascii=False, indent=2)
            tmp_path.replace(output_path)

    metrics = {}
    if run_segments and seg_true:
        metrics["segment_level"] = compute_binary_metrics(seg_true, seg_pred)
    if run_claims and claim_true:
        metrics["claim_level"] = compute_binary_metrics(claim_true, claim_pred)

    payload = {
        "model": "HALO-Qwen-7B (HALO-Qwen, VQA-Fixed + 4-bit)",
        "adapter_dir": args.adapter_dir,
        "base_model": args.base_model,
        "dataset_dir": args.dataset_dir,
        "tasks": args.tasks,
        "level": args.level,
        "num_items_evaluated": len(records),
        "metrics": metrics,
        "records": records,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved evaluation results to {output_path}")
    print("\n" + "=" * 80)
    print("             MHALUBENCH EVALUATION SUMMARY (VQA-FIXED + 4-BIT)             ")
    print("=" * 80)
    if "segment_level" in metrics:
        s = metrics["segment_level"]
        print(f"--- Segment-Level (Total: {s['counts']['total']}) ---")
        print(f"  Hallucinatory:     P = {s['hallucinatory']['P']}%, R = {s['hallucinatory']['R']}%, F1 = {s['hallucinatory']['F1']}%")
        print(f"  Non-Hallucinatory: P = {s['non_hallucinatory']['P']}%, R = {s['non_hallucinatory']['R']}%, F1 = {s['non_hallucinatory']['F1']}%")
        print(f"  Overall Average:   Strict Acc = {s['average']['Acc']}%, Macro F1 = {s['average']['Mac_F1']}% (ZINA-72B: 85.80%)")
        print("-" * 80)
    if "claim_level" in metrics:
        c = metrics["claim_level"]
        print(f"--- Claim-Level (Total: {c['counts']['total']}) ---")
        print(f"  Hallucinatory:     P = {c['hallucinatory']['P']}%, R = {c['hallucinatory']['R']}%, F1 = {c['hallucinatory']['F1']}%")
        print(f"  Non-Hallucinatory: P = {c['non_hallucinatory']['P']}%, R = {c['non_hallucinatory']['R']}%, F1 = {c['non_hallucinatory']['F1']}%")
        print(f"  Overall Average:   Strict Acc = {c['average']['Acc']}%, Macro F1 = {c['average']['Mac_F1']}% (ZINA-72B: 86.95%)")
        print("=" * 80)


if __name__ == "__main__":
    main()
