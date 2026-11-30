#!/usr/bin/env python3
"""
========================================================================================
HALO-Qwen Stage-2: Length-Normalized Multimodal DPO (LN-DPO) + Strong NLL Anchor
========================================================================================
Uses per-token mean log-probabilities (mean_logps) instead of sum_logps to completely
eliminate DPO length-exploitation bias between short 'preserve' JSON (~20 tokens) and
long 'correct' JSON (~80-160 tokens), paired with a strong NLL anchor (nll_weight=0.5).
========================================================================================
"""

import os
import sys
import json
import math
import random
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

EXPLICIT_SYSTEM_PROMPT = """You are an expert multimodal hallucination guardrail. Your task is to inspect the candidate caption or answer against the image, verify each visual claim as SUPPORTED, CONTRADICTED, or INSUFFICIENT_EVIDENCE, identify visual hallucinations unsupported by the image, categorize each error (object, attribute, relationship, scene), localize exact character offsets [start, end], and provide minimal surgical corrections.

You must output your response strictly as valid JSON matching the following schema:
{
  "verification": [
    {
      "claim": "...",
      "status": "SUPPORTED | CONTRADICTED | INSUFFICIENT_EVIDENCE",
      "evidence": "..."
    }
  ],
  "decision": "correct | preserve",
  "hallucinations": [
    {
      "span": "...",
      "category": "object | attribute | relationship | scene",
      "start": 0,
      "end": 0,
      "correction": "..."
    }
  ],
  "corrected_text": "..."
}"""
SYSTEM_PROMPT = EXPLICIT_SYSTEM_PROMPT

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("train_halo_qwen_dpo_ln")

DEFAULT_MODEL_PATH = "/mnt/rpp_disk/joji/models/Qwen2.5-VL-7B-Instruct"
DEFAULT_SFT_ADAPTER = "/mnt/rpp_disk/joji/checkpoints_unified_full/checkpoint-2000"
DEFAULT_PAIRS_FILE = "/mnt/rpp_disk/joji/dataset/combined_dpo_pairs_stage2.jsonl"
DEFAULT_OUTPUT_DIR = "/mnt/rpp_disk/joji/best_adapter_dpo_unified"


def compute_masked_logps(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute sum and per-token mean log-probs strictly over assistant tokens (labels != -100).
    Uses fused F.cross_entropy with reduction='none' to avoid allocating gigantic (B, T, V) FP32 tensors!
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = shift_labels != -100
    safe_labels = shift_labels.masked_fill(~mask, 0)

    # Compute exact negative log likelihood per token: -log p(y_t)
    vocab_size = shift_logits.size(-1)
    nll = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        safe_labels.view(-1),
        reduction="none"
    ).view(shift_labels.shape)

    token_logps = -nll * mask.float()
    sum_logps = token_logps.sum(dim=-1)
    token_counts = mask.float().sum(dim=-1).clamp(min=1.0)
    mean_logps = sum_logps / token_counts
    return sum_logps, mean_logps


def compute_ln_dpo_nll_loss(
    pi_mean_w: torch.Tensor,
    pi_mean_l: torch.Tensor,
    ref_mean_w: torch.Tensor,
    ref_mean_l: torch.Tensor,
    beta: float = 2.0,
    nll_weight: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """
    Length-Normalized DPO + NLL Anchor:
      L = -log sigmoid(beta * ((pi_mean_w - ref_mean_w) - (pi_mean_l - ref_mean_l)))
          + nll_weight * (-pi_mean_w)
    """
    chosen_rewards = beta * (pi_mean_w - ref_mean_w)
    rejected_rewards = beta * (pi_mean_l - ref_mean_l)
    margin = chosen_rewards - rejected_rewards

    dpo_loss = -F.logsigmoid(margin).mean()
    nll_loss = -pi_mean_w.mean()
    total_loss = dpo_loss + nll_weight * nll_loss
    reward_acc = (margin > 0).float().mean()

    return {
        "loss": total_loss,
        "dpo_loss": dpo_loss.detach(),
        "nll_loss": nll_loss.detach(),
        "reward_margin": margin.detach().mean(),
        "reward_acc": reward_acc.detach(),
    }


def prepare_single_response_inputs(
    processor: Any,
    image: Image.Image,
    user_prompt: str,
    assistant_response: str,
    asst_header_ids: List[int],
    max_length: int,
    device: torch.device,
    system_prompt: str = SYSTEM_PROMPT,
) -> Dict[str, torch.Tensor]:
    from qwen_vl_utils import process_vision_info

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": user_prompt},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": assistant_response}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    image_inputs, _ = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs if image_inputs else None,
        padding=False,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
    )

    labels = inputs["input_ids"].clone()
    seq = labels[0].tolist()
    hlen = len(asst_header_ids)
    header_positions = [i for i in range(len(seq) - hlen) if seq[i:i + hlen] == asst_header_ids]
    if len(header_positions) != 1:
        raise RuntimeError(f"Expected exactly 1 assistant header, found {len(header_positions)}.")
    resp_start = header_positions[0] + hlen
    labels[0, :resp_start] = -100

    actual_resp_ids = seq[resp_start:]
    im_end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    expected_resp_ids = processor.tokenizer.encode(assistant_response, add_special_tokens=False)

    # Full Completion-Token Integrity Guard:
    # 1. Exact token sequence prefix match:
    if actual_resp_ids[:len(expected_resp_ids)] != expected_resp_ids:
        raise RuntimeError("Assistant response token sequence mismatch between standalone and multimodal tokenization.")
    # 2. Token length must equal expected response tokens plus closing token(s):
    if len(actual_resp_ids) not in (len(expected_resp_ids) + 1, len(expected_resp_ids) + 2):
        raise RuntimeError(f"Unexpected token count: got {len(actual_resp_ids)}, expected {len(expected_resp_ids) + 1}.")
    # 3. Closing token immediately following expected response must be <|im_end|> or EOS:
    if actual_resp_ids[len(expected_resp_ids)] not in (im_end_id, processor.tokenizer.eos_token_id):
        raise RuntimeError("Missing valid assistant closing token immediately after completion.")

    inputs["labels"] = labels
    return {k: v.to(device) for k, v in inputs.items()}


def load_and_split_pairs(pairs_file: str, val_ratio: float = 0.1, seed: int = 42, max_pairs: int = None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    p = Path(pairs_file)
    if not p.is_file():
        raise FileNotFoundError(f"DPO pairs file not found: {p}")

    records = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                if all(k in r for k in ["image_path", "user_prompt", "chosen", "rejected"]):
                    if Path(r["image_path"]).is_file() and r["chosen"].strip() != r["rejected"].strip():
                        records.append(r)
            except Exception:
                continue

    if len(records) < 20:
        raise ValueError(f"Too few valid DPO pairs ({len(records)}).")

    rng = random.Random(seed)
    rng.shuffle(records)
    if max_pairs is not None and max_pairs > 0:
        records = records[:max_pairs]

    # Group strictly by canonicalized image_path (or image_id) to eliminate any cross-split visual data leakage!
    by_image = {}
    for idx, r in enumerate(records):
        raw_p = str(r.get("image_path", "")).strip()
        img_path = os.path.realpath(os.path.abspath(raw_p)) if raw_p else ""
        img_id = str(r.get("image_id", "")).strip()
        rec_id = str(r.get("id", "")).strip()
        img_k = img_path if img_path else (img_id if img_id else (rec_id if rec_id else f"unlabeled_{idx}"))
        by_image.setdefault(img_k, []).append(r)

    img_keys = list(by_image.keys())
    rng.shuffle(img_keys)

    target_val = max(10, int(len(records) * val_ratio))
    val_records = []
    train_records = []
    for k in img_keys:
        if len(val_records) < target_val:
            val_records.extend(by_image[k])
        else:
            train_records.extend(by_image[k])

    if not train_records or not val_records:
        raise ValueError(f"Splitting error: train={len(train_records)}, val={len(val_records)}. Check grouping keys.")

    logger.info(f"Loaded {len(records)} valid LN-DPO pairs -> Train={len(train_records)}, Val={len(val_records)} (Grouped by {len(img_keys)} unique images, 0% leakage)")
    return train_records, val_records


@torch.no_grad()
def evaluate_dpo(
    model: Any,
    processor: Any,
    val_records: List[Dict[str, Any]],
    asst_header_ids: List[int],
    max_length: int,
    beta: float,
    nll_weight: float,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    tot_loss = tot_dpo = tot_nll = tot_margin = tot_acc = 0.0
    n = 0

    # Multi-task & Multi-dataset breakdown tracking
    halo_acc, halo_n = 0.0, 0
    aok_acc, aok_n = 0.0, 0
    cap_acc, cap_n = 0.0, 0
    vqa_acc, vqa_n = 0.0, 0
    pres_acc, pres_n = 0.0, 0
    corr_acc, corr_n = 0.0, 0

    for rec in val_records:
        try:
            image = Image.open(rec["image_path"]).convert("RGB")
            sys_prompt = rec.get("system_prompt", SYSTEM_PROMPT)
            chosen_in = prepare_single_response_inputs(processor, image, rec["user_prompt"], rec["chosen"], asst_header_ids, max_length, device, system_prompt=sys_prompt)
            rejected_in = prepare_single_response_inputs(processor, image, rec["user_prompt"], rec["rejected"], asst_header_ids, max_length, device, system_prompt=sys_prompt)
        except Exception:
            continue

        model.set_adapter("default")
        out_w = model(**{k: v for k, v in chosen_in.items() if k != "labels"}, use_cache=False)
        _, pi_w = compute_masked_logps(out_w.logits, chosen_in["labels"])
        del out_w
        out_l = model(**{k: v for k, v in rejected_in.items() if k != "labels"}, use_cache=False)
        _, pi_l = compute_masked_logps(out_l.logits, rejected_in["labels"])
        del out_l

        model.set_adapter("ref")
        ref_out_w = model(**{k: v for k, v in chosen_in.items() if k != "labels"}, use_cache=False)
        _, ref_w = compute_masked_logps(ref_out_w.logits, chosen_in["labels"])
        del ref_out_w
        ref_out_l = model(**{k: v for k, v in rejected_in.items() if k != "labels"}, use_cache=False)
        _, ref_l = compute_masked_logps(ref_out_l.logits, rejected_in["labels"])
        del ref_out_l

        model.set_adapter("default")
        metrics = compute_ln_dpo_nll_loss(pi_w, pi_l, ref_w, ref_l, beta=beta, nll_weight=nll_weight)
        tot_loss += metrics["loss"].item()
        tot_dpo += metrics["dpo_loss"].item()
        tot_nll += metrics["nll_loss"].item()
        tot_margin += metrics["reward_margin"].item()
        acc_val = metrics["reward_acc"].item()
        tot_acc += acc_val
        n += 1

        is_aok = str(rec.get("source", "")).lower() == "aokvqa" or str(rec.get("id", "")).startswith("aokvqa")
        is_cap = str(rec.get("task", "")).lower() == "caption"
        if is_aok:
            aok_acc += acc_val
            aok_n += 1
        else:
            halo_acc += acc_val
            halo_n += 1

        if is_cap:
            cap_acc += acc_val
            cap_n += 1
        else:
            vqa_acc += acc_val
            vqa_n += 1

        if rec.get("gt_decision") == "preserve":
            pres_acc += acc_val
            pres_n += 1
        else:
            corr_acc += acc_val
            corr_n += 1

        del chosen_in, rejected_in

    model.train()
    if n == 0:
        return {
            "val_loss": 999.0, "val_dpo_loss": 999.0, "val_nll_loss": 999.0, "val_margin": 0.0,
            "val_reward_pairwise_acc": 0.0, "val_halo_pairwise_acc": 0.0, "val_aokvqa_pairwise_acc": 0.0,
            "val_caption_pairwise_acc": 0.0, "val_vqa_pairwise_acc": 0.0,
            "val_pres_pairwise_acc": 0.0, "val_corr_pairwise_acc": 0.0, "val_balanced_pairwise_acc": 0.0,
        }
    val_pres = (pres_acc / pres_n * 100.0) if pres_n > 0 else 0.0
    val_corr = (corr_acc / corr_n * 100.0) if corr_n > 0 else 0.0
    val_bal = (val_pres + val_corr) / 2.0 if (pres_n > 0 and corr_n > 0) else (tot_acc / n * 100.0)
    return {
        "val_loss": tot_loss / n,
        "val_dpo_loss": tot_dpo / n,
        "val_nll_loss": tot_nll / n,
        "val_margin": tot_margin / n,
        "val_reward_pairwise_acc": (tot_acc / n) * 100.0,
        "val_halo_pairwise_acc": (halo_acc / halo_n * 100.0) if halo_n > 0 else 0.0,
        "val_aokvqa_pairwise_acc": (aok_acc / aok_n * 100.0) if aok_n > 0 else 0.0,
        "val_caption_pairwise_acc": (cap_acc / cap_n * 100.0) if cap_n > 0 else 0.0,
        "val_vqa_pairwise_acc": (vqa_acc / vqa_n * 100.0) if vqa_n > 0 else 0.0,
        "val_pres_pairwise_acc": val_pres,
        "val_corr_pairwise_acc": val_corr,
        "val_balanced_pairwise_acc": val_bal,
    }


def evaluate_halo_generation(
    model: Any,
    processor: Any,
    val_records: List[Dict[str, Any]],
    device: torch.device,
    max_eval_samples: int = 100,
) -> Dict[str, Any]:
    """
    Evaluates real generation-based classification performance on the HALO validation split.
    Uses greedy decoding with robust JSON parsing, computing the actual confusion matrix (TP, TN, FP, FN),
    strict accuracy, clean preservation rate, hallucination recall, and binary Generation Macro F1.
    Invalid or unparseable outputs are strictly penalized as incorrect predictions.
    """
    import re
    from qwen_vl_utils import process_vision_info
    model.eval()
    model.set_adapter("default")

    # Filter strictly to native HALO records; evaluate 100% of the HALO validation set without class truncation
    halo_recs = [r for r in val_records if r.get("source") in ("halo", "halloc")]
    eval_subset = halo_recs

    if not eval_subset:
        model.train()
        return {
            "gen_strict_acc": 0.0, "gen_macro_f1": 0.0, "gen_pres_rate": 0.0, "gen_hal_recall": 0.0,
            "tp": 0, "tn": 0, "fp": 0, "fn": 0, "attempted": 0, "successful": 0, "invalid": 0,
        }

    tp, tn, fp, fn = 0, 0, 0, 0
    attempted, successful, invalid = 0, 0, 0

    for rec in eval_subset:
        attempted += 1
        try:
            image = Image.open(rec["image_path"]).convert("RGB")
            sys_prompt = rec.get("system_prompt", SYSTEM_PROMPT)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": rec["user_prompt"]},
                ]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, padding=False, return_tensors="pt").to(device)

            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=192, do_sample=False)
            prompt_len = inputs["input_ids"].shape[1]
            gen_text = processor.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()

            # Robust JSON extraction and decision parsing (aligned with eval_mhalubench_vqafix)
            pred_dec = "invalid"
            clean_text = gen_text.strip()
            if "```json" in clean_text:
                m_code = re.search(r"```json\s*(.*?)\s*```", clean_text, re.DOTALL)
                if m_code:
                    clean_text = m_code.group(1).strip()
            elif "```" in clean_text:
                m_code = re.search(r"```\s*(.*?)\s*```", clean_text, re.DOTALL)
                if m_code:
                    clean_text = m_code.group(1).strip()

            try:
                data = json.loads(clean_text)
                if isinstance(data, dict) and "decision" in data:
                    cand_d = str(data["decision"]).strip().lower()
                    if cand_d in ("preserve", "correct"):
                        pred_dec = cand_d
            except Exception:
                pass

            if pred_dec == "invalid":
                decision_match = re.search(r'"decision"\s*:\s*"([^"]+)"', gen_text, re.IGNORECASE)
                if decision_match:
                    cand_d = decision_match.group(1).strip().lower()
                    if cand_d in ("preserve", "correct"):
                        pred_dec = cand_d

            if pred_dec in ("preserve", "correct"):
                successful += 1
            else:
                invalid += 1

            gt_dec = str(rec.get("gt_decision", "")).strip().lower()
            if gt_dec == "correct":
                if pred_dec == "correct":
                    tp += 1
                else:
                    fn += 1  # invalid or preserve counts as failed detection
            else:
                if pred_dec == "preserve":
                    tn += 1
                else:
                    fp += 1  # invalid or correct counts as false alarm
            del inputs, out_ids
        except Exception:
            invalid += 1
            if rec.get("gt_decision") == "correct":
                fn += 1
            else:
                fp += 1
            continue

    model.train()
    total = tp + tn + fp + fn
    if total == 0:
        return {
            "gen_strict_acc": 0.0, "gen_macro_f1": 0.0, "gen_pres_rate": 0.0, "gen_hal_recall": 0.0,
            "tp": 0, "tn": 0, "fp": 0, "fn": 0, "attempted": attempted, "successful": successful, "invalid": invalid,
        }

    strict_acc = (tp + tn) / total * 100.0
    pres_rate = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0
    hal_recall = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0

    prec_hal = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec_hal = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1_hal = (2 * prec_hal * rec_hal / (prec_hal + rec_hal)) if (prec_hal + rec_hal) > 0 else 0.0

    prec_pres = (tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    rec_pres = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1_pres = (2 * prec_pres * rec_pres / (prec_pres + rec_pres)) if (prec_pres + rec_pres) > 0 else 0.0

    macro_f1 = (f1_hal + f1_pres) / 2.0 * 100.0

    return {
        "gen_strict_acc": strict_acc,
        "gen_macro_f1": macro_f1,
        "gen_pres_rate": pres_rate,
        "gen_hal_recall": hal_recall,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "attempted": attempted, "successful": successful, "invalid": invalid,
    }


def main():
    parser = argparse.ArgumentParser(description="HALO-Qwen Stage-2 Length-Normalized DPO Trainer.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--sft-adapter", default=DEFAULT_SFT_ADAPTER)
    parser.add_argument("--pairs-file", default=DEFAULT_PAIRS_FILE)
    parser.add_argument("--val-file", default=None, help="Separate validation pairs file.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--nll-weight", type=float, default=0.5)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-pixels", type=int, default=512 * 28 * 28)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--eval-every-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--confirm-dpo", action="store_true")
    args = parser.parse_args()

    if not args.confirm_dpo:
        logger.error("SAFETY GUARD: Pass --confirm-dpo to launch GPU Stage-2 LN-DPO training.")
        sys.exit(1)

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu}")
    free_gb = torch.cuda.mem_get_info(args.gpu)[0] / (1024 ** 3)
    total_gb = torch.cuda.mem_get_info(args.gpu)[1] / (1024 ** 3)
    logger.info(f"GPU {args.gpu} Preflight: {free_gb:.2f} GB free / {total_gb:.2f} GB total.")
    if free_gb < 16.0:
        raise RuntimeError(f"ABORTING: Only {free_gb:.2f} GB free VRAM.")

    if args.val_file and os.path.exists(args.val_file):
        logger.info(f"Loading separate training file: {args.pairs_file}")
        with open(args.pairs_file, "r", encoding="utf-8") as f:
            train_records = [json.loads(line) for line in f if line.strip()]
        logger.info(f"Loading separate validation file: {args.val_file}")
        with open(args.val_file, "r", encoding="utf-8") as f:
            val_records = [json.loads(line) for line in f if line.strip()]
        logger.info(f"Using separate datasets: Train={len(train_records)}, Val={len(val_records)}")
    else:
        train_records, val_records = load_and_split_pairs(args.pairs_file, val_ratio=0.1, seed=args.seed, max_pairs=args.max_pairs)

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig, get_cosine_schedule_with_warmup
    from peft import PeftModel, prepare_model_for_kbit_training

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(args.model_path, max_pixels=args.max_pixels)
    asst_header_ids = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map={"": args.gpu},
        torch_dtype=torch.bfloat16,
    )
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    model = PeftModel.from_pretrained(base_model, args.sft_adapter, adapter_name="default", is_trainable=True)
    model.load_adapter(args.sft_adapter, adapter_name="ref", is_trainable=False)

    trainable_params = []
    for name, param in model.named_parameters():
        if ".ref." in name or "lora_" not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
            trainable_params.append(param)

    model.set_adapter("default")
    model.enable_input_require_grads()
    n_train = sum(p.numel() for p in trainable_params)
    logger.info(f"Dual-Adapter LN-DPO Ready! Trainable params: {n_train:,} | beta={args.beta} | nll={args.nll_weight} | lr={args.lr}")

    total_opt_steps = max(1, math.ceil(len(train_records) * args.epochs / args.grad_accum))
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(5, int(total_opt_steps * 0.1)),
        num_training_steps=total_opt_steps,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    init_val = evaluate_dpo(model, processor, val_records, asst_header_ids, args.max_length, args.beta, args.nll_weight, device)
    init_gen = evaluate_halo_generation(model, processor, val_records, device, max_eval_samples=100)
    logger.info(
        f"[INIT VAL] loss={init_val['val_loss']:.4f} | margin={init_val['val_margin']:.4f} | "
        f"pairwise_acc={init_val['val_reward_pairwise_acc']:.1f}% | "
        f"gen_macro_f1={init_gen['gen_macro_f1']:.1f}% | gen_acc={init_gen['gen_strict_acc']:.1f}%"
    )
    best_val_loss = init_val["val_loss"]
    best_balanced_acc = init_val.get("val_balanced_pairwise_acc", 0.0)
    best_macro_f1 = init_gen.get("gen_macro_f1", 0.0)
    history = [{"step": 0, **init_val, **init_gen}]

    global_step = 0
    accum_count = 0
    oom_count = 0
    skipped_count = 0
    running = {"loss": 0.0, "dpo": 0.0, "nll": 0.0, "margin": 0.0, "acc": 0.0, "n": 0}
    model.train()
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        epoch_recs = list(train_records)
        rng.shuffle(epoch_recs)

        for idx, rec in enumerate(epoch_recs, start=1):
            try:
                image = Image.open(rec["image_path"]).convert("RGB")
                sys_prompt = rec.get("system_prompt", SYSTEM_PROMPT)
                chosen_in = prepare_single_response_inputs(processor, image, rec["user_prompt"], rec["chosen"], asst_header_ids, args.max_length, device, system_prompt=sys_prompt)
                rejected_in = prepare_single_response_inputs(processor, image, rec["user_prompt"], rec["rejected"], asst_header_ids, args.max_length, device, system_prompt=sys_prompt)
            except Exception as e:
                skipped_count += 1
                logger.warning(f"Skipping pair {rec.get('id')}: {e}")
                continue

            try:
                # 1. Reference model forward pass strictly in EVAL mode (disables LoRA dropout for deterministic scores)
                model.eval()
                with torch.no_grad():
                    model.set_adapter("ref")
                    ref_out_w = model(**{k: v for k, v in chosen_in.items() if k != "labels"}, use_cache=False)
                    _, ref_w = compute_masked_logps(ref_out_w.logits, chosen_in["labels"])
                    del ref_out_w
                    ref_out_l = model(**{k: v for k, v in rejected_in.items() if k != "labels"}, use_cache=False)
                    _, ref_l = compute_masked_logps(ref_out_l.logits, rejected_in["labels"])
                    del ref_out_l

                # 2. Policy model forward pass in TRAIN mode with gradients
                model.train()
                model.set_adapter("default")
                for p in trainable_params:
                    p.requires_grad = True
                pol_out_w = model(**{k: v for k, v in chosen_in.items() if k != "labels"}, use_cache=False)
                _, pi_w = compute_masked_logps(pol_out_w.logits, chosen_in["labels"])
                del pol_out_w
                pol_out_l = model(**{k: v for k, v in rejected_in.items() if k != "labels"}, use_cache=False)
                _, pi_l = compute_masked_logps(pol_out_l.logits, rejected_in["labels"])
                del pol_out_l

                metrics = compute_ln_dpo_nll_loss(pi_w, pi_l, ref_w, ref_l, beta=args.beta, nll_weight=args.nll_weight)
                (metrics["loss"] / args.grad_accum).backward()
            except torch.cuda.OutOfMemoryError:
                oom_count += 1
                logger.warning(f"OOM on outlier pair {rec.get('id')} (Total OOMs: {oom_count}); zeroing gradient and resetting accumulation counter.")
                optimizer.zero_grad()
                accum_count = 0  # CRITICAL FIX: reset counter to prevent corrupt gradient scaling!
                torch.cuda.empty_cache()
                continue

            running["loss"] += metrics["loss"].item()
            running["dpo"] += metrics["dpo_loss"].item()
            running["nll"] += metrics["nll_loss"].item()
            running["margin"] += metrics["reward_margin"].item()
            running["acc"] += metrics["reward_acc"].item()
            running["n"] += 1
            accum_count += 1
            del chosen_in, rejected_in

            is_final_sample = (idx == len(epoch_recs))
            if accum_count >= args.grad_accum or (is_final_sample and accum_count > 0):
                # If final partial batch has fewer samples than grad_accum, rescale gradients properly
                if accum_count < args.grad_accum:
                    scale = args.grad_accum / accum_count
                    for p in trainable_params:
                        if p.grad is not None:
                            p.grad.data.mul_(scale)

                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
                if global_step == 0 or global_step % 10 == 0:
                    logger.info(f"[GRAD CHECK] step={global_step+1} | grad_norm={grad_norm:.4f}")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                global_step += 1
                accum_count = 0

                if global_step == 1 or global_step % 5 == 0 or global_step == total_opt_steps:
                    rn = max(1, running["n"])
                    logger.info(
                        f"[Ep {epoch} | Step {global_step}/{total_opt_steps}] "
                        f"loss={running['loss']/rn:.4f} | dpo={running['dpo']/rn:.4f} | "
                        f"nll={running['nll']/rn:.4f} | margin={running['margin']/rn:.4f} | "
                        f"acc={running['acc']/rn*100:.1f}% | lr={scheduler.get_last_lr()[0]:.2e}"
                    )
                    running = {"loss": 0.0, "dpo": 0.0, "nll": 0.0, "margin": 0.0, "acc": 0.0, "n": 0}

                if global_step % args.eval_every_steps == 0 or global_step == total_opt_steps:
                    val_res = evaluate_dpo(model, processor, val_records, asst_header_ids, args.max_length, args.beta, args.nll_weight, device)
                    gen_res = evaluate_halo_generation(model, processor, val_records, device, max_eval_samples=100)
                    logger.info(
                        f"[VAL Step {global_step}] Loss: {val_res['val_loss']:.4f} | Margin: {val_res['val_margin']:.4f} | "
                        f"Pairwise Bal Acc: {val_res['val_balanced_pairwise_acc']:.1f}% "
                        f"[HALO: {val_res['val_halo_pairwise_acc']:.1f}% | AOK: {val_res['val_aokvqa_pairwise_acc']:.1f}% | "
                        f"Cap: {val_res['val_caption_pairwise_acc']:.1f}% | VQA: {val_res['val_vqa_pairwise_acc']:.1f}%]"
                    )
                    logger.info(
                        f"[GEN CLASSIFICATION Step {global_step}] Macro F1: {gen_res['gen_macro_f1']:.1f}% | Strict Acc: {gen_res['gen_strict_acc']:.1f}% | "
                        f"Pres Rate: {gen_res['gen_pres_rate']:.1f}% | Hal Recall: {gen_res['gen_hal_recall']:.1f}% | "
                        f"(TP={gen_res['tp']}, TN={gen_res['tn']}, FP={gen_res['fp']}, FN={gen_res['fn']})"
                    )
                    history.append({"step": global_step, **val_res, **gen_res})

                    gen_f1 = gen_res["gen_macro_f1"]
                    if gen_f1 > best_macro_f1 or (gen_f1 == best_macro_f1 and val_res["val_balanced_pairwise_acc"] > best_balanced_acc):
                        best_macro_f1 = gen_f1
                        best_balanced_acc = val_res["val_balanced_pairwise_acc"]
                        best_val_loss = val_res["val_loss"]
                        model.set_adapter("default")
                        model.save_pretrained(out_dir, selected_adapters=["default"])
                        processor.save_pretrained(out_dir)
                        logger.info(
                            f"*** NEW BEST LN-DPO ADAPTER SAVED to {out_dir} "
                            f"(Macro F1={best_macro_f1:.1f}%, Strict Acc={gen_res['gen_strict_acc']:.1f}%, val_loss={best_val_loss:.4f}) ***"
                        )

        # CRITICAL FIX: Post-loop flush to ensure NO accumulated gradients are orphaned if final samples skip
        if accum_count > 0:
            scale = args.grad_accum / accum_count
            for p in trainable_params:
                if p.grad is not None:
                    p.grad.data.mul_(scale)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            torch.cuda.empty_cache()
            global_step += 1
            accum_count = 0
            logger.info(f"[POST-EPOCH FLUSH] Final gradient step {global_step} completed (grad_norm={grad_norm:.4f}).")

    # Explicit final evaluation after all optimizer updates have completed
    logger.info("[FINAL EVALUATION] Running post-training evaluation across validation splits...")
    final_val = evaluate_dpo(model, processor, val_records, asst_header_ids, args.max_length, args.beta, args.nll_weight, device)
    final_gen = evaluate_halo_generation(model, processor, val_records, device, max_eval_samples=100)
    logger.info(
        f"[FINAL EVALUATION] Val Loss: {final_val['val_loss']:.4f} | "
        f"Pairwise Bal Acc: {final_val['val_balanced_pairwise_acc']:.1f}% | "
        f"Gen Macro F1: {final_gen['gen_macro_f1']:.1f}% | Strict Acc: {final_gen['gen_strict_acc']:.1f}% "
        f"(Attempted: {final_gen['attempted']}, Valid: {final_gen['successful']}, Invalid: {final_gen['invalid']})"
    )
    final_f1 = final_gen.get("gen_macro_f1", 0.0)
    final_bal_acc = final_val.get("val_balanced_pairwise_acc", 0.0)
    if final_f1 > best_macro_f1 or (final_f1 == best_macro_f1 and final_bal_acc > best_balanced_acc):
        best_macro_f1 = final_f1
        best_balanced_acc = final_bal_acc
        best_val_loss = final_val["val_loss"]
        model.set_adapter("default")
        model.save_pretrained(out_dir, selected_adapters=["default"])
        processor.save_pretrained(out_dir)
        logger.info(f"*** FINAL BEST ADAPTER SAVED to {out_dir} (Macro F1={best_macro_f1:.1f}%, Bal Acc={best_balanced_acc:.1f}%) ***")

    if not (out_dir / "adapter_config.json").exists():
        model.set_adapter("default")
        model.save_pretrained(out_dir, selected_adapters=["default"])
        processor.save_pretrained(out_dir)

    # Save final checkpoint separately
    final_dir = Path(str(out_dir).replace("best_adapter", "final_adapter"))
    final_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    model.save_pretrained(final_dir, selected_adapters=["default"])
    processor.save_pretrained(final_dir)
    logger.info(f"*** FINAL CHECKPOINT SAVED SEPARATELY to: {final_dir} ***")

    (out_dir / "dpo_training_history.json").write_text(json.dumps({
        "sft_adapter": args.sft_adapter,
        "pairs_file": args.pairs_file,
        "train_pairs": len(train_records),
        "val_pairs": len(val_records),
        "best_val_loss": best_val_loss,
        "beta": args.beta,
        "nll_weight": args.nll_weight,
        "lr": args.lr,
        "length_normalized": True,
        "history": history,
    }, indent=2), encoding="utf-8")
    logger.info("=" * 80)
    logger.info(f"LN-DPO TRAINING COMPLETE! Best adapter saved cleanly to: {out_dir}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
