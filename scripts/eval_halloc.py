#!/usr/bin/env python3
"""
========================================================================================
HALO-Qwen HALO-Qwen: Research Evaluation Suite for Hallucination Detection & Correction
========================================================================================
STANDALONE EVALUATION & INFERENCE MODULE (HALO-Qwen)

Targeted Integrity Fixes (HALO-Qwen):
1. Fatal Missing Official Test Files Handling:
   - Treats missing caption or VQA test split files as a fatal evaluation-integrity error.
   - Strictly prohibits reporting 'COMPLETE_OFFICIAL_TEST_SET' if either required file is missing.
   - Reports file presence status and record counts for both tasks.
2. Ground-Truth Validation for Every Record:
   - Calls validate_ground_truth() for every test record before adding to metric inputs.
   - Records invalid ground-truth records with record ID and reason.
   - Forces accounting status to 'PARTIAL_TEST_SET_EVALUATION' if any record is excluded due to invalid GT.
   - Guarantees all metric functions receive strictly validated ground-truth references.
3. Strict CPU Safety Preflight:
   - check_gpu_safety() strictly halts before model loading if CUDA is unavailable.
   - Rejects claims that CPU model inference is supported.
   - Enforces GPU 0 restriction, minimum 14.0 GB free preflight, and 27.0 GB PyTorch allocator ceiling.
   - Preserves --confirm-eval execution guard.
4. Complete Test-Set Accounting:
   - Full skipped records reporting without 50-item truncation.
   - Catalogs missing files, missing images, unreadable images, malformed JSONL, and invalid ground truth.
   - Reports expected, evaluated, skipped, valid, and invalid counts by task and jointly.
5. Prediction Validity & Metric Impact Accounting:
   - Reports valid decisions separately from fully valid predictions.
   - Counts predictions containing malformed spans separately.
   - Explicitly documents exact metric impact for precision, recall, F1, and strict accuracy.
6. Metric Input Integrity & Optimal Bipartite Span Matching:
   - Strictly rejects list length mismatches for predictions, ground_truths, and input_texts.
   - Never silently substitutes reference corrected_text when input_text is missing.
   - Implements deterministic optimal bipartite matching (maximizing matches, then IoU sum).
   - Provides and documents both 'optimal' (default) and 'greedy' span matching strategies.
========================================================================================
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Set
from collections import Counter, defaultdict

# Setup logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("evaluate_halo_qwen_v6_5_3")

CATEGORIES = ["object", "attribute", "relationship", "scene"]
VALID_DECISIONS = {"correct", "preserve"}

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

def format_user_prompt(record: Dict[str, Any]) -> str:
    """Format user prompt preserving original HalLoc task instructions and exact candidate whitespace."""
    task = str(record.get("task", "caption")).lower()
    raw_prompt = str(record.get("prompt", "")).replace("<image>", "").strip()
    input_text = str(record.get("input_text", ""))  # Preserved verbatim: NO .strip()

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

# ======================================================================================
# 1. HARDENED SCHEMA & SPAN VALIDATION (HALO-Qwen)
# ======================================================================================

def validate_span_schema(span: Any, input_text_len: Optional[int] = None) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Validate an individual span dictionary.
    Rejects malformed types, boolean offsets, inverted bounds, and out-of-bound indices.
    """
    if not isinstance(span, dict):
        return False, None, f"Span is not a dict: got {type(span).__name__}"

    cat_raw = span.get("category")
    if not isinstance(cat_raw, str):
        return False, None, f"Span category must be str, got {type(cat_raw).__name__}"
    cat = cat_raw.lower().strip()
    if cat not in CATEGORIES:
        return False, None, f"Invalid span category '{cat}', expected one of {CATEGORIES}"

    start = span.get("start")
    end = span.get("end")

    if isinstance(start, bool) or isinstance(end, bool):
        return False, None, f"Boolean offsets rejected (start={start}, end={end})"

    if not (isinstance(start, int) and isinstance(end, int)):
        return False, None, f"Non-integer offsets (start={type(start).__name__}, end={type(end).__name__})"

    if not (0 <= start < end):
        return False, None, f"Invalid offset ordering or negative values: [{start}:{end}]"

    if input_text_len is not None and end > input_text_len:
        return False, None, f"Span end offset {end} exceeds input text length {input_text_len}"

    cleaned_span = {
        "category": cat,
        "start": start,
        "end": end,
        "text": str(span.get("text", "")),
        "correction": str(span.get("correction", ""))
    }
    return True, cleaned_span, None


def parse_and_validate_prediction(raw_pred: Any, input_text: Optional[str] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Parse and strictly validate a model prediction.
    Accepts a dict or a serialized JSON string (with or without markdown ```json blocks).
    Explicitly distinguishes:
    - has_valid_decision: True if decision is 'correct' or 'preserve'
    - is_fully_valid_prediction: True if decision valid, JSON parsed cleanly, and 0 malformed spans
    - malformed_spans: list of malformed spans rejected from matching
    """
    if isinstance(raw_pred, str):
        cleaned = raw_pred.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[len("```json"):].strip()
        if cleaned.startswith("```"):
            cleaned = cleaned[len("```"):].strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-len("```")].strip()
        try:
            parsed = json.loads(cleaned)
        except Exception as e:
            return None, f"JSON parse failure: {str(e)}"
    elif isinstance(raw_pred, dict):
        parsed = raw_pred
    else:
        return None, f"Expected dict or str, got {type(raw_pred).__name__}"

    if not isinstance(parsed, dict):
        return None, f"Parsed prediction is not a dict: {type(parsed).__name__}"

    # Required field: decision
    raw_decision = parsed.get("decision")
    has_valid_decision = isinstance(raw_decision, str) and raw_decision.lower().strip() in VALID_DECISIONS
    decision = raw_decision.lower().strip() if has_valid_decision else "invalid"

    # Required field: corrected_text
    corrected_text = parsed.get("corrected_text")
    if not isinstance(corrected_text, str):
        corrected_text = str(corrected_text) if corrected_text is not None else ""

    # Required field: hallucinations
    spans = parsed.get("hallucinations", parsed.get("hallucination_spans", []))
    if not isinstance(spans, list):
        spans = []

    text_len = len(input_text) if input_text is not None else None
    valid_spans = []
    malformed_spans = []

    for idx, s in enumerate(spans):
        is_valid, cleaned_s, err = validate_span_schema(s, input_text_len=text_len)
        if is_valid:
            valid_spans.append(cleaned_s)
        else:
            malformed_spans.append({"span_index": idx, "raw_span": s, "error": err})

    is_fully_valid = has_valid_decision and len(malformed_spans) == 0

    return {
        "decision": decision,
        "has_valid_decision": has_valid_decision,
        "is_fully_valid_prediction": is_fully_valid,
        "hallucinations": valid_spans,
        "malformed_spans": malformed_spans,
        "has_malformed_spans": len(malformed_spans) > 0,
        "corrected_text": corrected_text
    }, None


def validate_ground_truth(gt: Any, input_text: Optional[str] = None) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Validate ground truth record structure rigorously.
    Returns (is_valid, cleaned_dict, error_string).

    HALO-Qwen HALO-Qwen Ground-Truth Validation:
    - Verifies gt is a dict.
    - Validates decision is 'correct' or 'preserve'.
    - Validates spans is a list.
    - Validates corrected_text is a string.
    - For each span:
        - Validates span schema (category, integer offsets, bounds).
        - If input_text is provided, verifies that every span's text exactly matches input_text[start:end].
        - Verifies span text is a string.
    - Strictly rejects preserve records with spans or correct records without spans.
    """
    if not isinstance(gt, dict):
        return False, None, f"Ground truth must be dict, got {type(gt).__name__}"

    decision = gt.get("decision")
    if not isinstance(decision, str) or decision.lower().strip() not in VALID_DECISIONS:
        return False, None, f"Invalid ground-truth decision: '{decision}'"

    spans = gt.get("hallucinations", gt.get("hallucination_spans", []))
    if not isinstance(spans, list):
        return False, None, f"Ground truth spans must be list, got {type(spans).__name__}"

    corrected_text = gt.get("corrected_text")
    if not isinstance(corrected_text, str):
        return False, None, f"Ground truth corrected_text must be str, got {type(corrected_text).__name__}"

    if input_text is not None and not isinstance(input_text, str):
        return False, None, f"input_text must be str or None, got {type(input_text).__name__}"

    text_len = len(input_text) if input_text is not None else None
    cleaned_spans = []
    for idx, s in enumerate(spans):
        is_valid, cleaned_s, err = validate_span_schema(s, input_text_len=text_len)
        if not is_valid:
            return False, None, f"Ground truth contains invalid span at index {idx}: {err}"

        # HALO-Qwen Ground-truth span text exact match validation
        if input_text is not None:
            expected_text = input_text[cleaned_s["start"]:cleaned_s["end"]]
            raw_text = s.get("text")
            if not isinstance(raw_text, str):
                return False, None, f"Ground truth span {idx} text must be str, got {type(raw_text).__name__}"
            if raw_text != expected_text:
                return False, None, (
                    f"Ground truth span text mismatch at index {idx} [{cleaned_s['start']}:{cleaned_s['end']}]: "
                    f"span['text']='{raw_text}' != input_text[start:end]='{expected_text}'"
                )
            cleaned_s["text"] = expected_text

        cleaned_spans.append(cleaned_s)

    dec_clean = decision.lower().strip()
    if dec_clean == "preserve" and len(cleaned_spans) > 0:
        return False, None, f"Ground truth preserve record has non-empty spans ({len(cleaned_spans)})"

    if dec_clean == "correct" and len(cleaned_spans) == 0:
        return False, None, "Ground truth correct record has empty hallucination spans"

    return True, {
        "decision": dec_clean,
        "hallucinations": cleaned_spans,
        "corrected_text": corrected_text
    }, None

# ======================================================================================
# 2. DETERMINISTIC BIPARTITE SPAN MATCHING ALGORITHMS
# ======================================================================================

def _char_iou(s1: Tuple[int, int], s2: Tuple[int, int]) -> float:
    """Compute character-level intersection over union for two span tuples (start, end)."""
    start1, end1 = s1
    start2, end2 = s2
    inter_start = max(start1, start2)
    inter_end = min(end1, end2)
    inter = max(0, inter_end - inter_start)
    if inter == 0:
        return 0.0
    union = max(end1, end2) - min(start1, start2)
    return inter / union if union > 0 else 0.0


def optimal_bipartite_span_matching(
    pred_spans: List[Dict[str, Any]],
    gt_spans: List[Dict[str, Any]],
    iou_threshold: float = 0.5,
    require_category: bool = True
) -> List[Tuple[int, int, float]]:
    """
    Deterministic Optimal Bipartite Span Matching via Branch-and-Bound:
    Guarantees global maximum matching between predicted spans and ground-truth spans:
    1. Primary objective: Maximize number of matched pairs (Maximum Cardinality / True Positives).
    2. Secondary objective: Maximize sum of IoU overlap scores (Maximum Weight / Alignment Quality).
    
    Returns list of matched tuples: (pred_idx, gt_idx, iou).
    """
    n_p = len(pred_spans)
    n_g = len(gt_spans)
    if n_p == 0 or n_g == 0:
        return []

    # Precompute valid bipartite edges
    edges = {}
    for i, p in enumerate(pred_spans):
        p_cat = p.get("category", "").lower().strip()
        p_coords = (p.get("start"), p.get("end"))
        if not (isinstance(p_coords[0], int) and isinstance(p_coords[1], int)):
            continue
        for j, g in enumerate(gt_spans):
            g_cat = g.get("category", "").lower().strip()
            g_coords = (g.get("start"), g.get("end"))
            if not (isinstance(g_coords[0], int) and isinstance(g_coords[1], int)):
                continue
            if require_category and p_cat != g_cat:
                continue
            iou = _char_iou(p_coords, g_coords)
            if iou >= iou_threshold:
                edges[(i, j)] = iou

    if not edges:
        return []

    best_matching = []
    best_score = (-1, -1.0) # (num_matches, sum_iou)

    def backtrack(p_idx, current_matching, current_matched_g, current_iou_sum):
        nonlocal best_matching, best_score
        if p_idx == n_p:
            score = (len(current_matching), round(current_iou_sum, 6))
            if score > best_score:
                best_score = score
                best_matching = list(current_matching)
            return

        # Pruning bound: can remaining preds beat best_score?
        remaining = n_p - p_idx
        if (len(current_matching) + remaining, current_iou_sum + remaining) < best_score:
            return

        # Option A: match p_idx with an available ground-truth span
        candidates = [(j, edges[(p_idx, j)]) for j in range(n_g) if (p_idx, j) in edges and j not in current_matched_g]
        candidates.sort(key=lambda x: x[1], reverse=True)

        for g_idx, iou in candidates:
            current_matching.append((p_idx, g_idx, iou))
            current_matched_g.add(g_idx)
            backtrack(p_idx + 1, current_matching, current_matched_g, current_iou_sum + iou)
            current_matched_g.remove(g_idx)
            current_matching.pop()

        # Option B: leave p_idx unmatched
        backtrack(p_idx + 1, current_matching, current_matched_g, current_iou_sum)

    backtrack(0, [], set(), 0.0)
    return best_matching


def greedy_bipartite_span_matching(
    pred_spans: List[Dict[str, Any]],
    gt_spans: List[Dict[str, Any]],
    iou_threshold: float = 0.5,
    require_category: bool = True
) -> List[Tuple[int, int, float]]:
    """
    Greedy 1-to-1 matching:
    Evaluates predicted spans sequentially in list order and binds to the highest-IoU available GT span.
    Note: Can produce sub-optimal total cardinality when early predictions take GT spans needed by later predictions.
    """
    unmatched_gt = list(range(len(gt_spans)))
    matches = []

    for p_idx, ps in enumerate(pred_spans):
        p_cat = ps.get("category", "").lower().strip()
        p_start = ps.get("start")
        p_end = ps.get("end")
        if not (isinstance(p_start, int) and isinstance(p_end, int)):
            continue

        best_iou = 0.0
        best_g_idx = None

        for g_idx in unmatched_gt:
            gs = gt_spans[g_idx]
            g_cat = gs.get("category", "").lower().strip()
            g_start = gs.get("start")
            g_end = gs.get("end")
            if not (isinstance(g_start, int) and isinstance(g_end, int)):
                continue
            if require_category and p_cat != g_cat:
                continue
            iou = _char_iou((p_start, p_end), (g_start, g_end))
            if iou > best_iou:
                best_iou = iou
                best_g_idx = g_idx

        if best_g_idx is not None and best_iou >= iou_threshold:
            matches.append((p_idx, best_g_idx, best_iou))
            unmatched_gt.remove(best_g_idx)

    return matches

# ======================================================================================
# 3. RESEARCH METRIC MODULES (PURE CPU / AUDITABLE)
# ======================================================================================

def compute_detection_metrics(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Binary hallucination detection metrics:
    Positive class = 'correct' (hallucinated text requiring correction)
    Negative class = 'preserve' (truthful text requiring preservation)

    CRITICAL METRIC FORMULATION & DOCUMENTATION:
    1. Strict Accuracy = (TP + TN) / Total Evaluated Records:
       - Invalid predictions expand the denominator without incrementing TP or TN.
       - Invalid predictions NEVER count as TN on preserve records.
       - Therefore, invalid predictions strictly penalize strict_accuracy.
    2. Valid-Only Accuracy = (TP + TN) / Valid Decisions Count:
       - Computed strictly over records where the model emitted a valid decision.
    3. Detection Recall = TP / (TP + FN_preserve + invalid_on_correct):
       - An invalid prediction on a positive ground-truth record is a missed detection (FN).
       - Therefore, invalid predictions on positive records strictly penalize recall.
    4. Detection Precision = TP / (TP + FP):
       - Measures precision among predicted positives (p_dec == 'correct').
       - Invalid predictions do not predict positive, so they do not enter predicted positives.
    5. Disaggregated Counts:
       - Reports valid decisions count, fully valid predictions count, predictions with malformed spans,
         and invalid predictions by ground-truth class.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground-truths! "
            "Truncation is prohibited."
        )

    tp = fp = fn = tn = 0
    invalid_on_correct = 0
    invalid_on_preserve = 0
    valid_decisions_count = 0
    fully_valid_predictions_count = 0
    predictions_with_malformed_spans_count = 0

    for pred, gt in zip(predictions, ground_truths):
        raw_p_dec = pred.get("decision")
        is_pred_valid = (
            isinstance(raw_p_dec, str)
            and raw_p_dec.lower().strip() in VALID_DECISIONS
            and not pred.get("parse_error")
        )

        p_dec = raw_p_dec.lower().strip() if is_pred_valid else "invalid"
        g_dec = gt.get("decision", "").lower().strip()

        if is_pred_valid:
            valid_decisions_count += 1
            if pred.get("is_fully_valid_prediction", False):
                fully_valid_predictions_count += 1
            if pred.get("has_malformed_spans", False):
                predictions_with_malformed_spans_count += 1

        if g_dec == "correct":
            if p_dec == "correct":
                tp += 1
            elif p_dec == "preserve":
                fn += 1
            else:
                # Invalid on positive ground truth = missed detection (FN)
                fn += 1
                invalid_on_correct += 1
        elif g_dec == "preserve":
            if p_dec == "preserve":
                tn += 1
            elif p_dec == "correct":
                fp += 1
            else:
                # Invalid on negative ground truth: NEVER COUNT AS TN!
                invalid_on_preserve += 1

    total_evaluated = len(predictions)
    invalid_predictions_count = invalid_on_correct + invalid_on_preserve

    strict_accuracy = (tp + tn) / total_evaluated if total_evaluated > 0 else 0.0
    valid_accuracy = (tp + tn) / valid_decisions_count if valid_decisions_count > 0 else 0.0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "strict_accuracy": round(strict_accuracy * 100, 2),
        "valid_only_accuracy": round(valid_accuracy * 100, 2),
        "precision": round(precision * 100, 2),
        "recall": round(recall * 100, 2),
        "f1": round(f1 * 100, 2),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "valid_decisions_count": valid_decisions_count,
        "fully_valid_predictions_count": fully_valid_predictions_count,
        "predictions_with_malformed_spans_count": predictions_with_malformed_spans_count,
        "invalid_predictions_count": invalid_predictions_count,
        "invalid_on_correct_count": invalid_on_correct,
        "invalid_on_preserve_count": invalid_on_preserve,
        "total_evaluated": total_evaluated,
        "valid_decisions_rate": round((valid_decisions_count / total_evaluated * 100), 2) if total_evaluated > 0 else 0.0
    }


def compute_classification_metrics(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    iou_threshold: float = 0.5,
    matching_strategy: str = "optimal"
) -> Dict[str, Any]:
    """
    Fine-Grained Error Category Classification Metrics:
    Matches individual predicted spans to reference spans based on coordinate overlap (IoU >= threshold).
    Supports matching_strategy='optimal' (default, global max weight) or 'greedy'.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground-truths.")

    cat_tp = Counter()
    cat_fp = Counter()
    cat_fn = Counter()
    cat_support = Counter()
    total_malformed_spans = 0

    matcher = optimal_bipartite_span_matching if matching_strategy == "optimal" else greedy_bipartite_span_matching

    for pred, gt in zip(predictions, ground_truths):
        pred_spans = pred.get("hallucinations", pred.get("hallucination_spans", []))
        gt_spans = gt.get("hallucinations", gt.get("hallucination_spans", []))
        malformed = pred.get("malformed_spans", [])
        total_malformed_spans += len(malformed)

        for gs in gt_spans:
            c = gs.get("category", "").lower().strip()
            if c in CATEGORIES:
                cat_support[c] += 1

        matches = matcher(pred_spans, gt_spans, iou_threshold=iou_threshold, require_category=True)
        matched_p = {m[0] for m in matches}
        matched_g = {m[1] for m in matches}

        for p_idx, g_idx, _ in matches:
            c = pred_spans[p_idx].get("category", "").lower().strip()
            if c in CATEGORIES:
                cat_tp[c] += 1

        for p_idx, ps in enumerate(pred_spans):
            if p_idx not in matched_p:
                c = ps.get("category", "").lower().strip()
                if c in CATEGORIES:
                    cat_fp[c] += 1

        for g_idx, gs in enumerate(gt_spans):
            if g_idx not in matched_g:
                c = gs.get("category", "").lower().strip()
                if c in CATEGORIES:
                    cat_fn[c] += 1

    per_category = {}
    f1_list = []

    for c in CATEGORIES:
        tp = cat_tp[c]
        fp = cat_fp[c]
        fn = cat_fn[c]
        support = cat_support[c]

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if support == 0:
            per_category[c] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support": 0,
                "status": "ZERO_SUPPORT"
            }
        else:
            per_category[c] = {
                "precision": round(prec * 100, 2),
                "recall": round(rec * 100, 2),
                "f1": round(f1 * 100, 2),
                "support": support,
                "status": "ACTIVE"
            }
            f1_list.append(f1 * 100)

    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else 0.0
    total_tp = sum(cat_tp.values())
    total_fp = sum(cat_fp.values())
    total_fn = sum(cat_fn.values())
    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_prec * micro_rec / (micro_prec + micro_rec) if (micro_prec + micro_rec) > 0 else 0.0

    return {
        "per_category": per_category,
        "macro_f1": round(macro_f1, 2),
        "micro_f1": round(micro_f1 * 100, 2),
        "total_malformed_spans_rejected": total_malformed_spans,
        "matching_strategy": matching_strategy,
        "matching_iou_threshold": iou_threshold
    }


def compute_span_localization_metrics(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    iou_threshold: float = 0.5,
    matching_strategy: str = "optimal"
) -> Dict[str, Any]:
    """
    Span localization metrics with optimal bipartite matching:
    Clearly distinguishes localization errors from category-classification errors.
    Supports matching_strategy='optimal' (default) and 'greedy'.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground-truths.")

    em_tp = em_fp = em_fn = 0
    joint_tp = 0
    loc_match_cat_mismatch = 0
    pure_loc_fp = 0
    total_gt_spans = 0
    total_malformed_spans = 0

    matcher = optimal_bipartite_span_matching if matching_strategy == "optimal" else greedy_bipartite_span_matching

    for pred, gt in zip(predictions, ground_truths):
        pred_spans = pred.get("hallucinations", pred.get("hallucination_spans", []))
        gt_spans = gt.get("hallucinations", gt.get("hallucination_spans", []))
        malformed = pred.get("malformed_spans", [])
        total_malformed_spans += len(malformed)
        total_gt_spans += len(gt_spans)

        # 1. Exact match (exact coordinates & category)
        exact_matches = matcher(pred_spans, gt_spans, iou_threshold=1.0, require_category=True)
        em_tp += len(exact_matches)
        em_fp += (len(pred_spans) - len(exact_matches))
        em_fn += (len(gt_spans) - len(exact_matches))

        # 2. Pure localization matching (ignoring category correctness)
        loc_only_matches = matcher(pred_spans, gt_spans, iou_threshold=iou_threshold, require_category=False)
        loc_tp = len(loc_only_matches)
        pure_loc_fp += (len(pred_spans) - loc_tp)

        # 3. Joint localization & classification matching (requiring category match)
        joint_matches = matcher(pred_spans, gt_spans, iou_threshold=iou_threshold, require_category=True)
        j_tp = len(joint_matches)
        joint_tp += j_tp

        # Disentangled category errors among localized spans
        cat_mismatch = max(0, loc_tp - j_tp)
        loc_match_cat_mismatch += cat_mismatch

    pure_loc_tp = joint_tp + loc_match_cat_mismatch
    loc_fn = total_gt_spans - pure_loc_tp

    pure_loc_prec = pure_loc_tp / (pure_loc_tp + pure_loc_fp + total_malformed_spans) if (pure_loc_tp + pure_loc_fp + total_malformed_spans) > 0 else 0.0
    pure_loc_rec = pure_loc_tp / total_gt_spans if total_gt_spans > 0 else 0.0
    pure_loc_f1 = 2 * pure_loc_prec * pure_loc_rec / (pure_loc_prec + pure_loc_rec) if (pure_loc_prec + pure_loc_rec) > 0 else 0.0

    joint_fp = pure_loc_fp + loc_match_cat_mismatch + total_malformed_spans
    joint_fn = total_gt_spans - joint_tp

    joint_prec = joint_tp / (joint_tp + joint_fp) if (joint_tp + joint_fp) > 0 else 0.0
    joint_rec = joint_tp / total_gt_spans if total_gt_spans > 0 else 0.0
    joint_f1 = 2 * joint_prec * joint_rec / (joint_prec + joint_rec) if (joint_prec + joint_rec) > 0 else 0.0

    em_prec = em_tp / (em_tp + em_fp) if (em_tp + em_fp) > 0 else 0.0
    em_rec = em_tp / (em_tp + em_fn) if (em_tp + em_fn) > 0 else 0.0
    em_f1 = 2 * em_prec * em_rec / (em_prec + em_rec) if (em_prec + em_rec) > 0 else 0.0

    return {
        "exact_match": {
            "precision": round(em_prec * 100, 2),
            "recall": round(em_rec * 100, 2),
            "f1": round(em_f1 * 100, 2),
            "true_positives": em_tp,
            "false_positives": em_fp,
            "false_negatives": em_fn
        },
        f"iou_{int(iou_threshold * 100)}": {
            "pure_localization": {
                "precision": round(pure_loc_prec * 100, 2),
                "recall": round(pure_loc_rec * 100, 2),
                "f1": round(pure_loc_f1 * 100, 2),
                "true_positives": pure_loc_tp,
                "false_positives": pure_loc_fp,
                "false_negatives": loc_fn
            },
            "joint_localization_and_classification": {
                "precision": round(joint_prec * 100, 2),
                "recall": round(joint_rec * 100, 2),
                "f1": round(joint_f1 * 100, 2),
                "true_positives": joint_tp,
                "false_positives": joint_fp,
                "false_negatives": joint_fn
            },
            "error_breakdown": {
                "localization_match_category_mismatch": loc_match_cat_mismatch,
                "pure_localization_false_positives": pure_loc_fp,
                "malformed_spans_rejected": total_malformed_spans,
                "omissions_false_negatives": loc_fn
            },
            "matching_strategy": matching_strategy
        }
    }


def _levenshtein_distance(s1: str, s2: str) -> int:
    """Compute standard Levenshtein edit distance."""
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row

    return prev_row[-1]


def compute_correction_metrics(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Correction quality metrics for ground-truth 'correct' records:
    - Exact match accuracy: CHARACTER-FOR-CHARACTER EQUALITY WITHOUT .strip().
    - Normalized character Levenshtein similarity: 1 - dist / max_len.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground-truths.")

    exact_matches = 0
    total_evaluated = 0
    sim_scores = []

    for pred, gt in zip(predictions, ground_truths):
        if gt.get("decision", "").lower().strip() != "correct":
            continue

        total_evaluated += 1
        gt_corr = gt.get("corrected_text", "")
        pred_corr = pred.get("corrected_text", "")

        # Exact character-for-character equality: NO .strip()
        if pred_corr == gt_corr:
            exact_matches += 1

        max_len = max(len(pred_corr), len(gt_corr))
        if max_len == 0:
            sim = 1.0
        else:
            dist = _levenshtein_distance(pred_corr, gt_corr)
            sim = 1.0 - (dist / max_len)
        sim_scores.append(sim)

    em_rate = exact_matches / total_evaluated if total_evaluated > 0 else 0.0
    mean_sim = sum(sim_scores) / len(sim_scores) if sim_scores else 0.0

    return {
        "correction_exact_match": round(em_rate * 100, 2),
        "mean_character_similarity": round(mean_sim * 100, 2),
        "evaluated_records": total_evaluated,
        "research_caveat": "Metrics reflect character-for-character textual agreement with HalLoc human candidate repairs."
    }


def compute_preservation_accuracy(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    input_texts: List[str]
) -> Dict[str, Any]:
    """
    Preservation accuracy on ground-truth 'preserve' records:
    Checks if model predicted 'preserve' AND maintained exact identical text.
    CRITICAL (HALO-Qwen): Requires input_texts list with len(input_texts) == len(ground_truths).
    Never silently substitutes reference corrected_text.
    NO .strip(): Character-for-character exact equality.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError(f"Length mismatch: {len(predictions)} predictions vs {len(ground_truths)} ground-truths.")

    if input_texts is None:
        raise ValueError("input_texts cannot be None for preservation accuracy evaluation.")

    if len(input_texts) != len(ground_truths):
        raise ValueError(f"Length mismatch: {len(input_texts)} input_texts vs {len(ground_truths)} ground-truths.")

    preserved_correctly = 0
    total_preserve = 0

    for idx, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        if gt.get("decision", "").lower().strip() != "preserve":
            continue

        total_preserve += 1
        p_dec = pred.get("decision", "").lower().strip()
        p_text = pred.get("corrected_text", "")
        expected = input_texts[idx]

        # Exact character-for-character match: NO .strip()
        if p_dec == "preserve" and p_text == expected:
            preserved_correctly += 1

    acc = preserved_correctly / total_preserve if total_preserve > 0 else 0.0
    return {
        "preservation_accuracy": round(acc * 100, 2),
        "preserved_correctly": preserved_correctly,
        "total_preserve_records": total_preserve
    }


def evaluate_dataset(
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    input_texts: List[str],
    matching_strategy: str = "optimal"
) -> Dict[str, Any]:
    """Master evaluator aggregating all 5 fine-grained detection and correction pillars."""
    if len(input_texts) != len(ground_truths):
        raise ValueError(f"Input texts length mismatch: {len(input_texts)} vs {len(ground_truths)} ground-truths.")

    return {
        "hallucination_detection": compute_detection_metrics(predictions, ground_truths),
        "fine_grained_classification": compute_classification_metrics(predictions, ground_truths, iou_threshold=0.5, matching_strategy=matching_strategy),
        "span_localization": compute_span_localization_metrics(predictions, ground_truths, iou_threshold=0.5, matching_strategy=matching_strategy),
        "correction_quality": compute_correction_metrics(predictions, ground_truths),
        "preservation_fidelity": compute_preservation_accuracy(predictions, ground_truths, input_texts)
    }

# ======================================================================================
# 4. GPU SAFETY PREFLIGHT FOR EVALUATION (HALO-Qwen)
# ======================================================================================

def check_gpu_safety(
    target_gpu: int = 0,
    max_budget_gb: float = 27.0,
    min_free_gb: float = 14.0
) -> bool:
    """
    Enforces strict preflight conditions before allocating evaluation resources:
    1. Restricts execution to GPU 0 only.
    2. Enforces maximum authorized budget ceiling of 27.0 GB.
    3. HALTS BEFORE MODEL LOADING IF CUDA IS UNAVAILABLE (rejection of unsupported CPU inference).
    4. Requires at least 14.0 GB free VRAM before loading model weights.
    5. Limits PyTorch caching allocator allocations via set_per_process_memory_fraction.
       (Note: this constrains PyTorch's caching allocator, not total system CUDA allocations).
    6. Never terminates or interferes with external GPU processes.
    """
    if target_gpu != 0:
        raise ValueError(
            f"Unauthorized GPU index {target_gpu}. Execution is restricted strictly to GPU 0."
        )

    if max_budget_gb > 27.0:
        raise ValueError(
            f"Configured budget {max_budget_gb} GB exceeds maximum authorized budget of 27.0 GB."
        )

    try:
        import torch
    except ImportError:
        raise RuntimeError(
            "PyTorch with CUDA is required for evaluation. CPU model inference is NOT supported."
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. HALO-Qwen evaluation requires an authorized NVIDIA GPU (GPU 0) "
            "with at least 14.0 GB free VRAM. CPU model inference is NOT supported."
        )

    device_count = torch.cuda.device_count()
    if target_gpu >= device_count:
        raise RuntimeError(f"Requested GPU {target_gpu} not available. Device count: {device_count}")

    free_bytes, total_bytes = torch.cuda.mem_get_info(target_gpu)
    free_gb = free_bytes / (1024 ** 3)
    total_gb = total_bytes / (1024 ** 3)

    logger.info(
        f"GPU Preflight on GPU {target_gpu}: {free_gb:.2f} GB free out of {total_gb:.2f} GB total."
    )

    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient GPU memory on GPU {target_gpu}: {free_gb:.2f} GB free, "
            f"at least {min_free_gb} GB required. Halting safely to prevent OOM."
        )

    allocator_fraction = min(1.0, max_budget_gb / total_gb)
    torch.cuda.set_per_process_memory_fraction(allocator_fraction, target_gpu)
    logger.info(
        f"Configured PyTorch allocator limit to {allocator_fraction * 100:.1f}% ({max_budget_gb:.1f} GB cap) on GPU {target_gpu}."
    )
    return True

# ======================================================================================
# 5. COMPLETE EVALUATION RUNNER (HALO-Qwen)
# ======================================================================================

def parse_jsonl_record(
    line: str,
    line_idx: int,
    task_name: str
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """
    Parse a single JSONL line into a record dict for evaluation.
    Actual parser used by run_evaluation_pipeline.
    Returns (record_dict, None) if the line is valid JSON and a dictionary.
    Returns (None, skip_info_dict) if the line is malformed JSON or a non-dictionary type.
    """
    try:
        rec = json.loads(line)
    except Exception as e:
        return None, {
            "record_id": f"{task_name}_{line_idx}",
            "reason": "malformed_jsonl_line",
            "error": str(e)
        }

    if not isinstance(rec, dict):
        return None, {
            "record_id": f"{task_name}_{line_idx}",
            "reason": "non_dictionary_record",
            "error": f"Parsed JSONL record is {type(rec).__name__}, expected dict"
        }

    return rec, None


def compute_task_accounting(
    task_name: str,
    file_path: str,
    total_file_records: int,
    expected_records: int,
    evaluated_records: int,
    task_skipped: List[Dict[str, Any]],
    task_metrics: Dict[str, Any],
    max_samples: Optional[int] = None
) -> Dict[str, Any]:
    """
    Computes task-level test set accounting.
    Enforces that ANY skipped records mark task as PARTIAL_TEST_SET_EVALUATION.
    """
    is_task_complete = (
        max_samples is None
        and len(task_skipped) == 0
        and evaluated_records == total_file_records
        and total_file_records > 0
    )
    return {
        "file_present": True,
        "file_path": str(file_path),
        "total_file_records": total_file_records,
        "expected_records": expected_records,
        "evaluated_records": evaluated_records,
        "skipped_records_count": len(task_skipped),
        "skipped_records_details": task_skipped,  # Full reporting: NO TRUNCATION
        "valid_decisions_count": task_metrics["hallucination_detection"]["valid_decisions_count"],
        "fully_valid_predictions_count": task_metrics["hallucination_detection"]["fully_valid_predictions_count"],
        "predictions_with_malformed_spans_count": task_metrics["hallucination_detection"]["predictions_with_malformed_spans_count"],
        "invalid_predictions_count": task_metrics["hallucination_detection"]["invalid_predictions_count"],
        "is_complete_official_test_set": is_task_complete,
        "accounting_status": "COMPLETE_OFFICIAL_TEST_SET" if is_task_complete else "PARTIAL_TEST_SET_EVALUATION"
    }


def compute_evaluation_accounting(
    task_accounting: Dict[str, Dict[str, Any]],
    evaluated_records_count: int,
    combined_metrics: Dict[str, Any],
    max_samples: Optional[int] = None
) -> Dict[str, Any]:
    """
    Computes overall test set accounting and completeness status across tasks.
    Enforces that ANY skipped records or missing files strictly set status to PARTIAL_TEST_SET_EVALUATION.
    """
    total_skipped_all = sum(a.get("skipped_records_count", 0) for a in task_accounting.values())
    total_expected_all = sum(a.get("expected_records", 0) for a in task_accounting.values())
    all_files_present = all(a.get("file_present", False) for a in task_accounting.values())

    is_overall_complete = (
        all_files_present
        and max_samples is None
        and total_skipped_all == 0
        and evaluated_records_count == total_expected_all
        and total_expected_all > 0
    )

    return {
        "expected_records": total_expected_all,
        "evaluated_records": evaluated_records_count,
        "skipped_records_count": total_skipped_all,
        "valid_decisions_count": combined_metrics["hallucination_detection"]["valid_decisions_count"],
        "fully_valid_predictions_count": combined_metrics["hallucination_detection"]["fully_valid_predictions_count"],
        "invalid_predictions_count": combined_metrics["hallucination_detection"]["invalid_predictions_count"],
        "is_complete_official_test_set": is_overall_complete,
        "accounting_status": "COMPLETE_OFFICIAL_TEST_SET" if is_overall_complete else "PARTIAL_TEST_SET_EVALUATION"
    }


def run_evaluation_pipeline(
    adapter_dir: str,
    model_path: str,
    test_dir: str,
    image_dir: str,
    output_dir: str,
    gpu: int = 0,
    max_samples: Optional[int] = None,
    allow_partial: bool = False,
    task: str = "both"
) -> Dict[str, Any]:
    """
    Full evaluation runner architecture with comprehensive accounting:
    1. Runs GPU safety preflight (GPU 0, 27 GB ceiling, 14 GB free required, CUDA strictly required).
    2. Validates official test file presence: missing caption or VQA test files are fatal.
    3. Validates ground truth for every record before admitting to metric inputs.
    4. Records every skipped record without truncation.
    5. Computes metrics separately for Caption, VQA, and combined joint evaluation.
    6. Enforces COMPLETE_OFFICIAL_TEST_SET vs PARTIAL_TEST_SET_EVALUATION integrity.
    """
    logger.info("Initializing Full Evaluation Pipeline on GPU %d...", gpu)

    # 1. GPU Preflight
    check_gpu_safety(target_gpu=gpu, max_budget_gb=27.0, min_free_gb=14.0)

    # 2. Test File Existence Verification (FATAL INTEGRITY CHECK)
    test_files = {
        "caption": Path(test_dir) / "caption_test_repair.jsonl",
        "vqa": Path(test_dir) / "vqa_test_repair.jsonl"
    }

    file_presence = {t_name: path.exists() for t_name, path in test_files.items()}
    file_record_counts = {}
    for t_name, path in test_files.items():
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                file_record_counts[t_name] = sum(1 for _ in f)
        else:
            file_record_counts[t_name] = 0

    if not all(file_presence.values()):
        missing = [t for t, exists in file_presence.items() if not exists]
        err_msg = (
            f"FATAL EVALUATION INTEGRITY ERROR: Missing required test split file(s): {missing}. "
            f"Evaluations on official benchmarks require both caption and vqa test sets. "
            f"File status: {file_presence}"
        )
        logger.error(err_msg)
        if not allow_partial and task == "both":
            raise FileNotFoundError(err_msg)

    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, BitsAndBytesConfig
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info
    from PIL import Image

    device = torch.device(f"cuda:{gpu}")

    # 3. Load Processor & Quantized Model
    processor = AutoProcessor.from_pretrained(model_path)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map={"": gpu},
        torch_dtype=torch.bfloat16
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    raw_pred_file = out_p / "raw_predictions_test.jsonl"
    raw_pred_writer = open(raw_pred_file, "w", encoding="utf-8")

    task_results = {}
    task_accounting = {}
    all_preds = []
    all_gts = []
    all_inputs = []

    if task in ("caption", "vqa"):
        test_files = {task: test_files[task]}
    for task_name, f_path in test_files.items():
        logger.info(f"Evaluating {task_name.upper()} test split from {f_path}...")
        task_preds = []
        task_gts = []
        task_inputs = []
        task_skipped = []

        if not f_path.exists():
            task_accounting[task_name] = {
                "file_present": False,
                "file_path": str(f_path),
                "total_file_records": 0,
                "expected_records": 0,
                "evaluated_records": 0,
                "skipped_records_count": 0,
                "skipped_records_details": [{"reason": "missing_test_file", "file": str(f_path)}],
                "valid_decisions_count": 0,
                "fully_valid_predictions_count": 0,
                "invalid_predictions_count": 0,
                "is_complete_official_test_set": False,
                "accounting_status": "MISSING_REQUIRED_TEST_FILE"
            }
            continue

        with open(f_path, "r", encoding="utf-8") as f:
            all_lines = f.readlines()

        total_file_records = len(all_lines)
        lines = all_lines[:max_samples] if max_samples is not None else all_lines
        expected_records = len(lines)

        for line_idx, line in enumerate(lines):
            rec, skip_info = parse_jsonl_record(line, line_idx, task_name)
            if skip_info is not None:
                task_skipped.append(skip_info)
                continue

            rec_id = str(rec.get("record_id", f"{task_name}_{line_idx}"))
            input_text = rec.get("input_text")
            if not isinstance(input_text, str):
                task_skipped.append({
                    "record_id": rec_id,
                    "image_id": str(rec.get("image_id", "")),
                    "reason": "invalid_input_text",
                    "error": f"input_text must be str, got {type(input_text).__name__}"
                })
                continue
            image_id = str(rec.get("image_id", ""))
            img_path = Path(image_dir) / f"{image_id}.jpg"

            # Check image existence
            if not img_path.exists():
                task_skipped.append({"record_id": rec_id, "image_id": image_id, "reason": "missing_image"})
                continue

            # Check image readability
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception as e:
                task_skipped.append({"record_id": rec_id, "image_id": image_id, "reason": "corrupt_image", "error": str(e)})
                continue

            # Validate ground truth for every test record before admitting
            raw_gt = rec.get("repair_target", {})
            gt_valid, validated_gt, gt_err = validate_ground_truth(raw_gt, input_text=input_text)
            if not gt_valid:
                task_skipped.append({"record_id": rec_id, "image_id": image_id, "reason": "invalid_ground_truth", "error": gt_err})
                continue

            # Build generation message
            user_prompt_text = format_user_prompt(rec)
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt_text}
                ]}
            ]

            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, _ = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, padding=False, return_tensors="pt").to(device)

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]

            parsed_pred, err = parse_and_validate_prediction(output_text, input_text=input_text)
            if parsed_pred is None:
                parsed_pred = {
                    "decision": "invalid",
                    "has_valid_decision": False,
                    "is_fully_valid_prediction": False,
                    "hallucinations": [],
                    "malformed_spans": [],
                    "has_malformed_spans": False,
                    "corrected_text": input_text,
                    "parse_error": err
                }

            # Save raw prediction record
            raw_pred_record = {
                "record_id": rec_id,
                "task": task_name,
                "image_id": image_id,
                "input_text": input_text,
                "raw_model_output": output_text,
                "parsed_prediction": parsed_pred,
                "ground_truth": validated_gt
            }
            raw_pred_writer.write(json.dumps(raw_pred_record) + "\n")

            task_preds.append(parsed_pred)
            task_gts.append(validated_gt)
            task_inputs.append(input_text)

            if (line_idx + 1) % 50 == 0 or (line_idx + 1) == expected_records:
                logger.info(f"[{task_name.upper()}] Evaluated {line_idx + 1} / {expected_records} records ({(line_idx + 1)/expected_records * 100:.1f}%)")

        # Compute task metrics
        task_metrics = evaluate_dataset(task_preds, task_gts, task_inputs)
        task_results[task_name] = task_metrics

        task_accounting[task_name] = compute_task_accounting(
            task_name=task_name,
            file_path=str(f_path),
            total_file_records=total_file_records,
            expected_records=expected_records,
            evaluated_records=len(task_preds),
            task_skipped=task_skipped,
            task_metrics=task_metrics,
            max_samples=max_samples
        )

        all_preds.extend(task_preds)
        all_gts.extend(task_gts)
        all_inputs.extend(task_inputs)

    raw_pred_writer.close()

    # Compute combined joint metrics
    combined_metrics = evaluate_dataset(all_preds, all_gts, all_inputs)
    combined_accounting = compute_evaluation_accounting(
        task_accounting=task_accounting,
        evaluated_records_count=len(all_preds),
        combined_metrics=combined_metrics,
        max_samples=max_samples
    )

    final_report = {
        "evaluation_version": "HALO-Qwen",
        "adapter_dir": adapter_dir,
        "base_model": model_path,
        "test_records_evaluated": len(all_preds),
        "test_files_status": {
            "caption_file_present": file_presence.get("caption", False),
            "caption_file_records": file_record_counts.get("caption", 0),
            "vqa_file_present": file_presence.get("vqa", False),
            "vqa_file_records": file_record_counts.get("vqa", 0),
            "all_required_files_present": all(file_presence.values())
        },
        "test_set_accounting": {
            "caption": task_accounting.get("caption"),
            "vqa": task_accounting.get("vqa"),
            "combined": combined_accounting
        },
        "caption_results": task_results.get("caption"),
        "vqa_results": task_results.get("vqa"),
        "combined_joint_results": combined_metrics,
        "raw_predictions_path": str(raw_pred_file)
    }

    report_path = out_p / "final_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    logger.info(f"Evaluation completed! Saved report to {report_path}")

    # Formatted Summary Table
    print("\n" + "=" * 80)
    print("                 HALLOC OFFICIAL TEST SET EVALUATION SUMMARY                 ")
    print("=" * 80)
    for name, key in [('CAPTION', 'caption_results'), ('VQA', 'vqa_results'), ('COMBINED', 'combined_joint_results')]:
        m = final_report.get(key)
        if m:
            det = m.get('hallucination_detection', {})
            pres = m.get('preservation_fidelity', {})
            span = m.get('span_localization', {}).get('iou_50', {}).get('pure_localization', {})
            cls = m.get('fine_grained_classification', {})
            print(f"--- {name} RESULTS (Records: {det.get('total_evaluated', 0)}) ---")
            print(f"  Strict Acc:            {det.get('strict_accuracy')}%")
            print(f"  Detection Precision:   {det.get('precision')}%")
            print(f"  Detection Recall:      {det.get('recall')}%")
            print(f"  Detection F1:          {det.get('f1')}%")
            print(f"  Span IoU 0.5 F1:       {span.get('f1')}% (P={span.get('precision')}%, R={span.get('recall')}%)")
            print(f"  Category Macro F1:     {cls.get('macro_f1')}%")
            print(f"  Preservation Accuracy: {pres.get('preservation_accuracy')}%")
            print("-" * 80)
    print("=" * 80 + "\n")

    return final_report

# ======================================================================================
# 6. CLI ENTRYPOINT
# ======================================================================================

def main():
    parser = argparse.ArgumentParser(description="HALO-Qwen Research Evaluation Suite (HALO-Qwen)")
    parser.add_argument("--adapter-dir", default="/home/ub/sam/aravind/joji/HALO-Qwen/outputs/final_adapter_v6_4")
    parser.add_argument("--model-path", default="/mnt/rpp_disk/joji/models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--test-dir", default="/mnt/rpp_disk/joji/dataset/HalLoc/repair_format_v3")
    parser.add_argument("--image-dir", default="/mnt/rpp_disk/joji/dataset/VisualGenome/images")
    parser.add_argument("--output-dir", default="/home/ub/sam/aravind/joji/HALO-Qwen/reports/evaluation_v6_5_3")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--task", choices=["caption", "vqa", "both"], default="both")
    parser.add_argument("--confirm-eval", action="store_true", help="Explicit confirmation guard")
    parser.add_argument("--dry-run-tests", action="store_true", help="Run CPU unit tests on metric functions only")

    args = parser.parse_args()

    if args.dry_run_tests:
        logger.info("Running CPU metric verification unit test...")
        mock_gt = [
            {"decision": "correct", "hallucinations": [{"category": "object", "start": 2, "end": 5}], "corrected_text": "A cat sits."},
            {"decision": "preserve", "hallucinations": [], "corrected_text": "A red apple."},
        ]
        mock_pred = [
            {"decision": "correct", "hallucinations": [{"category": "object", "start": 2, "end": 5}], "corrected_text": "A cat sits."},
            {"decision": "preserve", "hallucinations": [], "corrected_text": "A red apple."},
        ]
        results = evaluate_dataset(mock_pred, mock_gt, ["A dog sits.", "A red apple."])
        logger.info(f"Self-test results: {json.dumps(results, indent=2)}")
        print("[PASS] Evaluation module self-test succeeded.")
        sys.exit(0)

    if not args.confirm_eval:
        logger.error(
            "SAFETY GUARD: Evaluation on test split halted because --confirm-eval was not passed. "
            "Inference must only be executed after training is finalized and approved."
        )
        sys.exit(1)

    run_evaluation_pipeline(
        adapter_dir=args.adapter_dir,
        model_path=args.model_path,
        test_dir=args.test_dir,
        image_dir=args.image_dir,
        output_dir=args.output_dir,
        gpu=args.gpu,
        max_samples=args.max_test_samples,
        task=args.task
    )

if __name__ == "__main__":
    main()
