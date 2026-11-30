"""
Evaluation Metrics for HALO-Qwen.
Computes Detection, Localization (Span P/R/F1/IoU), Classification (Macro-F1),
Correction, and Preservation metrics.
"""
from typing import Dict, Any, List

def compute_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    r = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"P": round(p, 2), "R": round(r, 2), "F1": round(f1, 2)}

def span_iou(s1: tuple, s2: tuple) -> float:
    """Compute character-level Intersection-over-Union between two spans."""
    start1, end1 = s1
    start2, end2 = s2
    inter_start = max(start1, start2)
    inter_end = min(end1, end2)
    if inter_end <= inter_start:
        return 0.0
    inter = inter_end - inter_start
    union = (end1 - start1) + (end2 - start2) - inter
    return inter / union if union > 0 else 0.0

def evaluate_hallucination_predictions(
    ground_truths: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    iou_threshold: float = 0.5
) -> Dict[str, Any]:
    """Comprehensive evaluation across detection, classification, localization & preservation."""
    det_tp, det_fp, det_fn, det_tn = 0, 0, 0, 0
    span_tp, span_fp, span_fn = 0, 0, 0
    cat_counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in ["object", "attribute", "relationship", "scene"]}
    
    corr_exact_match = 0
    corr_total = 0
    pres_correct = 0
    pres_total = 0

    for gt, pred in zip(ground_truths, predictions):
        gt_dec = gt.get("decision", "preserve").lower()
        pred_dec = pred.get("decision", "preserve").lower()

        # Binary Detection
        is_gt_hall = (gt_dec == "correct")
        is_pred_hall = (pred_dec == "correct")

        if is_gt_hall and is_pred_hall:
            det_tp += 1
        elif not is_gt_hall and is_pred_hall:
            det_fp += 1
        elif is_gt_hall and not is_pred_hall:
            det_fn += 1
        else:
            det_tn += 1

        # Preservation
        if not is_gt_hall:
            pres_total += 1
            if pred_dec == "preserve" and pred.get("corrected_text", "").strip() == gt.get("corrected_text", "").strip():
                pres_correct += 1

        # Correction
        if is_gt_hall:
            corr_total += 1
            if pred.get("corrected_text", "").strip() == gt.get("corrected_text", "").strip():
                corr_exact_match += 1

        # Span Localization & Classification
        gt_spans = gt.get("hallucinations", [])
        pred_spans = pred.get("hallucinations", [])
        
        matched_gt = set()
        for p_span in pred_spans:
            p_tuple = (p_span.get("start", -1), p_span.get("end", -1))
            p_cat = p_span.get("category", "").lower()
            
            matched = False
            for g_idx, g_span in enumerate(gt_spans):
                if g_idx in matched_gt:
                    continue
                g_tuple = (g_span.get("start", -1), g_span.get("end", -1))
                g_cat = g_span.get("category", "").lower()
                
                # Check span overlap
                if span_iou(p_tuple, g_tuple) >= iou_threshold:
                    matched = True
                    matched_gt.add(g_idx)
                    span_tp += 1
                    
                    if p_cat == g_cat and p_cat in cat_counts:
                        cat_counts[p_cat]["tp"] += 1
                    else:
                        if p_cat in cat_counts:
                            cat_counts[p_cat]["fp"] += 1
                        if g_cat in cat_counts:
                            cat_counts[g_cat]["fn"] += 1
                    break
            if not matched:
                span_fp += 1
                if p_cat in cat_counts:
                    cat_counts[p_cat]["fp"] += 1

        for g_idx, g_span in enumerate(gt_spans):
            if g_idx not in matched_gt:
                span_fn += 1
                g_cat = g_span.get("category", "").lower()
                if g_cat in cat_counts:
                    cat_counts[g_cat]["fn"] += 1

    # Compute overall summaries
    det_total = det_tp + det_fp + det_fn + det_tn
    det_acc = round((det_tp + det_tn) / det_total * 100.0, 2) if det_total > 0 else 0.0
    det_prf = compute_prf(det_tp, det_fp, det_fn)
    span_prf = compute_prf(span_tp, span_fp, span_fn)

    category_metrics = {}
    f1_sum = 0.0
    for cat, cnts in cat_counts.items():
        prf = compute_prf(cnts["tp"], cnts["fp"], cnts["fn"])
        category_metrics[cat] = prf
        f1_sum += prf["F1"]
    macro_f1 = round(f1_sum / len(cat_counts), 2)

    pres_acc = round(pres_correct / pres_total * 100.0, 2) if pres_total > 0 else 0.0
    corr_em = round(corr_exact_match / corr_total * 100.0, 2) if corr_total > 0 else 0.0

    return {
        "detection": {
            "Acc": det_acc,
            "P": det_prf["P"],
            "R": det_prf["R"],
            "F1": det_prf["F1"],
            "counts": {"tp": det_tp, "fp": det_fp, "fn": det_fn, "tn": det_tn}
        },
        "localization": {
            "Span_P": span_prf["P"],
            "Span_R": span_prf["R"],
            "Span_F1": span_prf["F1"]
        },
        "classification": {
            "Macro_F1": macro_f1,
            "categories": category_metrics
        },
        "correction": {
            "Exact_Match_Pct": corr_em,
            "total_evaluated": corr_total
        },
        "preservation": {
            "Preservation_Acc_Pct": pres_acc,
            "total_evaluated": pres_total
        }
    }
