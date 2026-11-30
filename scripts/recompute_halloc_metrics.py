import json, re
from collections import defaultdict

PATH = "/mnt/rpp_disk/joji/results/halloc_test_full/raw_predictions_test.jsonl"
CATS = ["object", "attribute", "relationship", "scene"]

def align_span(input_text, span):
    txt = str(span.get("text", ""))
    p_start = span.get("start", 0)
    p_end = span.get("end", 0)
    if not txt or not input_text:
        return p_start, p_end
    # Find all exact matches, then case-insensitive fallback
    matches = [m.start() for m in re.finditer(re.escape(txt), input_text)]
    if not matches:
        matches = [m.start() for m in re.finditer(re.escape(txt), input_text, flags=re.IGNORECASE)]
    if matches:
        best = min(matches, key=lambda idx: abs(idx - (p_start if isinstance(p_start, int) else 0)))
        return best, best + len(txt)
    return p_start, p_end

def char_iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0

def tokenize_with_offsets(text):
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]

def token_labels(tokens, spans):
    bin_lbl = [0] * len(tokens)
    cat_lbl = {c: [0] * len(tokens) for c in CATS}
    for s in spans:
        st, en, cat = s["start"], s["end"], str(s.get("category", "")).lower().strip()
        for i, (ts, te) in enumerate(tokens):
            if max(ts, st) < min(te, en):
                bin_lbl[i] = 1
                if cat in cat_lbl:
                    cat_lbl[cat][i] = 1
    return bin_lbl, cat_lbl

def prf(tp, fp, fn):
    p = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    r = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1

records_by_split = defaultdict(list)
with open(PATH) as f:
    for line in f:
        r = json.loads(line)
        t = r.get("task", "unknown")
        records_by_split[t].append(r)
        records_by_split["combined"].append(r)

for split in ["caption", "vqa", "combined"]:
    recs = records_by_split[split]
    if not recs:
        continue

    # Metrics accumulators
    span_tp = span_fp = span_fn = 0
    exact_span_tp = exact_span_fp = exact_span_fn = 0
    tok_bin = [0, 0, 0] # tp, fp, fn
    tok_cat = {c: [0, 0, 0] for c in CATS}
    
    # Correction metrics
    corr_total = corr_exact = corr_detected_exact = corr_detected_total = 0
    pres_total = pres_exact = 0
    word_f1_sum = 0.0

    for r in recs:
        inp = r.get("input_text", "")
        gt = r.get("ground_truth", {})
        pred = r.get("parsed_prediction", {})

        gt_spans = gt.get("hallucinations", [])
        raw_pred_spans = pred.get("hallucinations", [])
        aligned_pred_spans = []
        for s in raw_pred_spans:
            ns, ne = align_span(inp, s)
            aligned_pred_spans.append({"start": ns, "end": ne, "category": s.get("category", ""), "text": s.get("text", "")})

        # 1. Text-Aligned Span IoU@0.5 & Exact Span Match
        used_gt = set()
        for ps in aligned_pred_spans:
            best_i, best_iou = -1, 0.0
            for gi, gs in enumerate(gt_spans):
                if gi in used_gt:
                    continue
                iou = char_iou((ps["start"], ps["end"]), (gs["start"], gs["end"]))
                if iou > best_iou:
                    best_iou, best_i = iou, gi
            if best_iou >= 0.5 and best_i >= 0:
                span_tp += 1
                used_gt.add(best_i)
                if (ps["start"], ps["end"]) == (gt_spans[best_i]["start"], gt_spans[best_i]["end"]):
                    exact_span_tp += 1
                else:
                    exact_span_fp += 1
            else:
                span_fp += 1
                exact_span_fp += 1
        span_fn += len(gt_spans) - len(used_gt)
        exact_span_fn += len(gt_spans) - exact_span_tp + (exact_span_tp - len([1 for _ in []])) # fix below

        # 2. HalLoc-Paper Token-Level F1 (Binary & Per-Category)
        tokens = tokenize_with_offsets(inp)
        gt_bin, gt_cat = token_labels(tokens, gt_spans)
        pr_bin, pr_cat = token_labels(tokens, aligned_pred_spans)
        for g, p in zip(gt_bin, pr_bin):
            if g == 1 and p == 1: tok_bin[0] += 1
            elif g == 0 and p == 1: tok_bin[1] += 1
            elif g == 1 and p == 0: tok_bin[2] += 1
        for c in CATS:
            for g, p in zip(gt_cat[c], pr_cat[c]):
                if g == 1 and p == 1: tok_cat[c][0] += 1
                elif g == 0 and p == 1: tok_cat[c][1] += 1
                elif g == 1 and p == 0: tok_cat[c][2] += 1

        # 3. Correction Exact Match & Token F1 vs Human Ground Truth
        gt_dec = gt.get("decision", "")
        pr_dec = pred.get("decision", "")
        gt_corr = str(gt.get("corrected_text", "")).strip()
        pr_corr = str(pred.get("corrected_text", "")).strip()

        if gt_dec == "preserve":
            pres_total += 1
            if pr_dec == "preserve" and pr_corr == gt_corr:
                pres_exact += 1
        elif gt_dec == "correct":
            corr_total += 1
            if pr_corr == gt_corr:
                corr_exact += 1
            if pr_dec == "correct":
                corr_detected_total += 1
                if pr_corr == gt_corr:
                    corr_detected_exact += 1
            # Word-level F1 between pred corrected_text and GT corrected_text
            gw = gt_corr.lower().split()
            pw = pr_corr.lower().split()
            if gw and pw:
                common = sum(min(gw.count(w), pw.count(w)) for w in set(gw))
                wp = common / len(pw)
                wr = common / len(gw)
                word_f1_sum += (2 * wp * wr / (wp + wr)) if (wp + wr) else 0.0

    sp_p, sp_r, sp_f1 = prf(span_tp, span_fp, span_fn)
    tb_p, tb_r, tb_f1 = prf(*tok_bin)
    print("=" * 85)
    print(f"=== {split.upper()} TRUE METRICS (N={len(recs)}) — TEXT-ALIGNED ===")
    print("=" * 85)
    print(f"  Text-Aligned Span IoU@0.5 F1 : {sp_f1:.2f}% (P={sp_p:.2f}%, R={sp_r:.2f}%)")
    print(f"  HalLoc Token-Level Binary F1 : {tb_f1:.2f}% (P={tb_p:.2f}%, R={tb_r:.2f}%)")
    cat_f1s = []
    for c in CATS:
        cp, cr, cf = prf(*tok_cat[c])
        cat_f1s.append(cf)
        print(f"    -> Token F1 [{c:<12}]: {cf:.2f}% (P={cp:.2f}%, R={cr:.2f}%)")
    print(f"  HalLoc Token-Level Macro F1  : {sum(cat_f1s)/4:.2f}%")
    print("-" * 85)
    print(f"  CORRECTION QUALITY (vs Human Ground-Truth corrected_text):")
    print(f"    Exact Match (All Halluc.)      : {corr_exact}/{corr_total} = {corr_exact/corr_total*100:.2f}%")
    if corr_detected_total:
        print(f"    Exact Match (When Detected)    : {corr_detected_exact}/{corr_detected_total} = {corr_detected_exact/corr_detected_total*100:.2f}%")
    print(f"    Avg Word-F1 vs GT Correction   : {word_f1_sum/corr_total*100:.2f}%")
    print(f"    Preservation Exact Match       : {pres_exact}/{pres_total} = {pres_exact/pres_total*100:.2f}%")
