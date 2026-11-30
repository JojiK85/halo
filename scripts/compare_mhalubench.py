#!/usr/bin/env python3
import json, sys

def calc(y_true, y_pred):
    total = len(y_true)
    if total == 0: return {}
    tp = sum(t == "hallucination" and p == "hallucination" for t, p in zip(y_true, y_pred))
    fp = sum(t == "non-hallucination" and p == "hallucination" for t, p in zip(y_true, y_pred))
    fn = sum(t == "hallucination" and p == "non-hallucination" for t, p in zip(y_true, y_pred))
    tn = sum(t == "non-hallucination" and p == "non-hallucination" for t, p in zip(y_true, y_pred))
    h_p = (tp / (tp + fp) * 100) if (tp + fp) else 0
    h_r = (tp / (tp + fn) * 100) if (tp + fn) else 0
    h_f1 = (2 * h_p * h_r / (h_p + h_r)) if (h_p + h_r) else 0
    nh_p = (tn / (tn + fn) * 100) if (tn + fn) else 0
    nh_r = (tn / (tn + fp) * 100) if (tn + fp) else 0
    nh_f1 = (2 * nh_p * nh_r / (nh_p + nh_r)) if (nh_p + nh_r) else 0
    return {
        "Acc": (tp + tn) / total * 100, "Mac_F1": (h_f1 + nh_f1) / 2,
        "H_P": h_p, "H_R": h_r, "H_F1": h_f1,
        "NH_P": nh_p, "NH_R": nh_r, "NH_F1": nh_f1,
        "FP": fp, "FN": fn,
    }

def get_stats(path, n=None, task=None):
    d = json.load(open(path))
    records = d if isinstance(d, list) else d.get("records", [])
    if task:
        records = [r for r in records if r.get("task_type") == task]
    if n is not None:
        records = records[:n]
    st, sp, ct, cp = [], [], [], []
    for r in records:
        for s in r.get("segments", []):
            st.append(s.get("gt_label")); sp.append(s.get("pred_label"))
            for c in s.get("claims", []):
                ct.append(c.get("gt_label")); cp.append(c.get("pred_label"))
    return calc(st, sp), calc(ct, cp)

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None
    task = sys.argv[2] if len(sys.argv) > 2 else (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].isdigit() else None)
    base = "/mnt/rpp_disk/joji/results/mhalubench_official"
    configs = [
        ("1. HALO-Qwen (Zero-Shot)", f"{base}/halo_qwen_zeroshot_400.json"),
        ("2. HALO-Qwen (Few-Shot)",  f"{base}/halo_qwen_fewshot_400.json"),
        ("3. HALO-Qwen (VQA-Fixed)", f"{base}/halo_qwen_vqafix_400.json"),
        ("4. HALO-Qwen (SFT + DPO)", f"{base}/halo_qwen_dpo_400.json"),
        ("5. ZINA-72B (Baseline)",   f"{base}/mhalubench_full_400_both_detect.json"),
    ]
    label = f"{task.upper() if task else 'ALL'} | " + (f"FIRST {n}" if n else "ALL COMPLETED")
    print("=" * 120)
    print(f"=== MHALUBENCH COMPARISON ({label}) ===")
    print("=" * 120)
    for idx, name in [(1, "CLAIM-LEVEL"), (0, "SEGMENT-LEVEL")]:
        print(f"\n--- {name} ---")
        print(f"{'Model':<30} | {'Halluc P':<8} {'Rec':<6} {'F1':<6} | {'NonH P':<7} {'Rec':<7} {'F1':<6} | {'Acc':<7} {'Mac_F1':<7}")
        print("-" * 120)
        for mname, path in configs:
            try:
                r = get_stats(path, n, task)[idx]
                print(f"{mname:<30} | {r['H_P']:>7.1f}% {r['H_R']:>5.1f}% {r['H_F1']:>5.1f}% | {r['NH_P']:>6.1f}% {r['NH_R']:>6.1f}% {r['NH_F1']:>5.1f}% | {r['Acc']:>6.2f}% {r['Mac_F1']:>6.2f}% (FP={r['FP']}, FN={r['FN']})")
            except Exception as e:
                print(f"{mname:<30} | Not yet available ({e})")
        print("=" * 120)

if __name__ == "__main__":
    main()
