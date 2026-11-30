#!/usr/bin/env python3
"""
Offline Stage-2 Surgical Correction Evaluation on HalLoc Official Test Set (16,628 records).
Computes CLIP-S, RefCLIP-S, CLIP-F1, and RoBERTa-large BERTScore-F1 (layer 17)
comparing Original Input vs HALO-Qwen Corrected Output vs Human Ground Truth.
"""
import json
from pathlib import Path
from collections import defaultdict
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor, AutoTokenizer, AutoModel

PRED_PATH = Path("/mnt/rpp_disk/joji/results/halloc_test_full/raw_predictions_test.jsonl")
IMG_DIR = Path("/mnt/rpp_disk/joji/dataset/VisualGenome/images")
OUT_PATH = Path("/mnt/rpp_disk/joji/results/halloc_test_full/correction_metrics_report.json")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
BATCH = 64


@torch.no_grad()
def encode_clip_texts(model, proc, texts):
    embs = []
    for i in range(0, len(texts), BATCH):
        batch = [t if t.strip() else "empty" for t in texts[i:i + BATCH]]
        inp = proc(text=batch, return_tensors="pt", padding=True, truncation=True, max_length=77).to(DEVICE)
        feat = model.get_text_features(**inp)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        embs.append(F.normalize(feat.float(), dim=-1).cpu())
    return torch.cat(embs, dim=0)


@torch.no_grad()
def encode_clip_images(model, proc, img_ids):
    unique_ids = list(dict.fromkeys(img_ids))
    id_to_emb = {}
    for i in range(0, len(unique_ids), BATCH):
        chunk = unique_ids[i:i + BATCH]
        imgs, valid_ids = [], []
        for iid in chunk:
            p = IMG_DIR / f"{iid}.jpg"
            if p.is_file():
                try:
                    imgs.append(Image.open(p).convert("RGB"))
                    valid_ids.append(iid)
                except Exception:
                    pass
        if not imgs:
            continue
        inp = proc(images=imgs, return_tensors="pt").to(DEVICE)
        feat = model.get_image_features(**inp)
        if not isinstance(feat, torch.Tensor):
            feat = feat.pooler_output
        feat = F.normalize(feat.float(), dim=-1).cpu()
        for iid, vec in zip(valid_ids, feat):
            id_to_emb[iid] = vec
    return id_to_emb


@torch.no_grad()
def compute_bert_f1(tok, model, preds, refs):
    scores = []
    for i in range(0, len(preds), BATCH):
        bp = [t if t.strip() else "." for t in preds[i:i + BATCH]]
        br = [t if t.strip() else "." for t in refs[i:i + BATCH]]
        ip = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        ir = tok(br, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        hp = F.normalize(model(**ip, output_hidden_states=True).hidden_states[17].float(), dim=-1)
        hr = F.normalize(model(**ir, output_hidden_states=True).hidden_states[17].float(), dim=-1)
        mp = ip["attention_mask"].bool()
        mr = ir["attention_mask"].bool()
        for j in range(len(bp)):
            p_len = int(mp[j].sum().item())
            r_len = int(mr[j].sum().item())
            ep = hp[j, 1:max(2, p_len - 1)]
            er = hr[j, 1:max(2, r_len - 1)]
            sim = ep @ er.T
            prec = sim.max(dim=1).values.mean().item()
            rec = sim.max(dim=0).values.mean().item()
            f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-8 else 0.0
            scores.append(f1 * 100.0)
    return scores


def main():
    print(f"Loading {PRED_PATH} on {DEVICE}...")
    recs = [json.loads(line) for line in open(PRED_PATH, encoding="utf-8") if line.strip()]
    print(f"Loaded {len(recs)} records.")

    print("Loading CLIP (openai/clip-vit-base-patch32)...")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    img_ids = [str(r["image_id"]) for r in recs]
    orig_texts = [str(r.get("input_text", "")).strip() for r in recs]
    pred_texts = [
        str(r.get("parsed_prediction", {}).get("corrected_text", "") or r.get("input_text", "")).strip()
        for r in recs
    ]
    gt_texts = [str(r.get("ground_truth", {}).get("corrected_text", "")).strip() for r in recs]

    print("Encoding unique images with CLIP...")
    id_to_img = encode_clip_images(clip_model, clip_proc, img_ids)
    print(f"Encoded {len(id_to_img)} unique images. Encoding texts with CLIP...")
    e_orig = encode_clip_texts(clip_model, clip_proc, orig_texts)
    e_pred = encode_clip_texts(clip_model, clip_proc, pred_texts)
    e_gt = encode_clip_texts(clip_model, clip_proc, gt_texts)
    del clip_model
    torch.cuda.empty_cache()

    print("Loading RoBERTa-large for exact BERTScore-F1 (layer 17)...")
    bert_tok = AutoTokenizer.from_pretrained("roberta-large")
    bert_model = AutoModel.from_pretrained("roberta-large").to(DEVICE).eval()
    print("Computing BERT-F1 (Pred vs GT) and (Orig vs GT)...")
    bert_pred_gt = compute_bert_f1(bert_tok, bert_model, pred_texts, gt_texts)
    bert_orig_gt = compute_bert_f1(bert_tok, bert_model, orig_texts, gt_texts)
    del bert_model
    torch.cuda.empty_cache()

    def clip_s(img_v, txt_v):
        return 2.5 * max(float((img_v * txt_v).sum().item()), 0.0) * 100.0

    def ref_clip_s(cs, sim):
        cs01 = cs / 100.0
        sim01 = max(sim, 0.0)
        return (2.0 * cs01 * sim01 / (cs01 + sim01) * 100.0) if (cs01 + sim01) > 1e-8 else 0.0

    report = {}
    for split in ["caption", "vqa", "combined"]:
        report[split] = {}
        for subset in ["hallucinated_all", "hallucinated_detected", "clean_preserve", "all"]:
            vals = defaultdict(list)
            for idx, r in enumerate(recs):
                if split != "combined" and r.get("task") != split:
                    continue
                gt_dec = r.get("ground_truth", {}).get("decision", "")
                pr_dec = r.get("parsed_prediction", {}).get("decision", "")
                if subset == "hallucinated_all" and gt_dec != "correct":
                    continue
                if subset == "hallucinated_detected" and not (gt_dec == "correct" and pr_dec == "correct"):
                    continue
                if subset == "clean_preserve" and gt_dec != "preserve":
                    continue

                iid = str(r["image_id"])
                sim_pred_gt = float((e_pred[idx] * e_gt[idx]).sum().item())
                sim_orig_gt = float((e_orig[idx] * e_gt[idx]).sum().item())
                vals["CLIP_F1_pred"].append(sim_pred_gt * 100.0)
                vals["CLIP_F1_orig"].append(sim_orig_gt * 100.0)
                vals["BERT_F1_pred"].append(bert_pred_gt[idx])
                vals["BERT_F1_orig"].append(bert_orig_gt[idx])
                if iid in id_to_img:
                    iv = id_to_img[iid]
                    cs_o = clip_s(iv, e_orig[idx])
                    cs_p = clip_s(iv, e_pred[idx])
                    cs_g = clip_s(iv, e_gt[idx])
                    vals["CLIP_S_orig"].append(cs_o)
                    vals["CLIP_S_pred"].append(cs_p)
                    vals["CLIP_S_gt"].append(cs_g)
                    vals["RefCLIP_S_pred"].append(ref_clip_s(cs_p, sim_pred_gt))
                    vals["RefCLIP_S_orig"].append(ref_clip_s(cs_o, sim_orig_gt))

            n = len(vals["BERT_F1_pred"])
            if n == 0:
                continue
            avg = {k: round(sum(v) / len(v), 2) for k, v in vals.items()}
            avg["count"] = n
            report[split][subset] = avg

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + "=" * 95)
    print("   HALLOC STAGE-2 SURGICAL CORRECTION QUALITY (CLIP-S / RefCLIP-S / CLIP-F1 / BERT-F1)")
    print("=" * 95)
    for split in ["caption", "vqa", "combined"]:
        print(f"\n>>> SPLIT: {split.upper()}")
        for subset in ["hallucinated_all", "hallucinated_detected", "clean_preserve", "all"]:
            m = report[split].get(subset)
            if not m:
                continue
            print(
                f"  {subset:<22} (N={m['count']:>5}) | "
                f"CLIP-S: {m['CLIP_S_orig']:.2f} -> {m['CLIP_S_pred']:.2f} (GT {m['CLIP_S_gt']:.2f}) | "
                f"RefCLIP-S: {m['RefCLIP_S_orig']:.2f} -> {m['RefCLIP_S_pred']:.2f} | "
                f"CLIP-F1: {m['CLIP_F1_orig']:.2f} -> {m['CLIP_F1_pred']:.2f} | "
                f"BERT-F1: {m['BERT_F1_orig']:.2f} -> {m['BERT_F1_pred']:.2f}"
            )
    print(f"\nSaved full JSON report -> {OUT_PATH}")


if __name__ == "__main__":
    main()
