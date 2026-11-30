"""
Prompt construction and target serialization for HALO-Qwen.
Handles both Image Captioning and Visual Question Answering (VQA).
"""
import json
from typing import Dict, Any, List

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

def build_user_prompt(task: str, input_text: str, custom_instruction: str = None) -> str:
    """Build the text portion of the user prompt."""
    if task.lower() == "caption":
        task_desc = "Verify if the following image caption contains any visual hallucinations:"
    else:
        task_desc = "Verify if the following visual question answer contains any hallucinations:"
    
    prompt = f"{task_desc}\nCandidate Text: \"{input_text}\"\n"
    if custom_instruction:
        prompt += f"Context/Instruction: {custom_instruction}\n"
    prompt += "\nOutput your evaluation in JSON format with fields: 'decision', 'hallucinations', 'corrected_text'."
    return prompt

def serialize_target(repair_target: Dict[str, Any], exclude_review_required: bool = True) -> str:
    """
    Serialize the ground-truth repair target into a standardized JSON string.
    Respects the review_required policy for VQA relationships.
    """
    decision = repair_target.get("decision", "preserve")
    raw_spans = repair_target.get("hallucination_spans", [])
    corrected_text = repair_target.get("corrected_text", "")
    
    clean_spans = []
    for s in raw_spans:
        # Check policy for review_required VQA relationship annotations
        if exclude_review_required and s.get("review_required") is True:
            continue
            
        clean_spans.append({
            "category": s.get("category", "object"),
            "component": s.get("component", ""),
            "text": s.get("text", ""),
            "start": s.get("start", 0),
            "end": s.get("end", 0)
        })
    
    # If all spans were filtered out or decision is preserve
    if decision == "preserve" or len(clean_spans) == 0:
        target_dict = {
            "decision": "preserve",
            "hallucinations": [],
            "corrected_text": corrected_text
        }
    else:
        target_dict = {
            "decision": "correct",
            "hallucinations": clean_spans,
            "corrected_text": corrected_text
        }
    
    return json.dumps(target_dict, ensure_ascii=False)
