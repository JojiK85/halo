"""
Output parser for HALO-Qwen structured outputs.
Safely parses JSON responses and extracts decision, spans, and edits.
"""
import re
import json
from typing import Dict, Any, List

def parse_model_output(raw_text: str, original_input: str = "") -> Dict[str, Any]:
    """
    Parse the model's generated text into a structured dictionary.
    Includes regex fallback if output is wrapped in markdown ```json ... ``` blocks.
    """
    cleaned = raw_text.strip()
    
    # Extract markdown code blocks if present
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if match:
        cleaned = match.group(1).strip()
    else:
        # Match outermost curly braces
        braces_match = re.search(r"\{[\s\S]*\}", cleaned)
        if braces_match:
            cleaned = braces_match.group(0).strip()
            
    try:
        data = json.loads(cleaned)
        decision = data.get("decision", "preserve").lower()
        if decision not in {"correct", "preserve"}:
            decision = "correct" if len(data.get("hallucinations", [])) > 0 else "preserve"
            
        hallucinations = []
        for h in data.get("hallucinations", []):
            if isinstance(h, dict) and "text" in h:
                hallucinations.append({
                    "category": str(h.get("category", "object")).lower(),
                    "component": str(h.get("component", "")),
                    "text": str(h.get("text", "")),
                    "start": int(h.get("start", -1)),
                    "end": int(h.get("end", -1))
                })
                
        corrected_text = str(data.get("corrected_text", original_input or ""))
        
        return {
            "success": True,
            "decision": decision,
            "hallucinations": hallucinations,
            "corrected_text": corrected_text,
            "raw_output": raw_text
        }
    except Exception as e:
        return {
            "success": False,
            "decision": "parse_error",
            "hallucinations": [],
            "corrected_text": original_input,
            "error_msg": str(e),
            "raw_output": raw_text
        }
