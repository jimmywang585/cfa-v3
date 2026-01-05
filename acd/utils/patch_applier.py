"""Patch application logic for each operator type."""

import re
import logging
from typing import Dict, Any, Optional

from ..schemas import PatchOperator, StepRecord

logger = logging.getLogger(__name__)


def ensure_string(text: Any) -> str:
    """Convert text to string, handling dict/other types."""
    if isinstance(text, str):
        return text
    elif isinstance(text, dict):
        # Try to extract content field
        if "content" in text:
            return str(text["content"])
        elif "text" in text:
            return str(text["text"])
        else:
            # Serialize dict to string
            import json
            return json.dumps(text, ensure_ascii=False)
    else:
        return str(text)


def apply_insert_constraint(
    original_text: str,
    patch_target: Dict[str, Any],
    patched_text_from_llm: str
) -> str:
    """
    Apply InsertConstraint: insert constraint at computed anchor.
    
    Args:
        original_text: Original step text
        patch_target: Target dict with optional "anchor" (start/end/before_keyword)
        patched_text_from_llm: The constraint text to insert (from LLM)
    
    Returns:
        Full patched step text
    """
    constraint_text = patched_text_from_llm.strip()
    
    # Determine anchor
    anchor = patch_target.get("anchor", "end")
    
    if anchor == "start":
        return f"{constraint_text}\n{original_text}"
    elif anchor == "end":
        return f"{original_text}\n{constraint_text}"
    elif anchor == "before_keyword":
        keyword = patch_target.get("keyword", "Plan:")
        if keyword in original_text:
            idx = original_text.find(keyword)
            return f"{original_text[:idx]}{constraint_text}\n{original_text[idx:]}"
        else:
            # Fallback to end
            return f"{original_text}\n{constraint_text}"
    else:
        # Default to end
        return f"{original_text}\n{constraint_text}"


def apply_replace_span(
    original_text: str,
    patch_target: Dict[str, Any],
    patched_text_from_llm: str
) -> str:
    """
    Apply ReplaceSpan: replace a contiguous span.
    
    Args:
        original_text: Original step text
        patch_target: Target dict with "old_span" (exact text to replace) or "start"/"end" indices
        patched_text_from_llm: Replacement text
    
    Returns:
        Full patched step text
    """
    new_span = patched_text_from_llm.strip()
    
    # Strategy 1: Use old_span if provided (most reliable)
    if "old_span" in patch_target:
        old_span = str(patch_target["old_span"])
        if old_span in original_text:
            return original_text.replace(old_span, new_span, 1)  # Replace first occurrence only
        else:
            # Try case-insensitive match
            import re
            pattern = re.escape(old_span)
            match = re.search(pattern, original_text, re.IGNORECASE)
            if match:
                return original_text[:match.start()] + new_span + original_text[match.end():]
    
    # Strategy 2: Use start/end indices
    if "start" in patch_target and "end" in patch_target:
        try:
            start = int(patch_target["start"])
            end = int(patch_target["end"])
            if 0 <= start < end <= len(original_text):
                return original_text[:start] + new_span + original_text[end:]
        except (ValueError, TypeError):
            pass
    
    # Strategy 3: If patched_text_from_llm contains the full text, use it
    # But log a warning - this should be caught by minimality validation
    if len(new_span) < len(original_text) * 0.9:
        # Likely a partial replacement - try to find where it fits
        # For now, just return it and let minimality validation catch it
        logger.warning(
            f"ReplaceSpan: Could not find exact span. "
            f"Original length: {len(original_text)}, New span length: {len(new_span)}"
        )
    
    return new_span


def apply_edit_tool_args(
    original_text: str,
    patch_target: Dict[str, Any],
    patched_text_from_llm: str
) -> str:
    """
    Apply EditToolArgs: change only tool arguments.
    
    Args:
        original_text: Original step text
        patch_target: Target dict with "arg_key" and "arg_value"
        patched_text_from_llm: New argument value (or full tool call text)
    
    Returns:
        Full patched step text with only tool args changed
    """
    # Try to find tool call pattern
    # Common patterns: tool_name(arg1=val1, arg2=val2) or {"tool": "...", "args": {...}}
    
    # Strategy 1: JSON tool call
    json_match = re.search(r'\{[^}]*"tool"[^}]*\}', original_text)
    if json_match:
        try:
            import json
            tool_call = json.loads(json_match.group(0))
            if "args" in tool_call and "arg_key" in patch_target:
                tool_call["args"][patch_target["arg_key"]] = patch_target.get("arg_value", patched_text_from_llm)
                new_tool_call_str = json.dumps(tool_call, ensure_ascii=False)
                return original_text.replace(json_match.group(0), new_tool_call_str, 1)
        except (json.JSONDecodeError, KeyError):
            pass
    
    # Strategy 2: Function call pattern tool_name(arg=val)
    arg_key = patch_target.get("arg_key", "")
    if arg_key:
        # Try to find arg_key=old_value pattern
        pattern = rf'{re.escape(arg_key)}\s*=\s*[^,)]+'
        new_arg = f"{arg_key}={patch_target.get('arg_value', patched_text_from_llm)}"
        if re.search(pattern, original_text):
            return re.sub(pattern, new_arg, original_text, count=1)
    
    # Fallback: if patched_text looks reasonable, use it
    # But this should be caught by validation
    logger.warning("EditToolArgs: Could not find tool args, using provided text (may fail minimality)")
    return patched_text_from_llm


def apply_add_verification_checklist(
    original_text: str,
    patch_target: Dict[str, Any],
    patched_text_from_llm: str
) -> str:
    """
    Apply AddVerificationChecklist: append checklist item.
    
    Args:
        original_text: Original step text
        patch_target: Target dict (usually empty for this operator)
        patched_text_from_llm: Checklist item text
    
    Returns:
        Full patched step text with checklist appended
    """
    checklist_item = patched_text_from_llm.strip()
    return f"{original_text}\n\nVerification Checklist:\n- {checklist_item}"


def apply_ask_missing_question(
    original_text: str,
    patch_target: Dict[str, Any],
    patched_text_from_llm: str
) -> str:
    """
    Apply AskMissingQuestion: append a question.
    
    Args:
        original_text: Original step text
        patch_target: Target dict (usually empty)
        patched_text_from_llm: Question text
    
    Returns:
        Full patched step text with question appended
    """
    question = patched_text_from_llm.strip()
    if not question.endswith('?'):
        question += '?'
    return f"{original_text}\n\nQuestion: {question}"


def apply_patch(
    step: StepRecord,
    operator: PatchOperator,
    patch_target: Dict[str, Any],
    patched_text_from_llm: str
) -> str:
    """
    Apply a patch operator to a step, returning the FULL patched step text.
    
    Args:
        step: StepRecord to patch
        operator: Patch operator
        patch_target: Operator-specific target dict
        patched_text_from_llm: Text from LLM (may be partial)
    
    Returns:
        Full patched step text
    """
    original_text = ensure_string(step.text)
    
    if operator == PatchOperator.INSERT_CONSTRAINT:
        return apply_insert_constraint(original_text, patch_target, patched_text_from_llm)
    elif operator == PatchOperator.REPLACE_SPAN:
        return apply_replace_span(original_text, patch_target, patched_text_from_llm)
    elif operator == PatchOperator.EDIT_TOOL_ARGS:
        return apply_edit_tool_args(original_text, patch_target, patched_text_from_llm)
    elif operator == PatchOperator.ADD_VERIFICATION_CHECKLIST:
        return apply_add_verification_checklist(original_text, patch_target, patched_text_from_llm)
    elif operator == PatchOperator.ASK_MISSING_QUESTION:
        return apply_ask_missing_question(original_text, patch_target, patched_text_from_llm)
    else:
        logger.error(f"Unknown operator: {operator}")
        return original_text

