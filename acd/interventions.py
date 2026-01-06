"""Typed patch compiler with minimality validator."""

import re
import logging
from typing import Optional, Dict, Any, Tuple
import uuid
from pathlib import Path

from .schemas import (
    StepRecord, HypothesisNode, PatchSpec, PatchOperator, InconclusiveReason
)
from .utils.prompt_loader import load_prompt, render_template
from .utils.json_parser import parse_llm_json, JSONParseResult
from .utils.patch_applier import apply_patch, ensure_string
from .utils.traceback_detector import check_rewrite_introduces_errors

logger = logging.getLogger(__name__)


class PatchCompilationResult:
    """Result of patch compilation attempt."""
    def __init__(
        self,
        success: bool,
        patch: Optional[PatchSpec] = None,
        error_code: Optional[str] = None,
        error_detail: Optional[str] = None,
        raw_response: Optional[str] = None,
        parse_result: Optional[JSONParseResult] = None,
        minimality_metrics: Optional[Dict[str, Any]] = None
    ):
        self.success = success
        self.patch = patch
        self.error_code = error_code
        self.error_detail = error_detail
        self.raw_response = raw_response
        self.parse_result = parse_result
        self.minimality_metrics = minimality_metrics


def compute_minimality_metrics(
    original: str,
    patched: str,
    operator: PatchOperator
) -> Dict[str, Any]:
    """
    Compute detailed minimality metrics.
    
    Returns:
        Dict with metrics: original_len, patched_len, length_delta, length_delta_percent,
        words_added, words_removed, changed_spans_count
    """
    original_str = ensure_string(original)
    patched_str = ensure_string(patched)
    
    original_len = len(original_str)
    patched_len = len(patched_str)
    length_delta = patched_len - original_len
    length_delta_percent = (abs(length_delta) / max(1, original_len)) * 100
    
    # Word-level diff
    orig_words = set(original_str.split())
    patched_words = set(patched_str.split())
    words_added = len(patched_words - orig_words)
    words_removed = len(orig_words - patched_words)
    
    # Simple span change count (heuristic: count word boundaries that changed)
    orig_words_list = original_str.split()
    patched_words_list = patched_str.split()
    
    # Count changed spans using a simple diff
    changed_spans_count = 0
    i, j = 0, 0
    while i < len(orig_words_list) or j < len(patched_words_list):
        if i < len(orig_words_list) and j < len(patched_words_list):
            if orig_words_list[i] == patched_words_list[j]:
                i += 1
                j += 1
            else:
                changed_spans_count += 1
                # Try to align
                if i + 1 < len(orig_words_list) and orig_words_list[i + 1] == patched_words_list[j]:
                    i += 1
                elif j + 1 < len(patched_words_list) and orig_words_list[i] == patched_words_list[j + 1]:
                    j += 1
                else:
                    i += 1
                    j += 1
        elif i < len(orig_words_list):
            changed_spans_count += 1
            i += 1
        else:
            changed_spans_count += 1
            j += 1
    
    return {
        "original_len": original_len,
        "patched_len": patched_len,
        "length_delta": length_delta,
        "length_delta_percent": length_delta_percent,
        "words_added": words_added,
        "words_removed": words_removed,
        "changed_spans_count": changed_spans_count
    }


def minimality_validator(
    original: str,
    patched: str,
    operator: PatchOperator,
    target: Dict[str, Any],
    max_length_delta_percent: float = 15.0,
    metrics: Optional[Dict[str, Any]] = None
) -> Tuple[bool, str, Dict[str, Any]]:
    """
    Validate that patch is minimal.
    
    Returns:
        (is_valid, reason, metrics_dict)
    """
    original_str = ensure_string(original)
    patched_str = ensure_string(patched)
    
    if metrics is None:
        metrics = compute_minimality_metrics(original_str, patched_str, operator)
    
    length_delta_percent = metrics["length_delta_percent"]
    
    # Check length delta
    if length_delta_percent > max_length_delta_percent:
        return False, f"Length delta {length_delta_percent:.1f}% exceeds {max_length_delta_percent}%", metrics
    
    # Operator-specific checks
    if operator == PatchOperator.REPLACE_SPAN:
        # For ReplaceSpan, allow reasonable changes
        # Check that we're not replacing the entire text with something tiny
        if len(patched_str) < len(original_str) * 0.5 and len(original_str) > 50:
            return False, f"ReplaceSpan: patched text too short ({len(patched_str)} vs {len(original_str)})", metrics
        
        # Check word changes
        if metrics["words_added"] + metrics["words_removed"] > max(5, len(original_str.split()) // 5):
            return False, f"Too many word changes: {metrics['words_added']} added, {metrics['words_removed']} removed", metrics
    
    elif operator == PatchOperator.INSERT_CONSTRAINT:
        # Should add content, not remove
        if len(patched_str) <= len(original_str):
            return False, "InsertConstraint should add content, not remove", metrics
        
        # Check that original is preserved
        if original_str not in patched_str and not patched_str.startswith(original_str) and not patched_str.endswith(original_str):
            # Allow some flexibility for formatting
            if len(patched_str) < len(original_str) * 1.1:
                return False, "InsertConstraint: original text not preserved", metrics
    
    elif operator == PatchOperator.EDIT_TOOL_ARGS:
        # Should change minimal content
        if metrics["changed_spans_count"] > 3:
            return False, f"EditToolArgs: too many changed spans ({metrics['changed_spans_count']})", metrics
    
    elif operator == PatchOperator.ADD_VERIFICATION_CHECKLIST:
        if len(patched_str) <= len(original_str):
            return False, "AddVerificationChecklist should add content", metrics
    
    elif operator == PatchOperator.ASK_MISSING_QUESTION:
        if len(patched_str) <= len(original_str):
            return False, "AskMissingQuestion should add content", metrics
    
    return True, "Valid minimal patch", metrics


def compile_patch(
    step: StepRecord,
    hypothesis: HypothesisNode,
    task: str,
    config,
    llm_client,
    run_id: Optional[str] = None,
    experiment_id: Optional[int] = None
) -> PatchCompilationResult:
    """
    Compile minimal typed patch with robust parsing and application.
    
    Returns:
        PatchCompilationResult with success status and error codes
    """
    prompt_data = load_prompt("compile_patch.yaml")
    system_prompt = prompt_data["system"]
    
    original_text = ensure_string(step.text)
    
    user_prompt = render_template(
        prompt_data["user"],
        task=task,
        step_idx=step.step_idx,
        agent_id=step.agent_id,
        original_text=original_text,
        module=hypothesis.module.value,
        error_type=hypothesis.error_type.value,
        rationale=hypothesis.rationale
    )
    
    # Get raw LLM response
    try:
        raw_response_text = llm_client.generate_text(
            user_prompt,
            system_prompt=system_prompt,
            method_name="compile_patch",
            example_id=step.example_id
        )
    except Exception as e:
        error_msg = f"LLM generation failed: {e}"
        logger.error(f"[{step.example_id}] {error_msg}")
        return PatchCompilationResult(
            success=False,
            error_code=InconclusiveReason.PATCH_INVALID.value,
            error_detail=error_msg
        )
    
    # Parse JSON robustly
    parsed_dict, parse_result = parse_llm_json(
        raw_response_text,
        method_name="compile_patch",
        example_id=step.example_id
    )
    
    if parsed_dict is None:
        error_msg = f"JSON parse failed: {parse_result.error}"
        logger.warning(f"[{step.example_id}] {error_msg}")
        return PatchCompilationResult(
            success=False,
            error_code="parse_failed",
            error_detail=error_msg,
            raw_response=raw_response_text[:500],  # First 500 chars
            parse_result=parse_result
        )
    
    # Extract fields
    operator_str = parsed_dict.get("operator", "").strip()
    if not operator_str:
        return PatchCompilationResult(
            success=False,
            error_code="unknown_operator",
            error_detail="Missing operator field",
            raw_response=raw_response_text[:500],
            parse_result=parse_result
        )
    
    try:
        operator = PatchOperator(operator_str)
    except ValueError:
        error_msg = f"Unknown operator: {operator_str}"
        logger.warning(f"[{step.example_id}] {error_msg}")
        return PatchCompilationResult(
            success=False,
            error_code="unknown_operator",
            error_detail=error_msg,
            raw_response=raw_response_text[:500],
            parse_result=parse_result
        )
    
    target = parsed_dict.get("target", {})
    if not isinstance(target, dict):
        target = {}
    
    patched_text_from_llm = parsed_dict.get("patched_text", "")
    if not isinstance(patched_text_from_llm, str):
        patched_text_from_llm = str(patched_text_from_llm)
    
    diff_summary = parsed_dict.get("diff_summary", "")
    
    # Apply patch to get FULL patched step text
    try:
        full_patched_text = apply_patch(step, operator, target, patched_text_from_llm)
    except Exception as e:
        error_msg = f"Patch application failed: {e}"
        logger.error(f"[{step.example_id}] {error_msg}", exc_info=True)
        return PatchCompilationResult(
            success=False,
            error_code="patch_apply_failed",
            error_detail=error_msg,
            raw_response=raw_response_text[:500],
            parse_result=parse_result
        )
    
    # Check if rewrite introduces NEW traceback/error patterns
    has_new_errors, error_pattern = check_rewrite_introduces_errors(original_text, full_patched_text)
    if has_new_errors:
        error_msg = f"Rewrite introduces new error patterns: {error_pattern}"
        logger.warning(f"[{step.example_id}] {error_msg}")
        return PatchCompilationResult(
            success=False,
            error_code=InconclusiveReason.INTRODUCES_ERRORS.value,
            error_detail=error_msg,
            raw_response=raw_response_text[:500],
            parse_result=parse_result
        )
    
    # Check if patch is effectively identical to original (NO_EFFECT)
    if full_patched_text.strip() == original_text.strip():
        error_msg = "Patch produces identical text to original (no effect)"
        logger.warning(f"[{step.example_id}] {error_msg}")
        return PatchCompilationResult(
            success=False,
            error_code=InconclusiveReason.SKIPPED_NO_EFFECT.value,
            error_detail=error_msg,
            raw_response=raw_response_text[:500],
            parse_result=parse_result
        )
    
    # Validate minimality on FULL patched text
    metrics = compute_minimality_metrics(original_text, full_patched_text, operator)
    is_valid, reason, metrics = minimality_validator(
        original_text,
        full_patched_text,
        operator,
        target,
        config.max_length_delta_percent,
        metrics
    )
    
    if not is_valid:
        logger.warning(
            f"[{step.example_id}] Patch failed minimality validation: {reason}\n"
            f"  operator={operator.value}\n"
            f"  original_len={metrics['original_len']}, patched_len={metrics['patched_len']}\n"
            f"  length_delta_percent={metrics['length_delta_percent']:.1f}%\n"
            f"  words_added={metrics['words_added']}, words_removed={metrics['words_removed']}\n"
            f"  changed_spans={metrics['changed_spans_count']}"
        )
        return PatchCompilationResult(
            success=False,
            error_code="minimality_failed",
            error_detail=reason,
            raw_response=raw_response_text[:500],
            parse_result=parse_result,
            minimality_metrics=metrics
        )
    
    # Create patch spec with FULL patched text
    patch_id = str(uuid.uuid4())
    patch = PatchSpec(
        patch_id=patch_id,
        example_id=step.example_id,
        trial_id=step.trial_id,
        step_idx=step.step_idx,
        operator=operator,
        target=target,
        new_content=full_patched_text,  # Use full applied patch, not LLM's partial text
        diff_summary=diff_summary,
        is_placebo=False
    )
    
    return PatchCompilationResult(
        success=True,
        patch=patch,
        minimality_metrics=metrics
    )


def write_interventions(patches: list[PatchSpec], output_path: Path):
    """Write interventions to JSONL file (append mode)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'a', encoding='utf-8') as f:
        for patch in patches:
            f.write(patch.model_dump_json() + '\n')
            f.flush()
    
    logger.info(f"Wrote {len(patches)} patches to {output_path}")
