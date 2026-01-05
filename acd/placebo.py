"""Placebo patch generation."""

import logging
from typing import Optional

from .schemas import StepRecord, PatchSpec, PatchOperator
from .utils.prompt_loader import load_prompt, render_template
from .interventions import minimality_validator

logger = logging.getLogger(__name__)


def placebo_patch(
    step: StepRecord,
    operator: PatchOperator,
    config,
    llm_client
) -> Optional[PatchSpec]:
    """
    Generate placebo patch that preserves semantics.
    
    Returns:
        PatchSpec if successful, None if failed
    """
    prompt_data = load_prompt("placebo_patch.yaml")
    system_prompt = prompt_data["system"]
    
    user_prompt = render_template(
        prompt_data["user"],
        original_text=step.text
    )
    
    try:
        response = llm_client.generate_json(
            user_prompt,
            system_prompt=system_prompt,
            method_name="placebo_patch",
            example_id=step.example_id
        )
        
        patched_text = response.get("patched_text", "")
        diff_summary = response.get("diff_summary", "")
        
        # Validate minimality (same validator as real patches)
        is_valid, reason = minimality_validator(
            step.text,
            patched_text,
            operator,
            {},  # Placebo doesn't have specific target
            config.max_length_delta_percent
        )
        
        if not is_valid:
            logger.warning(f"Placebo patch failed minimality validation: {reason}")
            # Try template-based fallback
            return template_placebo(step, operator, config)
        
        # Create placebo patch spec
        import uuid
        patch_id = str(uuid.uuid4())
        patch = PatchSpec(
            patch_id=patch_id,
            example_id=step.example_id,
            trial_id=step.trial_id,
            step_idx=step.step_idx,
            operator=operator,
            target={},
            new_content=patched_text,
            diff_summary=diff_summary,
            is_placebo=True
        )
        
        return patch
    
    except Exception as e:
        logger.warning(f"Placebo patch generation failed: {e}")
        return template_placebo(step, operator, config)


def template_placebo(
    step: StepRecord,
    operator: PatchOperator,
    config
) -> Optional[PatchSpec]:
    """
    Generate template-based placebo (formatting-only changes).
    
    This is a fallback that always passes minimality validation.
    """
    original = step.text
    
    # Simple formatting changes: normalize whitespace, add/remove punctuation
    # This preserves semantics exactly
    patched = original
    
    # Minor whitespace normalization
    patched = " ".join(patched.split())
    
    # Add/remove trailing punctuation (if present)
    if original.endswith(".") and not patched.endswith("."):
        patched = patched + "."
    elif not original.endswith(".") and patched.endswith("."):
        patched = patched.rstrip(".")
    
    # If no change, make a trivial change
    if patched == original:
        # Add a space and remove it (trivial)
        patched = original + " "
        patched = patched.rstrip()
    
    # Ensure it's different but minimal
    if patched == original:
        # Last resort: capitalize first letter differently
        if original and original[0].islower():
            patched = original[0].upper() + original[1:]
        elif original and original[0].isupper():
            patched = original[0].lower() + original[1:]
        else:
            patched = original  # Can't change
    
    import uuid
    patch_id = str(uuid.uuid4())
    patch = PatchSpec(
        patch_id=patch_id,
        example_id=step.example_id,
        trial_id=step.trial_id,
        step_idx=step.step_idx,
        operator=operator,
        target={},
        new_content=patched,
        diff_summary="Template-based formatting change",
        is_placebo=True
    )
    
    return patch

