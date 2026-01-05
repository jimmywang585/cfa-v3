"""Trial segmentation based on replan/reset boundaries."""

import re
import logging
from typing import List

from .schemas import TrialRecord, StepRecord

logger = logging.getLogger(__name__)


def detect_trial_boundaries(steps: List[StepRecord]) -> List[int]:
    """
    Detect trial boundary indices (1-based step indices where new trial starts).
    
    Returns list of step indices where new trials begin (first step is always 1).
    """
    boundaries = [1]  # First trial always starts at step 1
    
    # Regex patterns for replan/reset
    replan_pattern = re.compile(
        r"(new plan|replan|try again|restart|different approach)",
        re.IGNORECASE
    )
    
    for i, step in enumerate(steps[1:], start=2):  # Start from step 2 (1-based)
        # Check text for replan patterns
        if replan_pattern.search(step.text):
            boundaries.append(step.step_idx)
            continue
        
        # Check for tool reset
        if step.tool_name and step.tool_name.lower() in {"reset", "restart", "init"}:
            boundaries.append(step.step_idx)
            continue
        
        # Check text for reset environment
        if "reset environment" in step.text.lower():
            boundaries.append(step.step_idx)
    
    return boundaries


def segment_trials(steps: List[StepRecord], example_id: str) -> List[TrialRecord]:
    """
    Segment steps into trials based on boundaries.
    
    Args:
        steps: List of StepRecord (must be sorted by step_idx)
        example_id: Example identifier
    
    Returns:
        List of TrialRecord
    """
    if not steps:
        return []
    
    boundaries = detect_trial_boundaries(steps)
    trials = []
    
    for trial_id, start_idx in enumerate(boundaries, start=1):
        # Find end index (start of next trial, or last step)
        if trial_id < len(boundaries):
            end_idx = boundaries[trial_id] - 1  # End before next trial starts
        else:
            end_idx = steps[-1].step_idx  # Last step
        
        # Determine boundary reason
        if trial_id == 1:
            boundary_reason = "none"
        else:
            # Check the step that triggered this boundary
            boundary_step = steps[start_idx - 1]  # Convert to 0-based
            if re.search(r"(new plan|replan|try again|different approach)", boundary_step.text, re.IGNORECASE):
                boundary_reason = "replan"
            elif boundary_step.tool_name and boundary_step.tool_name.lower() in {"reset", "restart", "init"}:
                boundary_reason = "reset"
            elif "reset environment" in boundary_step.text.lower():
                boundary_reason = "reset"
            else:
                boundary_reason = "template"
        
        trial = TrialRecord(
            example_id=example_id,
            trial_id=trial_id,
            start_step=start_idx,
            end_step=end_idx,
            boundary_reason=boundary_reason
        )
        trials.append(trial)
    
    return trials


def write_trials(trials: List[TrialRecord], output_path):
    """Write trials to JSONL file (append mode)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'a', encoding='utf-8') as f:
        for trial in trials:
            f.write(trial.model_dump_json() + '\n')
            f.flush()
    
    logger.info(f"Wrote {len(trials)} trials to {output_path}")

