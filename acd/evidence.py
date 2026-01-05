"""Evidence accumulation via coarse window + fine-grained scoring."""

import logging
import numpy as np
from typing import List, Dict, Any
from pathlib import Path

from .schemas import StepRecord, SuspectScore, TrialRecord
from .utils.prompt_loader import load_prompt, render_template

logger = logging.getLogger(__name__)


def softmax(x: List[float]) -> List[float]:
    """Compute softmax probabilities."""
    x_array = np.array(x)
    exp_x = np.exp(x_array - np.max(x_array))  # Numerical stability
    return (exp_x / exp_x.sum()).tolist()


def render_trace_for_prompt(steps: List[StepRecord]) -> str:
    """Render trace steps for prompt."""
    lines = []
    for step in steps:
        lines.append(
            f"Step{step.step_idx} :: Agent={step.agent_id} :: Role={step.role} :: "
            f"Tool={step.tool_name or 'None'} :: Text={step.text[:200]}"
        )
    return "\n".join(lines)


def render_candidates_for_prompt(steps: List[StepRecord]) -> str:
    """Render candidate steps for prompt."""
    lines = []
    for step in steps:
        lines.append(
            f"Step{step.step_idx} :: Agent={step.agent_id} :: Text={step.text[:200]}"
        )
    return "\n".join(lines)


def coarse_window_scoring(
    steps: List[StepRecord],
    task: str,
    window_size: int,
    stride: int,
    llm_client
) -> Dict[int, float]:
    """
    Coarse window scoring: score windows of steps.
    
    Returns:
        Dict mapping step_idx -> score
    """
    scores = {}
    
    # Create windows
    windows = []
    for i in range(0, len(steps), stride):
        window_steps = steps[i:i + window_size]
        if window_steps:
            windows.append((i, window_steps))
    
    if not windows:
        return scores
    
    # Batch evaluate windows
    prompt_data = load_prompt("evidence_eval.yaml")
    system_prompt = prompt_data["system"]
    
    for window_start, window_steps in windows:
        trace_text = render_trace_for_prompt(steps)
        candidates_text = render_candidates_for_prompt(window_steps)
        
        user_prompt = render_template(
            prompt_data["user"],
            task=task,
            trace=trace_text,
            candidates=candidates_text
        )
        
        try:
            response = llm_client.generate_json(
                user_prompt,
                system_prompt=system_prompt,
                method_name="evidence_coarse_window",
                example_id=steps[0].example_id if steps else "unknown"
            )
            
            # Extract scores per step
            for candidate in response.get("candidates", []):
                step_idx = candidate.get("step_idx")
                overall_score = candidate.get("scores", {}).get("overall", 0.0)
                if step_idx:
                    scores[step_idx] = overall_score
        
        except Exception as e:
            logger.warning(f"Coarse window scoring failed: {e}")
            # Assign default scores
            for step in window_steps:
                scores[step.step_idx] = 0.0
    
    return scores


def fine_scoring(
    top_steps: List[StepRecord],
    all_steps: List[StepRecord],
    task: str,
    llm_client
) -> Dict[int, Dict[str, float]]:
    """
    Fine-grained scoring on top M steps with 3 evaluators.
    
    Returns:
        Dict mapping step_idx -> {constraint_violation, tool_misuse, ...}
    """
    if not top_steps:
        return {}
    
    prompt_data = load_prompt("evidence_eval.yaml")
    system_prompt = prompt_data["system"]
    
    trace_text = render_trace_for_prompt(all_steps)
    candidates_text = render_candidates_for_prompt(top_steps)
    
    user_prompt = render_template(
        prompt_data["user"],
        task=task,
        trace=trace_text,
        candidates=candidates_text
    )
    
    try:
        response = llm_client.generate_json(
            user_prompt,
            system_prompt=system_prompt,
            method_name="evidence_fine_scoring",
            example_id=top_steps[0].example_id if top_steps else "unknown"
        )
        
        result = {}
        for candidate in response.get("candidates", []):
            step_idx = candidate.get("step_idx")
            if step_idx:
                result[step_idx] = candidate.get("scores", {})
        
        return result
    
    except Exception as e:
        logger.warning(f"Fine scoring failed: {e}")
        return {}


def accumulate_evidence(
    steps: List[StepRecord],
    trial: TrialRecord,
    task: str,
    config,
    llm_client
) -> List[SuspectScore]:
    """
    Accumulate evidence: coarse window + fine scoring.
    
    Returns:
        List of SuspectScore with normalized probabilities
    """
    # Get steps in this trial
    trial_steps = [
        s for s in steps
        if trial.start_step <= s.step_idx <= trial.end_step
    ]
    
    if not trial_steps:
        return []
    
    # Coarse window scoring
    coarse_scores = coarse_window_scoring(
        trial_steps,
        task,
        config.evidence_window_size,
        config.evidence_stride,
        llm_client
    )
    
    # Select top M steps for fine scoring
    scored_steps = [(s, coarse_scores.get(s.step_idx, 0.0)) for s in trial_steps]
    scored_steps.sort(key=lambda x: x[1], reverse=True)
    top_m = scored_steps[:config.top_m_suspects]
    top_steps = [s for s, _ in top_m]
    
    # Fine scoring
    fine_scores = fine_scoring(top_steps, trial_steps, task, llm_client)
    
    # Combine scores and normalize
    suspect_scores = []
    for step, coarse_score in scored_steps:
        fine = fine_scores.get(step.step_idx, {})
        overall = fine.get("overall", coarse_score)
        
        suspect_scores.append(SuspectScore(
            example_id=step.example_id,
            trial_id=trial.trial_id,
            step_idx=step.step_idx,
            score=overall,
            evidence={
                "coarse_score": coarse_score,
                "fine_scores": fine
            }
        ))
    
    # Normalize scores via softmax
    scores_list = [s.score for s in suspect_scores]
    normalized = softmax(scores_list)
    
    for suspect, norm_score in zip(suspect_scores, normalized):
        suspect.score = norm_score
    
    return suspect_scores


def write_suspects(suspects: List[SuspectScore], output_path: Path):
    """Write suspects to JSONL file (append mode)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'a', encoding='utf-8') as f:
        for suspect in suspects:
            f.write(suspect.model_dump_json() + '\n')
            f.flush()
    
    logger.info(f"Wrote {len(suspects)} suspect scores to {output_path}")

