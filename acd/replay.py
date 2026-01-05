"""Replay engine with checkpointing."""

import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

from .schemas import StepRecord, PatchSpec, ReplayResult
from .utils.checkpoint import CheckpointCache

logger = logging.getLogger(__name__)


def render_trace_for_judge(steps: List[StepRecord], patched_step_idx: Optional[int] = None, patched_text: Optional[str] = None) -> str:
    """Render trace for judge evaluation."""
    lines = []
    for step in steps:
        if patched_step_idx and step.step_idx == patched_step_idx and patched_text:
            # Use patched text
            text = patched_text
        else:
            text = step.text
        
        lines.append(
            f"Step{step.step_idx} :: Agent={step.agent_id} :: Role={step.role} :: "
            f"Text={text}"
        )
    return "\n".join(lines)


def resolve_replay_start(
    step_idx: int,
    trial_start_step: int,
    checkpoint_cache: CheckpointCache,
    example_id: str,
    seed: int
) -> tuple[int, Optional[str]]:
    """
    Resolve which checkpoint to use for replay, with fallback logic.
    
    Args:
        step_idx: Desired step index (1-based)
        trial_start_step: Trial start step (1-based)
        checkpoint_cache: Checkpoint cache
        example_id: Example identifier
        seed: Random seed
    
    Returns:
        (actual_step_idx, error_code) - error_code is None if checkpoint found,
        or error code if fallback used or failed
    """
    # Try exact checkpoint first
    if checkpoint_cache.has_checkpoint(example_id, step_idx - 1, seed):
        return step_idx, None
    
    # Fallback to trial start step
    if checkpoint_cache.has_checkpoint(example_id, trial_start_step - 1, seed):
        logger.warning(
            f"No checkpoint for {example_id} step {step_idx - 1} seed {seed}, "
            f"falling back to trial start step {trial_start_step - 1}"
        )
        return trial_start_step, "NO_CHECKPOINT_FALLBACK_TRIAL"
    
    # No checkpoint available
    logger.error(
        f"No checkpoint available for {example_id} step {step_idx - 1} or "
        f"trial start {trial_start_step - 1} seed {seed}"
    )
    return step_idx, "NO_CHECKPOINT"


def replay_from_checkpoint(
    example_id: str,
    query: str,
    steps: List[StepRecord],
    step_idx: int,
    patched_text: str,
    seed: int,
    checkpoint_cache: CheckpointCache,
    llm_client,
    ground_truth: Optional[str] = None,
    trial_start_step: Optional[int] = None
) -> ReplayResult:
    """
    Replay from checkpoint with patched step.
    
    Args:
        example_id: Example identifier
        query: Original query/task
        steps: All steps in trace
        step_idx: 1-based step index to patch
        patched_text: Patched step text
        seed: Random seed
        checkpoint_cache: Checkpoint cache
        llm_client: LLM client for judge
        ground_truth: Optional ground truth
        trial_start_step: Trial start step for fallback (1-based)
    
    Returns:
        ReplayResult
    """
    # Resolve checkpoint with fallback
    if trial_start_step is None:
        # Find trial start from steps
        step = next((s for s in steps if s.step_idx == step_idx), None)
        if step:
            trial_start_step = step.trial_id  # This is wrong, need to find actual start
            # Find first step of same trial
            trial_steps = [s for s in steps if s.trial_id == step.trial_id]
            if trial_steps:
                trial_start_step = min(s.step_idx for s in trial_steps)
            else:
                trial_start_step = 1
        else:
            trial_start_step = 1
    
    actual_step_idx, error_code = resolve_replay_start(
        step_idx, trial_start_step, checkpoint_cache, example_id, seed
    )
    
    # Even if checkpoint missing, we still run replay (simulation mode)
    if error_code:
        logger.debug(
            f"Replay proceeding without checkpoint (error_code={error_code}) "
            f"for {example_id} step {actual_step_idx} seed {seed}"
        )
    
    # Render trace with patched step
    rendered_trace = render_trace_for_judge(steps, step_idx, patched_text)
    
    # Use judge to evaluate (simulation mode, similar to v2)
    judge_prompt = f"""You are a strict evaluator of multi-agent conversations. Your task is to determine if the conversation successfully produces a CORRECT answer to the query.

Query: {query}
Ground truth (if available): {ground_truth if ground_truth else "Not provided"}

Conversation:
{rendered_trace}

Evaluation criteria:
- success: true ONLY if the conversation produces a correct, complete answer that matches the query requirements
- progress_metric: 0.0 = no progress, 0.5 = partial progress, 1.0 = complete success. Be strict: most conversations should score < 0.7 unless they fully solve the task.
- judge_score: Your confidence in answer quality (0.0-1.0). Use the full range: 0.0-0.3 for failures, 0.4-0.6 for partial, 0.7-0.9 for good, 1.0 only for perfect. Do NOT default to 1.0.

Output format (JSON only, no markdown, no code blocks):
{{
  "success": false,
  "final_answer": null,
  "progress_metric": 0.0,
  "judge_score": 0.0,
  "rationale": "brief explanation of why this score was assigned"
}}

IMPORTANT: 
- If the conversation fails to answer the query, use success=false, progress_metric < 0.5, judge_score < 0.5
- Only use high scores (judge_score > 0.7) if the answer is clearly correct and complete
- Be conservative: it's better to score too low than too high"""
    
    try:
        response = llm_client.generate_json(
            judge_prompt,
            system_prompt="You are a strict evaluator. Output ONLY JSON.",
            method_name="replay_judge",
            example_id=example_id
        )
        
        success = response.get("success", False)
        judge_score = float(response.get("judge_score", 0.0))
        final_answer = response.get("final_answer")
        progress_metric = response.get("progress_metric", 0.0)
        
        outcome = {
            "final_answer": final_answer,
            "progress_metric": progress_metric,
            "rationale": response.get("rationale", "")
        }
        
        trial_id = steps[0].trial_id if steps else 0
        return ReplayResult(
            patch_id="",  # Will be set by caller
            example_id=example_id,
            trial_id=trial_id,
            seed=seed,
            outcome=outcome,
            judge_score=judge_score,
            success=success,
            error=None
        )
    
    except Exception as e:
        logger.warning(f"Replay judge failed: {e}")
        trial_id = steps[0].trial_id if steps else 0
        return ReplayResult(
            patch_id="",
            example_id=example_id,
            trial_id=trial_id,
            seed=seed,
            outcome={},
            judge_score=0.0,
            success=False,
            error=str(e)
        )


def run_paired_replay(
    example_id: str,
    query: str,
    steps: List[StepRecord],
    step_idx: int,
    baseline_text: str,
    patched_patch: PatchSpec,
    placebo_patch: PatchSpec,
    seeds: List[int],
    checkpoint_cache: CheckpointCache,
    llm_client,
    ground_truth: Optional[str] = None,
    trial_start_step: Optional[int] = None
) -> tuple[List[ReplayResult], List[ReplayResult], List[ReplayResult]]:
    """
    Run paired replay: baseline, patched, placebo.
    
    Returns:
        (baseline_results, patched_results, placebo_results)
    """
    baseline_results = []
    patched_results = []
    placebo_results = []
    
    for seed in seeds:
        # Baseline replay
        baseline_result = replay_from_checkpoint(
            example_id, query, steps, step_idx, baseline_text,
            seed, checkpoint_cache, llm_client, ground_truth, trial_start_step
        )
        # Create new result with patch_id set
        baseline_result = ReplayResult(
            patch_id="baseline",
            example_id=baseline_result.example_id,
            trial_id=baseline_result.trial_id,
            seed=baseline_result.seed,
            outcome=baseline_result.outcome,
            judge_score=baseline_result.judge_score,
            success=baseline_result.success,
            error=baseline_result.error
        )
        baseline_results.append(baseline_result)
        
        # Patched replay
        patched_result_raw = replay_from_checkpoint(
            example_id, query, steps, step_idx, patched_patch.new_content,
            seed, checkpoint_cache, llm_client, ground_truth, trial_start_step
        )
        patched_result = ReplayResult(
            patch_id=patched_patch.patch_id,
            example_id=patched_result_raw.example_id,
            trial_id=patched_result_raw.trial_id,
            seed=patched_result_raw.seed,
            outcome=patched_result_raw.outcome,
            judge_score=patched_result_raw.judge_score,
            success=patched_result_raw.success,
            error=patched_result_raw.error
        )
        patched_results.append(patched_result)
        
        # Placebo replay
        placebo_result_raw = replay_from_checkpoint(
            example_id, query, steps, step_idx, placebo_patch.new_content,
            seed, checkpoint_cache, llm_client, ground_truth, trial_start_step
        )
        placebo_result = ReplayResult(
            patch_id=placebo_patch.patch_id,
            example_id=placebo_result_raw.example_id,
            trial_id=placebo_result_raw.trial_id,
            seed=placebo_result_raw.seed,
            outcome=placebo_result_raw.outcome,
            judge_score=placebo_result_raw.judge_score,
            success=placebo_result_raw.success,
            error=placebo_result_raw.error
        )
        placebo_results.append(placebo_result)
    
    return baseline_results, patched_results, placebo_results


def write_replay_results(results: List[ReplayResult], output_path: Path):
    """Write replay results to JSONL file (append mode)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'a', encoding='utf-8') as f:
        for result in results:
            f.write(result.model_dump_json() + '\n')
            f.flush()
    
    logger.info(f"Wrote {len(results)} replay results to {output_path}")

