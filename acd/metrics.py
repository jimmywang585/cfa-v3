"""Metrics computation: Who&When + verification + cost."""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import json

from .schemas import (
    StepRecord, HypothesisNode, VerificationVerdict, VerificationResult
)

logger = logging.getLogger(__name__)


def compute_within_k_acc(
    predicted_step: int,
    gold_step: int,
    k: int
) -> bool:
    """Check if predicted step is within k steps of gold."""
    return abs(predicted_step - gold_step) <= k


def compute_metrics(
    examples: List[Dict[str, Any]],
    gold_labels: Optional[Dict[str, Dict[str, Any]]] = None,
    traces: Optional[Dict[str, List[StepRecord]]] = None
) -> Dict[str, Any]:
    """
    Compute aggregate metrics.
    
    Args:
        examples: List of per-example results
        gold_labels: Optional gold labels dict {example_id: {mistake_step, mistake_agent}}
    
    Returns:
        Dict with Who&When metrics, verification metrics, and cost metrics
    """
    if not examples:
        return {}
    
    # Who&When metrics
    agent_correct = 0
    exact_step_correct = 0
    within_1_correct = 0
    within_3_correct = 0
    within_5_correct = 0
    total_with_gold = 0
    
    # Verification metrics
    validated_count = 0
    partially_validated_count = 0
    refuted_count = 0
    inconclusive_count = 0
    placebo_pass_count = 0
    total_verified = 0
    
    # Cost metrics
    total_replays = 0
    total_tokens = 0
    total_time = 0.0
    
    for ex in examples:
        example_id = ex.get("example_id", "")
        
        # Who&When metrics (if gold available)
        if gold_labels and example_id in gold_labels:
            gold = gold_labels[example_id]
            gold_step = gold.get("mistake_step")
            gold_agent = gold.get("mistake_agent")
            gold_step_in_trace = gold.get("mistake_step_in_trace", True)
            
            # Only score if gold_step is valid and in trace
            if gold_step is not None and gold_step > 0 and gold_step_in_trace:
                total_with_gold += 1
                predicted_step = ex.get("predicted_step")
                predicted_agent = ex.get("predicted_agent", "")
                
                if predicted_step is not None:
                    # Exact step
                    step_correct = (predicted_step == gold_step)
                    if step_correct:
                        exact_step_correct += 1
                    
                    # Within k
                    if compute_within_k_acc(predicted_step, gold_step, 1):
                        within_1_correct += 1
                    if compute_within_k_acc(predicted_step, gold_step, 3):
                        within_3_correct += 1
                    if compute_within_k_acc(predicted_step, gold_step, 5):
                        within_5_correct += 1
                    
                    # Agent accuracy: check in ALL cases (not just when step is correct)
                    # If step is correct: agent at that step MUST match gold_agent
                    # If step is wrong: check if predicted_agent matches gold_agent
                    agent_correct_for_this_example = False
                    
                    if step_correct:
                        # Step is correct: agent at that step MUST be correct
                        # Extract agent from actual step in trace (most reliable)
                        actual_agent = None
                        if traces and example_id in traces:
                            step = next((s for s in traces[example_id] if s.step_idx == predicted_step), None)
                            if step:
                                actual_agent = step.agent_id
                        
                        # Use actual_agent if available, otherwise fall back to predicted_agent
                        agent_to_check = actual_agent if actual_agent else predicted_agent
                        
                        if agent_to_check and gold_agent and agent_to_check.lower() == gold_agent.lower():
                            agent_correct_for_this_example = True
                    else:
                        # Step is wrong: check if predicted_agent matches gold_agent by chance
                        if predicted_agent and gold_agent and predicted_agent.lower() == gold_agent.lower():
                            agent_correct_for_this_example = True
                    
                    if agent_correct_for_this_example:
                        agent_correct += 1
        
        # Verification metrics
        verdict_str = ex.get("verdict")
        if verdict_str:
            total_verified += 1
            verdict = VerificationVerdict(verdict_str)
            if verdict == VerificationVerdict.VALIDATED:
                validated_count += 1
            elif verdict == VerificationVerdict.PARTIALLY_VALIDATED:
                partially_validated_count += 1
            elif verdict == VerificationVerdict.REFUTED:
                refuted_count += 1
            elif verdict == VerificationVerdict.INCONCLUSIVE:
                inconclusive_count += 1
        
        # Placebo pass rate (if placebo was tested)
        placebo_delta = ex.get("placebo_delta")
        if placebo_delta is not None:
            if placebo_delta > 0.05:  # Placebo improved by >5%
                placebo_pass_count += 1
        
        # Cost metrics
        compute_stats = ex.get("compute_stats", {})
        # Use replays_completed if available, otherwise fall back to replays
        replays_completed = ex.get("replays_completed", 0)
        if replays_completed == 0:
            replays_completed = compute_stats.get("replays", 0)
        total_replays += replays_completed
        total_tokens += compute_stats.get("tokens", 0)
        total_time += compute_stats.get("time_seconds", 0.0)
    
    # Compute rates
    metrics = {
        "who_when": {
            "agent_acc": agent_correct / total_with_gold if total_with_gold > 0 else 0.0,
            "exact_step_acc": exact_step_correct / total_with_gold if total_with_gold > 0 else 0.0,
            "within_1_acc": within_1_correct / total_with_gold if total_with_gold > 0 else 0.0,
            "within_3_acc": within_3_correct / total_with_gold if total_with_gold > 0 else 0.0,
            "within_5_acc": within_5_correct / total_with_gold if total_with_gold > 0 else 0.0,
            "total_with_gold": total_with_gold
        },
        "verification": {
            "validated_rate": validated_count / total_verified if total_verified > 0 else 0.0,
            "partially_validated_rate": partially_validated_count / total_verified if total_verified > 0 else 0.0,
            "refuted_rate": refuted_count / total_verified if total_verified > 0 else 0.0,
            "inconclusive_rate": inconclusive_count / total_verified if total_verified > 0 else 0.0,
            "placebo_pass_rate": placebo_pass_count / total_verified if total_verified > 0 else 0.0,
            "total_verified": total_verified
        },
        "cost": {
            "replays_per_example": total_replays / len(examples) if examples else 0.0,
            "tokens_per_example": total_tokens / len(examples) if examples else 0.0,
            "time_per_example": total_time / len(examples) if examples else 0.0,
            "total_examples": len(examples)
        }
    }
    
    return metrics


def write_metrics(metrics: Dict[str, Any], output_path: Path):
    """Write aggregate metrics to JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Wrote metrics to {output_path}")

