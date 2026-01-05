"""Value of Information (VoI) selection."""

import math
import logging
from typing import List, Set

from .schemas import HypothesisNode

logger = logging.getLogger(__name__)


def role_weight(role: str) -> float:
    """Get role weight for impact calculation."""
    role_lower = role.lower()
    if "planner" in role_lower:
        return 1.3
    elif "critic" in role_lower or "reflection" in role_lower:
        return 1.2
    elif "executor" in role_lower:
        return 1.0
    elif "tool" in role_lower:
        return 0.9
    else:
        return 1.0


def compute_voi_score(
    hypothesis: HypothesisNode,
    tested_hypotheses: Set[int],
    expected_replay_cost: int = 3
) -> float:
    """
    Compute Value of Information score for hypothesis.
    
    score = uncertainty * impact / cost
    
    where:
    - uncertainty = p(h) * (1 - p(h))
    - impact = exp(-0.03 * step_idx) * role_weight(role)
    - cost = expected_replays (default 3 * |seeds|)
    """
    # Skip if already tested
    if hypothesis.step_idx in tested_hypotheses:
        return -1.0  # Negative to exclude from selection
    
    # Uncertainty
    uncertainty = hypothesis.posterior * (1 - hypothesis.posterior)
    
    # Impact (decay with step index, boost by role)
    impact = math.exp(-0.03 * hypothesis.step_idx) * role_weight(hypothesis.role)
    
    # Cost
    cost = expected_replay_cost
    
    # VoI score
    if cost == 0:
        return 0.0
    
    score = (uncertainty * impact) / cost
    
    return score


def select_next_hypothesis(
    hypotheses: List[HypothesisNode],
    tested_hypotheses: Set[int],
    expected_replay_cost: int = 3
) -> HypothesisNode:
    """
    Select next hypothesis to test via VoI.
    
    Returns:
        HypothesisNode with highest VoI score
    """
    if not hypotheses:
        raise ValueError("No hypotheses available")
    
    # Compute scores
    scores = [
        (hyp, compute_voi_score(hyp, tested_hypotheses, expected_replay_cost))
        for hyp in hypotheses
    ]
    
    # Filter out negative scores (already tested)
    scores = [(hyp, score) for hyp, score in scores if score >= 0]
    
    if not scores:
        # All tested, return first untested if any
        untested = [h for h in hypotheses if h.step_idx not in tested_hypotheses]
        if untested:
            return untested[0]
        return hypotheses[0]  # Fallback
    
    # Select highest score
    best_hyp, best_score = max(scores, key=lambda x: x[1])
    
    logger.debug(f"Selected hypothesis step {best_hyp.step_idx} with VoI score {best_score:.4f}")
    
    return best_hyp

