"""Posterior update and propagation."""

import logging
from typing import List, Dict

from .schemas import HypothesisNode, VerificationVerdict, PropagationEdge

logger = logging.getLogger(__name__)


def normalize_posteriors(hypotheses: List[HypothesisNode]) -> List[HypothesisNode]:
    """Normalize posteriors per trial so they sum to 1.0."""
    # Group by trial
    by_trial: Dict[int, List[HypothesisNode]] = {}
    for hyp in hypotheses:
        if hyp.trial_id not in by_trial:
            by_trial[hyp.trial_id] = []
        by_trial[hyp.trial_id].append(hyp)
    
    # Normalize each trial
    for trial_id, trial_hypotheses in by_trial.items():
        total = sum(h.posterior for h in trial_hypotheses)
        if total > 0:
            for hyp in trial_hypotheses:
                hyp.posterior = hyp.posterior / total
    
    return hypotheses


def update_posterior(
    hypothesis: HypothesisNode,
    verdict: VerificationVerdict
) -> HypothesisNode:
    """
    Update posterior based on verification verdict.
    
    Update factors:
    - Validated: posterior *= 3.0
    - PartiallyValidated: posterior *= 1.7
    - Refuted: posterior *= 0.2
    - Inconclusive: posterior *= 0.8
    """
    if verdict == VerificationVerdict.VALIDATED:
        hypothesis.posterior *= 3.0
    elif verdict == VerificationVerdict.PARTIALLY_VALIDATED:
        hypothesis.posterior *= 1.7
    elif verdict == VerificationVerdict.REFUTED:
        hypothesis.posterior *= 0.2
    elif verdict == VerificationVerdict.INCONCLUSIVE:
        hypothesis.posterior *= 0.8
    
    # Clamp to [0, 1]
    hypothesis.posterior = max(0.0, min(1.0, hypothesis.posterior))
    
    return hypothesis


def propagate_verdict(
    hypotheses: List[HypothesisNode],
    edges: List[PropagationEdge],
    validated_hypothesis: HypothesisNode,
    verdict: VerificationVerdict
) -> List[HypothesisNode]:
    """
    Propagate verdict through causal graph.
    
    - If validated: boost ancestors by 1.2
    - If refuted: downweight ancestors by 0.8
    """
    if verdict not in {VerificationVerdict.VALIDATED, VerificationVerdict.REFUTED}:
        return hypotheses
    
    # Find ancestors (nodes with edges pointing to validated node)
    ancestor_steps = set()
    for edge in edges:
        if edge.dst_step == validated_hypothesis.step_idx:
            ancestor_steps.add(edge.src_step)
    
    # Update ancestor posteriors
    factor = 1.2 if verdict == VerificationVerdict.VALIDATED else 0.8
    
    for hyp in hypotheses:
        if hyp.step_idx in ancestor_steps and hyp.trial_id == validated_hypothesis.trial_id:
            hyp.posterior *= factor
            hyp.posterior = max(0.0, min(1.0, hyp.posterior))
    
    return hypotheses

