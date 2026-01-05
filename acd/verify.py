"""Verification logic and verdict computation."""

import logging
import statistics
from typing import List

from .schemas import (
    ReplayResult, VerificationResult, VerificationVerdict, PatchSpec, InconclusiveReason
)

logger = logging.getLogger(__name__)


def compute_verification(
    baseline_results: List[ReplayResult],
    patched_results: List[ReplayResult],
    placebo_results: List[ReplayResult],
    tested_patch: PatchSpec,
    placebo_patch: PatchSpec,
    config
) -> VerificationResult:
    """
    Compute verification result from replay outcomes.
    
    Returns:
        VerificationResult with verdict and signals
    """
    # Extract judge scores
    baseline_scores = [r.judge_score for r in baseline_results if r.error is None]
    patched_scores = [r.judge_score for r in patched_results if r.error is None]
    placebo_scores = [r.judge_score for r in placebo_results if r.error is None]
    
    # Check for errors
    has_errors = (
        any(r.error for r in baseline_results) or
        any(r.error for r in patched_results) or
        any(r.error for r in placebo_results)
    )
    
    if has_errors or not baseline_scores or not patched_scores or not placebo_scores:
        error_code = InconclusiveReason.REPLAY_ERROR.value
        error_detail = "Replay errors or missing results"
        if has_errors:
            error_detail = "Replay execution errors detected"
        elif not baseline_scores:
            error_detail = "No baseline replay results"
        elif not patched_scores:
            error_detail = "No patched replay results"
        elif not placebo_scores:
            error_detail = "No placebo replay results"
        
        return VerificationResult(
            example_id=tested_patch.example_id,
            trial_id=tested_patch.trial_id,
            tested_patch_id=tested_patch.patch_id,
            placebo_patch_id=placebo_patch.patch_id,
            baseline_patch_id="baseline",
            delta=0.0,
            delta_placebo=0.0,
            specificity=0.0,
            stability=1.0,
            verdict=VerificationVerdict.INCONCLUSIVE,
            notes=error_detail,
            error_code=error_code,
            error_detail=error_detail
        )
    
    # Compute deltas
    mean_baseline = statistics.mean(baseline_scores)
    mean_patched = statistics.mean(patched_scores)
    mean_placebo = statistics.mean(placebo_scores)
    
    delta = mean_patched - mean_baseline
    delta_placebo = mean_placebo - mean_baseline
    specificity = delta - delta_placebo
    
    # Compute stability (stddev of patched - baseline differences)
    differences = [p - b for p, b in zip(patched_scores, baseline_scores)]
    if len(differences) > 1:
        stability = statistics.stdev(differences)
    else:
        stability = 0.0
    
    # Determine verdict
    verdict = determine_verdict(delta, specificity, stability, config)
    
    notes = f"delta={delta:.3f}, specificity={specificity:.3f}, stability={stability:.3f}"
    
    return VerificationResult(
        example_id=tested_patch.example_id,
        trial_id=tested_patch.trial_id,
        tested_patch_id=tested_patch.patch_id,
        placebo_patch_id=placebo_patch.patch_id,
        baseline_patch_id="baseline",
        delta=delta,
        delta_placebo=delta_placebo,
        specificity=specificity,
        stability=stability,
        verdict=verdict,
        notes=notes
    )


def determine_verdict(
    delta: float,
    specificity: float,
    stability: float,
    config
) -> VerificationVerdict:
    """Determine verification verdict based on thresholds."""
    # Validated: delta >= 0.15 AND specificity >= 0.10 AND stability <= 0.20
    if (delta >= config.validated_delta_threshold and
        specificity >= config.validated_specificity_threshold and
        stability <= config.validated_stability_threshold):
        return VerificationVerdict.VALIDATED
    
    # PartiallyValidated: delta >= 0.08 AND specificity >= 0.05
    if (delta >= config.partial_delta_threshold and
        specificity >= config.partial_specificity_threshold):
        return VerificationVerdict.PARTIALLY_VALIDATED
    
    # Refuted: delta <= 0.02 OR specificity <= 0.0
    if delta <= 0.02 or specificity <= 0.0:
        return VerificationVerdict.REFUTED
    
    # Inconclusive: everything else
    return VerificationVerdict.INCONCLUSIVE


def write_verification(results: List[VerificationResult], output_path):
    """Write verification results to JSONL file (append mode)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'a', encoding='utf-8') as f:
        for result in results:
            f.write(result.model_dump_json() + '\n')
            f.flush()
    
    logger.info(f"Wrote {len(results)} verification results to {output_path}")

