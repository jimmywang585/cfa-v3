# Evaluation Fixes for Test Results

## Issues Identified

1. **100% Inconclusive Rate**: All verdicts were being marked as "Inconclusive" even when verification produced "Refuted" verdicts
2. **Placebo Pass Rate = 0.0**: `placebo_delta` was not being tracked in per_example results
3. **Agent Accuracy < Step Accuracy**: `predicted_agent` was extracted from hypothesis (LLM-generated) instead of actual step, causing inconsistencies

## Root Causes

### Issue 1: Verdict Always INCONCLUSIVE
- **Problem**: When no hypothesis was validated, `final_verdict` was always set to `INCONCLUSIVE`, even if verification experiments produced "Refuted" verdicts
- **Location**: `acd/run_acd.py` line ~491
- **Fix**: Track best verification result across all experiments and use its verdict

### Issue 2: Placebo Delta Not Tracked
- **Problem**: `placebo_delta` was computed in `VerificationResult` but not copied to per_example result
- **Location**: `acd/run_acd.py` result dict
- **Fix**: Include `delta_placebo` from best verification result in per_example result

### Issue 3: Agent ID from Hypothesis Instead of Step
- **Problem**: `predicted_agent` was taken from `hypothesis.agent_id`, which comes from LLM hypothesis proposal and may be incorrect
- **Location**: `acd/run_acd.py` line ~480, ~489
- **Fix**: Extract `agent_id` from actual `StepRecord` instead of hypothesis

## Fixes Applied

### 1. Track Best Verification Result
```python
# Find best verification result (prefer Validated > PartiallyValidated > Refuted > Inconclusive)
verdict_priority = {
    VerificationVerdict.VALIDATED: 4,
    VerificationVerdict.PARTIALLY_VALIDATED: 3,
    VerificationVerdict.REFUTED: 2,
    VerificationVerdict.INCONCLUSIVE: 1
}
best_verification = max(
    all_verification_results,
    key=lambda v: verdict_priority.get(v.verdict, 0)
)
```

### 2. Use Best Verification Verdict
```python
# Use best verification verdict if available, otherwise INCONCLUSIVE
if best_verification:
    final_verdict = best_verification.verdict.value
else:
    final_verdict = VerificationVerdict.INCONCLUSIVE.value
```

### 3. Extract Agent ID from Step
```python
# Extract agent_id from actual step, not hypothesis (more reliable)
step = next((s for s in steps if s.step_idx == best_hyp.step_idx), None)
final_agent = step.agent_id if step else best_hyp.agent_id
```

### 4. Include Placebo Delta in Result
```python
# Add verification metrics from best verification result
if best_verification:
    result["delta"] = best_verification.delta
    result["delta_placebo"] = best_verification.delta_placebo
    result["specificity"] = best_verification.specificity
    result["stability"] = best_verification.stability
    result["placebo_delta"] = best_verification.delta_placebo  # For metrics computation
```

## Expected Outcomes

After these fixes:

1. **Inconclusive Rate**: Should reflect actual verification verdicts (may still be high if all experiments are Refuted, but will be accurate)
2. **Placebo Pass Rate**: Should be computed correctly from `placebo_delta` in per_example results
3. **Agent Accuracy**: Should be more consistent with step accuracy since agent_id comes from actual step

## Remaining Issues

1. **All Judge Scores = 0.0**: This is a separate issue with the judge/replay evaluation. All baseline, patched, and placebo scores are 0.0, leading to `delta=0.0` and "Refuted" verdicts. This needs investigation in the replay/judge logic.

2. **Minimality Failures**: Many patches still fail minimality validation (20%+ length delta). This may require adjusting thresholds or improving patch generation prompts.

## Files Modified

- `acd/run_acd.py`: Fixed verdict selection, agent_id extraction, and placebo_delta tracking

