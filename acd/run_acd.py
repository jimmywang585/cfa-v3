"""Main ACD runner - standalone implementation."""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

from .config import ACDConfig
from .schemas import (
    StepRecord, TrialRecord, SuspectScore, HypothesisNode, PropagationEdge,
    PatchSpec, ReplayResult, VerificationResult, VerificationVerdict, InconclusiveReason
)
from .canonicalize import canonicalize_trace, write_canonical_traces
from .segment_trials import segment_trials, write_trials
from .evidence import accumulate_evidence, write_suspects
from .hypothesis_graph import propose_hypotheses, propagation_edges, write_hypotheses
from .interventions import compile_patch, write_interventions, PatchCompilationResult
from .utils.debug_logger import DebugTraceLogger
from .placebo import placebo_patch
from .replay import run_paired_replay, write_replay_results
from .verify import compute_verification, write_verification
from .posterior import normalize_posteriors, update_posterior, propagate_verdict
from .select_voi import select_next_hypothesis
from .metrics import compute_metrics, write_metrics
from .utils.checkpoint import CheckpointCache
from .data_loader import load_whowhen_dataset
from .llm_client import SimpleLLMClient

logger = logging.getLogger(__name__)


def setup_logging(output_dir: Path, log_level: str = "INFO"):
    """Setup logging to file and console."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "debug.log"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )


def process_example(
    example: Dict[str, Any],
    config: ACDConfig,
    llm_client,
    checkpoint_cache: CheckpointCache,
    output_dir: Path,
    run_id: str,
    debug_logger: Optional[DebugTraceLogger] = None
) -> Dict[str, Any]:
    """
    Process a single example through the ACD pipeline.
    
    Args:
        example: Example dict with example_id, query, history, gold (optional)
        config: ACD configuration
        llm_client: LLM client instance
        checkpoint_cache: Checkpoint cache
        output_dir: Output directory
    
    Returns:
        Per-example result dict
    """
    start_time = time.time()
    example_id = example["example_id"]
    query = example["query"]
    history = example["history"]
    gold = example.get("gold")
    is_handcrafted = example.get("is_handcrafted", False)
    
    # Instrumentation tracking
    stage_reached = "canonicalize"
    replays_attempted = 0
    replays_completed = 0
    inconclusive_reason = None
    
    # 1. Canonicalize trace
    logger.info(f"[{example_id}] Canonicalizing trace...")
    steps = canonicalize_trace(example_id, trial_id=1, history=history, is_handcrafted=is_handcrafted)
    if not steps:
        return {
            "example_id": example_id,
            "error": "No steps in trace",
            "predicted_step": None,
            "predicted_agent": None,
            "verdict": VerificationVerdict.INCONCLUSIVE.value,
            "stage_reached": "canonicalize",
            "replays_attempted": 0,
            "replays_completed": 0,
            "inconclusive_reason": InconclusiveReason.NO_TRIALS.value
        }
    
    # Write canonical traces
    write_canonical_traces(steps, output_dir / "traces_canonical.jsonl")
    stage_reached = "segment_trials"
    
    # 2. Segment trials
    logger.info(f"[{example_id}] Segmenting trials...")
    trials = segment_trials(steps, example_id)
    if not trials:
        trials = [TrialRecord(
            example_id=example_id,
            trial_id=1,
            start_step=1,
            end_step=steps[-1].step_idx,
            boundary_reason="none"
        )]
    write_trials(trials, output_dir / "trials.jsonl")
    
    if not trials:
        inconclusive_reason = InconclusiveReason.NO_TRIALS.value
        stage_reached = "segment_trials"
    
    # 3. Process each trial
    all_suspects = []
    all_hypotheses = []
    all_edges = []
    all_patches = []
    all_replay_results = []
    all_verification_results = []
    
    validated_hypothesis = None
    validated_trial = None
    
    for trial in trials:
        logger.info(f"[{example_id}] Processing trial {trial.trial_id}...")
        
        # Evidence accumulation
        stage_reached = "evidence"
        suspects = accumulate_evidence(
            steps, trial, query, config, llm_client
        )
        all_suspects.extend(suspects)
        # Write only new suspects to avoid duplicates
        write_suspects(suspects, output_dir / "suspects.jsonl")
        
        if not suspects:
            if inconclusive_reason is None:
                inconclusive_reason = InconclusiveReason.NO_SUSPECTS.value
            continue
        
        # Get top M suspects
        top_suspects = sorted(suspects, key=lambda s: s.score, reverse=True)[:config.top_m_suspects]
        top_steps = [s for s in steps if s.step_idx in [sus.step_idx for sus in top_suspects]]
        
        # Propose hypotheses
        stage_reached = "hypotheses"
        hypotheses = propose_hypotheses(
            steps, top_steps, suspects, query, config, llm_client
        )
        if not hypotheses:
            if inconclusive_reason is None:
                inconclusive_reason = InconclusiveReason.NO_HYPOTHESES.value
            continue
        
        # Normalize posteriors
        hypotheses = normalize_posteriors(hypotheses)
        
        # Optional: propagation edges
        edges = propagation_edges(steps, hypotheses, query, llm_client)
        all_hypotheses.extend(hypotheses)
        all_edges.extend(edges)
        # Write only new hypotheses/edges to avoid duplicates
        write_hypotheses(hypotheses, edges, output_dir / "hypotheses.jsonl")
        
        # Initialize tested set
        tested_hypotheses = set()
        no_effect_count = 0
        total_candidates = 0
        
        # Experiment loop
        stage_reached = "patch"
        for exp_num in range(config.max_experiments_per_trial):
            logger.info(f"[{example_id}] Trial {trial.trial_id}, experiment {exp_num + 1}...")
            
            # Select next hypothesis via VoI
            try:
                next_hyp = select_next_hypothesis(
                    hypotheses, tested_hypotheses, expected_replay_cost=len(config.seeds) * 3
                )
            except ValueError:
                logger.info(f"[{example_id}] No more hypotheses to test (budget exhausted or all tested)")
                if inconclusive_reason is None:
                    inconclusive_reason = InconclusiveReason.BUDGET_EXCEEDED.value
                break
            
            tested_hypotheses.add(next_hyp.step_idx)
            logger.info(
                f"[{example_id}] Selected hypothesis: step={next_hyp.step_idx}, "
                f"type={next_hyp.error_type.value}, prior={next_hyp.prior:.3f}, "
                f"posterior={next_hyp.posterior:.3f}"
            )
            
            # Find step
            step = next((s for s in steps if s.step_idx == next_hyp.step_idx), None)
            if not step:
                logger.warning(f"[{example_id}] Step {next_hyp.step_idx} not found in steps")
                continue
            
            # Compile patch
            stage_reached = "patch"
            if debug_logger:
                debug_logger.log_event(
                    stage="select_hypothesis",
                    example_id=example_id,
                    status="success",
                    trial_id=trial.trial_id,
                    experiment_id=exp_num + 1,
                    step_id=next_hyp.step_idx,
                    hypothesis_type=next_hyp.error_type.value,
                    metrics={"prior": next_hyp.prior, "posterior": next_hyp.posterior}
                )
            
            patch_result = compile_patch(
                step, next_hyp, query, config, llm_client,
                run_id=run_id, experiment_id=exp_num + 1
            )
            
            if debug_logger and patch_result.parse_result:
                debug_logger.log_event(
                    stage="llm_patch_raw",
                    example_id=example_id,
                    status="success" if patch_result.parse_result.success else "failed",
                    trial_id=trial.trial_id,
                    experiment_id=exp_num + 1,
                    step_id=step.step_idx,
                    operator=patch_result.parse_result.parsed.get("operator") if patch_result.parse_result.parsed else None,
                    raw_response=patch_result.raw_response[:300] if patch_result.raw_response else None
                )
            
            if not patch_result.success:
                error_code = patch_result.error_code or InconclusiveReason.PATCH_INVALID.value
                
                # If NO_EFFECT, skip replay but continue to next candidate
                if error_code == InconclusiveReason.SKIPPED_NO_EFFECT.value:
                    total_candidates += 1
                    no_effect_count += 1
                    logger.info(
                        f"[{example_id}] Patch has no effect (identical to original), skipping replay"
                    )
                    if debug_logger:
                        debug_logger.log_event(
                            stage="llm_patch_parsed",
                            example_id=example_id,
                            status="skipped",
                            trial_id=trial.trial_id,
                            experiment_id=exp_num + 1,
                            step_id=step.step_idx,
                            error_code=error_code,
                            error_detail=patch_result.error_detail
                        )
                    # Don't set inconclusive_reason for NO_EFFECT - try next candidate
                    continue
                
                total_candidates += 1
                
                logger.warning(
                    f"[{example_id}] Patch compilation failed: {error_code}\n"
                    f"  Detail: {patch_result.error_detail}\n"
                    f"  Step: {step.step_idx}, Operator intended: {patch_result.parse_result.parsed.get('operator') if patch_result.parse_result and patch_result.parse_result.parsed else 'unknown'}"
                )
                if debug_logger:
                    debug_logger.log_event(
                        stage="llm_patch_parsed",
                        example_id=example_id,
                        status="failed",
                        trial_id=trial.trial_id,
                        experiment_id=exp_num + 1,
                        step_id=step.step_idx,
                        error_code=error_code,
                        error_detail=patch_result.error_detail,
                        parse_strategy=getattr(patch_result.parse_result, 'parse_strategy', None) if patch_result.parse_result else None,
                        json_valid=getattr(patch_result.parse_result, 'json_valid', False) if patch_result.parse_result else False
                    )
                if inconclusive_reason is None:
                    inconclusive_reason = error_code
                continue
            
            patch = patch_result.patch
            
            if debug_logger:
                debug_logger.log_event(
                    stage="llm_patch_parsed",
                    example_id=example_id,
                    status="success",
                    trial_id=trial.trial_id,
                    experiment_id=exp_num + 1,
                    step_id=step.step_idx,
                    operator=patch.operator.value,
                    metrics=patch_result.minimality_metrics or {}
                )
            
            logger.info(
                f"[{example_id}] Patch compiled: operator={patch.operator.value}, "
                f"patch_id={patch.patch_id}, "
                f"length_delta={patch_result.minimality_metrics.get('length_delta_percent', 0):.1f}%"
            )
            all_patches.append(patch)
            # Write only new patch to avoid duplicates
            write_interventions([patch], output_dir / "interventions.jsonl")
            
            # Compile placebo
            placebo = placebo_patch(step, patch.operator, config, llm_client)
            if not placebo:
                logger.warning(f"[{example_id}] Placebo compilation failed")
                if inconclusive_reason is None:
                    inconclusive_reason = InconclusiveReason.PLACEBO_INVALID.value
                continue
            
            logger.info(f"[{example_id}] Placebo compiled: patch_id={placebo.patch_id}")
            all_patches.append(placebo)
            # Write only new placebo to avoid duplicates
            write_interventions([placebo], output_dir / "interventions.jsonl")
            
            # Run paired replay
            stage_reached = "replay"
            from .utils.patch_applier import ensure_string
            baseline_text = ensure_string(step.text)
            replays_attempted += len(config.seeds) * 3  # baseline + patched + placebo
            
            if debug_logger:
                debug_logger.log_event(
                    stage="replay_start",
                    example_id=example_id,
                    status="started",
                    trial_id=trial.trial_id,
                    experiment_id=exp_num + 1,
                    step_id=step.step_idx,
                    operator=patch.operator.value,
                    metrics={"num_seeds": len(config.seeds)}
                )
            
            logger.info(f"[{example_id}] Starting replay: step={step.step_idx}, seeds={config.seeds}")
            try:
                baseline_results, patched_results, placebo_results = run_paired_replay(
                    example_id, query, steps, step.step_idx,
                    baseline_text, patch, placebo, config.seeds,
                    checkpoint_cache, llm_client, example.get("ground_truth"),
                    trial_start_step=trial.start_step
                )
                replays_completed += len(baseline_results) + len(patched_results) + len(placebo_results)
                
                if debug_logger:
                    debug_logger.log_event(
                        stage="replay_result",
                        example_id=example_id,
                        status="success",
                        trial_id=trial.trial_id,
                        experiment_id=exp_num + 1,
                        step_id=step.step_idx,
                        metrics={
                            "baseline_count": len(baseline_results),
                            "patched_count": len(patched_results),
                            "placebo_count": len(placebo_results),
                            "baseline_scores": [r.judge_score for r in baseline_results],
                            "patched_scores": [r.judge_score for r in patched_results],
                            "placebo_scores": [r.judge_score for r in placebo_results]
                        }
                    )
                
                logger.info(
                    f"[{example_id}] Replay completed: baseline={len(baseline_results)}, "
                    f"patched={len(patched_results)}, placebo={len(placebo_results)}"
                )
            except Exception as e:
                error_msg = str(e)
                logger.error(f"[{example_id}] Replay failed: {error_msg}", exc_info=True)
                if debug_logger:
                    debug_logger.log_event(
                        stage="replay_result",
                        example_id=example_id,
                        status="failed",
                        trial_id=trial.trial_id,
                        experiment_id=exp_num + 1,
                        step_id=step.step_idx,
                        error_code=InconclusiveReason.REPLAY_ERROR.value,
                        error_detail=error_msg
                    )
                if inconclusive_reason is None:
                    inconclusive_reason = InconclusiveReason.REPLAY_ERROR.value
                continue
            
            all_replay_results.extend(baseline_results + patched_results + placebo_results)
            # Write only new replay results to avoid duplicates
            new_replay_results = baseline_results + patched_results + placebo_results
            write_replay_results(new_replay_results, output_dir / "replay_results.jsonl")
            
            # Compute verification
            stage_reached = "judge"
            logger.info(f"[{example_id}] Computing verification...")
            verification = compute_verification(
                baseline_results, patched_results, placebo_results,
                patch, placebo, config
            )
            
            # Add error codes if inconclusive
            if verification.verdict == VerificationVerdict.INCONCLUSIVE:
                if not verification.error_code:
                    # Check for specific error conditions
                    has_errors = (
                        any(r.error for r in baseline_results) or
                        any(r.error for r in patched_results) or
                        any(r.error for r in placebo_results)
                    )
                    if has_errors:
                        verification.error_code = InconclusiveReason.REPLAY_ERROR.value
                        verification.error_detail = "Replay execution errors detected"
                    else:
                        verification.error_code = InconclusiveReason.JUDGE_ERROR.value
                        verification.error_detail = "Verification signals inconclusive"
            
            if debug_logger:
                debug_logger.log_event(
                    stage="verification_result",
                    example_id=example_id,
                    status="success" if verification.verdict != VerificationVerdict.INCONCLUSIVE else "inconclusive",
                    trial_id=trial.trial_id,
                    experiment_id=exp_num + 1,
                    step_id=step.step_idx,
                    operator=patch.operator.value,
                    error_code=verification.error_code,
                    metrics={
                        "verdict": verification.verdict.value,
                        "delta": verification.delta,
                        "delta_placebo": verification.delta_placebo,
                        "specificity": verification.specificity,
                        "stability": verification.stability
                    }
                )
            
            all_verification_results.append(verification)
            # Write only new verification to avoid duplicates
            write_verification([verification], output_dir / "verification.jsonl")
            logger.info(
                f"[{example_id}] Verification: verdict={verification.verdict.value}, "
                f"delta={verification.delta:.3f}, specificity={verification.specificity:.3f}"
            )
            
            # Update posterior
            next_hyp = update_posterior(next_hyp, verification.verdict)
            
            # Propagate if validated/refuted
            if verification.verdict in {VerificationVerdict.VALIDATED, VerificationVerdict.REFUTED}:
                hypotheses = propagate_verdict(hypotheses, edges, next_hyp, verification.verdict)
            
            # Early stopping if validated
            if verification.verdict == VerificationVerdict.VALIDATED:
                validated_hypothesis = next_hyp
                validated_trial = trial
                stage_reached = "done"
                logger.info(f"[{example_id}] Validated hypothesis at step {next_hyp.step_idx}, stopping trial")
                break
        
        # Stop if we found a validated hypothesis
        if validated_hypothesis:
            break
        
        # Check if all candidates were NO_EFFECT
        if total_candidates > 0 and no_effect_count == total_candidates:
            logger.warning(
                f"[{example_id}] All {total_candidates} candidates had NO_EFFECT "
                f"(identical to original). This will be marked in run summary."
            )
            if inconclusive_reason is None:
                inconclusive_reason = InconclusiveReason.SKIPPED_NO_EFFECT.value
    
    # Choose final attribution
    stage_reached = "done"
    best_verification = None
    if all_verification_results:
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
    
    if validated_hypothesis:
        final_step = validated_hypothesis.step_idx
        # Extract agent_id from actual step, not hypothesis (more reliable)
        step = next((s for s in steps if s.step_idx == validated_hypothesis.step_idx), None)
        final_agent = step.agent_id if step else validated_hypothesis.agent_id
        final_type = validated_hypothesis.error_type.value
        final_verdict = VerificationVerdict.VALIDATED.value
        inconclusive_reason = None
    else:
        # Choose highest posterior
        if all_hypotheses:
            best_hyp = max(all_hypotheses, key=lambda h: h.posterior)
            final_step = best_hyp.step_idx
            # Extract agent_id from actual step, not hypothesis (more reliable)
            step = next((s for s in steps if s.step_idx == best_hyp.step_idx), None)
            final_agent = step.agent_id if step else best_hyp.agent_id
            final_type = best_hyp.error_type.value
            # Use best verification verdict if available, otherwise INCONCLUSIVE
            if best_verification:
                final_verdict = best_verification.verdict.value
            else:
                final_verdict = VerificationVerdict.INCONCLUSIVE.value
            if inconclusive_reason is None:
                # If we never attempted replay, that's the issue
                if replays_attempted == 0:
                    inconclusive_reason = InconclusiveReason.REPLAY_NOT_CALLED.value
                else:
                    inconclusive_reason = InconclusiveReason.UNKNOWN.value
        else:
            final_step = None
            final_agent = None
            final_type = None
            final_verdict = VerificationVerdict.INCONCLUSIVE.value
            if inconclusive_reason is None:
                inconclusive_reason = InconclusiveReason.NO_HYPOTHESES.value
    
    elapsed_time = time.time() - start_time
    
    # Track token usage (approximate)
    num_llm_calls = getattr(llm_client, '_call_count', 0)
    prompt_chars = getattr(llm_client, '_prompt_chars_total', 0)
    response_chars = getattr(llm_client, '_response_chars_total', 0)
    estimated_tokens = (prompt_chars + response_chars) / 4 if (prompt_chars + response_chars) > 0 else 0
    
    result = {
        "example_id": example_id,
        "predicted_step": final_step,
        "predicted_agent": final_agent,
        "predicted_type": final_type,
        "verdict": final_verdict,
        "stage_reached": stage_reached,
        "replays_attempted": replays_attempted,
        "replays_completed": replays_completed,
        "inconclusive_reason": inconclusive_reason,
        "compute_stats": {
            "replays": len(all_replay_results),
            "tokens": int(estimated_tokens),
            "num_llm_calls": num_llm_calls,
            "prompt_chars": prompt_chars,
            "response_chars": response_chars,
            "time_seconds": elapsed_time
        }
    }
    
    # Add verification metrics from best verification result
    if best_verification:
        result["delta"] = best_verification.delta
        result["delta_placebo"] = best_verification.delta_placebo
        result["specificity"] = best_verification.specificity
        result["stability"] = best_verification.stability
        result["placebo_delta"] = best_verification.delta_placebo  # For metrics computation
    
    # Write per-example result
    per_example_path = output_dir / "per_example.jsonl"
    with open(per_example_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(result) + '\n')
        f.flush()
    
    return result


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="CFA v3: Active Causal Debugger")
    parser.add_argument("--config", type=str, default="acd/config.yaml",
                       help="Path to config YAML file")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of examples")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Output directory (overrides config)")
    parser.add_argument("--log-level", type=str, default="INFO",
                       help="Logging level")
    
    args = parser.parse_args()
    
    # Load config
    try:
        config = ACDConfig.from_file(args.config)
    except FileNotFoundError:
        logger.warning(f"Config file not found: {args.config}, using defaults")
        config = ACDConfig.default()
    
    # Setup output directory
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = Path(args.output_dir) / run_id
    else:
        output_dir = config.output_dir / run_id
    
    setup_logging(output_dir, args.log_level)
    
    # Clear JSONL files at start of run (they will be appended to during processing)
    jsonl_files = [
        "traces_canonical.jsonl",
        "trials.jsonl",
        "suspects.jsonl",
        "hypotheses.jsonl",
        "interventions.jsonl",
        "replay_results.jsonl",
        "verification.jsonl",
        "per_example.jsonl"
    ]
    for jsonl_file in jsonl_files:
        jsonl_path = output_dir / jsonl_file
        if jsonl_path.exists():
            jsonl_path.unlink()
    
    logger.info("=" * 80)
    logger.info("CFA v3: Active Causal Debugger (ACD)")
    logger.info("=" * 80)
    logger.info(f"Output directory: {output_dir.absolute()}")
    logger.info(f"Output files:")
    for jsonl_file in jsonl_files:
        logger.info(f"  - {jsonl_file}: {output_dir / jsonl_file}")
    logger.info("=" * 80)
    
    # Initialize debug trace logger
    debug_logger = DebugTraceLogger(output_dir / "debug_trace.jsonl", run_id)
    
    # Initialize LLM client
    logger.info(f"Initializing LLM client with model: {config.model_name}")
    try:
        llm_client = SimpleLLMClient(
            model_name=config.model_name,
            temperature=config.temperature,
            seed=config.seed
        )
    except Exception as e:
        logger.error(f"Failed to initialize LLM client: {e}")
        sys.exit(1)
    
    # Load dataset
    logger.info("Loading Who&When dataset...")
    try:
        examples = load_whowhen_dataset(
            hf_name=config.dataset_name,
            split=config.dataset_split,
            include_correct=config.include_correct,
            max_examples=args.limit or config.max_examples,
            configs=config.dataset_configs,
            include_gold=config.include_gold
        )
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        sys.exit(1)
    
    logger.info(f"Loaded {len(examples)} examples")
    
    # Initialize checkpoint cache
    checkpoint_cache = CheckpointCache()
    
    # Process examples
    results = []
    gold_labels = {}
    
    for i, example in enumerate(examples):
        logger.info(f"\n{'=' * 80}")
        logger.info(f"Processing example {i + 1}/{len(examples)}: {example['example_id']}")
        logger.info(f"{'=' * 80}")
        
        # Extract gold labels if available
        if example.get("gold"):
            gold_labels[example["example_id"]] = example["gold"]
        
        try:
            result = process_example(
                example, config, llm_client, checkpoint_cache, output_dir,
                run_id=run_id, debug_logger=debug_logger
            )
            results.append(result)
        except Exception as e:
            logger.error(f"Failed to process {example['example_id']}: {e}", exc_info=True)
            results.append({
                "example_id": example["example_id"],
                "error": str(e),
                "predicted_step": None,
                "predicted_agent": None,
                "verdict": VerificationVerdict.INCONCLUSIVE.value
            })
    
        # Load traces for accurate agent accuracy computation
    traces_dict = {}
    traces_file = output_dir / "traces_canonical.jsonl"
    if traces_file.exists():
        from .schemas import StepRecord
        import json
        with open(traces_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    step = StepRecord.model_validate_json(line)
                    if step.example_id not in traces_dict:
                        traces_dict[step.example_id] = []
                    traces_dict[step.example_id].append(step)
        logger.info(f"Loaded traces for {len(traces_dict)} examples")
    
    # Compute metrics
    logger.info("\nComputing metrics...")
    metrics = compute_metrics(
        results, 
        gold_labels if config.include_gold else None,
        traces_dict if traces_dict else None
    )
    write_metrics(metrics, output_dir / "aggregate_metrics.json")
    
    # Check for critical issues
    no_replays = metrics.get("cost", {}).get("replays_per_example", 0) == 0.0
    all_inconclusive = metrics.get("verification", {}).get("inconclusive_rate", 0.0) == 1.0
    
    # Write run summary
    summary = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "config": config.config,
        "total_examples": len(examples),
        "processed_examples": len(results),
        "metrics": metrics,
        "warnings": {
            "no_replays": no_replays,
            "all_inconclusive": all_inconclusive
        }
    }
    
    with open(output_dir / "run_summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    
    # Close debug logger
    debug_logger.close()
    
    logger.info("\n" + "=" * 80)
    logger.info("ACD Run Complete")
    logger.info(f"Results written to: {output_dir}")
    
    # Warn about critical issues
    if no_replays:
        logger.error("CRITICAL: No replays executed. Pipeline may have issues.")
    if all_inconclusive:
        logger.warning("All verdicts are inconclusive. Check debug logs for details.")
    
    logger.info("=" * 80)
    
    # Set exit code if critical issues
    if no_replays:
        sys.exit(1)


if __name__ == "__main__":
    main()
