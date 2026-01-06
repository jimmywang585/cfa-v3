#!/usr/bin/env python3
"""Compute metrics from existing ACD results in .test_results directory."""

import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional


def compute_within_k_acc(predicted_step: int, gold_step: int, k: int) -> bool:
    """Check if predicted step is within k steps of gold."""
    return abs(predicted_step - gold_step) <= k


def compute_metrics(
    examples: List[Dict[str, Any]],
    gold_labels: Optional[Dict[str, Dict[str, Any]]] = None,
    traces: Optional[Dict[str, List[Any]]] = None
) -> Dict[str, Any]:
    """
    Compute aggregate metrics.
    
    Args:
        examples: List of per-example results
        gold_labels: Optional gold labels dict {example_id: {mistake_step, mistake_agent}}
        traces: Optional traces dict {example_id: [StepRecord, ...]}
    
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
                            step_list = traces[example_id]
                            # Find step with matching step_idx
                            for step in step_list:
                                if isinstance(step, dict):
                                    if step.get("step_idx") == predicted_step:
                                        actual_agent = step.get("agent_id")
                                        break
                                else:
                                    # Assume it's an object with attributes
                                    if hasattr(step, "step_idx") and step.step_idx == predicted_step:
                                        actual_agent = step.agent_id if hasattr(step, "agent_id") else None
                                        break
                        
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
            if verdict_str == "Validated":
                validated_count += 1
            elif verdict_str == "PartiallyValidated":
                partially_validated_count += 1
            elif verdict_str == "Refuted":
                refuted_count += 1
            elif verdict_str == "Inconclusive":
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


def load_per_example_results(results_dir: Path) -> list:
    """Load per_example.jsonl results."""
    per_example_file = results_dir / "per_example.jsonl"
    if not per_example_file.exists():
        raise FileNotFoundError(f"per_example.jsonl not found in {results_dir}")
    
    results = []
    with open(per_example_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    
    print(f"Loaded {len(results)} per-example results")
    return results


def load_traces(results_dir: Path) -> dict:
    """Load traces_canonical.jsonl."""
    traces_file = results_dir / "traces_canonical.jsonl"
    if not traces_file.exists():
        print(f"Warning: traces_canonical.jsonl not found in {results_dir}")
        return {}
    
    traces_dict = {}
    with open(traces_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                step = json.loads(line)
                example_id = step.get("example_id")
                if example_id:
                    if example_id not in traces_dict:
                        traces_dict[example_id] = []
                    traces_dict[example_id].append(step)
    
    print(f"Loaded traces for {len(traces_dict)} examples")
    return traces_dict


def load_gold_labels(results_dir: Path, example_ids: set) -> dict:
    """Try to load gold labels from the dataset."""
    # Try to load from Who&When dataset
    try:
        print("Attempting to load gold labels from Who&When dataset...")
        # Import here to avoid dependency issues
        try:
            # Ensure we can import from acd
            import sys
            from pathlib import Path
            script_dir = Path(__file__).parent.parent
            if str(script_dir) not in sys.path:
                sys.path.insert(0, str(script_dir))
            from acd.data_loader import load_whowhen_dataset
        except ImportError as e:
            print(f"Warning: Could not import load_whowhen_dataset: {e}")
            return {}
        
        # Try both train and test splits
        gold_labels = {}
        for split in ["train", "test"]:
            try:
                print(f"  Trying split: {split}")
                examples = load_whowhen_dataset(
                    split=split,
                    include_gold=True,
                    max_examples=None
                )
                
                for ex in examples:
                    ex_id = ex.get("example_id")
                    if ex_id in example_ids and ex.get("gold"):
                        gold_labels[ex_id] = ex["gold"]
                
                if gold_labels:
                    print(f"  Found {len(gold_labels)} gold labels from {split} split")
                    break
            except Exception as e:
                print(f"  Failed to load from {split}: {e}")
                continue
        
        if gold_labels:
            print(f"Loaded gold labels for {len(gold_labels)} examples")
        else:
            print("Warning: No gold labels found in dataset")
        return gold_labels
    except Exception as e:
        print(f"Warning: Could not load gold labels: {e}")
        print("Computing metrics without gold labels (Who&When metrics will be skipped)")
        return {}


def main():
    results_dir = Path(".test_results")
    
    if not results_dir.exists():
        print(f"Error: {results_dir} does not exist")
        sys.exit(1)
    
    print(f"Computing metrics from results in: {results_dir.absolute()}")
    print("=" * 80)
    
    # Load results
    results = load_per_example_results(results_dir)
    traces = load_traces(results_dir)
    
    # Try to load gold labels from dataset
    example_ids = {r.get("example_id") for r in results if r.get("example_id")}
    gold_labels = load_gold_labels(results_dir, example_ids)
    
    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(
        results,
        gold_labels,
        traces if traces else None
    )
    
    # Write metrics
    metrics_file = results_dir / "aggregate_metrics.json"
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics written to: {metrics_file.absolute()}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("METRICS SUMMARY")
    print("=" * 80)
    
    if metrics.get("who_when"):
        ww = metrics["who_when"]
        if ww.get("total_with_gold", 0) > 0:
            print(f"\nWho&When Metrics (n={ww.get('total_with_gold', 0)}):")
            print(f"  Agent Accuracy: {ww.get('agent_acc', 0.0):.3f}")
            print(f"  Exact Step Accuracy: {ww.get('exact_step_acc', 0.0):.3f}")
            print(f"  Within 1 Accuracy: {ww.get('within_1_acc', 0.0):.3f}")
            print(f"  Within 3 Accuracy: {ww.get('within_3_acc', 0.0):.3f}")
            print(f"  Within 5 Accuracy: {ww.get('within_5_acc', 0.0):.3f}")
        else:
            print("\nWho&When Metrics: No gold labels available")
    
    if metrics.get("verification"):
        v = metrics["verification"]
        print(f"\nVerification Metrics (n={v.get('total_verified', 0)}):")
        print(f"  Validated Rate: {v.get('validated_rate', 0.0):.3f}")
        print(f"  Partially Validated Rate: {v.get('partially_validated_rate', 0.0):.3f}")
        print(f"  Refuted Rate: {v.get('refuted_rate', 0.0):.3f}")
        print(f"  Inconclusive Rate: {v.get('inconclusive_rate', 0.0):.3f}")
        print(f"  Placebo Pass Rate: {v.get('placebo_pass_rate', 0.0):.3f}")
    
    if metrics.get("cost"):
        c = metrics["cost"]
        print(f"\nCost Metrics (n={c.get('total_examples', 0)}):")
        print(f"  Replays per Example: {c.get('replays_per_example', 0.0):.2f}")
        print(f"  Tokens per Example: {c.get('tokens_per_example', 0.0):.0f}")
        print(f"  Time per Example: {c.get('time_per_example', 0.0):.2f}s")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
