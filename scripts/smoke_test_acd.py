"""Smoke test script for ACD pipeline."""

import sys
import json
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from acd.run_acd import main
import argparse


def run_smoke_test(num_examples: int = 10):
    """Run ACD on a small number of examples and print key metrics."""
    # Override sys.argv for main()
    original_argv = sys.argv
    sys.argv = [
        "run_acd.py",
        "--limit", str(num_examples),
        "--output-dir", ".test_results_smoke",
        "--log-level", "INFO"
    ]
    
    try:
        main()
    except SystemExit as e:
        # main() may exit with code 1 if critical issues
        exit_code = e.code
    finally:
        sys.argv = original_argv
    
    # Read results
    output_dir = Path(".test_results_smoke")
    if not output_dir.exists():
        print("ERROR: Output directory not created")
        return 1
    
    metrics_file = output_dir / "aggregate_metrics.json"
    if not metrics_file.exists():
        print("ERROR: aggregate_metrics.json not found")
        return 1
    
    with open(metrics_file) as f:
        metrics = json.load(f)
    
    # Print key metrics
    print("\n" + "=" * 80)
    print("SMOKE TEST RESULTS")
    print("=" * 80)
    
    verification = metrics.get("verification", {})
    cost = metrics.get("cost", {})
    
    placebo_pass_rate = verification.get("placebo_pass_rate", 0.0)
    validated_rate = verification.get("validated_rate", 0.0)
    partially_validated_rate = verification.get("partially_validated_rate", 0.0)
    replays_per_example = cost.get("replays_per_example", 0.0)
    
    print(f"Placebo Pass Rate: {placebo_pass_rate:.2%}")
    print(f"Validated Rate: {validated_rate:.2%}")
    print(f"Partially Validated Rate: {partially_validated_rate:.2%}")
    print(f"Replays per Example: {replays_per_example:.1f}")
    print("=" * 80)
    
    # Check success criteria
    success = True
    if placebo_pass_rate < 0.8:
        print(f"WARNING: Placebo pass rate {placebo_pass_rate:.2%} < 0.8")
        success = False
    
    if replays_per_example == 0.0:
        print("ERROR: No replays executed")
        success = False
    
    if validated_rate == 0.0 and partially_validated_rate == 0.0:
        print("WARNING: No validated or partially validated verdicts")
        # This is a warning, not a failure (depends on data quality)
    
    return 0 if success else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test for ACD pipeline")
    parser.add_argument("--num-examples", type=int, default=10, help="Number of examples to test")
    args = parser.parse_args()
    
    exit_code = run_smoke_test(args.num_examples)
    sys.exit(exit_code)

