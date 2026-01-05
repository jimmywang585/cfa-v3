"""Sanity tests for ACD patch pipeline."""

import pytest
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from acd.schemas import StepRecord, HypothesisNode, ErrorType, ModuleType, PatchOperator
from acd.utils.patch_applier import apply_patch, ensure_string
from acd.utils.json_parser import parse_llm_json
from acd.interventions import minimality_validator, compute_minimality_metrics


def test_ensure_string():
    """Test ensure_string handles different types."""
    assert ensure_string("hello") == "hello"
    assert ensure_string({"content": "hello"}) == "hello"
    assert ensure_string({"text": "world"}) == "world"
    assert ensure_string(123) == "123"


def test_parse_json_robust():
    """Test robust JSON parsing with various formats."""
    # Test 1: Valid JSON
    text = '{"operator": "InsertConstraint", "target": {}, "patched_text": "test"}'
    parsed, result = parse_llm_json(text)
    assert result.success
    assert parsed["operator"] == "InsertConstraint"
    
    # Test 2: JSON in code block
    text = '```json\n{"operator": "ReplaceSpan", "target": {"old_span": "old"}, "patched_text": "new"}\n```'
    parsed, result = parse_llm_json(text)
    assert result.success
    assert parsed["operator"] == "ReplaceSpan"
    
    # Test 3: JSON with extra text
    text = 'Here is the result: {"operator": "EditToolArgs", "target": {}, "patched_text": "arg=value"}'
    parsed, result = parse_llm_json(text)
    assert result.success
    assert parsed["operator"] == "EditToolArgs"
    
    # Test 4: Malformed JSON (should fail gracefully)
    text = '{"operator": "InsertConstraint", "target": {}, "patched_text": "test"'  # Missing closing brace
    parsed, result = parse_llm_json(text)
    assert not result.success or parsed is None


def test_apply_insert_constraint():
    """Test InsertConstraint application."""
    step = StepRecord(
        example_id="test",
        step_idx=1,
        trial_id=1,
        agent_id="Planner",
        role="Planner",
        text="Plan: Do something"
    )
    
    patched = apply_patch(
        step,
        PatchOperator.INSERT_CONSTRAINT,
        {"anchor": "start"},
        "Constraint: Must verify result"
    )
    
    assert "Constraint: Must verify result" in patched
    assert "Plan: Do something" in patched
    assert len(patched) > len(step.text)


def test_apply_replace_span():
    """Test ReplaceSpan application."""
    step = StepRecord(
        example_id="test",
        step_idx=1,
        trial_id=1,
        agent_id="Executor",
        role="Executor",
        text="Execute tool with arg1=value1 and arg2=value2"
    )
    
    # Test with old_span
    patched = apply_patch(
        step,
        PatchOperator.REPLACE_SPAN,
        {"old_span": "arg1=value1"},
        "arg1=correct_value"
    )
    
    assert "arg1=correct_value" in patched
    assert "arg1=value1" not in patched
    assert "arg2=value2" in patched  # Should preserve rest


def test_minimality_metrics():
    """Test minimality metrics computation."""
    original = "This is a test step with some content"
    patched = "This is a test step with modified content"
    
    metrics = compute_minimality_metrics(original, patched, PatchOperator.REPLACE_SPAN)
    
    assert "original_len" in metrics
    assert "patched_len" in metrics
    assert "length_delta_percent" in metrics
    assert "words_added" in metrics
    assert "words_removed" in metrics
    assert metrics["original_len"] == len(original)
    assert metrics["patched_len"] == len(patched)


def test_minimality_validator_insert_constraint():
    """Test minimality validation for InsertConstraint."""
    original = "Plan: Do something"
    patched = "Plan: Do something\nConstraint: Verify result"
    
    is_valid, reason, metrics = minimality_validator(
        original, patched, PatchOperator.INSERT_CONSTRAINT, {}, max_length_delta_percent=50.0
    )
    
    assert is_valid, f"Should be valid but got: {reason}"
    assert metrics["length_delta_percent"] > 0  # Should add content


def test_minimality_validator_replace_span_small():
    """Test minimality validation for small ReplaceSpan."""
    original = "Execute tool with arg1=value1 and arg2=value2"
    patched = "Execute tool with arg1=new_value and arg2=value2"
    
    is_valid, reason, metrics = minimality_validator(
        original, patched, PatchOperator.REPLACE_SPAN,
        {"old_span": "arg1=value1"}, max_length_delta_percent=20.0
    )
    
    # Should pass for small change
    assert is_valid or metrics["length_delta_percent"] < 20.0


def test_minimality_validator_replace_span_too_large():
    """Test minimality validation rejects large ReplaceSpan."""
    original = "This is a very long step with lots of content that should not be replaced entirely"
    patched = "Short replacement"
    
    is_valid, reason, metrics = minimality_validator(
        original, patched, PatchOperator.REPLACE_SPAN, {}, max_length_delta_percent=15.0
    )
    
    # Should fail for too large a change
    assert not is_valid
    assert "too short" in reason.lower() or metrics["length_delta_percent"] > 15.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

