"""Tests for traceback detection logic."""

import pytest
from acd.utils.traceback_detector import check_rewrite_introduces_errors, detect_traceback_patterns


def test_exitcode_in_original_not_rejected():
    """Test that exitcode in original doesn't cause rejection if also in rewrite."""
    original = "Tool output: exitcode: 0, success"
    rewritten = "Tool output: exitcode: 0, success (verified)"
    
    has_errors, pattern = check_rewrite_introduces_errors(original, rewritten)
    assert not has_errors, "Should not reject if exitcode was already in original"


def test_traceback_introduced_rejected():
    """Test that introducing traceback causes rejection."""
    original = "Execute tool with args"
    rewritten = """Execute tool with args
Traceback (most recent call last):
  File "test.py", line 1, in <module>
    raise ValueError("error")
ValueError: error"""
    
    has_errors, pattern = check_rewrite_introduces_errors(original, rewritten)
    assert has_errors, "Should reject when traceback is introduced"
    assert "traceback" in pattern.lower() or "python" in pattern.lower()


def test_existing_errors_preserved():
    """Test that existing errors in original don't cause rejection."""
    original = """Some text
ERROR: Something went wrong
More text"""
    rewritten = """Some text
ERROR: Something went wrong
More text (updated)"""
    
    has_errors, pattern = check_rewrite_introduces_errors(original, rewritten)
    assert not has_errors, "Should not reject if errors were already present"


def test_detect_traceback_patterns():
    """Test traceback pattern detection."""
    text1 = "Traceback (most recent call last)"
    patterns1 = detect_traceback_patterns(text1)
    assert "python_traceback" in patterns1
    
    text2 = "exitcode: 0"
    patterns2 = detect_traceback_patterns(text2)
    # exitcode alone shouldn't trigger (it's not in our critical patterns)
    assert len(patterns2) == 0 or "python_traceback" not in patterns2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

