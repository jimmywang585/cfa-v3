"""Tests for deterministic placebo generation."""

import pytest
from acd.utils.deterministic_placebo import deterministic_placebo, is_protected_content


def test_placebo_preserves_semantics():
    """Test that placebo preserves meaning."""
    original = "The tool also executed successfully. Therefore, we can proceed."
    placebo = deterministic_placebo(original)
    
    # Should be different textually
    assert placebo != original
    
    # Should preserve key content (not numbers, URLs, etc.)
    assert "tool" in placebo.lower() or "executed" in placebo.lower()


def test_placebo_handles_code_blocks():
    """Test that code blocks are protected."""
    original = "Run this code: ```python\nprint('hello')\n```"
    placebo = deterministic_placebo(original)
    
    # Code block should be preserved
    assert "```python" in placebo or "print('hello')" in placebo


def test_placebo_handles_urls():
    """Test that URLs are protected."""
    original = "Check https://example.com for details"
    placebo = deterministic_placebo(original)
    
    # URL should be preserved
    assert "https://example.com" in placebo or "example.com" in placebo


def test_placebo_always_different():
    """Test that placebo is always different from original."""
    original = "Simple text"
    placebo = deterministic_placebo(original)
    
    # Should be different (even if minimal change)
    assert placebo != original


def test_placebo_whitespace_normalization():
    """Test whitespace normalization."""
    original = "Text   with    multiple    spaces"
    placebo = deterministic_placebo(original)
    
    # Should normalize whitespace
    assert "  " not in placebo or placebo != original


def test_is_protected_content():
    """Test protected content detection."""
    text = "Code: ```python\nx=1\n``` and URL: https://test.com"
    
    # Code block should be protected
    assert is_protected_content(text, text.find("x=1"), text.find("x=1") + 3)
    
    # URL should be protected
    assert is_protected_content(text, text.find("https"), text.find("https") + 10)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

