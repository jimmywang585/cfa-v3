"""Smart traceback detection that only flags NEW errors introduced by rewrites."""

import re
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


def detect_traceback_patterns(text: str) -> list[str]:
    """
    Detect traceback/error patterns in text.
    
    Returns:
        List of matched pattern names
    """
    patterns = {
        "python_traceback": r"Traceback\s*\(most recent call last\)",
        "python_exception": r"(?:^|\n)\s*(?:Traceback|File\s+[\"'].*?[\"'],\s+line\s+\d+.*?)(?:\n\s+.*?)*\n\s*(\w+Error|Exception|Warning):",
        "error_line": r"(?:^|\n)\s*ERROR:\s*.*",
        "file_path_error": r'File\s+["\']/.*?["\']',
        "tmp_code_error": r"(?:tmp_code_|groupchat/tmp_code|/tmp/|/home/.*?/tmp/)",
        "raise_statement": r"(?:^|\n)\s*raise\s+\w+",
        "exception_types": r"(?:TypeError|ValueError|AttributeError|KeyError|IndexError|RuntimeError):",
    }
    
    detected = []
    text_lower = text.lower()
    
    for pattern_name, pattern in patterns.items():
        if re.search(pattern, text, re.MULTILINE | re.IGNORECASE):
            detected.append(pattern_name)
    
    return detected


def check_rewrite_introduces_errors(
    original_text: str,
    rewritten_text: str
) -> Tuple[bool, Optional[str]]:
    """
    Check if rewritten text introduces NEW error patterns not present in original.
    
    Args:
        original_text: Original step text
        rewritten_text: Rewritten step text
    
    Returns:
        (has_new_errors, matched_pattern) - has_new_errors is True only if
        rewritten_text introduces error patterns that were NOT in original_text
    """
    original_errors = set(detect_traceback_patterns(original_text))
    rewritten_errors = set(detect_traceback_patterns(rewritten_text))
    
    # Only reject if rewritten introduces NEW error patterns
    new_errors = rewritten_errors - original_errors
    
    if new_errors:
        # Check for critical patterns that should always reject
        critical_patterns = {"python_traceback", "python_exception"}
        if any(p in new_errors for p in critical_patterns):
            return True, f"Introduced critical error pattern: {', '.join(new_errors)}"
        
        # For other patterns, be more lenient - only reject if multiple new errors
        if len(new_errors) > 2:
            return True, f"Introduced multiple new error patterns: {', '.join(new_errors)}"
    
    # Allow if rewritten has same or fewer errors than original
    return False, None

