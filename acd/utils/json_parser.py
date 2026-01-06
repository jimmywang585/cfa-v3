"""Robust JSON parsing for LLM responses."""

import json
import re
import logging
from typing import Optional, Dict, Any, Tuple

logger = logging.getLogger(__name__)


class JSONParseResult:
    """Result of JSON parsing attempt."""
    def __init__(self, success: bool, parsed: Optional[Dict[str, Any]] = None, 
                 raw_response: str = "", error: Optional[str] = None):
        self.success = success
        self.parsed = parsed
        self.raw_response = raw_response
        self.error = error
        self.parse_strategy: Optional[str] = None
        self.extracted_span: Optional[str] = None
        self.json_valid: bool = False


def extract_balanced_json(text: str) -> Optional[str]:
    """
    Extract the first balanced JSON object from text using brace matching.
    
    Args:
        text: Text that may contain JSON
    
    Returns:
        Extracted JSON string or None
    """
    start_idx = text.find('{')
    if start_idx < 0:
        return None
    
    brace_count = 0
    in_string = False
    escape_next = False
    
    for i in range(start_idx, len(text)):
        char = text[i]
        
        if escape_next:
            escape_next = False
            continue
        
        if char == '\\':
            escape_next = True
            continue
        
        if char == '"' and not escape_next:
            in_string = not in_string
            continue
        
        if in_string:
            continue
        
        if char == '{':
            brace_count += 1
        elif char == '}':
            brace_count -= 1
            if brace_count == 0:
                return text[start_idx:i + 1]
    
    return None


def extract_json_from_code_block(text: str) -> Optional[str]:
    """Extract JSON from markdown code blocks."""
    # Try ```json ... ```
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if json_match:
        return json_match.group(1)
    
    # Try ``` ... ``` (generic code block)
    code_match = re.search(r'```\s*(\{.*?\})\s*```', text, re.DOTALL)
    if code_match:
        return code_match.group(1)
    
    return None


def parse_llm_json(
    response_text: str,
    method_name: str = "unknown",
    example_id: str = "unknown"
) -> Tuple[Optional[Dict[str, Any]], JSONParseResult]:
    """
    Robustly parse JSON from LLM response with detailed logging.
    
    Returns:
        (parsed_dict, parse_result) where parse_result includes parse_strategy and json_valid
    """
    raw_response = response_text.strip()
    parse_strategy = None
    extracted_span = None
    
    # Strategy 1: Try parsing the entire response
    try:
        parsed = json.loads(raw_response)
        if isinstance(parsed, dict):
            parse_strategy = "direct_parse"
            extracted_span = raw_response
            result = JSONParseResult(True, parsed, raw_response)
            result.parse_strategy = parse_strategy
            result.extracted_span = extracted_span
            result.json_valid = True
            return parsed, result
    except json.JSONDecodeError:
        pass
    
    # Strategy 2: Extract balanced JSON object
    balanced_json = extract_balanced_json(raw_response)
    if balanced_json:
        try:
            parsed = json.loads(balanced_json)
            if isinstance(parsed, dict):
                parse_strategy = "balanced_brace_matching"
                extracted_span = balanced_json
                result = JSONParseResult(True, parsed, raw_response)
                result.parse_strategy = parse_strategy
                result.extracted_span = extracted_span
                result.json_valid = True
                return parsed, result
        except json.JSONDecodeError:
            pass
    
    # Strategy 3: Extract from code blocks
    code_block_json = extract_json_from_code_block(raw_response)
    if code_block_json:
        try:
            parsed = json.loads(code_block_json)
            if isinstance(parsed, dict):
                parse_strategy = "code_block_extraction"
                extracted_span = code_block_json
                result = JSONParseResult(True, parsed, raw_response)
                result.parse_strategy = parse_strategy
                result.extracted_span = extracted_span
                result.json_valid = True
                return parsed, result
        except json.JSONDecodeError:
            pass
    
    # Strategy 4: Try to repair common issues
    # Remove trailing commas
    repaired = re.sub(r',\s*}', '}', raw_response)
    repaired = re.sub(r',\s*]', ']', repaired)
    
    try:
        parsed = json.loads(repaired)
        if isinstance(parsed, dict):
            parse_strategy = "trailing_comma_repair"
            extracted_span = repaired
            result = JSONParseResult(True, parsed, raw_response)
            result.parse_strategy = parse_strategy
            result.extracted_span = extracted_span
            result.json_valid = True
            return parsed, result
    except json.JSONDecodeError:
        pass
    
    # All strategies failed
    error_msg = f"Failed to parse JSON from {method_name} response"
    parse_strategy = "failed_all_strategies"
    result = JSONParseResult(False, None, raw_response, error_msg)
    result.parse_strategy = parse_strategy
    result.json_valid = False
    logger.warning(f"[{example_id}] {error_msg}")
    return None, result

