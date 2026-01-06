"""Deterministic placebo generation that preserves semantics."""

import re
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


# Safe synonym mappings for non-critical connective words
SYNONYM_MAP = {
    "also": "as well",
    "as well": "also",
    "therefore": "thus",
    "thus": "therefore",
    "however": "nevertheless",
    "nevertheless": "however",
    "furthermore": "moreover",
    "moreover": "furthermore",
    "additionally": "further",
    "further": "additionally",
}


def is_protected_content(text: str, start: int, end: int) -> bool:
    """
    Check if text span is in a protected region (code block, URL, quoted string, number).
    
    Args:
        text: Full text
        start: Start index of span
        end: End index of span
    
    Returns:
        True if span is in protected region
    """
    # Check for code blocks
    code_block_pattern = r'```[^`]*```'
    for match in re.finditer(code_block_pattern, text, re.DOTALL):
        if match.start() <= start < match.end():
            return True
    
    # Check for inline code
    inline_code_pattern = r'`[^`]+`'
    for match in re.finditer(inline_code_pattern, text):
        if match.start() <= start < match.end():
            return True
    
    # Check for URLs
    url_pattern = r'https?://[^\s]+|www\.[^\s]+'
    for match in re.finditer(url_pattern, text):
        if match.start() <= start < match.end():
            return True
    
    # Check for quoted strings
    quoted_pattern = r'["\'][^"\']*["\']'
    for match in re.finditer(quoted_pattern, text):
        if match.start() <= start < match.end():
            return True
    
    # Check for numbers (simple heuristic)
    if re.match(r'\d', text[max(0, start-1):min(len(text), end+1)]):
        return True
    
    return False


def deterministic_placebo(original_text: str) -> str:
    """
    Generate deterministic placebo by applying safe, meaning-preserving transformations.
    
    Rules:
    - Collapse repeated whitespace
    - Swap safe synonyms in non-critical words
    - DO NOT touch: numbers, proper nouns, URLs, code blocks, quoted strings
    
    Returns:
        Placebo text that is semantically equivalent but textually different
    """
    if not original_text:
        return original_text
    
    # Step 1: Normalize whitespace (collapse multiple spaces/tabs to single space)
    placebo = re.sub(r'\s+', ' ', original_text)
    placebo = placebo.strip()
    
    # Step 2: Apply safe synonym swaps (only for standalone words, not in protected regions)
    # Build word list with positions
    words_with_pos = []
    current_pos = 0
    for word in placebo.split():
        word_start = placebo.find(word, current_pos)
        if word_start >= 0:
            words_with_pos.append((word, word_start))
            current_pos = word_start + len(word)
        else:
            words_with_pos.append((word, -1))
    
    result_words = []
    for word, word_start in words_with_pos:
        # Check if word (with boundaries) is a synonym candidate
        word_lower = word.lower().rstrip('.,!?;:')
        original_word = word
        
        # Map position back to original text (approximate - after whitespace normalization)
        # For protected content check, use original_text and approximate position
        original_pos = word_start if word_start >= 0 else -1
        
        if word_lower in SYNONYM_MAP:
            # Check if word is in protected region in original text
            # Use a simple heuristic: check if word appears in protected regions
            is_protected = False
            if original_pos >= 0:
                # Check a window around the word position in original
                # Since we normalized whitespace, positions may not align exactly
                # So we check if the word itself appears in a protected region
                for match in re.finditer(re.escape(word), original_text, re.IGNORECASE):
                    if is_protected_content(original_text, match.start(), match.end()):
                        is_protected = True
                        break
            
            if not is_protected:
                # Verify word boundaries in placebo
                if word_start >= 0:
                    if (word_start == 0 or not placebo[word_start - 1].isalnum()) and \
                       (word_start + len(word) >= len(placebo) or not placebo[word_start + len(word)].isalnum()):
                        # Safe to swap
                        replacement = SYNONYM_MAP[word_lower]
                        # Preserve capitalization
                        if word[0].isupper():
                            replacement = replacement.capitalize()
                        # Preserve punctuation
                        if word.endswith(('.', ',', '!', '?', ';', ':')):
                            replacement = replacement + word[-1]
                        result_words.append(replacement)
                        continue
        
        result_words.append(original_word)
    
    placebo = ' '.join(result_words)
    
    # Step 3: Ensure it's different from original (if identical, make minimal change)
    if placebo == original_text:
        # Add and remove a space (trivial change)
        placebo = original_text + ' '
        placebo = placebo.rstrip()
    
    # If still identical, try capitalizing first letter differently
    if placebo == original_text and original_text:
        if original_text[0].islower():
            placebo = original_text[0].upper() + original_text[1:]
        elif original_text[0].isupper():
            placebo = original_text[0].lower() + original_text[1:]
        else:
            # Last resort: add/remove trailing punctuation
            if original_text.endswith('.'):
                placebo = original_text.rstrip('.')
            else:
                placebo = original_text + '.'
    
    return placebo

