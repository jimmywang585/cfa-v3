"""YAML prompt loader with template rendering."""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def load_prompt(prompt_file: str, base_dir: Optional[Path] = None) -> Dict[str, str]:
    """
    Load YAML prompt file and return system/user prompts.
    
    Args:
        prompt_file: Name of prompt file (e.g., "evidence_eval.yaml")
        base_dir: Base directory for prompts (default: acd/prompts/)
    
    Returns:
        Dict with "system" and "user" keys
    """
    if base_dir is None:
        base_dir = Path(__file__).parent.parent / "prompts"
    
    prompt_path = base_dir / prompt_file
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    
    with open(prompt_path, 'r', encoding='utf-8') as f:
        # Handle multiple documents (take first one)
        documents = list(yaml.safe_load_all(f))
        if documents:
            data = documents[0]
        else:
            # Fallback: try single document
            f.seek(0)
            data = yaml.safe_load(f) or {}
    
    return {
        "system": data.get("system", "").strip(),
        "user": data.get("user", "").strip()
    }


def render_template(template: str, **kwargs) -> str:
    """
    Render template with {{variable}} syntax.
    
    Args:
        template: Template string with {{variable}} placeholders
        **kwargs: Variables to substitute
    
    Returns:
        Rendered string
    """
    result = template
    for key, value in kwargs.items():
        placeholder = f"{{{{{key}}}}}"
        # Convert value to string, handle None
        str_value = str(value) if value is not None else ""
        result = result.replace(placeholder, str_value)
    return result

