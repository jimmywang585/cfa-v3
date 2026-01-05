"""Trace canonicalization to StepRecord format."""

import hashlib
import json
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

from .schemas import StepRecord
from .utils.checkpoint import CheckpointCache

logger = logging.getLogger(__name__)


def infer_role(agent_id: str, text: str, tool_name: Optional[str] = None) -> str:
    """
    Infer role from agent_id, text, and tool_name.
    
    Rules:
    - If agent_id contains "Planner" => Planner
    - If agent_id contains "Critic" => Critic
    - If tool_name is set or text indicates tool call => Tool
    - Else Executor/Other
    """
    agent_lower = agent_id.lower()
    text_lower = text.lower()
    
    if "planner" in agent_lower or "plan" in agent_lower:
        return "Planner"
    if "critic" in agent_lower or "review" in agent_lower:
        return "Critic"
    if tool_name or "tool" in text_lower or "function" in text_lower or "api" in text_lower:
        return "Tool"
    if "executor" in agent_lower or "execute" in agent_lower:
        return "Executor"
    
    return "Other"


def compute_hash(data: Any) -> Optional[str]:
    """Compute SHA256 hash of JSON-serialized data."""
    if data is None:
        return None
    try:
        json_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(json_str.encode()).hexdigest()
    except (TypeError, ValueError):
        return None


def generate_call_id(tool_name: Optional[str], inputs: Any) -> Optional[str]:
    """Generate stable call_id from tool_name and inputs."""
    if not tool_name:
        return None
    try:
        key_data = {"tool": tool_name, "inputs": inputs}
        return compute_hash(key_data)
    except Exception:
        return None


def canonicalize_trace(
    example_id: str,
    trial_id: int,
    history: List[Dict[str, Any]],
    is_handcrafted: bool = False
) -> List[StepRecord]:
    """
    Canonicalize raw trace to StepRecord list with 1-based indexing.
    
    Args:
        example_id: Example identifier
        trial_id: Trial identifier
        history: Raw history from Who&When dataset
        is_handcrafted: Whether this is from Hand-Crafted config
    
    Returns:
        List of StepRecord with 1-based step_idx
    """
    steps = []
    
    for idx, item in enumerate(history):
        # Extract agent_id (0-indexed raw_idx)
        if is_handcrafted:
            agent_id = item.get("role", "unknown")
            # Strip parenthetical suffixes
            if " (" in agent_id:
                agent_id = agent_id.split(" (")[0].strip()
        else:
            agent_id = item.get("name", "Unknown Agent")
            if not agent_id:
                agent_id = "Unknown Agent"
        
        # Extract content
        content = item.get("content", "")
        
        # Extract tool information if available
        tool_name = item.get("tool_name") or item.get("tool")
        
        # Extract inputs/outputs if available
        inputs = item.get("inputs") or item.get("input")
        outputs = item.get("outputs") or item.get("output")
        
        # Compute hashes
        inputs_hash = compute_hash(inputs)
        outputs_hash = compute_hash(outputs)
        
        # Generate call_id
        call_id = generate_call_id(tool_name, inputs)
        
        # Infer role
        role = infer_role(agent_id, content, tool_name)
        
        # Create StepRecord with 1-based step_idx
        step = StepRecord(
            example_id=example_id,
            step_idx=idx + 1,  # 1-based
            raw_idx=idx,  # 0-based raw index
            trial_id=trial_id,
            agent_id=agent_id,
            role=role,
            tool_name=tool_name,
            call_id=call_id,
            inputs_hash=inputs_hash,
            outputs_hash=outputs_hash,
            text=content,
            timestamp=item.get("timestamp")
        )
        steps.append(step)
    
    return steps


def write_canonical_traces(steps_list: List[StepRecord], output_path: Path):
    """Write canonical traces to JSONL file (append mode)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'a', encoding='utf-8') as f:
        for step in steps_list:
            f.write(step.model_dump_json() + '\n')
            f.flush()
    
    logger.info(f"Wrote {len(steps_list)} canonical steps to {output_path}")

