"""Standalone Who&When dataset loader."""

import logging
from typing import List, Optional, Dict, Any
from datasets import load_dataset, concatenate_datasets

logger = logging.getLogger(__name__)


def extract_agent_name(item: dict, is_handcrafted: bool = False) -> str:
    """Extract agent name from history item."""
    if is_handcrafted:
        agent = item.get("role", "unknown")
        # Strip parenthetical suffixes
        if " (" in agent:
            agent = agent.split(" (")[0].strip()
        return agent
    else:
        agent = item.get("name", "Unknown Agent")
        if not agent or agent == "":
            return "Unknown Agent"
        return agent


def normalize_history_schema(history: list) -> list:
    """Normalize history schema to ensure all items have required fields."""
    normalized = []
    for item in history:
        normalized_item = dict(item)
        if "name" not in normalized_item:
            normalized_item["name"] = "unknown"
        if "content" not in normalized_item:
            normalized_item["content"] = ""
        normalized.append(normalized_item)
    return normalized


def parse_mistake_step(mistake_step_str: str, num_steps: int) -> Optional[int]:
    """Parse mistake_step string to 1-based step number."""
    try:
        parsed = int(mistake_step_str.strip())
    except (ValueError, AttributeError):
        logger.warning(f"Could not parse mistake_step '{mistake_step_str}' as int")
        return None
    
    # Try 1-based first (Who&When uses 1-based)
    if 1 <= parsed <= num_steps:
        return parsed
    
    # Fallback: try 0-based conversion
    if parsed >= 0:
        converted = parsed + 1
        if 1 <= converted <= num_steps:
            logger.info(f"Converted 0-based mistake_step {parsed} to 1-based {converted}")
            return converted
    
    logger.warning(
        f"mistake_step {parsed} is out of range [1, {num_steps}]. "
        f"Will be preserved but not used for scoring."
    )
    return None


def load_whowhen_dataset(
    hf_name: str = "Kevin355/Who_and_When",
    split: str = "train",
    include_correct: bool = False,
    max_examples: Optional[int] = None,
    configs: Optional[List[str]] = None,
    include_gold: bool = True
) -> List[Dict[str, Any]]:
    """
    Load and normalize Who&When dataset.
    
    Args:
        hf_name: HuggingFace dataset name
        split: Dataset split
        include_correct: Whether to include correct examples
        max_examples: Maximum number of examples to load
        configs: List of config names (e.g., ["Algorithm-Generated", "Hand-Crafted"])
        include_gold: Whether to include gold labels
    
    Returns:
        List of example dicts with: example_id, query, history, gold (optional)
    """
    if configs is None:
        configs = ["Algorithm-Generated", "Hand-Crafted"]
    
    logger.info(f"Loading dataset: {hf_name}, split: {split}")
    
    all_examples = []
    skipped_reasons = {
        "is_correct": 0,
        "no_history": 0,
        "invalid_mistake_step": 0,
        "missing_id": 0
    }
    
    if len(configs) > 1:
        # Load each config separately
        datasets_list = []
        
        for config_name in configs:
            try:
                logger.info(f"Loading config: {config_name}")
                ds = load_dataset(hf_name, config_name, split=split)
                
                is_handcrafted = "Hand-Crafted" in config_name or "Hand_Crafted" in config_name
                
                def normalize_row(example):
                    history = example.get("history", [])
                    normalized_history = normalize_history_schema(history)
                    example["history"] = normalized_history
                    if "groundtruth" in example and "ground_truth" not in example:
                        example["ground_truth"] = example["groundtruth"]
                    if "is_corrected" in example and "is_correct" not in example:
                        example["is_correct"] = example["is_corrected"]
                    example["_is_handcrafted"] = is_handcrafted
                    return example
                
                ds = ds.map(normalize_row)
                datasets_list.append(ds)
                logger.info(f"Loaded {len(ds)} examples from {config_name}")
            except Exception as e:
                logger.warning(f"Failed to load config {config_name}: {e}")
                continue
        
        if not datasets_list:
            raise ValueError(f"Failed to load any configs from {hf_name}")
        
        merged_ds = concatenate_datasets(datasets_list)
        logger.info(f"Merged dataset has {len(merged_ds)} examples")
        
        # Process rows
        for row in merged_ds:
            is_handcrafted = row.get("_is_handcrafted", False)
            example = _canonicalize_row(row, include_correct, is_handcrafted, include_gold)
            if example is None:
                is_correct = row.get("is_correct", False) or row.get("is_corrected", False)
                if not include_correct and is_correct:
                    skipped_reasons["is_correct"] += 1
                elif not row.get("question_ID"):
                    skipped_reasons["missing_id"] += 1
                elif not row.get("history"):
                    skipped_reasons["no_history"] += 1
                else:
                    skipped_reasons["invalid_mistake_step"] += 1
            else:
                all_examples.append(example)
    else:
        # Single config
        try:
            if len(configs) == 1:
                config_name = configs[0]
                ds = load_dataset(hf_name, config_name, split=split)
                is_handcrafted = "Hand-Crafted" in config_name or "Hand_Crafted" in config_name
            else:
                ds = load_dataset(hf_name, split=split)
                is_handcrafted = False
            
            def normalize_row(example):
                history = example.get("history", [])
                normalized_history = normalize_history_schema(history)
                example["history"] = normalized_history
                if "groundtruth" in example and "ground_truth" not in example:
                    example["ground_truth"] = example["groundtruth"]
                if "is_corrected" in example and "is_correct" not in example:
                    example["is_correct"] = example["is_corrected"]
                example["_is_handcrafted"] = is_handcrafted
                return example
            
            ds = ds.map(normalize_row)
            
            for row in ds:
                is_handcrafted = row.get("_is_handcrafted", False)
                example = _canonicalize_row(row, include_correct, is_handcrafted, include_gold)
                if example is None:
                    is_correct = row.get("is_correct", False) or row.get("is_corrected", False)
                    if not include_correct and is_correct:
                        skipped_reasons["is_correct"] += 1
                    elif not row.get("question_ID"):
                        skipped_reasons["missing_id"] += 1
                    elif not row.get("history"):
                        skipped_reasons["no_history"] += 1
                    else:
                        skipped_reasons["invalid_mistake_step"] += 1
                else:
                    all_examples.append(example)
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
    
    if max_examples is not None and max_examples > 0:
        all_examples = all_examples[:max_examples]
    
    logger.info("=" * 80)
    logger.info("DATASET LOADING SUMMARY")
    logger.info(f"  Total raw examples processed: {len(all_examples) + sum(skipped_reasons.values())}")
    logger.info(f"  Valid examples loaded: {len(all_examples)}")
    logger.info(f"  Skipped (is_correct=True): {skipped_reasons['is_correct']}")
    logger.info(f"  Skipped (no history): {skipped_reasons['no_history']}")
    logger.info(f"  Skipped (invalid mistake_step): {skipped_reasons['invalid_mistake_step']}")
    logger.info(f"  Skipped (missing ID): {skipped_reasons['missing_id']}")
    logger.info("=" * 80)
    
    return all_examples


def _canonicalize_row(
    row: dict,
    include_correct: bool,
    is_handcrafted: bool,
    include_gold: bool
) -> Optional[Dict[str, Any]]:
    """Canonicalize a dataset row to example dict."""
    # Filter by is_correct if needed
    is_correct = row.get("is_correct", False) or row.get("is_corrected", False)
    if not include_correct and is_correct:
        return None
    
    example_id = row.get("question_ID", "")
    if not example_id:
        return None
    
    question = row.get("question", "")
    history_raw = row.get("history", [])
    mistake_agent = row.get("mistake_agent", "").strip() or None
    mistake_step_str = row.get("mistake_step", "")
    ground_truth = row.get("ground_truth", "") or row.get("groundtruth", "")
    
    history_normalized = normalize_history_schema(history_raw)
    
    if not history_normalized:
        return None
    
    # Parse gold step if needed
    gold = None
    if include_gold:
        # Parse raw value first
        try:
            gold_step_raw = int(mistake_step_str.strip())
        except (ValueError, AttributeError):
            gold_step_raw = None
        
        # Try to map to in-trace step (1-based)
        gold_step = parse_mistake_step(mistake_step_str, len(history_normalized))
        gold_step_in_trace = gold_step is not None
        
        if gold_step_raw is not None or gold_step is not None:
            gold = {
                "mistake_step": gold_step if gold_step_in_trace else -1,
                "mistake_agent": mistake_agent,
                "mistake_step_raw": gold_step_raw,
                "mistake_step_in_trace": gold_step_in_trace,
                "trace_len": len(history_normalized)
            }
    
    return {
        "example_id": example_id,
        "query": question,
        "history": history_normalized,
        "ground_truth": ground_truth if ground_truth else None,
        "gold": gold,
        "is_handcrafted": is_handcrafted
    }

