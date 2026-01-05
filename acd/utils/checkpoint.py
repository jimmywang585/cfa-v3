"""Simple checkpoint cache for replay."""

from typing import Dict, Any, Optional
import json
import logging

logger = logging.getLogger(__name__)


class CheckpointCache:
    """In-memory cache for agent states at each step."""
    
    def __init__(self):
        self._cache: Dict[str, Dict[str, Any]] = {}
    
    def _make_key(self, example_id: str, step_idx: int, seed: int) -> str:
        """Create cache key."""
        return f"{example_id}:{step_idx}:{seed}"
    
    def get(self, example_id: str, step_idx: int, seed: int) -> Optional[Dict[str, Any]]:
        """Get cached state if available."""
        key = self._make_key(example_id, step_idx, seed)
        return self._cache.get(key)
    
    def set(self, example_id: str, step_idx: int, seed: int, state: Dict[str, Any]):
        """Cache state."""
        key = self._make_key(example_id, step_idx, seed)
        self._cache[key] = state
    
    def has_checkpoint(self, example_id: str, step_idx: int, seed: int) -> bool:
        """Check if checkpoint exists."""
        return self.get(example_id, step_idx, seed) is not None
    
    def clear(self):
        """Clear all cached states."""
        self._cache.clear()

