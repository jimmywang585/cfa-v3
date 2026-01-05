"""I/O utilities for ACD pipeline."""

import json
from pathlib import Path
from typing import Any


class JsonlWriter:
    """Append-mode JSONL writer that flushes after each write."""
    
    def __init__(self, path: Path):
        """
        Initialize JSONL writer.
        
        Args:
            path: Path to JSONL file
        """
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Open in append mode
        self.file = open(self.path, "a", encoding="utf-8")
    
    def write(self, obj: Any):
        """
        Write object as JSON line.
        
        Args:
            obj: Object to serialize (must be JSON-serializable or have model_dump_json())
        """
        if hasattr(obj, "model_dump_json"):
            # Pydantic model
            line = obj.model_dump_json()
        elif hasattr(obj, "model_dump"):
            # Pydantic model without model_dump_json
            line = json.dumps(obj.model_dump(), ensure_ascii=False)
        else:
            # Regular dict or object
            line = json.dumps(obj, ensure_ascii=False)
        
        self.file.write(line + "\n")
        self.file.flush()
    
    def close(self):
        """Close the file."""
        if self.file:
            self.file.close()
            self.file = None
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

