"""Structured debug logging for ACD pipeline."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


class DebugTraceLogger:
    """Logger for structured debug events in JSONL format."""
    
    def __init__(self, output_path: Path, run_id: str):
        self.output_path = output_path
        self.run_id = run_id
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = None
        self._open_file()
    
    def _open_file(self):
        """Open the output file in append mode."""
        if self._file is None:
            self._file = open(self.output_path, 'a', encoding='utf-8')
    
    def log_event(
        self,
        stage: str,
        example_id: str,
        status: str,
        trial_id: Optional[int] = None,
        experiment_id: Optional[int] = None,
        step_id: Optional[int] = None,
        hypothesis_type: Optional[str] = None,
        operator: Optional[str] = None,
        error_code: Optional[str] = None,
        error_detail: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Log a structured debug event.
        
        Args:
            stage: One of: canonicalize, segment_trials, evidence, hypothesis_graph,
                   select_hypothesis, llm_patch_raw, llm_patch_parsed, minimality_check,
                   patch_apply, replay_start, replay_result, verification_result
            example_id: Example identifier
            status: success, failed, skipped, etc.
            trial_id: Trial identifier
            experiment_id: Experiment number
            step_id: Step index
            hypothesis_type: Error type
            operator: Patch operator
            error_code: Error code if failed
            error_detail: Detailed error message
            metrics: Additional metrics dict
            **kwargs: Additional fields
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "run_id": self.run_id,
            "stage": stage,
            "example_id": example_id,
            "status": status,
        }
        
        if trial_id is not None:
            event["trial_id"] = trial_id
        if experiment_id is not None:
            event["experiment_id"] = experiment_id
        if step_id is not None:
            event["step_id"] = step_id
        if hypothesis_type:
            event["hypothesis_type"] = hypothesis_type
        if operator:
            event["operator"] = operator
        if error_code:
            event["error_code"] = error_code
        if error_detail:
            event["error_detail"] = error_detail
        if metrics:
            event["metrics"] = metrics
        
        # Add any additional fields
        event.update(kwargs)
        
        # Write to file
        if self._file:
            self._file.write(json.dumps(event, ensure_ascii=False) + '\n')
            self._file.flush()
    
    def close(self):
        """Close the log file."""
        if self._file:
            self._file.close()
            self._file = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

