"""Pydantic schemas for ACD v3."""

from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from enum import Enum


class StepRecord(BaseModel):
    """Canonical step record with 1-based indexing."""
    example_id: str
    step_idx: int = Field(description="1-based canonical step index")
    raw_idx: Optional[int] = Field(default=None, description="Mapping back to raw if possible")
    trial_id: int
    agent_id: str
    role: str = Field(description="Planner|Executor|Critic|Tool|Other")
    tool_name: Optional[str] = None
    call_id: Optional[str] = None
    inputs_hash: Optional[str] = None
    outputs_hash: Optional[str] = None
    text: str
    timestamp: Optional[str] = None


class TrialRecord(BaseModel):
    """Trial segmentation record."""
    example_id: str
    trial_id: int
    start_step: int = Field(description="1-based start step")
    end_step: int = Field(description="1-based end step (inclusive)")
    boundary_reason: str = Field(description="replan|reset|template|none")


class SuspectScore(BaseModel):
    """Evidence-based suspect score."""
    example_id: str
    trial_id: int
    step_idx: int = Field(description="1-based step index")
    score: float = Field(description="Normalized probability-like score [0,1]")
    evidence: Dict[str, Any] = Field(description="Evaluator breakdown")


class ErrorType(str, Enum):
    """Error type taxonomy."""
    MISSING_CONSTRAINT = "missing_constraint"
    WRONG_ASSUMPTION = "wrong_assumption"
    HALLUCINATED_FACT = "hallucinated_fact"
    PREMATURE_TERMINATION = "premature_termination"
    TOOL_ARG_ERROR = "tool_arg_error"
    TOOL_SELECTION_ERROR = "tool_selection_error"
    PLAN_INFEASIBLE = "plan_infeasible"
    MISSING_VERIFICATION = "missing_verification"
    ROLE_MISALIGNMENT = "role_misalignment"
    SYSTEM_FAILURE = "system_failure"


class ModuleType(str, Enum):
    """Module types for error attribution."""
    PLANNING = "planning"
    MEMORY = "memory"
    REFLECTION = "reflection"
    ACTION = "action"
    VERIFICATION = "verification"
    SYSTEM = "system"


# Error type to module mapping
ERROR_TYPE_TO_MODULE: Dict[ErrorType, ModuleType] = {
    ErrorType.MISSING_CONSTRAINT: ModuleType.PLANNING,
    ErrorType.WRONG_ASSUMPTION: ModuleType.PLANNING,  # Can also be memory
    ErrorType.HALLUCINATED_FACT: ModuleType.PLANNING,  # Can also be action
    ErrorType.PREMATURE_TERMINATION: ModuleType.PLANNING,  # Can also be reflection
    ErrorType.TOOL_ARG_ERROR: ModuleType.ACTION,
    ErrorType.TOOL_SELECTION_ERROR: ModuleType.ACTION,
    ErrorType.PLAN_INFEASIBLE: ModuleType.PLANNING,
    ErrorType.MISSING_VERIFICATION: ModuleType.VERIFICATION,
    ErrorType.ROLE_MISALIGNMENT: ModuleType.SYSTEM,
    ErrorType.SYSTEM_FAILURE: ModuleType.SYSTEM,
}


class HypothesisNode(BaseModel):
    """Typed hypothesis node."""
    example_id: str
    trial_id: int
    step_idx: int = Field(description="1-based step index")
    agent_id: str
    role: str = Field(description="Role of the step (Planner|Executor|Critic|Tool|Other)")
    error_type: ErrorType
    module: ModuleType
    prior: float = Field(description="Initial probability [0,1]")
    posterior: float = Field(description="Updated probability [0,1]")
    rationale: str


class PropagationEdge(BaseModel):
    """Causal propagation edge between hypotheses."""
    example_id: str
    trial_id: int
    src_step: int = Field(description="1-based source step")
    src_type: str = Field(description="Source error type")
    dst_step: int = Field(description="1-based destination step")
    dst_type: str = Field(description="Destination error type")
    rationale: str


class PatchOperator(str, Enum):
    """Closed-set patch operators."""
    REPLACE_SPAN = "ReplaceSpan"
    EDIT_TOOL_ARGS = "EditToolArgs"
    INSERT_CONSTRAINT = "InsertConstraint"
    ADD_VERIFICATION_CHECKLIST = "AddVerificationChecklist"
    ASK_MISSING_QUESTION = "AskMissingQuestion"


class PatchSpec(BaseModel):
    """Minimal typed patch specification."""
    patch_id: str
    example_id: str
    trial_id: int
    step_idx: int = Field(description="1-based step index")
    operator: PatchOperator
    target: Dict[str, Any] = Field(description="Operator-specific target")
    new_content: str = Field(description="Patched step text or structured patch payload")
    diff_summary: str
    is_placebo: bool = False


class ReplayResult(BaseModel):
    """Result from a single replay execution."""
    patch_id: str
    example_id: str
    trial_id: int
    seed: int
    outcome: Dict[str, Any] = Field(description="Raw environment result, final answer, etc.")
    judge_score: float = Field(description="Judge score [0,1]")
    success: bool
    error: Optional[str] = None


class VerificationVerdict(str, Enum):
    """Verification verdict."""
    VALIDATED = "Validated"
    PARTIALLY_VALIDATED = "PartiallyValidated"
    REFUTED = "Refuted"
    INCONCLUSIVE = "Inconclusive"


# Error codes for inconclusive reasons
class InconclusiveReason(str, Enum):
    """Standard error codes for inconclusive verdicts."""
    NO_TRIALS = "NO_TRIALS"
    NO_SUSPECTS = "NO_SUSPECTS"
    NO_HYPOTHESES = "NO_HYPOTHESES"
    PATCH_INVALID = "PATCH_INVALID"
    PLACEBO_INVALID = "PLACEBO_INVALID"
    NO_CHECKPOINT = "NO_CHECKPOINT"
    NO_CHECKPOINT_FALLBACK_TRIAL = "NO_CHECKPOINT_FALLBACK_TRIAL"
    REPLAY_NOT_CALLED = "REPLAY_NOT_CALLED"
    REPLAY_ERROR = "REPLAY_ERROR"
    JUDGE_ERROR = "JUDGE_ERROR"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    SKIPPED_NO_EFFECT = "SKIPPED_NO_EFFECT"
    INTRODUCES_ERRORS = "INTRODUCES_ERRORS"
    UNKNOWN = "UNKNOWN"


class VerificationResult(BaseModel):
    """Verification result with signals."""
    example_id: str
    trial_id: int
    tested_patch_id: str
    placebo_patch_id: str
    baseline_patch_id: str
    delta: float = Field(description="mean(score_patched - score_baseline)")
    delta_placebo: float = Field(description="mean(score_placebo - score_baseline)")
    specificity: float = Field(description="delta - delta_placebo")
    stability: float = Field(description="stddev(score_patched - score_baseline)")
    verdict: VerificationVerdict
    notes: str
    error_code: Optional[str] = Field(default=None, description="Error code if inconclusive")
    error_detail: Optional[str] = Field(default=None, description="Detailed error message")

