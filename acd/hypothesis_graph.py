"""Hypothesis graph: nodes + propagation edges."""

import json
import logging
from typing import List, Dict, Any
from pathlib import Path

from .schemas import (
    StepRecord, HypothesisNode, PropagationEdge, ErrorType, ModuleType,
    ERROR_TYPE_TO_MODULE, SuspectScore
)
from .utils.prompt_loader import load_prompt, render_template

logger = logging.getLogger(__name__)


def render_trace_for_prompt(steps: List[StepRecord]) -> str:
    """Render trace for prompt."""
    lines = []
    for step in steps:
        lines.append(
            f"Step{step.step_idx} :: Agent={step.agent_id} :: Role={step.role} :: "
            f"Text={step.text[:300]}"
        )
    return "\n".join(lines)


def render_top_steps_for_prompt(top_steps: List[StepRecord], suspects: List[SuspectScore]) -> str:
    """Render top suspect steps for prompt."""
    lines = []
    suspect_dict = {s.step_idx: s for s in suspects}
    for step in top_steps:
        suspect = suspect_dict.get(step.step_idx)
        score = suspect.score if suspect else 0.0
        lines.append(
            f"Step{step.step_idx} :: Agent={step.agent_id} :: Score={score:.3f} :: "
            f"Text={step.text[:200]}"
        )
    return "\n".join(lines)


def render_taxonomy() -> str:
    """Render taxonomy mapping for prompt."""
    lines = []
    for error_type, module in ERROR_TYPE_TO_MODULE.items():
        lines.append(f"  {error_type.value} -> {module.value}")
    return "\n".join(lines)


def propose_hypotheses(
    trace_steps: List[StepRecord],
    top_steps: List[StepRecord],
    suspects: List[SuspectScore],
    task: str,
    config,
    llm_client
) -> List[HypothesisNode]:
    """
    Propose typed hypotheses for top suspect steps.
    
    Returns:
        List of HypothesisNode (up to top_k_hypotheses per step)
    """
    if not top_steps:
        return []
    
    prompt_data = load_prompt("propose_hypothesis.yaml")
    system_prompt = prompt_data["system"]
    
    trace_text = render_trace_for_prompt(trace_steps)
    top_steps_text = render_top_steps_for_prompt(top_steps, suspects)
    taxonomy_text = render_taxonomy()
    
    user_prompt = render_template(
        prompt_data["user"],
        task=task,
        trace=trace_text,
        top_steps=top_steps_text,
        taxonomy=taxonomy_text
    )
    
    try:
        response = llm_client.generate_json(
            user_prompt,
            system_prompt=system_prompt,
            method_name="propose_hypothesis",
            example_id=top_steps[0].example_id if top_steps else "unknown"
        )
        
        hypotheses = []
        for hyp_data in response.get("hypotheses", []):
            try:
                step_idx = hyp_data.get("step_idx")
                agent_id = hyp_data.get("agent_id", "unknown")
                error_type_str = hyp_data.get("error_type", "")
                module_str = hyp_data.get("module", "")
                prior = float(hyp_data.get("prior", 0.5))
                rationale = hyp_data.get("rationale", "")
                
                # Map error_type string to enum
                try:
                    error_type = ErrorType(error_type_str)
                except ValueError:
                    logger.warning(f"Unknown error_type: {error_type_str}, skipping")
                    continue
                
                # Map module string to enum
                try:
                    module = ModuleType(module_str)
                except ValueError:
                    # Fallback to taxonomy mapping
                    module = ERROR_TYPE_TO_MODULE.get(error_type, ModuleType.SYSTEM)
                
                # Find step to get example_id, trial_id, and role
                step = next((s for s in top_steps if s.step_idx == step_idx), None)
                if not step:
                    continue
                
                hypothesis = HypothesisNode(
                    example_id=step.example_id,
                    trial_id=step.trial_id,
                    step_idx=step_idx,
                    agent_id=agent_id,
                    role=step.role,  # Include role from step
                    error_type=error_type,
                    module=module,
                    prior=prior,
                    posterior=prior,  # Initialize posterior = prior
                    rationale=rationale
                )
                hypotheses.append(hypothesis)
            
            except Exception as e:
                logger.warning(f"Failed to parse hypothesis: {e}")
                continue
        
        return hypotheses
    
    except Exception as e:
        logger.warning(f"Hypothesis proposal failed: {e}")
        return []


def propagation_edges(
    trace_steps: List[StepRecord],
    hypotheses: List[HypothesisNode],
    task: str,
    llm_client
) -> List[PropagationEdge]:
    """
    Infer causal propagation edges between hypotheses.
    
    Returns:
        List of PropagationEdge (only src_step < dst_step)
    """
    if len(hypotheses) < 2:
        return []
    
    prompt_data = load_prompt("propagation_edges.yaml")
    system_prompt = prompt_data["system"]
    
    trace_text = render_trace_for_prompt(trace_steps)
    
    # Render hypotheses
    hyp_lines = []
    for hyp in hypotheses:
        hyp_lines.append(
            f"Step{hyp.step_idx} :: {hyp.error_type.value} -> {hyp.module.value} :: "
            f"{hyp.rationale[:100]}"
        )
    hypotheses_text = "\n".join(hyp_lines)
    
    user_prompt = render_template(
        prompt_data["user"],
        task=task,
        trace=trace_text,
        hypotheses=hypotheses_text
    )
    
    try:
        response = llm_client.generate_json(
            user_prompt,
            system_prompt=system_prompt,
            method_name="propagation_edges",
            example_id=hypotheses[0].example_id if hypotheses else "unknown"
        )
        
        edges = []
        for edge_data in response.get("edges", []):
            try:
                src_step = edge_data.get("src_step")
                dst_step = edge_data.get("dst_step")
                
                # Only add edges where src_step < dst_step
                if src_step >= dst_step:
                    continue
                
                # Find hypothesis to get example_id and trial_id
                hyp = next((h for h in hypotheses if h.step_idx == src_step), None)
                if not hyp:
                    continue
                
                edge = PropagationEdge(
                    example_id=hyp.example_id,
                    trial_id=hyp.trial_id,
                    src_step=src_step,
                    src_type=edge_data.get("src_type", ""),
                    dst_step=dst_step,
                    dst_type=edge_data.get("dst_type", ""),
                    rationale=edge_data.get("rationale", "")
                )
                edges.append(edge)
            
            except Exception as e:
                logger.warning(f"Failed to parse edge: {e}")
                continue
        
        return edges
    
    except Exception as e:
        logger.warning(f"Propagation edge inference failed: {e}")
        return []


def write_hypotheses(
    hypotheses: List[HypothesisNode],
    edges: List[PropagationEdge],
    output_path: Path
):
    """Write hypotheses (nodes + edges) to JSONL file (append mode)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'a', encoding='utf-8') as f:
        # Write nodes
        for hyp in hypotheses:
            f.write(json.dumps({"type": "node", **hyp.model_dump()}) + '\n')
            f.flush()
        
        # Write edges
        for edge in edges:
            f.write(json.dumps({"type": "edge", **edge.model_dump()}) + '\n')
            f.flush()
    
    logger.info(f"Wrote {len(hypotheses)} hypotheses and {len(edges)} edges to {output_path}")

