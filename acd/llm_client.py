"""Generic LLM client interface for ACD."""

import json
import logging
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class LLMClientInterface(ABC):
    """Abstract interface for LLM clients."""
    
    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        method_name: str = "unknown",
        example_id: str = "unknown"
    ) -> str:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    def generate_json(
        self,
        prompt: str,
        schema_hint: Optional[str] = None,
        system_prompt: Optional[str] = None,
        method_name: str = "unknown",
        example_id: str = "unknown",
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """Generate JSON response."""
        pass


class SimpleLLMClient(LLMClientInterface):
    """
    Simple LLM client that wraps transformers models.
    Compatible with HuggingFace transformers.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 2048,
        seed: int = 42
    ):
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        
        # Token tracking
        self._call_count = 0
        self._prompt_chars_total = 0
        self._response_chars_total = 0
        
        # Initialize model
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            import random
            import numpy as np
            
            self.torch = torch  # Store for use in generate_text
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True
            )
            self.device = next(self.model.parameters()).device
            
            # Set seeds
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            
            logger.info(f"Initialized LLM client with model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to initialize LLM client: {e}")
            raise
    
    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        method_name: str = "unknown",
        example_id: str = "unknown"
    ) -> str:
        """Generate text from prompt."""
        max_tokens = max_new_tokens or self.max_new_tokens
        temp = temperature if temperature is not None else self.temperature
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        try:
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        except Exception:
            if system_prompt:
                formatted_prompt = f"System: {system_prompt}\n\nUser: {prompt}\n\nAssistant:"
            else:
                formatted_prompt = f"User: {prompt}\n\nAssistant:"
        
        inputs = self.tokenizer(formatted_prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Track prompt characters
        self._call_count += 1
        self._prompt_chars_total += len(formatted_prompt)
        
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temp,
                top_p=self.top_p,
                do_sample=temp > 0.0
            )
        
        response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        response_text = response.strip()
        
        # Track response characters
        self._response_chars_total += len(response_text)
        
        return response_text
    
    def generate_json(
        self,
        prompt: str,
        schema_hint: Optional[str] = None,
        system_prompt: Optional[str] = None,
        method_name: str = "unknown",
        example_id: str = "unknown",
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None
    ) -> Dict[str, Any]:
        """Generate JSON response using robust parsing."""
        json_prompt = prompt
        if schema_hint:
            json_prompt += f"\n\n{schema_hint}"
        json_prompt += "\n\nOutput ONLY valid JSON, no markdown, no code blocks, no explanations."
        
        json_system = system_prompt or "You are an expert at analyzing multi-agent conversation failures. Output valid JSON only."
        json_system += " Return ONLY valid JSON. Do not include markdown code blocks or explanations."
        
        response_text = self.generate_text(
            json_prompt,
            system_prompt=json_system,
            max_new_tokens=max_new_tokens or 2048,
            temperature=temperature
        )
        
        # Parse JSON - try multiple strategies
        parsed = None
        
        # Strategy 1: Try parsing the entire response
        try:
            parsed = json.loads(response_text)
        except json.JSONDecodeError:
            pass
        
        # Strategy 2: Try to find JSON object with balanced braces
        if parsed is None:
            start_idx = response_text.find('{')
            if start_idx >= 0:
                brace_count = 0
                end_idx = start_idx
                for i in range(start_idx, len(response_text)):
                    if response_text[i] == '{':
                        brace_count += 1
                    elif response_text[i] == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            end_idx = i + 1
                            break
                
                if end_idx > start_idx:
                    try:
                        parsed = json.loads(response_text[start_idx:end_idx])
                    except json.JSONDecodeError:
                        pass
        
        # Strategy 3: Try to extract from code blocks
        if parsed is None:
            import re
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
            if json_match:
                try:
                    parsed = json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
        
        if parsed is None:
            logger.warning(f"Failed to parse JSON from response: {response_text[:200]}")
            return {}
        
        return parsed

