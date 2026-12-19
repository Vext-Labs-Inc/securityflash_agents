"""
LLM Provider Abstraction

All LLM providers must implement this interface for agent reasoning.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import json

# Placeholder API key for self-hosted vLLM endpoints that don't require auth
VLLM_PLACEHOLDER_KEY = "sk-vext-vllm-local"


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3
    ) -> Dict[str, Any]:
        """
        Generate a structured JSON response from the LLM.
        
        Args:
            system_prompt: System-level instructions
            messages: Conversation history (role/content pairs)
            json_schema: JSON schema to validate response against
            temperature: Sampling temperature (0.0-1.0)
        
        Returns:
            Parsed JSON dict conforming to schema
        
        Raises:
            ValueError: If response doesn't conform to schema after retries
            TimeoutError: If request exceeds timeout
        """
        pass
    
    @abstractmethod
    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """
        Generate a text response from the LLM.

        Args:
            system_prompt: System-level instructions
            messages: Conversation history
            temperature: Sampling temperature
            response_format: Optional response format (e.g., {"type": "json_object"})
            timeout: Optional request timeout in seconds

        Returns:
            Text response string
        """
        pass

    def chat_json_with_reasoning(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> tuple:
        """
        Generate a structured JSON response with reasoning trace.

        Returns:
            Tuple of (parsed_json_dict, reasoning_text_str).
            Default implementation delegates to chat_json with empty reasoning.
        """
        return self.chat_json(system_prompt, messages, json_schema, temperature), ""

    def chat_vision(
        self,
        system_prompt: str,
        messages: List[Dict[str, Any]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """
        Generate a structured JSON response from multi-modal input (text + images).

        Messages may contain image content blocks in OpenAI multi-modal format:
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
                {"type": "text", "text": "What do you see?"}
            ]}

        Args:
            system_prompt: System-level instructions
            messages: Conversation history with optional image content
            json_schema: JSON schema to validate response against
            temperature: Sampling temperature (0.0-1.0)

        Returns:
            Parsed JSON dict conforming to schema

        Raises:
            NotImplementedError: If the provider does not support vision
        """
        raise NotImplementedError(f"{type(self).__name__} does not support vision input")
