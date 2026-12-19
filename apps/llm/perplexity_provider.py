"""
Perplexity LLM Provider

Uses Perplexity API for agent reasoning.
"""
import os
import json
import httpx
import logging
from typing import List, Dict, Any, Optional
from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class PerplexityProvider(LLMProvider):
    """Perplexity provider."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0
    ):
        """
        Initialize Perplexity provider.
        
        Args:
            api_key: Perplexity API key (default: from PERPLEXITY_API_KEY env)
            model: Model name (default: pplx-70b-online)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or os.getenv("PERPLEXITY_API_KEY")
        if not self.api_key:
            raise ValueError("PERPLEXITY_API_KEY environment variable is required")
        
        self.model = model or os.getenv("PERPLEXITY_MODEL", "pplx-70b-online")
        self.base_url = "https://api.perplexity.ai"
        self.timeout = timeout
        self.client = httpx.Client(timeout=self.timeout)
        
        logger.info(f"PerplexityProvider initialized: model={self.model}")
    
    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: int = 2
    ) -> Dict[str, Any]:
        """Generate structured JSON response from Perplexity."""
        url = f"{self.base_url}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Add JSON schema instruction
        schema_str = json.dumps(json_schema, indent=2)
        enhanced_system = f"""{system_prompt}

CRITICAL: You MUST respond with ONLY valid JSON matching this schema:
{schema_str}

Respond with ONLY the JSON object, no markdown, no code blocks.
"""
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": enhanced_system}
            ] + messages,
            "temperature": temperature
        }
        
        last_error = None
        for attempt in range(max_retries + 1):
            try:
                logger.info(f"Calling Perplexity API (attempt {attempt + 1}/{max_retries + 1})...")
                response = self.client.post(url, json=payload, headers=headers)
                response.raise_for_status()
                
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                
                # Parse JSON
                cleaned = content.strip()
                if cleaned.startswith("```json"):
                    cleaned = cleaned[7:]
                if cleaned.startswith("```"):
                    cleaned = cleaned[3:]
                if cleaned.endswith("```"):
                    cleaned = cleaned[:-3]
                cleaned = cleaned.strip()
                
                parsed = json.loads(cleaned)
                
                # Validate schema
                validation_result = self._validate_schema(parsed, json_schema)
                if validation_result["valid"]:
                    logger.info(f"✅ Perplexity response validated (attempt {attempt + 1})")
                    return parsed
                else:
                    last_error = ValueError(f"Schema validation failed: {validation_result.get('missing_fields', [])}")
                    
            except json.JSONDecodeError as e:
                logger.error(f"JSON parse error: {e}")
                last_error = e
            except Exception as e:
                logger.error(f"Perplexity API error: {e}")
                last_error = e
            
            if attempt < max_retries:
                import time
                time.sleep(1.0 * (attempt + 1))
        
        raise ValueError(f"Failed to get valid JSON after {max_retries + 1} attempts: {last_error}")
    
    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate text response from Perplexity."""
        url = f"{self.base_url}/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt}
            ] + messages,
            "temperature": temperature
        }
        
        response = self.client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
        data = response.json()
        return data["choices"][0]["message"]["content"]
    
    def _validate_schema(self, data: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
        """Validate data against schema."""
        result = {
            "valid": True,
            "missing_fields": [],
            "errors": []
        }
        
        if "properties" not in schema:
            return result
        
        required = schema.get("required", [])
        for field in required:
            if field not in data:
                result["valid"] = False
                result["missing_fields"].append(field)
        
        return result
