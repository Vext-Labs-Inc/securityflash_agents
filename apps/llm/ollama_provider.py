"""
Ollama LLM Provider

Uses local Ollama instance for agent reasoning.
Requires Ollama running at http://localhost:11434 (or VEXT_OLLAMA_URL).
"""
import os
import json
import time
import httpx
import logging
from typing import List, Dict, Any, Optional
from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """Ollama provider for local LLM inference."""
    
    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 90.0
    ):
        """
        Initialize Ollama provider.
        
        Args:
            base_url: Ollama API base URL (default: http://localhost:11434)
            model: Model name (default: llama3.1:8b-instruct)
            timeout: Request timeout in seconds (default: 90s for structured JSON generation)
        """
        self.base_url = (base_url or os.getenv("VEXT_OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("VEXT_LOCAL_LLM_MODEL", "llama3.1:8b-instruct")
        self.timeout = float(os.getenv("VEXT_OLLAMA_TIMEOUT", timeout))
        self.client = httpx.Client(timeout=self.timeout)
        
        logger.info(f"OllamaProvider initialized: {self.base_url}, model={self.model}, timeout={self.timeout}s")
    
    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: int = 2
    ) -> Dict[str, Any]:
        """
        Generate structured JSON response from Ollama.
        
        Uses strict JSON mode with schema validation and retries.
        """
        # Build prompt with JSON schema instruction
        schema_str = json.dumps(json_schema, indent=2)
        required_fields = json_schema.get("required", [])
        required_str = ", ".join(required_fields) if required_fields else "none"
        
        enhanced_system = f"""{system_prompt}

CRITICAL JSON FORMAT REQUIREMENTS:
1. You MUST respond with ONLY valid JSON - no markdown, no code blocks, no explanation
2. The JSON must be a single object that matches this exact schema:
{schema_str}

3. Required top-level fields: {required_str}
4. Your response must start with {{ and end with }}
5. Do NOT wrap your response in ```json``` or any code blocks
6. Do NOT add any text before or after the JSON

Example of correct format:
{{"proposals": [{{"tool_name": "httpx", "target": "example.com", ...}}]}}

Now respond with ONLY the JSON object:
"""
        
        # Prepare messages for Ollama
        ollama_messages = [
            {"role": "system", "content": enhanced_system}
        ] + messages
        
        # Try up to max_retries times
        last_error = None
        last_raw_response = None
        for attempt in range(max_retries + 1):
            try:
                logger.info(f"Calling Ollama API (attempt {attempt + 1}/{max_retries + 1})...")
                response = self._call_ollama(ollama_messages, temperature, json_mode=True)
                last_raw_response = response
                
                # Log raw response (truncated for readability)
                response_preview = response[:500] if len(response) > 500 else response
                logger.debug(f"Raw Ollama response (attempt {attempt + 1}): {response_preview}...")
                
                # Try to parse JSON
                try:
                    cleaned = response.strip()
                    original_cleaned = cleaned

                    # DeepSeek-R1 wraps reasoning in <think>...</think> tags
                    import re as _re
                    think_match = _re.search(r'</think>\s*', cleaned)
                    if think_match:
                        cleaned = cleaned[think_match.end():].strip()
                        logger.info("Stripped DeepSeek-R1 <think> block")

                    # Remove markdown code blocks
                    if cleaned.startswith("```json"):
                        cleaned = cleaned[7:]
                        logger.debug("Removed ```json prefix")
                    elif cleaned.startswith("```"):
                        cleaned = cleaned[3:]
                        logger.debug("Removed ``` prefix")

                    if cleaned.endswith("```"):
                        cleaned = cleaned[:-3]
                        logger.debug("Removed ``` suffix")

                    cleaned = cleaned.strip()

                    # Last resort: find the first { ... } JSON object
                    if not cleaned.startswith("{"):
                        brace_start = cleaned.find("{")
                        if brace_start >= 0:
                            # Find matching closing brace
                            depth = 0
                            for i, ch in enumerate(cleaned[brace_start:], start=brace_start):
                                if ch == "{":
                                    depth += 1
                                elif ch == "}":
                                    depth -= 1
                                    if depth == 0:
                                        cleaned = cleaned[brace_start:i+1]
                                        logger.info("Extracted JSON object from surrounding text")
                                        break

                    if cleaned != original_cleaned:
                        logger.info(f"Cleaned response: {cleaned[:200]}...")

                    parsed = json.loads(cleaned)
                    logger.info(f"Successfully parsed JSON (attempt {attempt + 1}): {list(parsed.keys())}")
                    
                    # Detailed schema validation
                    validation_result = self._validate_schema(parsed, json_schema)
                    if validation_result["valid"]:
                        logger.info(f"✅ Schema validation passed (attempt {attempt + 1})")
                        return parsed
                    else:
                        missing_fields = validation_result.get("missing_fields", [])
                        # Fill in sensible defaults for non-critical missing fields
                        filled = self._fill_defaults(parsed, missing_fields, json_schema)
                        if filled:
                            logger.info(f"✅ Schema validation passed after filling defaults: {missing_fields}")
                            return parsed
                        logger.warning(f"❌ Schema validation failed (attempt {attempt + 1}): Missing fields: {missing_fields}")
                        logger.warning(f"Response keys: {list(parsed.keys())}")
                        logger.warning(f"Expected required fields: {json_schema.get('required', [])}")
                        last_error = ValueError(f"Response doesn't match schema. Missing: {missing_fields}")
                        
                except json.JSONDecodeError as e:
                    logger.error(f"❌ JSON parse error (attempt {attempt + 1}): {e}")
                    logger.error(f"Response that failed to parse: {response[:300]}...")
                    last_error = e
                    
            except TimeoutError as e:
                logger.error(f"⏱️  Ollama timeout (attempt {attempt + 1}): {e}")
                last_error = e
            except Exception as e:
                logger.error(f"❌ Ollama API error (attempt {attempt + 1}): {e}")
                last_error = e
            
            if attempt < max_retries:
                wait_time = 1.0 * (attempt + 1)  # Exponential backoff
                logger.info(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
        
        # All retries failed - log final error with context
        logger.error(f"❌ Failed to get valid JSON after {max_retries + 1} attempts")
        logger.error(f"Last error: {last_error}")
        if last_raw_response:
            logger.error(f"Last raw response: {last_raw_response[:500]}...")
        raise ValueError(f"Failed to get valid JSON after {max_retries + 1} attempts: {last_error}")
    
    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None
    ) -> str:
        """Generate text response from Ollama."""
        # If JSON format requested, enhance the system prompt
        effective_system = system_prompt
        if response_format and response_format.get("type") == "json_object":
            effective_system = f"{system_prompt}\n\nRespond with valid JSON only, no markdown."

        ollama_messages = [
            {"role": "system", "content": effective_system}
        ] + messages

        return self._call_ollama(ollama_messages, temperature)
    
    def _call_ollama(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        json_mode: bool = False
    ) -> str:
        """Make API call to Ollama with detailed logging."""
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            }
        }

        # Force structured JSON output when requested
        if json_mode:
            payload["format"] = "json"
        
        try:
            logger.debug(f"POST {url} with model={self.model}, timeout={self.timeout}s")
            start_time = time.time()
            
            response = self.client.post(url, json=payload)
            elapsed = time.time() - start_time
            
            logger.info(f"Ollama API response: {response.status_code} (took {elapsed:.2f}s)")
            response.raise_for_status()
            
            data = response.json()
            content = data.get("message", {}).get("content", "")
            
            if not content:
                logger.warning(f"Empty response from Ollama. Full response: {data}")
            
            logger.debug(f"Response length: {len(content)} characters")
            return content
            
        except httpx.TimeoutException:
            elapsed = time.time() - start_time if 'start_time' in locals() else 0
            logger.error(f"Ollama request timed out after {elapsed:.2f}s (limit: {self.timeout}s)")
            raise TimeoutError(f"Ollama request timed out after {self.timeout}s")
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama HTTP error: {e.response.status_code}")
            logger.error(f"Response body: {e.response.text[:500]}")
            raise ValueError(f"Ollama API error: {e.response.status_code} - {e.response.text}")
        except Exception as e:
            logger.error(f"Ollama request failed: {type(e).__name__}: {str(e)}")
            raise ValueError(f"Ollama request failed: {str(e)}")
    
    def _fill_defaults(self, data: Dict[str, Any], missing_fields: List[str], schema: Dict[str, Any]) -> bool:
        """
        Fill in sensible defaults for non-critical missing fields.

        Returns True if all missing fields were filled, False if critical fields are missing.
        """
        # Default values for common non-critical fields
        defaults = {
            "reasoning": "No reasoning provided by model",
            "should_stop": False,
            "confidence": 0.5,
        }

        # Critical fields that cannot be defaulted
        critical = {"phase", "actions", "proposals", "tool_name", "target"}

        all_filled = True
        for field in missing_fields:
            if field in critical:
                all_filled = False
            elif field in defaults:
                data[field] = defaults[field]
                logger.info(f"Filled default for missing field '{field}': {defaults[field]}")
            else:
                # Unknown field - try empty string
                prop_type = schema.get("properties", {}).get(field, {}).get("type", "string")
                if prop_type == "boolean":
                    data[field] = False
                elif prop_type == "number":
                    data[field] = 0
                elif prop_type == "array":
                    data[field] = []
                else:
                    data[field] = ""
                logger.info(f"Filled type-based default for missing field '{field}'")

        return all_filled

    def _validate_schema(self, data: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detailed schema validation.
        
        Checks that required fields from schema exist in data.
        Returns dict with validation result and details.
        """
        result = {
            "valid": True,
            "missing_fields": [],
            "errors": []
        }
        
        if "properties" not in schema:
            return result  # No schema to validate against
        
        required = schema.get("required", [])
        for field in required:
            if field not in data:
                result["valid"] = False
                result["missing_fields"].append(field)
                logger.warning(f"Missing required field: {field}")
        
        # Check nested required fields (e.g., proposals array items)
        if "proposals" in required and "proposals" in data:
            proposals = data.get("proposals", [])
            if not isinstance(proposals, list):
                result["valid"] = False
                result["errors"].append("proposals must be an array")
                logger.warning("proposals field is not an array")
            elif len(proposals) == 0:
                logger.warning("proposals array is empty")
            else:
                # Check first proposal for required fields
                proposal_schema = schema.get("properties", {}).get("proposals", {}).get("items", {})
                if proposal_schema:
                    proposal_required = proposal_schema.get("required", [])
                    first_proposal = proposals[0]
                    for field in proposal_required:
                        if field not in first_proposal:
                            result["valid"] = False
                            result["errors"].append(f"proposal missing required field: {field}")
                            logger.warning(f"Proposal missing required field: {field}")
        
        return result
