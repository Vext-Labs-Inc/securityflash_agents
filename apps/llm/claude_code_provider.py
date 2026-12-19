"""
Claude Code CLI LLM Provider

Uses the `claude` CLI (from Claude Code / Max subscription) as an LLM backend.
No API key required — authenticates via the user's Claude Max subscription.

This provider invokes `claude -p` (print mode) as a subprocess, enabling
frontier-class reasoning (Opus 4.6 / Sonnet 4) without a separate API key.

Requirements:
- `claude` CLI installed and authenticated (`claude auth login`)
- Active Claude Max/Pro subscription
- CLAUDE_CODE_MODEL env var to select model (default: sonnet)

Limitations:
- Subprocess overhead (~1-2s per call for process startup)
- No streaming (waits for full response)
- Rate limited by subscription tier
- Single-user auth (not suitable for multi-tenant production)
"""
import os
import json
import time
import logging
import subprocess
import shutil
from typing import List, Dict, Any, Optional

from apps.llm.base import LLMProvider

logger = logging.getLogger(__name__)

# Maximum time to wait for a single Claude CLI call
DEFAULT_TIMEOUT = 300  # 5 minutes — Opus can be slow on complex prompts
MAX_OUTPUT_SIZE = 100_000  # 100KB max response


class ClaudeCodeProvider(LLMProvider):
    """
    LLM provider that uses the Claude Code CLI (`claude -p`) as its backend.

    This lets you use Opus 4.6 / Sonnet 4 reasoning powered by a Claude Max
    subscription — no API key needed.

    Usage:
        export VEXT_LLM_PROVIDER=claude-code
        export CLAUDE_CODE_MODEL=sonnet  # or opus, haiku

    The provider serializes multi-turn conversations into a single prompt
    for the CLI, since `claude -p` takes a single input.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.model = model or os.getenv("CLAUDE_CODE_MODEL", "sonnet")
        self.timeout = timeout

        # Verify claude CLI is available
        self.claude_path = shutil.which("claude")
        if not self.claude_path:
            raise RuntimeError(
                "Claude Code CLI not found. Install with: npm install -g @anthropic-ai/claude-code\n"
                "Then authenticate: claude auth login"
            )

        logger.info(
            "ClaudeCodeProvider initialized: model=%s, timeout=%.0fs, path=%s",
            self.model, self.timeout, self.claude_path,
        )

    def _serialize_messages(self, system_prompt: str, messages: List[Dict[str, str]]) -> str:
        """Serialize a multi-turn conversation into a single prompt for claude -p.

        Claude CLI takes a single prompt string. We format the conversation
        as a structured prompt with clear role markers.
        """
        parts = []

        # System prompt goes first
        if system_prompt:
            parts.append(f"<system>\n{system_prompt}\n</system>\n")

        # Format each message
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                # Additional system messages
                parts.append(f"<system>\n{content}\n</system>\n")
            elif role == "user":
                parts.append(f"<user>\n{content}\n</user>\n")
            elif role == "assistant":
                parts.append(f"<assistant>\n{content}\n</assistant>\n")

        return "\n".join(parts)

    def _call_claude(
        self,
        prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """Call claude CLI and return parsed JSON output.

        Returns:
            Dict with keys: result (str), session_id (str), usage (dict)
        """
        cmd = [
            self.claude_path,
            "-p",  # Print mode (non-interactive)
            "--output-format", "json",
            "--model", self.model,
            "--max-turns", "1",  # Single inference, no agentic loop
        ]

        # Use --system-prompt to set system prompt (replaces defaults, which is
        # what we want — we're using claude as a pure LLM, not an agent)
        if system_prompt:
            cmd.extend(["--system-prompt", system_prompt])

        # Use --json-schema for structured output
        if json_schema:
            cmd.extend(["--json-schema", json.dumps(json_schema)])

        # No tools — pure LLM inference
        cmd.extend(["--allowedTools", ""])

        # Add the prompt
        cmd.append(prompt)

        start = time.time()
        try:
            logger.info(
                "Calling Claude Code CLI (model=%s, prompt=%d chars%s)...",
                self.model,
                len(prompt),
                ", with json_schema" if json_schema else "",
            )

            # Build clean env: strip CLAUDECODE to avoid nesting detection,
            # and disable non-essential traffic for headless operation
            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in ("CLAUDECODE", "CLAUDE_CODE_ENTRY_POINT")
            }
            clean_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=clean_env,
            )

            elapsed = time.time() - start

            if result.returncode != 0:
                logger.error(
                    "Claude CLI failed (exit=%d, %.1fs): stderr=%s",
                    result.returncode,
                    elapsed,
                    result.stderr[:500] if result.stderr else "<empty>",
                )
                raise RuntimeError(
                    f"Claude CLI exited with code {result.returncode}: "
                    f"{result.stderr[:200] if result.stderr else 'no error output'}"
                )

            stdout = result.stdout
            if not stdout or not stdout.strip():
                raise RuntimeError("Claude CLI returned empty output")

            if len(stdout) > MAX_OUTPUT_SIZE:
                stdout = stdout[:MAX_OUTPUT_SIZE]

            # Parse the JSON envelope
            try:
                output = json.loads(stdout)
            except json.JSONDecodeError:
                # Sometimes output is plain text if --output-format json fails
                logger.warning("Claude CLI output is not JSON, treating as raw text")
                output = {"result": stdout.strip(), "session_id": "", "usage": {}}

            usage = output.get("usage", {})
            logger.info(
                "Claude CLI responded in %.1fs (in=%s, out=%s tokens)",
                elapsed,
                usage.get("input_tokens", "?"),
                usage.get("output_tokens", "?"),
            )

            return output

        except subprocess.TimeoutExpired:
            elapsed = time.time() - start
            logger.error("Claude CLI timed out after %.1fs", elapsed)
            raise TimeoutError(f"Claude CLI timed out after {self.timeout}s")

    def chat_json(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        json_schema: Dict[str, Any],
        temperature: float = 0.3,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        """Generate structured JSON response via Claude Code CLI."""
        # Serialize conversation into a single prompt
        prompt = self._serialize_messages("", messages)

        # Add JSON instruction to system prompt
        schema_str = json.dumps(json_schema, indent=2)
        enhanced_system = (
            f"{system_prompt}\n\n"
            f"CRITICAL: You MUST respond with ONLY valid JSON matching this schema:\n"
            f"{schema_str}\n\n"
            f"Respond with ONLY the JSON object, no markdown, no code blocks."
        )

        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                output = self._call_claude(
                    prompt=prompt,
                    json_schema=json_schema,
                    system_prompt=enhanced_system,
                    temperature=temperature,
                )

                # If --json-schema was used, structured_output should be populated
                if output.get("structured_output"):
                    parsed = output["structured_output"]
                else:
                    # Fall back to parsing the result text
                    text = output.get("result", "")
                    cleaned = text.strip()

                    # Strip markdown code fences
                    if cleaned.startswith("```json"):
                        cleaned = cleaned[7:]
                    if cleaned.startswith("```"):
                        cleaned = cleaned[3:]
                    if cleaned.endswith("```"):
                        cleaned = cleaned[:-3]
                    cleaned = cleaned.strip()

                    parsed = json.loads(cleaned)

                # Validate schema
                validation = self._validate_schema(parsed, json_schema)
                if validation["valid"]:
                    logger.info("Claude Code response validated (attempt %d)", attempt + 1)
                    return parsed
                else:
                    last_error = ValueError(
                        f"Schema validation failed: {validation.get('missing_fields', [])}"
                    )

            except json.JSONDecodeError as e:
                logger.error("JSON parse error from Claude CLI: %s", e)
                last_error = e
            except (RuntimeError, TimeoutError) as e:
                logger.error("Claude CLI call failed: %s", e)
                last_error = e
            except Exception as e:
                logger.error("Unexpected error calling Claude CLI: %s", e)
                last_error = e

            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))

        raise ValueError(
            f"Failed to get valid JSON after {max_retries + 1} attempts: {last_error}"
        )

    def chat(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate text response via Claude Code CLI."""
        prompt = self._serialize_messages("", messages)

        effective_system = system_prompt
        if response_format and response_format.get("type") == "json_object":
            effective_system = f"{system_prompt}\n\nRespond with valid JSON only."

        output = self._call_claude(
            prompt=prompt,
            system_prompt=effective_system,
            temperature=temperature,
        )

        return output.get("result", "")

    def _validate_schema(
        self, data: Dict[str, Any], schema: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate data against JSON schema (lightweight check)."""
        result: Dict[str, Any] = {
            "valid": True,
            "missing_fields": [],
            "errors": [],
        }

        if "properties" not in schema:
            return result

        required = schema.get("required", [])
        for field in required:
            if field not in data:
                result["valid"] = False
                result["missing_fields"].append(field)

        return result
