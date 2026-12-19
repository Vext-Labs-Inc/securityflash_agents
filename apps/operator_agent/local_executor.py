"""
Local executor — in-process tool execution for chain steps.

Wraps RunnerFactory + CommandContract for direct tool execution
without HTTP round-trips. Each step takes ~2ms overhead vs ~3-5s
for the HTTP claim/complete cycle.
"""
import logging
import time
from typing import Any, Dict, List, Optional

from apps.workers.runners.runner_factory import RunnerFactory
from apps.agentic_orchestrator.command_registry import get_command
from apps.unified_agent_entrypoint import COMMAND_TO_RUNNER
from .tool_chains import ChainStep, StepResult

logger = logging.getLogger("operator_agent.executor")


def _parse_tool_output(cmd: str, stdout: str, base_url: str = "") -> Any:
    """Extract structured data from tool stdout for chain piping.

    Returns a list of strings (hostnames, URLs, etc.) that the next
    step can consume.
    """
    if not stdout:
        return []

    lines = [l.strip() for l in stdout.splitlines() if l.strip()]

    # Subdomain enumeration → list of subdomains
    if cmd in ("dns.subdomain_enum",):
        return lines

    # DNS resolution → list of host:ip pairs or just hosts
    if cmd in ("dns.resolve",):
        return lines

    # Port scanning → list of host:port strings
    if cmd in ("network.fast_scan", "network.port_scan"):
        return lines

    # Web crawling → list of URLs
    if cmd in ("web.crawl", "web.js_endpoints"):
        return [l for l in lines if "://" in l]

    # Directory brute → list of FULL URLs (gobuster -q: "/path  (Status: 200)")
    # Prefix bare paths with base_url so downstream consumers get real URLs
    if cmd in ("web.directory_brute",):
        _base = base_url.rstrip("/") if base_url else ""
        urls = []
        for line in lines:
            path = line.split()[0].strip() if line else ""
            if path.startswith("/") and _base:
                urls.append(f"{_base}{path}")
            elif "://" in path:
                urls.append(path)
            # Skip bare filenames like "httpd.txt" — not real endpoints
        return urls

    # Param discovery → list of params
    if cmd in ("web.param_discovery",):
        return lines

    # API probing → list of endpoints
    if cmd in ("api.endpoint_probe", "api.route_brute"):
        return lines

    # Default: return raw lines
    return lines


def _build_step_input(
    step: ChainStep,
    chain_context: Dict[str, Any],
    base_url: str,
    host: str,
) -> Dict[str, Any]:
    """Build input_params for a chain step from context.

    Merges base_url, data from previous steps (via input_from),
    and any step-level extra_params.
    """
    # DNS commands validate target as a domain (no protocol)
    DNS_COMMANDS = {"dns.subdomain_enum", "dns.resolve"}

    params: Dict[str, Any] = {}

    # Every step gets base_url and host/domain
    params["base_url"] = base_url
    params["host"] = host
    params["domain"] = host

    # DNS tools expect bare hostname as target; all others expect full URL
    if step.cmd in DNS_COMMANDS:
        params["target"] = host
    else:
        params["target"] = base_url

    # Pull in data from a previous step's output
    if step.input_from and step.input_from in chain_context:
        prev_data = chain_context[step.input_from]
        if isinstance(prev_data, list):
            # Some tools accept a targets/urls list
            params["targets"] = prev_data
            params["urls"] = prev_data
            # For tools that want a single host, use the first entry
            if prev_data:
                params["host"] = prev_data[0]
        else:
            params["previous_output"] = prev_data

    # Merge any static extra params from the step definition
    params.update(step.extra_params)

    return params


class LocalExecutor:
    """Execute tool chain steps in-process via RunnerFactory."""

    def execute_step(
        self,
        step: ChainStep,
        chain_context: Dict[str, Any],
        base_url: str,
        host: str,
        scope_domains: List[str],
    ) -> StepResult:
        """Execute a single chain step.

        Args:
            step: The ChainStep to execute
            chain_context: Shared dict accumulating outputs from prior steps
            base_url: Target base URL (e.g., "http://juice-shop:3000")
            host: Bare hostname
            scope_domains: Allowed domains for scope validation

        Returns:
            StepResult with status, output, timing, and artifacts
        """
        cmd = step.cmd
        start_time = time.time()

        # 1. Get command contract
        contract = get_command(cmd)
        if not contract:
            logger.warning("No command contract for %s, skipping", cmd)
            return StepResult(
                cmd=cmd, success=False, status="BLOCKED",
                error_message=f"No command contract for {cmd}",
            )

        # 2. Get runner name
        runner_name = COMMAND_TO_RUNNER.get(cmd)
        if not runner_name:
            logger.warning("No runner mapping for %s, skipping", cmd)
            return StepResult(
                cmd=cmd, success=False, status="BLOCKED",
                error_message=f"No runner mapping for command {cmd}",
            )

        # 3. Get runner instance
        runner = RunnerFactory.get_runner(runner_name)
        if not runner:
            logger.warning("Runner %s not available, skipping", runner_name)
            return StepResult(
                cmd=cmd, success=False, status="ERROR",
                error_message=f"Runner not available: {runner_name}",
            )

        # 4. Build input params from chain context
        input_params = _build_step_input(step, chain_context, base_url, host)

        # 5. Validate input
        valid, reason = contract.validate_input(input_params)
        if not valid:
            logger.warning("Input validation failed for %s: %s", cmd, reason)
            return StepResult(
                cmd=cmd, success=False, status="BLOCKED",
                error_message=f"Input validation failed: {reason}",
            )

        # 6. Build runner input via contract
        runner_input = contract.build_runner_input(input_params)

        # 7. Execute
        logger.info("Executing %s via runner %s", cmd, runner_name)
        try:
            result = runner.run(runner_input)
        except Exception as exc:
            elapsed = time.time() - start_time
            logger.error("Runner %s raised exception: %s", runner_name, exc)
            return StepResult(
                cmd=cmd, success=False, status="ERROR",
                execution_time_sec=elapsed,
                error_message=str(exc),
            )

        elapsed = time.time() - start_time

        # 8. Determine status
        if result.success:
            status = "SUCCESS"
        elif result.exit_code == 124 or (result.error_message and "timeout" in result.error_message.lower()):
            status = "TIMEOUT"
        else:
            status = "ERROR"

        # 9. Parse output for chain piping
        parsed = _parse_tool_output(cmd, result.stdout, base_url=base_url)
        chain_context[step.output_key] = parsed

        logger.info(
            "Step %s completed: status=%s, elapsed=%.1fs, output_items=%d",
            cmd, status, elapsed, len(parsed) if isinstance(parsed, list) else 0,
        )

        return StepResult(
            cmd=cmd,
            success=result.success,
            status=status,
            stdout=result.stdout,
            stderr=result.stderr,
            exit_code=result.exit_code,
            execution_time_sec=elapsed,
            artifacts=result.artifacts,
            error_message=result.error_message,
            parsed_output=parsed,
            parsed_findings=getattr(result, "parsed_findings", None),
        )
