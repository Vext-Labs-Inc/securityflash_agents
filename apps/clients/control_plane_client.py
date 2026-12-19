"""
Control Plane HTTP client for agents.

Agents use this client to communicate with the Control Plane API via internal networking.
Uses CONTROL_PLANE_INTERNAL_URL and requires INTERNAL_SERVICE_TOKEN.
"""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from typing import Dict, Any, List, Optional
import logging
import os
import time

logger = logging.getLogger(__name__)


def normalize_url(url: str) -> str:
    """
    Normalize URL by stripping whitespace and removing trailing slash.
    
    Args:
        url: URL string
        
    Returns:
        Normalized URL
    """
    if not url:
        return ""
    return url.strip().rstrip("/")


def ensure_protocol(url: str, default_scheme: str = "http") -> str:
    """
    Ensure URL has a protocol scheme.
    
    Args:
        url: URL string (may or may not have scheme)
        default_scheme: Default scheme if missing (http for internal, https for public)
        
    Returns:
        URL with protocol
    """
    if not url:
        return ""
    
    url = url.strip()
    
    # If already has protocol, return as-is
    if url.startswith("http://") or url.startswith("https://"):
        return url
    
    # Add default scheme
    return f"{default_scheme}://{url}"


class ControlPlaneClient:
    """HTTP client for Control Plane API using internal networking."""

    def __init__(self, base_url: Optional[str] = None, internal_token: Optional[str] = None):
        """
        Initialize Control Plane client.
        
        CRITICAL: Uses ONLY CONTROL_PLANE_INTERNAL_URL for security.
        Ignores CONTROL_PLANE_API_URL if set (warns in logs).

        Args:
            base_url: Base URL for Control Plane API (optional, uses env var if not provided)
            internal_token: Internal service token (required, uses env var if not provided)
        """
        # REQUIRE INTERNAL URL
        if base_url:
            internal_url = normalize_url(base_url)
        else:
            internal_url = normalize_url(os.getenv("CONTROL_PLANE_INTERNAL_URL", ""))
        
        if not internal_url:
            raise ValueError(
                "CONTROL_PLANE_INTERNAL_URL environment variable is required. "
                "This service must use internal Railway networking for security."
            )
        
        # Warn if public URL is set (but ignore it)
        public_url = os.getenv("CONTROL_PLANE_API_URL", "")
        if public_url:
            logger.warning(
                f"⚠️  CONTROL_PLANE_API_URL is set but will be IGNORED for security. "
                f"Using CONTROL_PLANE_INTERNAL_URL instead."
            )
        
        # Ensure protocol (internal URLs use http://)
        internal_url = ensure_protocol(internal_url, default_scheme="http")
        
        # Ensure /api/v1 suffix
        if not internal_url.endswith("/api/v1"):
            if internal_url.endswith("/api"):
                internal_url = f"{internal_url}/v1"
            else:
                internal_url = f"{internal_url}/api/v1"
        
        self.base_url = internal_url
        
        # REQUIRE INTERNAL TOKEN
        self.internal_token = internal_token or os.getenv("INTERNAL_SERVICE_TOKEN", "")
        if not self.internal_token:
            raise ValueError(
                "INTERNAL_SERVICE_TOKEN environment variable is required. "
                "This service must authenticate with the control plane."
            )
        
        logger.info(f"ControlPlaneClient initialized:")
        logger.info(f"  base_url: {self.base_url}")
        logger.info(f"  internal_token: {'***configured***' if self.internal_token else 'MISSING'}")
        
        # Create session with retry strategy
        self.session = requests.Session()
        
        # Configure retry strategy (exponential backoff)
        retry_strategy = Retry(
            total=5,
            backoff_factor=1,  # 1s, 2s, 4s, 8s, 16s
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST", "PUT", "PATCH"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Add internal token header to ALL requests
        self.session.headers.update({"X-Internal-Token": self.internal_token})
        logger.debug("X-Internal-Token header configured for all requests")

    def _request_with_retry(
        self,
        method: str,
        url: str,
        max_retries: int = 3,
        **kwargs
    ) -> requests.Response:
        """
        Make HTTP request with exponential backoff retry.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            url: Full URL
            max_retries: Maximum number of retries
            **kwargs: Additional arguments for requests
            
        Returns:
            Response object
            
        Raises:
            requests.RequestException: If all retries fail
        """
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                response = self.session.request(method, url, timeout=30, **kwargs)
                response.raise_for_status()
                return response
            except requests.exceptions.RequestException as e:
                last_exception = e
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    logger.warning(
                        f"Request failed (attempt {attempt + 1}/{max_retries}): {e}. "
                        f"Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"Request failed after {max_retries} attempts: {e}")
        
        raise last_exception

    def register_agent_service(
        self,
        agent_service_id: str,
        capabilities: Optional[Dict[str, Any]] = None,
        hostname: Optional[str] = None,
        version: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Register this agent service globally with the control plane.
        
        Args:
            agent_service_id: Unique identifier for this agent service instance
            capabilities: Agent capabilities dict
            hostname: Hostname identifier
            version: Service version
            
        Returns:
            Registration response
        """
        payload = {
            "agent_service_id": agent_service_id,
            "capabilities": capabilities or {},
            "hostname": hostname or os.getenv("HOSTNAME", "agents-service"),
            "version": version or os.getenv("VEXT_VERSION", "1.0.0")
        }
        
        logger.info(f"Registering agent service: {agent_service_id}")
        
        try:
            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/agents/register",
                json=payload
            )
            result = response.json()
            logger.info(f"✅ Agent service registered: {result.get('agent_service_id')}")
            return result
        except Exception as e:
            logger.error(f"❌ Failed to register agent service: {e}", exc_info=True)
            raise

    def get_run(self, run_id: str) -> Dict[str, Any]:
        """
        Get run details.

        Uses /internal/runs endpoint for agent-to-API auth (X-Internal-Token).

        Args:
            run_id: Run ID

        Returns:
            Run dict
        """
        response = self._request_with_retry("GET", f"{self.base_url}/internal/runs/{run_id}")
        return response.json()

    def get_scope(self, project_id: str, scope_id: str) -> Dict[str, Any]:
        """
        Get scope details.

        Args:
            project_id: Project ID
            scope_id: Scope ID

        Returns:
            Scope dict with scope_json
        """
        response = self._request_with_retry(
            "GET",
            f"{self.base_url}/projects/{project_id}/scopes/{scope_id}"
        )
        return response.json()

    def propose_action(
        self,
        run_id: str,
        tool: str,
        arguments: Any,
        target: str,
        proposed_by: str,
        justification: str = ""
    ) -> Dict[str, Any]:
        """
        Propose an ActionSpec.

        Args:
            run_id: Run ID
            tool: Tool name (httpx, nmap)
            arguments: Tool arguments
            target: Target (must be in scope)
            proposed_by: Agent ID
            justification: Reason for action

        Returns:
            ActionSpec response with policy evaluation
        """
        payload = {
            "tool": tool,
            "arguments": arguments,
            "target": target,
            "proposed_by": proposed_by,
            "justification": justification
        }

        logger.info(f"Proposing action: {tool} {target}")

        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/runs/{run_id}/action-specs",
            json=payload
        )
        return response.json()

    def authorize_action(
        self,
        run_id: str,
        agent_id: str,
        action_type: str,
        target_assets: List[str],
        arguments: Optional[Dict[str, Any]] = None,
        phase: Optional[str] = None,
        phase_group: Optional[str] = None,
        target: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Request autonomous action authorization and scope token.
        """
        payload = {
            "run_id": run_id,
            "agent_id": agent_id,
            "phase": phase,
            "phase_group": phase_group,
            "action_type": action_type,
            "target_assets": target_assets,
            "arguments": arguments or {},
            "target": target,
        }
        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/internal/policy/authorize-action",
            json=payload,
        )
        return response.json()

    def list_action_specs(
        self,
        run_id: str,
        status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        List ActionSpecs for a run.

        Args:
            run_id: Run ID
            status: Optional status filter

        Returns:
            List of ActionSpec dicts
        """
        params = {"status": status} if status else {}
        response = self._request_with_retry(
            "GET",
            f"{self.base_url}/runs/{run_id}/action-specs",
            params=params
        )
        return response.json()

    def get_evidence(self, run_id: str) -> List[Dict[str, Any]]:
        """
        Get all evidence for a run.

        Args:
            run_id: Run ID

        Returns:
            List of Evidence dicts
        """
        response = self._request_with_retry("GET", f"{self.base_url}/runs/{run_id}/evidence")
        return response.json()

    def get_evidence_by_id(self, run_id: str, evidence_id: str) -> Dict[str, Any]:
        """
        Get specific evidence.

        Args:
            run_id: Run ID
            evidence_id: Evidence ID

        Returns:
            Evidence dict
        """
        response = self._request_with_retry(
            "GET",
            f"{self.base_url}/runs/{run_id}/evidence/{evidence_id}"
        )
        return response.json()

    # Validation pack helpers
    def create_validation_pack(self, run_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/runs/{run_id}/validation-packs",
            json=payload
        )
        return response.json()

    def submit_validation_pack(self, pack_id: str, actor: str) -> Dict[str, Any]:
        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/validation-packs/{pack_id}/submit",
            json={"actor": actor}
        )
        return response.json()
    
    def get_active_runs(self) -> List[Dict[str, Any]]:
        """
        Get all active runs (RUNNING or QUEUED status).

        Uses /internal/ endpoints for agent-to-API auth (X-Internal-Token).

        Returns:
            List of run dicts
        """
        try:
            # Get all projects using internal endpoint
            projects_response = self._request_with_retry("GET", f"{self.base_url}/internal/projects")
            projects = projects_response.json()

            active_runs = []
            for project in projects:
                try:
                    # Get runs using internal endpoint
                    runs_response = self._request_with_retry(
                        "GET",
                        f"{self.base_url}/internal/projects/{project['id']}/runs"
                    )
                    runs = runs_response.json()

                    for run in runs:
                        if run.get("status") in ["RUNNING", "QUEUED"]:
                            active_runs.append(run)
                except Exception as e:
                    logger.warning(f"Error fetching runs for project {project['id']}: {e}")

            return active_runs
        except Exception as e:
            logger.error(f"Error getting active runs: {e}")
            return []
    
    def get_run_context(self, run_id: str) -> Optional[Dict[str, Any]]:
        """
        Get full context for a run (run, scope, executions, findings, evidence).
        
        Args:
            run_id: Run ID
        
        Returns:
            Context dict or None if run not found
        """
        try:
            run = self.get_run(run_id)
            
            context = {
                "run": run,
                "scope": None,
                "executions": [],
                "findings": [],
                "evidence": [],
                "evidence_summary": {}
            }
            
            # Get scope
            if run.get("scope_id") and run.get("project_id"):
                try:
                    context["scope"] = self.get_scope(run["project_id"], run["scope_id"])
                except Exception as e:
                    logger.warning(f"Could not fetch scope: {e}")
            
            # Get executions
            try:
                executions_response = self._request_with_retry(
                    "GET",
                    f"{self.base_url}/runs/{run_id}/executions"
                )
                context["executions"] = executions_response.json()
            except Exception as e:
                logger.warning(f"Could not fetch executions: {e}")
            
            # Get findings
            try:
                findings_response = self._request_with_retry(
                    "GET",
                    f"{self.base_url}/runs/{run_id}/findings"
                )
                context["findings"] = findings_response.json()
            except Exception as e:
                logger.warning(f"Could not fetch findings: {e}")
            
            # Get evidence
            try:
                context["evidence"] = self.get_evidence(run_id)
                # Build evidence summary
                if context["evidence"]:
                    context["evidence_summary"] = {
                        "count": len(context["evidence"]),
                        "types": list(set(e.get("type", "unknown") for e in context["evidence"]))
                    }
            except Exception as e:
                logger.warning(f"Could not fetch evidence: {e}")
            
            return context
            
        except Exception as e:
            logger.error(f"Error fetching run context: {e}")
            return None
    
    def create_action_spec(self, run_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create an ActionSpec proposal (status: PENDING_REVIEW).
        
        Args:
            run_id: Run ID
            payload: Dict with "proposed_by" and "action_json" containing tool, target, arguments, etc.
        
        Returns:
            Created ActionSpec
        """
        action_json = payload.get("action_json", {})
        proposed_by = payload.get("proposed_by", "agent")
        
        # Build request payload matching ActionSpecCreate schema
        request_payload = {
            "tool": action_json.get("tool"),
            "arguments": action_json.get("arguments", {}),
            "target": action_json.get("target"),
            "proposed_by": proposed_by,
            "justification": action_json.get("justification", ""),
            "expected_evidence_type": action_json.get("expected_evidence_type", "text")
        }
        
        logger.info(f"Creating ActionSpec: {request_payload.get('tool')} for {request_payload.get('target')}")
        
        # POST to /api/v1/runs/{run_id}/action-specs
        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/runs/{run_id}/action-specs",
            json=request_payload
        )
        return response.json()
    
    def claim_run(self, run_id: str, agent_service_id: str) -> Dict[str, Any]:
        """
        Claim a QUEUED run for execution.
        
        Args:
            run_id: Run ID to claim
            agent_service_id: Agent service identifier
        
        Returns:
            Claim response with run status
        """
        payload = {
            "agent_service_id": agent_service_id
        }
        
        logger.info(f"Claiming run {run_id} for agent service {agent_service_id}")
        
        try:
            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/runs/{run_id}/swarm/claim",
                json=payload
            )
            result = response.json()
            logger.info(f"✅ Run {run_id} claimed: {result.get('status')}")
            return result
        except Exception as e:
            logger.error(f"❌ Failed to claim run {run_id}: {e}", exc_info=True)
            raise
    
    def get_queued_runs(self) -> List[Dict[str, Any]]:
        """
        Get all QUEUED runs that need agents.
        
        Returns:
            List of run dicts with status QUEUED
        """
        try:
            active_runs = self.get_active_runs()
            return [run for run in active_runs if run.get("status") == "QUEUED"]
        except Exception as e:
            logger.error(f"Error getting queued runs: {e}")
            return []
    
    def get_running_runs(self) -> List[Dict[str, Any]]:
        """
        Get all RUNNING runs.
        
        Returns:
            List of run dicts with status RUNNING
        """
        try:
            active_runs = self.get_active_runs()
            return [run for run in active_runs if run.get("status") == "RUNNING"]
        except Exception as e:
            logger.error(f"Error getting running runs: {e}")
            return []
    
    def register_agent_for_run(
        self,
        run_id: str,
        agent_id: str,
        agent_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Register an agent for a specific run.
        
        Args:
            run_id: Run ID
            agent_id: Agent ID
            agent_metadata: Optional agent metadata
        
        Returns:
            Registration response with agent_ids
        """
        payload = {
            "count": 1,
            "agent_id": agent_id,  # Send the specific agent_id to register
            "agent_metadata": agent_metadata or {}
        }

        logger.info(f"Registering agent {agent_id} for run {run_id}")
        
        try:
            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/runs/{run_id}/swarm/agents/register",
                json=payload
            )
            result = response.json()
            logger.info(f"✅ Agent registered: {result.get('registered_count')} new, {result.get('total_count')} total")
            return result
        except Exception as e:
            logger.error(f"❌ Failed to register agent: {e}", exc_info=True)
            raise
    
    def send_heartbeat(
        self,
        run_id: str,
        agent_id: str,
        status: Optional[str] = None,
        current_task_id: Optional[str] = None,
        stats_json: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Send heartbeat for an agent.
        
        Args:
            run_id: Run ID
            agent_id: Agent ID
            status: Optional status (IDLE, WORKING, ERROR)
            current_task_id: Optional current task ID
            stats_json: Optional stats to update
        
        Returns:
            Heartbeat response
        """
        payload = {
            "agent_id": agent_id
        }
        if status:
            payload["status"] = status
        if current_task_id is not None:
            payload["current_task_id"] = current_task_id
        if stats_json:
            payload["stats_json"] = stats_json
        
        try:
            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/runs/{run_id}/swarm/agents/heartbeat",
                json=payload
            )
            return response.json()
        except Exception as e:
            logger.warning(f"Heartbeat failed for agent {agent_id}: {e}")
            raise
    
    def get_tasks(
        self,
        run_id: str,
        status: Optional[str] = None,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Get tasks for a run.
        
        Args:
            run_id: Run ID
            status: Optional status filter (QUEUED, RUNNING, DONE, FAILED)
            limit: Maximum number of tasks to return
        
        Returns:
            List of task dicts
        """
        params = {"limit": limit}
        if status:
            params["status"] = status
        
        try:
            response = self._request_with_retry(
                "GET",
                f"{self.base_url}/runs/{run_id}/swarm/tasks",
                params=params
            )
            return response.json()
        except Exception as e:
            logger.error(f"Error getting tasks for run {run_id}: {e}")
            return []
    
    def claim_task(
        self,
        run_id: str,
        agent_id: str,
        max_tasks: Optional[int] = 1,
        task_types: Optional[List[str]] = None,
        capabilities: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Atomically claim QUEUED tasks for an agent.
        
        Uses the atomic claiming endpoint with SELECT FOR UPDATE SKIP LOCKED.
        
        Args:
            run_id: Run ID
            agent_id: Agent ID
            max_tasks: Maximum number of tasks to claim (default: 1)
            task_types: Optional list of task types to filter by
            capabilities: Optional agent capabilities
        
        Returns:
            List of claimed task dicts (empty if none available)
        """
        payload = {
            "agent_id": agent_id,
            "max_tasks": max_tasks or 1
        }
        if task_types:
            payload["task_types"] = task_types
        if capabilities:
            payload["capabilities"] = capabilities
        
        try:
            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/runs/{run_id}/swarm/tasks/claim",
                json=payload
            )
            result = response.json()
            
            claimed_tasks = result.get("tasks", [])
            if claimed_tasks:
                logger.info(f"✅ Claimed {len(claimed_tasks)} task(s) for agent {agent_id} in run {run_id}")
                return claimed_tasks
            else:
                logger.debug(f"No tasks available for agent {agent_id} in run {run_id}")
                return []
        except Exception as e:
            logger.error(f"Error claiming tasks for agent {agent_id}: {e}", exc_info=True)
            return []
    
    def update_action_spec_status(
        self,
        run_id: str,
        action_spec_id: str,
        status: str,  # EXECUTING, EXECUTED, FAILED
        reason: Optional[str] = None,
        evidence_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Update ActionSpec status (for tool execution).
        
        Args:
            run_id: Run ID
            action_spec_id: ActionSpec ID
            status: New status (EXECUTING, EXECUTED, FAILED)
            reason: Optional failure reason
            evidence_id: Optional evidence ID
            metadata: Optional metadata dict
        
        Returns:
            Updated ActionSpec dict
        """
        payload = {
            "status": status
        }
        if reason:
            payload["reason"] = reason
        if evidence_id:
            payload["evidence_id"] = evidence_id
        if metadata:
            payload["metadata"] = metadata
        
        try:
            response = self._request_with_retry(
                "PATCH",
                f"{self.base_url}/action-specs/{action_spec_id}/status",
                json=payload
            )
            result = response.json()
            logger.info(f"✅ Updated ActionSpec {action_spec_id} status to {status}")
            return result
        except Exception as e:
            logger.error(f"Error updating ActionSpec {action_spec_id} status: {e}", exc_info=True)
            raise
    
    def create_evidence(
        self,
        run_id: str,
        evidence_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create Evidence record after tool execution.
        
        Args:
            run_id: Run ID
            evidence_data: Evidence creation payload
        
        Returns:
            Created Evidence dict
        """
        try:
            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/runs/{run_id}/evidence",
                json=evidence_data
            )
            result = response.json()
            logger.info(f"✅ Created Evidence {result.get('id')}")
            return result
        except Exception as e:
            logger.error(f"Error creating evidence: {e}", exc_info=True)
            raise
    
    def complete_task(
        self,
        run_id: str,
        task_id: str,
        status: str,  # DONE or FAILED
        summary: Optional[str] = None,
        proposals_created: Optional[int] = None,
        referenced_evidence_ids: Optional[List[str]] = None,
        output_json: Optional[Dict[str, Any]] = None,
        error_text: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Mark a task as complete (DONE or FAILED).
        
        Args:
            run_id: Run ID
            task_id: Task ID
            status: Status (DONE or FAILED)
            summary: Optional summary text
            proposals_created: Optional count of proposals created
            referenced_evidence_ids: Optional list of evidence IDs
            output_json: Optional output JSON
            error_text: Optional error text (for FAILED status)
        
        Returns:
            Updated task dict
        """
        payload = {
            "status": status
        }
        if summary:
            payload["summary"] = summary
        if proposals_created is not None:
            payload["proposals_created"] = proposals_created
        if referenced_evidence_ids:
            payload["referenced_evidence_ids"] = referenced_evidence_ids
        if output_json:
            payload["output_json"] = output_json
        if error_text:
            payload["error_text"] = error_text
        
        try:
            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/runs/{run_id}/swarm/tasks/{task_id}/complete",
                json=payload
            )
            result = response.json()
            logger.info(f"✅ Completed task {task_id} (status={status}, proposals={proposals_created or 0})")
            return result
        except Exception as e:
            logger.error(f"Error completing task {task_id}: {e}", exc_info=True)
            raise

    def get_tool_execution_status(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """Get tool execution status and output (used by browser agent to poll for results)."""
        try:
            response = self._request_with_retry(
                "GET",
                f"{self.base_url}/tool-executions/{execution_id}/status",
            )
            return response.json()
        except Exception as e:
            logger.warning("Failed to get tool execution status %s: %s", execution_id, e)
            return None

    def create_tool_execution(self, tool_request: Dict[str, Any], priority: int = 0) -> Dict[str, Any]:
        """Create a new tool execution (used by browser agent to dispatch CLI tools)."""
        payload = {
            "tool_request": tool_request,
            "priority": priority,
        }
        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/tool-executions/create",
            json=payload,
        )
        result = response.json()
        logger.info("Created tool execution: %s → %s", tool_request.get("tool_name"), result.get("id"))
        return result

    def get_pending_executions(self, run_id: str, status: str = "REQUESTED", limit: int = 10) -> List[Dict[str, Any]]:
        """Fetch pending tool executions for a run (used by unified agent pod)."""
        try:
            response = self._request_with_retry(
                "GET",
                f"{self.base_url}/tool-executions/pending",
                params={"run_id": run_id, "status": status, "limit": limit},
            )
            return response.json()
        except Exception as e:
            logger.warning("Failed to fetch pending executions for run %s: %s", run_id, e)
            return []

    def get_tool_execution(self, execution_id: str) -> Dict[str, Any]:
        """Fetch tool execution input/details (internal)."""
        response = self._request_with_retry(
            "GET",
            f"{self.base_url}/tool-executions/{execution_id}",
        )
        return response.json()

    def start_tool_execution(self, execution_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Mark tool execution as running (internal)."""
        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/tool-executions/{execution_id}/start",
            json=payload,
        )
        return response.json()

    def complete_tool_execution(self, execution_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Report tool execution completion (internal)."""
        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/tool-executions/{execution_id}/complete",
            json=payload,
        )
        return response.json()

    # =========================================================================
    # SwarmManager V2 Task Methods (swarm_tasks_v2)
    # =========================================================================

    def claim_v2_tasks(
        self,
        run_id: str,
        agent_id: str,
        max_tasks: int = 1,
        task_types: List[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Claim QUEUED tasks from swarm_tasks_v2.

        Used by unified agents running under SwarmManager orchestration.
        """
        try:
            payload = {
                "agent_id": agent_id,
                "max_tasks": max_tasks,
            }
            if task_types:
                payload["task_types"] = task_types

            response = self._request_with_retry(
                "POST",
                f"{self.base_url}/runs/{run_id}/swarm/tasks/v2/claim",
                json=payload,
            )
            result = response.json()
            return result.get("claimed", [])
        except Exception as e:
            logger.warning("Failed to claim V2 tasks for run %s: %s", run_id, e)
            return []

    def complete_v2_task(
        self,
        run_id: str,
        task_id: str,
        status: str,
        output: Dict[str, Any] = None,
        error_message: str = None
    ) -> Dict[str, Any]:
        """
        Mark a V2 task as complete.

        Args:
            run_id: Run ID
            task_id: Task ID
            status: SUCCESS, ERROR, BLOCKED, or TIMEOUT
            output: Optional output data
            error_message: Optional error message
        """
        payload = {"status": status}
        if output:
            payload["output"] = output
        if error_message:
            payload["error_message"] = error_message

        response = self._request_with_retry(
            "POST",
            f"{self.base_url}/runs/{run_id}/swarm/tasks/v2/{task_id}/complete",
            json=payload,
        )
        return response.json()

    def get_pending_v2_tasks(self, run_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get pending V2 tasks for a run without claiming them."""
        try:
            response = self._request_with_retry(
                "GET",
                f"{self.base_url}/runs/{run_id}/swarm/tasks/v2/pending",
                params={"limit": limit},
            )
            return response.json()
        except Exception as e:
            logger.warning("Failed to get pending V2 tasks for run %s: %s", run_id, e)
            return []

    # ------------------------------------------------------------------ #
    #  Telemetry — publish agent activity to SSE stream                   #
    # ------------------------------------------------------------------ #

    def send_telemetry_logs(
        self,
        events: List[Dict[str, Any]],
    ) -> None:
        """
        Batch-send log events to the telemetry API for real-time streaming.

        Each event dict should have: run_id, agent_id, level, message.
        Optional: channel, source, meta, ts.
        """
        if not events:
            return
        # Telemetry endpoint is /api/telemetry/logs (NOT under /api/v1/)
        telemetry_url = self.base_url.replace("/api/v1", "/api/telemetry/logs")
        try:
            self._request_with_retry(
                "POST",
                telemetry_url,
                json={"events": events[:100]},  # API max 100 per batch
                max_retries=1,  # Don't retry aggressively for telemetry
            )
        except Exception:
            pass  # Telemetry is best-effort — never block the agent
