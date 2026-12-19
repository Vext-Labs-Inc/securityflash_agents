"""
Sandbox executor for Railway-compatible tool execution.

Implements multiple backends:
1. DefaultRailwayExecutor: Uses bwrap/nsjail or subprocess with isolation
2. OptionalRemoteDockerExecutor: Uses remote Docker if DOCKER_HOST is set
3. MockExecutor: For testing
"""
import os
import subprocess
import shutil
import logging
import time
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

from apps.workers.execution.allowlists import (
    is_tool_allowed,
    is_tool_dangerous,
    validate_tool_args,
    requires_approval
)
from apps.workers.execution.artifacts import save_artifact, compute_artifact_hash

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Result of tool execution."""
    stdout: str
    stderr: str
    exit_code: int
    artifacts: List[Dict[str, Any]]
    execution_time_ms: int
    success: bool


class SandboxExecutor:
    """Base class for sandbox executors."""
    
    def run(self, action_spec: Dict[str, Any], run_id: str, approval_status: str = "PENDING") -> ExecutionResult:
        """
        Execute an action in a sandbox.
        
        Args:
            action_spec: Action specification with tool, arguments, target
            run_id: Run ID for isolation
            approval_status: Approval status (APPROVED, PENDING, REJECTED)
        
        Returns:
            ExecutionResult
        """
        raise NotImplementedError


class DefaultRailwayExecutor(SandboxExecutor):
    """
    Default Railway-compatible executor.
    
    Uses bwrap/nsjail if available, otherwise subprocess with strict limits.
    """
    
    def __init__(self, max_output_size: int = 50 * 1024, timeout_sec: int = 30):
        self.max_output_size = max_output_size
        self.timeout_sec = timeout_sec
        self.bwrap_available = self._check_bwrap()
        self.nsjail_available = self._check_nsjail()
    
    def _check_bwrap(self) -> bool:
        """Check if bwrap is available."""
        return shutil.which("bwrap") is not None
    
    def _check_nsjail(self) -> bool:
        """Check if nsjail is available."""
        return shutil.which("nsjail") is not None
    
    def run(self, action_spec: Dict[str, Any], run_id: str, approval_status: str = "PENDING") -> ExecutionResult:
        """Execute action with Railway-compatible sandboxing."""
        tool = action_spec.get("tool", "").lower()
        target = action_spec.get("target", "")
        args = action_spec.get("arguments", [])
        
        # Check if tool requires approval
        if requires_approval(tool) and approval_status != "APPROVED":
            return ExecutionResult(
                stdout="",
                stderr=f"Tool {tool} requires explicit approval (status: {approval_status})",
                exit_code=-1,
                artifacts=[],
                execution_time_ms=0,
                success=False
            )
        
        # Validate tool and args
        if not is_tool_allowed(tool):
            return ExecutionResult(
                stdout="",
                stderr=f"Tool {tool} not in allowlist",
                exit_code=-1,
                artifacts=[],
                execution_time_ms=0,
                success=False
            )
        
        is_valid, error_msg = validate_tool_args(tool, args)
        if not is_valid:
            return ExecutionResult(
                stdout="",
                stderr=error_msg or "Invalid tool arguments",
                exit_code=-1,
                artifacts=[],
                execution_time_ms=0,
                success=False
            )
        
        # Create isolated working directory
        work_dir = Path(f"/tmp/securityflash/{run_id}")
        work_dir.mkdir(parents=True, exist_ok=True)
        
        start_time = time.time()
        
        try:
            # Build command
            cmd = [tool] + args
            if target:
                cmd.append(target)
            
            # Execute with sandbox
            if self.bwrap_available:
                result = self._run_with_bwrap(cmd, work_dir)
            elif self.nsjail_available:
                result = self._run_with_nsjail(cmd, work_dir)
            else:
                result = self._run_with_subprocess(cmd, work_dir)
            
            execution_time_ms = int((time.time() - start_time) * 1000)
            
            # Save artifacts
            artifacts = []
            if result["stdout"]:
                artifact = save_artifact(
                    run_id=run_id,
                    artifact_name=f"{tool}_stdout.txt",
                    content=result["stdout"].encode(),
                    artifact_dir=work_dir
                )
                artifacts.append(artifact)
            
            if result["stderr"]:
                artifact = save_artifact(
                    run_id=run_id,
                    artifact_name=f"{tool}_stderr.txt",
                    content=result["stderr"].encode(),
                    artifact_dir=work_dir
                )
                artifacts.append(artifact)
            
            return ExecutionResult(
                stdout=result["stdout"][:self.max_output_size],
                stderr=result["stderr"][:self.max_output_size],
                exit_code=result["exit_code"],
                artifacts=artifacts,
                execution_time_ms=execution_time_ms,
                success=result["exit_code"] == 0
            )
        
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                stdout="",
                stderr=f"Execution timeout after {self.timeout_sec}s",
                exit_code=-1,
                artifacts=[],
                execution_time_ms=int((time.time() - start_time) * 1000),
                success=False
            )
        except Exception as e:
            logger.error(f"Execution error: {e}", exc_info=True)
            return ExecutionResult(
                stdout="",
                stderr=str(e),
                exit_code=-1,
                artifacts=[],
                execution_time_ms=int((time.time() - start_time) * 1000),
                success=False
            )
    
    def _run_with_bwrap(self, cmd: List[str], work_dir: Path) -> Dict[str, Any]:
        """Execute with bwrap (bubblewrap) sandbox."""
        # bwrap command structure:
        # bwrap --ro-bind / / --bind work_dir work_dir --dev /dev --proc /proc --unshare-all --die-with-parent cmd
        bwrap_cmd = [
            "bwrap",
            "--ro-bind", "/", "/",
            "--bind", str(work_dir), str(work_dir),
            "--dev", "/dev",
            "--proc", "/proc",
            "--unshare-all",
            "--die-with-parent",
            "--",
        ] + cmd
        
        proc = subprocess.run(
            bwrap_cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            cwd=str(work_dir)
        )
        
        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "exit_code": proc.returncode
        }
    
    def _run_with_nsjail(self, cmd: List[str], work_dir: Path) -> Dict[str, Any]:
        """Execute with nsjail sandbox."""
        nsjail_cmd = [
            "nsjail",
            "--mode", "o",
            "--chroot", "/",
            "--cwd", str(work_dir),
            "--time_limit", str(self.timeout_sec),
            "--",
        ] + cmd
        
        proc = subprocess.run(
            nsjail_cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec + 5,  # Add buffer for nsjail overhead
            cwd=str(work_dir)
        )
        
        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "exit_code": proc.returncode
        }
    
    def _run_with_subprocess(self, cmd: List[str], work_dir: Path) -> Dict[str, Any]:
        """Execute with subprocess (fallback, less secure)."""
        # Use unprivileged user if possible
        env = os.environ.copy()
        env["HOME"] = str(work_dir)
        
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            cwd=str(work_dir),
            env=env,
            # Prevent shell injection
            shell=False
        )
        
        return {
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "exit_code": proc.returncode
        }


class OptionalRemoteDockerExecutor(SandboxExecutor):
    """
    Optional remote Docker executor (if DOCKER_HOST is set).
    """
    
    def __init__(self, docker_host: Optional[str] = None):
        self.docker_host = docker_host or os.getenv("DOCKER_HOST")
        self.available = self.docker_host is not None
    
    def run(self, action_spec: Dict[str, Any], run_id: str, approval_status: str = "PENDING") -> ExecutionResult:
        """Execute action in remote Docker container."""
        if not self.available:
            raise RuntimeError("DOCKER_HOST not set, cannot use remote Docker executor")
        
        # TODO: Implement remote Docker execution
        # This would use docker-py to connect to remote Docker host
        # and run the tool in a container
        logger.warning("Remote Docker executor not yet implemented")
        return ExecutionResult(
            stdout="",
            stderr="Remote Docker executor not yet implemented",
            exit_code=-1,
            artifacts=[],
            execution_time_ms=0,
            success=False
        )


class MockExecutor(SandboxExecutor):
    """Mock executor for testing."""
    
    def run(self, action_spec: Dict[str, Any], run_id: str, approval_status: str = "PENDING") -> ExecutionResult:
        """Return mock execution result."""
        tool = action_spec.get("tool", "unknown")
        return ExecutionResult(
            stdout=f"Mock output for {tool}",
            stderr="",
            exit_code=0,
            artifacts=[],
            execution_time_ms=100,
            success=True
        )


def get_executor() -> SandboxExecutor:
    """
    Get the appropriate executor based on environment.
    
    Priority:
    1. Remote Docker (if DOCKER_HOST is set)
    2. Default Railway executor (bwrap/nsjail/subprocess)
    """
    docker_host = os.getenv("DOCKER_HOST")
    if docker_host:
        return OptionalRemoteDockerExecutor(docker_host)
    
    return DefaultRailwayExecutor()
