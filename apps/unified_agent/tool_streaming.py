"""
Tool Streaming - Stream tool execution results in real-time.

Features:
- RPC mode for tool invocation
- Real-time output streaming
- Progress callbacks
- Block streaming for long outputs
"""

import os
import asyncio
import logging
import subprocess
from typing import AsyncIterator, Callable, Optional, Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import uuid4
from enum import Enum

logger = logging.getLogger(__name__)

# Stream buffer size
STREAM_BUFFER_SIZE = int(os.getenv("VEXT_STREAM_BUFFER_SIZE", "4096"))
STREAM_TIMEOUT = int(os.getenv("VEXT_STREAM_TIMEOUT", "300"))  # 5 minutes


class StreamEventType(Enum):
    START = "start"
    STDOUT = "stdout"
    STDERR = "stderr"
    PROGRESS = "progress"
    RESULT = "result"
    ERROR = "error"
    COMPLETE = "complete"


@dataclass
class StreamEvent:
    """A single streaming event from a tool execution."""
    event_type: StreamEventType
    data: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolExecution:
    """Represents a tool execution with streaming support."""
    id: str
    tool_name: str
    command: str
    started_at: str
    completed_at: Optional[str] = None
    exit_code: Optional[int] = None
    output: str = ""
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class ToolStreamer:
    """Execute tools with real-time streaming output."""

    def __init__(
        self,
        on_event: Optional[Callable[[StreamEvent], None]] = None,
        buffer_size: int = STREAM_BUFFER_SIZE,
    ):
        self.on_event = on_event
        self.buffer_size = buffer_size
        self.executions: Dict[str, ToolExecution] = {}

    async def execute_streaming(
        self,
        command: str,
        tool_name: str = "cli",
        timeout: int = STREAM_TIMEOUT,
        env: Optional[Dict[str, str]] = None,
    ) -> AsyncIterator[StreamEvent]:
        """
        Execute a command and stream output in real-time.

        Usage:
            async for event in streamer.execute_streaming("httpx https://example.com"):
                print(event.data)
        """
        if os.getenv("VEXT_ALLOW_CLI_STREAMING", "false").lower() != "true":
            error_event = StreamEvent(
                event_type=StreamEventType.ERROR,
                data="CLI streaming is disabled. Use ToolRequest via the runner.",
                metadata={"tool_name": tool_name},
            )
            yield error_event
            self._notify(error_event)
            return
        execution_id = str(uuid4())
        execution = ToolExecution(
            id=execution_id,
            tool_name=tool_name,
            command=command,
            started_at=datetime.now(timezone.utc).isoformat(),
        )
        self.executions[execution_id] = execution

        # Emit start event
        start_event = StreamEvent(
            event_type=StreamEventType.START,
            data=f"Starting {tool_name}: {command}",
            metadata={"execution_id": execution_id},
        )
        yield start_event
        self._notify(start_event)

        try:
            # Prepare environment
            process_env = os.environ.copy()
            if env:
                process_env.update(env)

            # Start process
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=process_env,
            )

            async def read_stream(stream, stream_type: StreamEventType):
                """Read from a stream and yield events."""
                while True:
                    line = await asyncio.wait_for(
                        stream.readline(),
                        timeout=timeout
                    )
                    if not line:
                        break

                    data = line.decode("utf-8", errors="replace").rstrip()
                    if data:
                        if stream_type == StreamEventType.STDOUT:
                            execution.output += data + "\n"
                        else:
                            execution.error += data + "\n"

                        event = StreamEvent(
                            event_type=stream_type,
                            data=data,
                            metadata={"execution_id": execution_id},
                        )
                        yield event
                        self._notify(event)

            # Stream stdout and stderr concurrently
            stdout_task = asyncio.create_task(
                self._collect_stream(read_stream(process.stdout, StreamEventType.STDOUT))
            )
            stderr_task = asyncio.create_task(
                self._collect_stream(read_stream(process.stderr, StreamEventType.STDERR))
            )

            # Yield events as they come
            async for event in self._merge_streams(stdout_task, stderr_task):
                yield event

            # Wait for process completion
            exit_code = await asyncio.wait_for(process.wait(), timeout=timeout)
            execution.exit_code = exit_code
            execution.completed_at = datetime.now(timezone.utc).isoformat()

            # Emit completion event
            complete_event = StreamEvent(
                event_type=StreamEventType.COMPLETE,
                data=f"Completed with exit code {exit_code}",
                metadata={
                    "execution_id": execution_id,
                    "exit_code": exit_code,
                },
            )
            yield complete_event
            self._notify(complete_event)

        except asyncio.TimeoutError:
            error_event = StreamEvent(
                event_type=StreamEventType.ERROR,
                data=f"Tool execution timed out after {timeout}s",
                metadata={"execution_id": execution_id},
            )
            yield error_event
            self._notify(error_event)

            # Try to kill the process
            try:
                process.kill()
            except:
                pass

        except Exception as e:
            error_event = StreamEvent(
                event_type=StreamEventType.ERROR,
                data=f"Tool execution error: {str(e)}",
                metadata={"execution_id": execution_id},
            )
            yield error_event
            self._notify(error_event)

    async def _collect_stream(
        self,
        stream_gen: AsyncIterator[StreamEvent]
    ) -> List[StreamEvent]:
        """Collect events from a stream generator."""
        events = []
        async for event in stream_gen:
            events.append(event)
        return events

    async def _merge_streams(
        self,
        *tasks: asyncio.Task
    ) -> AsyncIterator[StreamEvent]:
        """Merge multiple stream tasks and yield events in order."""
        pending = set(tasks)

        while pending:
            done, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                try:
                    events = task.result()
                    for event in events:
                        yield event
                except Exception as e:
                    logger.error(f"Stream task error: {e}")

    def _notify(self, event: StreamEvent):
        """Notify callback if registered."""
        if self.on_event:
            try:
                self.on_event(event)
            except Exception as e:
                logger.error(f"Event callback error: {e}")

    def get_execution(self, execution_id: str) -> Optional[ToolExecution]:
        """Get an execution by ID."""
        return self.executions.get(execution_id)


class BlockStreamer:
    """
    Stream large outputs in blocks for progressive display.

    Useful for:
    - Large scan results
    - Progressive LLM responses
    - Long-running tool output
    """

    def __init__(self, block_size: int = 1000):
        self.block_size = block_size

    async def stream_text(
        self,
        text: str,
        delay_ms: int = 50
    ) -> AsyncIterator[str]:
        """Stream text in blocks with optional delay."""
        for i in range(0, len(text), self.block_size):
            block = text[i:i + self.block_size]
            yield block

            if delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000)

    async def stream_lines(
        self,
        lines: List[str],
        delay_ms: int = 10
    ) -> AsyncIterator[str]:
        """Stream lines one by one."""
        for line in lines:
            yield line

            if delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000)


# RPC-style tool execution
class ToolRPC:
    """
    RPC-style interface for tool execution.

    Usage:
        rpc = ToolRPC()
        result = await rpc.call("httpx", target="https://example.com")
    """

    def __init__(self, streamer: Optional[ToolStreamer] = None):
        self.streamer = streamer or ToolStreamer()

        # Tool definitions are intentionally minimal; CLI streaming is disabled by default.
        self.tools = {
            "httpx": {"description": "HTTP probing (use ToolRequest via runner)"},
            "nuclei": {"description": "Vulnerability scanning (use ToolRequest via runner)"},
            "sqlmap": {"description": "SQL injection testing (use ToolRequest via runner)"},
            "nikto": {"description": "Web server checks (use ToolRequest via runner)"},
            "wpscan": {"description": "WordPress checks (use ToolRequest via runner)"},
            "amass": {"description": "Subdomain enumeration (use ToolRequest via runner)"},
            "gospider": {"description": "Web crawling (use ToolRequest via runner)"},
            "hakrawler": {"description": "Endpoint discovery (use ToolRequest via runner)"},
            "gau": {"description": "Archive URL discovery (use ToolRequest via runner)"},
            "waybackurls": {"description": "Wayback URL discovery (use ToolRequest via runner)"},
            "paramspider": {"description": "Parameter discovery (use ToolRequest via runner)"},
            "arjun": {"description": "Parameter discovery (use ToolRequest via runner)"},
            "masscan": {"description": "Port scanning (use ToolRequest via runner)"},
            "sslyze": {"description": "TLS analysis (use ToolRequest via runner)"},
            "testssl": {"description": "TLS analysis (use ToolRequest via runner)"},
        }

    async def call(
        self,
        tool_name: str,
        stream: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Call a tool with parameters.

        Args:
            tool_name: Name of the tool
            stream: If True, return async iterator for streaming
            **kwargs: Tool parameters

        Returns:
            Dict with output, exit_code, etc.
        """
        if os.getenv("VEXT_ALLOW_CLI_STREAMING", "false").lower() != "true":
            return {
                "error": "CLI streaming is disabled. Use ToolRequest via the runner.",
                "tool": tool_name,
            }

        if tool_name not in self.tools:
            return {"error": f"Unknown tool: {tool_name}"}

        return {"error": "CLI streaming is disabled for safety. Use ToolRequest via the runner."}

    def list_tools(self) -> Dict[str, str]:
        """List available tools with descriptions."""
        return {
            name: info["description"]
            for name, info in self.tools.items()
        }

    def add_tool(
        self,
        name: str,
        command: str,
        description: str = "",
        defaults: Dict[str, str] = None
    ):
        """Register a new tool."""
        self.tools[name] = {
            "command": command,
            "defaults": defaults or {},
            "description": description,
        }
