"""Strict ToolRequest schema for agent tool execution."""
from __future__ import annotations

from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict, model_validator


class ToolName(str, Enum):
    # Web/API
    HTTPX = "httpx"
    NUCLEI = "nuclei"
    SQLMAP = "sqlmap"
    NIKTO = "nikto"
    WPSCAN = "wpscan"

    # Recon/Discovery
    AMASS = "amass"
    GOSPIDER = "gospider"
    HAKRAWLER = "hakrawler"
    GAU = "gau"
    WAYBACKURLS = "waybackurls"
    PARAMSPIDER = "paramspider"
    ARJUN = "arjun"
    MASSCAN = "masscan"

    # SSL/TLS
    TESTSSL = "testssl"
    SSLYZE = "sslyze"

    # Internal tooling
    BROWSER_AGENT = "browser_agent"


class ToolRequestConstraints(BaseModel):
    max_runtime_sec: int = Field(default=120, ge=1, le=1800)
    max_requests: int = Field(default=200, ge=1, le=5000)
    concurrency: int = Field(default=1, ge=1, le=10)
    safe_mode: bool = Field(default=True)

    model_config = ConfigDict(extra="forbid")


class ToolRequestArtifacts(BaseModel):
    store_outputs: bool = Field(default=True)
    store_samples: bool = Field(default=False)

    model_config = ConfigDict(extra="forbid")


class ToolRequest(BaseModel):
    tool_name: ToolName
    target: str
    run_id: UUID
    tenant_id: Optional[str] = None
    asset_id: Optional[str] = None
    scope_policy_id: Optional[str] = None
    constraints: ToolRequestConstraints = Field(default_factory=ToolRequestConstraints)
    artifacts: ToolRequestArtifacts = Field(default_factory=ToolRequestArtifacts)
    justification: str = Field(min_length=1, max_length=2000)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _enforce_safe_mode(self):
        if not self.constraints.safe_mode:
            raise ValueError("safe_mode must be true")
        return self
