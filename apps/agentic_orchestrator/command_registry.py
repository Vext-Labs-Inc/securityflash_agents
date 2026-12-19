"""
Enhanced Command Registry for VEXT Security Platform.

Implements deterministic command contracts with:
- Strict input validation with regex allowlists
- Category-based organization (web, api, cloud, browser)
- Approval tiers (A: auto, B: review, C: senior)
- Cloud tools for AWS security assessment
- No arbitrary shell execution - all commands templated

Security Controls:
- All inputs validated against allowlists
- No shell metacharacters allowed
- Timeout enforcement
- Output size limits
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Callable, List, Tuple, Optional, Pattern
import re
import ipaddress
from functools import lru_cache
from urllib.parse import urlparse


# =============================================================================
# ENUMS AND TYPES
# =============================================================================

class CommandCategory(str, Enum):
    """Command categories for organization and routing."""
    WEB_RECON = "web_recon"
    WEB_SCAN = "web_scan"
    API_DISCOVERY = "api_discovery"
    API_TEST = "api_test"
    CLOUD_INVENTORY = "cloud_inventory"
    CLOUD_CONFIG = "cloud_config"
    BROWSER = "browser"
    AUTH = "auth"
    INFRASTRUCTURE = "infrastructure"


class ApprovalTier(str, Enum):
    """
    Approval tiers based on risk level.

    A - Auto-approved: Safe reconnaissance, no exploitation potential
    B - Reviewer Approval: Active scanning, limited risk
    C - Senior Approval: Exploitation testing, higher risk
    """
    A = "A"  # Auto-approve
    B = "B"  # Requires reviewer
    C = "C"  # Requires senior approval


class RunnerType(str, Enum):
    """Runner types for command execution."""
    CLI = "cli"
    BROWSER = "browser"
    AWS_SDK = "aws_sdk"


# =============================================================================
# ARG VALIDATORS
# =============================================================================

class ArgValidator:
    """Validates command arguments against allowlists."""

    # Patterns for common validations
    DOMAIN_PATTERN = re.compile(
        r'^([a-zA-Z0-9]([a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$'
    )
    URL_PATTERN = re.compile(
        r'^https?://[a-zA-Z0-9\-._~:/?#\[\]@!$&\'()*+,;=%]+$'
    )
    IP_PATTERN = re.compile(
        r'^(\d{1,3}\.){3}\d{1,3}$'
    )
    CIDR_PATTERN = re.compile(
        r'^(\d{1,3}\.){3}\d{1,3}/\d{1,2}$'
    )
    AWS_ACCOUNT_PATTERN = re.compile(
        r'^\d{12}$'
    )
    AWS_REGION_PATTERN = re.compile(
        r'^[a-z]{2}-[a-z]+-\d$'
    )
    AWS_ARN_PATTERN = re.compile(
        r'^arn:aws:[a-z0-9\-]+:[a-z0-9\-]*:\d{12}:.+$'
    )
    SAFE_STRING_PATTERN = re.compile(
        r'^[a-zA-Z0-9\-._/]+$'
    )

    # Disallowed shell metacharacters
    SHELL_METACHAR_PATTERN = re.compile(
        r'[;&|`$(){}[\]<>\\\'"\n\r]'
    )

    # URL-safe metachar check: allows &, ', (, ), [, ] which are valid per RFC 3986
    # Still blocks dangerous chars: ; | ` $ { } < > \ " and newlines
    URL_SHELL_METACHAR_PATTERN = re.compile(
        r'[;|`${}\\<>"\n\r]'
    )

    @classmethod
    def validate_domain(cls, value: str) -> Tuple[bool, str]:
        """Validate domain name."""
        if cls.SHELL_METACHAR_PATTERN.search(value):
            return False, "Shell metacharacters not allowed"
        if not cls.DOMAIN_PATTERN.match(value):
            return False, f"Invalid domain format: {value}"
        if len(value) > 253:
            return False, "Domain too long"
        return True, "ok"

    @classmethod
    def validate_url(cls, value: str) -> Tuple[bool, str]:
        """Validate URL. Uses URL-safe metachar pattern that allows &, ', (, ) in query strings."""
        if cls.URL_SHELL_METACHAR_PATTERN.search(value):
            return False, "Shell metacharacters not allowed in URL"
        if not cls.URL_PATTERN.match(value):
            return False, f"Invalid URL format: {value}"
        if len(value) > 2048:
            return False, "URL too long"
        return True, "ok"

    @classmethod
    def validate_ip(cls, value: str) -> Tuple[bool, str]:
        """Validate IP address."""
        if not cls.IP_PATTERN.match(value):
            return False, f"Invalid IP format: {value}"
        parts = value.split('.')
        if any(int(p) > 255 for p in parts):
            return False, f"Invalid IP octet: {value}"
        return True, "ok"

    @classmethod
    def validate_cidr(cls, value: str) -> Tuple[bool, str]:
        """Validate CIDR notation."""
        if not cls.CIDR_PATTERN.match(value):
            return False, f"Invalid CIDR format: {value}"
        ip, prefix = value.rsplit('/', 1)
        if int(prefix) > 32:
            return False, f"Invalid CIDR prefix: {value}"
        return cls.validate_ip(ip)

    @classmethod
    def validate_aws_account(cls, value: str) -> Tuple[bool, str]:
        """Validate AWS account ID."""
        if not cls.AWS_ACCOUNT_PATTERN.match(value):
            return False, f"Invalid AWS account ID: {value}"
        return True, "ok"

    @classmethod
    def validate_aws_region(cls, value: str) -> Tuple[bool, str]:
        """Validate AWS region."""
        if not cls.AWS_REGION_PATTERN.match(value):
            return False, f"Invalid AWS region: {value}"
        return True, "ok"

    @classmethod
    def validate_aws_arn(cls, value: str) -> Tuple[bool, str]:
        """Validate AWS ARN."""
        if cls.SHELL_METACHAR_PATTERN.search(value):
            return False, "Shell metacharacters not allowed"
        if not cls.AWS_ARN_PATTERN.match(value):
            return False, f"Invalid AWS ARN: {value}"
        return True, "ok"

    @classmethod
    def validate_safe_string(cls, value: str, max_length: int = 256) -> Tuple[bool, str]:
        """Validate safe string (alphanumeric, dash, dot, underscore, slash)."""
        if cls.SHELL_METACHAR_PATTERN.search(value):
            return False, "Shell metacharacters not allowed"
        if not cls.SAFE_STRING_PATTERN.match(value):
            return False, f"Invalid characters in: {value}"
        if len(value) > max_length:
            return False, f"String too long: {len(value)} > {max_length}"
        return True, "ok"

    @classmethod
    def validate_enum(cls, value: str, allowed: List[str]) -> Tuple[bool, str]:
        """Validate value is in allowed list."""
        if value not in allowed:
            return False, f"Value '{value}' not in allowed list: {allowed}"
        return True, "ok"

    @classmethod
    def validate_port(cls, value: int) -> Tuple[bool, str]:
        """Validate port number."""
        if not isinstance(value, int) or value < 1 or value > 65535:
            return False, f"Invalid port: {value}"
        return True, "ok"

    @classmethod
    def validate_ports_string(cls, value: str) -> Tuple[bool, str]:
        """Validate port string like '80,443,8080'."""
        if cls.SHELL_METACHAR_PATTERN.search(value):
            return False, "Shell metacharacters not allowed"
        for part in value.replace(' ', '').split(','):
            if '-' in part:
                # Range like 80-100
                start, end = part.split('-', 1)
                if not start.isdigit() or not end.isdigit():
                    return False, f"Invalid port range: {part}"
                if int(start) > int(end) or int(end) > 65535:
                    return False, f"Invalid port range: {part}"
            else:
                if not part.isdigit() or int(part) > 65535:
                    return False, f"Invalid port: {part}"
        return True, "ok"


# =============================================================================
# COMMAND CONTRACT
# =============================================================================

@dataclass
class CommandContract:
    """
    Deterministic command contract.

    Defines exactly what inputs are accepted, how they are validated,
    what outputs are produced, and how the command is executed.
    """
    # Identity
    command_id: str
    name: str
    version: str
    description: str

    # Classification
    category: CommandCategory
    approval_tier: ApprovalTier
    runner_type: RunnerType

    # Input specification
    input_schema: Dict[str, Any]
    arg_validators: Dict[str, Callable[[Any], Tuple[bool, str]]] = field(default_factory=dict)

    # Output specification
    output_schema: Dict[str, Any] = field(default_factory=dict)

    # Execution constraints
    timeout_sec: int = 120
    max_output_bytes: int = 10 * 1024 * 1024  # 10MB
    max_requests: int = 1000

    # Scope enforcement
    allowlist_fields: List[str] = field(default_factory=list)

    # Execution template
    build_runner_input: Callable[[Dict[str, Any]], Dict[str, Any]] = None

    # Validation contract (for validators)
    validation_contract: Optional[Dict[str, Any]] = None

    def validate_input(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate input against schema and arg validators."""
        # Check required fields
        required = self.input_schema.get("required", [])
        for key in required:
            if key not in payload:
                return False, f"Missing required field: {key}"

        # Type validation
        properties = self.input_schema.get("properties", {})
        for key, spec in properties.items():
            if key not in payload:
                continue
            expected = spec.get("type")
            if not _validate_type(payload[key], expected):
                return False, f"Invalid type for {key}: expected {expected}"

        # Custom arg validators
        for field_name, validator in self.arg_validators.items():
            if field_name in payload:
                valid, msg = validator(payload[field_name])
                if not valid:
                    return False, f"Validation failed for {field_name}: {msg}"

        return True, "ok"


def _validate_type(value: Any, expected: Optional[str]) -> bool:
    """Validate value type."""
    if expected is None:
        return True
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int)
    if expected == "number":
        return isinstance(value, (int, float))
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


# =============================================================================
# RUNNER INPUT BUILDERS - WEB
# =============================================================================

def _build_web_crawl_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for web crawler."""
    return {
        "command": "web.crawl",
        "target": payload["base_url"],
        "arguments": {
            "base_url": payload["base_url"],
            "depth": payload.get("depth", 3),
            "auth_context_id": payload.get("auth_context_id"),
        },
    }


def _build_web_dast_scan_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for DAST scanner."""
    arguments = {
        "base_url": payload["base_url"],
        "profile_id": payload.get("profile_id", "default"),
        "auth_context_id": payload.get("auth_context_id"),
    }
    # Pass through nuclei-specific params if provided
    if "severity" in payload:
        arguments["severity"] = payload["severity"]
    if "dast" in payload:
        arguments["dast"] = payload["dast"]
    if "templates" in payload:
        arguments["templates"] = payload["templates"]
    if "exclude_tags" in payload:
        arguments["exclude_tags"] = payload["exclude_tags"]
    return {
        "command": "web.dast_scan",
        "target": payload["base_url"],
        "arguments": arguments,
    }


# =============================================================================
# RUNNER INPUT BUILDERS - API
# =============================================================================

def _build_api_openapi_parse_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for OpenAPI parser."""
    return {
        "command": "api.openapi_parse",
        "target": payload.get("source_url") or payload.get("file_artifact_id"),
        "arguments": {
            "source_url": payload.get("source_url"),
            "file_artifact_id": payload.get("file_artifact_id"),
        },
    }


def _build_api_endpoint_probe_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for API endpoint prober."""
    return {
        "command": "api.endpoint_probe",
        "target": payload["base_url"],
        "arguments": {
            "base_url": payload["base_url"],
            "endpoint_list_artifact_id": payload.get("endpoint_list_artifact_id"),
            "auth_context_id": payload.get("auth_context_id"),
        },
    }


# =============================================================================
# RUNNER INPUT BUILDERS - CLOUD (AWS)
# =============================================================================

def _build_aws_inventory_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for AWS inventory scan."""
    return {
        "command": "aws.inventory",
        "target": payload["account_id"],
        "arguments": {
            "account_id": payload["account_id"],
            "regions": payload.get("regions", ["us-east-1"]),
            "services": payload.get("services", ["ec2", "s3", "iam", "rds"]),
        },
    }


def _build_aws_iam_review_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for AWS IAM review."""
    return {
        "command": "aws.iam_review",
        "target": payload["account_id"],
        "arguments": {
            "account_id": payload["account_id"],
            "include_policies": payload.get("include_policies", True),
            "include_roles": payload.get("include_roles", True),
        },
    }


def _build_aws_s3_access_check_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for S3 public access check."""
    return {
        "command": "aws.s3_public_access_check",
        "target": payload["account_id"],
        "arguments": {
            "account_id": payload["account_id"],
            "regions": payload.get("regions", ["us-east-1"]),
        },
    }


def _build_aws_security_group_review_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for security group review."""
    return {
        "command": "aws.security_group_review",
        "target": payload["account_id"],
        "arguments": {
            "account_id": payload["account_id"],
            "regions": payload.get("regions", ["us-east-1"]),
        },
    }


def _build_aws_cloudtrail_check_input(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build input for CloudTrail check."""
    return {
        "command": "aws.cloudtrail_check",
        "target": payload["account_id"],
        "arguments": {
            "account_id": payload["account_id"],
            "regions": payload.get("regions", ["us-east-1"]),
        },
    }


# =============================================================================
# COMMAND REGISTRY
# =============================================================================

COMMAND_CONTRACTS: Dict[str, CommandContract] = {}


def _register_web_commands():
    """Register web-related commands."""

    COMMAND_CONTRACTS["web.crawl"] = CommandContract(
        command_id="web.crawl",
        name="Web Crawler",
        version="1.0.0",
        description="Crawl web application to discover pages, endpoints, and forms.",
        category=CommandCategory.WEB_RECON,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["base_url"],
            "properties": {
                "base_url": {"type": "string", "description": "Base URL to crawl"},
                "depth": {"type": "integer", "minimum": 1, "maximum": 10},
                "auth_context_id": {"type": "string"},
            },
        },
        arg_validators={
            "base_url": ArgValidator.validate_url,
        },
        output_schema={
            "type": "object",
            "properties": {
                "pages": {"type": "array"},
                "endpoints": {"type": "array"},
                "forms": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["base_url"],
        build_runner_input=_build_web_crawl_input,
    )

    COMMAND_CONTRACTS["web.dast_scan"] = CommandContract(
        command_id="web.dast_scan",
        name="DAST Scanner",
        version="1.0.0",
        description="Run DAST scan against web application.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.B,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["base_url"],
            "properties": {
                "base_url": {"type": "string"},
                "profile_id": {"type": "string"},
                "auth_context_id": {"type": "string"},
            },
        },
        arg_validators={
            "base_url": ArgValidator.validate_url,
        },
        output_schema={
            "type": "object",
            "properties": {
                "findings": {"type": "array"},
                "coverage": {"type": "object"},
            },
        },
        timeout_sec=600,
        allowlist_fields=["base_url"],
        build_runner_input=_build_web_dast_scan_input,
    )


def _register_web_scan_commands():
    """Register web scanning/enumeration commands."""

    COMMAND_CONTRACTS["web.directory_brute"] = CommandContract(
        command_id="web.directory_brute",
        name="Directory Brute-Force",
        version="1.0.0",
        description="Brute-force directories and files using wordlists.",
        category=CommandCategory.WEB_RECON,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "Base URL to brute-force"},
                "wordlist": {"type": "string"},
                "extensions": {"type": "string"},
            },
        },
        arg_validators={
            "target": ArgValidator.validate_url,
        },
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "web.directory_brute",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["web.param_discovery"] = CommandContract(
        command_id="web.param_discovery",
        name="Parameter Discovery",
        version="1.0.0",
        description="Discover hidden parameters on web endpoints.",
        category=CommandCategory.WEB_RECON,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "URL to discover parameters on"},
            },
        },
        arg_validators={
            "target": ArgValidator.validate_url,
        },
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "web.param_discovery",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_dns_commands():
    """Register DNS/subdomain commands."""

    COMMAND_CONTRACTS["dns.subdomain_enum"] = CommandContract(
        command_id="dns.subdomain_enum",
        name="Subdomain Enumeration",
        version="1.0.0",
        description="Enumerate subdomains for a target domain.",
        category=CommandCategory.WEB_RECON,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "Domain to enumerate subdomains for"},
            },
        },
        arg_validators={
            "target": ArgValidator.validate_domain,
        },
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "dns.subdomain_enum",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["dns.resolve"] = CommandContract(
        command_id="dns.resolve",
        name="DNS Resolver",
        version="1.0.0",
        description="Resolve DNS records for discovered domains.",
        category=CommandCategory.WEB_RECON,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={
            "target": ArgValidator.validate_domain,
        },
        timeout_sec=120,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "dns.resolve",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_network_commands():
    """Register network scanning commands."""

    COMMAND_CONTRACTS["network.port_scan"] = CommandContract(
        command_id="network.port_scan",
        name="Port Scanner",
        version="1.0.0",
        description="Scan target for open ports and services.",
        category=CommandCategory.INFRASTRUCTURE,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "Host or IP to scan"},
                "ports": {"type": "string", "description": "Port specification (e.g. top-1000, 80,443)"},
            },
        },
        arg_validators={},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "network.port_scan",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["network.fast_scan"] = CommandContract(
        command_id="network.fast_scan",
        name="Fast Port Scanner",
        version="1.0.0",
        description="Fast SYN-based port scan using naabu.",
        category=CommandCategory.INFRASTRUCTURE,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={},
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "network.fast_scan",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_ssl_commands():
    """Register SSL/TLS analysis commands."""

    COMMAND_CONTRACTS["ssl.analyze"] = CommandContract(
        command_id="ssl.analyze",
        name="SSL Analyzer",
        version="1.0.0",
        description="Analyze SSL/TLS configuration of a target.",
        category=CommandCategory.INFRASTRUCTURE,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={},
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "ssl.analyze",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["ssl.test"] = CommandContract(
        command_id="ssl.test",
        name="SSL Test",
        version="1.0.0",
        description="Test SSL/TLS implementation for vulnerabilities.",
        category=CommandCategory.INFRASTRUCTURE,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "ssl.test",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_vuln_commands():
    """Register vulnerability-specific commands."""

    COMMAND_CONTRACTS["vuln.sqli"] = CommandContract(
        command_id="vuln.sqli",
        name="SQL Injection Tester",
        version="1.0.0",
        description="Test for SQL injection vulnerabilities.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.B,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={
            "target": ArgValidator.validate_url,
        },
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "vuln.sqli",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["vuln.wordpress"] = CommandContract(
        command_id="vuln.wordpress",
        name="WordPress Scanner",
        version="1.0.0",
        description="Scan WordPress sites for vulnerabilities.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={
            "target": ArgValidator.validate_url,
        },
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "vuln.wordpress",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["api.fuzz"] = CommandContract(
        command_id="api.fuzz",
        name="API Fuzzer",
        version="1.0.0",
        description="Fuzz API endpoints for hidden paths and parameters.",
        category=CommandCategory.API_TEST,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
                "wordlist": {"type": "string"},
            },
        },
        arg_validators={
            "target": ArgValidator.validate_url,
        },
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "api.fuzz",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_api_commands():
    """Register API-related commands."""

    COMMAND_CONTRACTS["api.openapi_parse"] = CommandContract(
        command_id="api.openapi_parse",
        name="OpenAPI Parser",
        version="1.0.0",
        description="Parse OpenAPI/Swagger specification to extract endpoints.",
        category=CommandCategory.API_DISCOVERY,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "properties": {
                "source_url": {"type": "string"},
                "file_artifact_id": {"type": "string"},
            },
        },
        arg_validators={
            "source_url": ArgValidator.validate_url,
        },
        output_schema={
            "type": "object",
            "properties": {
                "endpoints": {"type": "array"},
                "schemas": {"type": "object"},
            },
        },
        timeout_sec=60,
        allowlist_fields=["source_url"],
        build_runner_input=_build_api_openapi_parse_input,
    )

    COMMAND_CONTRACTS["api.endpoint_probe"] = CommandContract(
        command_id="api.endpoint_probe",
        name="API Endpoint Prober",
        version="1.0.0",
        description="Probe API endpoints to test accessibility and response codes.",
        category=CommandCategory.API_TEST,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["base_url"],
            "properties": {
                "base_url": {"type": "string"},
                "endpoint_list_artifact_id": {"type": "string"},
                "auth_context_id": {"type": "string"},
            },
        },
        arg_validators={
            "base_url": ArgValidator.validate_url,
        },
        output_schema={
            "type": "object",
            "properties": {
                "results": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["base_url"],
        build_runner_input=_build_api_endpoint_probe_input,
    )


def _register_cloud_commands():
    """Register cloud (AWS) commands."""

    # AWS Inventory - Read-only, auto-approve
    COMMAND_CONTRACTS["aws.inventory"] = CommandContract(
        command_id="aws.inventory",
        name="AWS Inventory",
        version="1.0.0",
        description="Inventory AWS resources in specified account/regions/services.",
        category=CommandCategory.CLOUD_INVENTORY,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.AWS_SDK,
        input_schema={
            "type": "object",
            "required": ["account_id"],
            "properties": {
                "account_id": {"type": "string"},
                "regions": {"type": "array", "items": {"type": "string"}},
                "services": {"type": "array", "items": {"type": "string"}},
            },
        },
        arg_validators={
            "account_id": ArgValidator.validate_aws_account,
        },
        output_schema={
            "type": "object",
            "properties": {
                "resources": {"type": "array"},
                "summary": {"type": "object"},
            },
        },
        timeout_sec=600,
        allowlist_fields=["account_id", "regions", "services"],
        build_runner_input=_build_aws_inventory_input,
    )

    # AWS IAM Review - Read-only, reviewer approval
    COMMAND_CONTRACTS["aws.iam_review"] = CommandContract(
        command_id="aws.iam_review",
        name="AWS IAM Review",
        version="1.0.0",
        description="Review IAM users, roles, and policies for misconfigurations.",
        category=CommandCategory.CLOUD_CONFIG,
        approval_tier=ApprovalTier.B,
        runner_type=RunnerType.AWS_SDK,
        input_schema={
            "type": "object",
            "required": ["account_id"],
            "properties": {
                "account_id": {"type": "string"},
                "include_policies": {"type": "boolean"},
                "include_roles": {"type": "boolean"},
            },
        },
        arg_validators={
            "account_id": ArgValidator.validate_aws_account,
        },
        output_schema={
            "type": "object",
            "properties": {
                "users": {"type": "array"},
                "roles": {"type": "array"},
                "policies": {"type": "array"},
                "findings": {"type": "array"},
            },
        },
        timeout_sec=600,
        allowlist_fields=["account_id"],
        build_runner_input=_build_aws_iam_review_input,
    )

    # AWS S3 Public Access Check
    COMMAND_CONTRACTS["aws.s3_public_access_check"] = CommandContract(
        command_id="aws.s3_public_access_check",
        name="AWS S3 Public Access Check",
        version="1.0.0",
        description="Check S3 buckets for public access misconfigurations.",
        category=CommandCategory.CLOUD_CONFIG,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.AWS_SDK,
        input_schema={
            "type": "object",
            "required": ["account_id"],
            "properties": {
                "account_id": {"type": "string"},
                "regions": {"type": "array", "items": {"type": "string"}},
            },
        },
        arg_validators={
            "account_id": ArgValidator.validate_aws_account,
        },
        output_schema={
            "type": "object",
            "properties": {
                "buckets": {"type": "array"},
                "public_buckets": {"type": "array"},
                "findings": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["account_id", "regions"],
        build_runner_input=_build_aws_s3_access_check_input,
    )

    # AWS Security Group Review
    COMMAND_CONTRACTS["aws.security_group_review"] = CommandContract(
        command_id="aws.security_group_review",
        name="AWS Security Group Review",
        version="1.0.0",
        description="Review security groups for overly permissive rules.",
        category=CommandCategory.CLOUD_CONFIG,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.AWS_SDK,
        input_schema={
            "type": "object",
            "required": ["account_id"],
            "properties": {
                "account_id": {"type": "string"},
                "regions": {"type": "array", "items": {"type": "string"}},
            },
        },
        arg_validators={
            "account_id": ArgValidator.validate_aws_account,
        },
        output_schema={
            "type": "object",
            "properties": {
                "security_groups": {"type": "array"},
                "findings": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["account_id", "regions"],
        build_runner_input=_build_aws_security_group_review_input,
    )

    # AWS CloudTrail Check
    COMMAND_CONTRACTS["aws.cloudtrail_check"] = CommandContract(
        command_id="aws.cloudtrail_check",
        name="AWS CloudTrail Check",
        version="1.0.0",
        description="Check CloudTrail configuration for logging gaps.",
        category=CommandCategory.CLOUD_CONFIG,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.AWS_SDK,
        input_schema={
            "type": "object",
            "required": ["account_id"],
            "properties": {
                "account_id": {"type": "string"},
                "regions": {"type": "array", "items": {"type": "string"}},
            },
        },
        arg_validators={
            "account_id": ArgValidator.validate_aws_account,
        },
        output_schema={
            "type": "object",
            "properties": {
                "trails": {"type": "array"},
                "findings": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["account_id", "regions"],
        build_runner_input=_build_aws_cloudtrail_check_input,
    )


def _register_browser_commands():
    """Register browser-related commands."""

    COMMAND_CONTRACTS["browser.explore"] = CommandContract(
        command_id="browser.explore",
        name="Browser Explorer",
        version="1.0.0",
        description="Explore web application using browser automation.",
        category=CommandCategory.BROWSER,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.BROWSER,
        input_schema={
            "type": "object",
            "required": ["start_url"],
            "properties": {
                "start_url": {"type": "string"},
                "auth_context_id": {"type": "string"},
                "max_pages": {"type": "integer", "minimum": 1, "maximum": 100},
            },
        },
        arg_validators={
            "start_url": ArgValidator.validate_url,
        },
        output_schema={
            "type": "object",
            "properties": {
                "pages_visited": {"type": "array"},
                "forms_found": {"type": "array"},
                "interactions": {"type": "array"},
                "artifacts": {"type": "array"},
            },
        },
        timeout_sec=600,
        allowlist_fields=["start_url"],
        build_runner_input=lambda p: {
            "command": "browser.explore",
            "target": p["start_url"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["browser.auth_test"] = CommandContract(
        command_id="browser.auth_test",
        name="Browser Auth Test",
        version="1.0.0",
        description="Test authentication flows using browser automation.",
        category=CommandCategory.AUTH,
        approval_tier=ApprovalTier.B,
        runner_type=RunnerType.BROWSER,
        input_schema={
            "type": "object",
            "required": ["login_url"],
            "properties": {
                "login_url": {"type": "string"},
                "auth_context_id": {"type": "string"},
                "test_cases": {"type": "array"},
            },
        },
        arg_validators={
            "login_url": ArgValidator.validate_url,
        },
        output_schema={
            "type": "object",
            "properties": {
                "test_results": {"type": "array"},
                "session_analysis": {"type": "object"},
                "artifacts": {"type": "array"},
            },
        },
        timeout_sec=300,
        allowlist_fields=["login_url"],
        build_runner_input=lambda p: {
            "command": "browser.auth_test",
            "target": p["login_url"],
            "arguments": p,
        },
    )


def _register_advanced_vuln_commands():
    """Register advanced vulnerability scanning commands (v14)."""

    COMMAND_CONTRACTS["vuln.xss"] = CommandContract(
        command_id="vuln.xss",
        name="XSS Scanner",
        version="1.0.0",
        description="Scan for reflected and stored XSS vulnerabilities using dalfox.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.B,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "URL to scan for XSS"},
            },
        },
        arg_validators={"target": ArgValidator.validate_url},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "vuln.xss",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["vuln.cmdi"] = CommandContract(
        command_id="vuln.cmdi",
        name="Command Injection Tester",
        version="1.0.0",
        description="Test for OS command injection vulnerabilities using commix.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.C,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={"target": ArgValidator.validate_url},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "vuln.cmdi",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["vuln.crlf"] = CommandContract(
        command_id="vuln.crlf",
        name="CRLF Injection Scanner",
        version="1.0.0",
        description="Scan for CRLF injection / HTTP response splitting.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.B,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string"},
            },
        },
        arg_validators={"target": ArgValidator.validate_url},
        timeout_sec=300,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "vuln.crlf",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["vuln.jwt"] = CommandContract(
        command_id="vuln.jwt",
        name="JWT Attack Tester",
        version="1.0.0",
        description="Test JWT tokens for known attack vectors (none alg, key confusion, etc).",
        category=CommandCategory.AUTH,
        approval_tier=ApprovalTier.B,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["token"],
            "properties": {
                "token": {"type": "string", "description": "JWT token to test"},
                "target_url": {"type": "string"},
            },
        },
        arg_validators={},
        timeout_sec=300,
        allowlist_fields=["target_url"],
        build_runner_input=lambda p: {
            "command": "vuln.jwt",
            "target": p.get("target_url", "jwt-token"),
            "arguments": p,
        },
    )


def _register_sast_commands():
    """Register SAST / code analysis commands (v14)."""

    COMMAND_CONTRACTS["sast.semgrep"] = CommandContract(
        command_id="sast.semgrep",
        name="Semgrep SAST Scanner",
        version="1.0.0",
        description="Static analysis scan for code-level vulnerabilities (if source accessible).",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "Directory or repo URL to scan"},
                "config": {"type": "string", "description": "Semgrep config (default: auto)"},
            },
        },
        arg_validators={},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "sast.semgrep",
            "target": p["target"],
            "arguments": p,
        },
    )


    COMMAND_CONTRACTS["sast.bandit"] = CommandContract(
        command_id="sast.bandit",
        name="Bandit Python SAST Scanner",
        version="1.0.0",
        description="Python-specific static analysis: SQL injection, subprocess injection, hardcoded secrets, weak crypto.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "Directory with Python source code to scan"},
                "tests": {"type": "string", "description": "Comma-separated Bandit test IDs (e.g., B601,B602)"},
                "exclude": {"type": "string", "description": "Comma-separated directories to exclude"},
            },
        },
        arg_validators={},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "sast.bandit",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_secret_detection_commands():
    """Register secret detection commands (v14)."""

    COMMAND_CONTRACTS["secret.trufflehog"] = CommandContract(
        command_id="secret.trufflehog",
        name="TruffleHog Secret Scanner",
        version="1.0.0",
        description="Scan for leaked secrets, API keys, and credentials.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "URL, repo, or filesystem path to scan"},
                "scan_type": {"type": "string", "description": "git, filesystem, or s3"},
            },
        },
        arg_validators={},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "secret.trufflehog",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["secret.js_secrets"] = CommandContract(
        command_id="secret.js_secrets",
        name="JS Secret Finder",
        version="1.0.0",
        description="Extract secrets, API keys, and tokens from JavaScript files.",
        category=CommandCategory.WEB_RECON,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "URL of JS file to scan"},
            },
        },
        arg_validators={"target": ArgValidator.validate_url},
        timeout_sec=120,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "secret.js_secrets",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_supply_chain_commands():
    """Register supply chain / dependency scanning commands (v14)."""

    COMMAND_CONTRACTS["supply_chain.trivy"] = CommandContract(
        command_id="supply_chain.trivy",
        name="Trivy Supply Chain Scanner",
        version="1.0.0",
        description="Scan for vulnerable dependencies and container misconfigurations.",
        category=CommandCategory.WEB_SCAN,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "Filesystem path, image, or repo to scan"},
                "scan_type": {"type": "string", "description": "fs, image, or repo"},
            },
        },
        arg_validators={},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "supply_chain.trivy",
            "target": p["target"],
            "arguments": p,
        },
    )


def _register_api_brute_commands():
    """Register API brute-forcing and JS endpoint extraction commands (v14)."""

    COMMAND_CONTRACTS["api.route_brute"] = CommandContract(
        command_id="api.route_brute",
        name="API Route Brute-Forcer",
        version="1.0.0",
        description="Brute-force API routes using kiterunner wordlists.",
        category=CommandCategory.API_DISCOVERY,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "Base URL to brute-force API routes"},
            },
        },
        arg_validators={"target": ArgValidator.validate_url},
        timeout_sec=600,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "api.route_brute",
            "target": p["target"],
            "arguments": p,
        },
    )

    COMMAND_CONTRACTS["web.js_endpoints"] = CommandContract(
        command_id="web.js_endpoints",
        name="JS Endpoint Extractor",
        version="1.0.0",
        description="Extract API endpoints and paths from JavaScript files.",
        category=CommandCategory.WEB_RECON,
        approval_tier=ApprovalTier.A,
        runner_type=RunnerType.CLI,
        input_schema={
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"type": "string", "description": "URL of JS file to extract endpoints from"},
            },
        },
        arg_validators={"target": ArgValidator.validate_url},
        timeout_sec=120,
        allowlist_fields=["target"],
        build_runner_input=lambda p: {
            "command": "web.js_endpoints",
            "target": p["target"],
            "arguments": p,
        },
    )


# Register all commands on module load
_register_web_commands()
_register_web_scan_commands()
_register_dns_commands()
_register_network_commands()
_register_ssl_commands()
_register_vuln_commands()
_register_api_commands()
_register_cloud_commands()
_register_browser_commands()
_register_advanced_vuln_commands()
_register_sast_commands()
_register_secret_detection_commands()
_register_supply_chain_commands()
_register_api_brute_commands()


# =============================================================================
# REGISTRY FUNCTIONS
# =============================================================================

def get_command(command_id: str) -> Optional[CommandContract]:
    """Get command contract by ID."""
    return COMMAND_CONTRACTS.get(command_id)


def list_commands(
    category: Optional[CommandCategory] = None,
    approval_tier: Optional[ApprovalTier] = None,
) -> List[CommandContract]:
    """List commands with optional filtering."""
    commands = list(COMMAND_CONTRACTS.values())

    if category:
        commands = [c for c in commands if c.category == category]

    if approval_tier:
        commands = [c for c in commands if c.approval_tier == approval_tier]

    return commands


def infer_target_kind(target: str) -> str:
    """
    Infer target kind for compatibility checks.

    Returns one of: url, domain, ip, service, unknown.
    """
    value = str(target or "").strip()
    if not value:
        return "unknown"

    if value.startswith(("http://", "https://")):
        return "url"

    # CLI command IDs (vuln.xss, api.fuzz, web.dast_scan) look like domains
    # to the regex but are tool identifiers — never treat as network targets.
    _CMD_PREFIXES = {"web", "vuln", "dns", "api", "network", "recon", "crypto",
                     "auth", "cloud", "container", "misc", "ssl"}
    if "." in value and value.split(".")[0] in _CMD_PREFIXES:
        return "unknown"

    host = value.split("/", 1)[0]
    if ":" in host and host.count(":") == 1:
        maybe_host, maybe_port = host.rsplit(":", 1)
        if maybe_port.isdigit():
            host = maybe_host
            try:
                ipaddress.ip_address(host)
                return "service"
            except ValueError:
                if ArgValidator.DOMAIN_PATTERN.match(host):
                    return "service"

    try:
        ipaddress.ip_address(host)
        return "ip"
    except ValueError:
        pass

    if ArgValidator.DOMAIN_PATTERN.match(host):
        return "domain"
    return "unknown"


def _extract_host_from_target(target: str) -> str:
    value = str(target or "").strip()
    if not value:
        return ""
    if value.startswith(("http://", "https://")):
        try:
            return (urlparse(value).hostname or "").strip()
        except Exception:
            return ""
    host = value.split("/", 1)[0]
    if ":" in host and host.count(":") == 1:
        maybe_host, maybe_port = host.rsplit(":", 1)
        if maybe_port.isdigit():
            return maybe_host.strip()
    return host.strip()


def normalize_target_for_command(command_id: str, payload: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
    """
    Normalize target shape for command/tool compatibility.

    Returns:
      (ok, normalized_payload, reason)
    """
    normalized = dict(payload or {})
    target = str(
        normalized.get("target")
        or normalized.get("base_url")
        or normalized.get("url")
        or normalized.get("domain")
        or ""
    ).strip()
    if not target:
        return True, normalized, "no_target"

    kind = infer_target_kind(target)
    host = _extract_host_from_target(target)

    if command_id.startswith("dns."):
        if kind in {"url", "service"} and host:
            normalized["target"] = host
            normalized.setdefault("domain", host)
            return True, normalized, "normalized_to_domain"
        if kind == "domain":
            normalized["target"] = target
            normalized.setdefault("domain", target)
            return True, normalized, "domain_ok"
        if kind == "ip":
            return False, normalized, "dns_command_requires_domain_not_ip"
        return False, normalized, "dns_command_target_invalid"

    if command_id.startswith(("network.", "ssl.")):
        if kind in {"url", "service"} and host:
            normalized["target"] = host
            return True, normalized, "normalized_to_host"
        if kind in {"domain", "ip"}:
            normalized["target"] = target
            return True, normalized, "host_ok"
        return False, normalized, "network_command_target_invalid"

    if command_id.startswith(("web.", "vuln.", "api.", "browser.")):
        if kind == "url":
            normalized["target"] = target
            normalized.setdefault("base_url", target)
            normalized.setdefault("url", target)
            return True, normalized, "url_ok"
        if kind == "domain":
            url = f"https://{target}"
            normalized["target"] = url
            normalized.setdefault("base_url", url)
            normalized.setdefault("url", url)
            return True, normalized, "domain_promoted_to_url"
        if kind == "ip":
            url = f"http://{target}"
            normalized["target"] = url
            normalized.setdefault("base_url", url)
            normalized.setdefault("url", url)
            return True, normalized, "ip_promoted_to_url"
        if kind == "service":
            url = f"http://{target}"
            normalized["target"] = url
            normalized.setdefault("base_url", url)
            normalized.setdefault("url", url)
            return True, normalized, "service_promoted_to_url"
        return False, normalized, "web_command_target_invalid"

    return True, normalized, "no_normalization_rule"


def validate_command_input(command_id: str, payload: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate input for a command."""
    contract = get_command(command_id)
    if not contract:
        return False, f"Unknown command: {command_id}"

    return contract.validate_input(payload)


def build_runner_input(command_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build runner input from validated payload."""
    contract = get_command(command_id)
    if not contract:
        raise ValueError(f"Unknown command: {command_id}")

    if not contract.build_runner_input:
        raise ValueError(f"Command {command_id} has no runner input builder")

    return contract.build_runner_input(payload)


def get_commands_by_category() -> Dict[CommandCategory, List[CommandContract]]:
    """Get all commands grouped by category."""
    result: Dict[CommandCategory, List[CommandContract]] = {}

    for contract in COMMAND_CONTRACTS.values():
        if contract.category not in result:
            result[contract.category] = []
        result[contract.category].append(contract)

    return result


# =============================================================================
# SCOPE VALIDATION
# =============================================================================

def validate_scope_for_command(
    command_id: str,
    payload: Dict[str, Any],
    allowed_domains: List[str],
    allowed_cidrs: List[str],
    allowed_cloud_accounts: List[str],
) -> Tuple[bool, str]:
    """
    Validate command payload against scope policy.

    Returns:
        Tuple of (is_allowed, reason)
    """
    contract = get_command(command_id)
    if not contract:
        return False, f"Unknown command: {command_id}"

    for field in contract.allowlist_fields:
        value = payload.get(field)
        if not value:
            continue

        # Check based on field type
        if field in ["base_url", "start_url", "login_url", "source_url", "target", "url"]:
            # URL or domain - extract domain and check
            from urllib.parse import urlparse
            try:
                if value.startswith("http://") or value.startswith("https://"):
                    parsed = urlparse(value)
                    domain = parsed.hostname
                else:
                    # Treat as bare domain
                    domain = value.split(":")[0]  # Remove port if present
                if not _is_domain_allowed(domain, allowed_domains):
                    return False, f"Domain {domain} not in scope"
            except Exception:
                return False, f"Invalid target: {value}"

        elif field == "account_id":
            # AWS account ID
            if value not in allowed_cloud_accounts:
                return False, f"AWS account {value} not in scope"

        elif field in ["regions", "services"]:
            # These are validated by scope policy separately
            pass

    return True, "ok"


def _is_domain_allowed(domain: str, allowed_domains: List[str]) -> bool:
    """Check if domain is in allowed list."""
    if not domain:
        return False

    domain = domain.lower()

    for pattern in allowed_domains:
        pattern = pattern.lower()
        if pattern.startswith("*."):
            # Wildcard match
            suffix = pattern[1:]  # Keep the dot
            if domain.endswith(suffix) or domain == pattern[2:]:
                return True
        else:
            if domain == pattern:
                return True

    return False
