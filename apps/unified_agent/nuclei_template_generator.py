"""NucleiTemplateGenerator — auto-generates nuclei YAML templates from validated findings.

Each validated vulnerability finding is transformed into a reusable nuclei v3
detector template.  Templates are uploaded to S3 and can be downloaded into
nuclei runs for regression testing and cross-target detection.

Feature flag: VEXT_NUCLEI_TEMPLATE_GEN_ENABLED (default "false").
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, quote

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature flag
# ---------------------------------------------------------------------------
TEMPLATE_GEN_ENABLED = os.getenv("VEXT_NUCLEI_TEMPLATE_GEN_ENABLED", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Vuln-type configuration
# ---------------------------------------------------------------------------
VULN_TYPE_TAGS: Dict[str, List[str]] = {
    "sqli": ["sqli", "injection", "database"],
    "xss": ["xss", "injection", "browser"],
    "ssrf": ["ssrf", "server-side"],
    "ssti": ["ssti", "injection", "template"],
    "lfi": ["lfi", "file-inclusion", "traversal"],
    "rfi": ["rfi", "file-inclusion", "remote"],
    "open_redirect": ["redirect", "open-redirect"],
    "idor": ["idor", "broken-access-control", "authorization"],
    "auth_bypass": ["auth-bypass", "authentication"],
    "info_disclosure": ["info-disclosure", "exposure"],
}

# Default error signatures per vuln type (used when finding lacks explicit matchers)
VULN_TYPE_SIGNATURES: Dict[str, List[str]] = {
    "sqli": [
        "error in your SQL syntax",
        "mysql_fetch",
        "ORA-01756",
        "SQLite3::query",
        "pg_query",
        "unclosed quotation mark",
        "SQLSTATE",
    ],
    "xss": [
        "<script>alert(",
        "onerror=",
        "javascript:",
        "<img src=x onerror=",
    ],
    "ssrf": [
        "internal server",
        "connection refused",
        "169.254.169.254",
        "metadata.google.internal",
    ],
    "ssti": [
        "TemplateSyntaxError",
        "jinja2.exceptions",
        "Twig_Error",
        "49",  # 7*7 canary
    ],
    "lfi": [
        "root:x:0:0",
        "[boot loader]",
        "\\[extensions\\]",
        "passwd",
    ],
    "rfi": [
        "remote file inclusion",
        "allow_url_include",
    ],
    "open_redirect": [],
    "idor": [],
    "auth_bypass": [],
    "info_disclosure": [
        "stack trace",
        "Traceback (most recent call last)",
        "at java.",
        "PHPSESSID",
    ],
}

# Severity mapping for nuclei templates
SEVERITY_MAP = {
    "critical": "critical",
    "high": "high",
    "medium": "medium",
    "low": "low",
    "info": "info",
    "informational": "info",
}

# ---------------------------------------------------------------------------
# Template ID generation
# ---------------------------------------------------------------------------

def generate_template_id(finding: Dict[str, Any]) -> str:
    """Generate a deterministic, unique template ID from a finding.

    Format: ``vext-auto-{vuln_type}-{hash8}``

    The hash is derived from the finding title, vuln_type, and request path
    so the same logical finding always maps to the same template ID.
    """
    vuln_type = _normalise_vuln_type(finding.get("vuln_type", "generic"))
    parts = [
        finding.get("title", ""),
        vuln_type,
        finding.get("request_path", finding.get("url", "")),
    ]
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()[:8]
    return f"vext-auto-{vuln_type}-{digest}"


# ---------------------------------------------------------------------------
# Template generation
# ---------------------------------------------------------------------------

def generate_template(finding: Dict[str, Any]) -> str:
    """Generate a nuclei v3 YAML template from a validated finding.

    Args:
        finding: Dict containing at minimum ``title``, ``vuln_type``, and
            ``severity``.  Optional keys: ``http_request``, ``http_response``,
            ``matchers``, ``url``, ``request_path``, ``request_method``,
            ``request_headers``, ``request_body``, ``description``,
            ``reference``.

    Returns:
        A string containing the complete nuclei YAML template.
    """
    template_id = generate_template_id(finding)
    vuln_type = _normalise_vuln_type(finding.get("vuln_type", "generic"))
    severity = SEVERITY_MAP.get(
        str(finding.get("severity", "medium")).lower(), "medium"
    )

    # --- info block ---
    title = finding.get("title", "Auto-detected vulnerability")
    tags = ["auto-generated", "vext"] + VULN_TYPE_TAGS.get(vuln_type, [vuln_type])
    info: Dict[str, Any] = {
        "name": f"{title} (auto-detected)",
        "author": "vext-auto",
        "severity": severity,
        "description": finding.get(
            "description",
            f"Auto-generated template from validated {vuln_type} finding.",
        ),
        "tags": ",".join(tags),
    }
    reference = finding.get("reference")
    if reference:
        info["reference"] = reference if isinstance(reference, list) else [reference]

    # --- HTTP request block ---
    method = str(finding.get("request_method", "GET")).upper()
    path = _extract_path(finding)
    request_block: Dict[str, Any] = {"method": method}

    # Path
    request_block["path"] = [f"{{{{BaseURL}}}}{path}"]

    # Headers
    headers = finding.get("request_headers")
    if headers and isinstance(headers, dict):
        # Strip host/content-length — nuclei manages those
        sanitised = {
            k: v
            for k, v in headers.items()
            if k.lower() not in ("host", "content-length")
        }
        if sanitised:
            request_block["headers"] = sanitised

    # Body
    body = finding.get("request_body")
    if body and method in ("POST", "PUT", "PATCH"):
        request_block["body"] = body

    # --- Matchers ---
    matchers = _build_matchers(finding, vuln_type)
    if len(matchers) > 1:
        request_block["matchers-condition"] = "and"
    request_block["matchers"] = matchers

    # --- Assemble ---
    template: Dict[str, Any] = {
        "id": template_id,
        "info": info,
        "http": [request_block],
    }

    # PyYAML doesn't preserve key order by default; use a custom dumper
    yaml_str = yaml.dump(
        template,
        Dumper=_OrderedDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        width=120,
    )
    return yaml_str


# ---------------------------------------------------------------------------
# Template validation
# ---------------------------------------------------------------------------

def validate_template(template_yaml: str) -> bool:
    """Basic validation that a YAML string is a plausible nuclei template.

    Checks:
    - Valid YAML
    - Contains required top-level keys (``id``, ``info``, ``http``)
    - ``info`` contains ``name``, ``author``, ``severity``
    - At least one matcher defined

    Returns:
        True if template passes basic validation.
    """
    try:
        doc = yaml.safe_load(template_yaml)
    except yaml.YAMLError as exc:
        logger.warning("Template YAML parse error: %s", exc)
        return False

    if not isinstance(doc, dict):
        logger.warning("Template is not a YAML mapping")
        return False

    # Top-level keys
    for key in ("id", "info", "http"):
        if key not in doc:
            logger.warning("Template missing required key: %s", key)
            return False

    # Info block
    info = doc["info"]
    if not isinstance(info, dict):
        return False
    for key in ("name", "author", "severity"):
        if key not in info:
            logger.warning("Template info missing required key: %s", key)
            return False

    # Severity must be valid
    if info["severity"] not in ("critical", "high", "medium", "low", "info"):
        logger.warning("Template has invalid severity: %s", info["severity"])
        return False

    # HTTP block must have at least one request with matchers
    http_blocks = doc["http"]
    if not isinstance(http_blocks, list) or len(http_blocks) == 0:
        logger.warning("Template has no HTTP request blocks")
        return False

    for block in http_blocks:
        if not isinstance(block, dict):
            continue
        if "matchers" not in block or not block["matchers"]:
            logger.warning("Template HTTP block has no matchers")
            return False

    return True


# ---------------------------------------------------------------------------
# S3 upload / download
# ---------------------------------------------------------------------------

async def upload_template_to_s3(
    template_yaml: str,
    template_id: str,
    s3_bucket: str,
    s3_prefix: str = "nuclei-templates/custom",
) -> str:
    """Upload a generated nuclei template to S3.

    Args:
        template_yaml: The rendered YAML template string.
        template_id: Unique template identifier (used as filename).
        s3_bucket: Target S3 bucket name.
        s3_prefix: Key prefix inside the bucket.

    Returns:
        The full S3 key where the template was stored.
    """
    import aiobotocore.session  # type: ignore[import-untyped]

    s3_key = f"{s3_prefix}/{template_id}.yaml"

    session = aiobotocore.session.get_session()
    async with session.create_client("s3", region_name="us-east-1") as client:
        await client.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=template_yaml.encode("utf-8"),
            ContentType="application/x-yaml",
        )

    logger.info("Uploaded nuclei template to s3://%s/%s", s3_bucket, s3_key)
    return s3_key


async def download_custom_templates(
    s3_bucket: str,
    s3_prefix: str = "nuclei-templates/custom",
    local_dir: str = "/tmp/nuclei-custom-templates",
) -> int:
    """Download all custom nuclei templates from S3 to a local directory.

    Args:
        s3_bucket: Source S3 bucket.
        s3_prefix: Key prefix to list.
        local_dir: Local directory to write template files into.

    Returns:
        Number of templates downloaded.
    """
    import aiobotocore.session  # type: ignore[import-untyped]

    local_path = Path(local_dir)
    local_path.mkdir(parents=True, exist_ok=True)

    session = aiobotocore.session.get_session()
    count = 0

    async with session.create_client("s3", region_name="us-east-1") as client:
        paginator = client.get_paginator("list_objects_v2")
        async for page in paginator.paginate(Bucket=s3_bucket, Prefix=s3_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith(".yaml"):
                    continue

                filename = key.rsplit("/", 1)[-1]
                resp = await client.get_object(Bucket=s3_bucket, Key=key)
                body = await resp["Body"].read()

                dest = local_path / filename
                dest.write_bytes(body)
                count += 1

    logger.info(
        "Downloaded %d custom nuclei templates from s3://%s/%s to %s",
        count,
        s3_bucket,
        s3_prefix,
        local_dir,
    )
    return count


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise_vuln_type(raw: str) -> str:
    """Normalise a vulnerability type string to a canonical slug."""
    slug = raw.lower().strip().replace(" ", "_").replace("-", "_")
    # Map common aliases
    aliases = {
        "sql_injection": "sqli",
        "cross_site_scripting": "xss",
        "reflected_xss": "xss",
        "stored_xss": "xss",
        "dom_xss": "xss",
        "server_side_request_forgery": "ssrf",
        "server_side_template_injection": "ssti",
        "local_file_inclusion": "lfi",
        "remote_file_inclusion": "rfi",
        "path_traversal": "lfi",
        "directory_traversal": "lfi",
        "information_disclosure": "info_disclosure",
        "broken_authentication": "auth_bypass",
        "insecure_direct_object_reference": "idor",
    }
    return aliases.get(slug, slug)


def _extract_path(finding: Dict[str, Any]) -> str:
    """Extract the request path (with query string) from a finding dict."""
    # Prefer explicit request_path
    path = finding.get("request_path")
    if path:
        return path if path.startswith("/") else f"/{path}"

    # Fall back to parsing the URL
    url = finding.get("url", "")
    if url:
        parsed = urlparse(url)
        result = parsed.path or "/"
        if parsed.query:
            result = f"{result}?{parsed.query}"
        return result

    # Try to extract from raw HTTP request
    raw_request = finding.get("http_request", "")
    if raw_request:
        match = re.match(r"(?:GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(\S+)", raw_request)
        if match:
            return match.group(1)

    return "/"


def _build_matchers(finding: Dict[str, Any], vuln_type: str) -> List[Dict[str, Any]]:
    """Build nuclei matcher blocks from finding evidence.

    Strategy:
    1. Use explicit matchers from the finding if provided.
    2. Derive matchers from the HTTP response and vuln type signatures.
    3. Always try to produce at least 2 matchers to reduce false positives.
    """
    matchers: List[Dict[str, Any]] = []

    # --- Explicit matchers from finding ---
    explicit = finding.get("matchers")
    if explicit and isinstance(explicit, list):
        for m in explicit:
            if isinstance(m, dict) and "type" in m:
                matchers.append(m)
        if matchers:
            return matchers

    # --- Status code matcher ---
    status_code = finding.get("response_status_code") or finding.get("status_code")
    if status_code:
        matchers.append({
            "type": "status",
            "status": [int(status_code)],
        })

    # --- Derive word matchers from response body ---
    response_body = finding.get("http_response", "") or finding.get("response_body", "")
    matched_words = _extract_evidence_words(response_body, vuln_type)
    if matched_words:
        matchers.append({
            "type": "word",
            "part": "body",
            "words": matched_words,
        })

    # --- Redirect matcher for open_redirect ---
    if vuln_type == "open_redirect":
        redirect_url = finding.get("redirect_url", "")
        if redirect_url:
            matchers.append({
                "type": "regex",
                "part": "header",
                "regex": [
                    f"(?i)location:\\s*{re.escape(redirect_url)}"
                ],
            })
        elif not matchers:
            # Fallback: check for 3xx status
            matchers.append({
                "type": "status",
                "status": [301, 302, 303, 307, 308],
            })

    # --- Header matchers for SSRF ---
    if vuln_type == "ssrf":
        response_headers = finding.get("response_headers", {})
        if isinstance(response_headers, dict):
            for hdr, val in response_headers.items():
                if any(sig in str(val).lower() for sig in ("internal", "127.0.0.1", "localhost")):
                    matchers.append({
                        "type": "word",
                        "part": "header",
                        "words": [str(val)],
                    })
                    break

    # --- Fallback: use vuln type default signatures ---
    if not any(m.get("type") == "word" for m in matchers):
        defaults = VULN_TYPE_SIGNATURES.get(vuln_type, [])
        if defaults:
            # Pick up to 3 most distinctive signatures
            matchers.append({
                "type": "word",
                "part": "body",
                "words": defaults[:3],
                "condition": "or",
            })

    # --- Ensure at least one matcher ---
    if not matchers:
        matchers.append({
            "type": "status",
            "status": [200],
        })
        logger.warning(
            "No strong matchers derived for template; falling back to status 200 only"
        )

    return matchers


def _extract_evidence_words(response_body: str, vuln_type: str) -> List[str]:
    """Extract distinctive evidence words from an HTTP response body.

    Matches known vuln-type signatures against the response and returns
    those that are present.  Returns at most 5 words to keep templates tight.
    """
    if not response_body:
        return []

    body_lower = response_body.lower()
    signatures = VULN_TYPE_SIGNATURES.get(vuln_type, [])
    found: List[str] = []

    for sig in signatures:
        if sig.lower() in body_lower:
            found.append(sig)
        if len(found) >= 5:
            break

    return found


# ---------------------------------------------------------------------------
# Custom YAML dumper for ordered output
# ---------------------------------------------------------------------------

class _OrderedDumper(yaml.SafeDumper):
    """YAML dumper that preserves dict insertion order."""
    pass


def _dict_representer(dumper: yaml.Dumper, data: dict) -> Any:
    return dumper.represent_mapping("tag:yaml.org,2002:map", data.items())


_OrderedDumper.add_representer(dict, _dict_representer)
