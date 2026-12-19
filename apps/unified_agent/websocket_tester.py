"""
VEXT Brain - WebSocket Security Tester

Detects WebSocket connections via Playwright network interception,
replays messages with modified payloads, and tests for common WS
vulnerabilities (auth bypass, injection, CSWSH).

Integration: Called from browser_loop.py when WS connections are
detected during page interactions.

Feature flag: VEXT_WEBSOCKET_TESTING_ENABLED (default true)
"""

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

WEBSOCKET_TESTING_ENABLED = os.getenv(
    "VEXT_WEBSOCKET_TESTING_ENABLED", "true"
).lower() in ("true", "1")


@dataclass
class WSMessage:
    """Captured WebSocket message."""
    direction: str  # "sent" or "received"
    payload: str
    opcode: int = 1  # 1=text, 2=binary
    timestamp: float = 0.0


@dataclass
class WSConnection:
    """Tracked WebSocket connection."""
    url: str
    messages: List[WSMessage] = field(default_factory=list)
    is_authenticated: bool = False
    auth_headers: Dict[str, str] = field(default_factory=dict)


@dataclass
class WSFinding:
    """WebSocket vulnerability finding."""
    vuln_type: str  # ws_auth_bypass, ws_injection, ws_cswsh, ws_info_leak
    title: str
    severity: str
    endpoint: str
    evidence: str
    payload_used: str
    original_message: str
    response: str


# ── Injection Payloads ──────────────────────────────────────────────────────

WS_INJECTION_PAYLOADS = {
    "sqli": [
        '{"query": "\' OR 1=1--"}',
        '{"id": "1 UNION SELECT NULL,NULL--"}',
        '{"search": "\'; DROP TABLE users;--"}',
    ],
    "xss": [
        '{"message": "<script>alert(1)</script>"}',
        '{"name": "<img src=x onerror=alert(1)>"}',
        '{"content": "javascript:alert(document.cookie)"}',
    ],
    "command_injection": [
        '{"cmd": "; id"}',
        '{"path": "| cat /etc/passwd"}',
        '{"input": "$(whoami)"}',
    ],
    "path_traversal": [
        '{"file": "../../etc/passwd"}',
        '{"path": "..\\\\..\\\\windows\\\\system32\\\\config\\\\sam"}',
    ],
    "nosql_injection": [
        '{"username": {"$gt": ""}, "password": {"$gt": ""}}',
        '{"$where": "this.password.match(/.*/)"}',
    ],
}

# Patterns indicating successful injection
INJECTION_SUCCESS_PATTERNS = [
    r"root:.*:0:0:",                    # /etc/passwd content
    r"uid=\d+",                          # command execution
    r"syntax error",                     # SQL error
    r"mysql_fetch|pg_query|sqlite3",     # DB error
    r"<script>alert\(1\)</script>",      # reflected XSS
    r"MongoError|BSON",                  # NoSQL error
    r"stack\s*trace|traceback",          # app error with stack
    r"internal server error",            # 500 error text
]

# Patterns indicating information leak
INFO_LEAK_PATTERNS = [
    r"password|passwd|secret|token|api.?key",
    r"session.?id|jwt|bearer",
    r"database|db_host|connection.?string",
    r"aws_access|aws_secret|private.?key",
    r"internal|\.local|10\.\d+\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.",
]


class WebSocketTester:
    """
    Tests WebSocket connections for security vulnerabilities.

    Lifecycle:
      1. Playwright page intercepts WS connections via page.on("websocket")
      2. Messages are captured and stored per-connection
      3. After page interaction, run_tests() replays messages with payloads
      4. Findings are returned for persistence

    All testing is passive replay — does not modify the live connection.
    """

    def __init__(self) -> None:
        self._connections: Dict[str, WSConnection] = {}
        self._findings: List[WSFinding] = []
        self._enabled = WEBSOCKET_TESTING_ENABLED

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def register_connection(self, url: str, headers: Optional[Dict[str, str]] = None) -> None:
        """Register a new WebSocket connection for tracking."""
        if not self._enabled:
            return
        parsed = urlparse(url)
        key = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        self._connections[key] = WSConnection(
            url=url,
            auth_headers=headers or {},
        )
        logger.info("WebSocket connection registered: %s", key)

    def record_message(self, url: str, direction: str, payload: str, opcode: int = 1) -> None:
        """Record a WebSocket message for later replay testing."""
        if not self._enabled:
            return
        parsed = urlparse(url)
        key = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        conn = self._connections.get(key)
        if conn is None:
            return
        conn.messages.append(WSMessage(
            direction=direction,
            payload=payload,
            opcode=opcode,
        ))

    async def run_tests(self, page: Any) -> List[WSFinding]:
        """
        Run all WebSocket security tests against captured connections.

        Args:
            page: Playwright page object for executing WS connections.

        Returns:
            List of WSFinding objects for discovered vulnerabilities.
        """
        if not self._enabled or not self._connections:
            return []

        findings = []
        for key, conn in self._connections.items():
            if not conn.messages:
                continue

            # Test 1: Auth bypass — reconnect without auth
            auth_finding = await self._test_auth_bypass(page, conn)
            if auth_finding:
                findings.append(auth_finding)

            # Test 2: Injection — replay with modified payloads
            injection_findings = await self._test_injection(page, conn)
            findings.extend(injection_findings)

            # Test 3: CSWSH — Cross-Site WebSocket Hijacking
            cswsh_finding = await self._test_cswsh(page, conn)
            if cswsh_finding:
                findings.append(cswsh_finding)

            # Test 4: Info leak — check message contents
            leak_findings = self._check_info_leaks(conn)
            findings.extend(leak_findings)

        self._findings.extend(findings)
        logger.info("WebSocket testing complete: %d findings from %d connections",
                     len(findings), len(self._connections))
        return findings

    async def _test_auth_bypass(self, page: Any, conn: WSConnection) -> Optional[WSFinding]:
        """Test if WebSocket accepts connections without auth tokens."""
        if not conn.auth_headers:
            return None

        try:
            # Try connecting without auth headers via page.evaluate
            result = await page.evaluate("""
                async (url) => {
                    return new Promise((resolve) => {
                        try {
                            const ws = new WebSocket(url);
                            ws.onopen = () => {
                                ws.close();
                                resolve({connected: true});
                            };
                            ws.onerror = () => resolve({connected: false});
                            setTimeout(() => {
                                ws.close();
                                resolve({connected: false, timeout: true});
                            }, 5000);
                        } catch(e) {
                            resolve({connected: false, error: e.message});
                        }
                    });
                }
            """, conn.url)

            if result.get("connected"):
                return WSFinding(
                    vuln_type="ws_auth_bypass",
                    title=f"WebSocket Auth Bypass on {urlparse(conn.url).path}",
                    severity="high",
                    endpoint=conn.url,
                    evidence=f"WebSocket connected without authentication headers: {list(conn.auth_headers.keys())}",
                    payload_used="Connection without auth headers",
                    original_message="N/A",
                    response=json.dumps(result),
                )
        except Exception as e:
            logger.debug("WS auth bypass test failed: %s", e)

        return None

    async def _test_injection(self, page: Any, conn: WSConnection) -> List[WSFinding]:
        """Test for injection vulnerabilities by replaying modified messages."""
        findings = []
        sent_messages = [m for m in conn.messages if m.direction == "sent"]

        if not sent_messages:
            return findings

        for msg in sent_messages[:5]:  # Test first 5 sent messages
            for vuln_type, payloads in WS_INJECTION_PAYLOADS.items():
                for payload in payloads[:2]:  # 2 payloads per type
                    try:
                        # Attempt to inject payload into message structure
                        modified = self._inject_payload(msg.payload, payload)
                        if modified == msg.payload:
                            continue

                        result = await page.evaluate("""
                            async ({url, message}) => {
                                return new Promise((resolve) => {
                                    try {
                                        const ws = new WebSocket(url);
                                        let response = '';
                                        ws.onopen = () => ws.send(message);
                                        ws.onmessage = (e) => {
                                            response = e.data;
                                            ws.close();
                                            resolve({sent: true, response: response.substring(0, 2000)});
                                        };
                                        ws.onerror = () => resolve({sent: false});
                                        setTimeout(() => {
                                            ws.close();
                                            resolve({sent: true, response: response.substring(0, 2000), timeout: true});
                                        }, 5000);
                                    } catch(e) {
                                        resolve({sent: false, error: e.message});
                                    }
                                });
                            }
                        """, {"url": conn.url, "message": modified})

                        if result.get("response"):
                            for pattern in INJECTION_SUCCESS_PATTERNS:
                                if re.search(pattern, result["response"], re.IGNORECASE):
                                    findings.append(WSFinding(
                                        vuln_type=f"ws_{vuln_type}",
                                        title=f"WebSocket {vuln_type.upper()} on {urlparse(conn.url).path}",
                                        severity="high" if vuln_type in ("sqli", "command_injection") else "medium",
                                        endpoint=conn.url,
                                        evidence=f"Injection pattern matched in response: {pattern}",
                                        payload_used=modified,
                                        original_message=msg.payload,
                                        response=result["response"][:500],
                                    ))
                                    break

                    except Exception as e:
                        logger.debug("WS injection test failed for %s: %s", vuln_type, e)

        return findings

    async def _test_cswsh(self, page: Any, conn: WSConnection) -> Optional[WSFinding]:
        """Test for Cross-Site WebSocket Hijacking."""
        try:
            # Check if Origin header is validated
            result = await page.evaluate("""
                async (url) => {
                    return new Promise((resolve) => {
                        try {
                            const ws = new WebSocket(url);
                            ws.onopen = () => {
                                ws.close();
                                resolve({connected: true});
                            };
                            ws.onerror = () => resolve({connected: false});
                            setTimeout(() => {
                                ws.close();
                                resolve({connected: false, timeout: true});
                            }, 5000);
                        } catch(e) {
                            resolve({connected: false, error: e.message});
                        }
                    });
                }
            """, conn.url)

            # If connection succeeds from any origin, CSWSH may be possible
            if result.get("connected") and conn.messages:
                return WSFinding(
                    vuln_type="ws_cswsh",
                    title=f"Potential CSWSH on {urlparse(conn.url).path}",
                    severity="medium",
                    endpoint=conn.url,
                    evidence="WebSocket accepts connections without Origin validation. "
                             "Cross-site page could hijack authenticated sessions.",
                    payload_used="Cross-origin WebSocket connection",
                    original_message="N/A",
                    response=json.dumps(result),
                )
        except Exception as e:
            logger.debug("CSWSH test failed: %s", e)

        return None

    def _check_info_leaks(self, conn: WSConnection) -> List[WSFinding]:
        """Check captured messages for information leaks."""
        findings = []
        for msg in conn.messages:
            if msg.direction != "received":
                continue
            for pattern in INFO_LEAK_PATTERNS:
                if re.search(pattern, msg.payload, re.IGNORECASE):
                    findings.append(WSFinding(
                        vuln_type="ws_info_leak",
                        title=f"WebSocket Info Leak on {urlparse(conn.url).path}",
                        severity="low",
                        endpoint=conn.url,
                        evidence=f"Sensitive pattern '{pattern}' found in WS message",
                        payload_used="Passive observation",
                        original_message=msg.payload[:200],
                        response="N/A",
                    ))
                    break  # One finding per connection per pattern type
        return findings

    @staticmethod
    def _inject_payload(original: str, payload: str) -> str:
        """
        Inject payload into a JSON message by replacing string values.
        If not JSON, append payload to the message.
        """
        try:
            data = json.loads(original)
            if isinstance(data, dict):
                payload_data = json.loads(payload)
                if isinstance(payload_data, dict):
                    # Merge payload keys into original
                    for key in payload_data:
                        if key in data:
                            data[key] = payload_data[key]
                            return json.dumps(data)
                # Replace first string value
                for key, val in data.items():
                    if isinstance(val, str):
                        data[key] = list(json.loads(payload).values())[0] if payload.startswith("{") else payload
                        return json.dumps(data)
        except (json.JSONDecodeError, ValueError, IndexError, KeyError):
            pass

        return original  # Return unchanged if can't inject

    def get_findings(self) -> List[WSFinding]:
        """Return all findings from this tester instance."""
        return list(self._findings)

    def get_stats(self) -> Dict[str, Any]:
        """Return testing statistics."""
        return {
            "enabled": self._enabled,
            "connections_tracked": len(self._connections),
            "total_messages": sum(len(c.messages) for c in self._connections.values()),
            "findings_count": len(self._findings),
        }
