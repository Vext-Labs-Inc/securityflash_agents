"""
Interactsh OOB (Out-of-Band) collaborator client for blind vulnerability detection.

Orchestrator-side: registers a unique callback subdomain per run, polls for
DNS/HTTP/SMTP interactions, and correlates them back to agent-submitted payloads.

Phase 1: Uses public oast.live server (no self-hosted infra required).
Phase 2: Will support self-hosted interactsh-server via INTERACTSH_SERVER_URL.
"""
import hashlib
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4

import requests

logger = logging.getLogger(__name__)

INTERACTSH_SERVER_URL = os.getenv("INTERACTSH_SERVER_URL", "oast.live")
INTERACTSH_TOKEN = os.getenv("INTERACTSH_TOKEN", "")
POLL_INTERVAL_SEC = 30
MAX_INTERACTIONS_PER_POLL = 100


class InteractshClient:
    """Manages interactsh OOB callback domains for a single run.

    Lifecycle:
      1. register(run_id) → creates a unique subdomain
      2. poll() → returns new DNS/HTTP/SMTP interactions
      3. deregister() → cleans up the subdomain
    """

    def __init__(self, server_url: Optional[str] = None, token: Optional[str] = None):
        self._server = (server_url or INTERACTSH_SERVER_URL).rstrip("/")
        if not self._server.startswith("http"):
            self._server = f"https://{self._server}"
        self._token = token or INTERACTSH_TOKEN
        self._correlation_id: Optional[str] = None
        self._secret_key: Optional[str] = None
        self._registered = False
        self._last_poll_time: float = 0
        self._callback_domain: Optional[str] = None

    @property
    def callback_domain(self) -> Optional[str]:
        """The full callback domain (e.g., abc123.oast.live)."""
        return self._callback_domain

    @property
    def registered(self) -> bool:
        return self._registered

    def register(self, run_id: str) -> Optional[str]:
        """Register a new interactsh subdomain for this run.

        Returns the callback domain or None on failure.
        """
        try:
            # Generate a deterministic-ish correlation ID from run_id
            self._correlation_id = hashlib.sha256(
                f"vext-{run_id}-{uuid4().hex[:8]}".encode()
            ).hexdigest()[:33]  # interactsh uses 33-char correlation IDs
            self._secret_key = uuid4().hex

            payload = {
                "register-request": self._correlation_id,
                "secret-key": self._secret_key,
            }

            resp = requests.post(
                f"{self._server}/register",
                json=payload,
                timeout=15,
                headers=self._headers(),
            )
            resp.raise_for_status()

            # Response contains the subdomain
            data = resp.json()
            subdomain = data.get("data", "")

            if subdomain:
                # Parse the server hostname for the full domain
                from urllib.parse import urlparse
                server_host = urlparse(self._server).hostname or self._server
                self._callback_domain = f"{subdomain}.{server_host}"
                self._registered = True
                self._last_poll_time = time.time()
                logger.info(
                    "Interactsh registered: domain=%s (run=%s)",
                    self._callback_domain, run_id[:8],
                )
                return self._callback_domain

            logger.warning("Interactsh registration returned empty subdomain")
            return None

        except Exception as e:
            logger.warning("Interactsh registration failed: %s", e)
            return None

    def poll(self) -> List[Dict[str, Any]]:
        """Poll for new OOB interactions since last poll.

        Returns list of interaction dicts with keys:
          - protocol: "dns" | "http" | "smtp"
          - full_id: the full subdomain that was hit
          - unique_id: the unique part (before the correlation ID)
          - raw_request: raw HTTP request (for HTTP interactions)
          - raw_response: raw response
          - remote_address: source IP
          - timestamp: interaction time
        """
        if not self._registered or not self._correlation_id:
            return []

        now = time.time()
        if now - self._last_poll_time < POLL_INTERVAL_SEC:
            return []

        self._last_poll_time = now

        try:
            params = {
                "secret-key": self._secret_key,
                "correlation-id": self._correlation_id,
            }

            resp = requests.get(
                f"{self._server}/poll",
                params=params,
                timeout=15,
                headers=self._headers(),
            )
            resp.raise_for_status()

            data = resp.json()
            raw_interactions = data.get("data", [])
            if not raw_interactions:
                return []

            interactions = []
            for raw in raw_interactions[:MAX_INTERACTIONS_PER_POLL]:
                interaction = self._parse_interaction(raw)
                if interaction:
                    interactions.append(interaction)

            if interactions:
                logger.info(
                    "Interactsh poll: %d new interactions (domain=%s)",
                    len(interactions), self._callback_domain,
                )

            return interactions

        except Exception as e:
            logger.debug("Interactsh poll failed: %s", e)
            return []

    def deregister(self) -> None:
        """Deregister the interactsh subdomain (cleanup)."""
        if not self._registered or not self._correlation_id:
            return

        try:
            payload = {
                "deregister-request": self._correlation_id,
                "secret-key": self._secret_key,
            }
            requests.post(
                f"{self._server}/deregister",
                json=payload,
                timeout=10,
                headers=self._headers(),
            )
            logger.info("Interactsh deregistered: domain=%s", self._callback_domain)
        except Exception as e:
            logger.debug("Interactsh deregister failed: %s", e)
        finally:
            self._registered = False

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._token:
            headers["Authorization"] = self._token
        return headers

    def _parse_interaction(self, raw: Any) -> Optional[Dict[str, Any]]:
        """Parse a raw interactsh interaction into a structured dict."""
        try:
            if isinstance(raw, str):
                # Interactions may be base64-encoded or plain JSON
                import base64
                try:
                    decoded = base64.b64decode(raw).decode("utf-8", errors="replace")
                    raw = json.loads(decoded)
                except Exception:
                    try:
                        raw = json.loads(raw)
                    except Exception:
                        return None

            if not isinstance(raw, dict):
                return None

            return {
                "protocol": raw.get("protocol", "unknown"),
                "full_id": raw.get("full-id", ""),
                "unique_id": raw.get("unique-id", ""),
                "raw_request": raw.get("raw-request", "")[:4000],
                "raw_response": raw.get("raw-response", "")[:4000],
                "remote_address": raw.get("remote-address", ""),
                "timestamp": raw.get("timestamp", ""),
                "type": raw.get("type", ""),
                "q_type": raw.get("q-type", ""),  # DNS query type
            }
        except Exception:
            return None
