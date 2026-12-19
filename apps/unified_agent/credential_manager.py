"""Cross-agent credential store backed by Redis.

Enables authenticated testing by sharing credentials (email, password,
cookies, tokens) between all agents in a run. The AUTH_SETUP agent creates
accounts and stores credentials; all other agents read and inject them
into their browser contexts.

Redis keys:
    creds:{run_id}:{domain}        → JSON credentials (TTL 6h)
    creds:{run_id}:{domain}:ready  → "1" when auth complete (TTL 6h)
"""
import asyncio
import json
import logging
import os
import secrets
import string
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from redis import Redis
except ImportError:
    Redis = None
    logger.warning("redis package not available — credential manager will be disabled")


CRED_TTL = 3600 * 6  # 6 hours


@dataclass
class StoredCredentials:
    """Credentials stored for a domain."""
    domain: str
    email: Optional[str] = None
    password: Optional[str] = None
    cookies: Optional[List[Dict[str, Any]]] = None
    bearer_token: Optional[str] = None
    session_id: Optional[str] = None
    csrf_token: Optional[str] = None
    auth_headers: Optional[Dict[str, str]] = None
    created_by_agent: Optional[str] = None
    auth_method: Optional[str] = None  # "self_register", "provided", "default_creds"


class CredentialManager:
    """Redis-backed credential store shared across all agents in a run.

    Usage (AUTH agent — stores credentials):
        mgr = CredentialManager(redis_url, run_id)
        await mgr.store_credentials("example.com", StoredCredentials(
            domain="example.com",
            email="handle+target@wearehackerone.com",
            password="Str0ngP@ss!",
            cookies=[{"name": "session", "value": "abc123", "domain": ".example.com"}],
        ))
        await mgr.mark_auth_complete("example.com")

    Usage (ATTACK agent — reads credentials):
        mgr = CredentialManager(redis_url, run_id)
        creds = await mgr.get_credentials("example.com")
        cookies = await mgr.get_cookies("example.com")
        # Inject cookies into Playwright browser context
    """

    def __init__(self, redis_url: str, run_id: str, agent_id: str = ""):
        self.run_id = run_id
        self.agent_id = agent_id
        self._redis: Optional[Redis] = None
        self._redis_url = redis_url

    @property
    def redis(self) -> Optional["Redis"]:
        """Lazy Redis connection."""
        if self._redis is None and Redis and self._redis_url:
            try:
                self._redis = Redis.from_url(
                    self._redis_url,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                )
                self._redis.ping()
            except Exception as e:
                logger.warning("CredentialManager Redis connection failed: %s", e)
                self._redis = None
        return self._redis

    @property
    def available(self) -> bool:
        return self.redis is not None

    def _cred_key(self, domain: str) -> str:
        return f"creds:{self.run_id}:{domain}"

    def _ready_key(self, domain: str) -> str:
        return f"creds:{self.run_id}:{domain}:ready"

    # ── Store Operations (AUTH agent writes) ──

    async def store_credentials(self, domain: str, creds: StoredCredentials) -> bool:
        """Store credentials for a domain. Any agent can read them afterward."""
        if not self.available:
            logger.warning("Redis unavailable — cannot store credentials for %s", domain)
            return False
        try:
            data = asdict(creds)
            self.redis.set(self._cred_key(domain), json.dumps(data), ex=CRED_TTL)
            logger.info("Stored credentials for %s (email=%s, cookies=%d, agent=%s)",
                       domain, creds.email, len(creds.cookies or []), self.agent_id)
            return True
        except Exception as e:
            logger.error("Failed to store credentials for %s: %s", domain, e)
            return False

    async def store_cookies(self, domain: str, cookies: List[Dict[str, Any]]) -> bool:
        """Store/update cookies for a domain (merge with existing creds)."""
        if not self.available:
            return False
        try:
            existing = await self.get_credentials(domain)
            if existing:
                existing.cookies = cookies
                return await self.store_credentials(domain, existing)
            else:
                creds = StoredCredentials(domain=domain, cookies=cookies, created_by_agent=self.agent_id)
                return await self.store_credentials(domain, creds)
        except Exception as e:
            logger.error("Failed to store cookies for %s: %s", domain, e)
            return False

    async def mark_auth_complete(self, domain: str) -> None:
        """Signal that auth is complete for a domain — other agents can start testing."""
        if not self.available:
            return
        try:
            self.redis.set(self._ready_key(domain), "1", ex=CRED_TTL)
            logger.info("Auth marked complete for %s", domain)
        except Exception as e:
            logger.error("Failed to mark auth complete for %s: %s", domain, e)

    # ── Read Operations (all agents read) ──

    async def get_credentials(self, domain: str) -> Optional[StoredCredentials]:
        """Get stored credentials for a domain."""
        if not self.available:
            return None
        try:
            data = self.redis.get(self._cred_key(domain))
            if data:
                d = json.loads(data)
                return StoredCredentials(**d)
            return None
        except Exception as e:
            logger.error("Failed to get credentials for %s: %s", domain, e)
            return None

    async def get_cookies(self, domain: str) -> Optional[List[Dict[str, Any]]]:
        """Get stored cookies for a domain (for Playwright injection)."""
        creds = await self.get_credentials(domain)
        if creds and creds.cookies:
            return creds.cookies
        return None

    async def get_auth_headers(self, domain: str) -> Optional[Dict[str, str]]:
        """Get auth headers (Bearer token, session, CSRF) for CLI tool injection."""
        creds = await self.get_credentials(domain)
        if not creds:
            return None
        headers = dict(creds.auth_headers or {})
        if creds.bearer_token:
            headers["Authorization"] = f"Bearer {creds.bearer_token}"
        if creds.csrf_token:
            headers["X-CSRF-Token"] = creds.csrf_token
        if creds.session_id:
            headers["Cookie"] = f"session={creds.session_id}"
        return headers if headers else None

    async def is_auth_complete(self, domain: str) -> bool:
        """Check if auth is complete for a domain (non-blocking)."""
        if not self.available:
            return False
        try:
            return self.redis.exists(self._ready_key(domain)) > 0
        except Exception:
            return False

    async def wait_for_auth(self, domain: str, timeout: int = 300, poll_interval: int = 5) -> bool:
        """Block until auth is complete for a domain, or timeout.

        Returns True if auth completed, False if timed out.
        """
        elapsed = 0
        while elapsed < timeout:
            if await self.is_auth_complete(domain):
                logger.info("Auth ready for %s (waited %ds)", domain, elapsed)
                return True
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval
        logger.warning("Auth wait timed out for %s after %ds", domain, timeout)
        return False

    async def list_authenticated_domains(self) -> List[str]:
        """List all domains with completed auth in this run."""
        if not self.available:
            return []
        try:
            pattern = f"creds:{self.run_id}:*:ready"
            keys = self.redis.keys(pattern)
            domains = []
            for key in keys:
                # creds:{run_id}:{domain}:ready → extract domain
                parts = key.split(":")
                if len(parts) >= 4:
                    domain = parts[2]
                    domains.append(domain)
            return domains
        except Exception as e:
            logger.error("Failed to list authenticated domains: %s", e)
            return []

    # ── Utility ──

    @staticmethod
    def generate_password(length: int = 16) -> str:
        """Generate a strong random password for account creation."""
        alphabet = string.ascii_letters + string.digits + "!@#$%&*"
        # Ensure at least one of each type
        password = [
            secrets.choice(string.ascii_uppercase),
            secrets.choice(string.ascii_lowercase),
            secrets.choice(string.digits),
            secrets.choice("!@#$%&*"),
        ]
        password += [secrets.choice(alphabet) for _ in range(length - 4)]
        # Shuffle to avoid predictable positions
        password_list = list(password)
        secrets.SystemRandom().shuffle(password_list)
        return "".join(password_list)

    @staticmethod
    def generate_test_email(base_email: str, target_name: str) -> str:
        """Generate a unique test email using HackerOne plus-addressing.

        Example: handle@wearehackerone.com → handle+target@wearehackerone.com
        """
        if "+" in base_email:
            # Already has plus addressing, use as-is
            return base_email
        local, domain = base_email.split("@", 1)
        # Sanitize target name for email
        safe_target = "".join(c for c in target_name if c.isalnum() or c == "-").lower()
        return f"{local}+{safe_target}@{domain}"
