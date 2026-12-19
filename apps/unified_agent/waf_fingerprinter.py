"""
WAF Fingerprinter — Identify the WAF product protecting a target.

Runs wafw00f during early agent initialization to identify the exact WAF
(Cloudflare, AWS WAF, ModSecurity, Akamai, Imperva, etc.). The result is
stored in Redis so all agents in the run share the knowledge, and fed into
the ReflectionEngine for WAF-specific bypass strategy selection.
"""
import json
import logging
import os
import re
import subprocess
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# WAF product → recommended sqlmap tamper scripts (Phase 5 integration)
WAF_TAMPER_MAP: Dict[str, str] = {
    "cloudflare": "between,randomcase,space2comment,charencode",
    "modsecurity": "modsecurityversioned,space2comment,randomcase,charencode",
    "aws waf": "charunicodeencode,space2randomblank,between,equaltolike",
    "akamai": "charencode,chardoubleencode,space2plus,randomcase",
    "imperva": "apostrophenullencode,charencode,space2dash,between",
    "incapsula": "apostrophenullencode,charencode,space2dash,between",
    "sucuri": "space2comment,charencode,randomcase,between",
    "f5 big-ip": "space2mssqlblank,randomcase,charencode,between",
    "barracuda": "space2comment,randomcase,charunicodeencode",
    "fortinet": "charencode,space2comment,randomcase",
    "radware": "charencode,space2comment,between,randomcase",
}


class WAFFingerprinter:
    """Identify WAF products protecting target domains.

    Uses wafw00f CLI tool for fingerprinting. Results are cached in Redis
    (shared across all agents in the run) and locally for fast access.
    """

    _REDIS_TTL = 7200  # 2 hours

    def __init__(self, run_id: str, redis_url: str = ""):
        self._run_id = run_id
        self._redis = None
        self._local_cache: Dict[str, Dict] = {}

        if redis_url:
            try:
                import redis
                self._redis = redis.Redis.from_url(redis_url, decode_responses=True)
                self._redis.ping()
            except Exception:
                self._redis = None

    def fingerprint(self, target_url: str) -> Dict:
        """Identify the WAF protecting a target URL.

        Returns:
            Dict with keys: waf_name, waf_vendor, detected (bool), tamper_scripts, raw_output
        """
        domain = self._extract_domain(target_url)
        if not domain:
            return {"detected": False, "waf_name": None, "waf_vendor": None}

        # Check cache first (Redis → local)
        cached = self._get_cached(domain)
        if cached is not None:
            return cached

        # Run wafw00f
        result = self._run_wafw00f(target_url)

        # Cache result
        self._set_cached(domain, result)

        if result.get("detected"):
            logger.info(
                "WAF fingerprinted on %s: %s (tampers: %s)",
                domain, result["waf_name"],
                result.get("tamper_scripts", "generic"),
            )
        else:
            logger.info("No WAF detected on %s", domain)

        return result

    def get_waf_type(self, domain: str) -> Optional[str]:
        """Get cached WAF type for a domain (without running wafw00f)."""
        cached = self._get_cached(domain)
        if cached and cached.get("detected"):
            return cached.get("waf_name")
        return None

    def get_tamper_scripts(self, domain: str) -> Optional[str]:
        """Get recommended sqlmap tamper scripts for a domain's WAF."""
        cached = self._get_cached(domain)
        if cached and cached.get("detected"):
            return cached.get("tamper_scripts")
        return None

    def _run_wafw00f(self, target_url: str) -> Dict:
        """Execute wafw00f and parse output."""
        try:
            proc = subprocess.run(
                ["wafw00f", target_url, "-o-", "-f", "json"],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if proc.returncode not in (0, 1) or not proc.stdout.strip():
                # Try parsing stderr for clues
                return self._parse_text_output(proc.stdout + proc.stderr, target_url)

            # Parse JSON output
            try:
                data = json.loads(proc.stdout)
                if isinstance(data, list) and data:
                    entry = data[0]
                    waf_name = entry.get("firewall", "")
                    detected = entry.get("detected", False)

                    if detected and waf_name:
                        waf_lower = waf_name.lower()
                        tampers = self._lookup_tampers(waf_lower)
                        return {
                            "detected": True,
                            "waf_name": waf_name,
                            "waf_vendor": waf_lower,
                            "tamper_scripts": tampers,
                            "raw_output": proc.stdout[:500],
                        }
            except json.JSONDecodeError:
                return self._parse_text_output(proc.stdout, target_url)

            return {"detected": False, "waf_name": None, "waf_vendor": None}

        except FileNotFoundError:
            logger.debug("wafw00f not installed — skipping WAF fingerprinting")
            return {"detected": False, "waf_name": None, "waf_vendor": None, "error": "not_installed"}
        except subprocess.TimeoutExpired:
            logger.debug("wafw00f timed out on %s", target_url)
            return {"detected": False, "waf_name": None, "waf_vendor": None, "error": "timeout"}
        except Exception as e:
            logger.debug("wafw00f error: %s", e)
            return {"detected": False, "waf_name": None, "waf_vendor": None, "error": str(e)}

    def _parse_text_output(self, output: str, target_url: str) -> Dict:
        """Fallback parser for non-JSON wafw00f output."""
        output_lower = output.lower()

        # Look for "is behind X" pattern
        match = re.search(r"is behind\s+(.+?)(?:\s+WAF|\s*$)", output, re.IGNORECASE | re.MULTILINE)
        if match:
            waf_name = match.group(1).strip()
            waf_lower = waf_name.lower()
            tampers = self._lookup_tampers(waf_lower)
            return {
                "detected": True,
                "waf_name": waf_name,
                "waf_vendor": waf_lower,
                "tamper_scripts": tampers,
                "raw_output": output[:500],
            }

        if "no waf" in output_lower or "not behind" in output_lower:
            return {"detected": False, "waf_name": None, "waf_vendor": None}

        return {"detected": False, "waf_name": None, "waf_vendor": None, "raw_output": output[:500]}

    def _lookup_tampers(self, waf_lower: str) -> str:
        """Look up recommended tamper scripts for a WAF product."""
        # Exact match first
        for key, tampers in WAF_TAMPER_MAP.items():
            if key in waf_lower:
                return tampers
        # Generic fallback
        return "randomcase,space2comment,charencode,between"

    def _extract_domain(self, url: str) -> Optional[str]:
        """Extract domain from URL."""
        try:
            parsed = urlparse(url if "://" in url else f"https://{url}")
            return parsed.hostname
        except Exception:
            return None

    def _redis_key(self, domain: str) -> str:
        return f"waf_type:{self._run_id}:{domain}"

    def _get_cached(self, domain: str) -> Optional[Dict]:
        """Check Redis then local cache."""
        # Local cache
        if domain in self._local_cache:
            return self._local_cache[domain]

        # Redis cache
        if self._redis:
            try:
                cached = self._redis.get(self._redis_key(domain))
                if cached:
                    result = json.loads(cached)
                    self._local_cache[domain] = result
                    return result
            except Exception:
                pass

        return None

    def _set_cached(self, domain: str, result: Dict) -> None:
        """Write to both local and Redis cache."""
        self._local_cache[domain] = result

        if self._redis:
            try:
                self._redis.setex(
                    self._redis_key(domain),
                    self._REDIS_TTL,
                    json.dumps(result),
                )
            except Exception:
                pass
