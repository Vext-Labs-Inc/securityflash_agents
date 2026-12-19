"""
VEXT Brain - Security NER (#47)

Named Entity Recognition for security-specific entities:
CVEs, CWEs, IP addresses, URLs, file paths, technology
names, and vulnerability types.

Integrates with: response_features.py — entity extraction.

Usage:
    ner = SecurityNER()
    entities = ner.extract(text)
    # [("CVE-2024-1234", "cve"), ("10.0.0.1", "ip"), ...]
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Entity patterns
ENTITY_PATTERNS = {
    "cve": re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE),
    "cwe": re.compile(r"CWE-\d{1,4}", re.IGNORECASE),
    "ip_v4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "ip_v6": re.compile(r"\b[0-9a-fA-F:]{3,39}\b"),
    "port": re.compile(r"\b(?:port\s+)?(\d{1,5})(?:/(?:tcp|udp))?\b", re.IGNORECASE),
    "url": re.compile(r"https?://[^\s<>\"']+"),
    "domain": re.compile(r"\b(?:[a-zA-Z0-9-]+\.)+(?:com|net|org|io|dev|co|gov|edu|mil|int)\b"),
    "file_path": re.compile(r"(?:/[\w.-]+){2,}|(?:[A-Z]:\\\\[\w\\.-]+)"),
    "hash_md5": re.compile(r"\b[a-fA-F0-9]{32}\b"),
    "hash_sha256": re.compile(r"\b[a-fA-F0-9]{64}\b"),
    "http_method": re.compile(r"\b(?:GET|POST|PUT|DELETE|PATCH|OPTIONS|HEAD|TRACE)\b"),
    "status_code": re.compile(r"\b[1-5]\d{2}\b"),
    "version": re.compile(r"\bv?\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9.]+)?\b"),
}

# Technology patterns
TECHNOLOGY_PATTERNS = {
    "web_server": re.compile(
        r"\b(?:Apache|Nginx|IIS|Lighttpd|Caddy|Tomcat|Jetty)\b", re.IGNORECASE
    ),
    "language": re.compile(
        r"\b(?:PHP|Python|Java|Ruby|Node\.?js|Go|Rust|C#|Perl)\b", re.IGNORECASE
    ),
    "framework": re.compile(
        r"\b(?:Django|Flask|Rails|Express|Spring|Laravel|ASP\.NET|FastAPI|Gin|Next\.js)\b",
        re.IGNORECASE,
    ),
    "database": re.compile(
        r"\b(?:MySQL|PostgreSQL|MongoDB|Redis|SQLite|MariaDB|MSSQL|Oracle|Elasticsearch)\b",
        re.IGNORECASE,
    ),
    "cms": re.compile(
        r"\b(?:WordPress|Drupal|Joomla|Magento|Shopify|Ghost|Strapi)\b",
        re.IGNORECASE,
    ),
    "waf": re.compile(
        r"\b(?:Cloudflare|Akamai|AWS WAF|ModSecurity|Imperva|F5|Barracuda)\b",
        re.IGNORECASE,
    ),
}

# Vulnerability type patterns
VULN_PATTERNS = {
    "sqli": re.compile(r"\b(?:SQL\s*injection|SQLi|blind\s*SQL)\b", re.IGNORECASE),
    "xss": re.compile(r"\b(?:XSS|cross.site.scripting|reflected\s*XSS|stored\s*XSS)\b", re.IGNORECASE),
    "ssrf": re.compile(r"\b(?:SSRF|server.side.request)\b", re.IGNORECASE),
    "lfi": re.compile(r"\b(?:LFI|local.file.inclusion|path.traversal|directory.traversal)\b", re.IGNORECASE),
    "rce": re.compile(r"\b(?:RCE|remote.code.execution|command.injection)\b", re.IGNORECASE),
    "xxe": re.compile(r"\b(?:XXE|XML.external.entity)\b", re.IGNORECASE),
    "ssti": re.compile(r"\b(?:SSTI|server.side.template.injection|template.injection)\b", re.IGNORECASE),
    "idor": re.compile(r"\b(?:IDOR|insecure.direct.object)\b", re.IGNORECASE),
    "csrf": re.compile(r"\b(?:CSRF|cross.site.request.forgery)\b", re.IGNORECASE),
    "open_redirect": re.compile(r"\b(?:open.redirect|URL.redirect)\b", re.IGNORECASE),
}


class SecurityNER:
    """
    Rule-based + statistical NER for security text.
    """

    def __init__(self, feature_dim: int = 32):
        self.feature_dim = feature_dim
        self._n_extractions = 0

    def extract(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract named entities from text.

        Returns:
            List of (entity_text, entity_type) tuples.
        """
        self._n_extractions += 1
        entities = []

        # Standard entities
        for etype, pattern in ENTITY_PATTERNS.items():
            for match in pattern.finditer(text[:50000]):
                entities.append((match.group(), etype))

        # Technology entities
        for tech_type, pattern in TECHNOLOGY_PATTERNS.items():
            for match in pattern.finditer(text[:50000]):
                entities.append((match.group(), f"tech_{tech_type}"))

        # Vulnerability type entities
        for vuln_type, pattern in VULN_PATTERNS.items():
            for match in pattern.finditer(text[:50000]):
                entities.append((match.group(), f"vuln_{vuln_type}"))

        # Deduplicate
        seen = set()
        unique = []
        for text_val, etype in entities:
            key = (text_val.lower(), etype)
            if key not in seen:
                seen.add(key)
                unique.append((text_val, etype))

        return unique

    def extract_features(self, text: str) -> np.ndarray:
        """
        Extract entity-based feature vector.

        Returns:
            (feature_dim,) vector with entity counts per type.
        """
        features = np.zeros(self.feature_dim, dtype=np.float32)
        entities = self.extract(text)

        # Count by type
        type_counts: Dict[str, int] = {}
        for _, etype in entities:
            type_counts[etype] = type_counts.get(etype, 0) + 1

        # Map to feature dimensions
        type_order = [
            "cve", "cwe", "ip_v4", "url", "domain", "file_path",
            "hash_md5", "hash_sha256", "http_method", "status_code", "version",
            "tech_web_server", "tech_language", "tech_framework",
            "tech_database", "tech_cms", "tech_waf",
            "vuln_sqli", "vuln_xss", "vuln_ssrf", "vuln_lfi", "vuln_rce",
            "vuln_xxe", "vuln_ssti", "vuln_idor", "vuln_csrf", "vuln_open_redirect",
        ]

        for i, t in enumerate(type_order[:self.feature_dim - 5]):
            features[i] = min(type_counts.get(t, 0) / 5.0, 1.0)

        # Aggregate features
        idx = min(len(type_order), self.feature_dim - 5)
        features[idx] = min(len(entities) / 20.0, 1.0)  # total entity count
        features[idx + 1] = min(len(type_counts) / 10.0, 1.0)  # entity diversity
        features[idx + 2] = 1.0 if "cve" in type_counts else 0.0  # has CVE
        features[idx + 3] = 1.0 if any(k.startswith("vuln_") for k in type_counts) else 0.0
        features[idx + 4] = 1.0 if any(k.startswith("tech_") for k in type_counts) else 0.0

        return features

    def extract_cves(self, text: str) -> List[str]:
        """Extract all CVE identifiers."""
        return list(set(ENTITY_PATTERNS["cve"].findall(text)))

    def extract_technologies(self, text: str) -> Dict[str, List[str]]:
        """Extract technology mentions grouped by type."""
        result: Dict[str, List[str]] = {}
        for tech_type, pattern in TECHNOLOGY_PATTERNS.items():
            matches = list(set(m.group() for m in pattern.finditer(text[:50000])))
            if matches:
                result[tech_type] = matches
        return result

    def get_stats(self) -> Dict[str, float]:
        return {"n_extractions": self._n_extractions}


