"""
SmartToolConfigurator v100 — Auto-configure tools from target fingerprint.

Given a TargetProfile (from target_fingerprint.py), this module derives optimal
flags for each tool in the toolkit. Rules are encoded as a decision table with
a VAULT override layer: if the technique graph has empirical effectiveness data
for this target fingerprint, that data wins over the rule defaults.

Fingerprint keys used:
  tech_stack  : {"server": "nginx", "language": "php", "framework": "laravel",
                  "cms": "wordpress", "db": "mysql", "waf": "cloudflare",
                  "cdn": "cloudflare", "cloud": "aws", "api_type": "rest"}

All configure_* methods return a dict that can be passed directly to the tool
runner's params.  Generic dispatcher: configure_all(tool_name, fingerprint).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rule tables
# ---------------------------------------------------------------------------

# sqlmap: (language, db) → (dbms, technique, level, risk, extra_flags)
_SQLMAP_RULES: List[Dict[str, Any]] = [
    # MySQL targets
    {"db": "mysql",      "tampers": [],                      "dbms": "MySQL",      "technique": "BEUST", "level": 5, "risk": 3},
    {"db": "mariadb",    "tampers": [],                      "dbms": "MySQL",      "technique": "BEUST", "level": 5, "risk": 3},
    # PostgreSQL
    {"db": "postgresql", "tampers": ["space2comment"],       "dbms": "PostgreSQL", "technique": "BEUST", "level": 4, "risk": 2},
    # MSSQL
    {"db": "mssql",      "tampers": ["space2mssqlblank"],    "dbms": "Microsoft SQL Server", "technique": "BEUST", "level": 5, "risk": 3},
    {"db": "sqlserver",  "tampers": ["space2mssqlblank"],    "dbms": "Microsoft SQL Server", "technique": "BEUST", "level": 5, "risk": 3},
    # Oracle
    {"db": "oracle",     "tampers": ["greatest", "between"], "dbms": "Oracle",     "technique": "BEUST", "level": 4, "risk": 2},
    # SQLite
    {"db": "sqlite",     "tampers": [],                      "dbms": "SQLite",     "technique": "BEST",  "level": 3, "risk": 1},
    # Default
    {"db": None,         "tampers": [],                      "dbms": "",           "technique": "BEUST", "level": 3, "risk": 2},
]

# WAF-specific tamper additions (appended to DB-derived tampers)
_WAF_TAMPERS: Dict[str, List[str]] = {
    "cloudflare":  ["space2comment", "between", "randomcase", "charunicodeencode"],
    "aws_waf":     ["space2comment", "between", "equaltolike"],
    "akamai":      ["charunicodeencode", "unmagicquotes"],
    "imperva":     ["between", "bluecoat", "charencode"],
    "f5":          ["space2morehash", "charunicodeencode"],
    "modsecurity": ["space2comment", "between", "randomcase"],
    "barracuda":   ["between", "charencode"],
}

# nuclei template tags per CMS/framework
_NUCLEI_CMS_TAGS: Dict[str, List[str]] = {
    "wordpress":  ["wordpress", "wp-plugin", "wp-theme", "cve"],
    "drupal":     ["drupal", "cve"],
    "joomla":     ["joomla", "cve"],
    "magento":    ["magento", "cve"],
    "shopify":    ["shopify", "exposure"],
    "laravel":    ["laravel", "php", "cve"],
    "django":     ["django", "python", "debug"],
    "rails":      ["rails", "ruby", "cve"],
    "spring":     ["spring", "java", "cve", "log4j"],
    "struts":     ["apache", "struts", "cve"],
    "jenkins":    ["jenkins", "cve", "misconfig", "exposure"],
    "grafana":    ["grafana", "cve", "exposure"],
    "gitlab":     ["gitlab", "cve"],
    "jira":       ["jira", "cve"],
    "confluence": ["confluence", "cve"],
}

_NUCLEI_CLOUD_TAGS: Dict[str, List[str]] = {
    "aws":   ["aws", "s3", "ec2", "iam", "exposure"],
    "gcp":   ["gcp", "firebase", "exposure"],
    "azure": ["azure", "exposure"],
}

# ffuf wordlist + extension profiles
_FFUF_PROFILES: Dict[str, Dict[str, Any]] = {
    "php": {
        "wordlist": "raft-medium-directories",
        "extensions": "php,php5,php7,phtml,inc,bak,old,backup,txt",
        "recursion_depth": 3,
    },
    "asp": {
        "wordlist": "raft-medium-directories",
        "extensions": "asp,aspx,ashx,asmx,config,bak,old",
        "recursion_depth": 3,
    },
    "java": {
        "wordlist": "raft-medium-directories",
        "extensions": "jsp,jspx,do,action,class,jar,war,xml,properties",
        "recursion_depth": 2,
    },
    "python": {
        "wordlist": "raft-medium-directories",
        "extensions": "py,pyc,pyo,txt,cfg,ini,env",
        "recursion_depth": 2,
    },
    "ruby": {
        "wordlist": "raft-medium-directories",
        "extensions": "rb,erb,yml,yaml,env,config",
        "recursion_depth": 2,
    },
    "node": {
        "wordlist": "raft-medium-directories",
        "extensions": "js,json,env,config,yaml,yml",
        "recursion_depth": 2,
    },
    "default": {
        "wordlist": "raft-medium-directories",
        "extensions": "php,asp,aspx,jsp,html,htm,js,json,txt,bak,old,backup,config,env",
        "recursion_depth": 2,
    },
}

# dalfox WAF bypass flags
_DALFOX_WAF_FLAGS: Dict[str, List[str]] = {
    "cloudflare":  ["--waf-evasion", "--custom-payload", "--skip-bav"],
    "aws_waf":     ["--waf-evasion", "--skip-grepping"],
    "akamai":      ["--waf-evasion", "--delay", "200"],
    "modsecurity": ["--waf-evasion", "--skip-bav"],
    "unknown":     ["--waf-evasion"],
}


# ---------------------------------------------------------------------------
# SmartToolConfigurator
# ---------------------------------------------------------------------------

class SmartToolConfigurator:
    """
    Derive optimal tool flags from a target fingerprint.

    Falls back to safe defaults when fingerprint data is absent.
    Accepts an optional VAULT reference — if VAULT has empirical effectiveness
    data (technique_graph data exported to a dict), those override rule-based
    defaults for the specific (db, waf) combination.
    """

    def __init__(self, vault_data: Optional[Dict[str, Any]] = None):
        """
        vault_data: optional dict from VAULT/technique graph with structure:
            {
              "technique_effectiveness": {
                "mysql+cloudflare": {"sqlmap_tamper": "space2comment,between", ...},
                ...
              }
            }
        """
        self._vault = vault_data or {}

    # ------------------------------------------------------------------
    # Public configure_* methods
    # ------------------------------------------------------------------

    def configure_sqlmap(self, fingerprint: Dict[str, Any]) -> Dict[str, Any]:
        """Return optimal sqlmap flags for the given target fingerprint."""
        db = (fingerprint.get("db") or "").lower()
        waf = (fingerprint.get("waf") or "").lower()

        # VAULT override check
        vault_key = f"{db}+{waf}"
        if vault_key in self._vault.get("technique_effectiveness", {}):
            vault_cfg = self._vault["technique_effectiveness"][vault_key]
            logger.debug("[smart_config] VAULT override for sqlmap key=%s", vault_key)
            return vault_cfg

        # Rule-based
        rule = next(
            (r for r in _SQLMAP_RULES if r["db"] and r["db"] in db),
            next(r for r in _SQLMAP_RULES if r["db"] is None),
        )

        tampers: List[str] = list(rule["tampers"])
        for waf_key, waf_tampers in _WAF_TAMPERS.items():
            if waf_key in waf:
                for t in waf_tampers:
                    if t not in tampers:
                        tampers.append(t)
                break

        cfg: Dict[str, Any] = {
            "dbms":      rule["dbms"],
            "technique": rule["technique"],
            "level":     rule["level"],
            "risk":      rule["risk"],
            "batch":     True,
        }
        if tampers:
            cfg["tamper"] = ",".join(tampers)
        if not waf:
            # No WAF — go harder
            cfg["level"] = min(cfg["level"] + 1, 5)
            cfg["risk"]  = min(cfg["risk"]  + 1, 3)

        return cfg

    def configure_nuclei(self, fingerprint: Dict[str, Any]) -> Dict[str, Any]:
        """Return optimal nuclei flags for the given target fingerprint."""
        cms       = (fingerprint.get("cms")       or "").lower()
        framework = (fingerprint.get("framework") or "").lower()
        cloud     = (fingerprint.get("cloud")     or "").lower()
        language  = (fingerprint.get("language")  or "").lower()

        tags: List[str] = ["cve", "misconfig", "exposure"]

        # CMS-specific
        for cms_key, cms_tags in _NUCLEI_CMS_TAGS.items():
            if cms_key in cms or cms_key in framework:
                tags.extend(cms_tags)
                break

        # Cloud-specific
        for cloud_key, cloud_tags in _NUCLEI_CLOUD_TAGS.items():
            if cloud_key in cloud:
                tags.extend(cloud_tags)
                break

        # Language-specific additions
        if "php" in language:
            tags.extend(["php", "rce"])
        elif "java" in language:
            tags.extend(["java", "log4j", "deserialization"])
        elif "python" in language:
            tags.extend(["python", "debug"])

        # Deduplicate while preserving order
        seen: set = set()
        unique_tags: List[str] = []
        for t in tags:
            if t not in seen:
                seen.add(t)
                unique_tags.append(t)

        return {
            "tags":     ",".join(unique_tags),
            "severity": "medium,high,critical",
            "rate":     150,
        }

    def configure_ffuf(self, fingerprint: Dict[str, Any]) -> Dict[str, Any]:
        """Return optimal ffuf flags for the given target fingerprint."""
        language = (fingerprint.get("language") or "").lower()
        cms      = (fingerprint.get("cms")      or "").lower()

        # Map language/CMS to profile
        profile_key = "default"
        if "php" in language or "wordpress" in cms or "drupal" in cms or "joomla" in cms:
            profile_key = "php"
        elif "asp" in language:
            profile_key = "asp"
        elif "java" in language:
            profile_key = "java"
        elif "python" in language:
            profile_key = "python"
        elif "ruby" in language:
            profile_key = "ruby"
        elif "node" in language or "javascript" in language:
            profile_key = "node"

        profile = dict(_FFUF_PROFILES[profile_key])

        # Adjust rate based on WAF presence
        waf = (fingerprint.get("waf") or "").lower()
        if waf and waf != "none":
            profile["rate"] = 50
            profile["delay"] = "0-200"
        else:
            profile["rate"] = 200

        return profile

    def configure_dalfox(self, fingerprint: Dict[str, Any]) -> Dict[str, Any]:
        """Return optimal dalfox flags for the given target fingerprint."""
        waf = (fingerprint.get("waf") or "unknown").lower()

        flags = list(self._find_waf_flags(waf))
        cfg: Dict[str, Any] = {"extra_flags": flags}

        # Blind XSS host
        oob_host = fingerprint.get("oob_host", "")
        if oob_host:
            cfg["blind"] = oob_host

        return cfg

    def configure_gobuster(self, fingerprint: Dict[str, Any]) -> Dict[str, Any]:
        """Return optimal gobuster flags."""
        language = (fingerprint.get("language") or "").lower()
        exts = "php,html,txt" if "php" in language else "html,js,json,txt"
        return {
            "wordlist": "directory-list-2.3-medium.txt",
            "extensions": exts,
            "threads": 20,
        }

    def configure_all(self, tool_name: str, fingerprint: Dict[str, Any]) -> Dict[str, Any]:
        """Generic dispatcher — routes to the appropriate configure_* method."""
        dispatch = {
            "sqlmap":    self.configure_sqlmap,
            "nuclei":    self.configure_nuclei,
            "ffuf":      self.configure_ffuf,
            "dalfox":    self.configure_dalfox,
            "gobuster":  self.configure_gobuster,
        }
        key = tool_name.lower().replace("inject.", "").replace("scan.", "").replace("enum.", "")
        fn = dispatch.get(key)
        if fn is None:
            logger.debug("[smart_config] no rule for tool %r — returning empty config", tool_name)
            return {}
        try:
            return fn(fingerprint)
        except Exception as exc:
            logger.warning("[smart_config] configure_%s error: %s", tool_name, exc)
            return {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _find_waf_flags(self, waf: str) -> List[str]:
        for key, flags in _DALFOX_WAF_FLAGS.items():
            if key in waf:
                return flags
        return _DALFOX_WAF_FLAGS["unknown"]
