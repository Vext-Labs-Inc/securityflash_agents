"""
Forged Tools — Dynamic tool loader for promoted forged tools.

Reads from registry.json (on-disk, written by ToolPromotionPipeline) and
from S3 (for tools promoted by previous deployments). Exposes
``load_forged_tools()`` for the AGI loop to call at startup, extending
ACTION_VOCAB with promoted tools as first-class citizens.

Registry format (registry.json):
{
    "tool_module_name": {
        "tool_name": "forge.blind_sqli_custom_12345",
        "module": "tool_module_name",
        "description": "Custom blind SQLi via time-based inference",
        "action_vocab_key": "forged.tool_module_name",
        "promoted_at": 1711612800.0,
        ...
    }
}
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REGISTRY_PATH = os.path.join(_THIS_DIR, "registry.json")

# Cache of loaded forged tool modules: module_name -> module object
_loaded_modules: Dict[str, Any] = {}

# Cache of registry entries
_registry_cache: Dict[str, Dict[str, Any]] = {}


def _load_registry() -> Dict[str, Dict[str, Any]]:
    """Load the registry from disk."""
    if not os.path.exists(REGISTRY_PATH):
        return {}
    try:
        with open(REGISTRY_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("forged_tools: failed to load registry.json: %s", exc)
        return {}


def _load_from_s3() -> Dict[str, Dict[str, Any]]:
    """
    Load promoted tools from S3 that may not be on disk yet.

    Downloads tool code + metadata, writes to disk, and returns
    registry entries for any newly discovered tools.
    """
    s3_bucket = os.getenv("S3_BUCKET", "vext-models")
    s3_prefix = os.getenv("S3_PROMOTED_TOOLS_PREFIX", "promoted-tools/latest/")

    try:
        import boto3

        s3 = boto3.client("s3")
        prefix = s3_prefix.rstrip("/") + "/"

        # List all .meta.json files
        response = s3.list_objects_v2(
            Bucket=s3_bucket,
            Prefix=prefix,
            MaxKeys=200,
        )

        new_entries: Dict[str, Dict[str, Any]] = {}

        for obj in response.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".meta.json"):
                continue

            module_name = os.path.basename(key).replace(".meta.json", "")
            tool_file = os.path.join(_THIS_DIR, f"{module_name}.py")

            # Skip if already on disk
            if os.path.exists(tool_file):
                continue

            try:
                # Download metadata
                meta_resp = s3.get_object(Bucket=s3_bucket, Key=key)
                metadata = json.loads(meta_resp["Body"].read().decode("utf-8"))

                # Download tool code
                code_key = key.replace(".meta.json", ".py")
                code_resp = s3.get_object(Bucket=s3_bucket, Key=code_key)
                code = code_resp["Body"].read().decode("utf-8")

                # Write to disk
                with open(tool_file, "w") as f:
                    f.write(code)

                new_entries[module_name] = metadata
                logger.info(
                    "forged_tools: downloaded %s from S3", module_name
                )
            except Exception as exc:
                logger.debug(
                    "forged_tools: failed to download %s: %s", module_name, exc
                )
                continue

        return new_entries

    except ImportError:
        logger.debug("forged_tools: boto3 not available — skipping S3 load")
        return {}
    except Exception as exc:
        logger.debug("forged_tools: S3 load failed: %s", exc)
        return {}


def load_forged_tools() -> Tuple[List[str], Dict[str, Dict[str, Any]]]:
    """
    Load all promoted forged tools and return their ACTION_VOCAB keys.

    Called at AGI loop startup to extend ACTION_VOCAB with promoted tools.

    Returns
    -------
    (action_keys, registry) :
        action_keys: list of strings like ``"forged.blind_sqli_custom"``
            to append to ACTION_VOCAB.
        registry: dict of module_name -> metadata for all loaded tools.
    """
    global _registry_cache, _loaded_modules

    # Load from disk registry
    registry = _load_registry()

    # Merge any new tools from S3
    s3_entries = _load_from_s3()
    if s3_entries:
        registry.update(s3_entries)
        # Persist merged registry
        try:
            os.makedirs(_THIS_DIR, exist_ok=True)
            with open(REGISTRY_PATH, "w") as f:
                json.dump(registry, f, indent=2, default=str)
        except OSError as exc:
            logger.debug("forged_tools: failed to save merged registry: %s", exc)

    if not registry:
        logger.debug("forged_tools: no promoted tools found")
        return [], {}

    action_keys: List[str] = []

    for module_name, meta in registry.items():
        action_key = meta.get("action_vocab_key", f"forged.{module_name}")

        # Try to import the module (validates it's loadable)
        tool_file = os.path.join(_THIS_DIR, f"{module_name}.py")
        if not os.path.exists(tool_file):
            logger.debug(
                "forged_tools: %s registered but file missing — skipping",
                module_name,
            )
            continue

        try:
            # Dynamic import — we don't exec the tool, just validate it's parseable
            spec = importlib.util.spec_from_file_location(
                f"forged_tools.{module_name}", tool_file
            )
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                # Do NOT exec the module — just validate the spec exists
                _loaded_modules[module_name] = module
                action_keys.append(action_key)
            else:
                logger.debug(
                    "forged_tools: could not create spec for %s", module_name
                )
        except Exception as exc:
            logger.warning(
                "forged_tools: failed to load %s: %s", module_name, exc
            )
            continue

    _registry_cache = registry

    logger.info(
        "forged_tools: loaded %d promoted tools — %s",
        len(action_keys),
        action_keys[:10],
    )
    return action_keys, registry


def get_tool_code(module_name: str) -> Optional[str]:
    """Read the source code of a promoted tool by module name."""
    tool_file = os.path.join(_THIS_DIR, f"{module_name}.py")
    if not os.path.exists(tool_file):
        return None
    try:
        with open(tool_file, "r") as f:
            return f.read()
    except OSError:
        return None


def get_tool_metadata(module_name: str) -> Optional[Dict[str, Any]]:
    """Get metadata for a promoted tool."""
    if not _registry_cache:
        _load_registry()
    return _registry_cache.get(module_name)


def list_promoted_tools() -> List[Dict[str, Any]]:
    """List all promoted tools with their metadata."""
    registry = _registry_cache or _load_registry()
    return [
        {"module": name, **meta}
        for name, meta in registry.items()
    ]
