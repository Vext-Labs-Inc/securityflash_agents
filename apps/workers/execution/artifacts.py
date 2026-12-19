"""
Artifact management for sandbox execution results.
"""
import hashlib
import os
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def compute_artifact_hash(content: bytes) -> str:
    """Compute SHA-256 hash of artifact content."""
    return hashlib.sha256(content).hexdigest()


def save_artifact(
    run_id: str,
    artifact_name: str,
    content: bytes,
    artifact_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Save execution artifact to disk.
    
    Returns:
        {
            "path": str,
            "hash": str,
            "size": int,
            "created_at": str
        }
    """
    if artifact_dir is None:
        artifact_dir = Path(f"/tmp/securityflash/{run_id}")
    
    artifact_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate safe filename
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in artifact_name)
    artifact_path = artifact_dir / safe_name
    
    # Write content
    artifact_path.write_bytes(content)
    
    # Compute hash
    artifact_hash = compute_artifact_hash(content)
    
    return {
        "path": str(artifact_path),
        "hash": artifact_hash,
        "size": len(content),
        "created_at": datetime.utcnow().isoformat()
    }
