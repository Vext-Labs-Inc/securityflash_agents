"""
Swarm Manager - Coordinates autonomous agent pool.

Responsibilities:
- Spawn/kill agents to maintain target count
- Monitor agent health via heartbeats
- Assign programs to agents
- Route findings to validator pool
"""
from .manager import SwarmManager

__all__ = ["SwarmManager"]
