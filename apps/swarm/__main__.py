"""
Entry point for swarm worker when run as module: python -m apps.agents.swarm.worker

This allows the worker to be run as:
    python -m apps.agents.swarm.worker
"""
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from apps.swarm.worker import main

if __name__ == "__main__":
    main()
