"""
Module entrypoint for SecurityFlash Agents Service.

Usage:
    python -m apps
    python -m apps.worker
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import and run entrypoint
from entrypoint import main

if __name__ == "__main__":
    main()
