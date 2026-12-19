"""
Entry point for worker runtime when run as module: python -m apps.workers.runner
"""
from apps.workers.runner import worker_main

if __name__ == "__main__":
    worker_main()
