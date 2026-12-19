"""
LLM Rate Limiter - prevents 70+ workers from spamming Ollama.
Uses token bucket algorithm for per-minute rate limiting.
"""
import time
import threading
from typing import Dict, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class LLMRateLimiter:
    """
    Token bucket rate limiter for LLM calls.
    Prevents overwhelming Ollama with concurrent requests.
    """

    def __init__(self, calls_per_minute: int = 60):
        self.calls_per_minute = calls_per_minute
        self.tokens = calls_per_minute
        self.last_refill = time.time()
        self.lock = threading.Lock()
        self.refill_interval = 60.0  # 1 minute

    def acquire(self, wait: bool = True, timeout: float = 30.0) -> bool:
        """
        Acquire a token for an LLM call.
        
        Args:
            wait: If True, wait until token available. If False, return immediately.
            timeout: Maximum time to wait (seconds)
        
        Returns:
            True if token acquired, False otherwise
        """
        start_time = time.time()
        
        with self.lock:
            while True:
                # Refill tokens
                now = time.time()
                elapsed = now - self.last_refill
                
                if elapsed >= self.refill_interval:
                    # Refill: add tokens based on elapsed time
                    tokens_to_add = int((elapsed / self.refill_interval) * self.calls_per_minute)
                    self.tokens = min(self.calls_per_minute, self.tokens + tokens_to_add)
                    self.last_refill = now
                    logger.debug(f"Rate limiter refilled: {self.tokens}/{self.calls_per_minute} tokens")

                # Check if token available
                if self.tokens > 0:
                    self.tokens -= 1
                    logger.debug(f"Token acquired: {self.tokens}/{self.calls_per_minute} remaining")
                    return True

                # No token available
                if not wait:
                    logger.debug("No token available, not waiting")
                    return False

                # Check timeout
                elapsed_wait = time.time() - start_time
                if elapsed_wait >= timeout:
                    logger.warning(f"Rate limiter timeout after {timeout}s")
                    return False

                # Wait a bit before checking again
                time.sleep(0.1)

    def get_available_tokens(self) -> int:
        """Get current number of available tokens (for monitoring)."""
        with self.lock:
            # Refill if needed
            now = time.time()
            elapsed = now - self.last_refill
            if elapsed >= self.refill_interval:
                tokens_to_add = int((elapsed / self.refill_interval) * self.calls_per_minute)
                self.tokens = min(self.calls_per_minute, self.tokens + tokens_to_add)
                self.last_refill = now
            return self.tokens


# Global rate limiter instance (shared across all agents)
_global_rate_limiter: Optional[LLMRateLimiter] = None
_rate_limiter_lock = threading.Lock()


def get_rate_limiter(calls_per_minute: int = 60) -> LLMRateLimiter:
    """Get or create global rate limiter instance."""
    global _global_rate_limiter
    
    with _rate_limiter_lock:
        if _global_rate_limiter is None:
            _global_rate_limiter = LLMRateLimiter(calls_per_minute=calls_per_minute)
            logger.info(f"Created global LLM rate limiter: {calls_per_minute} calls/minute")
        return _global_rate_limiter


def reset_rate_limiter(calls_per_minute: int = 60):
    """Reset global rate limiter (for testing or reconfiguration)."""
    global _global_rate_limiter
    
    with _rate_limiter_lock:
        _global_rate_limiter = LLMRateLimiter(calls_per_minute=calls_per_minute)
        logger.info(f"Reset global LLM rate limiter: {calls_per_minute} calls/minute")
