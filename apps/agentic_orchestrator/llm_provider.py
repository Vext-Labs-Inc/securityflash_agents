"""
LLM Provider compatibility module.

Provides create_llm_provider as an alias for LLMProviderFactory.create()
for backwards compatibility.
"""
from apps.llm.provider_factory import LLMProviderFactory


def create_llm_provider(**kwargs):
    """Create an LLM provider (alias for LLMProviderFactory.create)."""
    return LLMProviderFactory.create(**kwargs)
