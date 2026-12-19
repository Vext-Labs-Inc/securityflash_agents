"""VEXT Threat Intelligence Layer.

Provides unified access to external threat intelligence APIs including
Shodan, Censys, GreyNoise, SecurityTrails, GitHub, and ExploitDB.

Each client implements rate limiting, caching, and graceful degradation
when API keys are not configured. The IntelligenceAggregator orchestrates
all clients in parallel and formats results for agent consumption.
"""
