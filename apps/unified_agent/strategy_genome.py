"""
Strategy Genome -- Genetic algorithm for evolving attack strategies.

Generalizes the PayloadEvolutionEngine pattern (from payload_evolution.py)
to entire attack strategies: tool sequences, tool parameters, browser/CLI
ratios, and reflection thresholds.

Each agent specialty maintains a population of StrategyGenome instances.
Fitness is computed from real run outcomes (validated findings, endpoint
coverage, adaptation success, time efficiency). Populations evolve via
tournament selection, single-point crossover, and mutation operators.

Populations persist in Redis (hot path) and are periodically flushed to
client_memory (cold persistence) under the STRATEGY_GENOME key.

Feature flag: STRATEGY_GENOME_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

STRATEGY_GENOME_ENABLED = os.getenv(
    "STRATEGY_GENOME_ENABLED", "false"
).lower() in ("true", "1")

_POPULATION_SIZE = 20
_TOURNAMENT_K = 3
_ELITE_FRACTION = 0.10  # top 10% preserved unchanged
_MUTATION_RATE = 0.30
_REDIS_KEY_PREFIX = "strategy_genome"
_CLIENT_MEMORY_KEY = "STRATEGY_GENOME"

# Seed tool sequences per specialty (derived from existing role warmup chains)
_SEED_STRATEGIES: Dict[str, List[List[str]]] = {
    "INJECTION": [
        ["sqlmap", "commix"],
        ["commix", "sqlmap"],
        ["sqlmap"],
    ],
    "XSS": [
        ["dalfox", "crlfuzz"],
        ["crlfuzz", "dalfox"],
        ["dalfox"],
    ],
    "RECON": [
        ["subfinder", "dnsx", "naabu", "katana", "linkfinder", "trufflehog"],
        ["subfinder", "dnsx", "naabu"],
        ["katana", "linkfinder"],
    ],
    "ENUMERATOR": [
        ["gobuster", "arjun", "httpx", "kiterunner"],
        ["gobuster", "httpx"],
        ["arjun", "kiterunner"],
    ],
    "SCANNER": [
        ["nuclei", "dalfox", "crlfuzz", "sslyze", "testssl", "semgrep", "trivy", "secretfinder"],
        ["nuclei", "semgrep", "trivy"],
        ["dalfox", "crlfuzz", "sslyze"],
    ],
    "API": [
        ["arjun", "kiterunner", "nuclei"],
        ["kiterunner", "arjun"],
    ],
    "AUTH": [
        ["httpx", "nuclei"],
    ],
}

# Default seed for specialties not in _SEED_STRATEGIES
_DEFAULT_SEED = [["nuclei", "httpx"], ["httpx"]]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StrategyGenome:
    """A single evolved attack strategy."""
    genome_id: str = ""
    tool_sequence: List[str] = field(default_factory=list)
    tool_params: Dict[str, Any] = field(default_factory=dict)
    browser_ratio: float = 0.5        # fraction of iterations spent in browser vs CLI
    reflection_threshold: float = 3.0  # failures before triggering reflection
    fitness: float = 0.0
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.genome_id:
            self.genome_id = f"sg-{uuid.uuid4().hex[:10]}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "tool_sequence": self.tool_sequence,
            "tool_params": self.tool_params,
            "browser_ratio": self.browser_ratio,
            "reflection_threshold": self.reflection_threshold,
            "fitness": self.fitness,
            "generation": self.generation,
            "parent_ids": self.parent_ids,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StrategyGenome":
        return cls(
            genome_id=d.get("genome_id", ""),
            tool_sequence=d.get("tool_sequence", []),
            tool_params=d.get("tool_params", {}),
            browser_ratio=float(d.get("browser_ratio", 0.5)),
            reflection_threshold=float(d.get("reflection_threshold", 3.0)),
            fitness=float(d.get("fitness", 0.0)),
            generation=int(d.get("generation", 0)),
            parent_ids=d.get("parent_ids", []),
        )


@dataclass
class StrategyPopulation:
    """A population of strategy genomes for one specialty."""
    specialty: str = ""
    generation: int = 0
    genomes: List[StrategyGenome] = field(default_factory=list)
    best_fitness: float = 0.0
    avg_fitness: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "specialty": self.specialty,
            "generation": self.generation,
            "genomes": [g.to_dict() for g in self.genomes],
            "best_fitness": self.best_fitness,
            "avg_fitness": self.avg_fitness,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StrategyPopulation":
        pop = cls(
            specialty=d.get("specialty", ""),
            generation=int(d.get("generation", 0)),
            best_fitness=float(d.get("best_fitness", 0.0)),
            avg_fitness=float(d.get("avg_fitness", 0.0)),
        )
        pop.genomes = [
            StrategyGenome.from_dict(g) for g in d.get("genomes", [])
        ]
        return pop


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class StrategyEvolutionEngine:
    """Evolves attack strategies using a genetic algorithm.

    Populations are stored per-specialty in Redis for fast access,
    with periodic flush to ``client_memory`` for cold persistence.
    """

    def __init__(self, redis_client=None):
        self._redis = redis_client
        self._populations: Dict[str, StrategyPopulation] = {}
        self._load_from_redis()

    # ------------------------------------------------------------------
    # Population lifecycle
    # ------------------------------------------------------------------

    def initialize_population(
        self, specialty: str, context: str = "",
    ) -> StrategyPopulation:
        """Create a new population of 20 genomes from seed strategies.

        Seeds are derived from the existing ROLE_WARMUP_CHAINS patterns
        defined in ``_SEED_STRATEGIES``.
        """
        key = specialty.upper()
        if key in self._populations:
            return self._populations[key]

        seeds = _SEED_STRATEGIES.get(key, _DEFAULT_SEED)
        genomes: List[StrategyGenome] = []

        # Create genomes from seeds
        for seq in seeds:
            genomes.append(StrategyGenome(
                tool_sequence=list(seq),
                browser_ratio=round(random.uniform(0.3, 0.7), 2),
                reflection_threshold=round(random.uniform(2.0, 5.0), 1),
                fitness=0.3,
                generation=0,
            ))

        # Fill remaining with mutations of seeds
        while len(genomes) < _POPULATION_SIZE:
            parent_seq = random.choice(seeds)
            mutated = self._mutate_sequence(list(parent_seq))
            genomes.append(StrategyGenome(
                tool_sequence=mutated,
                browser_ratio=round(random.uniform(0.2, 0.8), 2),
                reflection_threshold=round(random.uniform(1.5, 6.0), 1),
                fitness=0.2,
                generation=0,
            ))

        pop = StrategyPopulation(
            specialty=key,
            generation=0,
            genomes=genomes[:_POPULATION_SIZE],
        )
        self._populations[key] = pop
        self._save_to_redis(key)

        logger.info(
            "StrategyGenome: initialized %s population with %d genomes",
            key, len(pop.genomes),
        )
        return pop

    # ------------------------------------------------------------------
    # Strategy selection
    # ------------------------------------------------------------------

    def get_strategy(
        self, specialty: str, mode: str = "mixed",
    ) -> StrategyGenome:
        """Select a strategy genome for the given specialty.

        Modes:
        - ``elite``: top 10% only
        - ``explore``: random selection
        - ``mixed``: 70% elite, 30% random (default)
        """
        key = specialty.upper()
        pop = self._populations.get(key)
        if not pop or not pop.genomes:
            pop = self.initialize_population(specialty)

        sorted_genomes = sorted(pop.genomes, key=lambda g: g.fitness, reverse=True)
        elite_count = max(1, int(len(sorted_genomes) * _ELITE_FRACTION))

        if mode == "elite":
            return random.choice(sorted_genomes[:elite_count])
        elif mode == "explore":
            return random.choice(sorted_genomes)
        else:  # mixed
            if random.random() < 0.7:
                return random.choice(sorted_genomes[:elite_count])
            return random.choice(sorted_genomes)

    # ------------------------------------------------------------------
    # Fitness updates
    # ------------------------------------------------------------------

    def report_result(
        self, specialty: str, genome_id: str, metrics: Dict[str, Any],
    ) -> None:
        """Update a genome's fitness based on run outcome metrics.

        Expected metrics keys:
        - findings_validated (int)
        - endpoints_covered (int)
        - adaptation_success (float, 0-1)
        - time_efficiency (float, 0-1)
        """
        key = specialty.upper()
        pop = self._populations.get(key)
        if not pop:
            return

        target = None
        for g in pop.genomes:
            if g.genome_id == genome_id:
                target = g
                break

        if not target:
            logger.debug(
                "StrategyGenome: genome %s not found in %s", genome_id, key,
            )
            return

        # Weighted fitness calculation
        fv = float(metrics.get("findings_validated", 0))
        ec = float(metrics.get("endpoints_covered", 0))
        ad = float(metrics.get("adaptation_success", 0))
        te = float(metrics.get("time_efficiency", 0))

        # Normalize findings and endpoints to 0-1 range (cap at 20 and 100)
        fv_norm = min(fv / 20.0, 1.0)
        ec_norm = min(ec / 100.0, 1.0)

        new_fitness = (
            fv_norm * 0.5
            + ec_norm * 0.2
            + ad * 0.2
            + te * 0.1
        )

        # Exponential moving average with existing fitness
        if target.fitness > 0:
            target.fitness = round(target.fitness * 0.3 + new_fitness * 0.7, 4)
        else:
            target.fitness = round(new_fitness, 4)

        # Update population stats
        fitnesses = [g.fitness for g in pop.genomes]
        pop.best_fitness = max(fitnesses)
        pop.avg_fitness = round(sum(fitnesses) / len(fitnesses), 4)

        self._save_to_redis(key)

    # ------------------------------------------------------------------
    # Evolution
    # ------------------------------------------------------------------

    def evolve_generation(self, specialty: str) -> StrategyPopulation:
        """Evolve the population to the next generation.

        Uses tournament selection (k=3), single-point crossover at tool
        boundary, mutation (add/remove/reorder/perturb) at 30% rate,
        and elite preservation (top 10%).
        """
        key = specialty.upper()
        pop = self._populations.get(key)
        if not pop or len(pop.genomes) < 4:
            return self.initialize_population(specialty)

        sorted_pop = sorted(pop.genomes, key=lambda g: g.fitness, reverse=True)
        elite_count = max(1, int(len(sorted_pop) * _ELITE_FRACTION))

        new_gen: List[StrategyGenome] = []

        # Elite preservation
        for g in sorted_pop[:elite_count]:
            new_gen.append(StrategyGenome(
                tool_sequence=list(g.tool_sequence),
                tool_params=dict(g.tool_params),
                browser_ratio=g.browser_ratio,
                reflection_threshold=g.reflection_threshold,
                fitness=g.fitness * 0.95,  # slight decay
                generation=pop.generation + 1,
                parent_ids=[g.genome_id],
            ))

        # Fill via crossover + mutation
        while len(new_gen) < _POPULATION_SIZE:
            parent_a = self._tournament_select(sorted_pop)
            parent_b = self._tournament_select(sorted_pop)

            child_seq = self._crossover(parent_a.tool_sequence, parent_b.tool_sequence)
            child_br = (parent_a.browser_ratio + parent_b.browser_ratio) / 2.0
            child_rt = (parent_a.reflection_threshold + parent_b.reflection_threshold) / 2.0
            child_params = {**parent_a.tool_params, **parent_b.tool_params}

            # Mutation
            if random.random() < _MUTATION_RATE:
                child_seq = self._mutate_sequence(child_seq)
                child_br = self._perturb(child_br, 0.0, 1.0)
                child_rt = self._perturb(child_rt, 1.0, 10.0)

            new_gen.append(StrategyGenome(
                tool_sequence=child_seq,
                tool_params=child_params,
                browser_ratio=round(child_br, 2),
                reflection_threshold=round(child_rt, 1),
                fitness=0.2,
                generation=pop.generation + 1,
                parent_ids=[parent_a.genome_id, parent_b.genome_id],
            ))

        pop.genomes = new_gen[:_POPULATION_SIZE]
        pop.generation += 1
        fitnesses = [g.fitness for g in pop.genomes]
        pop.best_fitness = max(fitnesses)
        pop.avg_fitness = round(sum(fitnesses) / len(fitnesses), 4)

        self._save_to_redis(key)

        logger.info(
            "StrategyGenome: evolved %s to gen %d — best=%.3f avg=%.3f",
            key, pop.generation, pop.best_fitness, pop.avg_fitness,
        )
        return pop

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def persist_to_client_memory(self, db, customer_id: str) -> None:
        """Flush all populations to client_memory for cold persistence."""
        try:
            from sqlalchemy import text as sa_text
            data = {k: v.to_dict() for k, v in self._populations.items()}
            value = json.dumps(data, default=str)
            db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES (:cid, :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"cid": customer_id, "key": _CLIENT_MEMORY_KEY, "val": value})
            db.commit()
        except Exception as exc:
            logger.warning("StrategyGenome: client_memory persist failed: %s", exc)
            try:
                db.rollback()
            except Exception:
                pass

    def _load_from_redis(self) -> None:
        """Load populations from Redis on init."""
        if not self._redis:
            return
        try:
            keys = self._redis.keys(f"{_REDIS_KEY_PREFIX}:*:population")
            for rkey in keys:
                raw = self._redis.get(rkey)
                if raw:
                    data = json.loads(raw)
                    pop = StrategyPopulation.from_dict(data)
                    if pop.specialty:
                        self._populations[pop.specialty] = pop
            if self._populations:
                logger.debug(
                    "StrategyGenome: loaded %d populations from Redis",
                    len(self._populations),
                )
        except Exception as exc:
            logger.debug("StrategyGenome: Redis load failed: %s", exc)

    def _save_to_redis(self, specialty: str) -> None:
        """Save a population to Redis."""
        if not self._redis:
            return
        pop = self._populations.get(specialty)
        if not pop:
            return
        try:
            rkey = f"{_REDIS_KEY_PREFIX}:{specialty}:population"
            self._redis.set(rkey, json.dumps(pop.to_dict(), default=str))
        except Exception as exc:
            logger.debug("StrategyGenome: Redis save failed: %s", exc)

    # ------------------------------------------------------------------
    # Genetic operators
    # ------------------------------------------------------------------

    def _tournament_select(self, population: List[StrategyGenome]) -> StrategyGenome:
        """Tournament selection -- pick best from k random candidates."""
        tournament = random.sample(
            population, min(_TOURNAMENT_K, len(population)),
        )
        return max(tournament, key=lambda g: g.fitness)

    def _crossover(self, seq_a: List[str], seq_b: List[str]) -> List[str]:
        """Single-point crossover at tool boundary."""
        if len(seq_a) < 2 or len(seq_b) < 2:
            return list(seq_a) if seq_a else list(seq_b)

        point_a = random.randint(1, len(seq_a) - 1)
        point_b = random.randint(1, len(seq_b) - 1)
        child = seq_a[:point_a] + seq_b[point_b:]

        # Deduplicate while preserving order
        seen = set()
        deduped = []
        for t in child:
            if t not in seen:
                seen.add(t)
                deduped.append(t)
        return deduped if deduped else list(seq_a)

    def _mutate_sequence(self, seq: List[str]) -> List[str]:
        """Apply a random mutation: add, remove, reorder, or swap."""
        if not seq:
            return seq

        op = random.choice(["add", "remove", "reorder", "swap"])

        if op == "add":
            # Add a random tool from the global pool
            all_tools = [
                "subfinder", "dnsx", "naabu", "katana", "linkfinder",
                "trufflehog", "gobuster", "arjun", "httpx", "kiterunner",
                "nuclei", "dalfox", "crlfuzz", "sslyze", "testssl",
                "semgrep", "trivy", "secretfinder", "sqlmap", "commix",
            ]
            new_tool = random.choice(all_tools)
            if new_tool not in seq:
                idx = random.randint(0, len(seq))
                seq.insert(idx, new_tool)

        elif op == "remove" and len(seq) > 1:
            seq.pop(random.randint(0, len(seq) - 1))

        elif op == "reorder" and len(seq) > 1:
            i = random.randint(0, len(seq) - 1)
            j = random.randint(0, len(seq) - 1)
            seq[i], seq[j] = seq[j], seq[i]

        elif op == "swap" and len(seq) > 0:
            # Swap one tool for another
            all_tools = [
                "subfinder", "dnsx", "naabu", "katana", "nuclei",
                "dalfox", "sqlmap", "commix", "gobuster", "arjun",
            ]
            idx = random.randint(0, len(seq) - 1)
            new_tool = random.choice(all_tools)
            if new_tool not in seq:
                seq[idx] = new_tool

        return seq

    @staticmethod
    def _perturb(value: float, min_v: float, max_v: float) -> float:
        """Perturb a float value by a small random delta."""
        delta = random.gauss(0, 0.1) * (max_v - min_v)
        return max(min_v, min(max_v, value + delta))
