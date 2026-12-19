"""
Novelty Classifier — determines if a finding is known, variant, or truly novel.

Uses pgvector similarity search against TechniqueCard embeddings to find
the nearest known vulnerability pattern, then LLM reasoning to determine
if the finding represents something genuinely new.
"""
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text

logger = logging.getLogger(__name__)


@dataclass
class NoveltyVerdict:
    """Classification of whether a finding is novel."""
    verdict: str                  # KNOWN_VARIANT, NOVEL_VARIANT, NOVEL_CLASS
    nearest_cwe: Optional[str]    # CWE-79, CWE-89, etc.
    similarity_score: float       # Cosine similarity to nearest known pattern (0.0-1.0)
    reasoning: str                # LLM explanation of novelty assessment
    suggested_class_name: str     # e.g., "Semantic Type Confusion in GraphQL Resolvers"
    confidence: float             # How confident in this classification (0.0-1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "nearest_cwe": self.nearest_cwe,
            "similarity_score": self.similarity_score,
            "reasoning": self.reasoning,
            "suggested_class_name": self.suggested_class_name,
            "confidence": self.confidence,
        }


class NoveltyClassifier:
    """Classifies whether a finding represents a known or novel vulnerability pattern.

    Three-tier classification:
    - KNOWN_VARIANT: similarity > 0.7 to existing CWE (this is a known bug class)
    - NOVEL_VARIANT: similarity 0.3-0.7 (new twist on known class)
    - NOVEL_CLASS: similarity < 0.3 (potentially new vulnerability class)
    """

    NOVEL_THRESHOLD = 0.3
    VARIANT_THRESHOLD = 0.7

    def __init__(self, db_session, llm_provider):
        self.db = db_session
        self.llm = llm_provider

    def classify(self, finding_description: str, exploit_evidence: Dict,
                 tech_stack: List[str]) -> NoveltyVerdict:
        """Classify a finding's novelty against known vulnerability patterns.

        1. Search TechniqueCard table via pgvector for nearest matches
        2. Apply threshold-based initial classification
        3. LLM deep reasoning for potentially novel findings
        """
        # Step 1: Find nearest known patterns via pgvector
        nearest_patterns = self._search_nearest_patterns(finding_description)

        if not nearest_patterns:
            # No technique cards with embeddings — can't classify
            return NoveltyVerdict(
                verdict="NOVEL_CLASS",
                nearest_cwe=None,
                similarity_score=0.0,
                reasoning="No technique cards available for comparison",
                suggested_class_name=self._suggest_class_name(finding_description),
                confidence=0.3,
            )

        top_match = nearest_patterns[0]
        top_similarity = top_match["similarity"]
        nearest_cwe = self._extract_cwe(top_match.get("cwe_ids"))

        # Step 2: Threshold-based initial classification
        if top_similarity > self.VARIANT_THRESHOLD:
            return NoveltyVerdict(
                verdict="KNOWN_VARIANT",
                nearest_cwe=nearest_cwe,
                similarity_score=top_similarity,
                reasoning=f"Closely matches known pattern: {top_match['name']} (similarity: {top_similarity:.2f})",
                suggested_class_name=top_match["name"],
                confidence=top_similarity,
            )

        # Step 3: LLM deep reasoning for potentially novel findings
        return self._llm_novelty_reasoning(
            finding_description, exploit_evidence,
            nearest_patterns, top_similarity, nearest_cwe, tech_stack,
        )

    def _search_nearest_patterns(self, finding_description: str) -> List[Dict]:
        """Search TechniqueCard table for nearest patterns via pgvector."""
        try:
            # First check if any technique cards have embeddings
            has_embeddings = self.db.execute(sa_text(
                "SELECT COUNT(*) FROM technique_cards WHERE embedding IS NOT NULL"
            )).scalar()

            if not has_embeddings:
                # Fall back to text-based search
                return self._text_search_patterns(finding_description)

            # Generate embedding for the finding
            embedding = self._generate_embedding(finding_description)
            if not embedding:
                return self._text_search_patterns(finding_description)

            # pgvector cosine similarity search
            rows = self.db.execute(sa_text("""
                SELECT id, name, description, cwe_ids, category,
                       1 - (embedding <=> :query_embedding::vector) as similarity
                FROM technique_cards
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> :query_embedding::vector
                LIMIT 5
            """), {"query_embedding": str(embedding)}).fetchall()

            return [
                {
                    "id": str(row.id),
                    "name": row.name,
                    "description": row.description,
                    "cwe_ids": row.cwe_ids,
                    "category": row.category,
                    "similarity": float(row.similarity),
                }
                for row in rows
            ]
        except Exception as e:
            logger.warning("pgvector search failed: %s, falling back to text search", e)
            return self._text_search_patterns(finding_description)

    def _text_search_patterns(self, finding_description: str) -> List[Dict]:
        """Fallback: text-based pattern matching when pgvector isn't available."""
        keywords = finding_description.lower().split()[:10]
        conditions = " OR ".join(f"LOWER(description) LIKE '%{kw}%'" for kw in keywords if len(kw) > 3)

        if not conditions:
            return []

        try:
            rows = self.db.execute(sa_text(f"""
                SELECT id, name, description, cwe_ids, category
                FROM technique_cards
                WHERE {conditions}
                LIMIT 5
            """)).fetchall()

            return [
                {
                    "id": str(row.id),
                    "name": row.name,
                    "description": row.description,
                    "cwe_ids": row.cwe_ids,
                    "category": row.category,
                    "similarity": 0.5,  # Approximate for text match
                }
                for row in rows
            ]
        except Exception as e:
            logger.warning("Text search failed: %s", e)
            return []

    def _generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate a 768D embedding for the finding description."""
        try:
            return self.llm.embed(text)
        except Exception as e:
            logger.warning("Embedding generation failed: %s", e)
            return None

    def _llm_novelty_reasoning(self, finding_description: str, exploit_evidence: Dict,
                                nearest_patterns: List[Dict], top_similarity: float,
                                nearest_cwe: Optional[str], tech_stack: List[str]) -> NoveltyVerdict:
        """Use LLM to reason about whether this finding is truly novel."""
        nearest_summary = "\n".join(
            f"- {p['name']} (CWE: {self._extract_cwe(p.get('cwe_ids'))}, similarity: {p['similarity']:.2f}): {p['description'][:150]}"
            for p in nearest_patterns[:3]
        )

        prompt = f"""You are a vulnerability research expert classifying a new finding.

FINDING DESCRIPTION:
{finding_description}

EXPLOIT EVIDENCE:
{json.dumps(exploit_evidence, indent=2)[:2000]}

TECHNOLOGY STACK: {', '.join(tech_stack) if tech_stack else 'unknown'}

NEAREST KNOWN PATTERNS:
{nearest_summary}

TOP SIMILARITY SCORE: {top_similarity:.3f}

Classify this finding:
1. KNOWN_VARIANT — This is clearly an instance of a well-documented vulnerability class
2. NOVEL_VARIANT — This is a NEW twist on an existing class (new attack vector, new context, new bypass)
3. NOVEL_CLASS — This may represent an ENTIRELY NEW vulnerability class not in existing taxonomies

Respond as JSON:
{{
    "verdict": "KNOWN_VARIANT|NOVEL_VARIANT|NOVEL_CLASS",
    "reasoning": "2-3 sentence explanation",
    "suggested_class_name": "Short descriptive name for this pattern",
    "confidence": 0.0-1.0
}}"""

        try:
            response = self.llm.generate(prompt, structured=True)
            initial = "NOVEL_VARIANT" if top_similarity < self.VARIANT_THRESHOLD else "NOVEL_CLASS"
            return NoveltyVerdict(
                verdict=response.get("verdict", initial),
                nearest_cwe=nearest_cwe,
                similarity_score=top_similarity,
                reasoning=response.get("reasoning", "LLM classification"),
                suggested_class_name=response.get("suggested_class_name", "Unknown Pattern"),
                confidence=response.get("confidence", 0.5),
            )
        except Exception as e:
            logger.warning("LLM novelty reasoning failed: %s", e)
            verdict = "NOVEL_CLASS" if top_similarity < self.NOVEL_THRESHOLD else "NOVEL_VARIANT"
            return NoveltyVerdict(
                verdict=verdict,
                nearest_cwe=nearest_cwe,
                similarity_score=top_similarity,
                reasoning=f"Automated classification (LLM unavailable): similarity={top_similarity:.2f}",
                suggested_class_name=self._suggest_class_name(finding_description),
                confidence=0.4,
            )

    def _extract_cwe(self, cwe_ids: Any) -> Optional[str]:
        """Extract the first CWE ID from a list or JSON."""
        if isinstance(cwe_ids, list) and cwe_ids:
            return cwe_ids[0]
        if isinstance(cwe_ids, str):
            try:
                parsed = json.loads(cwe_ids)
                return parsed[0] if parsed else None
            except (json.JSONDecodeError, IndexError):
                return cwe_ids if cwe_ids.startswith("CWE-") else None
        return None

    def _suggest_class_name(self, description: str) -> str:
        """Generate a suggested class name from the description."""
        words = description.split()[:8]
        return " ".join(w.capitalize() for w in words if len(w) > 2)
