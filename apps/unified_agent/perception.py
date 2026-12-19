"""
VEXT Agent Perception Layer

Integrates dormant ML modules into the autonomous agent's observation pipeline:
  - Security NER: Extract CVEs, tech stack, versions from tool output
  - Screenshot Analysis: Classify page types from browser screenshots
  - Visual Grounding: Ground text queries to visual regions
  - RAG Context: Retrieve relevant CVE/exploit knowledge for current context
  - Anomaly Detection: Flag unusual server responses

All modules are lazy-loaded and fail gracefully if dependencies are missing.
Feature-flagged via VEXT_PERCEPTION_ENABLED (default: true when available).

Usage in autonomous_agent.py:
    from apps.unified_agent.perception import AgentPerception

    self._perception = AgentPerception()

    # After tool execution:
    enrichment = self._perception.enrich_tool_output(stdout, stderr)
    # enrichment = {"cves": [...], "technologies": {...}, "entities": [...]}

    # After browser navigation:
    page_analysis = self._perception.analyze_screenshot(screenshot_bytes)
    # page_analysis = {"page_type": "login_form", "confidence": 0.92, ...}

    # Before LLM decision:
    rag_context = self._perception.get_rag_context(phase, tech_stack, endpoint)
    # rag_context = "Relevant knowledge: CVE-2022-22965 affects Spring..."
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

PERCEPTION_ENABLED = os.getenv("VEXT_PERCEPTION_ENABLED", "true").lower() in ("true", "1")


class AgentPerception:
    """
    Unified perception layer for autonomous agents.

    Wraps multiple ML modules (NER, CV, RAG) behind a single interface.
    All components are optional — missing dependencies are handled gracefully.
    """

    def __init__(
        self,
        run_id: str = "",
        redis_url: Optional[str] = None,
    ):
        self._run_id = run_id
        self._redis_url = redis_url or os.getenv("REDIS_URL")

        # Lazy-initialized components
        self._ner = None
        self._screenshot_analyzer = None
        self._visual_grounding = None
        self._graph_rag = None
        self._ood_detector = None
        self._few_shot = None
        self._prompt_optimizer = None

        # Stats
        self._ner_calls = 0
        self._cv_calls = 0
        self._rag_calls = 0

        if PERCEPTION_ENABLED:
            self._init_components()

    def _init_components(self):
        """Lazy-initialize all perception components."""
        # Security NER
        try:
            from ml.nlp.security_ner import SecurityNER
            self._ner = SecurityNER()
            logger.info("Security NER loaded")
        except Exception as e:
            logger.debug("Security NER not available: %s", e)

        # Screenshot Analysis
        try:
            from ml.cv.screenshot_analysis import ScreenshotAnalysis
            self._screenshot_analyzer = ScreenshotAnalysis()
            logger.info("Screenshot analysis loaded")
        except Exception as e:
            logger.debug("Screenshot analysis not available: %s", e)

        # Visual Grounding
        try:
            from ml.cv.visual_grounding import VisualGrounding
            self._visual_grounding = VisualGrounding()
            logger.info("Visual grounding loaded")
        except Exception as e:
            logger.debug("Visual grounding not available: %s", e)

        # GraphRAG (knowledge retrieval)
        try:
            from apps.knowledge.graph_rag import GraphRAG
            self._graph_rag = GraphRAG(
                run_id=self._run_id,
                redis_url=self._redis_url,
            )
            logger.info("GraphRAG loaded")
        except Exception as e:
            logger.debug("GraphRAG not available: %s", e)

        # OOD Detector (anomaly detection)
        try:
            from ml.robust.ood_detector import OODDetector
            self._ood_detector = OODDetector()
            logger.info("OOD detector loaded")
        except Exception as e:
            logger.debug("OOD detector not available: %s", e)

        # Few-Shot Classifier
        try:
            from ml.nlp.few_shot_classifier import FewShotClassifier
            self._few_shot = FewShotClassifier()
            logger.info("Few-shot classifier loaded")
        except Exception as e:
            logger.debug("Few-shot classifier not available: %s", e)

        # Prompt Optimizer
        try:
            from ml.nlp.prompt_optimizer import PromptOptimizer
            self._prompt_optimizer = PromptOptimizer()
            logger.info("Prompt optimizer loaded")
        except Exception as e:
            logger.debug("Prompt optimizer not available: %s", e)

    # ── NER: Entity Extraction from Tool Output ──────────────────────────────

    def enrich_tool_output(
        self,
        stdout: str = "",
        stderr: str = "",
    ) -> Dict[str, Any]:
        """
        Extract security-relevant entities from tool output.

        Returns:
            {
                "cves": ["CVE-2022-22965", ...],
                "technologies": {"web_server": ["nginx/1.18"], "framework": ["Spring"]},
                "entities": [("192.168.1.1", "IP"), ("admin", "username"), ...],
                "vuln_indicators": ["sqli", "xss"],
            }
        """
        if not self._ner:
            return {"cves": [], "technologies": {}, "entities": [], "vuln_indicators": []}

        try:
            self._ner_calls += 1
            text = f"{stdout}\n{stderr}".strip()
            if not text:
                return {"cves": [], "technologies": {}, "entities": [], "vuln_indicators": []}

            entities = self._ner.extract(text)
            cves = self._ner.extract_cves(text)
            technologies = self._ner.extract_technologies(text)

            # Extract vulnerability indicators
            vuln_indicators = []
            entity_types = {etype for _, etype in entities}
            for vtype in ["sqli", "xss", "ssrf", "lfi", "rce", "xxe", "ssti", "idor"]:
                if vtype in entity_types:
                    vuln_indicators.append(vtype)

            return {
                "cves": cves,
                "technologies": technologies,
                "entities": entities[:50],  # Cap entity list
                "vuln_indicators": vuln_indicators,
            }

        except Exception as e:
            logger.debug("NER enrichment failed: %s", e)
            return {"cves": [], "technologies": {}, "entities": [], "vuln_indicators": []}

    # ── CV: Screenshot Analysis ──────────────────────────────────────────────

    def analyze_screenshot(
        self,
        screenshot_data: bytes,
    ) -> Dict[str, Any]:
        """
        Analyze a browser screenshot to classify the page type.

        Returns:
            {
                "page_type": "login_form" | "error_page" | "admin_panel" | ...,
                "confidence": 0.92,
                "elements": {
                    "has_form": True,
                    "has_error": False,
                    "has_input": True,
                    "complexity": 0.65,
                },
            }
        """
        if not self._screenshot_analyzer:
            return {"page_type": "unknown", "confidence": 0.0, "elements": {}}

        try:
            self._cv_calls += 1
            import numpy as np

            # Convert bytes to numpy array
            # Screenshots come as PNG bytes — decode to pixel array
            try:
                from PIL import Image
                import io
                img = Image.open(io.BytesIO(screenshot_data))
                pixel_data = np.array(img)
            except ImportError:
                # No PIL — try raw interpretation
                pixel_data = np.frombuffer(screenshot_data, dtype=np.uint8)

            page_type, confidence = self._screenshot_analyzer.classify(pixel_data)
            elements = self._screenshot_analyzer.detect_elements(pixel_data)

            return {
                "page_type": page_type,
                "confidence": float(confidence),
                "elements": elements,
            }

        except Exception as e:
            logger.debug("Screenshot analysis failed: %s", e)
            return {"page_type": "unknown", "confidence": 0.0, "elements": {}}

    def ground_text_to_region(
        self,
        text_query: str,
        visual_features: Any,
    ) -> List[Tuple[int, float]]:
        """
        Ground a text query to visual regions in a screenshot.

        Returns list of (region_idx, relevance_score) tuples.
        """
        if not self._visual_grounding:
            return []

        try:
            return self._visual_grounding.ground(text_query, visual_features)
        except Exception as e:
            logger.debug("Visual grounding failed: %s", e)
            return []

    # ── RAG: Knowledge Retrieval ─────────────────────────────────────────────

    def get_rag_context(
        self,
        phase: str = "",
        tech_stack: Optional[List[str]] = None,
        endpoint: str = "",
        waf_vendor: str = "",
        recent_failures: Optional[List[str]] = None,
        vulnerability_type: str = "",
    ) -> str:
        """
        Retrieve relevant knowledge for the current context.

        Returns a formatted context string (max 2KB) suitable for
        injection into the LLM prompt.
        """
        if not self._graph_rag:
            return ""

        try:
            self._rag_calls += 1
            result = self._graph_rag.query({
                "endpoint": endpoint,
                "tech_stack": tech_stack or [],
                "phase": phase,
                "waf_vendor": waf_vendor,
                "recent_failures": recent_failures or [],
                "vulnerability_type": vulnerability_type,
            })

            return result.get("combined_context", "")

        except Exception as e:
            logger.debug("RAG context retrieval failed: %s", e)
            return ""

    # ── Anomaly Detection ────────────────────────────────────────────────────

    def is_response_anomalous(
        self,
        response_features: Any,
    ) -> Tuple[bool, float]:
        """
        Check if a server response is anomalous (potentially interesting).

        Returns (is_anomalous, anomaly_score).
        """
        if not self._ood_detector:
            return False, 0.0

        try:
            import numpy as np
            if not isinstance(response_features, np.ndarray):
                return False, 0.0
            return self._ood_detector.detect(response_features)
        except Exception as e:
            logger.debug("Anomaly detection failed: %s", e)
            return False, 0.0

    # ── Prompt Optimization ──────────────────────────────────────────────────

    def select_prompt_template(
        self,
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Select the best prompt template variant for the current context.

        Uses Thompson Sampling to learn which prompts produce better results.
        """
        if not self._prompt_optimizer:
            return None

        try:
            return self._prompt_optimizer.select_template(context or {})
        except Exception as e:
            logger.debug("Prompt optimization failed: %s", e)
            return None

    def update_prompt_reward(self, template_name: str, reward: float, context: Optional[Dict] = None):
        """Update prompt template with reward signal from execution result."""
        if self._prompt_optimizer:
            try:
                self._prompt_optimizer.update(template_name, reward, context or {})
            except Exception:
                pass

    # ── Few-Shot Classification ──────────────────────────────────────────────

    def classify_response(
        self,
        embedding: Any,
    ) -> Optional[Tuple[str, float]]:
        """
        Classify an HTTP response using few-shot learning.

        Returns (class_name, confidence) or None if not available.
        """
        if not self._few_shot:
            return None

        try:
            return self._few_shot.classify(embedding)
        except Exception:
            return None

    # ── Stats ────────────────────────────────────────────────────────────────

    def log_stats(self):
        """Log perception layer statistics."""
        components = []
        if self._ner:
            components.append(f"NER({self._ner_calls} calls)")
        if self._screenshot_analyzer:
            components.append(f"CV({self._cv_calls} calls)")
        if self._graph_rag:
            components.append(f"RAG({self._rag_calls} calls)")
        if self._ood_detector:
            components.append("OOD")
        if self._few_shot:
            components.append("FewShot")
        if self._prompt_optimizer:
            components.append("PromptOpt")

        if components:
            logger.info("Perception layer: %s", " | ".join(components))
        else:
            logger.debug("Perception layer: no components loaded")

    @property
    def has_ner(self) -> bool:
        return self._ner is not None

    @property
    def has_cv(self) -> bool:
        return self._screenshot_analyzer is not None

    @property
    def has_rag(self) -> bool:
        return self._graph_rag is not None
