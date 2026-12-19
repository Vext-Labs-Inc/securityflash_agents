"""
VEXT Brain - NLP Capabilities Module

Natural language processing for security analysis, prompt optimization,
and report generation. All modules are numpy-based for fast inference.

Components (Phase 1):
- ml.nlp.cot_reasoning: Chain-of-thought reasoning for LLM decisions (#45)
- ml.nlp.semantic_similarity: TF-IDF semantic similarity scoring (#46)
- ml.nlp.few_shot_classifier: Few-shot vulnerability classification (#48)

Components (Phase 2):
- ml.nlp.tool_embeddings: TF-IDF tool description embeddings (#42)
- ml.nlp.response_nlp: HTTP response NLP analyzer (48-dim features) (#43)
- ml.nlp.security_ner: Security named entity recognition (#47)

Components (Phase 3):
- ml.nlp.cross_attention: Multi-head cross-attention mechanism (#44)
- ml.nlp.prompt_optimizer: Thompson Sampling prompt template optimization (#49)
- ml.nlp.report_generator: Structured vulnerability report generation (#50)

Components (Phase 4):
- ml.nlp.knowledge_distill: Teacher-student knowledge distillation (#51)
- ml.nlp.multilingual: Multi-lingual text encoding via char n-grams (#52)
"""
