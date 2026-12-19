"""
VEXT Brain - ML Infrastructure Module

Shared infrastructure for model management, experiment tracking,
feature computation, and deployment pipelines.

Components (Phase 1):
- ml.infra.model_registry: Versioned model storage and rollback (#95)

Components (Phase 2):
- ml.infra.experiment_tracker: File-based experiment tracking (#96)
- ml.infra.feature_store: Centralized feature computation with caching (#97)

Components (Phase 4):
- ml.infra.online_pipeline: End-to-end online learning pipeline (#98)
- ml.infra.ab_testing: Statistical A/B testing framework (#99)

Components (Phase 5):
- ml.infra.distributed_train: Distributed training coordinator (#100)
- ml.infra.auto_hparam: TPE-based hyperparameter optimization (#101)
"""
