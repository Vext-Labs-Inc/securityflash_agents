# Federated Learning — Architecture Decision Record

## Status: NOT APPLICABLE

## Context

IBM's ML guide recommends federated learning for distributed ML systems.
VEXT was evaluated against this recommendation.

## Decision

Federated learning is **not applicable** to VEXT's architecture for the
following reasons:

1. **Single data owner**: All training data is owned and controlled by
   VEXT. There are no external parties contributing training data that
   would benefit from federated aggregation.

2. **Single cluster**: All training runs on a single EKS cluster
   (`vext-prod-eks`). There is no need to train across geographically
   distributed nodes while keeping data local.

3. **Security constraints**: VEXT trains on security-sensitive data
   (vulnerability findings, attack traces, target configurations).
   Model gradients could leak information about specific targets.
   Sharing model updates across tenants would be a security risk.

4. **Centralized pipeline**: The flywheel export → S3 → CronJob training
   pipeline is inherently centralized. Data flows from production DB to
   S3 bucket to training job — no distribution needed.

## Alternative

VEXT achieves the *goals* of federated learning (privacy, data locality)
through:

- **Namespace isolation**: Preprod and prod data stay in separate namespaces
- **S3 bucket policies**: Training data bucket restricted to orchestrator SA
- **Append-only traces**: `training_traces` table has mutation trigger protection
- **Redaction pipeline**: PII/credentials stripped during flywheel export

## Review Date

This decision should be revisited if VEXT introduces multi-tenant
model training or cross-organization learning.
