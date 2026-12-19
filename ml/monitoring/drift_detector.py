"""
VEXT Brain — Model Drift Detector

Monitors Brain v2 policy performance over time and alerts on degradation.
Compares recent-window metrics against a 30-day rolling baseline.

Drift signals:
  - Finding rate drop >15%
  - False positive rate increase >10%
  - Policy-only decision rate collapse (brain not being used)
  - Average inference latency spike >3x

Usage:
    # Run as part of the training CronJob post-training check
    python -m ml.monitoring.drift_detector

    # Check specific run range
    python -m ml.monitoring.drift_detector --since 2026-03-01 --until 2026-03-15
"""

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Drift thresholds
FINDING_RATE_DROP_THRESHOLD = 0.15       # >15% drop triggers alert
FP_RATE_INCREASE_THRESHOLD = 0.10        # >10% increase triggers alert
POLICY_USAGE_DROP_THRESHOLD = 0.50       # >50% drop in policy-only decisions
LATENCY_SPIKE_MULTIPLIER = 3.0           # >3x baseline latency
MIN_SAMPLES_FOR_DRIFT = 10               # Need at least 10 runs for comparison
BASELINE_WINDOW_DAYS = 30
RECENT_WINDOW_DAYS = 7


class DriftResult:
    """Result of a drift detection check."""

    def __init__(self):
        self.drifted = False
        self.signals: List[Dict[str, Any]] = []
        self.baseline_metrics: Dict[str, float] = {}
        self.recent_metrics: Dict[str, float] = {}

    def add_signal(self, name: str, baseline: float, recent: float, threshold: float, severity: str = "warning"):
        delta = recent - baseline
        delta_pct = (delta / baseline * 100) if baseline != 0 else 0
        self.signals.append({
            "name": name,
            "baseline": round(baseline, 4),
            "recent": round(recent, 4),
            "delta": round(delta, 4),
            "delta_pct": round(delta_pct, 1),
            "threshold": threshold,
            "severity": severity,
        })
        if severity in ("warning", "critical"):
            self.drifted = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drifted": self.drifted,
            "signals": self.signals,
            "baseline_metrics": self.baseline_metrics,
            "recent_metrics": self.recent_metrics,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }

    def __repr__(self):
        status = "DRIFT DETECTED" if self.drifted else "OK"
        return f"DriftResult({status}, {len(self.signals)} signals)"


class DriftDetector:
    """Detects model drift by comparing recent vs baseline metrics."""

    def __init__(self, redis_url: Optional[str] = None, db_url: Optional[str] = None):
        self._redis_url = redis_url or os.getenv("REDIS_URL")
        self._db_url = db_url or os.getenv("DATABASE_URL")

    def check(
        self,
        since: Optional[datetime] = None,
        until: Optional[datetime] = None,
    ) -> DriftResult:
        """
        Run drift detection.

        Compares metrics from the recent window against the baseline window.
        """
        now = until or datetime.now(timezone.utc)
        recent_start = since or (now - timedelta(days=RECENT_WINDOW_DAYS))
        baseline_start = recent_start - timedelta(days=BASELINE_WINDOW_DAYS)
        baseline_end = recent_start

        result = DriftResult()

        # Collect metrics from Redis AB experiment data
        recent_metrics = self._collect_ab_metrics(recent_start, now)
        baseline_metrics = self._collect_ab_metrics(baseline_start, baseline_end)

        if not recent_metrics or not baseline_metrics:
            logger.info("Insufficient data for drift detection (recent=%d, baseline=%d)",
                        len(recent_metrics), len(baseline_metrics))
            return result

        # Aggregate
        recent_agg = self._aggregate_metrics(recent_metrics)
        baseline_agg = self._aggregate_metrics(baseline_metrics)

        result.baseline_metrics = baseline_agg
        result.recent_metrics = recent_agg

        # Check finding rate drift
        if baseline_agg.get("finding_rate", 0) > 0:
            drop = baseline_agg["finding_rate"] - recent_agg.get("finding_rate", 0)
            drop_pct = drop / baseline_agg["finding_rate"]
            if drop_pct > FINDING_RATE_DROP_THRESHOLD:
                result.add_signal(
                    "finding_rate_drop",
                    baseline_agg["finding_rate"],
                    recent_agg.get("finding_rate", 0),
                    FINDING_RATE_DROP_THRESHOLD,
                    severity="critical",
                )

        # Check FP rate drift
        baseline_fp = baseline_agg.get("fp_rate", 0)
        recent_fp = recent_agg.get("fp_rate", 0)
        if recent_fp - baseline_fp > FP_RATE_INCREASE_THRESHOLD:
            result.add_signal(
                "fp_rate_increase",
                baseline_fp,
                recent_fp,
                FP_RATE_INCREASE_THRESHOLD,
                severity="critical",
            )

        # Check policy usage drift (brain not being used)
        baseline_policy = baseline_agg.get("policy_only_rate", 0)
        recent_policy = recent_agg.get("policy_only_rate", 0)
        if baseline_policy > 0:
            policy_drop = (baseline_policy - recent_policy) / baseline_policy
            if policy_drop > POLICY_USAGE_DROP_THRESHOLD:
                result.add_signal(
                    "policy_usage_drop",
                    baseline_policy,
                    recent_policy,
                    POLICY_USAGE_DROP_THRESHOLD,
                    severity="warning",
                )

        # Check latency spike
        baseline_latency = baseline_agg.get("avg_inference_ms", 0)
        recent_latency = recent_agg.get("avg_inference_ms", 0)
        if baseline_latency > 0 and recent_latency > baseline_latency * LATENCY_SPIKE_MULTIPLIER:
            result.add_signal(
                "latency_spike",
                baseline_latency,
                recent_latency,
                LATENCY_SPIKE_MULTIPLIER,
                severity="warning",
            )

        if result.drifted:
            logger.warning("DRIFT DETECTED: %s", json.dumps(result.to_dict(), indent=2))
        else:
            logger.info("No drift detected (recent=%d, baseline=%d runs)",
                        len(recent_metrics), len(baseline_metrics))

        # Export metrics to Prometheus and send alerts
        self._export_and_alert(result)

        return result

    def _export_and_alert(self, result: DriftResult) -> None:
        """Export drift result to Prometheus and send webhook alerts."""
        try:
            from ml.monitoring.metrics_exporter import PrometheusMetricsExporter
            exporter = PrometheusMetricsExporter()
            exporter.export_drift_result(result)
            exporter.push_to_gateway()
            if result.drifted:
                exporter.send_alert_webhook(result)
        except Exception as e:
            logger.debug("Metrics export skipped: %s", e)

    def _collect_ab_metrics(
        self, since: datetime, until: datetime,
    ) -> List[Dict[str, Any]]:
        """Collect AB metrics from Redis or DB."""
        metrics = []

        # Try Redis first (fast, recent data)
        if self._redis_url:
            try:
                import redis
                r = redis.Redis.from_url(self._redis_url, decode_responses=True)
                # Scan for brain_ab:* keys
                cursor = 0
                while True:
                    cursor, keys = r.scan(cursor, match="brain_ab:*", count=100)
                    for key in keys:
                        try:
                            data = json.loads(r.get(key) or "{}")
                            metrics.append(data)
                        except (json.JSONDecodeError, TypeError):
                            pass
                    if cursor == 0:
                        break
            except Exception as e:
                logger.debug("Redis AB metrics collection failed: %s", e)

        # Also query DB for historical metrics if available
        if self._db_url and len(metrics) < MIN_SAMPLES_FOR_DRIFT:
            try:
                metrics.extend(self._collect_from_db(since, until))
            except Exception as e:
                logger.debug("DB metrics collection failed: %s", e)

        return metrics

    def _collect_from_db(
        self, since: datetime, until: datetime,
    ) -> List[Dict[str, Any]]:
        """Collect metrics from execution_telemetry + findings tables."""
        import psycopg2
        import psycopg2.extras

        conn = psycopg2.connect(self._db_url)
        conn.set_session(readonly=True)
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        try:
            # Per-run summary metrics
            cur.execute("""
                SELECT
                    r.id as run_id,
                    COUNT(DISTINCT CASE WHEN f.validation_status = 'VALIDATED' THEN f.id END) as validated_count,
                    COUNT(DISTINCT CASE WHEN f.validation_status = 'FALSE_POSITIVE' THEN f.id END) as fp_count,
                    COUNT(DISTINCT f.id) as total_findings
                FROM runs r
                LEFT JOIN findings f ON f.run_id = r.id
                WHERE r.created_at > %s AND r.created_at <= %s
                    AND r.status IN ('COMPLETED', 'FINALIZED')
                GROUP BY r.id
            """, (since, until))

            run_metrics = []
            for row in cur.fetchall():
                total = row["total_findings"] or 0
                validated = row["validated_count"] or 0
                fp = row["fp_count"] or 0
                run_metrics.append({
                    "run_id": str(row["run_id"]),
                    "findings_validated": validated,
                    "findings_fp": fp,
                    "total_findings": total,
                    "finding_rate": validated,
                    "fp_rate": fp / total if total > 0 else 0,
                })

            return run_metrics

        finally:
            cur.close()
            conn.close()

    def _aggregate_metrics(self, metrics: List[Dict[str, Any]]) -> Dict[str, float]:
        """Aggregate a list of per-agent or per-run metrics into summary statistics."""
        if not metrics:
            return {}

        total_validated = sum(m.get("findings_validated", 0) for m in metrics)
        total_fp = sum(m.get("findings_fp", 0) for m in metrics)
        total_findings = total_validated + total_fp
        total_decisions = sum(m.get("decider", {}).get("total_decisions", 0) for m in metrics)
        policy_only = sum(m.get("decider", {}).get("policy_only", 0) for m in metrics)
        llm_saved_ms = sum(m.get("decider", {}).get("total_llm_saved_ms", 0) for m in metrics)

        latencies = [m.get("avg_inference_ms", 0) for m in metrics if m.get("avg_inference_ms", 0) > 0]

        return {
            "finding_rate": total_validated / len(metrics) if metrics else 0,
            "fp_rate": total_fp / total_findings if total_findings > 0 else 0,
            "total_validated": total_validated,
            "total_fp": total_fp,
            "total_findings": total_findings,
            "policy_only_rate": policy_only / total_decisions if total_decisions > 0 else 0,
            "llm_saved_ms": llm_saved_ms,
            "avg_inference_ms": sum(latencies) / len(latencies) if latencies else 0,
            "n_samples": len(metrics),
        }


def main():
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    p = argparse.ArgumentParser(description="VEXT Brain Drift Detector")
    p.add_argument("--redis-url", default=os.getenv("REDIS_URL"))
    p.add_argument("--db-url", default=os.getenv("DATABASE_URL"))
    p.add_argument("--since", default=None, help="Start date (ISO format)")
    p.add_argument("--until", default=None, help="End date (ISO format)")
    p.add_argument("--push-gateway", default=os.getenv("PUSHGATEWAY_URL"),
                    help="Prometheus push gateway URL")
    p.add_argument("--alert-webhook", default=os.getenv("ALERT_WEBHOOK_URL"),
                    help="Slack/PagerDuty webhook URL for drift alerts")
    args = p.parse_args()

    # Set env vars so metrics_exporter picks them up
    if args.push_gateway:
        os.environ["PUSHGATEWAY_URL"] = args.push_gateway
    if args.alert_webhook:
        os.environ["ALERT_WEBHOOK_URL"] = args.alert_webhook

    since = datetime.fromisoformat(args.since) if args.since else None
    until = datetime.fromisoformat(args.until) if args.until else None

    detector = DriftDetector(redis_url=args.redis_url, db_url=args.db_url)
    result = detector.check(since=since, until=until)

    print(json.dumps(result.to_dict(), indent=2))

    if result.drifted:
        exit(1)  # Non-zero exit for CI/alerting integration


if __name__ == "__main__":
    main()
