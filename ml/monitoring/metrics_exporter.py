"""
VEXT Brain — Prometheus Metrics Exporter

Exports drift detection results and training metrics to Prometheus
via push gateway (CronJobs are ephemeral, can't serve /metrics).

Also supports webhook alerting (Slack/PagerDuty) on drift detection.

Usage:
    from ml.monitoring.metrics_exporter import PrometheusMetricsExporter
    exporter = PrometheusMetricsExporter()
    exporter.export_drift_result(drift_result)
    exporter.push_to_gateway("http://prometheus-pushgateway.monitoring:9091")
"""

import json
import logging
import os
import urllib.request
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Metric names
METRIC_FINDING_RATE = "vext_brain_finding_rate"
METRIC_FP_RATE = "vext_brain_fp_rate"
METRIC_POLICY_USAGE = "vext_brain_policy_usage_rate"
METRIC_INFERENCE_LATENCY = "vext_brain_inference_latency_ms"
METRIC_DRIFT_DETECTED = "vext_brain_drift_detected"
METRIC_DRIFT_SIGNALS = "vext_brain_drift_signals_total"
METRIC_TRAINING_DURATION = "vext_brain_training_duration_seconds"
METRIC_TRAINING_LOSS = "vext_brain_training_loss"
METRIC_TRAINING_SAMPLES = "vext_brain_training_samples_total"


class PrometheusMetricsExporter:
    """Exports VEXT Brain metrics to Prometheus via push gateway."""

    def __init__(self, job_name: str = "vext-brain-training"):
        self._job_name = job_name
        self._registry = None
        self._gauges: Dict[str, Any] = {}
        self._counters: Dict[str, Any] = {}
        self._histograms: Dict[str, Any] = {}
        self._init_metrics()

    def _init_metrics(self):
        """Initialize Prometheus metric objects (lazy import)."""
        try:
            from prometheus_client import (
                CollectorRegistry, Counter, Gauge, Histogram,
            )
            self._registry = CollectorRegistry()

            self._gauges[METRIC_FINDING_RATE] = Gauge(
                METRIC_FINDING_RATE,
                "Average validated findings per run",
                registry=self._registry,
            )
            self._gauges[METRIC_FP_RATE] = Gauge(
                METRIC_FP_RATE,
                "False positive rate (FP / total findings)",
                registry=self._registry,
            )
            self._gauges[METRIC_POLICY_USAGE] = Gauge(
                METRIC_POLICY_USAGE,
                "Fraction of decisions made by brain policy alone",
                registry=self._registry,
            )
            self._gauges[METRIC_INFERENCE_LATENCY] = Gauge(
                METRIC_INFERENCE_LATENCY,
                "Average brain inference latency in milliseconds",
                registry=self._registry,
            )
            self._gauges[METRIC_DRIFT_DETECTED] = Gauge(
                METRIC_DRIFT_DETECTED,
                "Whether model drift was detected (0 or 1)",
                registry=self._registry,
            )
            self._gauges[METRIC_TRAINING_LOSS] = Gauge(
                METRIC_TRAINING_LOSS,
                "Final training loss from most recent training run",
                registry=self._registry,
            )
            self._gauges[METRIC_TRAINING_SAMPLES] = Gauge(
                METRIC_TRAINING_SAMPLES,
                "Total training samples used in most recent run",
                registry=self._registry,
            )
            self._counters[METRIC_DRIFT_SIGNALS] = Counter(
                METRIC_DRIFT_SIGNALS,
                "Total drift signals detected",
                ["signal_name", "severity"],
                registry=self._registry,
            )
            self._histograms[METRIC_TRAINING_DURATION] = Histogram(
                METRIC_TRAINING_DURATION,
                "Training pipeline duration in seconds",
                buckets=[60, 300, 600, 900, 1800, 3600, 7200],
                registry=self._registry,
            )

            logger.debug("Prometheus metrics initialized")
        except ImportError:
            logger.info("prometheus_client not installed — metrics export disabled")
            self._registry = None

    def export_drift_result(self, result) -> None:
        """
        Export a DriftResult to Prometheus gauges/counters.

        Args:
            result: DriftResult from drift_detector.check()
        """
        if self._registry is None:
            return

        # Set drift flag
        self._gauges[METRIC_DRIFT_DETECTED].set(1.0 if result.drifted else 0.0)

        # Set recent metrics
        recent = result.recent_metrics
        if recent:
            if "finding_rate" in recent:
                self._gauges[METRIC_FINDING_RATE].set(recent["finding_rate"])
            if "fp_rate" in recent:
                self._gauges[METRIC_FP_RATE].set(recent["fp_rate"])
            if "policy_only_rate" in recent:
                self._gauges[METRIC_POLICY_USAGE].set(recent["policy_only_rate"])
            if "avg_inference_ms" in recent:
                self._gauges[METRIC_INFERENCE_LATENCY].set(recent["avg_inference_ms"])

        # Increment drift signal counters
        for signal in result.signals:
            self._counters[METRIC_DRIFT_SIGNALS].labels(
                signal_name=signal["name"],
                severity=signal.get("severity", "warning"),
            ).inc()

        logger.info(
            "Exported drift result: drifted=%s, signals=%d",
            result.drifted, len(result.signals),
        )

    def export_training_metrics(
        self,
        duration_seconds: float,
        final_loss: float,
        total_samples: int,
    ) -> None:
        """Export training pipeline metrics."""
        if self._registry is None:
            return

        self._histograms[METRIC_TRAINING_DURATION].observe(duration_seconds)
        self._gauges[METRIC_TRAINING_LOSS].set(final_loss)
        self._gauges[METRIC_TRAINING_SAMPLES].set(total_samples)

    def push_to_gateway(self, gateway_url: Optional[str] = None) -> bool:
        """
        Push all metrics to Prometheus push gateway.

        Args:
            gateway_url: Push gateway URL. Falls back to PUSHGATEWAY_URL env var.

        Returns:
            True if push succeeded.
        """
        url = gateway_url or os.getenv("PUSHGATEWAY_URL")
        if not url or self._registry is None:
            logger.debug("Push gateway not configured or metrics not initialized")
            return False

        try:
            from prometheus_client import push_to_gateway
            push_to_gateway(url, job=self._job_name, registry=self._registry)
            logger.info("Pushed metrics to gateway: %s", url)
            return True
        except Exception as e:
            logger.warning("Failed to push metrics to gateway: %s", e)
            return False

    def send_alert_webhook(
        self,
        result,
        webhook_url: Optional[str] = None,
    ) -> bool:
        """
        Send drift alert via webhook (Slack/PagerDuty compatible).

        Args:
            result: DriftResult from drift_detector.check()
            webhook_url: Webhook URL. Falls back to ALERT_WEBHOOK_URL env var.

        Returns:
            True if webhook sent successfully.
        """
        url = webhook_url or os.getenv("ALERT_WEBHOOK_URL")
        if not url or not result.drifted:
            return False

        signals_text = "\n".join(
            f"  - *{s['name']}*: {s['baseline']:.4f} → {s['recent']:.4f} "
            f"({s['delta_pct']:+.1f}%) [{s['severity'].upper()}]"
            for s in result.signals
        )

        payload = {
            "text": (
                ":warning: *VEXT Brain Drift Detected*\n\n"
                f"*Signals:*\n{signals_text}\n\n"
                f"*Baseline samples:* {result.baseline_metrics.get('n_samples', 'N/A')}\n"
                f"*Recent samples:* {result.recent_metrics.get('n_samples', 'N/A')}\n\n"
                "Action: Check brain training pipeline and model performance."
            ),
        }

        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status < 300:
                    logger.info("Drift alert sent to webhook")
                    return True
                logger.warning("Webhook returned status %d", resp.status)
                return False
        except Exception as e:
            logger.warning("Failed to send drift alert webhook: %s", e)
            return False
