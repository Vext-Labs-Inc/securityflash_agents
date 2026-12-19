"""
Timing Oracle — Authorized timing-based security testing for bug bounty targets.

Exploits measurable timing differences in server responses to infer:
1. Valid vs invalid usernames (user enumeration)
2. Whether the backend hashes passwords only for valid accounts (bcrypt timing)
3. Baseline timing distributions for anomaly detection

Uses Welch's t-test for statistical significance — pure Python, no scipy.

All testing is authorized and scoped to the target's bug bounty program.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TimingMeasurement:
    """Raw timing data for a single input value."""
    value: str
    samples_ms: List[float] = field(default_factory=list)
    mean_ms: float = 0.0
    std_ms: float = 0.0
    median_ms: float = 0.0


@dataclass
class TimingComparison:
    """Statistical comparison between two timing distributions."""
    value_a: str
    value_b: str
    mean_diff_ms: float = 0.0
    t_statistic: float = 0.0
    p_value: float = 1.0
    significant: bool = False  # p < 0.05
    confidence: float = 0.0  # 1 - p_value


@dataclass
class UserEnumResult:
    """Result from username enumeration via timing."""
    username: str
    mean_ms: float = 0.0
    std_ms: float = 0.0
    likely_valid: bool = False
    p_value: float = 1.0
    confidence: float = 0.0
    timing_diff_ms: float = 0.0


@dataclass
class TimingResult:
    """Consolidated result from timing oracle tests."""
    target: str
    test_type: str  # "user_enum", "bcrypt_timing", "baseline"
    is_vulnerable: bool = False
    confidence: float = 0.0
    p_value: float = 1.0
    timing_diff_ms: float = 0.0
    severity: str = "none"
    user_enum_results: List[UserEnumResult] = field(default_factory=list)
    baseline: Optional[TimingMeasurement] = None
    comparisons: List[TimingComparison] = field(default_factory=list)
    duration_s: float = 0.0
    errors: List[str] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)

    def summarize(self) -> str:
        lines = [f"Timing Oracle [{self.test_type}]: {self.target}"]
        lines.append(f"  Vulnerable: {self.is_vulnerable}")
        if self.is_vulnerable:
            lines.append(f"  Confidence: {self.confidence:.2%}")
            lines.append(f"  p-value: {self.p_value:.6f}")
            lines.append(f"  Timing diff: {self.timing_diff_ms:.2f}ms")
            lines.append(f"  Severity: {self.severity}")
        if self.user_enum_results:
            valid = [u for u in self.user_enum_results if u.likely_valid]
            lines.append(f"  Likely valid users: {len(valid)}/{len(self.user_enum_results)}")
            for u in valid:
                lines.append(f"    - {u.username} (diff={u.timing_diff_ms:.2f}ms, p={u.p_value:.4f})")
        for ev in self.evidence:
            lines.append(f"  Evidence: {ev}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# TimingOracle
# ---------------------------------------------------------------------------

class TimingOracle:
    """
    Authorized timing-based security tester.

    Usage:
        oracle = TimingOracle(timeout=10.0)
        result = await oracle.enumerate_users(
            "https://target.example.com/login",
            ["admin", "root", "test", "nonexistent_user_xyz"],
        )
    """

    def __init__(
        self,
        timeout: float = 15.0,
        user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    ):
        self._timeout = timeout
        self._user_agent = user_agent

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def enumerate_users(
        self,
        login_url: str,
        usernames: List[str],
        n_samples: int = 10,
        password: str = "InvalidP@ssw0rd!XYZ",
        username_field: str = "username",
        password_field: str = "password",
    ) -> TimingResult:
        """
        Measure response times for each username to detect valid accounts.

        Valid usernames often take longer because the backend:
        - Hashes the password (bcrypt is slow)
        - Performs additional DB lookups
        - Runs account lock checks

        Uses Welch's t-test to compare each username against a known-invalid
        baseline for statistical significance.
        """
        t0 = time.monotonic()
        result = TimingResult(target=login_url, test_type="user_enum")

        # Use a clearly invalid username as baseline
        baseline_user = f"vext_nonexistent_{int(time.time())}"

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=False,
            verify=False,
            headers={"User-Agent": self._user_agent},
        ) as client:
            try:
                # Measure baseline
                baseline = await self._measure_login_timing(
                    client, login_url, baseline_user, password,
                    username_field, password_field, n_samples,
                )

                # Measure each candidate username
                measurements: List[TimingMeasurement] = []
                for username in usernames:
                    m = await self._measure_login_timing(
                        client, login_url, username, password,
                        username_field, password_field, n_samples,
                    )
                    measurements.append(m)
                    # Brief delay between users to avoid rate limiting
                    await asyncio.sleep(0.1)

                result.baseline = baseline

                # Compare each username to baseline
                for m in measurements:
                    comparison = self._compare_timing(baseline, m)

                    uer = UserEnumResult(
                        username=m.value,
                        mean_ms=m.mean_ms,
                        std_ms=m.std_ms,
                        p_value=comparison.p_value,
                        confidence=comparison.confidence,
                        timing_diff_ms=comparison.mean_diff_ms,
                        likely_valid=comparison.significant and comparison.mean_diff_ms > 0,
                    )
                    result.user_enum_results.append(uer)
                    result.comparisons.append(comparison)

                # Overall vulnerability determination
                valid_users = [u for u in result.user_enum_results if u.likely_valid]
                if valid_users:
                    result.is_vulnerable = True
                    best = min(valid_users, key=lambda u: u.p_value)
                    result.p_value = best.p_value
                    result.confidence = best.confidence
                    result.timing_diff_ms = best.timing_diff_ms
                    result.severity = "medium" if len(valid_users) > 0 else "low"
                    result.evidence.append(
                        f"Detected {len(valid_users)} likely valid username(s) via timing. "
                        f"Best: {best.username} (p={best.p_value:.6f}, "
                        f"diff={best.timing_diff_ms:.2f}ms)"
                    )

            except Exception as exc:
                logger.error("[TimingOracle] enumerate_users error: %s", exc)
                result.errors.append(str(exc)[:512])

        result.duration_s = time.monotonic() - t0
        return result

    async def detect_bcrypt_timing(
        self,
        login_url: str,
        known_valid: str,
        known_invalid: str,
        n_samples: int = 15,
        password: str = "InvalidP@ssw0rd!XYZ",
        username_field: str = "username",
        password_field: str = "password",
    ) -> TimingResult:
        """
        Detect if the backend hashes passwords only for valid users.

        bcrypt typically takes 50-200ms. If the server only runs bcrypt for
        valid usernames, there will be a measurable timing difference.
        """
        t0 = time.monotonic()
        result = TimingResult(target=login_url, test_type="bcrypt_timing")

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=False,
            verify=False,
            headers={"User-Agent": self._user_agent},
        ) as client:
            try:
                valid_timing = await self._measure_login_timing(
                    client, login_url, known_valid, password,
                    username_field, password_field, n_samples,
                )
                invalid_timing = await self._measure_login_timing(
                    client, login_url, known_invalid, password,
                    username_field, password_field, n_samples,
                )

                comparison = self._compare_timing(invalid_timing, valid_timing)
                result.comparisons.append(comparison)
                result.p_value = comparison.p_value
                result.confidence = comparison.confidence
                result.timing_diff_ms = comparison.mean_diff_ms

                # bcrypt timing is significant if valid user takes notably longer
                if comparison.significant and comparison.mean_diff_ms > 20:
                    result.is_vulnerable = True
                    result.severity = "medium"
                    result.evidence.append(
                        f"Bcrypt timing detected: valid user {known_valid!r} takes "
                        f"{comparison.mean_diff_ms:.1f}ms longer than invalid "
                        f"(p={comparison.p_value:.6f}). Likely server-side password "
                        f"hashing only for valid accounts."
                    )
                elif comparison.significant:
                    result.evidence.append(
                        f"Small timing difference detected ({comparison.mean_diff_ms:.1f}ms) "
                        f"but below bcrypt threshold (20ms). May be other processing."
                    )

            except Exception as exc:
                logger.error("[TimingOracle] detect_bcrypt_timing error: %s", exc)
                result.errors.append(str(exc)[:512])

        result.duration_s = time.monotonic() - t0
        return result

    async def measure_baseline(
        self,
        url: str,
        n_samples: int = 20,
        method: str = "GET",
    ) -> TimingResult:
        """
        Establish a timing distribution baseline for a URL.

        Useful for detecting anomalies in subsequent targeted requests.
        """
        t0 = time.monotonic()
        result = TimingResult(target=url, test_type="baseline")

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            verify=False,
            headers={"User-Agent": self._user_agent},
        ) as client:
            try:
                samples_ms: List[float] = []
                for _ in range(n_samples):
                    req_t0 = time.monotonic()
                    if method.upper() == "POST":
                        resp = await client.post(url)
                    else:
                        resp = await client.get(url)
                    elapsed_ms = (time.monotonic() - req_t0) * 1000
                    samples_ms.append(elapsed_ms)
                    await asyncio.sleep(0.02)

                measurement = TimingMeasurement(value=url, samples_ms=samples_ms)
                self._compute_stats(measurement)
                result.baseline = measurement
                result.evidence.append(
                    f"Baseline: mean={measurement.mean_ms:.2f}ms, "
                    f"std={measurement.std_ms:.2f}ms, "
                    f"median={measurement.median_ms:.2f}ms "
                    f"({n_samples} samples)"
                )

            except Exception as exc:
                logger.error("[TimingOracle] measure_baseline error: %s", exc)
                result.errors.append(str(exc)[:512])

        result.duration_s = time.monotonic() - t0
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _measure_login_timing(
        self,
        client: httpx.AsyncClient,
        login_url: str,
        username: str,
        password: str,
        username_field: str,
        password_field: str,
        n_samples: int,
    ) -> TimingMeasurement:
        """Measure response time for a login attempt, n_samples times."""
        measurement = TimingMeasurement(value=username)

        for i in range(n_samples):
            try:
                req_t0 = time.monotonic()
                resp = await client.post(
                    login_url,
                    data={username_field: username, password_field: password},
                )
                elapsed_ms = (time.monotonic() - req_t0) * 1000
                measurement.samples_ms.append(elapsed_ms)
            except httpx.HTTPError:
                # Skip failed requests
                continue
            # Small jitter between samples
            await asyncio.sleep(0.02)

        self._compute_stats(measurement)
        return measurement

    @staticmethod
    def _compute_stats(m: TimingMeasurement) -> None:
        """Compute mean, std, median for a measurement."""
        if not m.samples_ms:
            return
        n = len(m.samples_ms)
        m.mean_ms = sum(m.samples_ms) / n
        if n > 1:
            variance = sum((x - m.mean_ms) ** 2 for x in m.samples_ms) / (n - 1)
            m.std_ms = math.sqrt(variance)
        else:
            m.std_ms = 0.0
        sorted_samples = sorted(m.samples_ms)
        mid = n // 2
        m.median_ms = (
            sorted_samples[mid]
            if n % 2 == 1
            else (sorted_samples[mid - 1] + sorted_samples[mid]) / 2
        )

    def _compare_timing(
        self,
        baseline: TimingMeasurement,
        candidate: TimingMeasurement,
    ) -> TimingComparison:
        """Compare two timing distributions using Welch's t-test."""
        comparison = TimingComparison(
            value_a=baseline.value,
            value_b=candidate.value,
        )

        if not baseline.samples_ms or not candidate.samples_ms:
            return comparison

        t_stat, p_val = self._welch_t_test(baseline.samples_ms, candidate.samples_ms)
        comparison.t_statistic = t_stat
        comparison.p_value = p_val
        comparison.mean_diff_ms = candidate.mean_ms - baseline.mean_ms
        comparison.significant = p_val < 0.05
        comparison.confidence = 1.0 - p_val

        return comparison

    @staticmethod
    def _welch_t_test(
        samples_a: List[float],
        samples_b: List[float],
    ) -> Tuple[float, float]:
        """
        Pure Python Welch's t-test (two-sample, unequal variance).

        Returns (t_statistic, p_value).

        The p-value is approximated using the t-distribution CDF via
        the regularized incomplete beta function.
        """
        n_a = len(samples_a)
        n_b = len(samples_b)

        if n_a < 2 or n_b < 2:
            return 0.0, 1.0

        mean_a = sum(samples_a) / n_a
        mean_b = sum(samples_b) / n_b

        var_a = sum((x - mean_a) ** 2 for x in samples_a) / (n_a - 1)
        var_b = sum((x - mean_b) ** 2 for x in samples_b) / (n_b - 1)

        se = math.sqrt(var_a / n_a + var_b / n_b)
        if se == 0:
            return 0.0, 1.0

        t_stat = (mean_b - mean_a) / se

        # Welch-Satterthwaite degrees of freedom
        numerator = (var_a / n_a + var_b / n_b) ** 2
        denominator = (
            (var_a / n_a) ** 2 / (n_a - 1) +
            (var_b / n_b) ** 2 / (n_b - 1)
        )
        if denominator == 0:
            return t_stat, 1.0
        df = numerator / denominator

        # Two-tailed p-value from t-distribution
        p_value = _t_distribution_p_value(abs(t_stat), df)
        return t_stat, p_value


# ---------------------------------------------------------------------------
# Pure Python t-distribution p-value (no scipy)
# ---------------------------------------------------------------------------

def _t_distribution_p_value(t: float, df: float) -> float:
    """
    Compute two-tailed p-value for the t-distribution.

    Uses the relationship: p = I(df/(df+t^2); df/2, 1/2)
    where I is the regularized incomplete beta function.
    """
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    p = _regularized_incomplete_beta(x, df / 2.0, 0.5)
    return min(1.0, max(0.0, p))


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """
    Regularized incomplete beta function I_x(a, b).

    Uses continued fraction expansion (Lentz's method) for numerical stability.
    """
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0

    # Use symmetry relation if x > (a+1)/(a+b+2)
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)

    # Log of the beta function prefix
    ln_prefix = (
        a * math.log(x) + b * math.log(1.0 - x)
        - math.log(a)
        - _log_beta(a, b)
    )

    # Continued fraction (Lentz's algorithm)
    cf = _beta_continued_fraction(x, a, b)

    try:
        return math.exp(ln_prefix) * cf
    except OverflowError:
        return 0.5


def _log_beta(a: float, b: float) -> float:
    """Log of the beta function: ln(B(a,b)) = ln(Gamma(a)) + ln(Gamma(b)) - ln(Gamma(a+b))."""
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _beta_continued_fraction(x: float, a: float, b: float, max_iter: int = 200) -> float:
    """Evaluate the continued fraction for the incomplete beta function."""
    eps = 1e-30
    tiny = 1e-30

    # Modified Lentz's method
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1.0)
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    f = d

    for m in range(1, max_iter + 1):
        # Even step
        m2 = 2 * m
        numerator = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + numerator * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + numerator / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        f *= c * d

        # Odd step
        numerator = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + numerator * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + numerator / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        f *= delta

        if abs(delta - 1.0) < eps:
            break

    return f


# ============================================================================
# Advanced Timing Intelligence — Microsecond Timing Correlation
# ============================================================================
#
# Capabilities that are impossible for human pentesters:
#
# 1. Collect 10,000+ timing samples at 50x concurrency to build a
#    statistically robust baseline distribution.
# 2. Detect bimodal distributions (two code paths), heavy tails
#    (background processing), and periodic spikes (cron jobs).
# 3. Cross-correlate timing series across multiple endpoints to map
#    shared backend resources (DB connection pools, caches, queues).
# 4. Probe an endpoint every 2 seconds for an hour to detect background
#    job interference patterns.
# 5. Synthesize all timing intelligence into an inferred internal
#    architecture map.
#
# A human pentester can maybe take 50 timing samples by hand.
# This engine takes 10,000 with nanosecond precision, runs cross-
# correlation across dozens of endpoints, and maps the entire backend
# topology from response time patterns alone.
# ============================================================================


@dataclass
class DistributionProfile:
    """Statistical profile of a timing distribution."""
    mean_ns: float = 0.0
    median_ns: float = 0.0
    std_ns: float = 0.0
    min_ns: float = 0.0
    max_ns: float = 0.0
    p95_ns: float = 0.0
    p99_ns: float = 0.0
    n_samples: int = 0
    # Distribution shape
    is_bimodal: bool = False
    mode_centers_ns: List[float] = field(default_factory=list)
    mode_weights: List[float] = field(default_factory=list)
    has_heavy_tail: bool = False
    tail_threshold_ns: float = 0.0
    has_periodic_spikes: bool = False
    spike_interval_s: float = 0.0
    # Histogram bins for detailed analysis
    histogram_bins: List[float] = field(default_factory=list)
    histogram_counts: List[int] = field(default_factory=list)


@dataclass
class EndpointCorrelation:
    """Cross-correlation between two endpoint timing series."""
    endpoint_a: str = ""
    endpoint_b: str = ""
    correlation: float = 0.0
    lag_samples: int = 0  # optimal lag for max correlation
    shared_resource: bool = False  # correlation > 0.7
    resource_type: str = ""  # inferred: "database", "cache", "queue", "cpu"


@dataclass
class BackgroundJobSignal:
    """Detected periodic timing pattern suggesting a background job."""
    endpoint: str = ""
    period_s: float = 0.0
    amplitude_ns: float = 0.0
    phase_offset_s: float = 0.0
    confidence: float = 0.0
    likely_cause: str = ""  # "cron", "gc", "cache_eviction", "replication"


@dataclass
class InternalArchitectureMap:
    """Inferred backend architecture from timing analysis."""
    # Groups of endpoints sharing backend resources
    resource_groups: List[Dict[str, Any]] = field(default_factory=list)
    # Detected background jobs
    background_jobs: List[BackgroundJobSignal] = field(default_factory=list)
    # Inferred resource types
    shared_databases: List[List[str]] = field(default_factory=list)
    shared_caches: List[List[str]] = field(default_factory=list)
    shared_queues: List[List[str]] = field(default_factory=list)
    # Overall timing characteristics
    endpoint_profiles: Dict[str, DistributionProfile] = field(default_factory=dict)
    # Human-readable summary
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "resource_groups": self.resource_groups,
            "background_jobs": [
                {
                    "endpoint": j.endpoint,
                    "period_s": j.period_s,
                    "amplitude_ns": j.amplitude_ns,
                    "confidence": j.confidence,
                    "likely_cause": j.likely_cause,
                }
                for j in self.background_jobs
            ],
            "shared_databases": self.shared_databases,
            "shared_caches": self.shared_caches,
            "shared_queues": self.shared_queues,
            "summary": self.summary,
        }


class TimingCorrelationEngine:
    """
    Microsecond-precision timing correlation engine.

    Uses high-volume concurrent sampling and statistical analysis to
    reverse-engineer backend architecture from response time patterns.

    Usage:
        engine = TimingCorrelationEngine()
        baseline = await engine.collect_baseline("https://target.com/api/users")
        profile = engine.fit_distribution(baseline)
        correlations = await engine.map_shared_resources(
            ["https://target.com/api/users", "https://target.com/api/orders"]
        )
        jobs = await engine.detect_background_jobs("https://target.com/api/health")
        arch = engine.infer_internal_architecture(correlations, jobs)
    """

    def __init__(
        self,
        timeout: float = 15.0,
        user_agent: str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    ):
        self._timeout = timeout
        self._user_agent = user_agent

    # ------------------------------------------------------------------
    # 1. Baseline Collection
    # ------------------------------------------------------------------

    async def collect_baseline(
        self,
        endpoint: str,
        n_samples: int = 10_000,
        concurrency: int = 50,
        method: str = "GET",
        body: Optional[Dict[str, Any]] = None,
    ) -> List[float]:
        """
        Fire n_samples requests with bounded concurrency, recording
        perf_counter_ns deltas for each.

        Returns a list of timing samples in nanoseconds.

        Uses asyncio.Semaphore for concurrency control and
        time.perf_counter_ns() for maximum timing resolution.
        """
        samples: List[float] = []
        errors = 0
        semaphore = asyncio.Semaphore(concurrency)

        async def _single_request(client: httpx.AsyncClient) -> Optional[float]:
            async with semaphore:
                t0 = time.perf_counter_ns()
                try:
                    if method.upper() == "POST":
                        await client.post(endpoint, json=body)
                    else:
                        await client.get(endpoint)
                    return float(time.perf_counter_ns() - t0)
                except httpx.HTTPError:
                    return None

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            verify=False,
            headers={"User-Agent": self._user_agent},
            limits=httpx.Limits(
                max_connections=concurrency,
                max_keepalive_connections=concurrency,
            ),
        ) as client:
            # Process in waves to avoid overwhelming the target
            wave_size = concurrency * 4
            for wave_start in range(0, n_samples, wave_size):
                wave_end = min(wave_start + wave_size, n_samples)
                tasks = [
                    _single_request(client)
                    for _ in range(wave_end - wave_start)
                ]
                results = await asyncio.gather(*tasks)
                for r in results:
                    if r is not None:
                        samples.append(r)
                    else:
                        errors += 1

        logger.info(
            "Baseline collection: %d samples, %d errors from %s",
            len(samples), errors, endpoint,
        )
        return samples

    # ------------------------------------------------------------------
    # 2. Distribution Fitting
    # ------------------------------------------------------------------

    def fit_distribution(
        self,
        samples: List[float],
        n_bins: int = 100,
    ) -> DistributionProfile:
        """
        Analyze a timing distribution to detect:
        - Bimodal distributions (two code paths)
        - Heavy tails (background processing, GC pauses)
        - Periodic spikes (cron jobs, cache evictions)

        Uses simple histogram binning — no scipy/numpy dependency.
        Bimodality is detected via a valley-finding algorithm on the
        histogram: if there is a bin whose count is less than 50% of
        both its neighboring peaks, the distribution is bimodal.
        """
        profile = DistributionProfile()

        if not samples:
            return profile

        n = len(samples)
        profile.n_samples = n

        # Basic statistics
        sorted_s = sorted(samples)
        profile.mean_ns = sum(samples) / n
        profile.min_ns = sorted_s[0]
        profile.max_ns = sorted_s[-1]
        profile.median_ns = sorted_s[n // 2]
        profile.p95_ns = sorted_s[int(n * 0.95)]
        profile.p99_ns = sorted_s[int(n * 0.99)]

        if n > 1:
            variance = sum((x - profile.mean_ns) ** 2 for x in samples) / (n - 1)
            profile.std_ns = math.sqrt(variance)
        else:
            profile.std_ns = 0.0

        # Build histogram
        if profile.max_ns <= profile.min_ns:
            return profile

        bin_width = (profile.max_ns - profile.min_ns) / n_bins
        if bin_width <= 0:
            return profile

        bin_edges: List[float] = [
            profile.min_ns + i * bin_width for i in range(n_bins + 1)
        ]
        counts: List[int] = [0] * n_bins

        for s in samples:
            idx = int((s - profile.min_ns) / bin_width)
            idx = min(idx, n_bins - 1)
            counts[idx] += 1

        profile.histogram_bins = bin_edges
        profile.histogram_counts = counts

        # Detect bimodality via valley finding
        # Smooth the histogram first (3-point moving average)
        smoothed = list(counts)
        for i in range(1, len(smoothed) - 1):
            smoothed[i] = (counts[i - 1] + counts[i] + counts[i + 1]) / 3.0

        # Find peaks (local maxima)
        peaks: List[Tuple[int, float]] = []  # (bin_index, count)
        for i in range(1, len(smoothed) - 1):
            if smoothed[i] > smoothed[i - 1] and smoothed[i] > smoothed[i + 1]:
                peaks.append((i, smoothed[i]))

        # Check for valleys between peaks
        if len(peaks) >= 2:
            # Sort peaks by height
            peaks.sort(key=lambda p: p[1], reverse=True)
            top_two = sorted(peaks[:2], key=lambda p: p[0])

            # Find minimum between the two tallest peaks
            left_idx = top_two[0][0]
            right_idx = top_two[1][0]
            valley_min = min(smoothed[left_idx:right_idx + 1])
            peak_min = min(top_two[0][1], top_two[1][1])

            # Bimodal if valley is less than 50% of the smaller peak
            if peak_min > 0 and valley_min < peak_min * 0.5:
                profile.is_bimodal = True
                profile.mode_centers_ns = [
                    bin_edges[top_two[0][0]] + bin_width / 2,
                    bin_edges[top_two[1][0]] + bin_width / 2,
                ]
                # Estimate weights by splitting at valley
                valley_idx = left_idx + smoothed[left_idx:right_idx + 1].index(valley_min)
                left_count = sum(counts[:valley_idx])
                right_count = sum(counts[valley_idx:])
                total = left_count + right_count
                if total > 0:
                    profile.mode_weights = [
                        left_count / total,
                        right_count / total,
                    ]

        # Detect heavy tail: if p99/p50 ratio > 5x, there is a heavy tail
        if profile.median_ns > 0:
            tail_ratio = profile.p99_ns / profile.median_ns
            if tail_ratio > 5.0:
                profile.has_heavy_tail = True
                # Threshold is where the tail begins (~p95)
                profile.tail_threshold_ns = profile.p95_ns

        # Detect periodic spikes using autocorrelation on binned counts
        # This is a simplified frequency analysis
        if n >= 100:
            spike_period = self._detect_periodicity_in_histogram(counts)
            if spike_period > 0:
                profile.has_periodic_spikes = True
                # Convert bin period to approximate time period
                # Each bin represents bin_width ns of timing variation
                # But spike_period is in units of histogram bins (not time)
                # We need the original sampling rate to convert properly.
                # Store as bin count; caller converts using known sampling interval.
                profile.spike_interval_s = spike_period

        return profile

    @staticmethod
    def _detect_periodicity_in_histogram(
        counts: List[int],
        min_period: int = 3,
        max_period: int = 50,
    ) -> float:
        """
        Detect periodicity in histogram bin counts using autocorrelation.

        Returns the dominant period (in bin units), or 0 if none found.
        """
        n = len(counts)
        if n < min_period * 2:
            return 0.0

        mean_c = sum(counts) / n
        # Normalize
        centered = [c - mean_c for c in counts]
        var = sum(c * c for c in centered)
        if var == 0:
            return 0.0

        best_period = 0
        best_corr = 0.3  # minimum threshold to consider periodic

        for lag in range(min_period, min(max_period, n // 2)):
            corr = sum(
                centered[i] * centered[i + lag]
                for i in range(n - lag)
            ) / var
            if corr > best_corr:
                best_corr = corr
                best_period = lag

        return float(best_period)

    # ------------------------------------------------------------------
    # 3. Shared Resource Mapping
    # ------------------------------------------------------------------

    async def map_shared_resources(
        self,
        endpoints: List[str],
        n_samples: int = 2000,
        concurrency: int = 20,
    ) -> List[EndpointCorrelation]:
        """
        Probe multiple endpoints simultaneously and compute cross-correlation
        of their timing series to identify shared backend resources.

        If two endpoints have timing correlation > 0.7, they likely share
        a backend resource (database connection pool, cache, CPU).

        The key insight: when a database is under load, ALL endpoints
        hitting that database slow down simultaneously. By measuring
        timing correlation, we can map which endpoints share which
        backend resources — information that is invisible to conventional
        testing.
        """
        if len(endpoints) < 2:
            return []

        # Collect timing series for all endpoints in parallel
        # Each series has timestamps + latency, aligned by wall clock
        endpoint_series: Dict[str, List[Tuple[float, float]]] = {}
        semaphore = asyncio.Semaphore(concurrency)

        async def _probe_endpoint(
            client: httpx.AsyncClient,
            url: str,
            n: int,
        ) -> List[Tuple[float, float]]:
            """Collect (wall_clock_ns, latency_ns) pairs."""
            series: List[Tuple[float, float]] = []
            for _ in range(n):
                async with semaphore:
                    wall_t = time.perf_counter_ns()
                    t0 = time.perf_counter_ns()
                    try:
                        await client.get(url)
                    except httpx.HTTPError:
                        continue
                    latency = float(time.perf_counter_ns() - t0)
                    series.append((float(wall_t), latency))
            return series

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            verify=False,
            headers={"User-Agent": self._user_agent},
            limits=httpx.Limits(
                max_connections=concurrency * len(endpoints),
                max_keepalive_connections=concurrency,
            ),
        ) as client:
            # Launch all endpoint probes in parallel
            tasks = {
                url: asyncio.create_task(
                    _probe_endpoint(client, url, n_samples)
                )
                for url in endpoints
            }
            for url, task in tasks.items():
                try:
                    endpoint_series[url] = await task
                except Exception as exc:
                    logger.warning(
                        "Timing probe failed for %s: %s", url, exc,
                    )
                    endpoint_series[url] = []

        # Compute pairwise cross-correlations
        correlations: List[EndpointCorrelation] = []

        endpoint_list = list(endpoints)
        for i in range(len(endpoint_list)):
            for j in range(i + 1, len(endpoint_list)):
                url_a = endpoint_list[i]
                url_b = endpoint_list[j]
                series_a = endpoint_series.get(url_a, [])
                series_b = endpoint_series.get(url_b, [])

                if len(series_a) < 10 or len(series_b) < 10:
                    continue

                # Extract latency-only series (aligned by index, not wall clock)
                lat_a = [s[1] for s in series_a]
                lat_b = [s[1] for s in series_b]

                # Truncate to same length
                min_len = min(len(lat_a), len(lat_b))
                lat_a = lat_a[:min_len]
                lat_b = lat_b[:min_len]

                corr, lag = self._cross_correlate(lat_a, lat_b)

                ec = EndpointCorrelation(
                    endpoint_a=url_a,
                    endpoint_b=url_b,
                    correlation=corr,
                    lag_samples=lag,
                    shared_resource=abs(corr) > 0.7,
                )

                # Infer resource type from correlation characteristics
                if ec.shared_resource:
                    ec.resource_type = self._infer_resource_type(
                        lat_a, lat_b, corr, lag,
                    )

                correlations.append(ec)

        logger.info(
            "Shared resource mapping: %d endpoint pairs, %d correlated (>0.7)",
            len(correlations),
            sum(1 for c in correlations if c.shared_resource),
        )
        return correlations

    @staticmethod
    def _cross_correlate(
        series_a: List[float],
        series_b: List[float],
        max_lag: int = 20,
    ) -> Tuple[float, int]:
        """
        Compute normalized cross-correlation between two timing series.

        Returns (max_correlation, optimal_lag).
        Lag is in sample units; positive lag means B lags behind A.
        """
        n = len(series_a)
        if n < 2:
            return 0.0, 0

        mean_a = sum(series_a) / n
        mean_b = sum(series_b) / n

        std_a = math.sqrt(sum((x - mean_a) ** 2 for x in series_a) / (n - 1))
        std_b = math.sqrt(sum((x - mean_b) ** 2 for x in series_b) / (n - 1))

        if std_a == 0 or std_b == 0:
            return 0.0, 0

        best_corr = 0.0
        best_lag = 0

        for lag in range(-max_lag, max_lag + 1):
            # Compute correlation at this lag
            total = 0.0
            count = 0
            for i in range(n):
                j = i + lag
                if 0 <= j < n:
                    total += (series_a[i] - mean_a) * (series_b[j] - mean_b)
                    count += 1

            if count > 0:
                corr = total / (count * std_a * std_b)
                if abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_lag = lag

        return best_corr, best_lag

    @staticmethod
    def _infer_resource_type(
        series_a: List[float],
        series_b: List[float],
        correlation: float,
        lag: int,
    ) -> str:
        """
        Infer the type of shared resource from timing correlation patterns.

        - Database: high correlation (>0.8), near-zero lag, both series
          show occasional spikes (lock contention).
        - Cache: very high correlation (>0.9), zero lag, low variance
          (cache hits are fast and consistent).
        - Queue: moderate correlation (0.7-0.85), non-zero lag
          (one endpoint produces, another consumes with delay).
        - CPU: high correlation, lag varies with load, both series
          show gradual trends (CPU saturation).
        """
        # Compute coefficient of variation for both series
        def _cv(s: List[float]) -> float:
            if not s:
                return 0.0
            m = sum(s) / len(s)
            if m == 0:
                return 0.0
            std = math.sqrt(sum((x - m) ** 2 for x in s) / max(len(s) - 1, 1))
            return std / m

        cv_a = _cv(series_a)
        cv_b = _cv(series_b)
        avg_cv = (cv_a + cv_b) / 2

        abs_lag = abs(lag)

        if correlation > 0.9 and abs_lag <= 1 and avg_cv < 0.3:
            return "cache"
        elif correlation > 0.8 and abs_lag <= 2:
            return "database"
        elif 0.7 <= correlation <= 0.85 and abs_lag >= 3:
            return "queue"
        else:
            return "cpu"

    # ------------------------------------------------------------------
    # 4. Background Job Detection
    # ------------------------------------------------------------------

    async def detect_background_jobs(
        self,
        endpoint: str,
        duration_s: float = 3600,
        probe_interval_s: float = 2.0,
    ) -> List[BackgroundJobSignal]:
        """
        Probe an endpoint every probe_interval_s seconds for duration_s,
        then analyze the timing series for periodic components.

        Detects:
        - Cron jobs (period matches common cron intervals: 60s, 300s, 3600s)
        - GC pauses (irregular spikes with ~10-100ms amplitude)
        - Cache evictions (periodic latency increases with gradual decay)
        - Database replication lag (periodic spikes at replication interval)

        This is impossible for human pentesters because it requires
        sustained probing over long durations with precise timing.
        """
        total_probes = int(duration_s / probe_interval_s)
        timestamps: List[float] = []
        latencies: List[float] = []

        logger.info(
            "Background job detection: probing %s every %.1fs for %.0fs (%d probes)",
            endpoint, probe_interval_s, duration_s, total_probes,
        )

        async with httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            verify=False,
            headers={"User-Agent": self._user_agent},
        ) as client:
            start_time = time.monotonic()

            for probe_idx in range(total_probes):
                expected_time = start_time + probe_idx * probe_interval_s
                now = time.monotonic()
                if now < expected_time:
                    await asyncio.sleep(expected_time - now)

                t0 = time.perf_counter_ns()
                try:
                    await client.get(endpoint)
                except httpx.HTTPError:
                    continue
                latency_ns = float(time.perf_counter_ns() - t0)

                timestamps.append(time.monotonic() - start_time)
                latencies.append(latency_ns)

        if len(latencies) < 20:
            logger.warning(
                "Too few samples (%d) for background job detection", len(latencies),
            )
            return []

        # Analyze the timing series for periodic components
        signals = self._find_periodic_signals(
            timestamps, latencies, probe_interval_s,
        )

        logger.info(
            "Background job detection complete: %d signals found", len(signals),
        )
        for sig in signals:
            sig.endpoint = endpoint

        return signals

    def _find_periodic_signals(
        self,
        timestamps: List[float],
        latencies: List[float],
        sample_interval_s: float,
    ) -> List[BackgroundJobSignal]:
        """
        Find periodic components in a timing series using autocorrelation.

        Checks for common cron periods (60s, 120s, 300s, 600s, 900s, 1800s, 3600s)
        and also scans for arbitrary periods via autocorrelation peaks.
        """
        signals: List[BackgroundJobSignal] = []
        n = len(latencies)

        if n < 10:
            return signals

        # Remove trend (simple detrending: subtract rolling mean)
        window = min(20, n // 5)
        if window < 2:
            window = 2
        detrended = list(latencies)
        for i in range(n):
            start = max(0, i - window // 2)
            end = min(n, i + window // 2 + 1)
            local_mean = sum(latencies[start:end]) / (end - start)
            detrended[i] = latencies[i] - local_mean

        mean_d = sum(detrended) / n
        centered = [d - mean_d for d in detrended]
        var = sum(c * c for c in centered)
        if var == 0:
            return signals

        # Compute autocorrelation at lags corresponding to common periods
        common_periods_s = [60, 120, 300, 600, 900, 1800, 3600]

        for period_s in common_periods_s:
            lag = int(period_s / sample_interval_s)
            if lag < 2 or lag >= n // 2:
                continue

            # Autocorrelation at this lag
            corr = sum(
                centered[i] * centered[i + lag]
                for i in range(n - lag)
            ) / var

            if corr > 0.25:  # Significant periodicity
                # Estimate amplitude: RMS of detrended signal
                amplitude = math.sqrt(sum(d * d for d in detrended) / n)

                # Classify the signal
                cause = self._classify_periodic_signal(
                    period_s, amplitude, latencies,
                )

                signals.append(BackgroundJobSignal(
                    period_s=period_s,
                    amplitude_ns=amplitude,
                    confidence=min(1.0, corr * 2),  # scale correlation to confidence
                    likely_cause=cause,
                ))

        # Also scan for non-standard periods via autocorrelation peaks
        max_lag = min(n // 2, int(3600 / sample_interval_s))
        autocorr: List[float] = []
        for lag in range(1, max_lag + 1):
            c = sum(
                centered[i] * centered[i + lag]
                for i in range(n - lag)
            ) / var
            autocorr.append(c)

        # Find peaks in autocorrelation
        for i in range(1, len(autocorr) - 1):
            if (autocorr[i] > autocorr[i - 1]
                    and autocorr[i] > autocorr[i + 1]
                    and autocorr[i] > 0.25):
                period_s = (i + 1) * sample_interval_s
                # Skip if already detected as a common period
                if any(abs(s.period_s - period_s) < sample_interval_s * 2
                       for s in signals):
                    continue

                amplitude = math.sqrt(sum(d * d for d in detrended) / n)
                cause = self._classify_periodic_signal(
                    period_s, amplitude, latencies,
                )
                signals.append(BackgroundJobSignal(
                    period_s=period_s,
                    amplitude_ns=amplitude,
                    confidence=min(1.0, autocorr[i] * 2),
                    likely_cause=cause,
                ))

        # Sort by confidence
        signals.sort(key=lambda s: s.confidence, reverse=True)
        return signals

    @staticmethod
    def _classify_periodic_signal(
        period_s: float,
        amplitude_ns: float,
        latencies: List[float],
    ) -> str:
        """Classify a periodic timing signal by its characteristics."""
        amplitude_ms = amplitude_ns / 1_000_000

        # Cron jobs: periods that are round multiples of 60s
        if period_s % 60 < 2 and amplitude_ms > 5:
            return "cron"

        # GC pauses: short period (2-30s), high amplitude spikes
        if 2 <= period_s <= 30 and amplitude_ms > 50:
            return "gc"

        # Cache eviction: moderate period, moderate amplitude
        if 30 <= period_s <= 600 and 1 < amplitude_ms < 50:
            return "cache_eviction"

        # Replication: period matches common replication intervals
        if period_s in (1, 5, 10, 30, 60) and amplitude_ms > 2:
            return "replication"

        return "unknown"

    # ------------------------------------------------------------------
    # 5. Architecture Inference
    # ------------------------------------------------------------------

    def infer_internal_architecture(
        self,
        correlations: List[EndpointCorrelation],
        jobs: List[BackgroundJobSignal],
        profiles: Optional[Dict[str, DistributionProfile]] = None,
    ) -> InternalArchitectureMap:
        """
        Synthesize all timing intelligence into an inferred internal
        architecture map.

        Combines:
        - Cross-correlation data to identify shared resource groups
        - Background job signals to identify infrastructure patterns
        - Distribution profiles to characterize endpoint behavior

        Returns a structured architecture map with security implications.
        """
        arch = InternalArchitectureMap()
        arch.background_jobs = list(jobs)
        if profiles:
            arch.endpoint_profiles = dict(profiles)

        # Build resource groups from correlations using union-find
        # Endpoints sharing a resource (correlation > 0.7) are grouped
        parent: Dict[str, str] = {}

        def _find(x: str) -> str:
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x

        def _union(a: str, b: str) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[ra] = rb

        # Initialize all endpoints
        all_endpoints: Set[str] = set()
        for c in correlations:
            all_endpoints.add(c.endpoint_a)
            all_endpoints.add(c.endpoint_b)
        for ep in all_endpoints:
            parent[ep] = ep

        # Union correlated endpoints
        for c in correlations:
            if c.shared_resource:
                _union(c.endpoint_a, c.endpoint_b)

        # Extract groups
        groups: Dict[str, List[str]] = {}
        for ep in all_endpoints:
            root = _find(ep)
            groups.setdefault(root, []).append(ep)

        # Classify each group by dominant resource type
        for root, members in groups.items():
            if len(members) < 2:
                continue

            # Count resource type votes from correlations within this group
            type_votes: Dict[str, int] = {}
            for c in correlations:
                if c.shared_resource and _find(c.endpoint_a) == _find(root):
                    rt = c.resource_type or "unknown"
                    type_votes[rt] = type_votes.get(rt, 0) + 1

            dominant_type = max(type_votes, key=type_votes.get) if type_votes else "unknown"

            arch.resource_groups.append({
                "endpoints": sorted(members),
                "resource_type": dominant_type,
                "size": len(members),
            })

            # Add to typed lists
            if dominant_type == "database":
                arch.shared_databases.append(sorted(members))
            elif dominant_type == "cache":
                arch.shared_caches.append(sorted(members))
            elif dominant_type == "queue":
                arch.shared_queues.append(sorted(members))

        # Generate human-readable summary
        summary_lines = ["Inferred Internal Architecture:"]

        if arch.shared_databases:
            summary_lines.append(
                f"\nShared Databases ({len(arch.shared_databases)} groups):"
            )
            for i, group in enumerate(arch.shared_databases):
                summary_lines.append(f"  DB Group {i + 1}: {', '.join(group)}")

        if arch.shared_caches:
            summary_lines.append(
                f"\nShared Caches ({len(arch.shared_caches)} groups):"
            )
            for i, group in enumerate(arch.shared_caches):
                summary_lines.append(f"  Cache Group {i + 1}: {', '.join(group)}")

        if arch.shared_queues:
            summary_lines.append(
                f"\nShared Queues ({len(arch.shared_queues)} groups):"
            )
            for i, group in enumerate(arch.shared_queues):
                summary_lines.append(f"  Queue Group {i + 1}: {', '.join(group)}")

        if arch.background_jobs:
            summary_lines.append(
                f"\nBackground Jobs ({len(arch.background_jobs)} detected):"
            )
            for j in arch.background_jobs:
                summary_lines.append(
                    f"  {j.likely_cause}: period={j.period_s:.0f}s, "
                    f"amplitude={j.amplitude_ns / 1_000_000:.1f}ms, "
                    f"confidence={j.confidence:.0%}"
                )

        if profiles:
            bimodal = [
                ep for ep, p in profiles.items() if p.is_bimodal
            ]
            if bimodal:
                summary_lines.append(
                    f"\nBimodal Endpoints (two code paths): {', '.join(bimodal)}"
                )
            heavy_tail = [
                ep for ep, p in profiles.items() if p.has_heavy_tail
            ]
            if heavy_tail:
                summary_lines.append(
                    f"\nHeavy-Tail Endpoints (background processing): {', '.join(heavy_tail)}"
                )

        # Security implications
        summary_lines.append("\nSecurity Implications:")
        if arch.shared_databases:
            summary_lines.append(
                "  - Shared database groups reveal which endpoints can be used "
                "for resource exhaustion attacks against other endpoints."
            )
        if any(p.is_bimodal for p in (profiles or {}).values()):
            summary_lines.append(
                "  - Bimodal response times indicate branching logic (e.g., "
                "valid vs invalid input) — timing side-channel opportunity."
            )
        if arch.background_jobs:
            crons = [j for j in arch.background_jobs if j.likely_cause == "cron"]
            if crons:
                summary_lines.append(
                    f"  - {len(crons)} cron job(s) detected — may create TOCTOU "
                    f"race windows at known intervals."
                )

        arch.summary = "\n".join(summary_lines)

        logger.info(
            "Architecture inference complete: %d resource groups, "
            "%d background jobs, %d bimodal endpoints",
            len(arch.resource_groups),
            len(arch.background_jobs),
            sum(1 for p in (profiles or {}).values() if p.is_bimodal),
        )
        return arch
