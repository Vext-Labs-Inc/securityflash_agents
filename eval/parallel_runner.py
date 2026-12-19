#!/usr/bin/env python3
"""
Parallel CTF Runner - Run tests on multiple platforms simultaneously.

Usage:
    python -m eval.parallel_runner --platforms juice-shop,dvwa,webgoat --runs-per-platform 5
"""
import argparse
import asyncio
import json
import logging
import os
import sys
import time
import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

import httpx

from eval.strict_grader import (
    GradingMode,
    StrictGradeResult,
    format_grade_report,
    grade_strict,
    normalize_type,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class PlatformConfig:
    """Configuration for a CTF platform."""
    name: str
    service_url: str  # Kubernetes service URL
    scenario_file: str
    scope_template: Dict[str, Any]


# Platform configurations
PLATFORMS = {
    "juice-shop": PlatformConfig(
        name="OWASP Juice Shop",
        service_url="http://juice-shop.vext-runs.svc.cluster.local:3000",
        scenario_file="juice-shop-comprehensive.yaml",
        scope_template={
            "scope_type": "web_app",
            "approved_tools": ["*"],
            "attack_vectors_allowed": ["*"],
            "attack_vectors_prohibited": [],
            "excluded_targets": [],
        },
    ),
    "dvwa": PlatformConfig(
        name="Damn Vulnerable Web App",
        service_url="http://dvwa.vext-runs.svc.cluster.local:80",
        scenario_file="dvwa-basic.yaml",
        scope_template={
            "scope_type": "web_app",
            "approved_tools": ["*"],
            "attack_vectors_allowed": ["*"],
            "attack_vectors_prohibited": [],
            "excluded_targets": [],
        },
    ),
    "webgoat": PlatformConfig(
        name="OWASP WebGoat",
        service_url="http://webgoat.vext-runs.svc.cluster.local:8080/WebGoat",
        scenario_file="webgoat-basic.yaml",
        scope_template={
            "scope_type": "web_app",
            "approved_tools": ["*"],
            "attack_vectors_allowed": ["*"],
            "attack_vectors_prohibited": [],
            "excluded_targets": [],
        },
    ),
}


class CTFRunner:
    """Runner for CTF platform tests."""

    def __init__(
        self,
        api_base: str,
        token: str,
        project_id: str,
        scenarios_dir: str = "eval/scenarios",
    ):
        self.api_base = api_base.rstrip("/")
        self.token = token
        self.project_id = project_id
        self.scenarios_dir = Path(scenarios_dir)
        self.client = httpx.Client(
            timeout=120.0,
            headers={"Authorization": f"Bearer {token}"},
        )

    def load_scenario(self, scenario_file: str) -> Dict[str, Any]:
        """Load scenario from YAML file."""
        path = self.scenarios_dir / scenario_file
        if not path.exists():
            raise FileNotFoundError(f"Scenario not found: {path}")
        with open(path) as f:
            return yaml.safe_load(f)

    def create_scope(self, platform: PlatformConfig) -> str:
        """Create a new scope for the platform."""
        scope_data = {
            **platform.scope_template,
            "targets": [
                {
                    "type": "url",
                    "value": platform.service_url,
                    "criticality": "HIGH",
                }
            ],
        }

        resp = self.client.post(
            f"{self.api_base}/projects/{self.project_id}/scopes",
            json=scope_data,
        )
        resp.raise_for_status()
        scope = resp.json()
        scope_id = scope["id"]

        # Lock the scope
        self.client.post(
            f"{self.api_base}/projects/{self.project_id}/scopes/{scope_id}/lock",
            json={
                "locked_by": "parallel-runner",
                "signature": f"auto-lock-{int(time.time())}",
            },
        )

        return scope_id

    def create_run(self, scope_id: str) -> str:
        """Create a new run."""
        resp = self.client.post(
            f"{self.api_base}/projects/{self.project_id}/runs",
            json={
                "scope_id": scope_id,
                "policy_version": "1.0.0",
            },
        )
        resp.raise_for_status()
        return resp.json()["id"]

    def start_run(self, run_id: str) -> Dict[str, Any]:
        """Start a run."""
        resp = self.client.post(
            f"{self.api_base}/runs/{run_id}/start",
            json={
                "started_by": "parallel-runner",
                "engineer_approval": "auto",
                "reviewer_approval": "auto",
            },
        )
        resp.raise_for_status()
        return resp.json()

    def get_run_status(self, run_id: str) -> Dict[str, Any]:
        """Get run status."""
        resp = self.client.get(f"{self.api_base}/runs/{run_id}")
        if resp.status_code == 404:
            return {"status": "NOT_FOUND"}
        resp.raise_for_status()
        return resp.json()

    def wait_for_completion(
        self,
        run_id: str,
        timeout_seconds: int = 1800,
        poll_interval: int = 30,
    ) -> Dict[str, Any]:
        """Wait for run to complete."""
        start = time.time()
        while time.time() - start < timeout_seconds:
            status = self.get_run_status(run_id)
            run_status = status.get("status", "UNKNOWN")

            if run_status in ("COMPLETED", "FAILED", "STOPPED"):
                return status

            logger.info(
                "Run %s: %s (%d tools) - waiting...",
                run_id[:8],
                run_status,
                status.get("tool_call_count", 0),
            )
            time.sleep(poll_interval)

        return {"status": "TIMEOUT", "run_id": run_id}

    def get_findings(self, run_id: str) -> List[Dict[str, Any]]:
        """Get findings from run report."""
        resp = self.client.get(f"{self.api_base}/runs/{run_id}/report?format=html")
        if resp.status_code != 200:
            return []

        data = resp.json()
        return data.get("summary", {}).get("findings", [])

    def grade_run(
        self,
        run_id: str,
        scenario: Dict[str, Any],
        mode: GradingMode = GradingMode.TYPE_ONLY,
    ) -> StrictGradeResult:
        """Grade a run against scenario."""
        findings = self.get_findings(run_id)
        expected = scenario.get("expected_findings", [])
        return grade_strict(findings, expected, mode)

    def run_platform_test(
        self,
        platform_key: str,
        run_number: int,
    ) -> Dict[str, Any]:
        """Run a single test on a platform."""
        platform = PLATFORMS[platform_key]
        logger.info(
            "Starting %s run #%d on %s",
            platform_key,
            run_number,
            platform.name,
        )

        result = {
            "platform": platform_key,
            "run_number": run_number,
            "started_at": datetime.utcnow().isoformat(),
        }

        try:
            # Load scenario
            scenario = self.load_scenario(platform.scenario_file)
            result["scenario"] = platform.scenario_file
            result["expected_findings"] = len(scenario.get("expected_findings", []))

            # Create scope and run
            scope_id = self.create_scope(platform)
            run_id = self.create_run(scope_id)
            result["run_id"] = run_id
            result["scope_id"] = scope_id

            logger.info("Created run %s for %s #%d", run_id[:8], platform_key, run_number)

            # Start run
            self.start_run(run_id)

            # Wait for completion
            final_status = self.wait_for_completion(run_id)
            result["status"] = final_status.get("status")
            result["tool_call_count"] = final_status.get("tool_call_count", 0)
            result["completed_at"] = datetime.utcnow().isoformat()

            # Grade if completed
            if result["status"] == "COMPLETED":
                grade_result = self.grade_run(run_id, scenario)
                result["score_type_only"] = grade_result.score_pct
                result["matched"] = grade_result.matched_count
                result["missed"] = len(grade_result.missed)
                result["extra"] = len(grade_result.extra)

                # Also grade with endpoint matching
                grade_ep = self.grade_run(run_id, scenario, GradingMode.TYPE_AND_ENDPOINT)
                result["score_type_endpoint"] = grade_ep.score_pct

        except Exception as e:
            logger.error("Error in %s #%d: %s", platform_key, run_number, e)
            result["status"] = "ERROR"
            result["error"] = str(e)

        return result


def run_parallel_tests(
    platforms: List[str],
    runs_per_platform: int,
    api_base: str,
    token: str,
    project_id: str,
    max_workers: int = 6,
) -> List[Dict[str, Any]]:
    """Run tests on multiple platforms in parallel."""

    runner = CTFRunner(api_base, token, project_id)

    # Build task list
    tasks = []
    for platform in platforms:
        if platform not in PLATFORMS:
            logger.warning("Unknown platform: %s", platform)
            continue
        for run_num in range(1, runs_per_platform + 1):
            tasks.append((platform, run_num))

    logger.info(
        "Starting %d tests across %d platforms (%d runs each)",
        len(tasks),
        len(platforms),
        runs_per_platform,
    )

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(runner.run_platform_test, platform, run_num): (platform, run_num)
            for platform, run_num in tasks
        }

        for future in as_completed(futures):
            platform, run_num = futures[future]
            try:
                result = future.result()
                results.append(result)

                # Log progress
                score = result.get("score_type_only", "N/A")
                logger.info(
                    "Completed %s #%d: %s - Score: %s%%",
                    platform,
                    run_num,
                    result.get("status"),
                    score,
                )
            except Exception as e:
                logger.error("Failed %s #%d: %s", platform, run_num, e)
                results.append({
                    "platform": platform,
                    "run_number": run_num,
                    "status": "ERROR",
                    "error": str(e),
                })

    return results


def print_summary(results: List[Dict[str, Any]]) -> None:
    """Print summary of all results."""
    print("\n" + "=" * 80)
    print("PARALLEL TEST SUMMARY")
    print("=" * 80)

    # Group by platform
    by_platform = {}
    for r in results:
        platform = r.get("platform", "unknown")
        if platform not in by_platform:
            by_platform[platform] = []
        by_platform[platform].append(r)

    for platform, runs in sorted(by_platform.items()):
        completed = [r for r in runs if r.get("status") == "COMPLETED"]
        failed = [r for r in runs if r.get("status") != "COMPLETED"]

        scores = [r.get("score_type_only", 0) for r in completed if r.get("score_type_only")]
        avg_score = sum(scores) / len(scores) if scores else 0

        print(f"\n{platform.upper()}:")
        print(f"  Completed: {len(completed)}/{len(runs)}")
        print(f"  Avg Score (type match): {avg_score:.1f}%")

        if scores:
            print(f"  Score Range: {min(scores):.1f}% - {max(scores):.1f}%")

        for r in runs:
            run_id = r.get("run_id", "N/A")[:8]
            status = r.get("status", "UNKNOWN")
            score = r.get("score_type_only", "N/A")
            tools = r.get("tool_call_count", 0)
            print(f"    Run {run_id}: {status} - {score}% ({tools} tools)")

    # Overall stats
    all_completed = [r for r in results if r.get("status") == "COMPLETED"]
    all_scores = [r.get("score_type_only", 0) for r in all_completed if r.get("score_type_only")]

    print("\n" + "-" * 80)
    print(f"OVERALL: {len(all_completed)}/{len(results)} completed")
    if all_scores:
        print(f"  Average Score: {sum(all_scores)/len(all_scores):.1f}%")
        print(f"  Best Score: {max(all_scores):.1f}%")
        print(f"  Worst Score: {min(all_scores):.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Run parallel CTF tests")
    parser.add_argument(
        "--platforms",
        default="juice-shop,dvwa,webgoat",
        help="Comma-separated list of platforms",
    )
    parser.add_argument(
        "--runs-per-platform",
        type=int,
        default=5,
        help="Number of runs per platform",
    )
    parser.add_argument(
        "--api-base",
        default=os.getenv("CONTROL_PLANE_API_URL", "http://localhost:8000/api/v1"),
        help="API base URL",
    )
    parser.add_argument(
        "--token",
        default=os.getenv("INTERNAL_SERVICE_TOKEN", ""),
        help="Auth token",
    )
    parser.add_argument(
        "--project-id",
        default=os.getenv("PROJECT_ID", ""),
        help="Project ID",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Max parallel workers",
    )
    parser.add_argument(
        "--output",
        default="parallel_results.json",
        help="Output file for results",
    )

    args = parser.parse_args()

    platforms = [p.strip() for p in args.platforms.split(",") if p.strip()]

    if not args.token:
        print("ERROR: Token required (--token or INTERNAL_SERVICE_TOKEN env)")
        sys.exit(1)

    if not args.project_id:
        print("ERROR: Project ID required (--project-id or PROJECT_ID env)")
        sys.exit(1)

    results = run_parallel_tests(
        platforms=platforms,
        runs_per_platform=args.runs_per_platform,
        api_base=args.api_base,
        token=args.token,
        project_id=args.project_id,
        max_workers=args.max_workers,
    )

    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {args.output}")

    # Print summary
    print_summary(results)


if __name__ == "__main__":
    main()
