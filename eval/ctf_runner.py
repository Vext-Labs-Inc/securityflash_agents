"""CTF scenario runner for agent evaluation.

Usage:
    python -m eval.ctf_runner --scenario scenarios/juice-shop-sqli.yaml
    python -m eval.ctf_runner --scenario-dir scenarios/ --report results.json
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from eval.grader import grade, GradeResult

logger = logging.getLogger(__name__)


def load_scenario(path: str) -> Dict[str, Any]:
    """Load a YAML scenario file."""
    with open(path) as f:
        return yaml.safe_load(f)


def collect_findings_from_run(api_url: str, token: str, run_id: str) -> List[Dict[str, Any]]:
    """Collect all findings from a completed run via the API."""
    import requests

    headers = {"X-Internal-Token": token}
    findings = []

    # Get tool executions
    resp = requests.get(
        f"{api_url}/api/v1/runs/{run_id}/executions",
        headers=headers,
        timeout=10,
    )
    if resp.ok:
        for ex in resp.json():
            output = ex.get("output") or {}
            # Browser agent findings
            if isinstance(output, dict) and "findings" in output:
                findings.extend(output["findings"])
            # CLI tool outputs that look like findings
            if ex.get("status") == "SUCCESS" and output:
                findings.append({
                    "type": ex.get("tool_name", "unknown"),
                    "endpoint": (ex.get("input") or {}).get("target", ""),
                    "content": json.dumps(output)[:500],
                    "source": "cli_tool",
                })

    # Get explicit findings
    resp = requests.get(
        f"{api_url}/api/v1/runs/{run_id}/findings",
        headers=headers,
        timeout=10,
    )
    if resp.ok:
        findings.extend(resp.json())

    return findings


def wait_for_run_completion(
    api_url: str, token: str, run_id: str, timeout_sec: int = 600, poll_sec: int = 10
) -> Optional[Dict[str, Any]]:
    """Poll until a run completes or times out."""
    import requests

    headers = {"X-Internal-Token": token}
    start = time.time()

    while time.time() - start < timeout_sec:
        try:
            resp = requests.get(f"{api_url}/api/v1/runs/{run_id}", headers=headers, timeout=10)
            if resp.ok:
                run = resp.json()
                status = run.get("status", "")
                if status in ("COMPLETED", "FAILED", "ABORTED", "CANCELED"):
                    return run
                logger.info("Run %s status: %s (%.0fs elapsed)", run_id, status, time.time() - start)
        except Exception as e:
            logger.warning("Poll error: %s", e)
        time.sleep(poll_sec)

    logger.error("Run %s timed out after %ds", run_id, timeout_sec)
    return None


def run_scenario(
    scenario: Dict[str, Any],
    api_url: str,
    token: str,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a single CTF scenario and return grading results."""
    name = scenario.get("name", "unnamed")
    expected = scenario.get("expected_findings", [])
    timeout = scenario.get("max_runtime_sec", 600)
    passing = scenario.get("passing_score", 0.6)

    logger.info("=== Scenario: %s ===", name)
    logger.info("Expected findings: %d, passing score: %.0f%%", len(expected), passing * 100)

    if not run_id:
        logger.error("No run_id provided. Create a run against the scenario target first.")
        return {"scenario": name, "error": "no_run_id"}

    # Wait for completion
    run = wait_for_run_completion(api_url, token, run_id, timeout_sec=timeout)
    if not run:
        return {"scenario": name, "error": "timeout", "score": 0.0}

    # Collect findings
    actual = collect_findings_from_run(api_url, token, run_id)
    logger.info("Collected %d actual findings", len(actual))

    # Grade
    result = grade(actual, expected)

    passed = result.score >= passing
    status = "PASS" if passed else "FAIL"
    logger.info(
        "%s %s: %.1f%% (threshold: %.0f%%, matched: %d/%d)",
        status, name, result.score * 100, passing * 100,
        len(result.matched), len(expected),
    )

    if result.missed:
        logger.info("Missed findings:")
        for m in result.missed:
            logger.info("  - [%s] %s", m.get("type", "?"), m.get("endpoint", "?"))

    return {
        "scenario": name,
        "status": status,
        "score": result.score,
        "passing_score": passing,
        "matched_count": len(result.matched),
        "expected_count": len(expected),
        "missed": result.missed,
        "extra_count": len(result.extra),
        "run_id": run_id,
        "run_status": run.get("status") if run else None,
    }


def main():
    parser = argparse.ArgumentParser(description="CTF Scenario Runner")
    parser.add_argument("--scenario", type=str, help="Path to scenario YAML file")
    parser.add_argument("--scenario-dir", type=str, help="Directory of scenario YAML files")
    parser.add_argument("--api-url", type=str, required=True, help="Control plane API URL")
    parser.add_argument("--token", type=str, required=True, help="Internal service token")
    parser.add_argument("--run-id", type=str, help="Existing run ID to evaluate")
    parser.add_argument("--report", type=str, help="Output JSON report path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    scenarios = []
    if args.scenario:
        scenarios.append(load_scenario(args.scenario))
    elif args.scenario_dir:
        for p in sorted(Path(args.scenario_dir).glob("*.yaml")):
            scenarios.append(load_scenario(str(p)))
    else:
        parser.error("Provide --scenario or --scenario-dir")

    results = []
    for scenario in scenarios:
        result = run_scenario(scenario, args.api_url, args.token, run_id=args.run_id)
        results.append(result)

    # Summary
    passed = sum(1 for r in results if r.get("status") == "PASS")
    total = len(results)
    avg_score = sum(r.get("score", 0) for r in results) / total if total else 0

    print(f"\n{'='*60}")
    print(f"Results: {passed}/{total} passed, avg score: {avg_score:.1%}")
    for r in results:
        status = r.get("status", "ERROR")
        icon = "✅" if status == "PASS" else "❌" if status == "FAIL" else "⚠️"
        print(f"  {icon} {r['scenario']}: {r.get('score', 0):.0%}")
    print(f"{'='*60}\n")

    if args.report:
        with open(args.report, "w") as f:
            json.dump({"results": results, "passed": passed, "total": total, "avg_score": avg_score}, f, indent=2)
        print(f"Report written to {args.report}")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
