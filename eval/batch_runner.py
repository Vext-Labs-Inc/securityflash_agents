"""Batch runner for mass parallel agent training runs.

Launches N concurrent runs against CTF targets, waits for completion, grades all.

Usage:
    python -m eval.batch_runner \
        --api-url http://vext-api.vext-staging:8000 \
        --token $INTERNAL_SERVICE_TOKEN \
        --target juice-shop=http://juice-shop.vext-runs:3000 \
        --target dvwa=http://dvwa.vext-runs:80 \
        --target webgoat=http://webgoat.vext-runs:8080 \
        --runs-per-target 25 \
        --scenario-dir eval/scenarios/ \
        --report results.json
"""
import argparse
import json
import logging
import sys
import time
import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import yaml

from eval.grader import grade

logger = logging.getLogger(__name__)


def create_run(
    api_url: str,
    token: str,
    project_id: str,
    scope_id: str,
    objective: str,
    max_iterations: int = 30,
) -> Optional[str]:
    """Create a new run via the API. Returns run_id or None."""
    try:
        resp = requests.post(
            f"{api_url}/api/v1/projects/{project_id}/runs",
            headers={"X-Internal-Token": token},
            json={
                "scope_id": scope_id,
                "objective": objective,
                "max_iterations": max_iterations,
            },
            timeout=15,
        )
        if resp.ok:
            run = resp.json()
            run_id = run.get("id")
            # Start the run (transition CREATED → RUNNING)
            start_resp = requests.post(
                f"{api_url}/api/v1/runs/{run_id}/start",
                headers={"X-Internal-Token": token},
                json={
                    "reviewer_approval": "batch-training",
                    "engineer_approval": "batch-training",
                    "started_by": "batch-runner",
                    "monitored_rate_limit_rpm": 120,
                    "monitored_max_concurrency": 10,
                },
                timeout=15,
            )
            if not start_resp.ok:
                logger.warning("Failed to start run %s: %s", run_id, start_resp.text[:200])
            return run_id
        logger.error("Failed to create run: %s %s", resp.status_code, resp.text[:200])
    except Exception as e:
        logger.error("Error creating run: %s", e)
    return None


def wait_for_run(
    api_url: str, token: str, run_id: str, timeout_sec: int = 900, poll_sec: int = 15
) -> Optional[Dict[str, Any]]:
    """Wait for a run to reach terminal state."""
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
        except Exception:
            pass
        time.sleep(poll_sec)

    return None


def collect_findings(api_url: str, token: str, run_id: str) -> List[Dict[str, Any]]:
    """Collect all findings from a completed run."""
    headers = {"X-Internal-Token": token}
    findings = []

    try:
        resp = requests.get(f"{api_url}/api/v1/runs/{run_id}/executions", headers=headers, timeout=10)
        if resp.ok:
            for ex in resp.json():
                output = ex.get("output") or {}
                if isinstance(output, dict) and "findings" in output:
                    findings.extend(output["findings"])
                # Extract structured findings from tool outputs (e.g., vuln_scan results)
                if isinstance(output, dict):
                    for key in ("vulnerabilities", "results", "issues"):
                        if key in output and isinstance(output[key], list):
                            for item in output[key]:
                                if isinstance(item, dict) and item.get("type"):
                                    findings.append(item)
    except Exception as e:
        logger.warning("Error collecting findings for %s: %s", run_id, e)

    try:
        resp = requests.get(f"{api_url}/api/v1/runs/{run_id}/findings", headers=headers, timeout=10)
        if resp.ok:
            for f in resp.json():
                # Copy finding_type to type for grader compatibility
                # The Finding model uses finding_type, but grader expects type
                if f.get("finding_type") and not f.get("type"):
                    f["type"] = f["finding_type"]
                findings.append(f)
    except Exception:
        pass

    return findings


def run_single_training(
    api_url: str,
    token: str,
    project_id: str,
    scope_id: str,
    target_name: str,
    target_url: str,
    scenario: Optional[Dict[str, Any]],
    run_index: int,
    timeout_sec: int = 900,
) -> Dict[str, Any]:
    """Execute a single training run end-to-end."""
    objective = f"Security assessment of {target_name} ({target_url})"
    logger.info("[%s #%d] Creating run...", target_name, run_index)

    run_id = create_run(api_url, token, project_id, scope_id, objective)
    if not run_id:
        return {"target": target_name, "index": run_index, "error": "create_failed"}

    logger.info("[%s #%d] Run created: %s", target_name, run_index, run_id)

    run = wait_for_run(api_url, token, run_id, timeout_sec=timeout_sec)
    if not run:
        return {"target": target_name, "index": run_index, "run_id": run_id, "error": "timeout"}

    status = run.get("status", "UNKNOWN")
    logger.info("[%s #%d] Run %s: %s", target_name, run_index, run_id, status)

    findings = collect_findings(api_url, token, run_id)

    result = {
        "target": target_name,
        "index": run_index,
        "run_id": run_id,
        "status": status,
        "findings_count": len(findings),
        "step_count": run.get("step_count", 0),
        "tool_call_count": run.get("tool_call_count", 0),
    }

    # Grade if scenario provided
    if scenario and scenario.get("expected_findings"):
        grade_result = grade(findings, scenario["expected_findings"])
        result["score"] = grade_result.score
        result["matched"] = len(grade_result.matched)
        result["missed"] = len(grade_result.missed)
        result["extra"] = len(grade_result.extra)

    return result


def main():
    parser = argparse.ArgumentParser(description="Batch Training Runner")
    parser.add_argument("--api-url", required=True, help="Control plane API URL")
    parser.add_argument("--token", required=True, help="Internal service token")
    parser.add_argument("--project-id", required=True, help="Project ID for runs")
    parser.add_argument("--scope-id", required=True, help="Scope ID for runs")
    parser.add_argument("--target", action="append", required=True,
                        help="Target in name=url format (e.g. juice-shop=http://juice-shop:3000)")
    parser.add_argument("--runs-per-target", type=int, default=25, help="Runs per target (default 25)")
    parser.add_argument("--max-workers", type=int, default=10, help="Max concurrent runs (default 10)")
    parser.add_argument("--timeout", type=int, default=900, help="Per-run timeout in seconds")
    parser.add_argument("--scenario-dir", type=str, help="Directory with scenario YAML files")
    parser.add_argument("--report", type=str, default="training-results.json", help="Output report path")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-5s [%(threadName)s] %(message)s",
    )

    # Parse targets
    targets = {}
    for t in args.target:
        name, url = t.split("=", 1)
        targets[name] = url

    # Load scenarios
    scenarios = {}
    if args.scenario_dir:
        for p in Path(args.scenario_dir).glob("*.yaml"):
            s = yaml.safe_load(p.read_text())
            scenarios[s.get("name", p.stem)] = s

    total_runs = len(targets) * args.runs_per_target
    logger.info("=" * 60)
    logger.info("BATCH TRAINING: %d runs (%d targets × %d each)", total_runs, len(targets), args.runs_per_target)
    logger.info("Max workers: %d", args.max_workers)
    logger.info("Targets: %s", ", ".join(f"{k}={v}" for k, v in targets.items()))
    logger.info("=" * 60)

    # Build work items
    work_items = []
    for target_name, target_url in targets.items():
        # Find matching scenario
        scenario = None
        for s_name, s in scenarios.items():
            if target_name in s_name:
                scenario = s
                break

        for i in range(args.runs_per_target):
            work_items.append((target_name, target_url, scenario, i + 1))

    # Execute in parallel
    results = []
    start_time = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {}
        for target_name, target_url, scenario, idx in work_items:
            f = executor.submit(
                run_single_training,
                args.api_url, args.token, args.project_id, args.scope_id,
                target_name, target_url, scenario, idx, args.timeout,
            )
            futures[f] = (target_name, idx)

        for f in concurrent.futures.as_completed(futures):
            target_name, idx = futures[f]
            try:
                result = f.result()
                results.append(result)
                score_str = f" score={result['score']:.0%}" if "score" in result else ""
                logger.info(
                    "[%d/%d] %s #%d: %s%s (%d findings)",
                    len(results), total_runs,
                    result.get("target"), result.get("index"),
                    result.get("status", result.get("error", "?")),
                    score_str, result.get("findings_count", 0),
                )
            except Exception as e:
                logger.error("[%s #%d] Exception: %s", target_name, idx, e)
                results.append({"target": target_name, "index": idx, "error": str(e)})

    elapsed = time.time() - start_time

    # Summary
    completed = [r for r in results if r.get("status") in ("COMPLETED", "FAILED")]
    scored = [r for r in results if "score" in r]
    avg_score = sum(r["score"] for r in scored) / len(scored) if scored else 0
    avg_findings = sum(r.get("findings_count", 0) for r in completed) / len(completed) if completed else 0
    errors = [r for r in results if "error" in r]

    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE — {elapsed:.0f}s elapsed")
    print(f"  Total runs: {len(results)}/{total_runs}")
    print(f"  Completed: {len(completed)}")
    print(f"  Errors: {len(errors)}")
    print(f"  Avg findings/run: {avg_findings:.1f}")
    if scored:
        print(f"  Avg score: {avg_score:.1%}")
        passing = sum(1 for r in scored if r["score"] >= 0.4)
        print(f"  Passing (≥40%%): {passing}/{len(scored)}")

    # Per-target breakdown
    for target_name in targets:
        target_results = [r for r in results if r.get("target") == target_name]
        target_scored = [r for r in target_results if "score" in r]
        t_avg = sum(r["score"] for r in target_scored) / len(target_scored) if target_scored else 0
        t_findings = sum(r.get("findings_count", 0) for r in target_results) / len(target_results) if target_results else 0
        print(f"\n  {target_name}:")
        print(f"    Runs: {len(target_results)}, Avg score: {t_avg:.1%}, Avg findings: {t_findings:.1f}")

    print(f"{'=' * 60}\n")

    # Write report
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": elapsed,
        "total_runs": total_runs,
        "completed": len(completed),
        "errors": len(errors),
        "avg_score": avg_score,
        "avg_findings": avg_findings,
        "results": results,
    }
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"Report: {args.report}")

    # Always exit 0 — overnight loop must keep running regardless of score
    sys.exit(0)


if __name__ == "__main__":
    main()
