"""
Browser Operator - Playwright-based Web Application Explorer.

Implements secure browser automation for:
- UI workflow exploration
- Auth boundary testing
- Business logic analysis
- Evidence capture (screenshots, HAR, console logs)

Security Controls:
- Per-task isolated browser contexts
- Navigation allowlist enforcement
- Scope policy validation
- Artifact capture with hashing
"""
import asyncio
import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID, uuid4

from playwright.async_api import async_playwright, Browser, BrowserContext, Page

logger = logging.getLogger(__name__)


class BrowserOperator:
    """
    Playwright-based browser operator for secure web exploration.

    Features:
    - Isolated browser contexts per task
    - Multi-account session support
    - Screenshot, HAR, and console log capture
    - Navigation allowlist enforcement
    - Structured interaction traces
    """

    def __init__(
        self,
        run_id: str,
        task_id: str,
        allowed_domains: List[str],
        artifacts_dir: str = "/tmp/artifacts",
        headless: bool = True,
        proxy_url: Optional[str] = None,
        nav_timeout_ms: int = 30000,
    ):
        self.run_id = run_id
        self.task_id = task_id
        self.allowed_domains = [d.lower() for d in allowed_domains]
        self.artifacts_dir = Path(artifacts_dir)
        self.headless = headless
        self.proxy_url = proxy_url
        self.nav_timeout_ms = nav_timeout_ms

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None

        # Interaction trace
        self._actions: List[Dict[str, Any]] = []
        self._console_logs: List[Dict[str, Any]] = []
        self._network_requests: List[Dict[str, Any]] = []
        self._artifacts: List[Dict[str, Any]] = []

    # =========================================================================
    # LIFECYCLE
    # =========================================================================

    async def start(self) -> None:
        """Start browser and create isolated context."""
        playwright = await async_playwright().start()

        # Launch browser
        launch_options = {
            "headless": self.headless,
        }

        if self.proxy_url:
            launch_options["proxy"] = {"server": self.proxy_url}

        self._browser = await playwright.chromium.launch(**launch_options)

        # Create isolated context
        context_options = {
            "viewport": {"width": 1920, "height": 1080},
            "record_har_path": str(self.artifacts_dir / f"{self.task_id}.har"),
            "ignore_https_errors": True,
        }

        self._context = await self._browser.new_context(**context_options)
        self._page = await self._context.new_page()

        # Set up event listeners
        self._page.on("console", self._on_console)
        self._page.on("request", self._on_request)
        self._page.on("response", self._on_response)

        # Set navigation timeout
        self._page.set_default_navigation_timeout(self.nav_timeout_ms)
        self._page.set_default_timeout(self.nav_timeout_ms)

        logger.info(f"Browser started for task {self.task_id}")

    async def stop(self) -> Dict[str, Any]:
        """Stop browser and collect artifacts."""
        result = {
            "task_id": self.task_id,
            "run_id": self.run_id,
            "actions": self._actions,
            "console_logs": self._console_logs,
            "network_requests_count": len(self._network_requests),
            "artifacts": self._artifacts,
            "completed_at": datetime.utcnow().isoformat(),
        }

        # Close context (saves HAR)
        if self._context:
            await self._context.close()

        # Close browser
        if self._browser:
            await self._browser.close()

        # Register HAR artifact
        har_path = self.artifacts_dir / f"{self.task_id}.har"
        if har_path.exists():
            artifact = await self._register_artifact(
                artifact_type="har",
                file_path=str(har_path),
                description="Network traffic capture",
            )
            self._artifacts.append(artifact)
            result["har_artifact_id"] = artifact["artifact_id"]

        logger.info(f"Browser stopped for task {self.task_id}")

        return result

    # =========================================================================
    # NAVIGATION
    # =========================================================================

    async def navigate(self, url: str) -> Dict[str, Any]:
        """
        Navigate to URL if within allowed domains.

        Returns navigation result with screenshot.
        """
        # Validate URL against allowlist
        if not self._is_url_allowed(url):
            logger.warning(f"Navigation blocked: {url} not in allowed domains")
            return {
                "success": False,
                "error": "Navigation blocked: URL not in allowed domains",
                "url": url,
            }

        action = {
            "action": "navigate",
            "url": url,
            "timestamp": datetime.utcnow().isoformat(),
        }

        try:
            response = await self._page.goto(url, wait_until="networkidle")

            action["success"] = True
            action["status_code"] = response.status if response else None
            action["final_url"] = self._page.url

            # Take screenshot
            screenshot = await self.take_screenshot(f"navigate_{len(self._actions)}")
            action["screenshot_artifact_id"] = screenshot.get("artifact_id")

        except Exception as e:
            action["success"] = False
            action["error"] = str(e)
            logger.error(f"Navigation failed: {e}")

        self._actions.append(action)
        return action

    async def click(self, selector: str, description: str = "") -> Dict[str, Any]:
        """Click an element."""
        action = {
            "action": "click",
            "selector": selector,
            "description": description,
            "timestamp": datetime.utcnow().isoformat(),
        }

        try:
            await self._page.click(selector)
            await self._page.wait_for_load_state("networkidle")

            action["success"] = True
            action["current_url"] = self._page.url

            # Take screenshot after click
            screenshot = await self.take_screenshot(f"click_{len(self._actions)}")
            action["screenshot_artifact_id"] = screenshot.get("artifact_id")

        except Exception as e:
            action["success"] = False
            action["error"] = str(e)
            logger.error(f"Click failed on {selector}: {e}")

        self._actions.append(action)
        return action

    async def fill(
        self,
        selector: str,
        value: str,
        description: str = "",
        is_sensitive: bool = False,
    ) -> Dict[str, Any]:
        """Fill a form field."""
        action = {
            "action": "fill",
            "selector": selector,
            "description": description,
            "value_redacted": is_sensitive,
            "timestamp": datetime.utcnow().isoformat(),
        }

        if not is_sensitive:
            action["value"] = value

        try:
            await self._page.fill(selector, value)
            action["success"] = True

        except Exception as e:
            action["success"] = False
            action["error"] = str(e)
            logger.error(f"Fill failed on {selector}: {e}")

        self._actions.append(action)
        return action

    async def submit_form(self, form_selector: str = "form") -> Dict[str, Any]:
        """Submit a form and wait for navigation."""
        action = {
            "action": "submit_form",
            "selector": form_selector,
            "timestamp": datetime.utcnow().isoformat(),
        }

        try:
            # Try to submit the form
            await self._page.evaluate(f'''
                document.querySelector("{form_selector}").submit()
            ''')
            await self._page.wait_for_load_state("networkidle")

            action["success"] = True
            action["current_url"] = self._page.url

            # Take screenshot
            screenshot = await self.take_screenshot(f"submit_{len(self._actions)}")
            action["screenshot_artifact_id"] = screenshot.get("artifact_id")

        except Exception as e:
            action["success"] = False
            action["error"] = str(e)
            logger.error(f"Form submit failed: {e}")

        self._actions.append(action)
        return action

    async def wait_for_selector(
        self,
        selector: str,
        timeout_ms: int = 10000,
    ) -> Dict[str, Any]:
        """Wait for an element to appear."""
        action = {
            "action": "wait_for_selector",
            "selector": selector,
            "timeout_ms": timeout_ms,
            "timestamp": datetime.utcnow().isoformat(),
        }

        try:
            await self._page.wait_for_selector(selector, timeout=timeout_ms)
            action["success"] = True

        except Exception as e:
            action["success"] = False
            action["error"] = str(e)

        self._actions.append(action)
        return action

    # =========================================================================
    # EVIDENCE CAPTURE
    # =========================================================================

    async def take_screenshot(
        self,
        name: str,
        full_page: bool = False,
    ) -> Dict[str, Any]:
        """Take a screenshot and register as artifact."""
        filename = f"{self.task_id}_{name}.png"
        filepath = self.artifacts_dir / filename

        try:
            await self._page.screenshot(path=str(filepath), full_page=full_page)

            artifact = await self._register_artifact(
                artifact_type="screenshot",
                file_path=str(filepath),
                description=f"Screenshot: {name}",
            )
            self._artifacts.append(artifact)
            return artifact

        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
            return {"error": str(e)}

    async def capture_page_content(self) -> Dict[str, Any]:
        """Capture page HTML content."""
        filename = f"{self.task_id}_content.html"
        filepath = self.artifacts_dir / filename

        try:
            content = await self._page.content()
            filepath.write_text(content)

            artifact = await self._register_artifact(
                artifact_type="html",
                file_path=str(filepath),
                description="Page HTML content",
            )
            self._artifacts.append(artifact)
            return artifact

        except Exception as e:
            logger.error(f"Content capture failed: {e}")
            return {"error": str(e)}

    async def _register_artifact(
        self,
        artifact_type: str,
        file_path: str,
        description: str,
    ) -> Dict[str, Any]:
        """Register an artifact with hash."""
        filepath = Path(file_path)

        # Calculate SHA256 hash
        sha256_hash = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)

        artifact_id = str(uuid4())

        return {
            "artifact_id": artifact_id,
            "run_id": self.run_id,
            "task_id": self.task_id,
            "type": artifact_type,
            "local_path": str(filepath),
            "sha256": sha256_hash.hexdigest(),
            "size_bytes": filepath.stat().st_size,
            "description": description,
            "created_at": datetime.utcnow().isoformat(),
        }

    # =========================================================================
    # PAGE ANALYSIS
    # =========================================================================

    async def get_forms(self) -> List[Dict[str, Any]]:
        """Extract all forms from the page."""
        forms = await self._page.evaluate('''
            () => {
                const forms = document.querySelectorAll('form');
                return Array.from(forms).map((form, index) => ({
                    index: index,
                    action: form.action,
                    method: form.method,
                    id: form.id,
                    name: form.name,
                    inputs: Array.from(form.querySelectorAll('input, select, textarea')).map(input => ({
                        type: input.type,
                        name: input.name,
                        id: input.id,
                        placeholder: input.placeholder,
                        required: input.required,
                    })),
                }));
            }
        ''')
        return forms

    async def get_links(self) -> List[Dict[str, Any]]:
        """Extract all links from the page."""
        links = await self._page.evaluate('''
            () => {
                const links = document.querySelectorAll('a[href]');
                return Array.from(links).map(link => ({
                    href: link.href,
                    text: link.textContent.trim().substring(0, 100),
                    target: link.target,
                }));
            }
        ''')

        # Filter to allowed domains
        allowed_links = [
            link for link in links
            if self._is_url_allowed(link.get("href", ""))
        ]

        return allowed_links

    async def get_page_info(self) -> Dict[str, Any]:
        """Get comprehensive page information."""
        info = await self._page.evaluate('''
            () => ({
                title: document.title,
                url: window.location.href,
                cookies: document.cookie ? document.cookie.split(';').length : 0,
                localStorage: Object.keys(localStorage).length,
                sessionStorage: Object.keys(sessionStorage).length,
                scripts: document.querySelectorAll('script').length,
                iframes: document.querySelectorAll('iframe').length,
            })
        ''')

        info["forms"] = await self.get_forms()
        info["links_count"] = len(await self.get_links())

        return info

    # =========================================================================
    # AUTH CONTEXT SUPPORT
    # =========================================================================

    async def set_cookies(self, cookies: List[Dict[str, Any]]) -> None:
        """Set cookies for authentication context."""
        await self._context.add_cookies(cookies)
        logger.info(f"Set {len(cookies)} cookies for auth context")

    async def set_local_storage(self, items: Dict[str, str]) -> None:
        """Set localStorage items for authentication."""
        for key, value in items.items():
            await self._page.evaluate(f'''
                localStorage.setItem("{key}", "{value}")
            ''')
        logger.info(f"Set {len(items)} localStorage items")

    async def get_session_info(self) -> Dict[str, Any]:
        """Get current session information."""
        cookies = await self._context.cookies()

        session_info = await self._page.evaluate('''
            () => ({
                localStorage: Object.fromEntries(
                    Object.entries(localStorage).map(([k, v]) => [k, v.substring(0, 100)])
                ),
                sessionStorage: Object.fromEntries(
                    Object.entries(sessionStorage).map(([k, v]) => [k, v.substring(0, 100)])
                ),
            })
        ''')

        session_info["cookies"] = [
            {k: c[k] for k in ["name", "domain", "path", "httpOnly", "secure"]}
            for c in cookies
        ]

        return session_info

    # =========================================================================
    # SCOPE ENFORCEMENT
    # =========================================================================

    def _is_url_allowed(self, url: str) -> bool:
        """Check if URL is within allowed domains."""
        if not url:
            return False

        try:
            from urllib.parse import urlparse
            parsed = urlparse(url.lower())
            domain = parsed.hostname

            if not domain:
                return False

            for allowed in self.allowed_domains:
                if allowed.startswith("*."):
                    # Wildcard match
                    suffix = allowed[1:]  # Keep the dot
                    if domain.endswith(suffix) or domain == allowed[2:]:
                        return True
                else:
                    if domain == allowed:
                        return True

            return False

        except Exception:
            return False

    # =========================================================================
    # EVENT HANDLERS
    # =========================================================================

    def _on_console(self, msg) -> None:
        """Handle console messages."""
        self._console_logs.append({
            "type": msg.type,
            "text": msg.text[:1000],  # Limit size
            "timestamp": datetime.utcnow().isoformat(),
        })

    def _on_request(self, request) -> None:
        """Handle network requests."""
        self._network_requests.append({
            "url": request.url,
            "method": request.method,
            "resource_type": request.resource_type,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def _on_response(self, response) -> None:
        """Handle network responses."""
        # Find matching request and update with response
        for req in reversed(self._network_requests):
            if req["url"] == response.url:
                req["status"] = response.status
                break


# =============================================================================
# WORKFLOW EXECUTOR
# =============================================================================

class WorkflowExecutor:
    """
    Executes predefined workflows using BrowserOperator.

    Supports:
    - Login flow testing
    - Form submission testing
    - Multi-step workflow exploration
    """

    def __init__(self, operator: BrowserOperator):
        self.operator = operator

    async def execute_login_flow(
        self,
        login_url: str,
        username_selector: str,
        password_selector: str,
        submit_selector: str,
        username: str,
        password: str,
        success_indicator: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute a standard login flow."""
        result = {
            "workflow": "login",
            "steps": [],
            "success": False,
        }

        # Navigate to login page
        nav = await self.operator.navigate(login_url)
        result["steps"].append(nav)

        if not nav.get("success"):
            return result

        # Fill username
        fill_user = await self.operator.fill(
            username_selector,
            username,
            "Username field",
        )
        result["steps"].append(fill_user)

        # Fill password
        fill_pass = await self.operator.fill(
            password_selector,
            password,
            "Password field",
            is_sensitive=True,
        )
        result["steps"].append(fill_pass)

        # Submit
        submit = await self.operator.click(submit_selector, "Login button")
        result["steps"].append(submit)

        # Check for success indicator
        if success_indicator:
            wait = await self.operator.wait_for_selector(success_indicator, timeout_ms=10000)
            result["steps"].append(wait)
            result["success"] = wait.get("success", False)
        else:
            result["success"] = submit.get("success", False)

        # Capture final state
        result["session_info"] = await self.operator.get_session_info()
        result["page_info"] = await self.operator.get_page_info()

        return result

    async def explore_page(self, url: str, max_links: int = 10) -> Dict[str, Any]:
        """Explore a page and follow links."""
        result = {
            "workflow": "explore",
            "start_url": url,
            "pages_visited": [],
            "forms_found": [],
        }

        # Navigate to start page
        nav = await self.operator.navigate(url)
        if not nav.get("success"):
            return result

        pages_visited = {url}
        result["pages_visited"].append({
            "url": url,
            "page_info": await self.operator.get_page_info(),
        })

        # Get links and explore
        links = await self.operator.get_links()
        links_to_visit = [l["href"] for l in links if l["href"] not in pages_visited][:max_links]

        for link_url in links_to_visit:
            nav = await self.operator.navigate(link_url)
            if nav.get("success"):
                pages_visited.add(link_url)
                page_info = await self.operator.get_page_info()
                result["pages_visited"].append({
                    "url": link_url,
                    "page_info": page_info,
                })

                # Collect forms
                for form in page_info.get("forms", []):
                    form["page_url"] = link_url
                    result["forms_found"].append(form)

        return result


# =============================================================================
# ENTRY POINT
# =============================================================================

async def run_operator_task(
    run_id: str,
    task_id: str,
    task_type: str,
    input_params: Dict[str, Any],
    allowed_domains: List[str],
    artifacts_dir: str = "/tmp/artifacts",
    proxy_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run an operator task.

    Args:
        run_id: Run ID
        task_id: Task ID
        task_type: Type of task (explore, login_test, etc.)
        input_params: Task parameters
        allowed_domains: Allowed domains for navigation
        artifacts_dir: Directory for artifacts
        proxy_url: Optional proxy URL

    Returns:
        Task result with artifacts
    """
    operator = BrowserOperator(
        run_id=run_id,
        task_id=task_id,
        allowed_domains=allowed_domains,
        artifacts_dir=artifacts_dir,
        proxy_url=proxy_url,
    )

    try:
        await operator.start()

        executor = WorkflowExecutor(operator)

        if task_type == "explore":
            result = await executor.explore_page(
                url=input_params["start_url"],
                max_links=input_params.get("max_links", 10),
            )
        elif task_type == "login_test":
            result = await executor.execute_login_flow(
                login_url=input_params["login_url"],
                username_selector=input_params["username_selector"],
                password_selector=input_params["password_selector"],
                submit_selector=input_params["submit_selector"],
                username=input_params["username"],
                password=input_params["password"],
                success_indicator=input_params.get("success_indicator"),
            )
        else:
            # Default: just navigate
            result = await operator.navigate(input_params.get("url", input_params.get("start_url")))

        return result

    finally:
        operator_result = await operator.stop()
        if isinstance(result, dict):
            result["operator_result"] = operator_result
        return result


def main():
    """Main entry point."""
    import sys

    run_id = os.getenv("RUN_ID", "test-run")
    task_id = os.getenv("TASK_ID", "test-task")
    task_type = os.getenv("TASK_TYPE", "explore")
    allowed_domains = os.getenv("ALLOWED_DOMAINS", "").split(",")
    proxy_url = os.getenv("HTTP_PROXY") or os.getenv("BROWSER_PROXY_URL")

    input_params = json.loads(os.getenv("TASK_INPUT", "{}"))

    result = asyncio.run(run_operator_task(
        run_id=run_id,
        task_id=task_id,
        task_type=task_type,
        input_params=input_params,
        allowed_domains=allowed_domains,
        proxy_url=proxy_url,
    ))

    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
