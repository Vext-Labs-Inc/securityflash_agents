"""Unit test for cdp_snapshot._parse_snapshot.

Synthesizes the shape of a Chrome DOMSnapshot.captureSnapshot response and
verifies the parser builds the expected indexed selector_map.

Run: python3 securityflash_agents/apps/unified_agent/test_cdp_snapshot.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the sibling module importable when run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cdp_snapshot as snap  # noqa: E402


def _strs(*args: str) -> tuple[list[str], dict[str, int]]:
    table = list(args)
    return table, {s: i for i, s in enumerate(table)}


def _build_fixture() -> dict:
    """Three-element page: a login form with an email input, a password input,
    and a submit button. Plus a non-interactive heading."""
    table, idx = _strs(
        "html", "body", "h1", "Welcome",
        "form", "input", "button",
        "id", "email-field", "type", "email",
        "name", "email", "placeholder", "you@example.com",
        "id", "password-field", "type", "password", "name", "password",
        "type", "submit", "Sign in",
        "Welcome to Vext",
    )
    # Nodes: [html, body, h1, form, input(email), input(password), button]
    node_names = [idx["html"], idx["body"], idx["h1"], idx["form"],
                  idx["input"], idx["input"], idx["button"]]

    attributes = [
        [], [], [],          # html, body, h1
        [],                  # form
        [idx["id"], idx["email-field"], idx["type"], idx["email"],
         idx["name"], idx["email"], idx["placeholder"], idx["you@example.com"]],
        [idx["id"], idx["password-field"], idx["type"], idx["password"],
         idx["name"], idx["password"]],
        [idx["type"], idx["submit"]],
    ]

    return {
        "strings": table,
        "documents": [{
            "nodes": {
                "backendNodeId": [101, 102, 103, 104, 105, 106, 107],
                "nodeName": node_names,
                "attributes": attributes,
                "isClickable": {"index": [6]},               # only the button
                "inputType": {"index": [4, 5],
                               "value": [idx["email"], idx["password"]]},
            },
            "layout": {
                "nodeIndex": [2, 4, 5, 6],                   # h1, email, pwd, btn
                "bounds": [
                    [10, 10, 200, 30],
                    [10, 60, 240, 30],
                    [10, 100, 240, 30],
                    [10, 140, 80, 30],
                ],
                "text": [idx["Welcome to Vext"], -1, -1, idx["Sign in"]],
            },
        }],
    }


def main() -> int:
    raw = _build_fixture()
    s = snap._parse_snapshot(raw, url="http://localhost/login", title="Login")

    # Expectations:
    #  - h1 with text "Welcome to Vext" present (text-only counts because >=4 chars)
    #  - email + password inputs marked typeable
    #  - button marked clickable
    #  - selector_map keyed by 0..N-1 monotonically
    by_tag: dict[str, snap.NodeRef] = {}
    for n in s.nodes:
        by_tag.setdefault(n.tag, n)

    fails: list[str] = []
    if "h1" not in by_tag:
        fails.append("missing <h1>")
    elif by_tag["h1"].text != "Welcome to Vext":
        fails.append(f"h1 text wrong: {by_tag['h1'].text!r}")

    inputs = [n for n in s.nodes if n.tag == "input"]
    if len(inputs) != 2:
        fails.append(f"expected 2 inputs, got {len(inputs)}")
    else:
        email = next((n for n in inputs if n.attrs.get("type") == "email"), None)
        pwd = next((n for n in inputs if n.attrs.get("type") == "password"), None)
        if not email or not email.is_typeable:
            fails.append("email input not flagged typeable")
        if not pwd or not pwd.is_typeable:
            fails.append("password input not flagged typeable")
        if email and email.attrs.get("placeholder") != "you@example.com":
            fails.append(f"email placeholder wrong: {email.attrs}")

    btn = by_tag.get("button")
    if not btn:
        fails.append("missing <button>")
    elif not btn.is_clickable:
        fails.append("button not flagged clickable")
    elif btn.text != "Sign in":
        fails.append(f"button text wrong: {btn.text!r}")

    # selector_map keys must be a contiguous 0..len-1
    expected_keys = list(range(len(s.nodes)))
    actual_keys = sorted(s.selector_map.keys())
    if actual_keys != expected_keys:
        fails.append(f"selector_map keys not contiguous: {actual_keys}")

    # Serialized form should contain bracketed indices
    out = s.serialize_for_llm()
    if "[0]" not in out:
        fails.append("[0] not in serialize_for_llm output")
    if "click" not in out:
        fails.append("'click' marker missing from serialized button")
    if "editable" not in out:
        fails.append("'editable' marker missing from serialized inputs")

    if fails:
        print("FAIL")
        for f in fails:
            print(" -", f)
        print("\n--- serialized output ---")
        print(out)
        return 1

    print("OK -- nodes:", len(s.nodes))
    for n in s.nodes:
        print(f"  [{n.index}] {n.tag} click={n.is_clickable} type={n.is_typeable}"
              f" attrs={list(n.attrs.keys())} text={n.text!r}")
    print("\n--- serialized for LLM ---")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
