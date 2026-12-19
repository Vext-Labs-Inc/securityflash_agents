"""CDP-based DOM snapshot with O(1) interactive-element lookup.

Ports the browser-use enhanced-snapshot pattern onto our Playwright stack:
1. Open a CDP session against the active page.
2. Call DOMSnapshot.captureSnapshot once (single round-trip; no per-node JS evals).
3. Convert "rare boolean" lists (isClickable, etc.) into sets for O(1) lookups.
4. Build an indexed selector_map: {int_index: NodeRef} where NodeRef carries
   tag, attrs, text, bounds, and interactivity flags.
5. Serialize a token-efficient HTML-like representation for the LLM.

The point: an XSS / AUTH / BROWSE_OPERATOR agent can read a single string
listing every interactive element by index, then click_index(7) or
type_index(3, "user@x.com") instead of inventing CSS selectors that may not
match. Eliminates a whole class of selector-hallucination retries.

Performance: on a 20k-element page, the set-conversion trick (vs. the naive
`idx in list_of_ints`) is the difference between ~6s and ~2ms per snapshot.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

# Tags that accept text input (typed via type_index).
TYPEABLE_INPUT_TYPES = frozenset({
    "text", "email", "password", "search", "tel", "url",
    "number", "date", "datetime-local", "month", "week", "time",
})

# Attributes worth surfacing to the LLM. Order matters: leftmost ones land
# first in the serialized representation.
LLM_ATTR_ALLOWLIST = (
    "id", "name", "type", "role", "value", "placeholder",
    "aria-label", "aria-labelledby", "aria-describedby",
    "title", "alt", "href", "src", "for", "data-testid",
)

# Soft cap on the per-element text snippet shown to the LLM.
TEXT_SNIPPET_MAX = 80


@dataclass
class NodeRef:
    """A single interactive-or-text element addressable by integer index."""
    index: int
    tag: str                              # lower-case, e.g. "button"
    attrs: dict[str, str] = field(default_factory=dict)
    text: str = ""                        # trimmed innerText, capped
    bounds: tuple[float, float, float, float] | None = None  # (x, y, w, h) CSS px
    is_clickable: bool = False
    is_typeable: bool = False             # input/textarea/contenteditable
    backend_node_id: int = 0              # CDP backendNodeId — stable across repaint
    node_index: int = 0                   # offset into nodes table (debug only)


@dataclass
class IndexedSnapshot:
    """All interactive elements on the page, indexed for O(1) lookup."""
    url: str
    title: str
    nodes: list[NodeRef] = field(default_factory=list)
    selector_map: dict[int, NodeRef] = field(default_factory=dict)

    def serialize_for_llm(self, max_chars: int = 8000) -> str:
        """HTML-like dump the LLM can read. Each interactive node prefixed with
        [index]. The LLM responds with that index instead of a CSS selector."""
        out: list[str] = [f"# Page: {self.title or self.url}", ""]
        char_budget = max_chars
        for n in self.nodes:
            line = self._fmt_node(n)
            if char_budget - len(line) - 1 < 0:
                out.append("# … truncated for LLM context")
                break
            out.append(line)
            char_budget -= len(line) + 1
        return "\n".join(out)

    @staticmethod
    def _fmt_node(n: NodeRef) -> str:
        attrs = " ".join(f'{k}="{_clip(v, 40)}"'
                          for k, v in n.attrs.items() if v)
        text = _clip(n.text, TEXT_SNIPPET_MAX) if n.text else ""
        # Marker words deliberately don't collide with HTML attribute names:
        # "click" — element responds to clicks; "editable" — element accepts typed input.
        flag = ""
        if n.is_clickable:
            flag = " click"
        elif n.is_typeable:
            flag = " editable"
        return f"[{n.index}] <{n.tag}{flag}{(' ' + attrs) if attrs else ''}>{text}</{n.tag}>"


def _clip(s: str, n: int) -> str:
    s = s.replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


async def capture_snapshot(page: Any) -> IndexedSnapshot:
    """Single CDP round-trip → IndexedSnapshot. Fast on huge DOMs."""
    cdp = await page.context.new_cdp_session(page)
    try:
        raw = await cdp.send("DOMSnapshot.captureSnapshot", {
            "computedStyles": ["display", "visibility", "pointer-events", "opacity"],
            "includePaintOrder": True,
            "includeDOMRects": True,
        })
    finally:
        try:
            await cdp.detach()
        except Exception:
            pass

    title = await page.title() if hasattr(page, "title") else ""
    url = page.url if hasattr(page, "url") else ""
    return _parse_snapshot(raw, url=url, title=title)


def _parse_snapshot(raw: dict[str, Any], *, url: str, title: str) -> IndexedSnapshot:
    """Pure parser — no I/O. Easy to unit-test against a captured fixture."""
    strings: list[str] = raw.get("strings") or []
    documents: list[dict[str, Any]] = raw.get("documents") or []
    if not documents:
        return IndexedSnapshot(url=url, title=title)

    doc = documents[0]
    nodes_t = doc.get("nodes") or {}
    layout_t = doc.get("layout") or {}

    # ── O(n²) → O(1) trick: rare-boolean lists become sets ──
    is_clickable_set = _index_set(nodes_t.get("isClickable"))

    backend_node_ids = nodes_t.get("backendNodeId") or []
    node_names = nodes_t.get("nodeName") or []
    attributes = nodes_t.get("attributes") or []
    node_values = nodes_t.get("nodeValue") or []
    text_value = nodes_t.get("textValue") or {}
    input_value = nodes_t.get("inputValue") or {}
    input_type = nodes_t.get("inputType") or {}

    # Build aux maps for textValue / inputValue / inputType (sparse arrays).
    text_value_map = _sparse_map(text_value)
    input_value_map = _sparse_map(input_value)
    input_type_map = _sparse_map(input_type)

    layout_node_index = layout_t.get("nodeIndex") or []
    layout_bounds = layout_t.get("bounds") or []
    layout_text = layout_t.get("text") or []

    # node_idx → list of layout entries hitting that node (usually 1).
    node_to_layout: dict[int, int] = {}
    for li, ni in enumerate(layout_node_index):
        if ni not in node_to_layout:
            node_to_layout[ni] = li

    snapshot = IndexedSnapshot(url=url, title=title)
    counter = 0

    for ni in range(len(node_names)):
        name_idx = node_names[ni]
        if name_idx < 0 or name_idx >= len(strings):
            continue
        tag = strings[name_idx].lower()
        if not tag or tag.startswith("#"):  # #text / #document / #comment
            continue

        is_clickable = ni in is_clickable_set
        is_typeable = (tag in ("input", "textarea", "select")
                       or _has_attr_truthy(attributes[ni], strings, "contenteditable"))
        if tag == "input":
            t = input_type_map.get(ni)
            if t is not None and t < len(strings):
                if strings[t].lower() not in TYPEABLE_INPUT_TYPES:
                    is_typeable = False  # button/checkbox/radio/file/etc.

        # Skip non-interactive nodes that don't carry visible text either —
        # they'd just bloat the LLM dump.
        layout_idx = node_to_layout.get(ni)
        text = ""
        if layout_idx is not None and layout_idx < len(layout_text):
            t_idx = layout_text[layout_idx]
            if 0 <= t_idx < len(strings):
                text = strings[t_idx]
        if not is_clickable and not is_typeable and len(text.strip()) < 4:
            continue

        # Fall back to inputValue / textValue when layout text is empty
        # (common for <input> elements that have no rendered text).
        if not text:
            iv = input_value_map.get(ni)
            tv = text_value_map.get(ni)
            for v in (iv, tv):
                if v is not None and 0 <= v < len(strings):
                    text = strings[v]
                    break

        attrs = _decode_attrs(attributes[ni], strings)

        bounds = None
        if layout_idx is not None and layout_idx < len(layout_bounds):
            b = layout_bounds[layout_idx]
            if isinstance(b, (list, tuple)) and len(b) >= 4:
                bounds = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

        # Off-screen / zero-area elements aren't meaningful for the LLM.
        if bounds and (bounds[2] < 1 or bounds[3] < 1):
            if not text.strip():
                continue

        node_ref = NodeRef(
            index=counter,
            tag=tag,
            attrs=attrs,
            text=text.strip(),
            bounds=bounds,
            is_clickable=is_clickable,
            is_typeable=is_typeable,
            backend_node_id=int(backend_node_ids[ni]) if ni < len(backend_node_ids) else 0,
            node_index=ni,
        )
        snapshot.nodes.append(node_ref)
        snapshot.selector_map[counter] = node_ref
        counter += 1

    return snapshot


def _index_set(rare_bool: Any) -> set[int]:
    """CDP rare-boolean: {"index": [int, int, ...]}.  Set for O(1) lookup."""
    if not isinstance(rare_bool, dict):
        return set()
    idx = rare_bool.get("index") or []
    return set(idx) if idx else set()


def _sparse_map(rare: Any) -> dict[int, int]:
    """CDP sparse arrays: {"index": [n1,n2], "value": [v1,v2]} → {ni: vi}."""
    if not isinstance(rare, dict):
        return {}
    idxs = rare.get("index") or []
    vals = rare.get("value") or []
    return {i: v for i, v in zip(idxs, vals)}


def _decode_attrs(attr_row: Any, strings: list[str]) -> dict[str, str]:
    """Each node's attribute row is a flat [k_idx, v_idx, k_idx, v_idx, ...]."""
    out: dict[str, str] = {}
    if not isinstance(attr_row, (list, tuple)):
        return out
    for k, v in zip(attr_row[0::2], attr_row[1::2]):
        if 0 <= k < len(strings) and 0 <= v < len(strings):
            key = strings[k]
            if key in LLM_ATTR_ALLOWLIST:
                out[key] = strings[v]
    return out


def _has_attr_truthy(attr_row: Any, strings: list[str], name: str) -> bool:
    if not isinstance(attr_row, (list, tuple)):
        return False
    for k, v in zip(attr_row[0::2], attr_row[1::2]):
        if 0 <= k < len(strings) and strings[k] == name:
            return True
    return False


# ── Action helpers — drive the page using integer indices ────────────────

async def click_index(page: Any, snapshot: IndexedSnapshot, idx: int) -> bool:
    """Click the element at `idx` via its bounding-box centre.
    Falls back to backendNodeId resolution if bounds aren't available."""
    node = snapshot.selector_map.get(idx)
    if node is None:
        return False
    if node.bounds is not None:
        x = node.bounds[0] + node.bounds[2] / 2
        y = node.bounds[1] + node.bounds[3] / 2
        await page.mouse.click(x, y)
        return True
    return await _click_via_backend(page, node.backend_node_id)


async def type_index(page: Any, snapshot: IndexedSnapshot, idx: int, text: str,
                      *, clear_first: bool = True) -> bool:
    node = snapshot.selector_map.get(idx)
    if node is None or not node.is_typeable:
        return False
    if node.bounds is not None:
        x = node.bounds[0] + node.bounds[2] / 2
        y = node.bounds[1] + node.bounds[3] / 2
        await page.mouse.click(x, y)
    if clear_first:
        await page.keyboard.press("Control+A")
        await page.keyboard.press("Delete")
    await page.keyboard.type(text)
    return True


async def _click_via_backend(page: Any, backend_node_id: int) -> bool:
    """Last-resort click via CDP DOM.resolveNode + Runtime.callFunctionOn.
    Used when DOMSnapshot omitted bounds (off-layout elements, shadow DOM)."""
    if not backend_node_id:
        return False
    cdp = await page.context.new_cdp_session(page)
    try:
        node = await cdp.send("DOM.resolveNode", {"backendNodeId": backend_node_id})
        obj_id = (node.get("object") or {}).get("objectId")
        if not obj_id:
            return False
        await cdp.send("Runtime.callFunctionOn", {
            "objectId": obj_id,
            "functionDeclaration": "function(){this.click();}",
            "returnByValue": True,
        })
        return True
    except Exception:
        return False
    finally:
        try:
            await cdp.detach()
        except Exception:
            pass


# ── Convenience: single-call snapshot + serialize ────────────────────────

async def snapshot_for_llm(page: Any, max_chars: int = 8000) -> tuple[IndexedSnapshot, str]:
    """Take a snapshot and return both the structured snapshot and the
    LLM-facing serialized string. The agent loop typically wants both —
    the string goes into the prompt, the snapshot stays around so action
    handlers can resolve indices back to elements."""
    snap = await capture_snapshot(page)
    return snap, snap.serialize_for_llm(max_chars=max_chars)
