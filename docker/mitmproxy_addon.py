"""mitmproxy addon — captures HTTP traffic to /mitm-data/traffic.jsonl.

Runs as a sidecar in agent pods. All agent HTTP/HTTPS traffic flows through
mitmproxy on localhost:8080 and gets logged here as structured JSONL for
evidence enrichment.
"""
import json
import os
import time

from mitmproxy import http

OUTPUT_PATH = os.getenv("MITM_OUTPUT_PATH", "/mitm-data/traffic.jsonl")
MAX_REQUEST_BODY = 2000
MAX_RESPONSE_BODY = 8000


class TrafficCapture:
    def __init__(self):
        self._file = open(OUTPUT_PATH, "a", buffering=1)  # line-buffered

    def response(self, flow: http.HTTPFlow):
        if flow.response is None:
            return

        req_body = ""
        if flow.request.content:
            try:
                req_body = flow.request.get_text()[:MAX_REQUEST_BODY]
            except ValueError:
                req_body = f"<binary {len(flow.request.content)} bytes>"

        resp_body = ""
        if flow.response.content:
            try:
                resp_body = flow.response.get_text()[:MAX_RESPONSE_BODY]
            except ValueError:
                resp_body = f"<binary {len(flow.response.content)} bytes>"

        duration_ms = 0.0
        if flow.response.timestamp_end and flow.request.timestamp_start:
            duration_ms = (flow.response.timestamp_end - flow.request.timestamp_start) * 1000

        entry = {
            "timestamp": time.time(),
            "method": flow.request.method,
            "url": flow.request.url,
            "request_headers": dict(flow.request.headers),
            "request_body": req_body,
            "status_code": flow.response.status_code,
            "response_headers": dict(flow.response.headers),
            "response_body": resp_body,
            "response_length": len(flow.response.content) if flow.response.content else 0,
            "duration_ms": round(duration_ms, 2),
        }
        self._file.write(json.dumps(entry) + "\n")

    def error(self, flow: http.HTTPFlow):
        """Log connection errors (timeouts, refused, etc.)."""
        entry = {
            "timestamp": time.time(),
            "method": flow.request.method,
            "url": flow.request.url,
            "error": str(flow.error) if flow.error else "unknown",
            "status_code": 0,
            "duration_ms": 0.0,
        }
        self._file.write(json.dumps(entry) + "\n")


addons = [TrafficCapture()]
