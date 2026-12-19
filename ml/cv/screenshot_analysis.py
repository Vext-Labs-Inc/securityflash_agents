"""
VEXT Brain - Screenshot Analysis (#69)

Analyzes browser screenshots for security-relevant elements:
login forms, error pages, admin panels, API documentation.
Uses lightweight CNN features without heavy CV dependencies.

Integrates with: state_encoder.py — visual features.

Usage:
    sa = ScreenshotAnalysis(input_height=64, input_width=64)
    features = sa.analyze(pixel_data)
    page_type = sa.classify(pixel_data)
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

PAGE_TYPES = [
    "login_form", "error_page", "admin_panel", "api_docs",
    "search_page", "dashboard", "settings", "file_listing",
    "default_page", "captcha", "waf_block", "other",
]

REGION_LABELS = [
    "form", "button", "navigation", "content", "input_field",
    "header", "footer", "sidebar", "modal", "table",
]


@dataclass
class Region:
    """A detected region in a screenshot."""
    bbox: Tuple[int, int, int, int]  # (x, y, width, height)
    label: str
    area: int
    contains_input: bool = False
    confidence: float = 0.0


@dataclass
class SegmentationResult:
    """Result of page segmentation."""
    regions: List[Region]
    page_width: int
    page_height: int

    @property
    def form_regions(self) -> List[Region]:
        return [r for r in self.regions if r.label == "form"]

    @property
    def input_regions(self) -> List[Region]:
        return [r for r in self.regions if r.contains_input]

    def summary(self) -> str:
        label_counts = {}
        for r in self.regions:
            label_counts[r.label] = label_counts.get(r.label, 0) + 1
        parts = [f"{label}={count}" for label, count in sorted(label_counts.items())]
        return f"regions={len(self.regions)} ({', '.join(parts)})"


class ScreenshotAnalysis:
    """
    Lightweight screenshot analysis using numpy convolutions.

    Extracts visual features from downscaled screenshots
    for page classification and security element detection.
    """

    def __init__(
        self,
        input_height: int = 64,
        input_width: int = 64,
        n_channels: int = 3,
        n_filters: int = 16,
        output_dim: int = 48,
    ):
        self.input_height = input_height
        self.input_width = input_width
        self.n_channels = n_channels
        self.n_filters = n_filters
        self.output_dim = output_dim

        # Conv layer 1: 5x5 filters
        s = np.sqrt(2.0 / (5 * 5 * n_channels))
        self.conv1 = np.random.randn(n_filters, n_channels, 5, 5).astype(np.float32) * s
        self.bias1 = np.zeros(n_filters, dtype=np.float32)

        # Conv layer 2: 3x3 filters
        s2 = np.sqrt(2.0 / (3 * 3 * n_filters))
        self.conv2 = np.random.randn(n_filters, n_filters, 3, 3).astype(np.float32) * s2
        self.bias2 = np.zeros(n_filters, dtype=np.float32)

        # Global average pooling → FC
        s_fc = np.sqrt(2.0 / n_filters)
        self.W_fc = np.random.randn(output_dim, n_filters).astype(np.float32) * s_fc
        self.b_fc = np.zeros(output_dim, dtype=np.float32)

        # Classifier head
        self.W_cls = np.random.randn(len(PAGE_TYPES), output_dim).astype(np.float32) * np.sqrt(2.0 / output_dim)
        self.b_cls = np.zeros(len(PAGE_TYPES), dtype=np.float32)

        self._n_analyzed = 0

    def _conv2d(self, x: np.ndarray, filters: np.ndarray, bias: np.ndarray, stride: int = 2) -> np.ndarray:
        """Simple 2D convolution (valid padding, strided)."""
        n_filters, n_channels, fh, fw = filters.shape
        h, w = x.shape[1], x.shape[2]
        out_h = (h - fh) // stride + 1
        out_w = (w - fw) // stride + 1

        output = np.zeros((n_filters, out_h, out_w), dtype=np.float32)
        for f in range(n_filters):
            for i in range(out_h):
                for j in range(out_w):
                    si, sj = i * stride, j * stride
                    patch = x[:, si:si + fh, sj:sj + fw]
                    output[f, i, j] = np.sum(patch * filters[f]) + bias[f]

        return np.maximum(0, output)  # ReLU

    def _global_avg_pool(self, x: np.ndarray) -> np.ndarray:
        """Global average pooling over spatial dims."""
        return x.mean(axis=(1, 2))

    def _preprocess(self, pixel_data: np.ndarray) -> np.ndarray:
        """Preprocess pixel data to (C, H, W) float32."""
        if pixel_data.ndim == 1:
            # Flat array — reshape to (C, H, W)
            total = self.n_channels * self.input_height * self.input_width
            if len(pixel_data) < total:
                pixel_data = np.pad(pixel_data, (0, total - len(pixel_data)))
            return pixel_data[:total].reshape(self.n_channels, self.input_height, self.input_width).astype(np.float32) / 255.0

        if pixel_data.ndim == 3 and pixel_data.shape[2] == self.n_channels:
            # (H, W, C) → (C, H, W)
            return np.transpose(pixel_data, (2, 0, 1)).astype(np.float32) / 255.0

        if pixel_data.ndim == 3 and pixel_data.shape[0] == self.n_channels:
            return pixel_data.astype(np.float32) / 255.0

        # Fallback
        return np.zeros((self.n_channels, self.input_height, self.input_width), dtype=np.float32)

    def analyze(self, pixel_data: np.ndarray) -> np.ndarray:
        """
        Extract features from screenshot.

        Args:
            pixel_data: Raw pixel data (flexible format).

        Returns:
            (output_dim,) feature vector.
        """
        self._n_analyzed += 1

        x = self._preprocess(pixel_data)

        # Conv layers
        h1 = self._conv2d(x, self.conv1, self.bias1, stride=2)
        h2 = self._conv2d(h1, self.conv2, self.bias2, stride=2)

        # Global average pool
        pooled = self._global_avg_pool(h2)

        # FC
        return np.tanh(self.W_fc @ pooled + self.b_fc)

    def classify(self, pixel_data: np.ndarray) -> Tuple[str, float]:
        """Classify page type from screenshot."""
        features = self.analyze(pixel_data)
        logits = self.W_cls @ features + self.b_cls
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        best = int(np.argmax(probs))
        return PAGE_TYPES[best], float(probs[best])

    def classify_batch(self, screenshots: List[np.ndarray]) -> List[Tuple[str, float]]:
        """Classify multiple screenshots."""
        return [self.classify(s) for s in screenshots]

    def detect_elements(self, pixel_data: np.ndarray) -> Dict[str, float]:
        """Detect security-relevant UI elements."""
        features = self.analyze(pixel_data)
        # Simple thresholding on feature dimensions
        return {
            "has_form": float(features[0] > 0.3),
            "has_error": float(features[1] > 0.3),
            "has_input": float(features[2] > 0.3),
            "complexity": float(np.std(features)),
        }

    def segment_page(self, pixel_data: np.ndarray) -> SegmentationResult:
        """
        Segment a screenshot into labeled regions.

        Uses edge detection + connected components to identify
        distinct UI regions, then classifies each by spatial heuristics.

        Args:
            pixel_data: Raw pixel data (flexible format).

        Returns:
            SegmentationResult with detected regions.
        """
        x = self._preprocess(pixel_data)  # (C, H, W)
        h, w = x.shape[1], x.shape[2]

        # Convert to grayscale
        gray = x.mean(axis=0)  # (H, W)

        # Simple edge detection via Sobel-like gradient
        edges = self._detect_edges(gray)

        # Threshold to binary
        threshold = np.percentile(edges, 85)
        binary = (edges > threshold).astype(np.uint8)

        # Connected component labeling
        labels, n_components = self._connected_components(1 - binary)

        regions = []
        for comp_id in range(1, n_components + 1):
            mask = (labels == comp_id)
            if mask.sum() < 16:  # Skip tiny regions
                continue

            ys, xs = np.where(mask)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            rw, rh = x_max - x_min + 1, y_max - y_min + 1
            area = int(mask.sum())

            # Classify region by spatial heuristics
            label, contains_input, confidence = self._classify_region(
                x_min, y_min, rw, rh, area, h, w, gray[y_min:y_max + 1, x_min:x_max + 1],
            )

            regions.append(Region(
                bbox=(x_min, y_min, rw, rh),
                label=label,
                area=area,
                contains_input=contains_input,
                confidence=confidence,
            ))

        # Sort by area (largest first)
        regions.sort(key=lambda r: r.area, reverse=True)

        return SegmentationResult(regions=regions, page_width=w, page_height=h)

    def _detect_edges(self, gray: np.ndarray) -> np.ndarray:
        """Sobel-like edge detection."""
        # Horizontal gradient
        gx = np.zeros_like(gray)
        gx[:, 1:-1] = np.abs(gray[:, 2:] - gray[:, :-2]) / 2.0

        # Vertical gradient
        gy = np.zeros_like(gray)
        gy[1:-1, :] = np.abs(gray[2:, :] - gray[:-2, :]) / 2.0

        return np.sqrt(gx ** 2 + gy ** 2)

    def _connected_components(self, binary: np.ndarray) -> Tuple[np.ndarray, int]:
        """Simple 4-connected component labeling."""
        h, w = binary.shape
        labels = np.zeros((h, w), dtype=np.int32)
        current_label = 0

        for i in range(h):
            for j in range(w):
                if binary[i, j] == 1 and labels[i, j] == 0:
                    current_label += 1
                    # BFS flood fill
                    stack = [(i, j)]
                    while stack:
                        ci, cj = stack.pop()
                        if ci < 0 or ci >= h or cj < 0 or cj >= w:
                            continue
                        if binary[ci, cj] == 0 or labels[ci, cj] != 0:
                            continue
                        labels[ci, cj] = current_label
                        stack.extend([(ci - 1, cj), (ci + 1, cj), (ci, cj - 1), (ci, cj + 1)])

        return labels, current_label

    def _classify_region(
        self,
        x: int, y: int, rw: int, rh: int,
        area: int, page_h: int, page_w: int,
        patch: np.ndarray,
    ) -> Tuple[str, bool, float]:
        """Classify a region by spatial position and content heuristics."""
        # Relative position
        cx = (x + rw / 2) / page_w
        cy = (y + rh / 2) / page_h
        aspect = rw / max(rh, 1)
        fill_ratio = area / max(rw * rh, 1)

        # Variance of patch (uniform = likely input field or button)
        variance = float(np.var(patch))

        contains_input = False

        # Header: top 15%, wide
        if cy < 0.15 and aspect > 3:
            return "header", False, 0.7

        # Footer: bottom 15%, wide
        if cy > 0.85 and aspect > 3:
            return "footer", False, 0.6

        # Sidebar: left or right edge, tall
        if (cx < 0.2 or cx > 0.8) and aspect < 0.5:
            return "sidebar", False, 0.6

        # Navigation: top area, moderate width
        if cy < 0.25 and aspect > 2:
            return "navigation", False, 0.65

        # Input field: small, wide, low variance
        if rh < page_h * 0.08 and aspect > 2 and variance < 0.02:
            contains_input = True
            return "input_field", True, 0.7

        # Button: small, roughly square, low variance
        if area < (page_h * page_w * 0.02) and 0.3 < aspect < 3.0 and variance < 0.03:
            return "button", False, 0.55

        # Form: medium area, contains low-variance sub-regions
        if 0.05 < area / (page_h * page_w) < 0.4 and 0.3 < aspect < 3.0:
            contains_input = variance < 0.05
            return "form", contains_input, 0.5

        # Table: rectangular, moderate fill
        if fill_ratio > 0.7 and aspect > 1.5:
            return "table", False, 0.45

        # Default: content
        return "content", False, 0.4

    def get_stats(self) -> Dict[str, float]:
        return {"n_analyzed": self._n_analyzed}

    def save(self, path: str):
        np.savez(path, conv1=self.conv1, bias1=self.bias1,
                 conv2=self.conv2, bias2=self.bias2,
                 W_fc=self.W_fc, b_fc=self.b_fc,
                 W_cls=self.W_cls, b_cls=self.b_cls)

    def load(self, path: str):
        d = np.load(path)
        self.conv1, self.bias1 = d["conv1"], d["bias1"]
        self.conv2, self.bias2 = d["conv2"], d["bias2"]
        self.W_fc, self.b_fc = d["W_fc"], d["b_fc"]
        self.W_cls, self.b_cls = d["W_cls"], d["b_cls"]
