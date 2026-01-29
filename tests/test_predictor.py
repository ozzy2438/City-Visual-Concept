"""Unit tests for inference predictor helpers."""

import numpy as np
import pytest

from src.inference.predictor import (
    ActionClass,
    SeverityLevel,
    _calculate_confidence,
    _classify_severity,
    _find_anomaly_regions,
    _normalize_score,
    ACTION_MAPPING,
)


class TestNormalizeScore:
    def test_midpoint(self):
        assert _normalize_score(0.5) == 50.0

    def test_low(self):
        assert _normalize_score(0.0) < 1.0

    def test_high(self):
        assert _normalize_score(1.0) > 99.0

    def test_range(self):
        score = _normalize_score(0.7)
        assert 0 <= score <= 100


class TestClassifySeverity:
    def test_critical(self):
        assert _classify_severity(85) == SeverityLevel.CRITICAL

    def test_high(self):
        assert _classify_severity(65) == SeverityLevel.HIGH

    def test_medium(self):
        assert _classify_severity(45) == SeverityLevel.MEDIUM

    def test_low(self):
        assert _classify_severity(25) == SeverityLevel.LOW

    def test_normal(self):
        assert _classify_severity(10) == SeverityLevel.NORMAL


class TestActionMapping:
    def test_critical_maps_to_urgent(self):
        assert ACTION_MAPPING[SeverityLevel.CRITICAL] == ActionClass.URGENT_SAFETY

    def test_normal_maps_to_no_action(self):
        assert ACTION_MAPPING[SeverityLevel.NORMAL] == ActionClass.NO_ACTION


class TestFindAnomalyRegions:
    def test_no_anomaly(self):
        amap = np.zeros((100, 100), dtype=np.float32)
        regions = _find_anomaly_regions(amap, (200, 200))
        assert regions == []

    def test_with_anomaly(self):
        amap = np.zeros((100, 100), dtype=np.float32)
        amap[40:60, 40:60] = 1.0  # bright square
        regions = _find_anomaly_regions(amap, (200, 200), threshold_percentile=80)
        assert len(regions) >= 1
        assert all("x" in r and "y" in r for r in regions)


class TestCalculateConfidence:
    def test_returns_float(self):
        amap = np.random.rand(50, 50).astype(np.float32)
        c = _calculate_confidence(amap, 0.8)
        assert isinstance(c, float)
        assert 0 <= c <= 100
