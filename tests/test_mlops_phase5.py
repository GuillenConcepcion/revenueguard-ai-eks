"""Pruebas unitarias de Fase 5 (MLOps Registry, SHA-256, PSI Drift y Prometheus)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.main import MODEL_PATH, _compute_sha256, prometheus_metrics  # noqa: E402
from backend.mlops_registry import compute_psi, load_registry, sha256_file  # noqa: E402


def test_registry_has_verified_sha256_champion():
    reg = load_registry()
    assert reg["champion"] == "v1"
    champ = next(v for v in reg["versions"] if v["version"] == reg["champion"])
    actual_sha = sha256_file(MODEL_PATH)
    assert champ["sha256"] == actual_sha
    assert _compute_sha256(MODEL_PATH) == actual_sha


def test_psi_drift_detection():
    rng = np.random.default_rng(42)
    ref = rng.normal(65, 20, size=1000)
    same = rng.normal(65, 20, size=1000)
    shifted = rng.normal(95, 20, size=1000)

    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) >= 0.25


def test_prometheus_metrics_exposition_format():
    text = prometheus_metrics()
    assert "revenueguard_model_ready" in text
    assert "revenueguard_http_requests_total" in text
    assert "revenueguard_predictions_total" in text
    assert "revenueguard_inference_latency_ms_avg" in text
    assert "revenueguard_inference_latency_ms_p95" in text
    assert "revenueguard_data_drift_psi_max" in text
