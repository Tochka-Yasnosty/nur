from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
FASTAPI_ROOT = ROOT / "fastapi"
if str(FASTAPI_ROOT) not in sys.path:
    sys.path.insert(0, str(FASTAPI_ROOT))

os.environ["ML_INFERENCE_BACKEND"] = "mock"
os.environ["ML_ALLOW_MOCK_FALLBACK"] = "true"

main = importlib.import_module("app.main")


def _dicom_study(tmp_path: Path) -> Path:
    series = tmp_path / "series" / "demo-series" / "instances"
    series.mkdir(parents=True)
    (series / "slice-0001.dcm").write_bytes(b"synthetic-placeholder")
    return tmp_path


def test_health_and_capabilities() -> None:
    with TestClient(main.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["modelLoaded"] is True

        capabilities = client.get("/ml/capabilities")
        assert capabilities.status_code == 200
        assert capabilities.json()["supports"]["sync"] is True


def test_sync_mock_inference_is_idempotent(tmp_path: Path) -> None:
    study = _dicom_study(tmp_path)
    payload = {
        "jobId": "demo-success",
        "studyId": "synthetic-study",
        "dicomPrefix": str(study),
        "modules": ["NEURO_STROKE_ALERT"],
    }

    with TestClient(main.app) as client:
        first = client.post("/ml/jobs?input=s3&threshold=0.5", json=payload)
        second = client.post("/ml/jobs?input=s3&threshold=0.5", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json() == second.json()
    assert first.json()["status"] == "SUCCESS"
    assert 0.0 <= first.json()["metrics"]["probability"] <= 1.0


def test_risky_path_returns_controlled_failure(tmp_path: Path) -> None:
    study = _dicom_study(tmp_path)
    payload = {
        "jobId": "demo-failure",
        "studyId": "synthetic-study",
        "dicomPrefix": str(study),
        "modules": ["NEURO_STROKE_ALERT"],
        "simulateFailure": True,
    }

    with TestClient(main.app) as client:
        response = client.post("/ml/jobs?input=s3", json=payload)

    assert response.status_code == 200
    assert response.json()["status"] == "FAILED"
    assert "simulated failure" in response.json()["error"]
