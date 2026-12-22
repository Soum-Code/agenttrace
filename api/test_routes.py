"""
Route-surface test (pytest, no running server needed):  python -m pytest api/test_routes.py

Guards the public API: no endpoint may list stored runs (they contain visitors'
task text), and /health must report whether the detection models really loaded.
"""
from fastapi.testclient import TestClient

from api.main import app

# No `with` block -> the lifespan (model loading) is skipped, so this stays fast.
client = TestClient(app)


def test_no_endpoint_lists_stored_runs():
    assert "/trajectories" not in app.openapi()["paths"]
    assert client.get("/trajectories").status_code == 404


def test_health_reports_models_loaded_as_bool():
    body = client.get("/health").json()
    assert body["models_loaded"] is False  # pipeline not started in this test
