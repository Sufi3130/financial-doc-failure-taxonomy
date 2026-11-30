"""Backend smoke tests: the static result endpoints (no models) and the job
machinery. Skipped where the web deps (fastapi/httpx) are not installed, so the
minimal-deps pipeline test env stays unaffected."""

import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api import main  # noqa: E402
from api.main import app  # noqa: E402

client = TestClient(app)


def test_meta_lists_models_and_engines():
    m = client.get("/api/meta").json()
    assert "phi3" in m["models"] and "paddleocr" in m["engines"] and "v1" in m["prompts"]


def test_receipts_have_dataset_and_labels():
    rows = client.get("/api/receipts?dataset=SROIE").json()
    assert rows and all(r["dataset"] == "SROIE" and "labels" in r for r in rows)


def test_overview_returns_kpis_and_accuracy():
    o = client.get("/api/results/overview?ds=SROIE&engine=paddleocr").json()
    assert o["kpis"]["n_models"] >= 2 and o["accuracy"]


def test_compare_two_models():
    c = client.get("/api/results/compare?ds=SROIE&engine=paddleocr").json()
    assert c["a"]["name"] != c["b"]["name"] and "bars" in c


def test_browse_has_filters_and_subkinds():
    b = client.get("/api/results/browse?ds=SROIE").json()
    assert "filters" in b and isinstance(b["subkinds"], list)


def test_missing_result_file_is_404():
    assert client.get("/api/results/does_not_exist").status_code == 404


def test_figure_served_as_png():
    r = client.get("/api/figures/model_accuracy")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"


def test_job_runs_in_background_and_is_pollable():
    jid = main._start_job(lambda progress: {"answer": 42})["job_id"]
    for _ in range(50):  # the trivial job finishes near-instantly
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] == "done":
            break
        time.sleep(0.02)
    assert j["status"] == "done" and j["result"] == {"answer": 42}


def test_unknown_job_is_404():
    assert client.get("/api/jobs/nope").status_code == 404


def test_evaluate_upload_rejects_a_non_zip():
    # exercises the upload endpoint + ingest without loading any model: a bad ZIP
    # fails fast in ingest_zip, so the job ends in a clear error.
    r = client.post("/api/evaluate-upload",
                    files={"file": ("x.zip", b"not a zip", "application/zip")},
                    data={"engine": "paddleocr", "model": "phi3", "locale": "my"})
    jid = r.json()["job_id"]
    for _ in range(50):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.02)
    assert j["status"] == "error" and "ZIP" in j["error"]


def test_upload_image_registers_an_id_and_rejects_non_images():
    assert client.post("/api/upload-image", files={"file": ("x.txt", b"hi", "text/plain")}).status_code == 400
    r = client.post("/api/upload-image",
                    files={"file": ("r.png", b"\x89PNG\r\n", "image/png")},
                    data={"company": "ACME", "total": "9.90"})
    assert r.status_code == 200 and r.json()["id"].startswith("upload-") and r.json()["labels"] is True
