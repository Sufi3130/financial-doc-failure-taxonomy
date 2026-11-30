"""FastAPI backend for the web UI: a thin wrapper over app/service.py and
app/dashboard_data.py. No new pipeline/scoring logic — it calls exactly what the
Streamlit app uses, so the web UI shows what a command-line run would produce.

Static result endpoints read the committed JSONs (instant, no models). Live runs
(extract / compare / evaluate) are slow, so they run in a background thread and
the client polls GET /api/jobs/{id}.

Run (dev):  .venv/Scripts/python -m uvicorn api.main:app --reload
shortcut: in-memory jobs + single uvicorn worker + models kept in-process; fine
for one local user, not for public/multi-user hosting.
"""

import base64
import io
import json
import re
import sys
import threading
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

# import as app-package submodules (not top-level) so `import app` still resolves
# to the package, keeping the existing app/ tests working
from app import dashboard_data as dd  # noqa: E402
from app import service  # noqa: E402

app = FastAPI(title="Receipt extraction — failure taxonomy")
# dev: the Vite dev server runs on :5173; in prod the built UI is served from here (same origin)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])

RESULTS = REPO / "evaluation" / "results"
FIGURES = REPO / "docs" / "figures"


# ----------------------------------------------------------------- model cache
_cache: dict = {}


def _cached(key, factory):
    if key not in _cache:
        _cache[key] = factory()
    return _cache[key]


def get_llm(model, grammar=False):
    return _cached(("llm", model, grammar), lambda: service.load_llm(model, grammar))


def get_engine(name):
    return _cached(("eng", name), lambda: service.load_engine(name))


def get_vlm():
    return _cached(("vlm",), lambda: service.load_vlm())


# ----------------------------------------------------------------- built-in receipts
@lru_cache(maxsize=1)
def _builtin_records() -> dict:
    """{receipt_id: record} across the built-in SROIE/CORD subsets."""
    out = {}
    for path in service.builtin_manifests().values():
        for rec in service.load_manifest(path):
            out[rec["id"]] = rec
    return out


_uploaded: dict = {}  # id -> record, for user-uploaded single images (Extract / Live compare)


@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...), locale: str = Form("my"),
                       company: str = Form(""), date: str = Form(""),
                       address: str = Form(""), total: str = Form("")):
    """Register one user image (with optional gold labels, so the per-field verdict
    can show) and return an id usable by /api/extract and /api/compare-live."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in service.ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(400, "image must be .png, .jpg or .jpeg")
    data = await file.read()
    if len(data) > service.MAX_IMAGE_BYTES:
        raise HTTPException(400, "image too large")
    rid = "upload-" + uuid.uuid4().hex[:8]
    dest = REPO / "runs" / "uploads"
    dest.mkdir(parents=True, exist_ok=True)
    img = dest / f"{rid}{ext}"
    img.write_bytes(data)
    gold = {"company": company, "date": date, "address": address, "total": total}
    rec = service.make_record(img, rid=rid, locale=locale, gold=gold if any(gold.values()) else None)
    _uploaded[rid] = rec
    return {"id": rid, "labels": service.has_labels(rec)}


# ----------------------------------------------------------------- jobs
_jobs: dict = {}


def _start_job(work):
    """work(progress_cb) -> result dict. Runs in a daemon thread; poll /api/jobs/{id}."""
    jid = uuid.uuid4().hex[:12]
    _jobs[jid] = {"status": "running", "progress": None, "result": None, "error": None}

    def run():
        try:
            _jobs[jid]["result"] = work(lambda stage: _jobs[jid].update(progress=stage))
            _jobs[jid]["status"] = "done"
        except Exception as e:  # surface as data; never crash the server on a bad run
            _jobs[jid].update(status="error", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": jid}


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in _jobs:
        raise HTTPException(404, "unknown job")
    return _jobs[jid]


def _progress_log(progress):
    """Turn run_batch's per-receipt log line ('[k/n] ...') into job progress."""
    def log(*args):
        line = " ".join(str(a) for a in args)
        m = re.match(r"\[(\d+)/(\d+)\]", line)
        if m:
            progress(f"{m.group(1)}/{m.group(2)}")
        elif line.lstrip().startswith("=="):
            progress("warming up")
    return log


# ----------------------------------------------------------------- meta / receipts
@app.get("/api/meta")
def meta():
    from src.extraction import PROMPTS as PROMPT_TEXTS  # {version: instruction text}
    return {"models": service.TEXT_MODELS, "engines": service.OCR_ENGINES,
            "prompts": service.PROMPTS, "prompt_texts": PROMPT_TEXTS, "vlm": service.VLM_MODEL,
            "datasets": list(dd.DATASETS), "engine_labels": dd.ENGINE_LABELS}


@app.get("/api/receipts")
def receipts(dataset: str | None = None):
    out = [{"id": r["id"], "dataset": service.dataset_label(r), "labels": service.has_labels(r)}
           for r in _builtin_records().values()]
    return [r for r in out if not dataset or r["dataset"] == dataset]


# ----------------------------------------------------------------- static results
@app.get("/api/results/overview")
def overview(ds: str = "SROIE", engine: str = "paddleocr"):
    return {"kpis": dd.overview_kpis(ds, engine),
            "categories": dd.failure_rates_by_category(ds, engine),
            "accuracy": dd.model_accuracy_table(ds),
            "models": dd.models_for(ds, engine)}


@app.get("/api/results/compare")
def compare(ds: str = "SROIE", engine: str = "paddleocr", a: str | None = None, b: str | None = None):
    models = dd.models_for(ds, engine)
    if len(models) < 2:
        raise HTTPException(404, "need two models for this dataset/engine")
    return dd.compare_models(ds, engine, a or models[0], b or models[1])


@app.get("/api/results/browse")
def browse(ds: str | None = None, engine: str | None = None,
           model: str | None = None, category: str | None = None):
    return {"rows": dd.browse_failures(ds, engine, model, category),
            "filters": dd.browse_filters(),
            "subkinds": dd.ocr_subkind_counts(ds)}


def _read_json(name: str):
    path = RESULTS / name
    if not path.is_file():
        raise HTTPException(404, f"{name} not generated on this branch")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/results/{name}")
def result_file(name: str):
    """Serve a committed result JSON by key (ocr_complementarity, recover_on_vs_off,
    prompt_v1_vs_v2, fewshot_2_vs_0, grammar_on_vs_off)."""
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise HTTPException(400, "bad name")
    return _read_json(f"{name}.json")


@app.get("/api/figures/{name}")
def figure(name: str):
    if not re.fullmatch(r"[a-z0-9_]+", name):
        raise HTTPException(400, "bad name")
    path = FIGURES / f"{name}.png"
    if not path.is_file():
        raise HTTPException(404, "no such figure")
    return FileResponse(path, media_type="image/png")


# ----------------------------------------------------------------- live: extract / compare / evaluate
class ExtractReq(BaseModel):
    receipt_id: str
    engine: str = "paddleocr"
    model: str = "phi3"
    prompt: str = "v1"
    grammar: bool = False


def _record(receipt_id: str):
    rec = _uploaded.get(receipt_id) or _builtin_records().get(receipt_id)
    if rec is None:
        raise HTTPException(404, f"unknown receipt {receipt_id}")
    return rec


def _extract_payload(record, row):
    """Everything the Extract page shows: OCR text + box overlay, JSON, validation,
    per-field verdict and the plain-language failure explanation."""
    ocr = row.get("ocr") or {}
    outcome = row.get("outcome") or {}
    img = service.draw_boxes(REPO / record["image"], ocr.get("lines"))
    buf = io.BytesIO(); img.save(buf, "PNG")
    sc = service.score(record, row)
    insts = service.tags(record, row)
    return {
        "error": row.get("error"),
        "ocr_free": bool(ocr.get("end_to_end")),  # VLM reads the image directly (no OCR stage)
        "ocr_text": ocr.get("text", ""),
        "ocr_image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
        "raw_output": (row.get("llm") or {}).get("raw_output"),
        "outcome": {k: outcome.get(k) for k in ("strict_valid", "schema_valid", "lenient", "failures")},
        "score": sc,
        "taxonomy": [{**i, "why": service.explain(i)} for i in insts],
        "timings": row.get("timings"),
    }


@app.post("/api/extract")
def extract(req: ExtractReq):
    record = _record(req.receipt_id)

    def work(progress):
        if req.model == service.VLM_MODEL:  # OCR-free: the VLM reads the image directly
            progress("llm")
            row = service.extract_vlm(record, get_vlm())
        else:
            eng = get_engine(req.engine)
            llm = get_llm(req.model, req.grammar)
            ids, examples = service.fewshot(eng, shots=2, seed=42)
            row = service.extract(record, eng, llm, examples, ids, on_stage=progress, prompt_version=req.prompt)
        return _extract_payload(record, row)

    return _start_job(work)


class CompareReq(BaseModel):
    receipt_id: str
    models: list[str]
    engine: str = "paddleocr"
    prompt: str = "v1"


@app.post("/api/compare-live")
def compare_live(req: CompareReq):
    record = _record(req.receipt_id)

    def work(progress):
        eng = get_engine(req.engine)
        ids, examples = service.fewshot(eng, shots=2, seed=42)
        out = {}
        for i, m in enumerate(req.models, 1):
            progress(f"{i}/{len(req.models)}")
            if m == service.VLM_MODEL:  # OCR-free VLM, shown next to the OCR+LLM models
                row = service.extract_vlm(record, get_vlm())
            else:
                row = service.extract(record, eng, get_llm(m), examples, ids, prompt_version=req.prompt)
            out[m] = _extract_payload(record, row)
        return out

    return _start_job(work)


class EvalReq(BaseModel):
    dataset: str = "SROIE"
    engine: str = "paddleocr"
    model: str = "phi3"


@app.post("/api/evaluate")
def evaluate(req: EvalReq):
    records = [r for r in _builtin_records().values() if service.dataset_label(r) == req.dataset]

    def work(progress):
        progress("warming up")
        run_dir = service.new_run_dir()
        if req.model == service.VLM_MODEL:
            run_jsonl, manifest = service.run_batch(records, service.VLM_MODEL, get_vlm(), run_dir, log=_progress_log(progress))
        else:
            run_jsonl, manifest = service.run_batch(records, req.engine, get_llm(req.model), run_dir, log=_progress_log(progress))
        progress("scoring")
        _recs, _pr, summaries, _inst, counts = service.evaluate_run(run_dir, manifest)
        return {"summaries": summaries, "counts": counts["primary"], "n": len(records)}

    return _start_job(work)


@app.post("/api/evaluate-upload")
async def evaluate_upload(file: UploadFile = File(...), engine: str = Form("paddleocr"),
                         model: str = Form("phi3"), locale: str = Form("my")):
    """Evaluate the user's own ZIP (images + labels.csv/labels.jsonl). locale picks
    the currency for the total: 'my' (ringgit) or 'id' (rupiah)."""
    data = await file.read()

    def work(progress):
        run_dir = service.new_run_dir()
        records, messages = service.ingest_zip(data, run_dir, locale=locale)
        records = [r for r in records if service.has_labels(r)]  # need gold to evaluate
        if not records:
            raise ValueError("; ".join(messages) or "no labelled receipts found in the ZIP")
        progress("warming up")
        model_obj = get_vlm() if model == service.VLM_MODEL else get_llm(model)
        batch_engine = service.VLM_MODEL if model == service.VLM_MODEL else engine
        _jsonl, manifest = service.run_batch(records, batch_engine, model_obj, run_dir, log=_progress_log(progress))
        progress("scoring")
        _r, _p, summaries, _i, counts = service.evaluate_run(run_dir, manifest)
        return {"summaries": summaries, "counts": counts["primary"], "n": len(records), "messages": messages}

    return _start_job(work)


# ----------------------------------------------------------------- serve the built UI (prod)
_DIST = REPO / "web" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="ui")
