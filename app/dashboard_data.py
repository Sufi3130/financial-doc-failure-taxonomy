"""Pure data layer for the Streamlit dashboard pages.

Loads the committed evaluation JSON/CSV artifacts and reshapes them for
the Overview, Compare and Browse pages. No Streamlit imports here, so the
functions are easy to test and cheap to call.

Numbers are the real measured ones from the thesis runs; nothing is made up.
"""

from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "evaluation" / "results"
TAXONOMY = REPO_ROOT / "evaluation" / "failure_taxonomy"

DATASETS = ("SROIE", "CORD")
ENGINES = ("paddleocr", "tesseract")
ENGINE_LABELS = {"paddleocr": "PaddleOCR", "tesseract": "Tesseract"}

# Categories, their human labels and whether they fail in OCR, LLM or both.
CATEGORY_META = {
    "value_not_in_ocr":     ("Value not in OCR text",  "OCR"),
    "wrong_entity":         ("Wrong entity picked",    "LLM"),
    "wrong_value":          ("Wrong value",            "LLM"),
    "wrong_total":          ("Wrong total",            "LLM"),
    "wrong_date_format":    ("Wrong date format",      "LLM"),
    "boundary_too_wide":    ("Field boundary too wide", "LLM"),
    "boundary_too_narrow":  ("Field boundary too narrow", "LLM"),
    "partial_value":        ("Partial value",          "LLM"),
    "malformed_json":       ("Malformed JSON",         "LLM"),
    "copy_corruption":      ("Copy / character corruption", "LLM"),
}


# ---------------------------------------------------------------- loaders
# Prefer the full-test files (SROIE n=347, CORD n=100); fall back to the
# n=50 subset files if the full run has not been generated yet.
def _pick(primary: Path, fallback: Path) -> Path:
    return primary if primary.exists() else fallback


@lru_cache(maxsize=1)
def _counts():
    path = _pick(TAXONOMY / "by_model_counts_full.json", TAXONOMY / "by_model_counts.json")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _accuracy():
    path = _pick(RESULTS / "model_accuracy_full.json", RESULTS / "model_accuracy.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _n_per_cell(meta: dict, dataset: str) -> int:
    """Sample size for a dataset. Full-test meta stores a per-dataset dict
    ({'SROIE': 347, 'CORD': 100}); the old n=50 file stores a single int."""
    n = meta.get("n_per_cell", 50)
    if isinstance(n, dict):
        return int(n.get(dataset, 50))
    return int(n)


@lru_cache(maxsize=1)
def _review():
    """The 50-case reviewed sample set — the most honest view of real failures."""
    rows = []
    path = TAXONOMY / "review_v1.csv"
    if not path.exists():
        return rows
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


# ---------------------------------------------------------------- Overview
def models_for(dataset: str, engine: str) -> list[str]:
    return list(_counts().get(dataset, {}).get(engine, {}).keys())


def datasets_available() -> list[str]:
    return [d for d in DATASETS if d in _counts()]


def overview_kpis(dataset: str, engine: str) -> dict:
    """Headline tiles for the Overview page — all numbers from the committed JSONs."""
    acc = _accuracy()
    cnt = _counts().get(dataset, {}).get(engine, {})
    meta = acc["meta"]
    n_per_cell = _n_per_cell(meta, dataset)

    # per-model totals and failure rates
    rows = []
    for model, data in cnt.items():
        total = data.get("total", 0)
        # strict all-fields accuracy % from model_accuracy.json
        all_f = acc.get(dataset, {}).get(model, {}).get("all_fields", {})
        rows.append({
            "model": model,
            "failures": total,
            "all_fields_acc": all_f.get("acc"),
            "schema_rate": acc.get(dataset, {}).get(model, {}).get("schema_valid_rate"),
        })
    best = min(rows, key=lambda r: r["failures"]) if rows else None
    worst = max(rows, key=lambda r: r["failures"]) if rows else None
    total_failures = sum(r["failures"] for r in rows)
    n_models = len(rows)
    # failures / (models * samples * fields) — fields = 4 for SROIE, 1 for CORD
    fields_per_receipt = 4 if dataset == "SROIE" else 1
    denom = max(1, n_models * n_per_cell * fields_per_receipt)
    overall_rate = 100.0 * total_failures / denom

    return {
        "n_per_cell": n_per_cell,
        "fields_per_receipt": fields_per_receipt,
        "n_models": n_models,
        "models": rows,
        "best": best,
        "worst": worst,
        "overall_rate": overall_rate,
        "total_failures": total_failures,
        "n_categories": len({c for r in rows for c in cnt.get(r["model"], {}).get("by_category", {})}),
        "ci": meta.get("ci", ""),
        "engine": engine,
        "dataset": dataset,
        "prompt": meta.get("prompt"),
        "shots": meta.get("shots"),
        "split": meta.get("split", "subset"),
    }


def failure_rates_by_category(dataset: str, engine: str) -> list[dict]:
    """Rows of {category, label, stage, total, per_model: {model: count}}, sorted by total."""
    cnt = _counts().get(dataset, {}).get(engine, {})
    all_cats = {}
    for model, data in cnt.items():
        for cat, n in data.get("by_category", {}).items():
            all_cats.setdefault(cat, {})[model] = n

    rows = []
    for cat, per_model in all_cats.items():
        label, stage = CATEGORY_META.get(cat, (cat, "LLM"))
        rows.append({
            "category": cat,
            "label": label,
            "stage": stage,
            "total": sum(per_model.values()),
            "per_model": per_model,
        })
    rows.sort(key=lambda r: r["total"], reverse=True)
    return rows


def model_accuracy_table(dataset: str) -> list[dict]:
    """Per-model, per-field accuracy with CIs for the Overview table."""
    acc = _accuracy().get(dataset, {})
    out = []
    for model, data in acc.items():
        row = {"model": model, "all_fields": data.get("all_fields", {}).get("acc"),
               "schema_valid": data.get("schema_valid_rate")}
        for field, entry in data.get("fields", {}).items():
            row[field] = entry.get("acc")
            row[f"{field}_ci"] = entry.get("ci")
        out.append(row)
    return out


# ---------------------------------------------------------------- Compare
def compare_models(dataset: str, engine: str, model_a: str, model_b: str) -> dict:
    """Side-by-side numbers for the Compare page."""
    acc = _accuracy().get(dataset, {})
    a_acc = acc.get(model_a, {}).get("all_fields", {}).get("acc")
    b_acc = acc.get(model_b, {}).get("all_fields", {}).get("acc")

    cnt = _counts().get(dataset, {}).get(engine, {})
    a_total = cnt.get(model_a, {}).get("total", 0)
    b_total = cnt.get(model_b, {}).get("total", 0)
    a_schema = acc.get(model_a, {}).get("schema_valid_rate")
    b_schema = acc.get(model_b, {}).get("schema_valid_rate")

    # per-category pair rows
    cats = {c["category"]: c for c in failure_rates_by_category(dataset, engine)}
    bars = []
    for cat, c in cats.items():
        a = c["per_model"].get(model_a, 0)
        b = c["per_model"].get(model_b, 0)
        if a == 0 and b == 0:
            continue
        bars.append({"category": cat, "label": c["label"], "stage": c["stage"],
                     "a": a, "b": b, "diff": a - b})
    bars.sort(key=lambda r: max(r["a"], r["b"]), reverse=True)

    wins_a = [b for b in bars if b["b"] - b["a"] >= 3]   # a wins by >=3 failures
    wins_b = [b for b in bars if b["a"] - b["b"] >= 3]

    return {
        "a": {"name": model_a, "acc": a_acc, "failures": a_total, "schema": a_schema},
        "b": {"name": model_b, "acc": b_acc, "failures": b_total, "schema": b_schema},
        "bars": bars,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "diff_acc": (a_acc - b_acc) if (a_acc is not None and b_acc is not None) else None,
        "diff_failures": a_total - b_total,
    }


# ---------------------------------------------------------------- Browse failures
def browse_failures(dataset: str | None = None, engine: str | None = None,
                    model: str | None = None, category: str | None = None) -> list[dict]:
    """Reviewed failure samples for the Browse page, with filters applied."""
    out = []
    for r in _review():
        if dataset and r.get("dataset") != dataset:
            continue
        if engine and r.get("engine") != engine:
            continue
        if model and r.get("model") != model:
            continue
        if category and category not in r.get("reviewed_category", ""):
            continue
        out.append(r)
    return out


def browse_filters() -> dict:
    """Unique values seen in the reviewed set — for filter dropdowns."""
    rows = _review()
    cats = set()
    for r in rows:
        for part in (r.get("reviewed_category") or "").split(";"):
            part = part.split(":")[0].strip()
            if part:
                cats.add(part)
    return {
        "datasets": sorted({r.get("dataset") for r in rows if r.get("dataset")}),
        "engines": sorted({r.get("engine") for r in rows if r.get("engine")}),
        "models": sorted({r.get("model") for r in rows if r.get("model")}),
        "categories": sorted(cats),
    }


# ---------------------------------------------------------------- OCR sub-kinds
# The automatic tagger stores a single OCR primary (value_not_in_ocr); the five
# OCR sub-kinds below are a human-review refinement, so these counts come only
# from the 50-case reviewed sample, not the full dataset.
OCR_SUBKINDS = {
    "char_substitution":  "Character substitution",
    "garbled_row":        "Garbled row",
    "row_not_detected":   "Row not detected",
    "empty_page":         "Empty page",
    "label_format_diff":  "Label / format difference",
}


def _parse_subkinds(raw: str | None) -> list[str]:
    """OCR sub-kind cells may be simple ('garbled_row'), engine-prefixed
    ('tesseract:empty_page') or compound ('paddleocr:garbled_row; tesseract:char_substitution')."""
    out = []
    for part in (raw or "").split(";"):
        part = part.strip()
        if not part:
            continue
        sk = part.split(":", 1)[1].strip() if ":" in part else part
        if sk:
            out.append(sk)
    return out


def ocr_subkind_counts(dataset: str | None = None) -> list[dict]:
    """How often each OCR sub-kind appears in the reviewed OCR cases.

    Honest scope: the reviewed 50-case sample only, because the automatic tagger
    cannot distinguish OCR sub-kinds (it records one value_not_in_ocr bucket)."""
    counts: dict[str, int] = {}
    for r in _review():
        if dataset and r.get("dataset") != dataset:
            continue
        for sk in _parse_subkinds(r.get("ocr_subkind")):
            counts[sk] = counts.get(sk, 0) + 1
    rows = [{"subkind": sk,
             "label": OCR_SUBKINDS.get(sk, sk.replace("_", " ").capitalize()),
             "count": n}
            for sk, n in counts.items()]
    rows.sort(key=lambda r: r["count"], reverse=True)
    return rows
