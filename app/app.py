"""Local, GDPR-compliant UI for the receipt-extraction pipeline.

Tabs:
  1. Extract & Explain   one receipt -> OCR boxes, text, raw output, validated
                         JSON, failure tags, timings, per-field label comparison.
  2. Compare models      one receipt -> Phi-3 / Qwen2.5-3B / Llama-3.2-3B / the
                         OCR-free VLM side by side (output, correctness, timing).
  3. Dataset Evaluation  one image, a built-in subset, or your own labelled ZIP
                         -> accuracy with CIs and the failure-taxonomy counts;
                         the OCR-free VLM is available as an engine too.

Run from the repo root:   streamlit run app/app.py
Everything runs on this machine: no image or label leaves it (see README
"Run the UI" and .streamlit/config.toml — localhost only, telemetry off).
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Streamlit runs this file as a script with app/ on sys.path, so the name `app`
# resolves to this module, not the package: import the sibling directly. (Under
# pytest the package import `app.service` is used instead; both reach the same file.)
try:
    import service  # noqa: E402
    import dashboard_data as dd  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - imported as a package (tests)
    from app import service  # noqa: E402
    from app import dashboard_data as dd  # noqa: E402
from src.extraction import FIELDS  # noqa: E402

st.set_page_config(page_title="Receipt extraction — failure taxonomy", page_icon="🧾",
                   layout="wide", initial_sidebar_state="expanded")

MODEL_LABELS = {
    "phi3": "Phi-3-mini",
    "qwen2.5-3b": "Qwen2.5-3B",
    "llama3.2-3b": "Llama-3.2-3B",
    service.VLM_MODEL: "Qwen2.5-VL-3B (image)",
}
ALL_MODELS = service.TEXT_MODELS + [service.VLM_MODEL]
_PROMPT_DESC = {"v1": "baseline", "v2": "disambiguation rules"}

_CSS = """
<style>
/* Dark theme matching the artifact mockup — bright teal on deep slate.
   Tokens kept near the top so palette tweaks stay in one place. */
:root {
  --bg: #0B1220;
  --panel: #111827;
  --border: #1F2937;
  --text: #E5E7EB;
  --muted: #9CA3AF;
  --accent: #2DD4BF;
  --accent-soft: rgba(45,212,191,0.14);
  --track: #1F2937;
  --code: #0F172A;
  --shadow: 0 1px 2px rgba(0,0,0,0.25);
}

[data-testid="stToolbar"], [data-testid="stDecoration"], footer {display: none !important;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}

/* sidebar */
[data-testid="stSidebar"] {background: var(--panel); border-right: 1px solid var(--border);}
[data-testid="stSidebar"] .block-container {padding-top: 1.1rem;}
.logo {display:flex; align-items:center; gap:10px; font-weight:700; font-size:1.05rem; margin-bottom:10px; color:var(--text);}
.logo .mark {background:var(--accent); width:28px; height:28px; border-radius:7px;
  display:flex; align-items:center; justify-content:center; font-size:0.95rem; color:#fff; font-weight:700;}
.badge {display:inline-flex; align-items:center; gap:6px; background:var(--accent-soft);
  color:var(--accent); border:1px solid var(--accent); padding:3px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;}
[data-testid="stSidebar"] .stButton button {text-align:left; justify-content:flex-start; border:none;
  background:transparent; color:var(--text); font-weight:500; border-radius:6px; padding:8px 12px;}
[data-testid="stSidebar"] .stButton button:hover {background:var(--track);}
[data-testid="stSidebar"] .stButton button[kind="primary"] {background:var(--accent-soft); color:var(--accent); font-weight:600;}

/* metric cards — Langfuse-style clean tile */
[data-testid="stMetric"] {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 18px;
  box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"] p {color:var(--muted); font-size:0.74rem; text-transform:uppercase; letter-spacing:0.05em; font-weight:600;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; letter-spacing:-0.01em;}

/* bordered containers -> cards */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 8px 6px;
  box-shadow: var(--shadow);
}

/* buttons, inputs */
.stButton button {border-radius:8px; font-weight:600;}
.stButton button[kind="primary"] {background:var(--accent); border:none; color:#fff;}
.stButton button[kind="primary"]:hover {background:#0d6961;}
[data-testid="stDataFrame"] {border-radius:10px; overflow:hidden; border:1px solid var(--border);}

h1 {font-weight:700; letter-spacing:-0.02em; color:var(--text);}
h2,h3 {letter-spacing:-0.01em; color:var(--text);}
.hero-sub {color:var(--muted); font-size:1.0rem; margin-top:-8px;}

/* pipeline diagram (kept for Extract page intros) */
.pipeline {display:flex; align-items:stretch; gap:10px; flex-wrap:wrap; margin:10px 0 4px;}
.pipeline .stage {background:var(--panel); border:1px solid var(--border); border-radius:10px;
  padding:14px 16px; min-width:118px; flex:1; box-shadow: var(--shadow);}
.pipeline .stage .ic {font-size:1.45rem;}
.pipeline .stage .nm {font-weight:700; margin-top:6px; color:var(--text);}
.pipeline .stage small {color:var(--muted);}
.pipeline .arrow {display:flex; align-items:center; color:var(--accent); font-size:1.3rem; padding:0 2px;}
.feature h4 {margin:2px 0 4px; color:var(--text);}

/* dashboard chrome */
.nav-title {font-size: 10.5px; color: var(--muted); letter-spacing: 0.06em; font-weight: 700; margin: 10px 0 4px;}
.note {background: var(--accent-soft); border: 1px solid var(--accent);
  color: var(--accent); padding: 10px 14px; border-radius: 8px; font-size: 13.5px;}

/* overview bar chart */
.bars-grid {display: grid; grid-template-columns: minmax(180px, 220px) 1fr 60px;
  gap: 10px; align-items: center;}
.bname {font-size: 13.5px; display: flex; align-items: center; gap: 8px;}
.bpct {font-variant-numeric: tabular-nums; font-size: 13px; color: var(--muted); text-align: right; font-weight: 600;}
.stage-tag {font-size: 10px; padding: 2px 6px; border-radius: 999px; font-weight: 700;
  letter-spacing: 0.04em; text-transform: uppercase;}
.stage-tag.ocr {background: rgba(251,191,36,0.15); color: #FBBF24;}
.stage-tag.llm {background: rgba(129,140,248,0.15); color: #A5B4FC;}
.track {height: 10px; background: var(--track); border-radius: 999px; overflow: hidden;}
.track .fill {height: 100%; background: var(--accent); border-radius: 999px;}
.stack {height: 10px; background: var(--track); border-radius: 999px; overflow: hidden; display: flex;}
.stack .seg {height: 100%;}
.stack .stack-rest {height: 100%;}

.engine-legend {display: flex; flex-wrap: wrap; gap: 14px; margin-top: 10px;}
.engine-legend span {display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted);}
.engine-legend i {width: 10px; height: 10px; border-radius: 2px; display: inline-block;}

/* model totals bar list */
.model-bars {display: flex; flex-direction: column; gap: 8px;}
.mrow {display: grid; grid-template-columns: 140px 1fr 110px; gap: 10px; align-items: center;}
.mname {font-size: 13.5px; font-weight: 600;}
.mtrack {height: 10px; background: var(--track); border-radius: 999px; overflow: hidden;}
.mfill {height: 100%; border-radius: 999px;}
.mpct {font-variant-numeric: tabular-nums; font-size: 12.5px; color: var(--muted); text-align: right;}

/* compare page */
:root {--c-a: #2DD4BF; --c-b: #FBBF24;}
.cmp-pair {display: grid; grid-template-columns: 1fr auto 1fr; gap: 8px; align-items: baseline; margin-top: 6px;}
.cmp-pair .side {font-variant-numeric: tabular-nums; font-size: 22px; font-weight: 700;}
.cmp-pair .side.a {color: var(--c-a);}
.cmp-pair .side.b {color: var(--c-b); text-align: right;}
.cmp-pair .diff {font-size: 11px; color: var(--muted); font-weight: 600; letter-spacing: 0.04em;
  padding: 2px 8px; border-radius: 999px; background: var(--track);}

.grouped-grid {display: grid; grid-template-columns: minmax(150px, 200px) 1fr 90px;
  gap: 10px; align-items: center;}
.gname {font-size: 13.5px;}
.gpair {display: flex; flex-direction: column; gap: 4px;}
.gbar {height: 8px; background: var(--track); border-radius: 999px; overflow: hidden;}
.gbar .gfill {height: 100%; border-radius: 999px;}
.gbar.a .gfill {background: var(--c-a);}
.gbar.b .gfill {background: var(--c-b);}
.gvals {display: flex; justify-content: space-between; font-size: 12.5px;
  font-variant-numeric: tabular-nums; font-weight: 600;}
.gvals .a {color: var(--c-a);} .gvals .b {color: var(--c-b);}

/* browse sample cards */
.sample-head {display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;}
.pin {font-size: 11px; font-family: ui-monospace, Menlo, Consolas, monospace;
  padding: 2px 8px; border-radius: 999px; background: var(--track); color: var(--muted); font-weight: 600;}
.tag {font-size: 10px; padding: 2px 8px; border-radius: 999px; background: rgba(129,140,248,0.15);
  color: #A5B4FC; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;}
.tag.warn {background: rgba(251,191,36,0.15); color: #FBBF24;}
</style>
"""


# ------------------------------------------------------------------ cached heavy objects
@st.cache_resource(show_spinner=False)
def get_llm(model_name, grammar=False):
    return service.load_llm(model_name, grammar=grammar)


@st.cache_resource(show_spinner=False)
def get_engine(name):
    return service.load_engine(name)


@st.cache_resource(show_spinner=False)
def get_vlm(model_name):
    return service.load_vlm(model_name)


@st.cache_resource(show_spinner=False)
def session_tempdir():
    return tempfile.mkdtemp(prefix="receipt_ui_")


# ------------------------------------------------------------------ small helpers
def image_path_of(record):
    p = Path(record["image"])
    return p if p.is_absolute() else REPO_ROOT / p


def run_model(record, model_name, engine_name="paddleocr", shots=2, prompt_version=service.DEFAULT_PROMPT,
              grammar=False):
    """Run one receipt with one model (text pipeline or VLM). Returns a run row."""
    if service.is_vlm_engine(model_name):
        vlm = get_vlm(model_name)
        return service.extract_vlm(record, vlm)
    engine = get_engine(engine_name)
    llm = get_llm(model_name, grammar=grammar)
    ids, examples = service.fewshot(engine, shots=shots)
    return service.extract(record, engine, llm, examples, ids, prompt_version=prompt_version)


_STAGE_PCT = {"ocr": 0.55, "llm": 0.72, "parse": 0.95}
_STAGE_TXT = {"ocr": "Reading the receipt (OCR)…", "llm": "Running the model…", "parse": "Parsing the output…"}


def _run_with_progress(record, choice, bar):
    """Run one receipt, advancing the progress bar through each phase."""
    if choice["vlm"]:
        bar.progress(0.2, text="Loading the vision-language model (slow on CPU)…")
        vlm = get_vlm(service.VLM_MODEL)
        bar.progress(0.5, text="Reading the image end-to-end (this takes a few minutes)…")
        row = service.extract_vlm(record, vlm)
        bar.progress(1.0, text="Done")
        return row
    bar.progress(0.1, text="Loading the OCR engine…")
    engine = get_engine(choice["engine"])
    bar.progress(0.3, text="Loading the model (first time is slow)…")
    llm = get_llm(choice["model"], grammar=choice.get("grammar", False))
    bar.progress(0.42, text="Preparing few-shot examples…")
    ids, examples = service.fewshot(engine, shots=choice["shots"])
    row = service.extract(record, engine, llm, examples, ids,
                          on_stage=lambda s: bar.progress(_STAGE_PCT.get(s, 0.6),
                                                          text=_STAGE_TXT.get(s, "Working…")),
                          prompt_version=choice.get("prompt", service.DEFAULT_PROMPT))
    bar.progress(1.0, text="Done")
    return row


def valid_badge(outcome):
    if outcome.get("strict_valid"):
        return "✅ strict JSON"
    if outcome.get("schema_valid"):
        return "🟡 schema-valid"
    return "❌ invalid"


def pick_receipt(key, allow_upload=True, label_inputs=False):
    """Shared receipt chooser. Returns a manifest record (with image) or None."""
    options = (["Upload an image"] if allow_upload else []) + ["Pick from a dataset"]
    source = st.radio("Receipt source", options, horizontal=True, key=f"{key}_src")
    if source == "Upload an image":
        up = st.file_uploader("Receipt image (PNG or JPG)", type=["png", "jpg", "jpeg"], key=f"{key}_up")
        locale = st.selectbox("Currency / locale", list(service.LOCALES),
                              format_func=lambda k: service.LOCALES[k], key=f"{key}_loc")
        if up is None:
            return None
        tmp = Path(session_tempdir()) / up.name
        tmp.write_bytes(up.getbuffer())
        gold = None
        if label_inputs:
            with st.expander("Optional: enter the correct values for a full comparison"):
                cols = st.columns(2)
                gold = {f: cols[i % 2].text_input(f, key=f"{key}_gold_{f}") for i, f in enumerate(FIELDS)}
        return service.make_record(tmp, locale=locale, gold=gold)
    scope = st.radio("Dataset scope", ["50-receipt subset", "Full dataset"],
                     horizontal=True, key=f"{key}_scope")
    manifests = service.builtin_manifests() if scope == "50-receipt subset" else service.full_manifests()
    if not manifests:
        st.info("No dataset manifests found. Run the dataset prepare scripts first (see README).")
        return None
    name = st.selectbox("Dataset", list(manifests), key=f"{key}_ds")
    recs = service.load_manifest(manifests[name])
    if scope == "Full dataset":
        recs = service.evaluatable_records(recs)   # drop the train / few-shot split
        st.caption(f"{len(recs)} receipts in the full set. Anything outside the 50-receipt subset "
                   "has not been OCR'd yet, so the first run on it is slower.")
    rid = st.selectbox("Receipt", [r["id"] for r in recs], key=f"{key}_rid")
    return next(r for r in recs if r["id"] == rid)


# ------------------------------------------------------------------ outcome rendering
def show_ocr(record, row):
    left, right = st.columns([3, 2])
    ocr = row.get("ocr") or {}
    with left:
        if ocr.get("lines"):
            st.image(service.draw_boxes(image_path_of(record), ocr["lines"]),
                     caption="OCR pieces — green = high confidence, amber = medium, red = low",
                     use_container_width=True)
        else:
            st.image(str(image_path_of(record)), caption="receipt image", use_container_width=True)
    with right:
        if ocr.get("text"):
            with st.expander("Reading-order OCR text", expanded=True):
                st.text(ocr["text"])
        raw = (row.get("llm") or {}).get("raw_output")
        if raw is not None:
            with st.expander("Raw model output", expanded=not (row.get("outcome") or {}).get("strict_valid")):
                st.code(raw, language="json")


def show_outcome(record, row):
    outcome = row.get("outcome") or {}
    if row.get("error"):
        st.error(f"Pipeline error at the {row['error']['stage']} stage: "
                 f"{row['error']['type']} — {row['error']['message']}")
    c = st.columns(3)
    c[0].metric("JSON output", valid_badge(outcome))
    t = row.get("timings") or {}
    if t.get("ocr_s") is not None:
        c[1].metric("OCR time", f"{t['ocr_s']:.1f} s")
    c[2].metric("Total time", f"{t.get('total_s', t.get('llm_s', 0)):.1f} s")

    st.markdown("**Extracted fields (validated JSON)**")
    st.json(outcome.get("lenient") or {})

    failures = outcome.get("failures") or []
    real = [f for f in failures if f["type"] != "null_field"]
    nulls = [f["field"] for f in failures if f["type"] == "null_field" and f.get("field")]
    if real:
        st.markdown("**JSON format problems:** " + ", ".join(
            f"`{f['type']}`" + (f" ({f['field']})" if f.get("field") else "") for f in real))
    if nulls:
        st.caption("Returned **null** (no value) for: " + ", ".join(nulls) +
                   " — `null` means *not on the receipt*. For CORD receipts that is the expected answer, "
                   "since CORD only labels the total.")

    if service.has_labels(record):
        _show_comparison(record, row)
    else:
        _show_labelfree_checks(record, row)


def _show_comparison(record, row):
    result = service.score(record, row)
    instances = {i["field"]: i for i in service.tags(record, row)}
    rows = []
    for field in FIELDS:
        entry = result["fields"].get(field)
        if not entry:
            continue
        inst = instances.get(field)
        rows.append({
            "field": field, "predicted": entry["pred"], "label": entry["gold"],
            "correct": "✅" if entry["normalized"] else "❌",
            "in OCR text": "yes" if entry["in_ocr"] else "no",
            "failure category": "" if entry["normalized"] else (inst["primary"] if inst else ""),
            "stage": "" if entry["normalized"] else (inst["stage"] if inst else ""),
        })
    st.markdown("**Comparison with the label**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    end_to_end = bool((row.get("ocr") or {}).get("end_to_end"))
    wrong = [(f, instances.get(f)) for f in FIELDS
             if f in result["fields"] and not result["fields"][f]["normalized"]]
    if wrong:
        st.markdown("**Why these fields are wrong**")
        for field, inst in wrong:
            if end_to_end:
                st.markdown(f"- **{field}** — the VLM read the image directly; with no OCR text this can't be "
                            f"split into a reading vs an extraction error.")
            elif inst is not None:
                st.markdown(f"- **{field}** — {service.explain(inst)}")
            else:
                st.markdown(f"- **{field}** — wrong value.")
    if not end_to_end:
        st.caption("Reading the table: `in OCR text = no` ⇒ the OCR stage lost the value (OCR miss); "
                   "`yes` with a wrong value ⇒ the model mis-extracted it (LLM miss).")
    else:
        st.caption("OCR-free VLM: there is no OCR stage, so a wrong field cannot be split into "
                   "reading vs extraction.")


def _show_labelfree_checks(record, row):
    outcome = row.get("outcome") or {}
    pred = outcome.get("lenient") or {}
    ocr_text = (row.get("ocr") or {}).get("text", "")
    st.markdown("**Automatic checks (no label provided)**")
    if (row.get("ocr") or {}).get("end_to_end"):
        st.caption("OCR-free VLM: there is no OCR text, so the hallucination check is not available. "
                   "Enter the correct values to get a full per-field verdict.")
        return
    from evaluation.evaluate import squash
    rows = [{"field": f, "predicted": v,
             "in OCR text": "yes" if squash(v) in squash(ocr_text) else "⚠️ no (possible hallucination)"}
            for f, v in pred.items() if v]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("A value not found in the OCR text was likely invented by the model. "
               "Enter the correct values above to get the full per-field verdict.")


# ------------------------------------------------------------------ Tab 1: Extract & Explain
def tab_extract():
    hero("Extract &amp; Explain",
         "Run one receipt through the pipeline and see every stage: OCR, the model's raw output, the "
         "validated JSON, the failure tags, and — with a label — which stage failed.")

    record = pick_receipt("ex", allow_upload=True, label_inputs=True)
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Mode", ["2-stage pipeline (OCR → LLM)", "OCR-free VLM (image → JSON)"])
    if mode.startswith("OCR-free"):
        choice = {"vlm": True, "model": service.VLM_MODEL}
    else:
        engine = c2.selectbox("OCR engine", service.OCR_ENGINES)
        prompt_v = c2.selectbox("Prompt", service.PROMPTS, key="ex_prompt",
                                format_func=lambda v: f"{v} — {_PROMPT_DESC[v]}")
        model = c3.selectbox("LLM", service.TEXT_MODELS, format_func=lambda m: MODEL_LABELS.get(m, m))
        shots = c3.radio("Few-shot", [2, 0], format_func=lambda k: f"{k}-shot", horizontal=True)
        grammar_on = st.checkbox(
            "Constrain output to the JSON schema (grammar)", key="ex_grammar",
            help="Issue #25: force valid Receipt JSON via a GBNF grammar (eliminates malformed_json; "
                 "empty pages answer all-null). Off by default so the baseline still shows format failures.")
        choice = {"vlm": False, "engine": engine, "model": model, "shots": shots,
                  "prompt": prompt_v, "grammar": grammar_on}

    if record and not choice["vlm"] and not service.ocr_cached(choice["engine"], record):
        st.info("🆕 This receipt has not been read before, so the OCR step will run fresh — "
                "the first run on a new receipt is slower.")

    if record and st.button("Run extraction", type="primary", key="ex_run"):
        bar = st.progress(0.0, text="starting…")
        try:
            row = _run_with_progress(record, choice, bar)
            st.session_state["ex_row"] = (record, row)
        except Exception as exc:
            st.error(f"Could not run extraction: {type(exc).__name__}: {exc}")
        finally:
            bar.empty()

    if "ex_row" in st.session_state:
        record, row = st.session_state["ex_row"]
        st.divider()
        show_ocr(record, row)
        st.divider()
        show_outcome(record, row)


# ------------------------------------------------------------------ Tab 2: Compare models
def tab_compare():
    hero("Live model comparison",
         "Run one receipt through several models right now and compare the output, correctness, failure "
         "category and speed. The VLM reads the image directly (no OCR) and is slow on CPU. "
         "For the aggregate benchmark across the datasets, use the Compare page instead.")

    record = pick_receipt("cmp", allow_upload=True, label_inputs=True)
    chosen = st.multiselect("Models", ALL_MODELS, default=service.TEXT_MODELS,
                            format_func=lambda m: MODEL_LABELS.get(m, m))
    c1, c2 = st.columns(2)
    engine = c1.selectbox("OCR engine (for the text models)", service.OCR_ENGINES, key="cmp_engine")
    prompt_v = c2.selectbox("Prompt (for the text models)", service.PROMPTS, key="cmp_prompt",
                            format_func=lambda v: f"{v} — {_PROMPT_DESC[v]}")
    grammar_on = st.checkbox(
        "Constrain output to the JSON schema (grammar)", key="cmp_grammar",
        help="Issue #25: force valid Receipt JSON via a GBNF grammar. Off by default.")

    if record and not service.ocr_cached(engine, record):
        st.info("🆕 This receipt has not been read before, so the OCR step will run fresh — "
                "slower the first time.")

    if record and chosen and st.button("Run comparison", type="primary", key="cmp_run"):
        rows = {}
        bar = st.progress(0.0, text="starting…")
        for i, model in enumerate(chosen, 1):
            slow = " (VLM — slow)" if service.is_vlm_engine(model) else ""
            bar.progress((i - 1) / len(chosen), text=f"{MODEL_LABELS.get(model, model)}{slow}…")
            try:
                rows[model] = run_model(record, model, engine, prompt_version=prompt_v, grammar=grammar_on)
            except Exception as exc:
                st.error(f"{MODEL_LABELS.get(model, model)} failed: {type(exc).__name__}: {exc}")
        bar.progress(1.0, text="done")
        st.session_state["cmp_rows"] = (record, rows)

    if "cmp_rows" in st.session_state:
        record, rows = st.session_state["cmp_rows"]
        if rows:
            st.divider()
            _show_compare(record, rows)


def _show_compare(record, rows):
    labelled = service.has_labels(record)
    scores = {m: service.score(record, row) for m, row in rows.items()} if labelled else {}
    tags = {m: {i["field"]: i for i in service.tags(record, row)} for m, row in rows.items()} if labelled else {}

    table = []
    for model, row in rows.items():
        outcome = row.get("outcome") or {}
        pred = outcome.get("lenient") or {}
        rec = {"model": MODEL_LABELS.get(model, model)}
        all_ok = labelled
        for f in FIELDS:
            value = pred.get(f)
            if labelled and f in scores[model]["fields"]:
                ok = scores[model]["fields"][f]["normalized"]
                all_ok = all_ok and ok
                rec[f] = f"{'✅' if ok else '❌'} {value if value is not None else '—'}"
            else:
                rec[f] = value if value is not None else "—"
        if labelled:
            rec["all correct"] = "✅" if all_ok else "❌"
        rec["JSON"] = valid_badge(outcome)
        t = row.get("timings") or {}
        rec["time (s)"] = round(t.get("total_s", t.get("llm_s", 0)), 1)
        table.append(rec)

    st.markdown("**Side-by-side**")
    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
    if labelled:
        st.caption("✅/❌ is the normalised match against the label. "
                   "The VLM has no OCR stage, so its failures can't be split into OCR vs LLM.")

    with st.expander("Per-model detail (raw output + failure categories)"):
        for model, row in rows.items():
            st.markdown(f"**{MODEL_LABELS.get(model, model)}**")
            cats = [f"`{i['field']}: {i['primary']}`" for i in (tags.get(model, {}).values())
                    if not (scores.get(model, {}).get("fields", {}).get(i["field"], {}) or {}).get("normalized")]
            if labelled and cats:
                st.markdown("failures: " + ", ".join(cats))
            raw = (row.get("llm") or {}).get("raw_output")
            if raw is not None:
                st.code(raw, language="json")


# ------------------------------------------------------------------ Tab 3: Dataset Evaluation
def tab_evaluate():
    hero("Dataset Evaluation",
         "Score the pipeline over one image, a built-in subset, or your own labelled dataset: accuracy "
         "with 95% confidence intervals and the failure-taxonomy counts.")

    source = st.radio("What to evaluate",
                      ["Built-in subset", "Single receipt", "Upload (image or ZIP)"], horizontal=True)
    records = None

    if source == "Built-in subset":
        manifests = service.builtin_manifests()
        if not manifests:
            st.info("No dataset subsets found. Run the dataset prepare scripts first (see README).")
            return
        name = st.selectbox("Subset", list(manifests), key="eval_subset")
        records = service.load_manifest(manifests[name])
        st.caption(f"{len(records)} receipts.")
    elif source == "Single receipt":
        rec = pick_receipt("eval1", allow_upload=False)
        if rec is not None:
            records = [rec]
            st.caption("One receipt — accuracy is a single pass, so confidence intervals are not meaningful.")
    else:
        records = _upload_for_eval()

    c1, c2 = st.columns(2)
    engine = c1.selectbox("Engine", service.OCR_ENGINES + [service.VLM_MODEL],
                          format_func=lambda e: MODEL_LABELS.get(e, e) if service.is_vlm_engine(e) else e,
                          key="eval_engine")
    vlm = service.is_vlm_engine(engine)
    model = None if vlm else c2.selectbox("LLM", service.TEXT_MODELS,
                                          format_func=lambda m: MODEL_LABELS.get(m, m), key="eval_model")

    if records and st.button("Run evaluation", type="primary", key="eval_run"):
        _run_batch(records, engine, model)

    if "eval_result" in st.session_state:
        _show_eval_result(*st.session_state["eval_result"])


def _upload_for_eval():
    locale = st.selectbox("Currency / locale", list(service.LOCALES),
                          format_func=lambda k: service.LOCALES[k], key="eval_locale")
    up = st.file_uploader("A single image, or a ZIP of images + labels.csv", type=["zip", "png", "jpg", "jpeg"],
                          key="eval_up")
    if up is None:
        st.markdown("ZIP layout: `images/` + `labels.csv` with columns "
                    "`id, image, company, date, address, total` (any field may be blank).")
        return None
    if up.name.lower().endswith(".zip"):
        dest = Path(session_tempdir()) / "user_dataset"
        records, messages = service.ingest_zip(up.getbuffer().tobytes(), dest, locale=locale)
        for m in messages:
            st.warning(m)
        if records:
            st.success(f"Loaded {len(records)} receipts.")
        return records
    tmp = Path(session_tempdir()) / up.name
    tmp.write_bytes(up.getbuffer())
    with st.expander("Enter the correct values (so the single image can be scored)", expanded=True):
        cols = st.columns(2)
        gold = {f: cols[i % 2].text_input(f, key=f"eval_gold_{f}") for i, f in enumerate(FIELDS)}
    return [service.make_record(tmp, locale=locale, gold=gold)]


def _run_batch(records, engine, model):
    n = len(records)
    if not service.is_vlm_engine(engine):
        est = n * (1.7 if engine == "paddleocr" else 0.9)
        st.info(f"Running {n} receipt(s) through {engine} + {model}. "
                f"Uncached images take ~1–2 min each on CPU (~{est:.0f} min total).")
    else:
        st.info(f"Running {n} receipt(s) through the OCR-free VLM. ~3–4 min each on CPU "
                f"(~{n * 3.5:.0f} min total).")
    progress = st.progress(0.0, text="starting…")
    done, total = {"n": 0}, n

    def log(msg):
        if str(msg).startswith("["):
            done["n"] += 1
            progress.progress(min(done["n"] / total, 1.0), text=f"{done['n']}/{total}  {msg}")

    try:
        with st.spinner("Loading the model…"):
            model_obj = get_vlm(service.VLM_MODEL) if service.is_vlm_engine(engine) else get_llm(model)
        run_dir = service.new_run_dir()
        run_jsonl, manifest_path = service.run_batch(records, engine, model_obj, run_dir, log=log)
        with st.spinner("Scoring and tagging…"):
            result = service.evaluate_run(run_dir, manifest_path)
        st.session_state["eval_result"] = result
        progress.progress(1.0, text="done")
    except Exception as exc:
        st.error(f"Evaluation failed: {type(exc).__name__}: {exc}")


def _show_eval_result(records, per_receipt, summaries, instances, counts):
    for engine, s in summaries.items():
        is_vlm = engine == "vlm"
        st.markdown(f"### Results — {'Qwen2.5-VL-3B (OCR-free)' if is_vlm else f'`{engine}`'}")
        c = st.columns(4)
        allf, ci = s.get("all_fields_normalized_acc"), s.get("all_fields_normalized_acc_ci95")
        c[0].metric("All fields correct", f"{allf}%" if allf is not None else "—",
                    help=f"95% CI {ci}" if ci else None)
        c[1].metric("Receipts", s["receipts"])
        c[2].metric("Errors", s["errors"])
        c[3].metric("Schema-valid JSON", f"{s['schema']['schema_valid_rate']}%")

        field_rows = []
        for f, x in s["fields"].items():
            row = {"field": f, "normalised acc %": x["normalized_acc"],
                   "95% CI": f"{x['normalized_acc_ci95']}" if x["normalized_acc_ci95"] else "",
                   "strict %": x["strict_acc"]}
            if not is_vlm:
                row.update({"in OCR %": x["in_ocr"], "OCR miss": x["ocr_miss"],
                            "LLM miss": x["llm_miss_given_in_ocr"]})
            field_rows.append(row)
        st.dataframe(pd.DataFrame(field_rows), hide_index=True, use_container_width=True)

    if any(e == "vlm" for e in summaries):
        st.caption("The OCR-free VLM has no OCR stage, so OCR-vs-LLM attribution and the "
                   "stage-based taxonomy below do not apply to it.")
    else:
        st.markdown("### Failure taxonomy")
        prim = counts.get("primary", {})
        if prim:
            st.dataframe(pd.DataFrame(prim).fillna(0).astype(int), use_container_width=True)
        else:
            st.caption("No failures tagged (every scored field was correct).")

    _show_receipt_explorer(per_receipt, instances)


def _show_receipt_explorer(per_receipt, instances):
    st.markdown("### Per-receipt explorer")
    inst_by_receipt = {}
    for i in instances:
        inst_by_receipt.setdefault((i["engine"], i["receipt_id"]), []).append(i)

    rows = []
    for engine, results in per_receipt.items():
        for r in results:
            wrong = [f for f, x in r["fields"].items() if not x["normalized"]]
            cats = sorted({i["primary"] for i in inst_by_receipt.get((engine, r["receipt_id"]), [])})
            rows.append({"engine": engine, "receipt": r["receipt_id"],
                         "all correct": "✅" if r["fields"] and not wrong else "❌",
                         "wrong fields": ", ".join(wrong), "failure categories": ", ".join(cats),
                         "error": r["error"] or ""})
    df = pd.DataFrame(rows)
    all_cats = sorted({c for r in rows for c in (r["failure categories"].split(", ") if r["failure categories"] else [])})
    chosen = st.multiselect("Filter by failure category", all_cats)
    if chosen:
        df = df[df["failure categories"].apply(lambda s: any(c in s for c in chosen))]
    st.dataframe(df, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ chrome: hero, nav, home
def hero(title, subtitle):
    st.markdown(f"## {title}")
    st.markdown(f'<p class="hero-sub">{subtitle}</p>', unsafe_allow_html=True)
    st.write("")


NAV = [("Overview", "📈"), ("Compare", "⚖️"), ("Browse", "🔎"),
       ("Extract", "🧪"), ("Live compare", "🏁"), ("Evaluate", "📊")]


def current_page():
    """The page is kept in the URL (?page=...) so a refresh stays put and the
    browser Back/Forward buttons move between pages."""
    valid = {name for name, _ in NAV}
    page = st.query_params.get("page", "Overview")
    return page if page in valid else "Overview"


def current_dataset():
    ds = st.query_params.get("ds", "SROIE")
    return ds if ds in dd.DATASETS else "SROIE"


def current_engine():
    eng = st.query_params.get("eng", "paddleocr")
    return eng if eng in dd.ENGINES else "paddleocr"


def go(page):
    st.query_params["page"] = page
    st.rerun()


def set_ds(ds):
    st.query_params["ds"] = ds
    st.rerun()


def set_eng(eng):
    st.query_params["eng"] = eng
    st.rerun()


def sidebar():
    with st.sidebar:
        st.markdown('<div class="logo"><div class="mark">F</div> Failure Taxonomy</div>',
                    unsafe_allow_html=True)
        st.markdown('<span class="badge">● Runs locally</span>', unsafe_allow_html=True)
        st.write("")

        st.markdown('<p class="nav-title">PAGES</p>', unsafe_allow_html=True)
        current = current_page()
        for name, icon in NAV:
            if st.button(f"{icon}  {name}", key=f"nav_{name}", use_container_width=True,
                         type="primary" if current == name else "secondary"):
                go(name)

        # Dataset + engine chips only matter on the dashboard pages
        if current in {"Overview", "Compare", "Browse"}:
            st.write("")
            st.markdown('<p class="nav-title">DATASET</p>', unsafe_allow_html=True)
            ds = current_dataset()
            c = st.columns(len(dd.DATASETS))
            for i, name in enumerate(dd.DATASETS):
                if c[i].button(name, key=f"ds_{name}", use_container_width=True,
                               type="primary" if ds == name else "secondary"):
                    set_ds(name)

            if current in {"Overview", "Compare"}:
                st.markdown('<p class="nav-title">OCR ENGINE</p>', unsafe_allow_html=True)
                eng = current_engine()
                c = st.columns(len(dd.ENGINES))
                for i, name in enumerate(dd.ENGINES):
                    if c[i].button(dd.ENGINE_LABELS[name], key=f"eng_{name}",
                                   use_container_width=True,
                                   type="primary" if eng == name else "secondary"):
                        set_eng(name)

        st.divider()
        st.caption("**Privacy:** the server binds to `localhost`, telemetry is off, and uploads are "
                   "processed in a temporary folder — nothing leaves this machine.")
        st.caption("BSc thesis · ELTE · models run on CPU (first load and the VLM are slow).")


def topnav():
    """A page navigation bar across the top of the content area. Mirrors the
    sidebar nav so pages stay reachable even when the sidebar is collapsed
    (e.g. on a narrow window, where the sidebar's expand control is hidden)."""
    current = current_page()
    cols = st.columns(len(NAV))
    for col, (name, icon) in zip(cols, NAV):
        if col.button(f"{icon} {name}", key=f"top_{name}", use_container_width=True,
                      type="primary" if current == name else "secondary"):
            go(name)

    # Dataset / engine selectors for the dashboard pages (also sidebar-independent)
    if current in {"Overview", "Compare", "Browse"}:
        ds = current_dataset()
        left, right = st.columns([1, 1])
        with left:
            cds = st.columns(len(dd.DATASETS) + 1)
            cds[0].caption("Dataset")
            for i, name in enumerate(dd.DATASETS, start=1):
                if cds[i].button(name, key=f"topds_{name}", use_container_width=True,
                                 type="primary" if ds == name else "secondary"):
                    set_ds(name)
        if current in {"Overview", "Compare"}:
            eng = current_engine()
            with right:
                ceng = st.columns(len(dd.ENGINES) + 1)
                ceng[0].caption("OCR engine")
                for i, name in enumerate(dd.ENGINES, start=1):
                    if ceng[i].button(dd.ENGINE_LABELS[name], key=f"topeng_{name}",
                                      use_container_width=True,
                                      type="primary" if eng == name else "secondary"):
                        set_eng(name)
    st.divider()


def _bar_html(fill_pct, model_segments=None):
    """Render a Langfuse/Zeno-style failure-rate bar — optionally stacked by model."""
    if model_segments:
        total = sum(model_segments.values()) or 1
        parts = []
        for model, n in model_segments.items():
            pct = 100 * n / total * (fill_pct / 100)
            color = _MODEL_COLORS.get(model, "var(--accent)")
            parts.append(f'<div class="seg" style="width:{pct:.2f}%;background:{color}"></div>')
        return ('<div class="stack">' + "".join(parts) +
                f'<div class="stack-rest" style="width:{max(0.0, 100 - fill_pct):.2f}%"></div></div>')
    return (f'<div class="track"><div class="fill" style="width:{fill_pct:.1f}%"></div></div>')


_MODEL_COLORS = {
    "Phi-3": "#2DD4BF",
    "Qwen2.5-3B": "#60A5FA",
    "Llama-3.2-3B": "#FBBF24",
    "Qwen2.5-VL-3B": "#C084FC",
}


def page_overview():
    ds = current_dataset()
    eng = current_engine()
    k = dd.overview_kpis(ds, eng)

    split_label = (f'full test split (n={k["n_per_cell"]})'
                   if k["split"] == "full_test" else f'{k["n_per_cell"]}-receipt subset')
    st.markdown(f"# Overview")
    st.markdown(f'<p class="hero-sub">{ds} · {dd.ENGINE_LABELS[eng]} · '
                f'{split_label} · prompt {k["prompt"]} · '
                f'{k["shots"]}-shot · {k["ci"]}</p>', unsafe_allow_html=True)
    st.write("")

    # KPI row — real numbers from the committed JSONs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Samples evaluated", f"{k['n_per_cell']}", f"{k['n_models']} models")
    c2.metric("Overall failure rate", f"{k['overall_rate']:.1f}%",
              f"{k['total_failures']} field failures")
    c3.metric("Failure categories", f"{k['n_categories']}",
              "OCR + LLM stages")
    if k["best"]:
        best_acc = k["best"]["all_fields_acc"]
        delta = (f"{best_acc:.0f}% all-fields acc" if best_acc is not None else "")
        c4.metric("Best model", k["best"]["model"], delta)

    st.write("")

    # Headline note — top-3 categories' share
    rows = dd.failure_rates_by_category(ds, eng)
    if rows and k["total_failures"]:
        top3_total = sum(r["total"] for r in rows[:3])
        share = 100 * top3_total / k["total_failures"]
        top_names = ", ".join(r["label"].lower() for r in rows[:3])
        st.markdown(f'<div class="note">The top three failure categories — <b>{top_names}</b> '
                    f'— account for <b>{share:.0f}%</b> of all errors across the {k["n_models"]} models.'
                    f'</div>', unsafe_allow_html=True)

    # Row 1: failure-rate bars + accuracy table
    left, right = st.columns([1.3, 1])
    with left, st.container(border=True):
        st.markdown("##### Failure rate by category")
        st.caption(f"Share of failures per category · colored by which model contributed · "
                   f"{dd.ENGINE_LABELS[eng]} on {ds}")
        if not rows:
            st.info("No failure counts for this dataset/engine combination.")
        else:
            max_total = max(r["total"] for r in rows) or 1
            html = ['<div class="bars-grid">']
            for r in rows:
                pct_of_max = 100 * r["total"] / max_total
                stage_tag = ("ocr" if r["stage"] == "OCR" else "llm")
                html.append(f'<div class="bname">{r["label"]} '
                            f'<span class="stage-tag {stage_tag}">{r["stage"]}</span></div>')
                html.append(_bar_html(pct_of_max, r["per_model"]))
                html.append(f'<div class="bpct">{r["total"]}</div>')
            html.append("</div>")
            st.markdown("".join(html), unsafe_allow_html=True)

            # Legend
            legend_items = "".join(
                f'<span><i style="background:{_MODEL_COLORS.get(m,"var(--accent)")}"></i>{m}</span>'
                for m in dd.models_for(ds, eng))
            st.markdown(f'<div class="engine-legend">{legend_items}</div>',
                        unsafe_allow_html=True)

    with right, st.container(border=True):
        st.markdown("##### Model accuracy")
        st.caption(f"All-fields and per-field match % · {ds} · {k['ci']}")
        table = dd.model_accuracy_table(ds)
        if table:
            fields = ["company", "date", "address", "total"] if ds == "SROIE" else ["total"]
            df_rows = []
            for row in table:
                r = {"Model": row["model"],
                     "All fields %": row["all_fields"],
                     "Schema %": row["schema_valid"]}
                for f in fields:
                    r[f"{f} %"] = row.get(f)
                df_rows.append(r)
            st.dataframe(pd.DataFrame(df_rows), hide_index=True, use_container_width=True)
        else:
            st.info("No accuracy data.")

    # Row 2: per-model failure totals
    st.write("")
    with st.container(border=True):
        st.markdown("##### Total field failures per model")
        st.caption(f"Lower is better · {dd.ENGINE_LABELS[eng]} on {ds}")
        if k["models"]:
            max_f = max(m["failures"] for m in k["models"]) or 1
            html = ['<div class="model-bars">']
            for m in k["models"]:
                pct = 100 * m["failures"] / max_f
                color = _MODEL_COLORS.get(m["model"], "var(--accent)")
                html.append(
                    f'<div class="mrow">'
                    f'  <div class="mname">{m["model"]}</div>'
                    f'  <div class="mtrack"><div class="mfill" '
                    f'       style="width:{pct:.1f}%;background:{color}"></div></div>'
                    f'  <div class="mpct">{m["failures"]} failures</div>'
                    f'</div>')
            html.append("</div>")
            st.markdown("".join(html), unsafe_allow_html=True)


def page_compare():
    ds = current_dataset()
    eng = current_engine()
    models = dd.models_for(ds, eng)

    st.markdown("# Compare models")
    st.markdown(f'<p class="hero-sub">Side-by-side failure profile on {ds} · '
                f'{dd.ENGINE_LABELS[eng]}</p>', unsafe_allow_html=True)
    st.write("")

    if len(models) < 2:
        st.info("Need at least two models with failure data for this dataset/engine combination.")
        return

    c1, c2 = st.columns(2)
    model_a = c1.selectbox("Model A", models, index=0, key="cmp_a")
    default_b = 1 if len(models) > 1 else 0
    model_b = c2.selectbox("Model B", models, index=default_b, key="cmp_b")
    if model_a == model_b:
        st.warning("Pick two different models to compare.")
        return

    c = dd.compare_models(ds, eng, model_a, model_b)

    # Delta KPI row
    k1, k2, k3 = st.columns(3)
    with k1, st.container(border=True):
        st.caption("ALL-FIELDS ACCURACY")
        a_acc, b_acc = c["a"]["acc"], c["b"]["acc"]
        if a_acc is not None and b_acc is not None:
            winner = "A" if a_acc > b_acc else "B"
            st.markdown(f'<div class="cmp-pair">'
                        f'<div class="side a">{a_acc:.0f}%</div>'
                        f'<div class="diff">{winner} +{abs(a_acc-b_acc):.0f} pp</div>'
                        f'<div class="side b">{b_acc:.0f}%</div></div>',
                        unsafe_allow_html=True)
    with k2, st.container(border=True):
        st.caption("TOTAL FIELD FAILURES")
        st.markdown(f'<div class="cmp-pair">'
                    f'<div class="side a">{c["a"]["failures"]}</div>'
                    f'<div class="diff">Δ {c["diff_failures"]:+d}</div>'
                    f'<div class="side b">{c["b"]["failures"]}</div></div>',
                    unsafe_allow_html=True)
    with k3, st.container(border=True):
        st.caption("SCHEMA-VALID OUTPUT")
        a_s = c["a"]["schema"]; b_s = c["b"]["schema"]
        if a_s is not None and b_s is not None:
            st.markdown(f'<div class="cmp-pair">'
                        f'<div class="side a">{a_s:.0f}%</div>'
                        f'<div class="diff">Δ {a_s - b_s:+.0f} pp</div>'
                        f'<div class="side b">{b_s:.0f}%</div></div>',
                        unsafe_allow_html=True)

    st.write("")

    # Grouped bar chart
    with st.container(border=True):
        st.markdown(f"##### Failures per category — {model_a} vs {model_b}")
        st.caption("Each category shows two bars. Smaller is better.")
        if not c["bars"]:
            st.info("No shared categories with failures.")
        else:
            max_v = max(max(b["a"], b["b"]) for b in c["bars"]) or 1
            html = ['<div class="grouped-grid">']
            for b in c["bars"]:
                html.append(f'<div class="gname">{b["label"]}</div>')
                html.append(
                    f'<div class="gpair">'
                    f'  <div class="gbar a"><div class="gfill" style="width:{100*b["a"]/max_v:.1f}%"></div></div>'
                    f'  <div class="gbar b"><div class="gfill" style="width:{100*b["b"]/max_v:.1f}%"></div></div>'
                    f'</div>')
                html.append(f'<div class="gvals"><span class="a">{b["a"]}</span>'
                            f'<span class="b">{b["b"]}</span></div>')
            html.append("</div>")
            st.markdown("".join(html), unsafe_allow_html=True)
            st.markdown(f'<div class="engine-legend">'
                        f'<span><i style="background:var(--c-a)"></i>{model_a}</span>'
                        f'<span><i style="background:var(--c-b)"></i>{model_b}</span></div>',
                        unsafe_allow_html=True)

    st.write("")

    # Wins / losses cards
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.markdown(f"##### {model_a} wins")
        st.caption(f"Categories where {model_a} has materially fewer failures")
        if c["wins_a"]:
            for w in c["wins_a"]:
                st.markdown(f'- **{w["label"]}** — {model_a} {w["a"]} vs {model_b} {w["b"]}  '
                            f'({w["b"] - w["a"]:+d} fewer)')
        else:
            st.caption("_No material wins._")
    with c2, st.container(border=True):
        st.markdown(f"##### {model_b} wins")
        st.caption(f"Categories where {model_b} has materially fewer failures")
        if c["wins_b"]:
            for w in c["wins_b"]:
                st.markdown(f'- **{w["label"]}** — {model_b} {w["b"]} vs {model_a} {w["a"]}  '
                            f'({w["a"] - w["b"]:+d} fewer)')
        else:
            st.caption("_No material wins._")


def page_browse():
    st.markdown("# Browse failures")
    st.markdown('<p class="hero-sub">Reviewed failure samples from the committed taxonomy '
                '(review_v1.csv) · 50 cases checked against the image by a human reviewer.</p>',
                unsafe_allow_html=True)
    st.write("")

    filters = dd.browse_filters()
    ds = current_dataset()

    c1, c2, c3 = st.columns(3)
    engine = c1.selectbox("Engine", ["(any)"] + filters["engines"], key="br_eng")
    model = c2.selectbox("Model", ["(any)"] + filters["models"], key="br_mod")
    category = c3.selectbox("Category", ["(any)"] + filters["categories"], key="br_cat")

    rows = dd.browse_failures(
        dataset=ds,
        engine=None if engine == "(any)" else engine,
        model=None if model == "(any)" else model,
        category=None if category == "(any)" else category,
    )

    st.caption(f"Showing {len(rows)} reviewed failure cases on {ds}.")
    st.write("")

    # OCR sub-kind breakdown — from the manual review only (the automatic tagger
    # keeps one value_not_in_ocr bucket and cannot split these apart).
    sub = dd.ocr_subkind_counts(ds)
    if sub:
        with st.container(border=True):
            st.markdown("##### OCR sub-kinds in the reviewed cases")
            st.caption("How the OCR-stage misses break down on " + ds +
                       ". From the 50-case manual review — these five sub-kinds are a "
                       "human refinement of value_not_in_ocr, not an automatic count.")
            max_c = max(r["count"] for r in sub) or 1
            html = ['<div class="model-bars">']
            for r in sub:
                pct = 100 * r["count"] / max_c
                html.append(
                    f'<div class="mrow">'
                    f'  <div class="mname">{r["label"]}</div>'
                    f'  <div class="mtrack"><div class="mfill" '
                    f'       style="width:{pct:.1f}%;background:#FBBF24"></div></div>'
                    f'  <div class="mpct">{r["count"]} case(s)</div>'
                    f'</div>')
            html.append("</div>")
            st.markdown("".join(html), unsafe_allow_html=True)
        st.write("")

    if not rows:
        st.info("No reviewed failures match the selected filters.")
        return

    # Grid of 3 per row
    for i in range(0, len(rows), 3):
        cols = st.columns(3)
        for col, r in zip(cols, rows[i:i + 3]):
            with col, st.container(border=True):
                stage = "OCR" if "value_not_in_ocr" in r.get("reviewed_category", "") else "LLM"
                tag_class = "tag" if stage == "LLM" else "tag warn"
                st.markdown(
                    f'<div class="sample-head">'
                    f'  <span class="pin">#{r.get("receipt_id","?")[:12]}</span>'
                    f'  <span class="{tag_class}">{stage}</span>'
                    f'</div>', unsafe_allow_html=True)
                st.markdown(f"**Field:** `{r.get('field','?')}` · "
                            f"**Engine:** {r.get('engine','?')} · "
                            f"**Model:** {r.get('model','?')}")
                st.markdown(f"**Category:** `{r.get('reviewed_category','?')}`")
                subk = (r.get("ocr_subkind") or "").strip()
                if stage == "OCR" and subk:
                    st.markdown(f"**OCR sub-kind:** `{subk}`")
                note = r.get("note") or "—"
                st.caption(note[:280] + ("…" if len(note) > 280 else ""))


def main():
    st.markdown(_CSS, unsafe_allow_html=True)
    sidebar()
    topnav()
    page = current_page()
    if page == "Overview":
        page_overview()
    elif page == "Compare":
        page_compare()
    elif page == "Browse":
        page_browse()
    elif page == "Extract":
        tab_extract()
    elif page == "Live compare":
        tab_compare()
    else:
        tab_evaluate()


main()
