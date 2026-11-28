"""
ChiralCode: Streamlit UI for inverse-aware symbolic regression with Gene
Expression Programming (GEP).

All setup (dataset, response and feature variables, inversible variables,
feature selection, data prep, hyperparameters, misc settings, Process Data
and Run controls) lives in the left sidebar. The main area holds the
Results, Equation Building and Report tabs. Results are frozen at the moment
a run starts: the run's config and dataset name are snapshotted into
session_state, and the Results/Report views read from that snapshot rather
than from whatever is currently dialed into the sidebar.

Run with: streamlit run app.py
"""
import io
import os
import threading
import time
import traceback

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import sympy

import data_pipeline
import equation_builder
import experiment_export
import fitness
import gep_core
import models
import report
from config import Config, FEATURE_SELECTION_METHODS

st.set_page_config(page_title="ChiralCode", layout="wide")

# "ChiralCode" wordmark. "Chiral" names the structural idea behind the
# tool: chirality is the property of a
# mirror-image structure that can't be superimposed on its original (the DNA
# double helix is itself a famous chiral -- right-handed -- molecule), which
# is the same relationship an evolved equation has to its own inverse: solve
# forward for the response, or "mirror" the same equation to solve backward
# for a feature. "Code" carries a double meaning: DNA's genetic code, and the
# equation/code the tool evolves. The double-headed arrows above/below the
# helix make the forward/backward idea literal rather than just implied by
# the name. Red strands (dominant) with purple rungs/arrowheads (accent).
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@700;800&display=swap');
    .cg-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.55rem 1.6rem;
        margin: 0 0 0.3rem 0;
        background: #1A0F14;
        border-radius: 30px 10px 30px 10px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
        width: fit-content;
    }
    .cg-dna {
        height: clamp(2.3rem, 4.4vw, 3rem);
        width: auto;
        flex-shrink: 0;
    }
    .cg-title {
        font-family: 'Poppins', 'Trebuchet MS', 'Segoe UI', Helvetica, Arial, sans-serif !important;
        font-weight: 800 !important;
        font-size: clamp(2.1rem, 4vw, 2.75rem) !important;
        letter-spacing: -0.01em;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.1 !important;
    }
    .cg-title .cg-chiral { color: #FF3355 !important; }
    .cg-title .cg-code { color: #B14EFF !important; }
    .cg-tagline {
        font-family: 'Poppins', 'Trebuchet MS', 'Segoe UI', Helvetica, Arial, sans-serif;
        font-size: 1.08rem;
        font-weight: 500;
        color: inherit;
        opacity: 0.88;
        margin: 0.1rem 0 0.6rem 0;
    }
    </style>
    <div class="cg-badge">
        <svg class="cg-dna" viewBox="0 0 28 58" fill="none" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <linearGradient id="cgRed" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0" stop-color="#FF4D6D"/>
                    <stop offset="1" stop-color="#C81E45"/>
                </linearGradient>
            </defs>
            <polygon points="14,0 10,5.5 18,5.5" fill="#B14EFF"/>
            <path d="M5,6 C5,14 23,14 23,21 C23,28 5,28 5,36 C5,44 23,44 23,52"
                  stroke="url(#cgRed)" stroke-width="2.5" stroke-linecap="round"/>
            <path d="M23,6 C23,14 5,14 5,21 C5,28 23,28 23,36 C23,44 5,44 5,52"
                  stroke="url(#cgRed)" stroke-width="2.5" stroke-linecap="round"/>
            <line x1="5" y1="6" x2="23" y2="6" stroke="#B14EFF" stroke-width="1.6" stroke-linecap="round" opacity="0.85"/>
            <line x1="5" y1="21" x2="23" y2="21" stroke="#B14EFF" stroke-width="1.6" stroke-linecap="round" opacity="0.85"/>
            <line x1="5" y1="36" x2="23" y2="36" stroke="#B14EFF" stroke-width="1.6" stroke-linecap="round" opacity="0.85"/>
            <line x1="5" y1="52" x2="23" y2="52" stroke="#B14EFF" stroke-width="1.6" stroke-linecap="round" opacity="0.85"/>
            <polygon points="14,58 10,52.5 18,52.5" fill="#B14EFF"/>
        </svg>
        <h1 class="cg-title">
            <span class="cg-chiral">Chiral</span><span class="cg-code">Code</span>
        </h1>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="cg-tagline">'
    "GEP equations that run both ways: solve forward to predict the response, "
    "or mirror the same equation to solve backward and recover a feature."
    "</p>",
    unsafe_allow_html=True,
)

DEFAULTS = Config()
SCALING_METHODS = ["None", "Z-Score", "Log-Scaling", "Linear-Scaling", "MinMax-Standard"]


# ---------------------------------------------------------------------------
# small parsing helpers for the comma-separated list fields (unchanged from app.py)
# ---------------------------------------------------------------------------

def parse_int_list(s):
    return [int(x.strip()) for x in s.split(",") if x.strip() != ""]


def parse_float_list(s):
    return [float(x.strip()) for x in s.split(",") if x.strip() != ""]


def parse_str_list(s):
    return [x.strip() for x in s.split(",") if x.strip() != ""]


def fmt_list(lst):
    return ", ".join(str(x) for x in lst)


def _paired_widgets(renderers):
    """Render a list of zero-arg widget-rendering callables two per row
    (side by side in half-width columns) instead of one per line, so a
    sidebar full of short fields (single numbers, short comma-lists, etc.)
    doesn't force each one to the full sidebar width and take a full row of
    vertical space. An odd one out at the end renders alone in the left
    column of its own row, at the same half width as everything else."""
    for i in range(0, len(renderers), 2):
        pair = renderers[i:i + 2]
        cols = st.columns(2)
        for col, render in zip(cols, pair):
            with col:
                render()


# ---------------------------------------------------------------------------
# cached raw-file access, for the data preview + live outlier-count preview
# shown before "Process data" is clicked. Cached on (file bytes, file name)
# so re-rendering the sidebar on every widget interaction doesn't re-parse
# the upload each time; a genuinely different upload (different bytes/name)
# still gets its own cache entry.
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _cached_raw_dataframe(file_bytes, file_name):
    buf = io.BytesIO(file_bytes)
    buf.name = file_name
    df = gep_core.read_any_table(buf)
    df.columns = data_pipeline.sanitize_names(list(df.columns))
    return df


def _raw_dataframe(uploaded_file):
    if uploaded_file is None:
        return None
    try:
        return _cached_raw_dataframe(uploaded_file.getvalue(), uploaded_file.name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Built-in sample datasets (app-only addition, no notebook equivalent) --
# bundled .xlsx files in sample_data/ (next to this file) that the user can
# pick from a dropdown instead of always having to upload their own file.
# `_load_sample_dataset` wraps the bundled file the exact same way
# `_cached_raw_dataframe` above already wraps a real upload's raw bytes
# (`io.BytesIO` + a manually-set `.name`) -- so the result is a drop-in,
# duck-type-compatible stand-in for whatever `st.file_uploader` returns.
# Every downstream consumer (`_raw_dataframe`, `gep_core.read_any_table`,
# `data_pipeline.process_data`) only ever reads `.getvalue()`/`.name` or
# treats it as a file-like object -- nothing else needs to change to support
# built-in datasets alongside real uploads.
# ---------------------------------------------------------------------------
SAMPLE_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_data")

UPLOAD_OWN_FILE = "Upload my own file..."

# Display label -> filename within SAMPLE_DATA_DIR. Keep in sync with
# whatever's actually copied into that folder.
SAMPLE_DATASETS = {
    "Synthetic deep beams (600 rows)": "synthetic_deep_beams.xlsx",
    "Synthetic slender beams (600 rows)": "synthetic_slender_beams.xlsx",
}


def _load_sample_dataset(filename):
    path = os.path.join(SAMPLE_DATA_DIR, filename)
    with open(path, "rb") as f:
        data = f.read()
    buf = io.BytesIO(data)
    buf.name = filename
    buf.size = len(data)  # real UploadedFile objects expose this too (see _autofill_columns)
    return buf


def _dataset_picker(label, side):
    """Renders one side's ("source"/"target") dataset choice -- a dropdown
    to pick either a bundled sample dataset (see SAMPLE_DATASETS) or "Upload
    my own file...", which then shows the original st.file_uploader. Returns
    a file-like object with a `.name` attribute either way (a real
    `UploadedFile`, or the sample-dataset BytesIO wrapper above), or None if
    nothing's picked yet.

    The file_uploader widget's own key is `{side}_file_upload`, not
    `{side}_file` -- Streamlit forbids programmatically assigning
    `st.session_state["{side}_file"]` in the same run a widget is *also*
    bound to that exact key. Keeping them distinct lets this function set
    `st.session_state["{side}_file"]` directly (to whichever file --
    uploaded or built-in -- is actually in effect) for the other code in
    this module that reads `st.session_state["source_file"]`/
    `["target_file"]` directly instead of taking it as a parameter.
    """
    options = [UPLOAD_OWN_FILE] + list(SAMPLE_DATASETS.keys())
    choice = st.selectbox("Dataset", options, key=f"{side}_dataset_choice")
    if choice == UPLOAD_OWN_FILE:
        resolved = st.file_uploader("Upload dataset (.xlsx/.xls/.csv)", type=["xlsx", "xls", "csv"],
                                     key=f"{side}_file_upload")
    else:
        resolved = _load_sample_dataset(SAMPLE_DATASETS[choice])
    st.session_state[f"{side}_file"] = resolved
    return resolved


def _response_column(df):
    """Last numeric column, matching `data_pipeline._read_and_select`'s own
    response-column convention -- so the live outlier preview always asks
    the same question process_data will actually answer."""
    if df is None:
        return None
    numeric_cols = list(df.select_dtypes(include=["float64", "int64"]).columns)
    return numeric_cols[-1] if numeric_cols else None


# ---------------------------------------------------------------------------
# auto-fill feature/response names from an uploaded file's own columns
# ---------------------------------------------------------------------------

def _autofill_columns(label, uploaded_file, candidates_key, decision_prefix):
    """On a genuinely new file upload (by name+size): detect its non-numeric
    columns as one-hot-encoding candidates (`candidates_key`) and clear any
    stale per-column OHE decisions for this side (`decision_prefix`), so the
    checkbox defaults in `_render_dataset_section` (currently: always
    unchecked) are recomputed fresh rather than carrying over a previous
    file's choices under coincidentally-matching column names.
    Response/feature-variable selection itself is handled separately,
    directly off the file's numeric columns, by `_feature_state`/
    `_render_response_features_section` -- there's no separate text field to
    pre-fill for those anymore."""
    id_key = f"_{label}_file_id"
    if uploaded_file is None:
        return
    file_id = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get(id_key) == file_id:
        return
    st.session_state[id_key] = file_id
    try:
        numeric, non_numeric = data_pipeline.detect_all_columns(uploaded_file)
    except Exception as e:
        st.warning(f"Could not auto-detect columns from the uploaded file: {e}")
        return
    if len(numeric) < 2:
        st.warning(f"File has only {len(numeric)} numeric column(s); need at least 2 "
                   f"(a response + at least one feature).")
        return
    for k in list(st.session_state.keys()):
        if k.startswith(decision_prefix):
            del st.session_state[k]
    st.session_state[candidates_key] = non_numeric
    changed = [(raw, safe) for raw, safe in numeric if raw != safe]
    # Collapsed by default -- this is just a load confirmation, not something
    # that needs to stay open and take up sidebar space every rerun.
    summary = f"Loaded file — {len(numeric)} numeric column(s) found"
    summary += f", {len(non_numeric)} non-numeric column(s) found." if non_numeric else "."
    with st.expander(summary, expanded=False):
        if changed:
            st.caption("Renamed to valid identifiers: " + ", ".join(f"'{r}' → '{s}'" for r, s in changed))
        else:
            st.caption("All column names were already valid identifiers -- nothing renamed.")
        if non_numeric:
            st.caption(f"{len(non_numeric)} non-numeric column(s) found — see the one-hot-encoding choices below.")


def _ohe_extra_selection(candidates, decision_prefix):
    """Read back the per-column one-hot-encode checkboxes rendered in
    `_render_dataset_section` into the plain list of column names
    `Config.S_ohe_extra`/`T_ohe_extra` expects. Falls back to the same
    default (unchecked) used when first rendering the widget, in case this
    is read before that widget has ever been drawn in this rerun."""
    kept = []
    for _, safe, n in candidates:
        if st.session_state.get(f"{decision_prefix}{safe}", False):
            kept.append(safe)
    return kept


def _feature_state(label, uploaded_file):
    """Derive (all_numeric_features, response_name, selected_features)
    straight from the uploaded file's own numeric columns and the
    "Response & Feature Variables" widgets
    (`cfg_{label}_response`/`cfg_{label}_features_selected`) -- this is what
    replaced the old free-text S_variable_names1/SRN fields. `label` is
    always "S" (single-dataset app), kept as a parameter only because it
    also keys the per-widget session_state names above.

    - `all_numeric_features`: every numeric column except the chosen
      response, in file order -- always the *complete* set, because
      `data_pipeline._read_and_select` structurally keeps every numeric
      column; `S_variable_names1` must name all of them (see
      `build_config_from_ui`) or `process_data` raises a column-count
      mismatch.
    - `response_name`: the column chosen as the response (falls back to the
      file's last numeric column if unset/stale).
    - `selected_features`: the subset of `all_numeric_features` the user
      left checked in the "feature variables" multiselect. Features the
      user *unchecked* are not removed from `all_numeric_features` (can't
      be, per above) -- `build_config_from_ui` instead folds them into
      `S_drop_features`, the existing manual-drop mechanism
      `data_pipeline.select_features` already applies as a post-processing
      step.

    Falls back to `Config`'s own defaults if no file is uploaded yet, or the
    file has fewer than 2 numeric columns.
    """
    defaults_vars = DEFAULTS.S_variable_names1
    defaults_resp = DEFAULTS.SRN[0] if DEFAULTS.SRN else ""
    df_raw = _raw_dataframe(uploaded_file)
    if df_raw is None:
        return list(defaults_vars), defaults_resp, list(defaults_vars)
    numeric_cols = list(df_raw.select_dtypes(include=["float64", "int64"]).columns)
    if len(numeric_cols) < 2:
        return list(defaults_vars), defaults_resp, list(defaults_vars)
    response_key, features_key = f"cfg_{label}_response", f"cfg_{label}_features_selected"
    response = st.session_state.get(response_key)
    if response not in numeric_cols:
        response = numeric_cols[-1]
    all_features = [c for c in numeric_cols if c != response]
    selected = [c for c in st.session_state.get(features_key, all_features) if c in all_features]
    if not selected:
        selected = all_features
    return all_features, response, selected


# ---------------------------------------------------------------------------
# background run handle: a plain object mutated by a worker thread and
# polled by the main Streamlit script on rerun (unchanged from app.py).
# ---------------------------------------------------------------------------

class RunHandle:
    def __init__(self, model_name):
        self.model_name = model_name
        self.stop_event = threading.Event()
        self.progress = (0, 1, "starting...")
        self.log_lines = []
        self.results = {}
        self.error = None
        self.done = False
        self.stage_index = 1
        self.stage_total = 1
        self.stage_name = model_name

    def log(self, msg):
        self.log_lines.append(msg)
        if len(self.log_lines) > 500:
            del self.log_lines[:-500]

    def progress_cb(self, current, total, message):
        self.progress = (current, total, message)

    def set_stage(self, index, total, name):
        self.stage_index = index
        self.stage_total = total
        self.stage_name = name
        self.progress = (0, 1, "starting...")


def _run_worker(handle, job_fn):
    try:
        job_fn(handle)
    except models.RunCancelled:
        handle.error = "Cancelled by user."
    except Exception as e:
        handle.error = f"{type(e).__name__}: {e}"
        handle.log(traceback.format_exc())
    finally:
        handle.done = True


def start_run(model_name, job_fn):
    handle = RunHandle(model_name)
    st.session_state.run_handle = handle
    thread = threading.Thread(target=_run_worker, args=(handle, job_fn), daemon=True)
    thread.start()


def _freeze_run(cfg, source_name, target_name):
    """Snapshot the cfg + display names actually used for a run, at the
    moment that run starts -- see this module's docstring on frozen results.
    The Report tab and each model's per-result report expander read these
    instead of calling build_config_from_ui() fresh."""
    st.session_state.last_run_cfg = cfg
    st.session_state.last_run_source_name = source_name
    st.session_state.last_run_target_name = target_name


def _attach_runtime_s(result, elapsed):
    """Paper-experiment export fork addition: wall-clock timing for the
    *whole* `run_source_model(...)` call (every grid cell / kfold seed /
    repeat it ran, not just the winning one), attached directly onto the
    result dict so `experiment_export.build_run_summary` can read it off
    `result` without needing a separate return channel threaded through
    `models.py`. `per_generation` is a coarse estimate -- total time divided
    by just the *winning* grid cell's generation count (`result["grid"]
    ["gen"][result["o_best"]]`), not a true per-generation measurement
    (that would need instrumenting `gep_core.gep_simple` itself, out of
    scope for "just capture what we need" -- see the scoping discussion
    this feature was built from). `None` if the winning cell's generation
    count is somehow 0/missing.
    """
    try:
        gens = result["grid"]["gen"][result["o_best"]]
        per_gen = elapsed / gens if gens else None
    except (KeyError, IndexError, ZeroDivisionError, TypeError):
        per_gen = None
    result["runtime_s"] = {"total": elapsed, "per_generation": per_gen}
    return result


def _job_source(cfg, ctx):
    def job(handle):
        t0 = time.time()
        handle.results["source"] = models.run_source_model(
            cfg, ctx, progress_cb=handle.progress_cb, stop_event=handle.stop_event, log=handle.log)
        _attach_runtime_s(handle.results["source"], time.time() - t0)
    return job



# ---------------------------------------------------------------------------
# session state init
# ---------------------------------------------------------------------------

for key, val in {
    "ctx": None, "source_result": None, "target_result": None, "transfer_result": None,
    "run_handle": None, "process_log": [], "process_error": None, "exploration_figs": None,
    "_source_ohe_candidates": [],
    "last_run_cfg": None, "last_run_source_name": None, "last_run_target_name": None,
    # Paper-experiment export fork addition (no notebook/upstream
    # equivalent): the raw bw/d/fy columns, captured right after
    # `process_data()` and before `select_features()` drops them from the
    # GEP feature pool -- see `experiment_export.capture_bw_d_fy_snapshot`
    # and the "8. Process Data" button handler below. `None` when the
    # dataset doesn't have those exact column names, or before any data has
    # been processed yet. Wall-clock timing for a Source Model run is
    # attached directly onto that run's own result dict (see
    # `_attach_runtime_s`), not kept as a separate session_state key.
    "bw_d_fy_snapshot": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ---------------------------------------------------------------------------
# sidebar sections
# ---------------------------------------------------------------------------

def _render_dataset_section():
    st.subheader("1. Datasets")
    source_file = _dataset_picker("Source", "source")

    _autofill_columns("source", source_file, "_source_ohe_candidates", "cfg_ohe_decision_source_")

    for label, uploaded_file, candidates_key, decision_prefix in [
        ("Source", source_file, "_source_ohe_candidates", "cfg_ohe_decision_source_"),
    ]:
        if uploaded_file is None:
            continue
        df_raw = _raw_dataframe(uploaded_file)
        if df_raw is not None:
            st.caption(f"Preview — {df_raw.shape[0]} rows x {df_raw.shape[1]} columns")
            st.dataframe(df_raw.head(10), use_container_width=True, height=200)
        candidates = st.session_state.get(candidates_key, [])
        # One dropdown per side, each holding one checkbox per non-numeric
        # column (checked = one-hot encode, unchecked = drop) -- rather than
        # a flat list of per-column selectboxes directly on the page.
        with st.expander(f"One-Hot Encoding ({len(candidates)} non-numeric column(s))",
                         expanded=False):
            if not candidates:
                st.caption("No non-numeric columns detected in this file (or none uploaded yet).")
            else:
                st.caption("Checked = one-hot encode, unchecked = drop the column entirely. All columns default "
                           f"to unchecked -- opt in the ones you actually want encoded. (Columns with many "
                           f"distinct values, shown in parentheses, are often an ID/free-text column rather than "
                           f"a useful category -- worth checking before opting in.)")
                bcol1, bcol2 = st.columns(2)
                with bcol1:
                    if st.button("Check all", key=f"checkall_{decision_prefix}", use_container_width=True):
                        for _, safe, n in candidates:
                            st.session_state[f"{decision_prefix}{safe}"] = True
                with bcol2:
                    if st.button("Uncheck all", key=f"uncheckall_{decision_prefix}", use_container_width=True):
                        for _, safe, n in candidates:
                            st.session_state[f"{decision_prefix}{safe}"] = False
                for _, safe, n in candidates:
                    key = f"{decision_prefix}{safe}"
                    st.session_state.setdefault(key, False)
                    st.checkbox(f"{safe} ({n} unique value{'s' if n != 1 else ''})", key=key)

    with st.expander("Advanced: other file settings", expanded=False):
        st.text_input("Mark existing numeric feature(s) as categorical (S_OHE, optional)",
                      value=fmt_list(DEFAULTS.S_OHE), key="cfg_S_OHE")
        st.text_input("Run/Execution ID", value=DEFAULTS.test_id_rec, key="cfg_test_id_rec")
        st.checkbox("Start a new results CSV (overwrite instead of append)", value=DEFAULTS.rec_new, key="cfg_rec_new")
        st.checkbox("Record results to CSV", value=DEFAULTS.rec_res, key="cfg_rec_res")
        st.text_input("Results directory", value=DEFAULTS.results_dir, key="cfg_results_dir")

    return source_file


def _render_response_features_section(source_file):
    """"2. Response & Feature Variables" -- laid out like
    gep_feature_discovery's own section of the same name: a response-variable
    selectbox next to a feature-variables multiselect, operating directly on
    the file's own numeric columns instead of the old comma-separated
    S_variable_names1 + SRN text fields. This is now the *only* place a
    feature gets manually dropped (the old separate "Drop feature(s)"
    control in Feature Selection was removed as redundant with unchecking a
    feature here). See `_feature_state`'s docstring for how an unchecked
    feature here actually gets dropped (folded into `S_drop_features` by
    `build_config_from_ui`, since `data_pipeline._read_and_select` always
    keeps every numeric column structurally)."""
    st.subheader("2. Response & Feature Variables")
    for label, side, uploaded_file in [("Source", "S", source_file)]:
        df_raw = _raw_dataframe(uploaded_file)
        if df_raw is None:
            st.caption("Upload a file above to choose its response/feature variables.")
            continue
        numeric_cols = list(df_raw.select_dtypes(include=["float64", "int64"]).columns)
        if len(numeric_cols) < 2:
            st.warning("The file needs at least 2 numeric columns (1 response + 1 feature).")
            continue
        response_key, features_key = f"cfg_{side}_response", f"cfg_{side}_features_selected"
        st.session_state.setdefault(response_key, numeric_cols[-1])
        if st.session_state[response_key] not in numeric_cols:
            st.session_state[response_key] = numeric_cols[-1]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.selectbox("Response variable", numeric_cols,
                        index=numeric_cols.index(st.session_state[response_key]), key=response_key)
        feature_candidates = [c for c in numeric_cols if c != st.session_state[response_key]]
        with c2:
            st.session_state.setdefault(features_key, list(feature_candidates))
            pruned = [c for c in st.session_state[features_key] if c in feature_candidates]
            st.session_state[features_key] = pruned if pruned else list(feature_candidates)
            st.multiselect("Feature variables", feature_candidates, key=features_key)
        unchecked = [c for c in feature_candidates if c not in st.session_state[features_key]]
        if unchecked:
            st.caption(f"Unchecked (will be dropped from the feature set): {', '.join(unchecked)}")

        # Inverse-problem fork only (no upstream/notebook equivalent): which
        # of this side's *currently kept* features should the evolved
        # equation also be solvable for, given the response and the other
        # features -- not just usable to predict the response forward. Must
        # stay a subset of the checked feature set above, so prune on every
        # rerun the same way the feature multiselect itself does (a feature
        # that gets unchecked, or dropped because the response changed,
        # can't linger here as a stale selection).
        inversible_key = f"cfg_{side}_inversible_vars"
        kept_features = list(st.session_state[features_key])
        st.session_state.setdefault(inversible_key, [])
        st.session_state[inversible_key] = [c for c in st.session_state[inversible_key] if c in kept_features]
        st.multiselect("Inversible variable(s)", kept_features, key=inversible_key,
                       help="Feature(s) the evolved equation should also be solvable for (given the "
                            "response + the other features), in addition to predicting the response forward.")

    st.number_input(
        "Inverse loss weight (λ)", min_value=0.0, value=1.0, step=0.1, format="%.2f",
        key="cfg_inverse_loss_weight",
        help="Weight on the (normalized) inverse-error term(s) added to the forward error in the fitness: "
             "fitness = forward_error + λ · mean(normalized inverse errors). 0 disables the inverse term "
             "entirely, giving ordinary forward-only fitness.")

    # Inverse-problem fork only: which training-time inverse-loss
    # implementation to use (see fitness.build_inverse_spec's docstring for
    # the full tradeoffs). Does not affect reporting (the Results UI/report's
    # equation display and recovered-value metrics always use the exact
    # symbolic solve) -- this only changes what drives GA selection.
    st.radio(
        "Inverse loss method", ["recovery", "sensitivity"], key="cfg_inverse_loss_method",
        horizontal=True,
        help="**recovery**: symbolically solve the equation for each inversible variable and score the "
             "oracle-best-root recovered value's error (exact, but expensive -- pays a SymPy solve at every "
             "fitness evaluation -- and can still score an equation as 'fine' when a variable has almost no real "
             "influence on the response, if that variable's natural scale is tiny relative to the forward fit's "
             "residual noise).  \n**sensitivity**: skip solving during training entirely -- estimate each "
             "variable's lever-arm on the response via one cheap finite-difference nudge through the compiled "
             "equation (no SymPy), and approximate the implied recovery error from that. Directly targets a weak "
             "lever-arm (the actual failure mode above) and is much cheaper, at the cost of being a "
             "local-linear approximation rather than an exact solve. Reporting is unaffected either way.")

    # Inverse-problem fork only: a second, numeric gate on top of the hard
    # "appears exactly once" structural constraint (always on, not a
    # toggle -- see models.py's _select_from_populations). Added after a
    # real validation run found a structurally-eligible equation whose
    # "recovered" value for an inversible variable was actually driven by
    # an unrelated confound in the data (e.g. bigger examples tending to
    # have a bigger value of that variable, for reasons unrelated to the
    # response), not by a genuine dependence on the response. Off by
    # default so existing runs are unaffected until turned on.
    st.checkbox(
        "Inverse quality gate (conditioning ratio + response-shuffle check)",
        value=DEFAULTS.inverse_quality_gate_enabled, key="cfg_inverse_quality_gate_enabled",
        help="On top of requiring the inversible variable to appear exactly once, also require (per variable): "
             "(1) a conditioning ratio (forward MAE / (median sensitivity x variable's std)) at or below the "
             "threshold below -- near 1 is healthy, large means the equation's lever-arm on this variable is "
             "weak relative to the forward fit's own noise; and (2) a response-shuffle test -- recomputing the "
             "recovery with the response permuted across rows must be meaningfully worse than the real recovery, "
             "or the equation isn't actually using the response to invert. Both catch an equation that "
             "technically satisfies 'exactly once' by burying the variable in a near-singular, functionally "
             "inert term. If no individual passes both checks, falls back to the structural-only selection "
             "(same fallback philosophy as the 'exactly once' constraint itself).")
    _paired_widgets([
        lambda: st.number_input(
            "Max conditioning ratio", min_value=0.0, value=DEFAULTS.inverse_quality_max_conditioning_ratio,
            step=1.0, format="%.2f", key="cfg_inverse_quality_max_conditioning_ratio",
            help="Upper bound on forward MAE / (median sensitivity x variable's std) -- near 1 is healthy; an "
                 "individual whose ratio for any inversible variable exceeds this is rejected by the quality "
                 "gate. Only used when the quality gate above is on."),
        lambda: st.number_input(
            "Min shuffle improvement", min_value=0.0, max_value=1.0,
            value=DEFAULTS.inverse_quality_min_shuffle_improvement, step=0.05, format="%.2f",
            key="cfg_inverse_quality_min_shuffle_improvement",
            help="Required fractional improvement of the real recovery's mean absolute error over the "
                 "response-shuffled recovery's (e.g. 0.1 = real error must be at least 10% lower). An "
                 "individual that doesn't clear this for any inversible variable is rejected by the quality "
                 "gate. Only used when the quality gate above is on."),
    ])


def _render_feature_selection_section():
    st.subheader("3. Feature Selection")
    st.caption("Automatically keep only the top N feature(s) by importance. (Manually dropping a feature outright "
               "now lives in \"2. Response & Feature Variables\" above -- just uncheck it there.) Automatic "
               "selection uses only the training+validation split (never the held-out test set). "
               "Re-run *Process data* after changing any of this for it to take effect.")
    _paired_widgets([
        lambda: st.selectbox("Auto-select top N by", FEATURE_SELECTION_METHODS,
                             key="cfg_S_feature_selection_method"),
        lambda: st.number_input("Top N (0 = keep all)", min_value=0, step=1, value=0,
                                key="cfg_S_feature_selection_top_n"),
    ])


def _render_data_prep_section(source_file):
    st.subheader("4. Data Prep")
    _paired_widgets([
        lambda: st.selectbox("Feature scaling method (Meth)", SCALING_METHODS,
                             index=SCALING_METHODS.index(DEFAULTS.Meth), key="cfg_Meth"),
        lambda: st.checkbox("drop_outlier (fidelity-only — no effect)",
                            value=DEFAULTS.drop_outlier, key="cfg_drop_outlier"),
    ])
    _paired_widgets([
        lambda: st.text_input("K-fold seeds (kfold_seeds)", value=fmt_list(DEFAULTS.kfold_seeds),
                              key="cfg_kfold_seeds"),
        lambda: st.text_input("K-fold seeds, source (kfold_seeds_S — unused)",
                              value=fmt_list(DEFAULTS.kfold_seeds_S), key="cfg_kfold_seeds_S"),
    ])

    st.markdown("**Outlier detection (response column, z-score)** — a real, working feature, distinct from the "
                "dead `drop_outlier` checkbox above (notebook-fidelity only, no effect). Flags rows where "
                "`|value - mean| > threshold * std` on the response column; optionally drops them "
                "before the train/val/test split.")
    label, uploaded_file, drop_key, zscore_key, default_drop, default_z = (
        "Source", source_file, "cfg_S_drop_outliers", "cfg_S_outlier_zscore",
        DEFAULTS.S_drop_outliers, DEFAULTS.S_outlier_zscore)
    _paired_widgets([
        lambda: st.checkbox("Drop outliers", value=default_drop, key=drop_key),
        lambda: st.slider("Outlier z-score threshold", min_value=1.0, max_value=6.0, value=default_z,
                          step=0.1, key=zscore_key),
    ])
    df_raw = _raw_dataframe(uploaded_file)
    resp_col = _response_column(df_raw)
    if df_raw is not None and resp_col is not None:
        mask = data_pipeline.detect_outliers(df_raw[resp_col].to_numpy(), st.session_state[zscore_key])
        n_flagged = int(mask.sum())
        st.caption(f"{n_flagged} / {len(mask)} row(s) ({100.0 * n_flagged / len(mask):.1f}%) "
                   f"flagged on response '{resp_col}' at this threshold.")
    else:
        st.caption(f"Upload a file above to preview the flagged-row count.")

    st.markdown("**Data split**")
    _paired_widgets([
        lambda: st.number_input("Train+Val % of data", min_value=0.0, max_value=1.0,
                                value=DEFAULTS.train_pct_s, step=0.01, format="%.2f", key="cfg_train_pct_s"),
        lambda: st.number_input("Validation % of that train+val chunk", min_value=0.0, max_value=1.0,
                                value=DEFAULTS.val_pct_s, step=0.01, format="%.2f", key="cfg_val_pct_s"),
    ])
    tps, vps = st.session_state["cfg_train_pct_s"], st.session_state["cfg_val_pct_s"]
    st.caption(f"→ Test {100 * (1 - tps):.0f}% / Train {100 * tps * (1 - vps):.0f}% / Val {100 * tps * vps:.0f}%")
    st.caption("Random splits use only kfold_seeds[0] (faithful to the source notebook); outlier dropping above "
               "happens before this split, so these percentages describe the already-cleaned data.")


def _render_hyperparameters_section():
    st.subheader("5. Hyperparameters (grid search)")
    st.caption("Every list field below accepts a comma-separated list. The app runs the full nested grid search "
               "across all combinations.")
    _paired_widgets([
        lambda: st.text_input("Head lengths (h_range)", value=fmt_list(DEFAULTS.h_range), key="cfg_h_range"),
        lambda: st.text_input("Gene counts (gene_range)", value=fmt_list(DEFAULTS.gene_range), key="cfg_gene_range"),
        lambda: st.text_input("Tournament sizes (tourn_range)", value=fmt_list(DEFAULTS.tourn_range), key="cfg_tourn_range"),
        lambda: st.text_input("Population sizes (pop_range)", value=fmt_list(DEFAULTS.pop_range), key="cfg_pop_range"),
        lambda: st.text_input("Generations (gen_range_s)", value=fmt_list(DEFAULTS.gen_range_s), key="cfg_gen_range_s"),
    ])
    _paired_widgets([
        lambda: st.number_input("RNC array length (r_in)", value=DEFAULTS.r_in, step=1, key="cfg_r_in"),
        lambda: st.number_input("Elite champions kept (champs_in)", value=DEFAULTS.champs_in, step=1, key="cfg_champs_in"),
        lambda: st.number_input("Forced-mutation generations (mut_gen)", value=DEFAULTS.mut_gen, step=1, key="cfg_mut_gen"),
    ])
    st.number_input("Repeats per grid cell (Val)", value=DEFAULTS.Val, step=1, key="cfg_Val",
                     help="Averages multiple stochastic GEP runs within one hyperparameter grid cell.")
    st.multiselect("Fitness functions", list(fitness.SOURCE_FITNESS.keys()),
                   default=DEFAULTS.fitness_names, key="cfg_fitness_names")

    st.markdown("**Linkers** — one per entry in *Gene counts (gene_range)* above, paired by position.")
    try:
        gene_range_preview = parse_int_list(st.session_state.get("cfg_gene_range", fmt_list(DEFAULTS.gene_range)))
    except ValueError:
        gene_range_preview = []
    link_names = []
    for idx, g in enumerate(gene_range_preview):
        valid = [name for name, (_, arity) in gep_core.LINKERS.items() if arity == g]
        options = valid if valid else list(gep_core.LINKERS.keys())
        default_name = DEFAULTS.link_names[0] if idx == 0 and DEFAULTS.link_names else options[0]
        default_idx = options.index(default_name) if default_name in options else 0
        sel = st.selectbox(f"gene_range[{idx}] = {g} genes", options, index=default_idx, key=f"cfg_link_{idx}")
        link_names.append(sel)
        if not valid:
            st.warning(f"No linker with arity {g} exists; pick one anyway or change the gene count.")
    st.session_state["_resolved_link_names"] = link_names


def _render_model_settings_section():
    st.subheader("6. Model Settings")
    piml_options = ["Default", "Beam", "Column"]
    st.selectbox("PIML mode", piml_options, index=piml_options.index(DEFAULTS.PIML), key="cfg_PIML")
    st.caption("'Beam'/'Column' are broken in the source notebook (undefined `phys_train`) — kept for transparency.")

    score_options = ["R2", "MAE", "MSE"]
    st.selectbox("Trans_type (selection score used to pick the final individual)", score_options,
                 index=score_options.index(DEFAULTS.Trans_type), key="cfg_Trans_type")


def _render_misc_section():
    st.subheader("7. Misc")
    # Locked to True for now (inverse-problem fork only): the pow/pow_3/sqrt
    # primitives make an individual's equation much harder (or impossible in
    # closed form) to solve for an inversible variable, so while we're
    # building inverse-aware fitness we restrict the primitive set to
    # +, -, *, protected / unconditionally. Force the stored value every
    # render (not just the widget default) so a session_state value loaded
    # from an older run/config can't silently re-enable the richer set.
    st.session_state["cfg_simp"] = True
    _paired_widgets([
        lambda: st.checkbox("simp (simplified primitive set: +, -, *, protected /) — locked on for now",
                            value=True, key="cfg_simp", disabled=True),
        lambda: st.checkbox("Feature_encoding (target-mean encode one-hot groups)",
                            value=DEFAULTS.Feature_encoding, key="cfg_Feature_encoding"),
        lambda: st.number_input("Confidence interval z-score (CI_z)", value=DEFAULTS.CI_z, step=0.01,
                                format="%.2f", key="cfg_CI_z"),
        lambda: st.checkbox("units (fidelity-only — no effect)", value=DEFAULTS.units, key="cfg_units"),
        lambda: st.checkbox("conf (fidelity-only — CI always computed)", value=DEFAULTS.conf, key="cfg_conf"),
        lambda: st.checkbox("data_graph (show target exploration plots in Results)",
                            value=DEFAULTS.data_graph, key="cfg_data_graph"),
    ])
    st.caption("Val_eval, rounding, kft, Kft, pop_auto=True and PIML='Beam'/'Column' are dead/broken in the source "
               "notebook itself and are not exposed here — see config.py's module docstring.")
    st.caption("`simp` is locked on while inverse-problem support is being built: evolved equations need to stay "
               "solvable in closed form for the inversible variable(s) picked in section 2, and pow/pow_3/sqrt make "
               "that much harder (often impossible in closed form). We'll revisit relaxing this once inverse-aware "
               "fitness is working.")


def build_config_from_ui():
    s = st.session_state
    source_candidates = s.get("_source_ohe_candidates", [])
    s_ohe_extra = _ohe_extra_selection(source_candidates, "cfg_ohe_decision_source_")

    # Response/feature variables now come from the "Response & Feature
    # Variables" section (`_feature_state`) instead of a free-text field.
    # `all_features` must be used in full (in file order) for
    # S_variable_names1 -- `data_pipeline._read_and_select` structurally
    # keeps every numeric column regardless of what's checked in the
    # feature multiselect, so the name list must account for all of them or
    # `process_data` raises a column-count mismatch. Features left
    # *unchecked* don't get removed from that positional list -- instead
    # they become S_drop_features below (the dedicated "Drop feature(s)"
    # control in Feature Selection was removed since it was redundant with
    # unchecking a feature here), which `data_pipeline.select_features`
    # applies as a post-processing step.
    s_all_features, s_response, s_selected = _feature_state("S", s.get("source_file"))
    s_drop_features = [c for c in s_all_features if c not in s_selected]

    return Config(
        test_id_rec=s.get("cfg_test_id_rec", DEFAULTS.test_id_rec), rec_new=s.get("cfg_rec_new", DEFAULTS.rec_new),
        rec_res=s.get("cfg_rec_res", DEFAULTS.rec_res),
        results_dir=s.get("cfg_results_dir") or DEFAULTS.results_dir,
        S_variable_names1=list(s_all_features) + s_ohe_extra,
        SRN=[s_response] if s_response else list(DEFAULTS.SRN),
        S_OHE=parse_str_list(s.get("cfg_S_OHE", fmt_list(DEFAULTS.S_OHE))),
        S_ohe_extra=s_ohe_extra,
        S_drop_features=s_drop_features,
        S_feature_selection_method=s.get("cfg_S_feature_selection_method", DEFAULTS.S_feature_selection_method),
        S_feature_selection_top_n=int(s.get("cfg_S_feature_selection_top_n", 0) or 0),
        # Inverse-problem fork only -- see config.py's field docstring.
        # Re-intersected with the actually-kept features here (not just
        # trusted from session_state) for the same reason S_drop_features
        # above is derived fresh rather than read back verbatim:
        # build_config_from_ui is the single source of truth for a *valid*
        # Config, independent of whatever the widgets happened to leave in
        # session_state.
        S_inversible_vars=[c for c in s.get("cfg_S_inversible_vars", []) if c in s_selected],
        inverse_loss_weight=float(s.get("cfg_inverse_loss_weight", DEFAULTS.inverse_loss_weight)),
        inverse_loss_method=s.get("cfg_inverse_loss_method", DEFAULTS.inverse_loss_method),
        inverse_quality_gate_enabled=s.get("cfg_inverse_quality_gate_enabled", DEFAULTS.inverse_quality_gate_enabled),
        inverse_quality_max_conditioning_ratio=float(
            s.get("cfg_inverse_quality_max_conditioning_ratio", DEFAULTS.inverse_quality_max_conditioning_ratio)),
        inverse_quality_min_shuffle_improvement=float(
            s.get("cfg_inverse_quality_min_shuffle_improvement", DEFAULTS.inverse_quality_min_shuffle_improvement)),
        drop_outlier=s.get("cfg_drop_outlier", DEFAULTS.drop_outlier), Meth=s.get("cfg_Meth", DEFAULTS.Meth),
        kfold_seeds=parse_int_list(s.get("cfg_kfold_seeds", fmt_list(DEFAULTS.kfold_seeds))),
        kfold_seeds_S=parse_int_list(s.get("cfg_kfold_seeds_S", fmt_list(DEFAULTS.kfold_seeds_S))),
        S_drop_outliers=s.get("cfg_S_drop_outliers", DEFAULTS.S_drop_outliers),
        S_outlier_zscore=s.get("cfg_S_outlier_zscore", DEFAULTS.S_outlier_zscore),
        train_pct_s=s.get("cfg_train_pct_s", DEFAULTS.train_pct_s), val_pct_s=s.get("cfg_val_pct_s", DEFAULTS.val_pct_s),
        h_range=parse_int_list(s.get("cfg_h_range", fmt_list(DEFAULTS.h_range))),
        gene_range=parse_int_list(s.get("cfg_gene_range", fmt_list(DEFAULTS.gene_range))),
        r_in=int(s.get("cfg_r_in", DEFAULTS.r_in)), link_names=s.get("_resolved_link_names", DEFAULTS.link_names),
        fitness_names=s.get("cfg_fitness_names", DEFAULTS.fitness_names),
        tourn_range=parse_int_list(s.get("cfg_tourn_range", fmt_list(DEFAULTS.tourn_range))),
        pop_range=parse_int_list(s.get("cfg_pop_range", fmt_list(DEFAULTS.pop_range))),
        gen_range_s=parse_int_list(s.get("cfg_gen_range_s", fmt_list(DEFAULTS.gen_range_s))),
        mut_gen=int(s.get("cfg_mut_gen", DEFAULTS.mut_gen)), champs_in=int(s.get("cfg_champs_in", DEFAULTS.champs_in)),
        Val=int(s.get("cfg_Val", DEFAULTS.Val)),
        PIML=s.get("cfg_PIML", DEFAULTS.PIML),
        Trans_type=s.get("cfg_Trans_type", DEFAULTS.Trans_type),
        simp=s.get("cfg_simp", DEFAULTS.simp), units=s.get("cfg_units", DEFAULTS.units),
        conf=s.get("cfg_conf", DEFAULTS.conf), CI_z=s.get("cfg_CI_z", DEFAULTS.CI_z),
        data_graph=s.get("cfg_data_graph", DEFAULTS.data_graph),
        Feature_encoding=s.get("cfg_Feature_encoding", DEFAULTS.Feature_encoding),
    )


# ---------------------------------------------------------------------------
# results rendering (unchanged from app.py)
# ---------------------------------------------------------------------------

def _render_split_metrics_block(metrics, fig_scatter, fig_ci, csv_path, download_label, download_key):
    """The "7-metric row + scatter + CI + CSV download" block, factored out
    of `render_model_result` so it can be reused verbatim for the response
    variable and (inverse-problem fork addition) for each inversible
    variable's recovered-value block below."""
    mcols = st.columns(7)
    for col, k in zip(mcols, ["R", "R2", "MAE", "RMSE", "MSE", "Pearson", "Spearman"]):
        col.metric(k, f"{metrics[k]:.4f}")
    pcol1, pcol2 = st.columns(2)
    with pcol1:
        st.pyplot(fig_scatter)
    with pcol2:
        st.pyplot(fig_ci)
    if csv_path and os.path.exists(csv_path):
        with open(csv_path, "rb") as f:
            st.download_button(download_label, f.read(), file_name=os.path.basename(csv_path), key=download_key)


def render_model_result(result, model_name):
    if result is None:
        st.info(f"{model_name} has not been run yet.")
        return
    st.markdown(f"**Simplified best expression:** `{result['simplified_expr']}`")
    for split_label, split in result["results"].items():
        with st.expander(f"{split_label}", expanded=False):
            _render_split_metrics_block(split["metrics"], split["fig_scatter"], split["fig_ci"],
                                         split["csv_path"], f"Download {split_label} results CSV",
                                         f"dl_{model_name}_{split_label}")

            # Inverse-problem fork addition (Source model only, for now --
            # see fitness.py / models.py): one sub-block per inversible
            # variable, nested right inside this same split expander.
            # `.get(...)` rather than `["inverse_vars"]` since Target/Transfer
            # results don't carry this key at all (inverse-aware fitness
            # isn't wired up for them yet).
            for var_name, iv in split.get("inverse_vars", {}).items():
                st.markdown("---")
                st.markdown(f"**Inverse-recovered: `{var_name}`**")
                st.caption(
                    "Given the true response and the other features, how well can this equation be solved "
                    "*back out* for this variable? Each row's recovered value is whichever algebraic root of "
                    "the equation landed closest to that row's true value -- this shows best-achievable "
                    "recoverability, not a blind forward prediction. **Coverage** is the % of rows where the "
                    "equation could be solved for this variable at all; unsolvable rows are dropped from the "
                    "metrics below (not averaged in as an error)."
                )
                equations = iv.get("equations") or []
                if equations:
                    st.markdown("Rearranged equation (solved for this variable):")
                    for eq in equations:
                        st.code(eq, language=None)
                else:
                    st.caption("No algebraic solution could be derived for this variable "
                               "(unsolvable or degree too high).")
                st.metric("Coverage", f"{iv['coverage']:.1%}")
                if iv["metrics"] is None:
                    st.info(f"Only {iv['n_valid']} row(s) on {split_label} were recoverable for `{var_name}` "
                            f"-- too few to compute metrics.")
                    continue
                _render_split_metrics_block(
                    iv["metrics"], iv["fig_scatter"], iv["fig_ci"], iv["csv_path"],
                    f"Download {split_label} inverse[{var_name}] results CSV",
                    f"dl_{model_name}_{split_label}_inv_{var_name}")
    # Per-model HTML report used to live here (an expander), but it's been moved
    # into the dedicated "Report" tab (see `with tab_report:` below) so the
    # report only shows up in one place -- pick it from the "Report" radio there.


# ---------------------------------------------------------------------------
# Equation Building (no notebook equivalent)
#
# Takes a model's already-fitted final equation (`result["simplified_sympy"]`)
# and decomposes it into its constituent additive terms, as a foundation for
# weighting/refitting those terms against the real data -- modeled loosely on
# the sibling gep_feature_discovery app's "Equation building" tab, adapted to
# this app's simpler situation (one fitted equation per model, rather than a
# sweep of many recorded solutions to tally recurring terms across).
#
# Implemented incrementally, part by part, per explicit user request:
#   Part 1 (done, this block): tab scaffold + term decomposition -- pick a
#     model, show its full equation, split it into additive terms (sympy
#     `expand(...).as_ordered_terms()`), and show each term's own numeric
#     behavior (mean/std/min/max/mean-|value|) evaluated over that model's
#     *whole* dataset (train+val+test combined -- see
#     `_equation_building_data_source` below for exactly which `ctx` arrays
#     back each model). No weighting/fitting yet.
#   Part 2 (done, this block): weighted regression -- fit each term's own
#     coefficient (plain OLS, or Ridge) against the real response, using
#     this app's own existing train_whole/test split (not an ad hoc new
#     one -- see `_equation_building_datasets` below), and report train/test
#     R^2 plus a predicted-vs-actual plot.
#   Part 3 (done, this block): hand-tune weights -- per-term on/off checkbox
#     + editable weight (seeded from Part 2's fit), an overall additive bias
#     and multiplicative scale, a "refit to currently-on terms" button (plain
#     OLS/Ridge restricted to just the enabled terms' columns -- Part 2's
#     method/alpha choice carries over), live R^2, and a predicted-vs-actual
#     plot. See `equation_builder.py`'s Part 3 functions.
#   Part 4 (not yet implemented): export -- download the custom equation as
#     text and/or fold it into the existing HTML report generation.
# ---------------------------------------------------------------------------

# Per model: variable-name list plus (feat, soly) pairs for the whole
# (train+val+test combined -- Part 1's term-decomposition basis), train+val
# ("trainval_*" -- Part 2's regression-fitting basis), and held-out test
# (Part 2's honest-R^2 basis) splits. Mirrors exactly the ctx arrays
# `models.py`'s own `splits`/`_select_feat_soly` dicts use for each model, so
# term values are evaluated over/fit against the same data each model was
# actually built and judged against -- see models.py's
# `run_source_model`/`run_target_model`/`run_transfer_model` `splits` dicts
# and `_select_feat_soly`'s `trainval_*` mapping entries.
def _equation_building_datasets(model_key, ctx):
    if model_key == "Model":
        return dict(
            variable_names=ctx.S_variable_names,
            whole=(ctx.S_whole_list, ctx.dataset_Cs),
            train_whole=(ctx.S_train_whole_list, ctx.Y_train_whole_list),
            test=(ctx.S_test_list, ctx.Y_test),
        )
    raise ValueError(f"Unknown model_key: {model_key}")


def _render_equation_building_tab(ctx):
    st.subheader("Equation Building")
    st.caption("Decompose a model's final simplified equation into its constituent additive terms, fit each term "
               "its own weight against the real data via regression, then hand-tune those weights yourself if "
               "you want something different from the auto-fit.")

    result = st.session_state.source_result
    if result is None:
        st.info("Run the model (sidebar, section 9) to decompose its equation into terms.")
        return
    model_key = "Model"
    simplified_sympy = result.get("simplified_sympy")
    simplified_expr = result.get("simplified_expr")

    st.markdown("**Full equation:**")
    st.code(simplified_expr, language="text")

    if simplified_sympy is None:
        st.warning("This model's best individual failed to simplify into a sympy expression (see the string "
                   "above), so it can't be decomposed into terms. This happens occasionally with very large/"
                   "degenerate expressions -- re-running the model (or adjusting its hyperparameters) may "
                   "produce a simplifiable one.")
        return

    terms = equation_builder.decompose_terms(simplified_sympy)
    datasets = _equation_building_datasets(model_key, ctx)
    variable_names = datasets["variable_names"]
    whole_feat, whole_soly = datasets["whole"]
    feature_dict = equation_builder.build_feature_dict(variable_names, whole_feat)
    try:
        rows, terms_sorted, values_sorted = equation_builder.term_table(terms, feature_dict, len(whole_soly))
    except KeyError as e:
        st.error(str(e))
        return

    st.caption(f"Decomposed into {len(terms)} additive term(s) (split on the equation's own top-level `+`/`-`, "
               f"denominator kept intact -- not a full `expand()`), evaluated over this model's whole dataset "
               f"({len(whole_soly)} row(s), train+val+test combined). Sorted by mean |value| -- i.e. roughly how "
               f"much each term moves the equation's output on average.")
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # A term that's non-finite (inf/nan) anywhere in this split will break the
    # regression fit below (see equation_builder.evaluate_terms_matrix) -- flag
    # it here, right next to the table, instead of only at the point the fit
    # fails further down. (Term truthiness here is whole-dataset-based; the
    # fit below checks the train+val/test splits specifically, which could in
    # principle disagree with this on a technicality -- e.g. a bad row that's
    # only in the test split -- but in practice the same term is almost always
    # bad for the same structural reason, e.g. a division that's bad whenever
    # a particular feature is ~0, regardless of split.)
    _bad_terms = equation_builder.nonfinite_terms(terms_sorted, values_sorted)
    if _bad_terms:
        st.warning(f"Term(s) evaluate to a non-finite value (inf/nan) for at least one row of this dataset: "
                   f"{', '.join(_bad_terms)} (see the 'Finite' column above). This is usually a division/log/"
                   f"power sub-expression hitting a bad value for some row(s) -- not a bug in this tool -- and "
                   f"it'll break the weighted-regression fit below unless toggled off in the hand-tune section "
                   f"(it's toggled off by default there already).")

    # Cached for Part 3+ (hand-tuning/export) so those don't need to
    # re-decompose/re-evaluate from scratch on every rerun.
    st.session_state["_eqbuild_cache"] = {
        "model_key": model_key, "terms": terms_sorted, "values": values_sorted,
        "variable_names": variable_names, "feature_dict": feature_dict,
    }

    st.divider()
    # Auto-fit (regression) and hand-tune live in their own subtabs now --
    # they used to be stacked in one long scroll, which made it hard to tell
    # where the "real" fit ended and the hand-adjusted version began.
    # `method`, `alpha`, `fit`, `train_feature_dict`/`test_feature_dict` and
    # the train/test split arrays are all computed inside `tab_auto`'s block
    # below but read again inside `tab_hand`'s -- that's fine: they're plain
    # Python variables (function-scoped, not scoped to the `with` block), and
    # Streamlit tabs render *every* tab's content on *every* rerun regardless
    # of which one is currently selected in the browser, so by the time
    # `tab_hand`'s block runs, `tab_auto`'s block has already finished.
    tab_auto, tab_hand = st.tabs(["Auto-fit (regression)", "Hand-tune weights"])

    with tab_auto:
        st.markdown("### Weighted regression")
        st.caption("Fit each decomposed term its own coefficient against the real response, via ordinary least "
                   "squares or ridge regression -- fit on this run's own train+val (\"trainval_*\") data, scored "
                   "on its held-out test split for an honest R². No separate intercept is added (a bare "
                   "numeric term from the decomposition above, if one exists, can act as one).")
        mcol1, mcol2 = st.columns(2)
        with mcol1:
            method = st.radio("Regression method", ["OLS", "Ridge"], horizontal=True, key="eqbuild_method")
        with mcol2:
            alpha = st.number_input("Ridge alpha (regularization strength)", min_value=0.0, value=1.0, step=0.1,
                                     key="eqbuild_ridge_alpha", disabled=(method != "Ridge"))

        train_feat, train_soly = datasets["train_whole"]
        test_feat, test_soly = datasets["test"]
        train_feature_dict = equation_builder.build_feature_dict(variable_names, train_feat)
        has_test = len(test_soly) > 0
        test_feature_dict = equation_builder.build_feature_dict(variable_names, test_feat) if has_test else None

        # Drop any term already flagged non-finite (`_bad_terms`, above) before
        # fitting at all, rather than letting the regression blow up on it --
        # same "just route around it" philosophy as the hand-tune tab's
        # default-off toggle for these terms, just applied automatically here
        # instead of requiring a manual click. `good_terms` is what actually
        # gets fit/displayed below; `terms_sorted` (the full decomposition) is
        # untouched elsewhere in this function.
        good_terms = [t for t in terms_sorted if str(t) not in _bad_terms]
        dropped_terms = [t for t in terms_sorted if str(t) in _bad_terms]
        if dropped_terms:
            st.caption(f"Dropped {len(dropped_terms)} non-finite term(s) before fitting: "
                       f"{', '.join(str(t) for t in dropped_terms)} (see warning above).")

        # `fit` deliberately stays None (rather than returning out of the
        # whole function) on failure -- e.g. a missing-variable KeyError, or
        # (rarely) a term that's finite over the whole dataset but not on
        # this particular train/test split -- so the Hand-tune tab still
        # renders and gives the user a way to route around the problem
        # (toggle the term off there) instead of the entire rest of the tab
        # vanishing.
        fit = None
        try:
            fit = equation_builder.fit_weighted_equation(
                good_terms, train_feature_dict, len(train_soly), train_soly,
                test_feature_dict=test_feature_dict, test_n=len(test_soly) if has_test else 0,
                y_test=test_soly if has_test else None,
                method=method, alpha=alpha,
            )
        except (KeyError, ValueError) as e:
            st.error(str(e))

        # Weight lookup by term string, used both for the table below and to
        # seed the Hand-tune tab's weights for terms that actually got fit
        # (dropped/non-finite terms fall back to a plain 1.0 seed there --
        # they're toggled off by default anyway, so the seed value is moot
        # until/unless the user manually re-enables one).
        _fit_weight_map = dict(zip((str(t) for t in good_terms), fit["weights"])) if fit is not None else {}

        if fit is not None:
            rcol1, rcol2 = st.columns(2)
            with rcol1:
                st.metric("Train+Val R²", f"{fit['train_r2']:.4f}")
            with rcol2:
                if fit["test_r2"] is not None:
                    st.metric("Test R²", f"{fit['test_r2']:.4f}")
                else:
                    st.caption("No held-out test rows for this model/split -- test R² unavailable.")

            st.markdown("**Fitted term weights:**")
            weight_rows = [{"Term": str(t), "Weight": round(float(w), 6)}
                           for t, w in zip(good_terms, fit["weights"])]
            weight_rows += [{"Term": str(t), "Weight": "dropped (non-finite)"} for t in dropped_terms]
            st.dataframe(weight_rows, use_container_width=True, hide_index=True)

            st.markdown("**Fitted weighted equation:**")
            st.code(fit["equation_str"], language="text")

            fig = equation_builder.fit_vs_actual_plot(
                train_soly, fit["y_train_pred"],
                test_soly if fit["test_r2"] is not None else None, fit["y_test_pred"],
                title=f"{model_key}: weighted-regression fit")
            st.pyplot(fig)

            # Cached for Part 4 (export): seed weights, plus everything
            # needed to re-evaluate/re-score without redoing the regression
            # from scratch. Only the terms actually fit (`good_terms`) are
            # stored here -- a dropped term has no weight to cache anyway.
            st.session_state["_eqbuild_fit_cache"] = {
                "model_key": model_key, "terms": good_terms, "weights": fit["weights"],
                "method": method, "alpha": alpha,
            }

    with tab_hand:
        # Styling to match the look of the related GEP Feature Discovery
        # app's own hand-tuning ("build your own equation") tab: a soft
        # rounded, serif-font call-out box for the resulting equation
        # (instead of a plain `st.code` block). Colors use theme-relative
        # rgba() (not hard-coded hex) so it holds up in both light and dark
        # Streamlit themes.
        st.markdown(
            """
            <style>
            .eqbuild-equation {
                font-family: Georgia, "Iowan Old Style", "Palatino Linotype", serif;
                background-color: rgba(60, 145, 90, 0.10);
                border: 1px solid rgba(60, 145, 90, 0.35);
                border-radius: 10px;
                padding: 0.55rem 0.9rem;
                margin: 0.3rem 0 1rem 0;
                line-height: 1.5;
                font-size: 1.1rem;
                color: inherit;
            }
            .eqbuild-equation .eqbuild-label {
                font-family: "Trebuchet MS", "Segoe UI", sans-serif;
                font-weight: 700;
                display: block;
                margin-bottom: 0.2rem;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Toggle terms on/off and edit their weights directly, then layer an overall multiplicative "
                   "scale and additive bias on top -- seeded from the Auto-fit tab. A term toggled off "
                   "contributes exactly 0 (not just hidden). **Refit to selected terms** re-runs the regression "
                   "from the Auto-fit tab (same OLS/Ridge method+alpha) using only whichever terms are "
                   "currently toggled on.")

        # Reset the hand-tune widgets to the Auto-fit tab's fit whenever the
        # model or its term set changes (switching models, or this model's
        # equation/term count changing after a re-run) -- otherwise stale
        # per-term state from a previous model/term-count would linger under
        # reused widget keys.
        _tune_key = (model_key, tuple(str(t) for t in terms_sorted))

        # Apply a queued refit's results (from the button further below)
        # *before* this run's widgets are created, so the new weights take
        # effect immediately -- Streamlit disallows writing to a widget's
        # session_state key after that widget has already been instantiated
        # in the same script run.
        _pending = st.session_state.pop("_eqbuild_pending_refit", None)
        if _pending is not None and _pending.get("tune_key") == _tune_key:
            for i, w in enumerate(_pending["weights"]):
                st.session_state[f"eqbuild_w_{i}"] = round(float(w), 6)

        def _seed_hand_tune_from_fit():
            # Seed from the Auto-fit tab's fit (via `_fit_weight_map`, keyed
            # by term string -- the fit is only ever run on `good_terms`, a
            # subset of `terms_sorted` with non-finite terms already dropped,
            # so this can't just index `fit["weights"]` positionally) if it
            # succeeded, else a neutral 1.0 -- either way, a term already
            # known to be non-finite (flagged above the term table) starts
            # toggled *off*, so this tab renders cleanly even when the
            # Auto-fit tab itself couldn't fit at all. Also used by the
            # "Reset to fitted" shortcut button below.
            for i, term in enumerate(terms_sorted):
                seed_w = _fit_weight_map.get(str(term), 1.0)
                st.session_state[f"eqbuild_on_{i}"] = str(term) not in _bad_terms
                st.session_state[f"eqbuild_w_{i}"] = round(float(seed_w), 6)
            st.session_state["eqbuild_bias"] = 0.0
            st.session_state["eqbuild_scale"] = 1.0

        if st.session_state.get("_eqbuild_tune_key") != _tune_key:
            st.session_state["_eqbuild_tune_key"] = _tune_key
            _seed_hand_tune_from_fit()

        # Controls on the left, live metrics/plot/equation on the right --
        # same two-column arrangement as the reference app's "build your own
        # equation" tab.
        controls_col, plot_col = st.columns([1, 1.2], gap="large")

        with controls_col:
            # Mutates weight/bias/scale state directly, same as "Reset to
            # fitted" -- both buttons sit above the term-weight widgets they
            # affect, so (unlike the refit button further down) there's no
            # ordering trick needed: this code runs, and only then are those
            # widgets instantiated further down in this same pass.
            with st.expander("Shortcuts: reset / round weights"):
                sc1, sc2 = st.columns(2)
                if sc1.button("Reset to fitted", use_container_width=True, key="eqbuild_reset_btn"):
                    _seed_hand_tune_from_fit()
                if sc2.button("Round to 2 sig figs", use_container_width=True, key="eqbuild_round_btn"):
                    for i in range(len(terms_sorted)):
                        k = f"eqbuild_w_{i}"
                        st.session_state[k] = float(f"{st.session_state.get(k, 0.0):.2g}")
                    if st.session_state.get("eqbuild_bias"):
                        st.session_state["eqbuild_bias"] = float(f"{st.session_state['eqbuild_bias']:.2g}")

            enabled, weights_hand = [], []
            with st.container(border=True):
                st.write("**Term weights** (uncheck to drop a term):")
                for i, term in enumerate(terms_sorted):
                    wc1, wc2, wc3 = st.columns([0.5, 2.3, 1.4], gap="small")
                    with wc1:
                        on = st.checkbox("on", key=f"eqbuild_on_{i}", label_visibility="collapsed")
                    with wc2:
                        st.markdown(
                            f'<div style="padding-top:0.55rem; font-size:0.95rem; white-space:nowrap; '
                            f'overflow:hidden; text-overflow:ellipsis;" title="{term}">`{term}`</div>',
                            unsafe_allow_html=True,
                        )
                    with wc3:
                        w = st.number_input("Weight", key=f"eqbuild_w_{i}", format="%.6f", disabled=not on,
                                             label_visibility="collapsed")
                    enabled.append(on)
                    weights_hand.append(w)

                # A placeholder reserved right here (right under the term
                # list, visually) but not actually drawn into until after
                # the scale/bias widgets further down -- so the refit button
                # *looks* like it belongs with the term list, while its
                # st.rerun() (on click) still only fires after every
                # persistent widget this pass has been drawn (see the
                # comment down by `refit_slot`'s actual contents for why
                # that ordering matters).
                refit_slot = st.container()

            if not any(enabled):
                st.warning("No terms are toggled on -- the hand-tuned equation is currently just the constant bias.")

            # The raw (un-scaled, un-biased) weighted sum of just the
            # enabled terms over the train+val split -- everything the
            # "Target conservatism & fit quality" box below does is just
            # picking a scale and/or bias to apply on top of this. Same
            # non-finite-term risk as everywhere else here (a user can
            # toggle a bad term back on); guarded the same way, and the box
            # below is simply skipped if it fails -- `hand_summary` further
            # down (built from the real, current bias/scale) still reports
            # the resulting error either way.
            raw_pred_train = None
            try:
                raw_pred_train = equation_builder.hand_tuned_predict(
                    terms_sorted, weights_hand, enabled, train_feature_dict, len(train_soly),
                    bias=0.0, scale=1.0, context_label="train+val split")
            except ValueError:
                pass

            if raw_pred_train is not None:
                _train_y = np.asarray(train_soly, dtype=float)

                def _scale_grid_stats(candidates, bias_now):
                    # Vectorized over the whole candidate grid at once: one
                    # row of predictions per candidate scale, holding bias
                    # fixed at its current value.
                    preds_grid = candidates[:, None] * raw_pred_train[None, :] + bias_now
                    pct_cons_grid = 100 * np.mean(preds_grid <= _train_y[None, :], axis=1)
                    ss_res_grid = np.sum((_train_y[None, :] - preds_grid) ** 2, axis=1)
                    ss_tot = np.sum((_train_y - _train_y.mean()) ** 2)
                    r2_grid = 1 - ss_res_grid / max(float(ss_tot), 1e-9)
                    return pct_cons_grid, r2_grid

                # A fairly wide, generic candidate range for the grid-search
                # buttons below -- our "scale" is a free-floating multiplier
                # on top of an already-fitted weighted sum (unlike the
                # reference app's 0.1-2.0, which assumed scale sits close to
                # 1x on top of a physics formula already near the right
                # magnitude) -- 0.01-5.0 covers both "barely touch it" and
                # "the fit was off by a lot" without being unbounded.
                _scale_candidates = np.linspace(0.01, 5.0, 999)

                with st.container(border=True):
                    st.write("**Target conservatism & fit quality** (train+val split):")
                    st.caption("'Conservative' means the prediction comes out at or under the actual value -- "
                               "often the goal for a design equation. These buttons just set the scale/bias "
                               "below for you; keep hand-editing them afterward if you want.")

                    tp_col1, tp_col2 = st.columns([2, 1])
                    with tp_col1:
                        st.markdown(
                            '<div style="padding-top:0.55rem;">Target: % of points where prediction ≤ actual</div>',
                            unsafe_allow_html=True,
                        )
                    with tp_col2:
                        target_pct = st.number_input(
                            "Target: % of points where prediction <= actual", min_value=50, max_value=99,
                            value=90, step=1, key="eqbuild_target_pct", label_visibility="collapsed")

                    as_col, ab_col = st.columns(2)
                    with as_col:
                        if st.button("Auto-set scale for this %", use_container_width=True,
                                      key="eqbuild_autoset_scale_btn",
                                      help="Uniformly reweights all enabled terms (via the scale factor below) "
                                           "so this many points come out at or under the actual value."):
                            bias_now = st.session_state.get("eqbuild_bias", 0.0)
                            pct_cons_grid, _ = _scale_grid_stats(_scale_candidates, bias_now)
                            best_idx = int(np.argmin(np.abs(pct_cons_grid - target_pct)))
                            st.session_state["eqbuild_scale"] = float(_scale_candidates[best_idx])
                    with ab_col:
                        if st.button("Auto-set bias for this %", use_container_width=True,
                                      key="eqbuild_autoset_bias_btn",
                                      help="Shifts every prediction up or down by a constant (via the bias "
                                           "below) so this many points come out at or under the actual value."):
                            scale_now = st.session_state.get("eqbuild_scale", 1.0)
                            resid = _train_y - scale_now * raw_pred_train
                            st.session_state["eqbuild_bias"] = float(np.percentile(resid, 100 - target_pct))

                    st.caption("Or, ignore the target % above and optimize for pure accuracy:")
                    as2_col, ab2_col = st.columns(2)
                    with as2_col:
                        if st.button("Scale to maximize R²", use_container_width=True, key="eqbuild_r2_scale_btn",
                                      help="Closed-form best-fit scale factor (holding the current bias fixed)."):
                            bias_now = st.session_state.get("eqbuild_bias", 0.0)
                            denom = float(np.dot(raw_pred_train, raw_pred_train))
                            if denom > 1e-12:
                                st.session_state["eqbuild_scale"] = float(
                                    np.dot(raw_pred_train, _train_y - bias_now) / denom)
                    with ab2_col:
                        if st.button("Bias to maximize R²", use_container_width=True, key="eqbuild_r2_bias_btn",
                                      help="Closed-form best-fit bias (holding the current scale fixed) -- the "
                                           "mean remaining error."):
                            scale_now = st.session_state.get("eqbuild_scale", 1.0)
                            resid = _train_y - scale_now * raw_pred_train
                            st.session_state["eqbuild_bias"] = float(resid.mean())

                    st.caption("Or, balance the two against each other:")
                    bal_col1, bal_col2 = st.columns([2, 1])
                    with bal_col1:
                        st.markdown(
                            '<div style="padding-top:0.55rem;">Balance: favor R² (0.0) vs favor conservatism '
                            '(1.0)</div>',
                            unsafe_allow_html=True,
                        )
                    with bal_col2:
                        balance = st.number_input(
                            "Balance: favor R² (0.0) vs favor conservatism (1.0)", min_value=0.0, max_value=1.0,
                            value=0.5, step=0.05, format="%.2f", key="eqbuild_balance", label_visibility="collapsed")
                    if st.button("Auto-balance scale (R² vs conservatism)", use_container_width=True,
                                  key="eqbuild_autobalance_btn",
                                  help="Sets the scale factor below using the balance slider above, instead of "
                                       "targeting a specific % conservative directly."):
                        bias_now = st.session_state.get("eqbuild_bias", 0.0)
                        pct_cons_grid, r2_grid = _scale_grid_stats(_scale_candidates, bias_now)
                        r2_norm = np.clip(r2_grid / max(float(r2_grid.max()), 1e-9), 0, None)
                        score = balance * (pct_cons_grid / 100.0) + (1 - balance) * r2_norm
                        best_idx = int(np.argmax(score))
                        st.session_state["eqbuild_scale"] = float(_scale_candidates[best_idx])

            with st.container(border=True):
                st.write("**Scale factor**")
                scale = st.number_input("Multiplicative, applied to the weighted sum", key="eqbuild_scale",
                                         format="%.6f", label_visibility="collapsed")

            with st.container(border=True):
                st.write("**Bias / residual shift**")
                bias = st.number_input("Additive, applied after scaling", key="eqbuild_bias", format="%.6f",
                                        label_visibility="collapsed")

            # The refit button (and its st.rerun()) is filled into the slot
            # reserved above only now -- i.e. after every persistent widget
            # above (including bias/scale) has been drawn this pass.
            # Streamlit prunes a widget's session_state value if that widget
            # isn't instantiated during a run, so rerunning before the
            # bias/scale widgets were drawn would silently reset them to
            # their defaults on the next pass (confirmed via a Streamlit
            # AppTest harness while building this).
            with refit_slot:
                if st.button("Refit to selected terms", use_container_width=True, key="eqbuild_refit_btn"):
                    # A user can re-enable a term that the seeding step
                    # above defaulted to "off" because it's non-finite for
                    # this split (see `_bad_terms`) -- `refit_enabled_weights`
                    # will raise `ValueError` in that case rather than crash
                    # with a raw `LinAlgError`; show it and skip the refit
                    # instead of letting it propagate.
                    try:
                        refit_weights = equation_builder.refit_enabled_weights(
                            terms_sorted, enabled, train_feature_dict, len(train_soly), train_soly,
                            method=method, alpha=alpha)
                        st.session_state["_eqbuild_pending_refit"] = {"tune_key": _tune_key, "weights": refit_weights}
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))

        # Same re-enabled-bad-term risk as the refit button above, but here
        # it's live on every rerun (no button press needed) since it drives
        # the metrics/equation/plot below -- guard it the same way, and skip
        # that dependent rendering entirely (rather than crash) if it fails.
        hand_summary = None
        try:
            hand_summary = equation_builder.hand_tuned_fit_summary(
                terms_sorted, weights_hand, enabled, train_feature_dict, len(train_soly), train_soly,
                test_feature_dict=test_feature_dict, test_n=len(test_soly) if has_test else 0,
                y_test=test_soly if has_test else None, bias=bias, scale=scale,
            )
        except ValueError as e:
            st.error(str(e))

        with plot_col:
            if hand_summary is not None:
                hcol1, hcol2 = st.columns(2)
                with hcol1:
                    st.metric("Train+Val R² (hand-tuned)", f"{hand_summary['train_r2']:.4f}")
                with hcol2:
                    if hand_summary["test_r2"] is not None:
                        st.metric("Test R² (hand-tuned)", f"{hand_summary['test_r2']:.4f}")
                    else:
                        st.caption("No held-out test rows for this model/split -- test R² unavailable.")

                # "Conservative" = prediction at or under the actual value --
                # the same quantity the "Target conservatism" buttons on the
                # left are aiming for, surfaced here so you can see where the
                # current scale/bias actually land you, train+val and test.
                _train_y_arr = np.asarray(train_soly, dtype=float)
                pct_cons_train = 100 * float(np.mean(hand_summary["y_train_pred"] <= _train_y_arr))
                mean_err_train = float(np.mean(hand_summary["y_train_pred"] - _train_y_arr))
                ccol1, ccol2, ccol3 = st.columns(3)
                with ccol1:
                    st.metric("% conservative (train+val)", f"{pct_cons_train:.0f}%")
                with ccol2:
                    st.metric("Mean error (train+val, pred−actual)", f"{mean_err_train:.4g}")
                with ccol3:
                    if hand_summary["test_r2"] is not None:
                        _test_y_arr = np.asarray(test_soly, dtype=float)
                        pct_cons_test = 100 * float(np.mean(hand_summary["y_test_pred"] <= _test_y_arr))
                        st.metric("% conservative (test)", f"{pct_cons_test:.0f}%")

                hand_fig = equation_builder.fit_vs_actual_plot(
                    train_soly, hand_summary["y_train_pred"],
                    test_soly if hand_summary["test_r2"] is not None else None, hand_summary["y_test_pred"],
                    title=f"{model_key}: hand-tuned fit")
                st.pyplot(hand_fig)

                hand_eq_str = equation_builder.hand_tuned_equation_string(
                    terms_sorted, weights_hand, enabled, bias=bias, scale=scale)
                st.markdown(
                    f'<div class="eqbuild-equation"><span class="eqbuild-label">Hand-tuned equation:</span>'
                    f'{hand_eq_str}</div>',
                    unsafe_allow_html=True,
                )
                st.download_button("Download hand-tuned equation (txt)", hand_eq_str,
                                    file_name="hand_tuned_equation.txt", mime="text/plain",
                                    key="eqbuild_download_handtuned")

                # Cached for Part 4 (export).
                st.session_state["_eqbuild_handtuned_cache"] = {
                    "model_key": model_key, "terms": terms_sorted, "weights": weights_hand, "enabled": enabled,
                    "bias": bias, "scale": scale,
                }


# ---------------------------------------------------------------------------
# sidebar layout
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("ChiralCode Setup")

    source_file = _render_dataset_section()

    st.divider()
    _render_response_features_section(source_file)
    st.divider()

    with st.expander("3. Feature Selection", expanded=False):
        _render_feature_selection_section()
    with st.expander("4. Data Prep", expanded=False):
        _render_data_prep_section(source_file)
    with st.expander("5. Hyperparameters (grid search)", expanded=False):
        _render_hyperparameters_section()
    with st.expander("6. Model Settings", expanded=False):
        _render_model_settings_section()
    with st.expander("7. Misc", expanded=False):
        _render_misc_section()

    st.divider()
    st.subheader("8. Process Data")
    if st.button("Process data", type="primary", disabled=source_file is None,
                 use_container_width=True):
        cfg_preview = build_config_from_ui()
        log_lines = []
        try:
            with st.spinner("Processing datasets..."):
                st.session_state.ctx = data_pipeline.process_data(cfg_preview, source_file, log=log_lines.append)
            # Paper-experiment export fork addition: snapshot bw/d/fy here,
            # before select_features() below drops them from the actual GEP
            # feature pool -- see experiment_export.capture_bw_d_fy_snapshot's
            # docstring for why this exact point in the pipeline is safe
            # (select_features only ever filters columns, never rows, so
            # this stays row-aligned with the post-selection split arrays).
            st.session_state.bw_d_fy_snapshot = experiment_export.capture_bw_d_fy_snapshot(st.session_state.ctx)
            with st.spinner("Applying feature selection..."):
                st.session_state.ctx = data_pipeline.select_features(st.session_state.ctx, cfg_preview, log=log_lines.append)
            st.session_state.process_error = None
            with st.spinner("Building data-exploration plots..."):
                figs = {"correlation": report.correlation_heatmaps(st.session_state.ctx, cfg_preview)}
                if cfg_preview.data_graph:
                    figs["scatter"] = report.feature_scatter_vs_response(st.session_state.ctx, cfg_preview)
                    figs["hist"] = report.feature_histograms(st.session_state.ctx, cfg_preview)
                    figs["train_val"] = report.feature_train_val_scatter(st.session_state.ctx, cfg_preview)
                st.session_state.exploration_figs = figs
        except Exception as e:
            st.session_state.ctx = None
            st.session_state.exploration_figs = None
            st.session_state.process_error = f"{type(e).__name__}: {e}"
        st.session_state.process_log = log_lines

    for line in st.session_state.process_log:
        st.text(line)
    if st.session_state.process_error:
        st.error(st.session_state.process_error)
    elif st.session_state.ctx is not None:
        st.success("Data processed and ready for model runs.")

    st.divider()
    st.subheader("9. Run")

    handle = st.session_state.run_handle
    running = handle is not None and not handle.done

    if handle is not None:
        if "source" in handle.results:
            st.session_state.source_result = handle.results["source"]

    if running:
        current, total, message = handle.progress
        if handle.stage_total > 1:
            st.caption(f"Step {handle.stage_index}/{handle.stage_total}: {handle.stage_name}")
            st.progress(min((handle.stage_index - 1) / handle.stage_total
                             + (min(current / total, 1.0) if total else 0.0) / handle.stage_total, 1.0),
                        text=f"Overall: stage {handle.stage_index}/{handle.stage_total}")
        st.progress(min(current / total, 1.0) if total else 0.0, text=f"{message} ({current}/{total})")
        if st.button("Stop", use_container_width=True):
            handle.stop_event.set()
        with st.expander("Log", expanded=True):
            st.text("\n".join(handle.log_lines[-200:]))
        time.sleep(1)
        st.rerun()
    else:
        if handle is not None and handle.done:
            if handle.error:
                st.error(f"[{handle.model_name}] {handle.error}")
            else:
                st.success(f"{handle.model_name} finished.")
            with st.expander("Log", expanded=bool(handle.error)):
                st.text("\n".join(handle.log_lines[-200:]))
            st.session_state.run_handle = None

        ctx_ready = st.session_state.ctx is not None
        _source_name = getattr(source_file, "name", None) or "Dataset"
        _target_name = _source_name  # TODO: drop target_name threading entirely once _freeze_run/report call sites (step 10) no longer need it

        if st.button("Run model", type="primary", disabled=not ctx_ready, use_container_width=True):
            cfg = build_config_from_ui()
            _freeze_run(cfg, _source_name, _target_name)
            start_run("Model", _job_source(cfg, st.session_state.ctx))
            st.rerun()


# ---------------------------------------------------------------------------
# main area: Results / Report
# ---------------------------------------------------------------------------

st.caption("ChiralCode evolves equations with Gene Expression Programming that solve "
           "both forward and backward. Set everything up in the sidebar, then come back here "
           "for Results and the Report.")

ctx = st.session_state.ctx
if ctx is None:
    st.info("Pick a bundled demo dataset or upload your own, then click **Process data** in the sidebar to get started.")
else:
    tab_results, tab_equation, tab_report = st.tabs(["Results", "Equation Building", "Report"])

    with tab_results:
        st.subheader("Data Overview")
        if st.session_state.exploration_figs:
            figs = st.session_state.exploration_figs
            with st.expander("Data exploration plots", expanded=True):
                st.pyplot(figs["correlation"])
                if "scatter" in figs:
                    st.pyplot(figs["scatter"])
                    st.pyplot(figs["hist"])
                    st.pyplot(figs["train_val"])
                else:
                    st.caption("Enable data_graph (sidebar Misc section) and re-run Process data for target "
                               "scatter/histogram/train-val exploration plots.")

        if ctx.S_feature_ranking or ctx.S_features_dropped_manual or ctx.S_features_dropped_auto:
            with st.expander("Feature selection results", expanded=False):
                st.markdown(f"Kept {len(ctx.S_variable_names)} feature(s): "
                            f"`{', '.join(ctx.S_variable_names)}`")
                if ctx.S_features_dropped_manual:
                    st.caption(f"Manually dropped: {', '.join(ctx.S_features_dropped_manual)}")
                if ctx.S_features_dropped_auto:
                    st.caption(f"Auto-dropped (below the top-N cutoff): {', '.join(ctx.S_features_dropped_auto)}")
                if ctx.S_feature_ranking:
                    st.dataframe(
                        [{"Feature": n, "Score": round(sc, 4), "Kept": n in ctx.S_variable_names}
                         for n, sc in ctx.S_feature_ranking],
                        use_container_width=True, hide_index=True,
                    )

        st.subheader("Real vs Predicted by Term")
        rvp_result = st.session_state.source_result
        if rvp_result is None:
            st.info("Run the model (sidebar, section 9) to see real-vs-predicted plots by equation term.")
        else:
            rvp_model_key = "Model"
            rvp_simplified_sympy = rvp_result.get("simplified_sympy")
            if rvp_simplified_sympy is None:
                st.warning(f"{rvp_model_key}'s best individual failed to simplify into a sympy expression, so it "
                           f"can't be decomposed into terms for this plot.")
            else:
                try:
                    rvp_data = _equation_building_datasets(rvp_model_key, ctx)
                    rvp_feat_list, rvp_soly = rvp_data["whole"]
                    rvp_feature_dict = equation_builder.build_feature_dict(rvp_data["variable_names"], rvp_feat_list)
                    rvp_terms = equation_builder.decompose_terms(rvp_simplified_sympy)
                    _, rvp_terms_sorted, rvp_values_sorted = equation_builder.term_table(
                        rvp_terms, rvp_feature_dict, len(rvp_soly))
                    rvp_term_labels = [str(t) for t in rvp_terms_sorted]
                    rvp_fig = equation_builder.term_vs_actual_plot(
                        rvp_term_labels, rvp_values_sorted, rvp_soly, n_cols=4)
                    st.pyplot(rvp_fig)
                except (KeyError, ValueError) as e:
                    st.error(f"Could not build real-vs-predicted-by-term plots for {rvp_model_key}: {e}")

        st.subheader("Model Results")
        render_model_result(st.session_state.source_result, "Model")

    with tab_equation:
        _render_equation_building_tab(ctx)

    with tab_report:
        # Single home for all report UI (the Source Model's own report, or
        # the current Equation Building result) -- previously the per-model
        # report also had its own expander inside the Results tab; that's
        # been removed in favor of picking it here via the radio below, so a
        # report only ever shows up in this one tab. Runs *after*
        # `tab_equation` above (code order, not just visual tab order) so the
        # "Equation Building" report option below can read this run's
        # freshest `_eqbuild_*_cache` values instead of the previous rerun's
        # (Streamlit draws every tab's body every rerun regardless of which
        # one is visually selected, but code earlier in the script always
        # still runs first).
        _report_targets = []
        if st.session_state.source_result is not None:
            _report_targets.append(("Model", st.session_state.source_result))

        if not _report_targets:
            st.info("Run the model (sidebar, section 9) to generate a report.")
        else:
            _eqbuild_available = (st.session_state.get("_eqbuild_handtuned_cache") is not None
                                   or st.session_state.get("_eqbuild_fit_cache") is not None)
            _report_options = ([name for name, _ in _report_targets]
                                + (["Equation Building"] if _eqbuild_available else []))
            report_choice = st.radio("Report", _report_options, horizontal=True, key="report_choice")

            if st.session_state.last_run_cfg is None:
                # Defensive fallback: shouldn't happen (results imply a run started, which
                # always freezes last_run_cfg), but avoids a crash if it somehow does.
                st.warning("No frozen run configuration found; showing a report built from the current sidebar "
                           "settings instead.")
                _report_cfg = build_config_from_ui()
                _source_name = st.session_state.last_run_source_name or "Dataset"
            else:
                _report_cfg = st.session_state.last_run_cfg
                _source_name = st.session_state.last_run_source_name

            if report_choice == "Equation Building":
                # Prefer the hand-tuned equation (if that subtab has been used for this
                # model); otherwise fall back to the plain auto-fit (regression) one.
                # Both caches are written by `_render_equation_building_tab`, called
                # above (in `tab_equation`) earlier in this same script run, so they
                # already reflect whichever model is currently selected there.
                _hand_cache = st.session_state.get("_eqbuild_handtuned_cache")
                _fit_cache = st.session_state.get("_eqbuild_fit_cache")
                if _hand_cache is not None:
                    _eq_model_key = _hand_cache["model_key"]
                    _eq_terms = _hand_cache["terms"]
                    _eq_weights = _hand_cache["weights"]
                    _eq_enabled = _hand_cache["enabled"]
                    _eq_bias = _hand_cache["bias"]
                    _eq_scale = _hand_cache["scale"]
                    _eq_source_type = "Hand-tuned"
                else:
                    _eq_model_key = _fit_cache["model_key"]
                    _eq_terms = _fit_cache["terms"]
                    _eq_weights = _fit_cache["weights"]
                    _eq_enabled = [True] * len(_eq_terms)
                    _eq_bias = 0.0
                    _eq_scale = 1.0
                    _eq_source_type = "Auto-fit (regression)"

                st.caption(f"A self-contained HTML report for the {_eq_source_type.lower()} equation currently "
                           f"built in the Equation Building tab for the {_eq_model_key}: its term weights, bias/"
                           f"scale, fit quality, and a real-vs-predicted plot.")
                try:
                    _eq_data = _equation_building_datasets(_eq_model_key, ctx)
                    _eq_train_feat, _eq_train_soly = _eq_data["train_whole"]
                    _eq_test_feat, _eq_test_soly = _eq_data["test"]
                    _eq_train_fd = equation_builder.build_feature_dict(_eq_data["variable_names"], _eq_train_feat)
                    _eq_has_test = len(_eq_test_soly) > 0
                    _eq_test_fd = (equation_builder.build_feature_dict(_eq_data["variable_names"], _eq_test_feat)
                                   if _eq_has_test else None)
                    _eq_summary = equation_builder.hand_tuned_fit_summary(
                        _eq_terms, _eq_weights, _eq_enabled, _eq_train_fd, len(_eq_train_soly), _eq_train_soly,
                        test_feature_dict=_eq_test_fd, test_n=len(_eq_test_soly) if _eq_has_test else 0,
                        y_test=_eq_test_soly if _eq_has_test else None, bias=_eq_bias, scale=_eq_scale)
                    _eq_fig = equation_builder.fit_vs_actual_plot(
                        _eq_train_soly, _eq_summary["y_train_pred"],
                        _eq_test_soly if _eq_has_test else None, _eq_summary["y_test_pred"],
                        title=f"{_eq_source_type}: real vs predicted")
                    _eq_str = equation_builder.hand_tuned_equation_string(
                        _eq_terms, _eq_weights, _eq_enabled, bias=_eq_bias, scale=_eq_scale)
                    _html_report = report.generate_equation_building_report(
                        _report_cfg, ctx, _eq_model_key, _eq_source_type, _eq_str, _eq_terms, _eq_weights,
                        _eq_enabled, _eq_bias, _eq_scale, _eq_summary, _eq_fig,
                        dataset_name=_source_name)
                    components.html(_html_report, height=1400, scrolling=True)
                    st.download_button("Download Equation Building Report (HTML)", data=_html_report,
                                        file_name=f"ChiralCode_EquationBuilding_report_{time.strftime('%Y%m%d_%H%M%S')}.html",
                                        mime="text/html", use_container_width=True, key="dl_report_eqbuild")
                except (KeyError, ValueError) as e:
                    st.error(f"Could not build the Equation Building report: {e}")
            else:
                _result = dict(_report_targets)[report_choice]
                st.caption(f"A self-contained HTML report for just the {report_choice}, built from the cfg "
                           f"actually used for this run (frozen at run time -- not whatever is currently in the "
                           f"sidebar).")
                _html_report = report.generate_single_model_report(_report_cfg, ctx, report_choice, _result,
                                                                     dataset_name=_source_name)
                components.html(_html_report, height=1400, scrolling=True)
                _model_key = report_choice.replace(" ", "")  # strip spaces for use in file names
                st.download_button(f"Download {report_choice} Report (HTML)", data=_html_report,
                                    file_name=f"ChiralCode_{_model_key}_report_{time.strftime('%Y%m%d_%H%M%S')}.html",
                                    mime="text/html", use_container_width=True, key=f"dl_report_{_model_key}")

        # Manual export of run_summary.json + predictions.csv for the most
        # recent model run. Does not touch the HTML report above, is a manual button
        # (not auto-export on every run), and never seeds the GEP RNG --
        # `gep_seed` in the exported JSON is honestly `None`. Shown regardless
        # of which `report_choice` is currently selected, gated only on a
        # Source Model result existing.
        if st.session_state.source_result is not None:
            st.divider()
            st.subheader("Run artifacts (JSON + CSV)")
            st.caption("Manual export for tracking runs across experiments: "
                       "a run_summary.json (settings, equation, forward+inverse metrics, conditioning/search "
                       "diagnostics) and a predictions.csv (per-row, per-split predictions, including both "
                       "oracle and truth-free root selection) for the most recent model run. Doesn't touch "
                       "the HTML report above.")
            _exp_run_id = st.text_input(
                "Run ID", value=experiment_export.make_run_id("model", st.session_state.source_result),
                key="export_run_id")
            _exp_experiment = st.text_input(
                "Experiment label", value="run1",
                key="export_experiment_label")
            if st.button("Build export artifacts", key="build_export_artifacts"):
                try:
                    _exp_cfg = st.session_state.last_run_cfg
                    _exp_summary = experiment_export.build_run_summary(
                        _exp_cfg, ctx, st.session_state.source_result, run_id=_exp_run_id,
                        experiment=_exp_experiment, runtime_s=st.session_state.source_result.get("runtime_s"),
                        bw_d_fy_snapshot=st.session_state.bw_d_fy_snapshot)
                    _exp_json_bytes = experiment_export.summary_to_json_bytes(_exp_summary)
                    _exp_df = experiment_export.build_predictions_csv(
                        _exp_cfg, ctx, st.session_state.source_result,
                        bw_d_fy_snapshot=st.session_state.bw_d_fy_snapshot)
                    st.session_state._export_json_bytes = _exp_json_bytes
                    st.session_state._export_csv_bytes = _exp_df.to_csv(index=False).encode("utf-8")
                    st.session_state._export_run_id_built = _exp_run_id
                except Exception as e:
                    st.error(f"Could not build export artifacts: {type(e).__name__}: {e}")
            if st.session_state.get("_export_json_bytes") is not None:
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        "Download run_summary.json", data=st.session_state._export_json_bytes,
                        file_name=f"{st.session_state._export_run_id_built}_run_summary.json",
                        mime="application/json", use_container_width=True, key="dl_run_summary")
                with col2:
                    st.download_button(
                        "Download predictions.csv", data=st.session_state._export_csv_bytes,
                        file_name=f"{st.session_state._export_run_id_built}_predictions.csv",
                        mime="text/csv", use_container_width=True, key="dl_predictions_csv")
