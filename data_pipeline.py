"""
Data processing, ported from the "Data Processing" cell of the notebook
(the `else` branch — clustering is dropped per user's own note that the
clustering path is broken).

Faithful-port note: the notebook fixes the train/test/val split's
`random_state` to `kfold_seeds[0]` once in this cell, *before* the model
cells later loop over every entry in `kfold_seeds`. That means additional
kfold seeds change only the seed value written into the exported CSV rows,
not the actual data split. This app preserves that behavior exactly (the
split is computed once here, using `kfold_seeds[0]`) rather than silently
"fixing" it, since that's a change to what the algorithm does.

Necessary (non-behavioral) fix: feature names are sanitized into valid
Python identifiers before being handed to geppy's PrimitiveSet -- see
`_build_identifier_map`. The notebook's own default variable names (e.g.
'a:M/V', 'a/d') aren't valid identifiers and would crash
`gep.PrimitiveSet(...)` with the geppy version available here.

Simplified control-panel parameterization: the notebook computed the
train/test split's `test_size` as `1 - (ptrain / 0.5)`, an unintuitive
formula (ptrain=0.15 -> 70% test). This app exposes the same two-step split
directly: `train_pct_s` is the fraction of the whole dataset kept for
train+val combined (test gets the rest), and `val_pct_s` is the fraction of
*that* chunk held out as validation. `train_pct_s=2*ptrain` and
`val_pct_s=ssv/tsv` reproduce the notebook's defaults exactly -- only the
input parameterization changed, not the resulting split sizes.

App-only addition: non-numeric one-hot-encoding columns. The notebook's own
data import (`Import_Data_Common`) keeps only numeric columns -- genuinely
categorical/string columns were always silently dropped, with no
control-panel field able to reference them at all (`S_OHE` only ever worked
on already-numeric-coded columns). `detect_all_columns` surfaces a file's
non-numeric columns as recommendations; if the user opts any of them in
(`Config.S_ohe_extra`), `_read_and_select` keeps them alongside the numeric
columns and `process_data` one-hot-expands them the same way as `S_OHE`.
This is new capability, not a notebook-fidelity port -- it doesn't change
behavior at all when left empty (the default).
"""
import keyword
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.linalg import qr as _qr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from gep_core import Import_Data_Common, read_any_table

_IDENT_INVALID_RE = re.compile(r"\W")


def _to_identifier(name, used):
    s = _IDENT_INVALID_RE.sub("_", str(name))
    if not s or not (s[0].isalpha() or s[0] == "_"):
        s = "_" + s
    if keyword.iskeyword(s):
        s += "_"
    base, i, candidate = s, 1, s
    while candidate in used:
        candidate = f"{base}_{i}"
        i += 1
    used.add(candidate)
    return candidate


def _build_identifier_map(names):
    """geppy's PrimitiveSet requires terminal names to be valid, non-keyword
    Python identifiers, but real dataset column names often aren't (e.g.
    'a:M/V', 'a/d' in the sample beam data -- and in the notebook's own
    default S_variable_names1/T_variable_names1). Build a stable
    original-name -> identifier mapping: the same original name always maps
    to the same identifier, and distinct names never collide. This changes
    only the terminal *labels* geppy sees, not any data or algorithm
    behavior; the original names are unaffected everywhere else (CSV export,
    UI)."""
    used = set()
    mapping = {}
    for n in names:
        if n not in mapping:
            mapping[n] = _to_identifier(n, used)
    return mapping


def sanitize_names(names):
    """Convert a list of raw names into unique, valid, non-keyword Python
    identifiers -- the same rules `_build_identifier_map` uses, exposed
    standalone so the UI can auto-fill the feature/response name fields
    directly with GEP-safe names (rather than raw column headers that may
    later need a separate, invisible identifier swap). Already-valid,
    non-colliding names pass through unchanged."""
    used = set()
    return [_to_identifier(n, used) for n in names]


def detect_outliers(values, n_std):
    """Z-score outlier mask over a 1D array of response values: True where
    |value - mean| > n_std * std (mean/std computed nan-safely, so NaN rows
    are never themselves flagged here -- they're dropped separately by
    `process_data`'s own `.dropna()`). A near-constant column (std ~ 0) never
    flags anything, rather than dividing by ~0.

    This is a standalone, side-effect-free app-only addition (no notebook
    equivalent) shared by two call sites so they can never disagree: the UI's
    live outlier-count preview shown before "Process data" is clicked, and
    `process_data`'s actual row-dropping when `Config.S_drop_outliers`/
    `T_drop_outliers` is enabled. This is distinct from the pre-existing,
    deliberately dead `Config.drop_outlier` fidelity-only field -- see that
    field's docstring note.
    """
    values = np.asarray(values, dtype=float)
    mean, std = np.nanmean(values), np.nanstd(values)
    if not np.isfinite(std) or std < 1e-12:
        return np.zeros(len(values), dtype=bool)
    return np.abs(values - mean) > n_std * std


def detect_columns(file_obj):
    """Return the numeric column names of an uploaded file, in column order
    -- the same numeric-only filter `process_data` itself relies on
    (`Import_Data_Common`). Used by the UI to auto-populate the feature/
    response name fields straight from the file instead of requiring the
    user to type them by hand. Resets the file's read position before and
    after, since `process_data` needs to read the same file object again
    later."""
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    try:
        return list(Import_Data_Common(file_obj).columns)
    finally:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)


def detect_all_columns(file_obj):
    """Like `detect_columns`, but also surfaces the file's non-numeric
    columns as one-hot-encoding candidates instead of silently discarding
    them (which is what `Import_Data_Common`'s numeric-only filter would
    otherwise do to them, with no way for the user to get them back).

    All of the file's column names -- numeric and non-numeric alike -- are
    sanitized into GEP-safe identifiers together, in a single left-to-right
    pass over the file's own column order, so name collisions are resolved
    exactly once and consistently; `process_data`'s `_read_and_select` uses
    the same single-pass sanitization so what the UI shows always matches
    what actually gets processed.

    Returns (numeric, non_numeric):
      numeric: list of (raw_name, safe_name) tuples, file order (last entry
        is the response column, as elsewhere in this app).
      non_numeric: list of (raw_name, safe_name, nunique) tuples, file
        order -- one-hot-encoding candidates; `nunique` is the column's
        distinct-value count, a hint for whether OHE-ing it is a good idea.
    """
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)
    try:
        df = read_any_table(file_obj)
    finally:
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
    numeric_raw = set(df.select_dtypes(include=["float64", "int64"]).columns)
    raw_cols = list(df.columns)
    safe_cols = sanitize_names(raw_cols)
    numeric, non_numeric = [], []
    for raw, safe in zip(raw_cols, safe_cols):
        if raw in numeric_raw:
            numeric.append((raw, safe))
        else:
            non_numeric.append((raw, safe, int(df[raw].nunique(dropna=True))))
    return numeric, non_numeric


def _dedup(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _read_and_select(file_obj, ohe_extra, response_col=None):
    """Read a raw file, sanitize ALL of its column headers into GEP-safe
    identifiers in one left-to-right pass (same rule `detect_all_columns`
    uses, so results match exactly), then keep: every numeric column, plus
    any name in `ohe_extra` that identifies one of the file's non-numeric
    columns (a one-hot-encoding opt-in -- see `Config.S_ohe_extra`).

    `response_col` (optional, app-only addition -- see `Config.
    S_response_col`/`T_response_col`): which numeric column (by its
    sanitized name) to treat as the response. `None` (the default)
    preserves this app's original, unconfigurable behavior -- the *last*
    numeric column in file order is the response, with the rest (in their
    original relative order) as features. When given, it must name one of
    the file's own numeric columns; that column becomes the response
    regardless of its position, and every *other* numeric column (in their
    original relative order) becomes a feature.

    Returns (kept_df, feature_numeric_names, ohe_categorical_names,
    response_name); `kept_df`'s columns are ordered
    feature_numeric_names ++ ohe_categorical_names ++ [response_name],
    which is what `process_data`'s positional rename expects
    `S_variable_names1 + SRN` (extended with any `S_ohe_extra` picks) to
    match.
    """
    df = read_any_table(file_obj)
    df.columns = sanitize_names(list(df.columns))
    numeric_cols = list(df.select_dtypes(include=["float64", "int64"]).columns)
    if not numeric_cols:
        raise ValueError("No numeric columns found in the uploaded file.")
    if response_col is not None:
        if response_col not in numeric_cols:
            raise ValueError(
                f"Response column '{response_col}' is not one of this file's numeric columns: {numeric_cols}."
            )
        response_name = response_col
        feature_numeric_names = [c for c in numeric_cols if c != response_col]
    else:
        response_name = numeric_cols[-1]
        feature_numeric_names = numeric_cols[:-1]
    ohe_categorical_names = [c for c in _dedup(ohe_extra) if c in df.columns and c not in numeric_cols]
    kept_order = feature_numeric_names + ohe_categorical_names + [response_name]
    return df[kept_order], feature_numeric_names, ohe_categorical_names, response_name


def _one_hot_expand(dataset, ohe_cols):
    """Port of the OHE block: expand `ohe_cols`, insert the dummy columns back
    in place of the original column, return (dataset, ohe_group_names).
    """
    if not ohe_cols:
        return dataset, []
    encoded_df = pd.get_dummies(dataset, columns=ohe_cols, prefix=ohe_cols, dtype=float)
    ohe_names = []
    for col_name in ohe_cols:
        ohe_names.append([c for c in encoded_df.columns if col_name in c])
    for i, col_name in enumerate(ohe_cols):
        cut = encoded_df[[c for c in encoded_df.columns if col_name in c]]
        insert_index = dataset.columns.get_loc(col_name) + 1
        combined = pd.concat([dataset.iloc[:, :insert_index], cut, dataset.iloc[:, insert_index:]], axis=1)
        combined = combined.drop(columns=[col_name])
        dataset = combined
    return dataset, ohe_names


def _feature_encode(train_whole_df, list_of_lists, ohe_names, ohe_cols, target_ref_df):
    """Port of the FEATURE ENCODING block: replace each one-hot indicator with
    the mean target value for rows where it's 1, then collapse the group back
    into a single column named after the original OHE column."""
    for i_fe, group in enumerate(ohe_names):
        for col in group:
            indices = train_whole_df[col].index[train_whole_df[col] == 1].tolist()
            if len(indices) > 0:
                avg_value = float(target_ref_df.loc[indices].mean().iloc[0])
                train_whole_df.loc[indices, col] = avg_value
                for lst_df in list_of_lists:
                    idx2 = lst_df[col].index[lst_df[col] == 1].tolist()
                    lst_df.loc[idx2, col] = avg_value
        columns_to_sum = group
        sum_column = train_whole_df[columns_to_sum].sum(axis=1)
        last_col_index = train_whole_df.columns.get_loc(group[-1])
        train_whole_df.insert(last_col_index, ohe_cols[i_fe], sum_column)
        train_whole_df.drop(columns=columns_to_sum, inplace=True)
        for lst_df in list_of_lists:
            sum_column = lst_df[columns_to_sum].sum(axis=1)
            last_col_index = lst_df.columns.get_loc(group[-1])
            lst_df.insert(last_col_index, ohe_cols[i_fe], sum_column)
            lst_df.drop(columns=columns_to_sum, inplace=True)
    return train_whole_df, list_of_lists


def _fit_transform_scaling(train_raw, other_raws, method):
    """Fit per-feature scaling statistics from `train_raw` alone (its own
    feature columns -- every column except the last, which is the response
    and is never scaled, matching the notebook's original behavior), then
    transform `train_raw` and each array in `other_raws` using those same
    fitted statistics.

    This replaces the notebook-faithful-but-leaky original behavior of
    fitting scaling (mean/std, min/max, etc.) on the *whole* pre-split
    dataset -- which let val/test values influence the statistics used to
    scale train. Fitting on train only avoids that leakage, at the cost of
    changing the exact scaled feature values (and therefore downstream GEP
    results) versus the original notebook-faithful behavior.

    Returns `(train_scaled, [other_scaled, ...])`, each an array with the
    same columns as its input but with any row whose transformed feature
    values are degenerate (> 1e9 or +/-inf -- e.g. Log-Scaling of a
    non-positive value, or Z-Score/Linear-Scaling dividing by a
    zero-variance/constant train column) dropped from that array. This is
    the same safety net the original whole-dataset version applied (there,
    once, before any split); applied per-array here since scaling now
    happens after the split, but it flags the same underlying rows either
    way -- degeneracy is purely a function of a row's own raw value and the
    fitted train statistics, not of which split array it ends up in.
    """
    n_features = train_raw.shape[1] - 1  # last column is the response -- never scaled

    def _fit_one(col):
        col = col.astype(float)
        if method == "None" or method == "Log-Scaling":
            return None  # stateless transforms -- nothing to fit
        if method == "Z-Score":
            return (np.mean(col), np.std(col))
        if method == "Linear-Scaling":
            return (np.min(col), np.max(col))
        if method == "MinMax-Standard":
            mm = MinMaxScaler().fit(col.reshape(-1, 1))
            ss = StandardScaler().fit(mm.transform(col.reshape(-1, 1)))
            return (mm, ss)
        raise ValueError(f"Unknown scaling method: {method}")

    def _apply_one(col, stats):
        col = col.astype(float)
        if method == "None":
            return col
        if method == "Log-Scaling":
            return np.log(col)
        if method == "Z-Score":
            u, s = stats
            return (col - u) / s
        if method == "Linear-Scaling":
            x_min, x_max = stats
            return (col - x_min) / (x_max - x_min)
        if method == "MinMax-Standard":
            mm, ss = stats
            return ss.transform(mm.transform(col.reshape(-1, 1))).flatten()
        raise ValueError(f"Unknown scaling method: {method}")

    fitted = [_fit_one(train_raw[:, i]) for i in range(n_features)]

    def _transform(raw):
        out = raw.astype(float).copy()
        for i in range(n_features):
            out[:, i] = _apply_one(raw[:, i], fitted[i])
        degenerate = np.any(np.logical_or(out[:, :n_features] > 1e9, np.isinf(out[:, :n_features])), axis=1)
        return out[~degenerate]

    train_scaled = _transform(train_raw)
    others_scaled = [_transform(a) for a in other_raws]
    return train_scaled, others_scaled


def process_data(cfg, source_file, log=print):
    """Port of the notebook's Data Processing cell (non-clustering branch).

    Returns a SimpleNamespace holding every array the Source model runner
    needs, using the same names as the notebook globals.
    """
    # Reads the raw file once, keeping every numeric column plus any
    # non-numeric column opted into via S_ohe_extra (see `_read_and_select`'s
    # docstring); non-opted-in non-numeric columns are dropped, same as the
    # notebook's own numeric-only import always did.
    dataset, S_numeric_names, S_ohe_cat_names, S_response_name = _read_and_select(
        source_file, cfg.S_ohe_extra, response_col=(getattr(cfg, "S_response_col", "") or None))

    # App-only addition: real, working z-score outlier detection on the
    # response column (see `detect_outliers`/`Config.S_drop_outliers`/
    # `S_outlier_zscore` docstrings) -- applied here, before
    # `.drop_duplicates().dropna()` and before the train/val/test split, so
    # that `train_pct_s`/`val_pct_s` describe the already-cleaned data. Off
    # by default (`S_drop_outliers` defaults False), so leaving this
    # untouched changes nothing.
    if getattr(cfg, "S_drop_outliers", False):
        mask = detect_outliers(dataset[S_response_name].to_numpy(), cfg.S_outlier_zscore)
        if mask.any():
            log(f"Dropping {int(mask.sum())} outlier row(s) "
                f"(|z| > {cfg.S_outlier_zscore}) on response '{S_response_name}'.")
            dataset = dataset.loc[~mask].reset_index(drop=True)

    dataset = dataset.drop_duplicates().dropna()

    new_column_names_S = cfg.S_variable_names1 + cfg.SRN

    if len(new_column_names_S) != dataset.shape[1]:
        raise ValueError(
            f"File contributes {dataset.shape[1]} column(s) ({len(S_numeric_names)} numeric feature(s) "
            f"+ {len(S_ohe_cat_names)} one-hot-encoded categorical column(s) opted into via S_ohe_extra + 1 "
            f"response) but S_variable_names1 + SRN provides {len(new_column_names_S)} name(s). They must match "
            f"exactly, in that order: numeric features, then opted-in categorical columns, then response."
        )

    dataset.columns = new_column_names_S

    # ---------------- one-hot encoding ----------------
    # S_OHE marks columns already in S_variable_names1 as categorical (the
    # notebook's own, numeric-only use case); S_ohe_extra brings in genuinely
    # non-numeric columns (see above) -- both get expanded together here.
    S_ohe_all = _dedup(cfg.S_OHE + cfg.S_ohe_extra)

    dataset, OHE_names_S = _one_hot_expand(dataset, S_ohe_all)

    # One-hot dummy column names are built from raw category values (e.g.
    # "Material_A"), which may not be valid Python identifiers if the
    # category values themselves contain characters geppy's PrimitiveSet
    # rejects (spaces, hyphens, etc.) -- sanitize them the same way plain
    # feature names already were in `_read_and_select`. Plain (non-dummy)
    # column names are untouched here; they're already sanitized identifiers
    # from `_read_and_select`.
    dummy_cols_combined = [c for group in OHE_names_S for c in group]
    if dummy_cols_combined:
        ohe_ident_map = _build_identifier_map(dummy_cols_combined)
        dataset = dataset.rename(columns=ohe_ident_map)
        OHE_names_S = [[ohe_ident_map[c] for c in group] for group in OHE_names_S]

    S_variable_names = list(dataset.columns)
    S_variable_names.pop()  # drop response column name

    rs = cfg.kfold_seeds[0]

    # ================= split first (raw), then fit scaling from train only =================
    # sst: fraction held out as *test* (the complement of train_pct_s).
    # ssv: fraction of the remaining train+val chunk held out as *val*.
    sst = 1 - cfg.train_pct_s
    ssv = cfg.val_pct_s

    dataset_n_raw = dataset.to_numpy()
    S_train_whole_raw, S_test_raw = train_test_split(dataset_n_raw, test_size=sst, random_state=rs)
    S_train_raw, S_val_raw = train_test_split(S_train_whole_raw, test_size=ssv, random_state=rs)
    S_whole_raw = dataset_n_raw

    # Scaling is fit on the final train split only (never val/test/whole) --
    # see `_fit_transform_scaling`'s docstring for what this changes versus
    # the original notebook-faithful whole-dataset-fit behavior.
    S_train_list, (S_val_list, S_test_list, S_whole_list, S_train_whole_list) = _fit_transform_scaling(
        S_train_raw, [S_val_raw, S_test_raw, S_whole_raw, S_train_whole_raw], cfg.Meth)

    Y = S_train_list[:, -1]
    S_train_list = S_train_list[:, :-1]
    Y_test = S_test_list[:, -1]
    Y_val = S_val_list[:, -1]
    S_test_list = S_test_list[:, :-1]
    S_val_list = S_val_list[:, :-1]
    dataset_Cs = S_whole_list[:, -1]
    S_whole_list = S_whole_list[:, :-1]
    Y_train_whole_list = S_train_whole_list[:, -1]
    S_train_whole_list = S_train_whole_list[:, :-1]

    # ---- source feature encoding ----
    S_train_whole_list_df = pd.DataFrame(S_train_whole_list, columns=S_variable_names)
    S_test_list_df = pd.DataFrame(S_test_list, columns=S_variable_names)
    S_train_list_df = pd.DataFrame(S_train_list, columns=S_variable_names)
    S_val_list_df = pd.DataFrame(S_val_list, columns=S_variable_names)
    S_whole_list_df = pd.DataFrame(S_whole_list, columns=S_variable_names)
    Y_train_whole_list_df = pd.DataFrame(Y_train_whole_list, columns=cfg.SRN)
    list_of_lists_S = [S_test_list_df, S_train_list_df, S_val_list_df, S_whole_list_df]
    if cfg.Feature_encoding and OHE_names_S:
        S_train_whole_list_df, list_of_lists_S = _feature_encode(
            S_train_whole_list_df, list_of_lists_S, OHE_names_S, S_ohe_all, Y_train_whole_list_df)
        S_test_list_df, S_train_list_df, S_val_list_df, S_whole_list_df = list_of_lists_S

    # ---- back to numpy ----
    S_train_whole_list = np.column_stack([S_train_whole_list_df[c].to_numpy() for c in S_train_whole_list_df.columns])
    S_test_list = np.column_stack([S_test_list_df[c].to_numpy() for c in S_test_list_df.columns])
    S_train_list = np.column_stack([S_train_list_df[c].to_numpy() for c in S_train_list_df.columns])
    S_val_list = np.column_stack([S_val_list_df[c].to_numpy() for c in S_val_list_df.columns])
    S_whole_list = np.column_stack([S_whole_list_df[c].to_numpy() for c in S_whole_list_df.columns])

    # Re-derive S_variable_names from the DataFrame's own, already-sanitized
    # columns (post one-hot-expansion, and post Feature_encoding's
    # dummy-group collapse if that ran) rather than recomputing from
    # cfg.S_variable_names1 directly. That cfg list counts one name per
    # *original* feature/column, which only matches the actual array width
    # here when Feature_encoding is on (it collapses each one-hot group back
    # to a single column) or no OHE was used at all; with OHE +
    # Feature_encoding off, the real array is wider (one column per dummy),
    # and a cfg-based name list would silently undercount -- previously
    # causing a shape-mismatch crash a few lines below. `S_whole_list_df`
    # always reflects the true, final column set no matter which path was
    # taken.
    S_variable_names = list(S_whole_list_df.columns)

    # ---- everything to per-feature 1D lists (what geppy's compiled funcs expect) ----
    def cols(arr):
        return [arr[:, i] for i in range(arr.shape[1])]

    S_train_list, S_test_list, S_val_list, S_whole_list, S_train_whole_list = (
        cols(S_train_list), cols(S_test_list), cols(S_val_list), cols(S_whole_list), cols(S_train_whole_list))

    N_Learn, N_Val, N_Test = len(Y), len(Y_val), len(Y_test)
    N_Train = N_Learn + N_Val

    log("Data splits: entire=%d train=%d val=%d train_whole=%d test=%d" % (
        len(S_whole_list[0]), len(S_train_list[0]), len(S_val_list[0]), len(S_train_whole_list[0]), len(S_test_list[0])))

    S_whole_df = pd.DataFrame(np.column_stack(S_whole_list), columns=S_variable_names)
    YS_whole_df = pd.DataFrame(dataset_Cs, columns=["susceptibility"])

    return SimpleNamespace(
        S_variable_names=S_variable_names,
        S_train_list=S_train_list, S_val_list=S_val_list, S_test_list=S_test_list,
        S_whole_list=S_whole_list, S_train_whole_list=S_train_whole_list,
        Y=Y, Y_val=Y_val, Y_test=Y_test, Y_train_whole_list=Y_train_whole_list, dataset_Cs=dataset_Cs,
        N_Learn=N_Learn, N_Val=N_Val, N_Test=N_Test, N_Train=N_Train,
        S_whole_df=S_whole_df, YS_whole_df=YS_whole_df,
        # Placeholders -- always overwritten by `select_features`, which the app calls right after
        # `process_data` on every run (even when no dropping/selection is configured, it's a no-op
        # pass-through). Set here too so `ctx` is well-formed even if `select_features` is skipped
        # (e.g. by a script calling `process_data` directly).
        S_features_dropped_manual=[], S_features_dropped_auto=[], S_feature_ranking=None,
    )


# ---------------------------------------------------------------------------
# Feature dropping / automatic top-N selection (app-only addition, no
# notebook equivalent). Applied as a post-processing step on top of
# `process_data`'s already-fully-computed output, rather than threaded
# through that function's internals -- every array `select_features` touches
# is a plain, positionally-aligned "one entry per feature" list (see the
# `cols()` helper inside `process_data`), so filtering by index here is
# equivalent to (but far less invasive than) re-deriving those arrays with
# fewer input columns from scratch.
# ---------------------------------------------------------------------------

def _rank_features(feature_dict, y, method, seed=0):
    """Rank `feature_dict` (name -> 1D array, all the same length as `y`) by
    `method`, most-important first. Returns a list of (name, score) tuples in
    ranked order. Pure ranking helper -- does not decide how many to keep;
    that's `select_features`'s job (top_n).

    - "Random Forest Importance": sklearn RandomForestRegressor.feature_importances_,
      a nonlinear, interaction-aware importance measure.
    - "Linear Correlation": |Pearson correlation| with the response -- a
      simple, fast, linear relevance measure.
    - "Linear Independence (QR)": column-pivoted QR decomposition (on
      standardized columns) picks out the most linearly-independent subset of
      features first -- i.e. it ranks by redundancy/collinearity with *other
      features*, not by relevance to the response at all. Good for trimming
      near-duplicate/collinear features before a grid search.
    """
    names = list(feature_dict.keys())
    X = np.column_stack([np.asarray(feature_dict[n], dtype=float) for n in names])
    y = np.asarray(y, dtype=float)

    if method == "Random Forest Importance":
        model = RandomForestRegressor(n_estimators=300, random_state=seed)
        model.fit(X, y)
        scores = np.asarray(model.feature_importances_, dtype=float)
    elif method == "Linear Correlation":
        scores = np.zeros(X.shape[1])
        for i in range(X.shape[1]):
            col = X[:, i]
            if np.std(col) < 1e-12 or np.std(y) < 1e-12:
                scores[i] = 0.0
            else:
                scores[i] = abs(np.corrcoef(col, y)[0, 1])
    elif method == "Linear Independence (QR)":
        mu, sd = X.mean(axis=0), X.std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Xs = (X - mu) / sd
        _, _, pivot = _qr(Xs, pivoting=True)
        n = len(names)
        # `pivot` orders columns by how much rank/volume each adds to the
        # decomposition, most-independent first; turn that ordering into a
        # descending numeric score so the return shape matches the other
        # methods (and ties never happen, since it's a strict permutation).
        scores = np.zeros(n)
        for rank_pos, col_idx in enumerate(pivot):
            scores[col_idx] = n - rank_pos
    else:
        raise ValueError(f"Unknown feature selection method: {method!r}")

    order = np.argsort(-scores, kind="stable")
    return [(names[i], float(scores[i])) for i in order]


def _select_one_side(variable_names, train_whole_list, y_train_whole, drop_features, method, top_n,
                      side_label, seed, log):
    """Work out which of `variable_names` to keep: drop anything in
    `drop_features`, then if an automatic `method` and a positive `top_n`
    are set, rank whatever's left (using only `train_whole_list`/
    `y_train_whole`, i.e. train+val, never test) and keep just the top N.

    Returns (keep_names, keep_idx, ranking, dropped_manual, dropped_auto);
    `keep_idx` indexes into the original `variable_names`."""
    dropped_manual = [n for n in variable_names if n in drop_features]
    remaining = [n for n in variable_names if n not in drop_features]
    if not remaining:
        raise ValueError(f"{side_label}: every feature would be dropped ({len(dropped_manual)} manually "
                          f"dropped, 0 remaining). At least one feature must be kept.")

    ranking, dropped_auto = None, []
    if method and method != "None":
        name_to_idx = {n: i for i, n in enumerate(variable_names)}
        feat_dict = {n: train_whole_list[name_to_idx[n]] for n in remaining}
        if len(remaining) == 1:
            ranking = [(remaining[0], 1.0)]
        else:
            ranking = _rank_features(feat_dict, y_train_whole, method, seed=seed)
        if top_n and 0 < top_n < len(remaining):
            keep_set = {n for n, _ in ranking[:top_n]}
            dropped_auto = [n for n in remaining if n not in keep_set]
            remaining = [n for n in remaining if n in keep_set]  # preserve original column order

    keep_idx = [i for i, n in enumerate(variable_names) if n in set(remaining)]
    log(f"{side_label} feature selection: kept {len(keep_idx)}/{len(variable_names)}."
        + (f" Manually dropped: {dropped_manual}." if dropped_manual else "")
        + (f" Auto-dropped by '{method}' (top {top_n}): {dropped_auto}." if dropped_auto else ""))
    return remaining, keep_idx, ranking, dropped_manual, dropped_auto


def select_features(ctx, cfg, log=print):
    """Post-process `process_data`'s output: manually drop features, and/or
    automatically keep only the top N (by Random Forest importance, linear
    correlation with the response, or linear-independence/QR pivoting),
    computed only from the train+val split (`S_train_whole_list`/
    `Y_train_whole_list`) so the held-out test set can never influence which
    features get kept. A no-op (returns `ctx` unchanged, aside from the
    always-present bookkeeping fields) when no drops/selection are
    configured -- the default.

    Scope note: this only ever drops/selects among the *plain* feature names
    in `S_variable_names1` -- i.e. whatever's still present under its
    original name in `ctx.S_variable_names` by the time `process_data`
    returns. One-hot-encoded dummy columns (when `Feature_encoding` is off)
    aren't individually selectable this way; uncheck the column in the
    one-hot-encoding picker instead if you want to exclude it entirely.
    """
    seed = cfg.kfold_seeds[0] if cfg.kfold_seeds else 0

    s_keep_names, s_keep_idx, s_ranking, s_dropped_manual, s_dropped_auto = _select_one_side(
        ctx.S_variable_names, ctx.S_train_whole_list, ctx.Y_train_whole_list,
        set(cfg.S_drop_features), cfg.S_feature_selection_method, cfg.S_feature_selection_top_n,
        "Data", seed, log)

    def pick(lst, idx):
        return [lst[i] for i in idx]

    ctx.S_variable_names = s_keep_names
    ctx.S_train_list = pick(ctx.S_train_list, s_keep_idx)
    ctx.S_val_list = pick(ctx.S_val_list, s_keep_idx)
    ctx.S_test_list = pick(ctx.S_test_list, s_keep_idx)
    ctx.S_whole_list = pick(ctx.S_whole_list, s_keep_idx)
    ctx.S_train_whole_list = pick(ctx.S_train_whole_list, s_keep_idx)
    ctx.S_whole_df = pd.DataFrame(np.column_stack(ctx.S_whole_list) if ctx.S_whole_list else
                                   np.empty((len(ctx.YS_whole_df), 0)), columns=s_keep_names)

    ctx.S_features_dropped_manual, ctx.S_features_dropped_auto, ctx.S_feature_ranking = (
        s_dropped_manual, s_dropped_auto, s_ranking)
    return ctx
