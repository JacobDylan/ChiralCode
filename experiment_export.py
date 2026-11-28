"""
Run-artifact export (no notebook/upstream equivalent): builds a
`run_summary.json` + `predictions.csv` pair for a single already-completed
model run. Intentionally *not* an experiment-orchestration layer -- it doesn't
sweep lambdas/seeds/methods, doesn't add GEP seeding, and doesn't touch the
existing HTML report at all.
It just captures, for whatever one run the user already triggered through
the normal model UI, its settings/equation/metrics/diagnostics, plus a per-row predictions table -- wired to a manual
"Export run artifacts" button in the Results UI (app.py), not run
automatically on every model run.

Deliberately reuses existing machinery rather than recomputing things a
second way:
- `fitness.recover_inverse_variable` / `recover_inverse_variable_truth_free`
  / `inverse_degree_and_branches` / `median_sensitivity` /
  `finite_diff_sensitivity_array` / `final_population_invertible_frac` for
  every inverse-problem-specific number.
- `report._expr_to_html_math` for the forward equation's rendered form (same
  one the existing HTML report/UI already shows).
- The plain forward-metrics formulas duplicated here as `_compute_metrics`
  (not `report.metrics_and_scatter`) purely to skip that function's
  matplotlib figure construction -- this module never renders a plot, and
  building one per split/variable/root-rule combination here would be pure
  overhead.

Scope note: the "ro_w" (pw) derived metric and the "unconservative rate" are
both specific to the As_fy/pw beam-design use case the instructions describe
(see item 11's literal `bw`, `d`, `fy` formula). This module computes them
only when the run's configured inversible variable is literally named
"As_fy" and a bw/d/fy snapshot (captured before `select_features()` dropped
those columns from the GEP feature pool -- see app.py) is supplied;
otherwise those fields are left as `None`/omitted and every other field
(forward metrics, oracle/truth_free As_fy-equivalent recovery, conditioning,
population invertibility) is still filled in for whatever variable *is*
configured.
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from scipy.stats import pearsonr, spearmanr

import fitness
import gep_core
import report


# Static constants mirroring `gep_core.build_toolbox`'s hardcoded operator
# probabilities -- these are literals in that function, not configurable via
# Config, so they're recorded here once rather than introspected at runtime.
# Keep in sync with gep_core.py's `build_toolbox` if that function ever
# changes.
GEP_OPERATOR_PROBS = {
    "mut_uniform": {"ind_pb": 0.05, "pb": 1.0},
    "mut_invert": {"pb": 0.1},
    "mut_is_transpose": {"pb": 0.1},
    "mut_ris_transpose": {"pb": 0.1},
    "mut_gene_transpose": {"pb": 0.1},
    "cx_1p": {"pb": 0.3},
    "cx_2p": {"pb": 0.2},
    "cx_gene": {"pb": 0.1},
}
# Matches `gep_core.build_toolbox`'s `toolbox.register("rnc_gen",
# random.randint, a=-10, b=10)` -- also not configurable via Config.
GEP_RNC_RANGE = [-10, 10]


def capture_bw_d_fy_snapshot(ctx):
    """Call this right after `data_pipeline.process_data(...)` returns and
    *before* `data_pipeline.select_features(...)` runs (see app.py) --
    `select_features`'s `pick()` helper only filters `ctx`'s per-feature
    list attributes along the feature/column axis, never rows, so a
    snapshot of `ctx.S_variable_names` + the `*_list` arrays taken at this
    exact point stays perfectly row-aligned with the final, post-selection
    split arrays `build_run_summary`/`build_predictions_csv` use later --
    even once `bw`/`d`/`fy` themselves get dropped from the actual GEP
    feature pool by `cfg.S_drop_features`.

    Returns `None` if `bw`, `d`, or `fy` aren't all present in
    `ctx.S_variable_names` at this point (e.g. a dataset that doesn't use
    those exact column names) -- callers should treat that as "the pw
    derived metric isn't available for this dataset" rather than an error.
    """
    names = list(ctx.S_variable_names)
    if not all(n in names for n in ("bw", "d", "fy")):
        return None
    idx = {n: names.index(n) for n in ("bw", "d", "fy")}
    out = {}
    for split_label, feat_list in (("train", ctx.S_train_list), ("val", ctx.S_val_list),
                                     ("test", ctx.S_test_list), ("whole", ctx.S_whole_list)):
        out[split_label] = {n: np.asarray(feat_list[idx[n]], dtype=float) for n in ("bw", "d", "fy")}
    return out


def _compute_metrics(y_true, y_pred):
    """Same five metrics `report.metrics_and_scatter` computes (R, R2, MAE,
    RMSE, Pearson, Spearman), minus its matplotlib figure -- this module
    only ever needs the numbers, not a plot, and building an unused figure
    per split/variable/root-rule combination would be pure overhead across
    dozens of runs. Returns None for every value if there are fewer than 2
    finite rows to score (mirrors `models._report_inverse_variable`'s own
    "too few recoverable rows" convention)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 2:
        return {"R": None, "R2": None, "MAE": None, "RMSE": None, "Pearson": None, "Spearman": None}
    yt, yp = y_true[mask], y_pred[mask]
    top = np.sum((yt - np.mean(yt)) * (yp - np.mean(yp)))
    bot = np.sqrt(np.sum((yt - np.mean(yt)) ** 2) * np.sum((yp - np.mean(yp)) ** 2))
    r_paper = float(top / bot) if bot > 1e-300 else None
    try:
        corr_p, _ = pearsonr(yt, yp)
        corr_s, _ = spearmanr(yt, yp)
    except Exception:
        corr_p, corr_s = None, None
    return {
        "R": r_paper,
        "R2": float(r2_score(yt, yp)),
        "MAE": float(mean_absolute_error(yt, yp)),
        "RMSE": float(root_mean_squared_error(yt, yp)),
        "Pearson": float(corr_p) if corr_p is not None else None,
        "Spearman": float(corr_s) if corr_s is not None else None,
    }


def compute_pw_recovered(as_fy_recovered, valid_mask, bw, d, fy):
    """`pw_recovered = 100 * 1000 * As_fy_recovered / (bw * d * fy)` (percent).
    Uses the raw spreadsheet's `bw`/`d`/`fy` columns even though they're
    excluded from the GEP feature pool -- see app.py's pre-selection
    snapshot. NaN wherever `valid_mask` is False or any input is
    non-finite/zero."""
    as_fy_recovered = np.asarray(as_fy_recovered, dtype=float)
    bw = np.asarray(bw, dtype=float)
    d = np.asarray(d, dtype=float)
    fy = np.asarray(fy, dtype=float)
    with np.errstate(all="ignore"):
        pw = 100.0 * 1000.0 * as_fy_recovered / (bw * d * fy)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(pw)
    return np.where(valid, pw, np.nan)


def unconservative_rate(recovered, true_vals, valid_mask):
    """The fraction of (valid) rows
    where the recovered value is *below* the true value -- i.e. the
    recovered design would under-provide relative to what's actually
    needed. `nan` if there are no valid rows to score."""
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if not valid_mask.any():
        return float("nan")
    r = np.asarray(recovered, dtype=float)[valid_mask]
    t = np.asarray(true_vals, dtype=float)[valid_mask]
    finite = np.isfinite(r) & np.isfinite(t)
    if not finite.any():
        return float("nan")
    return float(np.mean(r[finite] < t[finite]))


def _gep_hparams(cfg, result):
    """Reconstructs the `gep` sub-object of run_summary.json's schema from
    the winning grid cell (`result["grid"]` at `result["o_best"]`) plus the
    static constants above. `linker` is looked up by matching the winning
    cell's gene-count back to its position in `cfg.gene_range` (paired by
    index with `cfg.link_names`, exactly how `run_source_model` itself pairs
    them) -- assumes `cfg.gene_range` has no duplicate values, true for any
    grid search that actually varies gene count meaningfully."""
    grid, o_best = result["grid"], result["o_best"]
    genes = grid["gene"][o_best]
    try:
        link_idx = list(cfg.gene_range).index(genes)
        linker_name = cfg.link_names[link_idx]
    except (ValueError, IndexError):
        linker_name = None
    function_set = ["add", "sub", "protected_div", "mul"]
    if not cfg.simp:
        function_set += ["protected_pow", "protected_pow_3", "Square_root"]
    return {
        "function_set": function_set,
        "rnc_range": GEP_RNC_RANGE,
        "head_length": grid["h"][o_best],
        "genes": genes,
        "linker": linker_name,
        "rnc_len": cfg.r_in,
        "population": grid["pop"][o_best],
        "generations": grid["gen"][o_best],
        "tournament": grid["tourn"][o_best],
        "hof": cfg.champs_in,
        "operator_probs": GEP_OPERATOR_PROBS,
    }


def _forward_metrics_all_splits(toolbox, best_ind, ctx):
    """Forward Vu metrics on all four splits ("train / val /
    test / whole", dropping the Source/Target
    duplication the existing HTML report still shows -- this module adds
    new artifacts alongside it rather than changing that report)."""
    func = toolbox.compile(best_ind)
    split_arrays = {
        "train": (ctx.S_train_list, ctx.Y),
        "val": (ctx.S_val_list, ctx.Y_val),
        "test": (ctx.S_test_list, ctx.Y_test),
        "whole": (ctx.S_whole_list, ctx.dataset_Cs),
    }
    out = {}
    preds = {}
    for label, (feat, soly) in split_arrays.items():
        Yp = np.array(list(map(func, *feat)), dtype=float)
        out[label] = _compute_metrics(soly, Yp)
        preds[label] = Yp
    return out, preds, split_arrays


def _inverse_bundle_for_split(best_ind, var_name, other_names, other_cols, y_vals, true_vals,
                                train_values, expr_str):
    """One split's oracle + truth_free recovery, metrics, and
    unconservative rate for one inversible variable -- the per-split body
    reused by both `build_run_summary` (As_fy's own `inverse_metrics`) and,
    via `compute_pw_recovered`, the derived `pw` metrics."""
    oracle_pred, oracle_mask = fitness.recover_inverse_variable(
        best_ind, var_name, other_names, other_cols, y_vals, true_vals, expr_str=expr_str)
    tf_pred, tf_mask, n_branches = fitness.recover_inverse_variable_truth_free(
        best_ind, var_name, other_names, other_cols, y_vals, train_values=train_values, expr_str=expr_str)

    def _bundle(pred, mask):
        m = _compute_metrics(true_vals[mask], pred[mask]) if mask.any() else _compute_metrics([], [])
        m["coverage"] = float(mask.mean()) if len(mask) else 0.0
        m["unconservative_frac"] = unconservative_rate(pred, true_vals, mask)
        return m

    return {
        "oracle": _bundle(oracle_pred, oracle_mask),
        "truth_free": _bundle(tf_pred, tf_mask),
        "n_branches": n_branches,
        "_oracle_pred": oracle_pred, "_oracle_mask": oracle_mask,
        "_truth_free_pred": tf_pred, "_truth_free_mask": tf_mask,
    }


def build_run_summary(cfg, ctx, result, run_id, experiment="part1", runtime_s=None, bw_d_fy_snapshot=None):
    """Assembles the `run_summary.json` dict for one completed model
    run (`result`, the `last` dict returned by `models.run_source_model`),
    matching the run-artifact schema as closely as the app's
    actual data supports. `run_id` and `experiment` are free-text labels the
    caller supplies (the user runs each experiment manually -- this
    module doesn't infer which one a given click corresponds to).
    `runtime_s`, if given, is `{"total": <seconds>, "per_generation": ...}`
    captured by the caller around the `models.run_source_model(...)` call
    (see app.py) -- `None` (not an estimate) if the caller didn't time it.
    `bw_d_fy_snapshot`, if given, is `{"train": {"bw":arr,"d":arr,"fy":arr},
    "val": {...}, "test": {...}, "whole": {...}}`, captured right after
    `data_pipeline.process_data()` and before `select_features()` dropped
    those columns from the GEP feature pool (see app.py) -- needed for
    the `pw` derived metric (item 11) and only used when the configured
    inversible variable is literally "As_fy".

    `gep_seed` is always `None`: per explicit product decision, this app
    does not seed the GEP algorithm itself (only the train/val/test split is
    seeded, via `kfold_seeds`) -- this field just records that honestly
    rather than inventing a number that wouldn't reproduce anything.
    """
    toolbox, best_ind = result["toolbox"], result["best_ind"]
    forward_metrics, forward_preds, split_arrays = _forward_metrics_all_splits(toolbox, best_ind, ctx)

    var_names = tuple(ctx.S_variable_names)
    inversible = [v for v in cfg.S_inversible_vars if v in var_names]
    primary_var = inversible[0] if inversible else None

    expr_str = fitness.raw_symbolic_expr_str(best_ind)
    inverse_eq_strs, degree, n_branches, inverse_metrics, conditioning, pop_frac = [], None, 0, {}, \
        {"median_sensitivity": None, "conditioning_ratio": None}, None

    if primary_var is not None and expr_str is not None:
        other_names = tuple(n for n in var_names if n != primary_var)
        other_idxs = [var_names.index(n) for n in other_names]
        var_idx = var_names.index(primary_var)

        inverse_eq_strs = fitness.inverse_solution_strings(primary_var, other_names, expr_str, y_label=cfg.SRN[0])
        degree, n_branches = fitness.inverse_degree_and_branches(primary_var, other_names, expr_str)

        var_metrics = {"oracle": {}, "truth_free": {}}
        pw_metrics = {"oracle": {}, "truth_free": {}}
        for split_label, (feat, soly) in split_arrays.items():
            other_cols = [feat[i] for i in other_idxs]
            true_vals = np.asarray(feat[var_idx], dtype=float)
            train_vals = np.asarray(ctx.S_train_list[var_idx], dtype=float)
            bundle = _inverse_bundle_for_split(best_ind, primary_var, other_names, other_cols, soly,
                                                 true_vals, train_vals, expr_str)
            var_metrics["oracle"][split_label] = bundle["oracle"]
            var_metrics["truth_free"][split_label] = bundle["truth_free"]

            if primary_var == "As_fy" and bw_d_fy_snapshot and split_label in bw_d_fy_snapshot:
                snap = bw_d_fy_snapshot[split_label]
                pw_true = compute_pw_recovered(true_vals, np.ones_like(true_vals, dtype=bool),
                                                 snap["bw"], snap["d"], snap["fy"])
                for rule, mask_key, pred_key in (("oracle", "_oracle_mask", "_oracle_pred"),
                                                   ("truth_free", "_truth_free_mask", "_truth_free_pred")):
                    pw_rec = compute_pw_recovered(bundle[pred_key], bundle[mask_key], snap["bw"], snap["d"], snap["fy"])
                    pw_valid = np.isfinite(pw_rec)
                    m = _compute_metrics(pw_true[pw_valid], pw_rec[pw_valid]) if pw_valid.any() else _compute_metrics([], [])
                    m["coverage"] = float(pw_valid.mean()) if len(pw_valid) else 0.0
                    m["unconservative_frac"] = unconservative_rate(pw_rec, pw_true, pw_valid)
                    pw_metrics[rule][split_label] = m

        inverse_metrics[primary_var] = var_metrics
        if primary_var == "As_fy" and bw_d_fy_snapshot:
            inverse_metrics["pw"] = pw_metrics

        # Conditioning diagnostics (item 13): median sensitivity on the
        # TRAINING data specifically, for recovery-method runs too, not
        # just sensitivity-method ones.
        med_sens = fitness.median_sensitivity(toolbox, best_ind, var_names, ctx.S_train_list, primary_var)
        forward_mae_train = forward_metrics["train"]["MAE"]
        cond_ratio = (fitness.conditioning_ratio(forward_mae_train, med_sens, float(np.std(train_vals)))
                      if forward_mae_train is not None else None)
        conditioning = {"median_sensitivity": med_sens, "conditioning_ratio": cond_ratio}

        # Search diagnostics (item 14): invertibility fraction of the final
        # population actually searched over.
        pop_frac = fitness.final_population_invertible_frac(result["population"], primary_var, other_names)

    n_rows = {"train": int(len(ctx.Y)), "val": int(len(ctx.Y_val)), "test": int(len(ctx.Y_test)),
              "whole": int(len(ctx.dataset_Cs))}

    summary = {
        "run_id": run_id,
        "experiment": experiment,
        "features": list(var_names),
        "response": cfg.SRN[0] if cfg.SRN else None,
        "inversible": inversible,
        "inverse_method": cfg.inverse_loss_method if inversible else "none",
        "lambda": cfg.inverse_loss_weight,
        "cap_sigma": fitness.UNSOLVABLE_PENALTY_STD_MULTIPLE,
        "eta": fitness.SENSITIVITY_DELTA_STD_FRACTION if cfg.inverse_loss_method == "sensitivity" else None,
        "gep_seed": None,
        "split_seed": result.get("seed"),
        "n_rows": n_rows,
        "gep": _gep_hparams(cfg, result),
        "runtime_s": runtime_s if runtime_s is not None else {"total": None, "per_generation": None},
        "equation": {
            "forward_sympy": result.get("simplified_expr"),
            "forward_rendered_html": report._expr_to_html_math(result),
            "inverse_eq_sympy": inverse_eq_strs,
            "degree_in_variable": degree,
            "n_branches": n_branches,
        },
        "forward_metrics": forward_metrics,
        "inverse_metrics": inverse_metrics,
        "conditioning": conditioning,
        "final_population_invertible_frac": pop_frac,
    }
    return summary


def build_predictions_csv(cfg, ctx, result, bw_d_fy_snapshot=None):
    """Assembles the `predictions.csv` DataFrame -- one row per specimen per split, columns:
    `row_id, split, Vu_true, Vu_pred, As_fy_true, As_fy_rec_oracle,
    As_fy_rec_truthfree, pw_true, pw_rec_oracle, pw_rec_truthfree,
    sensitivity_dVu_dAsfy`.

    `row_id` is per-split-local (0-based position within that split's own
    array), not a global row index into the original spreadsheet -- the app
    doesn't currently track original spreadsheet row indices through the
    train/val/test/whole split, so this is the finest-grained identifier
    actually available; `split` disambiguates rows that would otherwise
    collide across splits.

    Columns default to all-NaN when the run has no configured inversible
    variable, or when it isn't literally "As_fy" (the pw/As_fy columns are
    specific to this beam-design use case -- see this module's docstring);
    Vu_true/Vu_pred are always filled in regardless.
    """
    toolbox, best_ind = result["toolbox"], result["best_ind"]
    forward_metrics, forward_preds, split_arrays = _forward_metrics_all_splits(toolbox, best_ind, ctx)

    var_names = tuple(ctx.S_variable_names)
    inversible = [v for v in cfg.S_inversible_vars if v in var_names]
    primary_var = inversible[0] if inversible else None
    expr_str = fitness.raw_symbolic_expr_str(best_ind) if primary_var else None

    rows = []
    for split_label, (feat, soly) in split_arrays.items():
        n = len(soly)
        Vu_pred = forward_preds[split_label]
        as_fy_true = np.full(n, np.nan)
        as_fy_oracle = np.full(n, np.nan)
        as_fy_truthfree = np.full(n, np.nan)
        pw_true = np.full(n, np.nan)
        pw_oracle = np.full(n, np.nan)
        pw_truthfree = np.full(n, np.nan)
        sensitivity = np.full(n, np.nan)

        if primary_var is not None and expr_str is not None:
            other_names = tuple(nm for nm in var_names if nm != primary_var)
            other_idxs = [var_names.index(nm) for nm in other_names]
            var_idx = var_names.index(primary_var)
            other_cols = [feat[i] for i in other_idxs]
            true_vals = np.asarray(feat[var_idx], dtype=float)
            train_vals = np.asarray(ctx.S_train_list[var_idx], dtype=float)

            bundle = _inverse_bundle_for_split(best_ind, primary_var, other_names, other_cols, soly,
                                                 true_vals, train_vals, expr_str)
            as_fy_true = true_vals
            as_fy_oracle = np.where(bundle["_oracle_mask"], bundle["_oracle_pred"], np.nan)
            as_fy_truthfree = np.where(bundle["_truth_free_mask"], bundle["_truth_free_pred"], np.nan)
            sensitivity = fitness.finite_diff_sensitivity_array(toolbox, best_ind, var_names, feat, primary_var)

            if primary_var == "As_fy" and bw_d_fy_snapshot and split_label in bw_d_fy_snapshot:
                snap = bw_d_fy_snapshot[split_label]
                pw_true = compute_pw_recovered(true_vals, np.ones(n, dtype=bool), snap["bw"], snap["d"], snap["fy"])
                pw_oracle = compute_pw_recovered(bundle["_oracle_pred"], bundle["_oracle_mask"],
                                                   snap["bw"], snap["d"], snap["fy"])
                pw_truthfree = compute_pw_recovered(bundle["_truth_free_pred"], bundle["_truth_free_mask"],
                                                      snap["bw"], snap["d"], snap["fy"])

        rows.append(pd.DataFrame({
            "row_id": np.arange(n), "split": split_label,
            "Vu_true": np.asarray(soly, dtype=float), "Vu_pred": Vu_pred,
            "As_fy_true": as_fy_true, "As_fy_rec_oracle": as_fy_oracle, "As_fy_rec_truthfree": as_fy_truthfree,
            "pw_true": pw_true, "pw_rec_oracle": pw_oracle, "pw_rec_truthfree": pw_truthfree,
            "sensitivity_dVu_dAsfy": sensitivity,
        }))
    return pd.concat(rows, ignore_index=True)


def make_run_id(model_label, result):
    """Deterministic-ish default run_id (experiment label isn't knowable
    here -- see `build_run_summary`'s own `experiment` param): combines a
    timestamp with the run's split seed so files from the same click don't
    collide, and so the seed is visible in the filename without opening the
    JSON."""
    seed = result.get("seed")
    return f"{model_label}_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"


def summary_to_json_bytes(summary):
    """`json.dumps` with a numpy-safe default (floats like np.float64 /
    np.inf / np.nan can appear throughout this module's output) -- plain
    `json.dumps` raises on those, and `inf`/`nan` are deliberately preserved
    as literals (they're meaningful "couldn't compute" / "degenerate"
    signals here, see `conditioning_ratio`/`unconservative_rate`), not
    silently coerced to 0 or null."""
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")
    return json.dumps(summary, indent=2, default=_default, allow_nan=True).encode("utf-8")
