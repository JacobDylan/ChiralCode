"""
Source GEP grid-search runner, ported from the "Source Model" cell of the
notebook. The notebook's Target Model and Transfer Model cells (and the
Data Availability Analysis built on top of them) have been dropped
entirely -- this app only ever evolves a GEP equation against a single
("Source") dataset; see config.py's module docstring.

Preserves the notebook's grid-search structure and selection logic exactly
(including cell-specific quirks noted inline), but:
  - replaces `plt.show()` with returned matplotlib Figures
  - replaces Google-Drive CSV paths with a local `cfg.results_dir`
  - replaces `IPython.display` expression-tree images with the simplified
    sympy expression as text (no graphviz dependency required)
  - reports progress via `progress_cb(current, total, message)`
  - can be cancelled via a `threading.Event` (`stop_event`)
"""
import numpy as np
from deap import tools
from sklearn.metrics import mean_absolute_error, r2_score

import gep_core
import fitness
import report
from state import state

import geppy as gep


class RunCancelled(Exception):
    pass


def _check_stop(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise RunCancelled("Run cancelled by user")


def _trans_score(score_type, toolbox, ind, feat, soly):
    func = toolbox.compile(ind)
    Yp = np.array(list(map(func, *feat)))
    if score_type == "R2":
        return r2_score(soly, Yp)
    elif score_type == "MAE":
        return -1 * mean_absolute_error(soly, Yp)
    elif score_type == "MSE":
        return -1 * float(np.mean((soly - Yp) ** 2))
    raise ValueError(f"Unknown score type: {score_type}")


def _select_from_populations(populations, toolbox, feat, soly, score_type, inversible_vars=(), var_names=None,
                              quality_gate_enabled=False, max_conditioning_ratio=10.0,
                              min_shuffle_improvement=0.1):
    """`populations`: flat list of populations (each a list of individuals).
    Returns (chosen_population, best_ind, per-individual scores of chosen
    pop, constraint_satisfied, quality_gate_satisfied).

    Inverse-problem fork addition: when `inversible_vars` is non-empty,
    `best_ind` is chosen only from individuals whose raw equation contains
    every inversible variable exactly once (see `fitness.
    individual_satisfies_inverse_constraint` -- the structural precondition
    for the Results/Report's inverse solve to even be attempted), still
    breaking ties by `score_type` same as the unconstrained case. This is a
    *hard* selection constraint on top of the existing *soft* training-time
    inverse-loss fitness penalty, which only nudges evolution towards
    invertible equations but never guarantees the actual best-scoring
    individual ends up being one.

    Second fork addition, layered on top of the first and only applied when
    `quality_gate_enabled`: among the structurally-eligible individuals,
    further restrict to ones that also pass `fitness.
    individual_passes_inverse_quality_gate` (a conditioning-ratio check plus
    a response-shuffle test -- see that function's docstring) -- added after
    a real validation run found a structurally-eligible equation whose
    "recovered" value for an inversible variable was actually driven by an
    unrelated confound in the data, not by the response at all. `var_names`
    (must line up positionally with `feat`'s columns) is required whenever
    `quality_gate_enabled` and `inversible_vars` are both non-empty.

    `chosen_pop` (used downstream for population-level CI stats) is always
    the *whole* population the winning individual came from, not just its
    eligible subset -- CI semantics (spread across the trained population)
    are unchanged either way.

    Both gates fail open, never closed: if no individual anywhere satisfies
    the structural constraint, falls back to the plain unconstrained
    selection; if the structural constraint is satisfied but no individual
    *also* clears the quality gate, falls back to the structural-only
    selection. A run never silently reports nothing just because every
    candidate happened to fail a gate -- the returned `constraint_satisfied`/
    `quality_gate_satisfied` flags tell the caller which fallback (if any)
    happened, so it can be logged/surfaced rather than failing silently.
    `quality_gate_satisfied` is `None` (not applicable) whenever
    `quality_gate_enabled` is False or `inversible_vars` is empty.
    """
    def score(ind):
        return _trans_score(score_type, toolbox, ind, feat, soly)

    if inversible_vars:
        eligible_per_pop = [
            [ind for ind in pop if fitness.individual_satisfies_inverse_constraint(ind, inversible_vars)]
            for pop in populations
        ]
        constraint_satisfied = any(eligible_per_pop)
    else:
        eligible_per_pop = None
        constraint_satisfied = True

    pool_per_pop = eligible_per_pop if constraint_satisfied and eligible_per_pop is not None else populations

    quality_gate_satisfied = None
    if inversible_vars and quality_gate_enabled and constraint_satisfied:
        quality_per_pop = [
            [ind for ind in pop if fitness.individual_passes_inverse_quality_gate(
                ind, toolbox, var_names, feat, soly, inversible_vars,
                max_conditioning_ratio=max_conditioning_ratio,
                min_shuffle_improvement=min_shuffle_improvement)]
            for pop in pool_per_pop
        ]
        quality_gate_satisfied = any(quality_per_pop)
        if quality_gate_satisfied:
            pool_per_pop = quality_per_pop

    best_per_pop = [max((score(ind) for ind in pool), default=float("-inf")) for pool in pool_per_pop]
    chosen_idx = best_per_pop.index(max(best_per_pop))
    chosen_pop = populations[chosen_idx]
    cand_pool = pool_per_pop[chosen_idx]
    cand_scores = [score(ind) for ind in cand_pool]
    best_ind = cand_pool[cand_scores.index(max(cand_scores))]
    scores = [score(ind) for ind in chosen_pop]
    return chosen_pop, best_ind, scores, constraint_satisfied, quality_gate_satisfied


def _report_split(cfg, pop, best_ind, toolbox, feat, soly, split_label, model_name, grid_info, seed, log):
    CI_scores, conf_int, fig_ci = report.confidence_interval(pop, toolbox, feat, soly, cfg.CI_z,
                                                               f"Confidence Interval: {model_name} on {split_label}")
    func = toolbox.compile(best_ind)
    Yp = np.array(list(map(func, *feat)))
    metrics, fig_scatter = report.metrics_and_scatter(soly, Yp, f"{model_name} on {split_label}: real vs predicted")
    csv_path = report.export_csv(cfg, metrics, grid_info, split_label, model_name, seed)
    log(f"[{model_name}] {split_label}: R2={metrics['R2']:.4f} MAE={metrics['MAE']:.4f} RMSE={metrics['RMSE']:.4f}")
    return {"metrics": metrics, "fig_ci": fig_ci, "fig_scatter": fig_scatter, "csv_path": csv_path,
            "conf_int": conf_int}


def _report_inverse_variable(cfg, pop, best_ind, var_name, other_names, other_cols, y_vals, true_vals,
                               split_label, model_name, grid_info, seed, log):
    """Inverse-problem fork addition: the per-variable, per-split counterpart
    to `_report_split` above, but for a recovered *inversible* variable
    instead of the forward response -- same shape of result dict (metrics /
    fig_ci / fig_scatter / csv_path / conf_int), plus `coverage` (the
    fraction of this split's rows the equation could actually be solved
    for) since that's new information with no forward-response equivalent.

    Uses `fitness.recover_inverse_variable`'s oracle-best-root convention
    (see that function's docstring, and fitness.py's module comment above
    `MAX_INVERSE_DEGREE`): this reports "how well CAN the equation be
    inverted for this variable", not a blind forward prediction. Per the
    earlier design discussion, unsolvable/invalid rows are dropped before
    computing metrics (not imputed with the training-time penalty), with
    `coverage` reported alongside so a low value is visible rather than
    hidden inside an inflated-looking error number.
    """
    expr_str = fitness.raw_symbolic_expr_str(best_ind)
    equations = fitness.inverse_solution_strings(var_name, other_names, expr_str, y_label=cfg.SRN[0])
    y_pred, valid_mask = fitness.recover_inverse_variable(best_ind, var_name, other_names, other_cols,
                                                            y_vals, true_vals, expr_str=expr_str)
    n = len(true_vals)
    coverage = float(valid_mask.mean()) if n else 0.0
    n_valid = int(valid_mask.sum())
    if n_valid < 2:
        log(f"[{model_name}] {split_label} inverse[{var_name}]: coverage={coverage:.1%} "
            f"-- too few recoverable rows to compute metrics")
        return {"coverage": coverage, "n_valid": n_valid, "metrics": None, "fig_ci": None,
                "fig_scatter": None, "csv_path": None, "conf_int": None, "equations": equations}

    true_valid, pred_valid = true_vals[valid_mask], y_pred[valid_mask]
    metrics, fig_scatter = report.metrics_and_scatter(
        true_valid, pred_valid,
        f"{model_name} on {split_label}: inverse-recovered {var_name} "
        f"(oracle-best-root, {coverage:.0%} coverage) vs actual")

    # Population-level CI, mirroring _report_split's forward-R2 version but
    # with each individual's score being its own oracle-best-root R2 for
    # this variable (same -0.1 floor convention as the forward CI).
    ci_scores = []
    for ind in pop:
        p_pred, p_mask = fitness.recover_inverse_variable(ind, var_name, other_names, other_cols,
                                                            y_vals, true_vals)
        if p_mask.sum() < 2:
            ci_scores.append(-0.1)
            continue
        ci_scores.append(max(r2_score(true_vals[p_mask], p_pred[p_mask]), -0.1))
    conf_int, fig_ci = report.confidence_interval_from_scores(
        ci_scores, cfg.CI_z, f"Confidence Interval: {model_name} on {split_label} (inverse: {var_name})")

    csv_path = report.export_csv(cfg, metrics, grid_info, split_label, model_name, seed,
                                  extra_cols={"Variable": var_name, "Coverage": coverage},
                                  filename_suffix=f"_inverse_{var_name}")
    log(f"[{model_name}] {split_label} inverse[{var_name}]: coverage={coverage:.1%} "
        f"R2={metrics['R2']:.4f} MAE={metrics['MAE']:.4f} RMSE={metrics['RMSE']:.4f}")
    return {"coverage": coverage, "n_valid": n_valid, "metrics": metrics, "fig_ci": fig_ci,
            "fig_scatter": fig_scatter, "csv_path": csv_path, "conf_int": conf_int, "equations": equations}


def _report_split_inverse_vars(cfg, var_names, pop, best_ind, feat, soly, split_label, model_name,
                                 grid_info, seed, log):
    """Loops `_report_inverse_variable` over every configured inversible
    variable for one split, matching `feat`'s own column order against
    `var_names` (both guaranteed aligned -- `feat` is always one of this
    model's own `*_list` arrays, compiled against a pset built from
    `var_names`). Returns {} (not None) when there's nothing configured, so
    callers can always do `result["inverse_vars"]` unconditionally."""
    inversible = [v for v in cfg.S_inversible_vars if v in var_names]
    out = {}
    for var_name in inversible:
        var_idx = var_names.index(var_name)
        other_names = tuple(n for n in var_names if n != var_name)
        other_idxs = [var_names.index(n) for n in other_names]
        other_cols = [feat[i] for i in other_idxs]
        true_vals = np.asarray(feat[var_idx], dtype=float)
        out[var_name] = _report_inverse_variable(cfg, pop, best_ind, var_name, other_names, other_cols,
                                                   soly, true_vals, split_label, model_name, grid_info,
                                                   seed, log)
    return out


def run_source_model(cfg, ctx, progress_cb=None, stop_event=None, log=print):
    link_range = [gep_core.LINKERS[n][0] for n in cfg.link_names]
    if len(link_range) != len(cfg.gene_range):
        raise ValueError("link_names and gene_range must have the same length (paired by position).")
    fitness_range = [fitness.SOURCE_FITNESS[n] for n in cfg.fitness_names]

    h_range, gene_range = cfg.h_range, cfg.gene_range
    tourn_range, pop_range, gen_range = cfg.tourn_range, cfg.pop_range, cfg.gen_range_s
    Val, kfold_seeds = cfg.Val, cfg.kfold_seeds

    # Inverse-problem fork only: resolved once per run (not per grid cell --
    # nothing here varies across the grid search), reassigned into `state`
    # alongside S_train_list/Y below so evaluate_MAE_GEP's inverse-aware
    # fitness term can read it. None (the default) when no inversible
    # variables are configured, in which case fitness is identical to
    # forward-only.
    inverse_spec = fitness.build_inverse_spec(
        ctx.S_variable_names, ctx.S_train_list, cfg.S_inversible_vars, cfg.inverse_loss_weight, ctx.Y,
        method=cfg.inverse_loss_method)

    duration_0 = (len(h_range) * len(gene_range) * len(fitness_range) * len(tourn_range)
                  * len(pop_range) * len(gen_range) * Val * len(kfold_seeds))
    current_0 = 0
    last = None

    for ks in range(len(kfold_seeds)):
        grid = {k: [] for k in ["score", "test_score_sum", "h", "gene", "link", "fitness",
                                 "tourn", "pop", "gen", "hof", "val", "fpop"]}
        for i in range(len(h_range)):
            for j in range(len(gene_range)):
                for l in range(len(fitness_range)):
                    for m in range(len(tourn_range)):
                        for nn in range(len(pop_range)):
                            for p in range(len(gen_range)):
                                score_rep_CV, test_score_CV = 0.0, 0.0
                                inner_hof, inner_val, inner_fpop = [], [], []
                                for q in range(Val):
                                    _check_stop(stop_event)
                                    pset = gep_core.build_primitive_set(ctx.S_variable_names, cfg.simp)
                                    individual_cls = gep_core.get_or_create_fitness_individual()
                                    toolbox = gep_core.build_toolbox(
                                        pset, h_range[i], gene_range[j], cfg.r_in, link_range[j],
                                        fitness_range[l], tourn_range[m], individual_cls)

                                    state.toolbox = toolbox
                                    state.S_train_list = ctx.S_train_list
                                    state.Y = ctx.Y
                                    state.PIML = cfg.PIML
                                    state.inverse_spec = inverse_spec

                                    pop = toolbox.population(n=pop_range[nn])
                                    hof = tools.HallOfFame(cfg.champs_in)
                                    stats = tools.Statistics(key=lambda ind: ind.fitness.values[0])
                                    stats.register("min", np.min)
                                    pop, _log = gep.gep_simple(pop, toolbox, n_generations=gen_range[p],
                                                                n_elites=1, stats=stats, hall_of_fame=hof,
                                                                verbose=False)
                                    record = stats.compile(pop)
                                    inner_fpop.append(pop)
                                    score_rep_CV += record["min"]

                                    obj = record["min"]
                                    test_score_CV += obj
                                    inner_hof.append(hof[0])
                                    inner_val.append(obj)

                                    current_0 += 1
                                    if progress_cb:
                                        progress_cb(current_0, duration_0,
                                                    f"Model: seed {ks + 1}/{len(kfold_seeds)}, "
                                                    f"case {current_0}/{duration_0}")

                                grid["score"].append(score_rep_CV / Val)
                                grid["test_score_sum"].append(test_score_CV / Val)
                                grid["h"].append(h_range[i]); grid["gene"].append(gene_range[j])
                                grid["link"].append(link_range[j]); grid["fitness"].append(fitness_range[l])
                                grid["tourn"].append(tourn_range[m]); grid["pop"].append(pop_range[nn])
                                grid["gen"].append(gen_range[p])
                                grid["hof"].append(inner_hof); grid["val"].append(inner_val)
                                grid["fpop"].append(inner_fpop)

        o_best = grid["test_score_sum"].index(min(grid["test_score_sum"]))
        # Always select the final individual using the Source dataset's own
        # train+val data (equivalent to the old `dat_type_s="trainval_s"`
        # option) -- this used to default to `"trainval_tt"`, a Target-data
        # key, meaning the "Source" model's final individual was actually
        # being chosen by scoring against Target data. With Target gone
        # entirely, there is only ever one sensible choice left anyway.
        feat, soly = ctx.S_train_whole_list, ctx.Y_train_whole_list
        Source_pop, best_ind, best_ind_selection, inverse_constraint_ok, inverse_quality_ok = _select_from_populations(
            grid["fpop"][o_best], state.toolbox, feat, soly, cfg.Trans_type, cfg.S_inversible_vars,
            var_names=ctx.S_variable_names,
            quality_gate_enabled=cfg.inverse_quality_gate_enabled,
            max_conditioning_ratio=cfg.inverse_quality_max_conditioning_ratio,
            min_shuffle_improvement=cfg.inverse_quality_min_shuffle_improvement)

        if cfg.S_inversible_vars:
            if inverse_constraint_ok:
                if cfg.inverse_quality_gate_enabled:
                    if inverse_quality_ok:
                        log(f"[Model] best individual contains every inversible variable "
                            f"({', '.join(cfg.S_inversible_vars)}) exactly once AND passed the inverse "
                            f"quality gate (conditioning ratio <= {cfg.inverse_quality_max_conditioning_ratio:g}, "
                            f"response-shuffle test) -- eligible for inverse solve with a genuine, not just "
                            f"structural, dependence on the response.")
                    else:
                        log(f"[Model] WARNING: every trained individual containing every inversible variable "
                            f"({', '.join(cfg.S_inversible_vars)}) exactly once FAILED the inverse quality "
                            f"gate (conditioning ratio / response-shuffle test) -- falling back to the "
                            f"structural-only selection. This individual's inverse-recovered values may be "
                            f"driven by a confound in the data rather than a genuine dependence on the "
                            f"response; treat recovered metrics for this variable with caution.")
                else:
                    log(f"[Model] best individual contains every inversible variable "
                        f"({', '.join(cfg.S_inversible_vars)}) exactly once -- eligible for inverse solve.")
            else:
                log(f"[Model] WARNING: no trained individual contained every inversible variable "
                    f"({', '.join(cfg.S_inversible_vars)}) exactly once -- falling back to the "
                    f"unconstrained best-scoring individual. Its inverse-recovered equation/metrics "
                    f"for this variable will likely be unavailable (0% coverage) in the results below.")

        try:
            simplified_sympy = gep.simplify(best_ind)
            simplified_expr = str(simplified_sympy)
        except Exception as e:
            simplified_sympy = None
            simplified_expr = f"<could not simplify: {e}>"
        log(f"[Model] simplified best individual: {simplified_expr}")
        log(f"[Model] selection score ({cfg.Trans_type}) of best ind: {max(best_ind_selection):.4f}")

        grid_info = {"head": grid["h"][o_best], "gene": grid["gene"][o_best],
                     "tournsize": grid["tourn"][o_best], "pop_size": grid["pop"][o_best],
                     "generations": grid["gen"][o_best], "Trans_type": cfg.Trans_type,
                     "EQ": simplified_expr}
        seed = kfold_seeds[ks]

        splits = {
            "Train": (ctx.S_train_list, ctx.Y),
            "Val": (ctx.S_val_list, ctx.Y_val),
            "Test": (ctx.S_test_list, ctx.Y_test),
            "Whole": (ctx.S_whole_list, ctx.dataset_Cs),
        }
        results = {}
        for label, (f_, s_) in splits.items():
            results[label] = _report_split(cfg, Source_pop, best_ind, state.toolbox, f_, s_,
                                            label, "Model", grid_info, seed, log)
            # Inverse-problem fork only (Source model only, for now -- see
            # fitness.py's module comment and app.py's "2. Response &
            # Feature Variables" controls): always present, {} when no
            # inversible variables are configured.
            results[label]["inverse_vars"] = _report_split_inverse_vars(
                cfg, ctx.S_variable_names, Source_pop, best_ind, f_, s_, label, "Model",
                grid_info, seed, log)

        last = {
            "population": Source_pop, "best_ind": best_ind, "toolbox": state.toolbox,
            "simplified_expr": simplified_expr, "simplified_sympy": simplified_sympy,
            "grid": grid, "o_best": o_best, "results": results, "seed": seed,
            # Inverse-problem fork only: whether `best_ind` actually satisfied the
            # inverse-selection constraint (see `_select_from_populations`) -- False
            # means every trained individual failed it and this is the unconstrained
            # fallback, so inverse-recovered metrics for this run are likely empty.
            "inverse_constraint_satisfied": inverse_constraint_ok,
            # Inverse-problem fork only: whether `best_ind` also passed the inverse
            # quality gate (conditioning ratio + response-shuffle test) -- None if
            # the gate was off (cfg.inverse_quality_gate_enabled=False) or there were
            # no inversible variables configured, False if it was on but every
            # structurally-eligible individual failed it (fell back to the
            # structural-only selection -- treat recovered metrics with caution).
            "inverse_quality_gate_satisfied": inverse_quality_ok,
        }

    return last

