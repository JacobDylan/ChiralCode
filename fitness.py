"""
Fitness functions ported from the "Fitness Functions" cell of the notebook.
Behavior is preserved exactly; only the source of `toolbox`, `S_train_list`,
`Y` and `PIML` changed from bare notebook globals to `state.<name>` (see
state.py) so the app can rerun this code safely across Streamlit reruns /
multiple grid-search cells.

Known, inherited-from-the-notebook quirks (kept as-is for fidelity):
- PIML == 'Beam' / 'Column' branches reference a `phys_train` array that is
  never computed anywhere in the original notebook. Selecting those PIML
  modes will raise, exactly as it would in the source notebook.

Inverse-problem fork addition (no notebook/upstream equivalent): see the
"Inverse-problem fitness" section below for `build_inverse_spec` and
`_inverse_loss`, wired into `evaluate_MAE_GEP` only, for now (Source model
only -- see app.py's "Inversible variable(s)" / "Inverse loss weight"
controls in "2. Response & Feature Variables"). `recover_inverse_variable`
is the same solve machinery exposed as a standalone, `state`-independent
function, for reporting inverse-recovered values on arbitrary splits (used
by models.py's results reporting, outside the training hot path).
"""
import sympy
import numpy as np
from functools import lru_cache
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sympy import symbols

import geppy as gep
from geppy.core.symbol import Function, Terminal, SymbolTerminal
from geppy.support.simplification import DEFAULT_SYMBOLIC_FUNCTION_MAP
from state import state

mm, N, M, mpa, Kg, S = symbols("mm, N, M, mpa, Kg, S")


def evaluate_MAE_GEP(individual):
    toolbox = state.toolbox
    func = toolbox.compile(individual)
    Yp = np.array(list(map(func, *state.S_train_list)))
    if state.PIML == "Default":
        pass
    elif state.PIML in ("Beam", "Column"):
        Yp = Yp + state.phys_train
    forward_error = mean_absolute_error(state.Y, Yp)
    # Inverse-problem fork only: when an inverse term is actually being
    # added below, put it on equal footing with forward_error first --
    # forward_error is raw response-units MAE (could be O(10)-O(1000)+
    # depending on the dataset), while _inverse_loss is std-normalized per
    # variable and capped at UNSOLVABLE_PENALTY_STD_MULTIPLE (3.0) * weight.
    # Without this, forward_error's natural across-individual variance
    # swamps the inverse term at any weight that doesn't also wreck forward
    # accuracy once it's finally large enough to compete -- selection ends
    # up barely informed by inverse recoverability at all. Dividing by
    # std(Y) here (spec["y_std"], precomputed once per run in
    # build_inverse_spec) puts both terms in comparable std-normalized
    # relative-error units, so `weight` means the same thing regardless of
    # the response variable's raw scale. No-op (raw MAE, unchanged
    # behavior) whenever no inverse variables are configured.
    spec = state.inverse_spec
    if spec:
        forward_error = forward_error / spec["y_std"]
    return (forward_error + _inverse_loss(individual, func=func, Yp=Yp),)


def evaluate_Round_MAE_GEP(individual):
    toolbox = state.toolbox
    func = toolbox.compile(individual)
    Yp = np.round(np.array(list(map(func, *state.S_train_list))))
    if state.PIML == "Default":
        pass
    elif state.PIML in ("Beam", "Column"):
        Yp = Yp + state.phys_train
    return (mean_absolute_error(state.Y, Yp),)


def evaluate_Round_Acc_GEP(individual):
    toolbox = state.toolbox
    func = toolbox.compile(individual)
    Yp = np.round(np.array(list(map(func, *state.S_train_list))))
    accuracy = accuracy_score(state.Y, Yp)
    return (1 - accuracy,)


def evaluate_Ceil_Acc_GEP(individual):
    toolbox = state.toolbox
    func = toolbox.compile(individual)
    Yp = np.ceil(np.array(list(map(func, *state.S_train_list))))
    accuracy = accuracy_score(state.Y, Yp)
    return (1 - accuracy,)


def evaluate_Round_F1_GEP(individual):
    toolbox = state.toolbox
    func = toolbox.compile(individual)
    Yp = np.round(np.array(list(map(func, *state.S_train_list))))
    f1 = f1_score(state.Y, Yp, average="weighted")
    return (1 - f1,)


def evaluate_Ceil_F1_GEP(individual):
    toolbox = state.toolbox
    func = toolbox.compile(individual)
    Yp = np.ceil(np.array(list(map(func, *state.S_train_list))))
    f1 = f1_score(state.Y, Yp, average="weighted")
    return (1 - f1,)


def evaluate_unitMAE_GEP(individual):
    toolbox = state.toolbox
    func = toolbox.compile(individual)
    Yp = np.array(list(map(func, *state.S_train_list)))
    a = gep.simplify(individual)
    a = (a.subs("BW", M).subs("B", M).subs("H", M).subs("D", M).subs("FY", Kg / (M * S ** 2))
         .subs("AG", M).subs("FC", Kg / (M * S ** 2)).subs("PW", 1).subs("BEAR", M)
         .subs("AMV", M).subs("ASTM", M).subs("AD", 1))
    expr2 = (Kg * M) / (S ** 2)
    temp_ans = mean_absolute_error(state.Y, Yp)
    if a != expr2:
        temp_ans += 0.1 * temp_ans
    return (temp_ans,)


# Named registry so the UI can offer dropdowns / multiselects.
SOURCE_FITNESS = {
    "MAE (evaluate_MAE_GEP)": evaluate_MAE_GEP,
    "Rounded MAE (evaluate_Round_MAE_GEP)": evaluate_Round_MAE_GEP,
    "Rounded Accuracy (evaluate_Round_Acc_GEP)": evaluate_Round_Acc_GEP,
    "Ceiling Accuracy (evaluate_Ceil_Acc_GEP)": evaluate_Ceil_Acc_GEP,
    "Rounded F1 (evaluate_Round_F1_GEP)": evaluate_Round_F1_GEP,
    "Ceiling F1 (evaluate_Ceil_F1_GEP)": evaluate_Ceil_F1_GEP,
    "Unit-aware MAE (evaluate_unitMAE_GEP)": evaluate_unitMAE_GEP,
}


# ---------------------------------------------------------------------------
# Inverse-problem fitness (fork addition, no notebook/upstream equivalent)
# ---------------------------------------------------------------------------
#
# Goal: besides scoring an individual's equation on predicting the response
# forward (as every evaluate_* function above already does), also score it on
# whether the *same* equation can be solved for one or more of the user's
# chosen "inversible variables" (config.py's S_inversible_vars), given the
# true response and the other features -- and penalize equations that can't
# be. Combined as a weighted sum (config.py's inverse_loss_weight):
#
#   fitness = forward_error + weight * mean_j(normalized_inverse_error_j)
#
# This evaluates on *every* individual, *every* generation, so the two
# choices below exist specifically to keep it tractable:
#
# - The primitive set is restricted to +, -, *, protected / (gep_core's
#   `simp` flag, locked on in the UI for now -- see app.py's "7. Misc").
#   That guarantees that clearing denominators (`sympy.together`) always
#   leaves a genuine *polynomial* in the inversible variable -- never a
#   transcendental equation -- so there's always a well-defined notion of
#   "degree" to gate on below.
# - MAX_INVERSE_DEGREE caps that degree at 2 (linear/quadratic). Degree 3-4
#   *do* have closed-form solutions (Cardano/Ferrari), but naively
#   lambdify-ing them and evaluating with plain numpy floats is numerically
#   unreliable for real roots that only exist via intermediate complex
#   arithmetic (the textbook "casus irreducibilis" problem) -- silently
#   wrong recovered values would be worse than just flagging them
#   unsolvable. Degree >= 5 has no general closed-form solution at all
#   (Abel-Ruffini). Revisit if cubic/quartic support is ever needed (it
#   would need per-row numeric root isolation instead of one lambdified
#   formula, which is slower).
# - Solve results are memoized (`_solve_inverse_cached`) by the expression's
#   string form, not the raw individual -- different individuals (genotypes)
#   that reduce to the same equation (phenotype) reuse one solve.
# - The symbolic expression itself is built by `_raw_symbolic_expr`, *not*
#   `gep.simplify` -- profiling showed `gep.simplify` alone was ~85% of this
#   feature's total runtime (it calls `sympy.simplify()` once per *internal
#   node* while walking an individual's expression tree, not once per
#   individual -- an expensive implementation detail of geppy's own
#   `simplify()`, unrelated to anything below). `_raw_symbolic_expr` builds
#   the exact same expression (same primitive -> sympy mapping, same gene
#   linking) but skips every one of those per-node simplify() calls --
#   `_solve_inverse_cached` already normalizes via `together`/`Poly` anyway,
#   so a pre-simplified input was never actually needed.
MAX_INVERSE_DEGREE = 2
UNSOLVABLE_PENALTY_STD_MULTIPLE = 3.0
# The finite-difference nudge size used by both `_sensitivity_inverse_loss`
# (training) and `median_sensitivity`/`finite_diff_sensitivity_array`
# (reporting/export's conditioning diagnostics and per-row predictions.csv
# column) -- one named constant instead of the same literal `1e-3` repeated
# in both places, so a run's exported `eta` field is guaranteed to describe what was actually used, even though it
# isn't a user-configurable knob today.
SENSITIVITY_DELTA_STD_FRACTION = 1e-3


INVERSE_LOSS_METHODS = ("recovery", "sensitivity")


def build_inverse_spec(var_names, train_list, inversible_vars, weight, y_vals, method="recovery"):
    """Resolve config.py's `S_inversible_vars`/`inverse_loss_weight` into the
    per-run spec that `state.inverse_spec` holds and `_inverse_loss` reads at
    every fitness evaluation. Call this once per model run (not per grid
    cell -- nothing here depends on the grid search itself), right before
    assigning `state.S_train_list`/`state.Y`, the same way those are set.

    `var_names` must be in the same order as `train_list`'s columns (i.e.
    `ctx.S_variable_names` paired with `ctx.S_train_list`). `y_vals` is the
    same training response array that gets assigned to `state.Y` -- used
    only to precompute `std(Y)` once here, so `evaluate_MAE_GEP` can
    normalize `forward_error` onto the same relative scale as the
    (already std-normalized) inverse term before combining them.

    `method` picks which training-time inverse-loss implementation
    `_inverse_loss` dispatches to (see `INVERSE_LOSS_METHODS`):
    - "recovery" (the original approach): symbolically solve the equation
      for the variable (SymPy, same machinery the Results UI/report use for
      the rearranged-equation display) and score the oracle-best-root
      recovered value's error against the true value. Faithful to what's
      actually reported, but expensive (paid at every fitness evaluation,
      not just once at the end for reporting) and, as diagnosed via a real
      validation run, can still score an equation as "fine" even when the
      variable has almost no real influence on the response -- if the
      variable's natural scale is tiny relative to the forward fit's
      residual noise, *any* equation shape gets swamped by that noise once
      inverted, independent of how the error is aggregated (MAE/RMSE).
    - "sensitivity" (the new approach): skip solving entirely during
      training. Estimate |dResponse/dVariable| via one cheap finite-
      difference nudge through the already-compiled forward function (pure
      numpy, no SymPy), then approximate the implied recovery error as
      forward_error / sensitivity -- directly targeting the actual root
      cause above (weak lever-arm on a variable relative to the response's
      own noise) instead of inferring it indirectly from recovered-value
      error. Much cheaper (no symbolic algebra in the hot path at all), at
      the cost of being a local-linear approximation rather than an exact
      solve.
    Both read from this same `spec` dict and are selectable per-run (see
    `Config.inverse_loss_method` / app.py's method selector) --
    reporting (`recover_inverse_variable`, the Results UI/report's
    equation display) is unaffected by this choice either way, since that
    always runs the "recovery"-style exact solve, just once per split
    instead of at every fitness evaluation.

    Returns None if there's nothing to do -- no inversible variables picked,
    or weight == 0 -- in which case `_inverse_loss` is a no-op and fitness is
    identical to forward-only, not just approximately so.
    """
    chosen = [v for v in inversible_vars if v in var_names]
    if not chosen or not weight:
        return None
    if method not in INVERSE_LOSS_METHODS:
        method = "recovery"
    # A symbol standing in for the true response value in the solved
    # equation (e.g. `expr(other features) = Y_RESPONSE`); must not collide
    # with any actual feature name.
    y_symbol_name = "Y_RESPONSE"
    while y_symbol_name in var_names:
        y_symbol_name += "_"
    variables = []
    for v in chosen:
        col_idx = var_names.index(v)
        std = float(np.std(train_list[col_idx]))
        if not np.isfinite(std) or std < 1e-12:
            std = 1.0  # degenerate (near-constant) column -- fall back to raw-units scoring for it
        variables.append({
            "name": v, "col_idx": col_idx, "std": std,
            "penalty": UNSOLVABLE_PENALTY_STD_MULTIPLE * std,
        })
    y_std = float(np.std(y_vals))
    if not np.isfinite(y_std) or y_std < 1e-12:
        y_std = 1.0  # degenerate (near-constant) response -- fall back to raw-units scoring
    return {
        "var_names": tuple(var_names), "y_symbol_name": y_symbol_name,
        "variables": variables, "weight": float(weight), "y_std": y_std, "method": method,
    }


@lru_cache(maxsize=4096)
def _solve_inverse_cached(var_name, other_names, y_symbol_name, expr_str):
    """Symbolically solve `expr(var_name, *other_names) == Y` for `var_name`,
    where `expr_str` is the individual's own simplified sympy expression
    (see `gep.simplify`) as a string. Returns ("roots", (numpy-vectorized
    fn, ...)) -- one lambdified function of (*other_symbols, Y) per real
    algebraic branch -- or ("unsolvable", None) if `var_name` doesn't appear,
    the equation isn't polynomial in it even after clearing denominators, or
    its degree is outside [1, MAX_INVERSE_DEGREE].
    """
    xj = sympy.Symbol(var_name)
    y_sym = sympy.Symbol(y_symbol_name)
    try:
        expr = sympy.sympify(expr_str)
        # Hang-avoidance guard (centralized here so every caller of this
        # cached solve -- training's `_recovery_inverse_loss` *and* the
        # reporting/export path's `recover_inverse_variable` /
        # `recover_inverse_variable_truth_free` / `inverse_degree_and_branches`
        # / `final_population_invertible_frac` -- is protected, not just the
        # training hot path): if `var_name` shows up more than once in the
        # expression, skip straight to "unsolvable" instead of clearing
        # denominators that depend on it. `sympy.together`/`Poly`/
        # `sympy.roots()` below can blow up to an effectively unbounded
        # runtime on a multi-occurrence expression -- its quadratic-formula
        # coefficients are themselves large multivariate symbolic
        # expressions, since every *other* variable is still a bare symbol
        # here, not a number -- observed in practice to freeze a whole
        # grid-search cell for 12+ hours on a single individual.
        # `_recovery_inverse_loss` also pre-checks this itself (so it never
        # even reaches here for a repeat offender), but the reporting/export
        # path had no such guard before this was added, hence this fix
        # living at the shared chokepoint instead of (only) the caller.
        if expr.count(xj) > 1:
            return ("unsolvable", None)
        numerator, _denominator = sympy.fraction(sympy.together(expr - y_sym))
        poly = sympy.Poly(numerator, xj)
    except Exception:
        return ("unsolvable", None)
    degree = poly.degree()
    if degree < 1 or degree > MAX_INVERSE_DEGREE:
        return ("unsolvable", None)
    try:
        root_exprs = list(sympy.roots(poly, xj).keys())
    except Exception:
        return ("unsolvable", None)
    if not root_exprs:
        return ("unsolvable", None)
    other_symbols = [sympy.Symbol(n) for n in other_names]
    try:
        fns = tuple(sympy.lambdify(other_symbols + [y_sym], root, modules="numpy") for root in root_exprs)
    except Exception:
        return ("unsolvable", None)
    return ("roots", fns)


def _raw_kexpression_to_sympy(kexpr, symbolic_function_map):
    """Exactly `geppy.support.simplification._simplify_kexpression`'s
    tree-walk (same level-order K-expression reconstruction, same
    `symbolic_function_map` lookup), minus its `sp.simplify(r)` call at
    every internal function node -- see the module-level comment above
    `MAX_INVERSE_DEGREE` for why that call is safe to drop here."""
    assert len(kexpr) > 0
    if len(kexpr) == 1:
        t = kexpr[0]
        if t.value is None:
            return sympy.Symbol(t.name)
        return t.value
    kexpr = kexpr[:]
    for i in reversed(range(len(kexpr))):
        p = kexpr[i]
        if isinstance(p, Function):
            sym_func = symbolic_function_map[p.name]
            args = []
            for _ in range(p.arity):
                t = kexpr.pop()
                if isinstance(t, Terminal):
                    if isinstance(t, SymbolTerminal):
                        args.append(sympy.Symbol(t.name))
                    else:
                        args.append(t.value)
                else:
                    args.append(t)
            kexpr[i] = sym_func(*reversed(args))
    return kexpr[0]


def _raw_symbolic_expr(individual):
    """Build the same symbolic expression `gep.simplify(individual)` would,
    without its expensive per-node simplification passes -- see the
    module-level comment above `MAX_INVERSE_DEGREE`. `individual` is always
    a (possibly multigenic) `geppy.Chromosome` in this codebase (that's what
    `gep_core.get_or_create_fitness_individual` registers as DEAP's
    Individual class), so this only needs to handle that case -- not the
    bare KExpression/Gene cases `gep.simplify` also accepts."""
    symbolic_function_map = DEFAULT_SYMBOLIC_FUNCTION_MAP
    if len(individual) == 1:
        raw = _raw_kexpression_to_sympy(individual[0].kexpression, symbolic_function_map)
    else:
        sub_exprs = [_raw_kexpression_to_sympy(g.kexpression, symbolic_function_map) for g in individual]
        try:
            linker = symbolic_function_map[individual.linker.__name__]
        except Exception:
            linker = individual.linker
        raw = linker(*sub_exprs)
    # `_raw_kexpression_to_sympy` can bottom out at a bare Python int/float
    # instead of a sympy object -- e.g. a single-terminal gene that's just a
    # constant (`t.value`, returned as-is), or a function node built entirely
    # from constant terminals (e.g. `operator.add(2, 3) == 5`, plain Python
    # arithmetic, no sympy object ever created). Every caller of this
    # function (`_recovery_inverse_loss`, `individual_satisfies_inverse_
    # constraint`, etc.) assumes a sympy expression and calls sympy-only
    # methods on it (e.g. `.count()`), which raise AttributeError on a bare
    # int/float. `sympy.sympify` is a cheap no-op if `raw` is already a
    # sympy object, so this costs nothing in the common case.
    return sympy.sympify(raw)


def raw_symbolic_expr_str(individual):
    """Public wrapper around `_raw_symbolic_expr` + `str()`, with the same
    exception-safety `recover_inverse_variable` uses internally -- lets
    callers outside this module (e.g. models.py's reporting code, wanting
    to display the rearranged equation) get an individual's symbolic
    expression string without reaching into the leading-underscore
    internal helper directly. Returns None if it can't be built."""
    try:
        return str(_raw_symbolic_expr(individual))
    except Exception:
        return None


def individual_satisfies_inverse_constraint(individual, inversible_vars):
    """Structural pre-check for the final model-selection step (models.py's
    `_select_from_populations`): True iff `individual`'s raw symbolic
    expression (the same `_raw_symbolic_expr` form that `_report_inverse_
    variable` actually solves at report time via `raw_symbolic_expr_str` --
    not the separately-simplified `gep.simplify` form) contains *every* one
    of `inversible_vars` exactly once.

    This mirrors `_solve_inverse_cached`'s own hard requirements: a variable
    that's absent gets degree 0 there (fails its `degree < 1` check), and
    `expr.count(xj) > 1` is an explicit "unsolvable" short-circuit (see that
    function's docstring for why -- multi-occurrence expressions can blow up
    `sympy.roots()`'s runtime). So an individual that fails this check can
    never actually be inverted for that variable in the Results/Report's
    rearranged-equation display, no matter how it scored during training.

    This exists to add a *hard* constraint at final-selection time on top of
    the existing *soft* training-time inverse-loss penalty
    (`cfg.inverse_loss_weight`), which only nudges evolution toward
    invertible equations but never guarantees the actual best-scoring
    individual ends up being one.

    Returns True (vacuously -- nothing to check) when `inversible_vars` is
    empty, so this is a no-op for ordinary forward-only runs.
    """
    if not inversible_vars:
        return True
    try:
        expr = _raw_symbolic_expr(individual)
    except Exception:
        return False
    for var_name in inversible_vars:
        if expr.count(sympy.Symbol(var_name)) != 1:
            return False
    return True


def individual_passes_inverse_quality_gate(individual, toolbox, var_names, feat_cols, y_vals, inversible_vars,
                                            max_conditioning_ratio=10.0, min_shuffle_improvement=0.1,
                                            rng_seed=0):
    """Second, *numeric* selection-time gate, meant to run on top of (not
    instead of) `individual_satisfies_inverse_constraint`. That structural
    check only verifies a variable *can* be algebraically solved for -- it
    says nothing about whether the equation's dependence on that variable is
    big enough to be real, or whether a successful-looking recovery is
    actually driven by the response at all. Diagnosed via a real validation
    run: an equation passed the "exactly once" check by burying the
    inversible variable in a near-singular term (e.g. dividing by something
    that's almost always huge), so its effect on the forward prediction was
    negligible -- and its "recovered" value only tracked ground truth
    because of an unrelated confound in the data (e.g. bigger examples
    tending to have a bigger value of that variable for reasons having
    nothing to do with the modeled response), not because the equation
    actually used the response to invert anything.

    For every variable in `inversible_vars` (all must pass, same
    all-or-nothing convention as `individual_satisfies_inverse_constraint`):

    1. Conditioning-ratio check: `conditioning_ratio(forward_mae,
       median_sensitivity(...), std(var))` must not exceed
       `max_conditioning_ratio`. This is the exact same diagnostic already
       computed for reporting/export --
       a ratio near 1 means the equation's lever-arm on this variable is
       healthy relative to the forward fit's own residual noise; a large
       ratio means that lever-arm is weak enough that any inversion is
       mostly just amplifying noise.

    2. Response-shuffle check: recompute the recovery (the same oracle-
       best-root solve `recover_inverse_variable` does for reporting) with
       `y_vals` permuted across rows -- i.e. decoupled from both
       `true_vals` and the other features -- and require the *real*
       recovery's mean absolute error to beat the *shuffled* recovery's by
       at least `min_shuffle_improvement` (a fraction, e.g. 0.1 = 10%
       lower). If shuffling the response barely hurts recovery accuracy,
       the equation isn't actually using the response to invert -- whatever
       else is going on, that's not a genuine inverse relationship. This is
       a permutation-importance-style causal check: it's the only one of
       the two that specifically targets "structurally present but
       functionally decorative," rather than a general sensitivity proxy
       that a differently-shaped confound could in principle still slip
       past.

    Returns True vacuously (nothing to check) when `inversible_vars` is
    empty. Returns False (fails closed, not open) on any error -- an
    individual whose quality can't even be evaluated shouldn't be trusted
    just because the check itself broke.

    This is deliberately only ever applied to individuals that already
    passed `individual_satisfies_inverse_constraint` (see models.py's
    `_select_from_populations`) -- it does not re-check solvability itself
    (an unsolvable equation already fails here anyway, via an all-False
    `valid_mask` from `recover_inverse_variable`), it only adds a quality bar
    on top.
    """
    if not inversible_vars:
        return True
    try:
        func = toolbox.compile(individual)
    except Exception:
        return False
    y_arr = np.asarray(y_vals, dtype=float)
    try:
        with np.errstate(all="ignore"):
            Yp = np.array(list(map(func, *feat_cols)), dtype=float)
    except Exception:
        return False
    finite_fwd = np.isfinite(Yp) & np.isfinite(y_arr)
    if not finite_fwd.any():
        return False
    forward_mae = float(np.mean(np.abs(Yp[finite_fwd] - y_arr[finite_fwd])))

    try:
        expr_str = str(_raw_symbolic_expr(individual))
    except Exception:
        return False

    rng = np.random.RandomState(rng_seed)
    var_names = list(var_names)

    for var_name in inversible_vars:
        if var_name not in var_names:
            return False
        col_idx = var_names.index(var_name)
        true_vals = np.asarray(feat_cols[col_idx], dtype=float)
        other_names = tuple(n for n in var_names if n != var_name)
        other_cols = [feat_cols[var_names.index(n)] for n in other_names]

        # 1) Conditioning ratio.
        median_sens = median_sensitivity(toolbox, individual, var_names, feat_cols, var_name, func=func)
        var_std = float(np.std(true_vals))
        if not np.isfinite(var_std) or var_std < 1e-12:
            var_std = 1.0
        ratio = conditioning_ratio(forward_mae, median_sens, var_std)
        if not np.isfinite(ratio) or ratio > max_conditioning_ratio:
            return False

        # 2) Response-shuffle test.
        y_pred, valid_mask = recover_inverse_variable(
            individual, var_name, other_names, other_cols, y_arr, true_vals, expr_str=expr_str)
        y_shuffled = rng.permutation(y_arr)
        y_pred_shuf, valid_mask_shuf = recover_inverse_variable(
            individual, var_name, other_names, other_cols, y_shuffled, true_vals, expr_str=expr_str)
        valid_both = valid_mask & valid_mask_shuf
        if not valid_both.any():
            return False
        with np.errstate(all="ignore"):
            real_err = float(np.mean(np.abs(y_pred[valid_both] - true_vals[valid_both])))
            shuffled_err = float(np.mean(np.abs(y_pred_shuf[valid_both] - true_vals[valid_both])))
        if not np.isfinite(real_err) or not np.isfinite(shuffled_err):
            return False
        if real_err > shuffled_err * (1.0 - min_shuffle_improvement):
            return False
    return True


@lru_cache(maxsize=512)
def _inverse_solution_strings_cached(var_name, other_names, y_symbol_name, expr_str):
    """Same symbolic solve as `_solve_inverse_cached` (same primitive-
    restricted, degree<=2-capped polynomial solve -- see the module
    comment above `MAX_INVERSE_DEGREE`), but kept as its own separately-
    cached helper -- purely for display (Results UI / report), called at
    most once per split per variable, never from the training hot path --
    so it can never change `_solve_inverse_cached`'s return contract or
    cache population relied on by `_inverse_loss`/`recover_inverse_variable`.
    Returns a tuple of root-expression strings (empty if unsolvable)."""
    xj = sympy.Symbol(var_name)
    y_sym = sympy.Symbol(y_symbol_name)
    try:
        expr = sympy.sympify(expr_str)
        numerator, _denominator = sympy.fraction(sympy.together(expr - y_sym))
        poly = sympy.Poly(numerator, xj)
    except Exception:
        return ()
    degree = poly.degree()
    if degree < 1 or degree > MAX_INVERSE_DEGREE:
        return ()
    try:
        root_exprs = list(sympy.roots(poly, xj).keys())
    except Exception:
        return ()
    return tuple(str(r) for r in root_exprs)


def inverse_solution_strings(var_name, other_names, expr_str, y_label=None):
    """Human-readable "<var_name> = <rearranged equation>" string(s) for
    display in the Results UI/report -- one per real algebraic root branch
    (1 for a linear solve, up to 2 for quadratic). Returns [] if unsolvable
    (nothing to show).

    `y_label`, if given (e.g. the dataset's actual response column name,
    like "Vu"), is substituted in for the internal response placeholder
    symbol purely for display -- it never affects solving or caching.
    """
    if expr_str is None:
        return []
    other_names = tuple(other_names)
    all_names = (var_name,) + other_names
    y_symbol_name = "Y_RESPONSE"
    while y_symbol_name in all_names:
        y_symbol_name += "_"
    root_strs = _inverse_solution_strings_cached(var_name, other_names, y_symbol_name, expr_str)
    out = []
    for s in root_strs:
        if y_label:
            s = s.replace(y_symbol_name, y_label)
        out.append(f"{var_name} = {s}")
    return out


def recover_inverse_variable(individual, var_name, other_names, other_cols, y_vals, true_vals, expr_str=None):
    """Standalone, `state`-independent counterpart to the per-variable solve
    step inside `_inverse_loss` -- the "front half" needed to report
    inverse-recovered values outside the training hot path (e.g. on a held-
    out split, for an arbitrary individual, not just whatever
    `state.S_train_list`/`state.Y` happen to be set to right now).

    Symbolically solves `individual`'s equation for `var_name` given the
    *other* feature columns (`other_names`/`other_cols`, same order) and the
    response (`y_vals`), then recovers one predicted value per row by
    picking -- per row -- whichever real algebraic root lands closest to
    that row's `true_vals`. This "oracle-best-root" convention is the same
    one training's fitness term optimizes against (see module comment
    above `MAX_INVERSE_DEGREE`): it answers "how well CAN this equation be
    inverted for this variable", not "what would this equation blindly
    predict without seeing the true value" -- callers displaying this
    (Results UI / report) should label it accordingly and show the
    returned coverage (`valid_mask.mean()`) alongside it, rather than
    presenting it as an ordinary blind prediction.

    `expr_str` lets a caller that already built `individual`'s symbolic
    expression (e.g. `_inverse_loss`, looping over several variables for
    the same individual) pass it in once instead of rebuilding it per
    variable; left as None, it's computed here via `_raw_symbolic_expr`.

    Returns `(y_pred, valid_mask)`, both length `len(true_vals)` numpy
    arrays. `y_pred` is only meaningful where `valid_mask` is True (0.0
    elsewhere, a placeholder) -- `valid_mask` is all-False when the
    equation can't be solved for `var_name` at all, or when every row's
    candidate root(s) were invalid (non-finite/complex) for every branch.
    """
    true_vals = np.asarray(true_vals, dtype=float)
    n = true_vals.shape[0]
    y_pred = np.zeros(n)
    valid_mask = np.zeros(n, dtype=bool)

    if expr_str is None:
        try:
            expr_str = str(_raw_symbolic_expr(individual))
        except Exception:
            return y_pred, valid_mask

    other_names = tuple(other_names)
    all_names = (var_name,) + other_names
    y_symbol_name = "Y_RESPONSE"
    while y_symbol_name in all_names:
        y_symbol_name += "_"

    kind, payload = _solve_inverse_cached(var_name, other_names, y_symbol_name, expr_str)
    if kind == "unsolvable":
        return y_pred, valid_mask

    candidates = []
    with np.errstate(all="ignore"):
        for fn in payload:
            try:
                recovered = np.asarray(fn(*other_cols, y_vals), dtype=float)
                # A root that happens to be a pure constant (doesn't
                # reference any of other_cols/y_vals -- e.g. a degree-1
                # solve whose solution simplified to a bare number) comes
                # back from numpy-lambdified sympy as a 0-d scalar instead
                # of broadcasting to one value per row. Force it up to
                # true_vals' shape now so every candidate is uniformly
                # shape (n,) -- otherwise this one slips through np.stack
                # (trivially, as a lone array) and only gets broadcast
                # during the abs_err subtraction below, leaving the
                # *second*, independently-recomputed np.stack(candidates)
                # used for best_val still at the wrong (unbroadcast) shape
                # and mismatched against best_idx's dimensions.
                recovered = np.broadcast_to(recovered, true_vals.shape).astype(float, copy=True)
            except Exception:
                continue
            candidates.append(recovered)
    if not candidates:
        return y_pred, valid_mask

    with np.errstate(all="ignore"):
        abs_err = np.abs(np.stack(candidates, axis=0) - true_vals[None, :])
    abs_err = np.where(np.isfinite(abs_err), abs_err, np.inf)
    best_idx = np.argmin(abs_err, axis=0)
    best_err = np.take_along_axis(abs_err, best_idx[None, :], axis=0)[0]
    best_val = np.take_along_axis(np.stack(candidates, axis=0), best_idx[None, :], axis=0)[0]

    valid_mask = np.isfinite(best_err)
    y_pred = np.where(valid_mask, best_val, 0.0)
    return y_pred, valid_mask


def inverse_degree_and_branches(var_name, other_names, expr_str, y_symbol_name=None):
    """Reporting/export-only (the rearranged equation's
    polynomial degree in the variable, and the number of root branches) thin
    wrapper around the same solve `_solve_inverse_cached` already performs,
    plus the degree it computes along the way but doesn't return. Not on the
    training hot path -- intended to be called once per run, on the single
    final `best_ind`, so no caching here is needed beyond what
    `_solve_inverse_cached` itself already does (same `expr_str` key reuses
    its result instead of re-solving).

    Returns `(degree, n_branches)`: `degree` is None if the expression
    couldn't even be parsed/Poly'd in `var_name` (e.g. var_name doesn't
    appear at all, or appears more than once -- see `_solve_inverse_cached`'s
    hang-avoidance guard); `n_branches` is 0 whenever the equation isn't
    usable (unsolvable, or degree outside [1, MAX_INVERSE_DEGREE]), else 1
    (linear) or 2 (quadratic, two real roots -- could be 1 if the quadratic
    has a repeated real root).
    """
    other_names = tuple(other_names)
    if y_symbol_name is None:
        y_symbol_name = "Y_RESPONSE"
        while y_symbol_name in (var_name,) + other_names:
            y_symbol_name += "_"
    kind, payload = _solve_inverse_cached(var_name, other_names, y_symbol_name, expr_str)
    n_branches = len(payload) if kind == "roots" and payload else 0
    # Degree isn't part of `_solve_inverse_cached`'s return contract (adding
    # it would mean touching the training-hot-path cache's shape for a
    # reporting-only need) -- recompute it directly here instead. Cheap
    # relative to the roots() call `_solve_inverse_cached` already paid for
    # (or didn't, if unsolvable) -- just sympify + together + Poly.degree(),
    # no root-finding.
    xj = sympy.Symbol(var_name)
    y_sym = sympy.Symbol(y_symbol_name)
    try:
        expr = sympy.sympify(expr_str)
        if expr.count(xj) > 1:
            return None, 0
        numerator, _denominator = sympy.fraction(sympy.together(expr - y_sym))
        poly = sympy.Poly(numerator, xj)
        degree = poly.degree()
    except Exception:
        return None, n_branches
    return degree, n_branches


def recover_inverse_variable_truth_free(individual, var_name, other_names, other_cols, y_vals,
                                          train_values=None, expr_str=None):
    """Truth-free counterpart to `recover_inverse_variable`'s oracle-best-
    root convention: picks a recovered
    root *without looking at that row's true value* -- the number you'd
    actually get if you ran this equation as a real design tool, as opposed
    to "how well CAN this equation be inverted" (the oracle version).

    Root-selection rule (deterministic, no peeking at `true_vals` anywhere):
    for each row, among the real/finite candidate roots, prefer whichever
    one(s) fall inside [min(train_values), max(train_values)] -- the
    training range of `var_name` -- if `train_values` is given and at least
    one candidate qualifies; otherwise prefer whichever are positive;
    otherwise fall back to every finite candidate. Within whatever set that
    leaves, break ties by smallest magnitude (for a single root, smallest-
    magnitude is a no-op). If the equation is linear in `var_name` there's
    only one branch total and this collapses to "use the only root there
    is" -- callers should report that case specially per the instructions
    ("if the equation is linear in As_fy there's only one root; just note
    that"), using the returned `n_branches`.

    Returns `(y_pred, valid_mask, n_branches)` -- `y_pred`/`valid_mask` have
    the same shape/semantics as `recover_inverse_variable`'s.
    """
    n = len(y_vals)
    y_pred = np.zeros(n)
    valid_mask = np.zeros(n, dtype=bool)

    if expr_str is None:
        try:
            expr_str = str(_raw_symbolic_expr(individual))
        except Exception:
            return y_pred, valid_mask, 0

    other_names = tuple(other_names)
    all_names = (var_name,) + other_names
    y_symbol_name = "Y_RESPONSE"
    while y_symbol_name in all_names:
        y_symbol_name += "_"

    kind, payload = _solve_inverse_cached(var_name, other_names, y_symbol_name, expr_str)
    if kind == "unsolvable":
        return y_pred, valid_mask, 0
    n_branches = len(payload)

    candidates = []
    with np.errstate(all="ignore"):
        for fn in payload:
            try:
                recovered = np.asarray(fn(*other_cols, y_vals), dtype=float)
                # Same constant-root broadcast fix as `recover_inverse_variable`.
                recovered = np.broadcast_to(recovered, (n,)).astype(float, copy=True)
            except Exception:
                continue
            candidates.append(recovered)
    if not candidates:
        return y_pred, valid_mask, n_branches

    stacked = np.stack(candidates, axis=0)  # (n_candidate_branches, n)
    with np.errstate(all="ignore"):
        finite = np.isfinite(stacked)

        if train_values is not None and len(train_values):
            tv = np.asarray(train_values, dtype=float)
            tv = tv[np.isfinite(tv)]
            lo, hi = (float(np.min(tv)), float(np.max(tv))) if tv.size else (-np.inf, np.inf)
            in_range = finite & (stacked >= lo) & (stacked <= hi)
        else:
            in_range = np.zeros_like(finite)
        positive = finite & (stacked > 0)

    for row in range(n):
        col = stacked[:, row]
        pick_mask = in_range[:, row]
        if not pick_mask.any():
            pick_mask = positive[:, row]
        if not pick_mask.any():
            pick_mask = finite[:, row]
        if not pick_mask.any():
            continue
        candidates_row = col[pick_mask]
        y_pred[row] = candidates_row[np.argmin(np.abs(candidates_row))]
        valid_mask[row] = True

    return y_pred, valid_mask, n_branches


def finite_diff_sensitivity_array(toolbox, individual, var_names, feat_cols, var_name, func=None):
    """Standalone, `state`-independent counterpart to
    `_sensitivity_inverse_loss`'s per-variable finite-difference step, but
    returning the *full per-row array* (not just the median) -- used both by
    `median_sensitivity` below and directly by the export module for
    predictions.csv's per-row `sensitivity_dVu_dAsfy` column.

    `var_names` must be in the same order as `feat_cols`'s columns (e.g.
    `ctx.S_variable_names` paired with one of `ctx.S_train_list` /
    `S_val_list` / etc.). Returns an array the same length as `feat_cols`'s
    columns, with `nan` wherever the forward pass couldn't be evaluated at
    all (not just non-finite results -- those are left as-is, e.g. inf, so
    callers can distinguish "equation blew up here" from "equation
    couldn't even be compiled/run on this split").
    """
    if func is None:
        func = toolbox.compile(individual)
    col_idx = var_names.index(var_name)
    col = np.asarray(feat_cols[col_idx], dtype=float)
    std = float(np.std(col))
    if not np.isfinite(std) or std < 1e-12:
        std = 1.0
    delta = max(std * SENSITIVITY_DELTA_STD_FRACTION, 1e-9)
    n = col.shape[0]
    try:
        Yp = np.array(list(map(func, *feat_cols)), dtype=float)
    except Exception:
        return np.full(n, np.nan)
    perturbed = list(feat_cols)
    perturbed[col_idx] = col + delta
    try:
        Yp_pert = np.array(list(map(func, *perturbed)), dtype=float)
    except Exception:
        return np.full(n, np.nan)
    with np.errstate(all="ignore"):
        return np.abs((Yp_pert - Yp) / delta)


def median_sensitivity(toolbox, individual, var_names, feat_cols, var_name, func=None):
    """Standalone, `state`-independent counterpart to
    `_sensitivity_inverse_loss`'s per-variable finite-difference step --
    usable for the "conditioning diagnostics" (median_sensitivity /
    conditioning_ratio) on *any* split's
    data, for a run trained with either inverse-loss method (not just
    "sensitivity"-trained runs) -- the instructions explicitly ask for this
    "for recovery runs too, so the paper can show the error-propagation
    relationship empirically."

    Returns the median absolute finite-difference estimate of
    |dResponse/dVariable| across every row of `feat_cols`, or 0.0 if the
    forward pass can't even be evaluated or every estimate came out
    non-finite (equation locally flat/degenerate in this variable) -- same
    "no real lever-arm" convention `_sensitivity_inverse_loss` uses.
    """
    sensitivity = finite_diff_sensitivity_array(toolbox, individual, var_names, feat_cols, var_name, func=func)
    sensitivity = sensitivity[np.isfinite(sensitivity)]
    return float(np.median(sensitivity)) if sensitivity.size else 0.0


def conditioning_ratio(forward_mae, median_sens, var_std):
    """`forward_MAE / (median_sensitivity * std(var))` -- an
    error-propagation diagnostic: how much the
    forward model's own residual noise is expected to blow up once you
    invert through this equation's actual lever-arm on `var`, relative to
    that variable's natural scale. Returns `inf` if the denominator is
    degenerate (zero/non-finite sensitivity or std) rather than raising or
    silently returning a misleadingly finite number.
    """
    denom = median_sens * var_std
    if not np.isfinite(denom) or denom < 1e-12:
        return float("inf")
    return float(forward_mae / denom)


def final_population_invertible_frac(population, var_name, other_names):
    """Fraction of a final GEP population's individuals that are explicitly,
    exactly invertible (degree 1 or 2) in `var_name` -- a search
    diagnostic for how common solvable equations are in the population. Reuses the same guarded, cached solve machinery as
    training/reporting (`_solve_inverse_cached`), so an individual with
    multiple occurrences of `var_name` -- or any other hang-risk shape -- is
    counted as not-invertible, consistently with everywhere else in this
    module. Not on the training hot path: intended to be called once per
    run, over the final population only.
    """
    if not population:
        return 0.0
    other_names = tuple(other_names)
    y_symbol_name = "Y_RESPONSE"
    while y_symbol_name in (var_name,) + other_names:
        y_symbol_name += "_"
    n_invertible = 0
    for ind in population:
        expr_str = raw_symbolic_expr_str(ind)
        if expr_str is None:
            continue
        kind, payload = _solve_inverse_cached(var_name, other_names, y_symbol_name, expr_str)
        if kind == "roots" and payload:
            n_invertible += 1
    return n_invertible / len(population)


def _inverse_loss(individual, func=None, Yp=None):
    """Dispatcher: the weighted, normalized inverse-error term to add on top
    of an individual's forward error -- 0.0 if `state.inverse_spec` is None
    (no inversible variables configured). Picks between the two scoring
    methods based on `state.inverse_spec["method"]` (see `build_inverse_spec`
    for the full explanation of each). `func`/`Yp`, if given, are the
    already-compiled forward function and its already-evaluated training
    predictions (both computed by `evaluate_MAE_GEP` right before this call
    anyway) -- passed through purely so `_sensitivity_inverse_loss` doesn't
    have to recompile/re-evaluate the forward pass a second time; unused by
    `_recovery_inverse_loss`, which only needs the individual itself."""
    spec = state.inverse_spec
    if not spec:
        return 0.0
    if spec.get("method") == "sensitivity":
        return _sensitivity_inverse_loss(individual, func=func, Yp=Yp)
    return _recovery_inverse_loss(individual)


def _recovery_inverse_loss(individual):
    """Original inverse-loss implementation: symbolically solve the
    individual's equation for each configured variable (the same SymPy
    machinery used for the Results UI/report's rearranged-equation display)
    and score the oracle-best-root recovered value's error against ground
    truth. See `build_inverse_spec`'s docstring for this method's tradeoffs
    vs. `_sensitivity_inverse_loss`."""
    spec = state.inverse_spec
    try:
        expr = _raw_symbolic_expr(individual)
        expr_str = str(expr)
    except Exception:
        expr = None
        expr_str = None  # can't even get a symbolic expression -- unsolvable for every variable below

    var_names = spec["var_names"]
    normalized_errors = []
    for v in spec["variables"]:
        if expr_str is None:
            normalized_errors.append(v["penalty"] / v["std"])
            continue
        # Hang-avoidance guard, not just a quality tradeoff: if the variable
        # being inverted shows up more than once in the equation, skip the
        # symbolic solve entirely and apply the same worst-case penalty as
        # "unsolvable". `_solve_inverse_cached` clears every denominator
        # that depends on this symbol (sympy.together) before it ever
        # checks MAX_INVERSE_DEGREE's degree cap -- with multiple
        # occurrences, that expansion (and the subsequent sympy.roots()
        # call, whose quadratic-formula coefficients are themselves large
        # multivariate symbolic expressions since every *other* variable is
        # still a bare symbol here, not a number) can blow up to an
        # effectively unbounded runtime with nothing in sympy itself to cap
        # it -- observed in practice to freeze a whole grid-search cell for
        # 12+ hours on a single individual. Counting occurrences first is
        # cheap (linear in expression size) and runs before any of that.
        if expr.count(sympy.Symbol(v["name"])) > 1:
            normalized_errors.append(v["penalty"] / v["std"])
            continue
        other_names = tuple(n for n in var_names if n != v["name"])
        other_idxs = [var_names.index(n) for n in other_names]
        other_cols = [state.S_train_list[i] for i in other_idxs]
        true_vals = state.S_train_list[v["col_idx"]]
        y_pred, valid_mask = recover_inverse_variable(
            individual, v["name"], other_names, other_cols, state.Y, true_vals, expr_str=expr_str)
        if not valid_mask.any():
            normalized_errors.append(v["penalty"] / v["std"])
            continue
        # Rows where every candidate root was invalid (NaN/complex/inf) fall
        # back to this variable's own penalty, same as a fully unsolvable
        # equation -- don't let a handful of degenerate rows just vanish
        # from the average.
        err = np.full(true_vals.shape[0] if hasattr(true_vals, "shape") else len(true_vals),
                       v["penalty"], dtype=float)
        err[valid_mask] = np.abs(y_pred[valid_mask] - np.asarray(true_vals, dtype=float)[valid_mask])
        # A row can be "valid" (a real, finite root was found -- it counts
        # toward coverage) and still be numerically catastrophic: a
        # reciprocal-structured variable like fc = a_d/(pw*residual) can
        # blow up to an arbitrarily large value wherever `residual` happens
        # to be near zero on that row, with nothing capping it (the penalty
        # above only applies when literally no root works at all). Clip
        # every row's error at that same penalty ceiling before squaring --
        # without this, a single near-singular row can push the normalized
        # loss far past the designed worst-case (observed: ~16x the "fully
        # unsolvable" penalty in one test), swamping the fitness landscape
        # with noise untethered to actual equation quality.
        err = np.minimum(err, v["penalty"])
        # RMSE, not MAE: reporting evaluates recoverability with R2 (built
        # from squared error vs. variance -- sensitive to a handful of
        # catastrophic rows in a way plain MAE isn't, since MAE averages
        # them away over the whole split). Squaring here (on the now-capped
        # error) makes training mildly more sensitive to outlier-heavy
        # error profiles than MAE was, without reintroducing the unbounded
        # blowup risk the cap above just closed off.
        normalized_errors.append(float(np.sqrt(np.mean(err ** 2))) / v["std"])

    return spec["weight"] * float(np.mean(normalized_errors)) if normalized_errors else 0.0


def _sensitivity_inverse_loss(individual, func=None, Yp=None):
    """Finite-difference, SymPy-free alternative to `_recovery_inverse_loss`
    -- see `build_inverse_spec`'s docstring for the full motivation (a real
    validation run showed the recovery-based score can look "fine" for a
    variable that has almost no actual influence on the response, purely
    because the response's own residual noise swamps that variable's small
    natural range once inverted -- no amount of MAE/RMSE reweighting fixes
    that, since it's a sensitivity problem, not an aggregation problem).

    For each configured variable, nudge its training column by a small
    delta, re-evaluate the *already-compiled* forward function (pure numpy,
    same cost class as the forward pass itself -- no symbolic solve at all),
    and take the per-row finite difference as a local estimate of
    |dResponse/dVariable|. `implied_error = forward_MAE / sensitivity`
    approximates how much error a response-space residual of that size would
    imply in this variable's own space, given this equation's actual lever
    arm on it -- then normalized by the variable's std and capped at
    `UNSOLVABLE_PENALTY_STD_MULTIPLE`, exactly like `_recovery_inverse_loss`
    (same lesson learned there: an uncapped per-variable term can blow out
    the combined fitness arbitrarily on a single pathological case, e.g. a
    row where the equation is locally flat in that variable).

    Uses the median (not mean) across rows for the sensitivity estimate
    itself, specifically to avoid the opposite failure mode: a handful of
    rows where `protected_div`-style primitives create a spuriously huge
    local slope shouldn't make an otherwise-flat equation look well-
    conditioned by inflating the typical sensitivity estimate.
    """
    spec = state.inverse_spec
    toolbox = state.toolbox
    if func is None:
        func = toolbox.compile(individual)
    if Yp is None:
        try:
            Yp = np.array(list(map(func, *state.S_train_list)), dtype=float)
        except Exception:
            # Can't even evaluate the forward pass -- every variable below
            # is unscoreable, same ceiling as a fully unsolvable equation.
            return spec["weight"] * UNSOLVABLE_PENALTY_STD_MULTIPLE
    else:
        Yp = np.asarray(Yp, dtype=float)
    forward_err = np.abs(Yp - np.asarray(state.Y, dtype=float))
    forward_err = forward_err[np.isfinite(forward_err)]
    forward_mae = float(np.mean(forward_err)) if forward_err.size else 0.0

    normalized_errors = []
    for v in spec["variables"]:
        col = np.asarray(state.S_train_list[v["col_idx"]], dtype=float)
        # Delta scaled to the variable's own range (not a fixed absolute
        # step) so the finite-difference estimate is sensible regardless of
        # whether this variable's natural scale is ~0.01 or ~1000.
        delta = max(v["std"] * SENSITIVITY_DELTA_STD_FRACTION, 1e-9)
        perturbed_list = list(state.S_train_list)
        perturbed_list[v["col_idx"]] = col + delta
        try:
            Yp_pert = np.array(list(map(func, *perturbed_list)), dtype=float)
        except Exception:
            normalized_errors.append(v["penalty"] / v["std"])
            continue
        sensitivity = np.abs((Yp_pert - Yp) / delta)
        sensitivity = sensitivity[np.isfinite(sensitivity)]
        sens_scalar = float(np.median(sensitivity)) if sensitivity.size else 0.0
        if not np.isfinite(sens_scalar) or sens_scalar < 1e-9:
            # No real lever arm on this variable at all (flat / NaN
            # everywhere) -- same worst case as a fully unsolvable equation.
            normalized_errors.append(v["penalty"] / v["std"])
            continue
        implied_error = forward_mae / sens_scalar
        normalized_errors.append(min(implied_error / v["std"], UNSOLVABLE_PENALTY_STD_MULTIPLE))

    return spec["weight"] * float(np.mean(normalized_errors)) if normalized_errors else 0.0
