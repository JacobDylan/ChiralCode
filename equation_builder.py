"""
Equation Building -- decompose a model's final simplified GEP equation into
its constituent additive terms, then (in later parts) weight/fit those terms
against the real data. Inspired by the sibling `gep_feature_discovery` app's
"Equation building" tab, but adapted to this app's simpler situation: a
single already-fitted `sympy` expression per model (`result["simplified_sympy"]`)
rather than a sweep of many recorded solutions to tally across.

Part 1: term decomposition + per-term numeric summary (`decompose_terms`,
`build_feature_dict`, `evaluate_term`, `term_table`).

Part 2: weighted regression -- fit each decomposed term its own coefficient
(plain OLS, or Ridge) against the real response, using the app's own
existing train+val ("trainval_*") vs. held-out test split (not an ad hoc new
one -- see `app.py`'s `_equation_building_datasets`), and report
train/test R^2 plus a predicted-vs-actual plot (`evaluate_terms_matrix`,
`fit_term_weights`, `fit_weighted_equation`, `weighted_equation_string`,
`fit_vs_actual_plot`).

Part 3 (this addition): hand-tuning -- per-term on/off + an editable weight
(seeded from Part 2's fit), plus an overall additive bias and multiplicative
scale, scored live on both splits, with a "refit to currently-on terms"
escape hatch when hand-editing gets tedious (`refit_enabled_weights`,
`hand_tuned_predict`, `hand_tuned_fit_summary`, `hand_tuned_equation_string`).

See app.py's "Equation Building" tab docstring/comments for the remaining
planned follow-up part (export).
"""
import matplotlib

matplotlib.use("Agg")  # set before pyplot is ever imported anywhere -- headless Streamlit server, no GUI backend available (same as report.py)
import matplotlib.pyplot as plt
import numpy as np
import sympy
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


def decompose_terms(expr):
    """Split `expr` (a sympy expression, or None) into its top-level additive
    terms, exactly as the equation is already written -- NOT a full
    `expand()` down to single-monomial pieces. For a rational expression
    `N/D` (the common case: a simplified GEP individual is usually a single
    numerator-over-denominator), this pulls `N` and `D` apart via
    `sympy.fraction()`, splits only `N`'s existing top-level `+`/`-` terms
    (via `Add.make_args()`, no expansion), and divides each piece back by the
    *original, unexpanded* `D` -- cancelling common factors between that
    piece and `D` where possible (e.g. a numerator factor that's identical to
    (part of) the denominator). This avoids a previous bug where calling
    `sympy.expand()` on the whole fraction first would also fully distribute
    a compact, factored denominator like `a*(b - c + d)` into an unrecognizable
    expanded polynomial, and would shatter a numerator like
    `-a**2 + (b + 2*c)*(d - e + f)` (2 terms, as written) into every one of
    its fully-multiplied-out monomials (9+ terms) instead of the 2 the
    equation actually shows. A non-fraction expression (`D == 1`) is split
    the same way, treating the whole thing as `N`. A single non-`Add`
    numerator (e.g. a bare product or symbol) comes back as a single-element
    list containing itself, unchanged. Returns `[]` if `expr` is None (e.g.
    this model's individual failed to simplify -- see `models.py`'s
    `simplified_sympy=None` fallback)."""
    if expr is None:
        return []
    try:
        numer, denom = sympy.fraction(expr)
    except Exception:
        numer, denom = expr, sympy.Integer(1)
    numer_terms = sympy.Add.make_args(numer)
    if denom == 1:
        return list(numer_terms)
    terms = []
    for t in numer_terms:
        piece = t / denom
        try:
            piece = sympy.cancel(piece)
        except Exception:
            pass
        terms.append(piece)
    return terms


def build_feature_dict(variable_names, feat_list):
    """Zip a model's variable-name list with its matching list of per-feature
    1D arrays (`ctx.S_whole_list`-style -- see data_pipeline.py's `cols()`
    helper) into a {name: ndarray} dict, the form `evaluate_term` needs to
    look up a term's free symbols by name."""
    return {name: np.asarray(arr, dtype=float) for name, arr in zip(variable_names, feat_list)}


def evaluate_term(term, feature_dict, n_samples):
    """Numerically evaluate a single decomposed sympy term over the whole
    dataset, vectorized via `sympy.lambdify`. A term with no free symbols
    (a bare numeric constant, e.g. from an additive bias baked into the
    equation) is broadcast to a constant array instead of being lambdified
    (lambdify would otherwise require zero arguments, which still works, but
    broadcasting is simpler and avoids a degenerate call signature)."""
    free_syms = sorted(term.free_symbols, key=lambda s: s.name)
    if not free_syms:
        return np.full(n_samples, float(term), dtype=float)
    missing = [s.name for s in free_syms if s.name not in feature_dict]
    if missing:
        raise KeyError(f"Term '{term}' references variable(s) not present in this model's "
                        f"dataset: {', '.join(missing)}")
    fn = sympy.lambdify(free_syms, term, modules=["numpy"])
    args = [feature_dict[s.name] for s in free_syms]
    result = fn(*args)
    # Broadcast defensively in case the term happens to simplify to something
    # lambdify evaluates as a scalar (e.g. a term that's secretly constant,
    # like x/x) rather than an array.
    return np.broadcast_to(np.asarray(result, dtype=float), (n_samples,)).astype(float, copy=True)


def nonfinite_terms(terms, values):
    """Given `terms` and their matching evaluated-value arrays (e.g.
    `term_table`'s `terms_sorted`/`values_sorted`), return the list of
    `str(term)` for whichever ones contain at least one non-finite (inf/nan)
    value -- a plain-Python-only check (no numpy exposed to callers) so
    `app.py` can flag a problem term in the UI without importing numpy
    itself just for this one check."""
    return [str(t) for t, v in zip(terms, values) if not np.all(np.isfinite(v))]


def term_table(terms, feature_dict, n_samples):
    """Evaluate every term in `terms` over the dataset and summarize each
    one's numeric behavior. Returns `(rows, terms_sorted, values_sorted)`:
    `rows` is a list of plain dicts ready for `st.dataframe`, and
    `terms_sorted`/`values_sorted` are the same terms/their evaluated-value
    arrays, reordered to match `rows` (largest mean-|value| first) -- kept
    around for later parts (weighting/fitting) so they don't need
    re-evaluating from scratch.

    Includes a "Finite" column flagging whether every value for that term is
    finite (no inf/nan) over this dataset -- `evaluate_term` itself doesn't
    reject non-finite values (a GEP equation's division/log/power
    sub-expressions can legitimately blow up for particular feature values),
    but Part 2/3's regression fitting can't tolerate them (see
    `evaluate_terms_matrix`), so this surfaces a problem term right here
    rather than only at the point the fit crashes further down the tab."""
    rows, values = [], []
    for term in terms:
        vals = evaluate_term(term, feature_dict, n_samples)
        values.append(vals)
        rows.append({
            "Term": str(term),
            "Mean": round(float(np.mean(vals)), 6),
            "Std": round(float(np.std(vals)), 6),
            "Min": round(float(np.min(vals)), 6),
            "Max": round(float(np.max(vals)), 6),
            "Mean |value|": round(float(np.mean(np.abs(vals))), 6),
            "Finite": bool(np.all(np.isfinite(vals))),
        })
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["Mean |value|"])
    rows_sorted = [rows[i] for i in order]
    terms_sorted = [terms[i] for i in order]
    values_sorted = [values[i] for i in order]
    return rows_sorted, terms_sorted, values_sorted


# ---------------------------------------------------------------------------
# Part 2: weighted regression
# ---------------------------------------------------------------------------

def evaluate_terms_matrix(terms, feature_dict, n_samples, context_label=None):
    """Evaluate every term in `terms` over a dataset and stack the results
    into a design matrix of shape (n_samples, len(terms)), one column per
    term, ready for `fit_term_weights`/`sklearn`. `n_samples` must be 0 if
    `terms`/the dataset is empty (e.g. no held-out test rows for this
    model/split) -- callers should special-case that rather than calling in
    with n_samples=0 and a non-empty feature_dict, since there'd be nothing
    to broadcast a constant term to.

    Raises `ValueError` (naming the offending term(s) and how many rows are
    affected) if any term evaluates to a non-finite (inf/nan) value anywhere
    in this split -- a GEP equation can easily contain a division/log/power
    sub-expression that blows up for particular feature values (e.g.
    dividing by ~0, or a negative/zero base to a non-integer power), and
    feeding that straight into `np.linalg.lstsq`/`sklearn` fails with an
    opaque 'SVD did not converge' `LinAlgError` that gives no hint which
    term caused it. `context_label` (e.g. "train+val split") is folded into
    the message purely for clarity -- it has no effect on behavior."""
    if n_samples == 0:
        return np.zeros((0, len(terms)))
    columns = [evaluate_term(term, feature_dict, n_samples) for term in terms]
    X = np.column_stack(columns) if columns else np.zeros((n_samples, 0))
    bad = [(term, int(n_samples - np.sum(np.isfinite(col))))
           for term, col in zip(terms, columns) if not np.all(np.isfinite(col))]
    if bad:
        where = f" ({context_label})" if context_label else ""
        detail = "; ".join(f"'{t}' ({n}/{n_samples} row(s))" for t, n in bad)
        raise ValueError(
            f"Term(s) evaluate to a non-finite value (inf/nan){where}, which would break the regression fit: "
            f"{detail}. This is usually a division/log/power sub-expression in that term hitting a bad value "
            f"(e.g. dividing by ~0, or a negative/zero base to a non-integer power) for some row(s) in this split "
            f"-- not a bug in this tool. Toggle the term off in the hand-tune section below (it's then skipped "
            f"entirely rather than just zero-weighted) and use 'Refit to selected terms' to fit around it."
        )
    return X


def fit_term_weights(X, y, method="OLS", alpha=1.0):
    """Fit one coefficient per column of `X` against `y`, with no separate
    intercept -- a term's own weight is the only thing being solved for (if
    the decomposed terms happen to include a bare numeric constant, *that*
    term can act as a bias; see `evaluate_term`'s constant-term handling).
    `method` is "OLS" (plain least squares, `np.linalg.lstsq`) or "Ridge"
    (`sklearn.linear_model.Ridge`, L2-regularized by `alpha` -- useful when
    terms are highly collinear, e.g. two terms that are near-multiples of
    each other, which plain OLS can resolve into wildly large/unstable
    offsetting weights).

    `X` is expected to already be finite (see `evaluate_terms_matrix`'s own
    check) -- the `try`/`except` here is a second, more defensive line of
    backup for the rarer case where every value is technically finite but
    the matrix is still numerically degenerate enough (astronomically large
    values, near-duplicate/collinear columns) that the SVD behind
    `np.linalg.lstsq` fails to converge anyway; re-raised as a `ValueError`
    with actionable guidance instead of leaking a cryptic `LinAlgError`."""
    if X.shape[1] == 0:
        return np.zeros(0)
    try:
        if method == "Ridge":
            model = Ridge(alpha=alpha, fit_intercept=False)
            model.fit(X, y)
            return model.coef_
        weights, _residuals, _rank, _sv = np.linalg.lstsq(X, y, rcond=None)
        return weights
    except np.linalg.LinAlgError as e:
        raise ValueError(
            f"The regression solver failed ({e}) even though every term evaluated to a finite value -- this "
            f"usually means the design matrix is numerically degenerate (e.g. a term with astronomically large "
            f"magnitude, or two terms that are near-exact multiples of each other). Try Ridge regression instead "
            f"of OLS above (more numerically stable), or toggle off suspiciously large-magnitude terms in the "
            f"hand-tune section below."
        ) from e


def weighted_equation_string(terms, weights, precision=4):
    """Render `sum(w_i * term_i)` as a plain-text string, e.g.
    '0.1234*bw + -0.5678*(h*fc)', for display/download. Terms with a weight
    of exactly 0 are kept (not silently dropped) so the string's term count
    always matches the term table above it."""
    pieces = []
    for term, w in zip(terms, weights):
        pieces.append(f"{w:.{precision}f}*({term})")
    return " + ".join(pieces) if pieces else "0"


def fit_weighted_equation(terms, train_feature_dict, train_n, y_train,
                           test_feature_dict=None, test_n=0, y_test=None,
                           method="OLS", alpha=1.0):
    """End-to-end Part 2 fit: build the train (and, if given, test) design
    matrices for `terms`, fit term weights on train, and score both splits.
    `test_feature_dict`/`y_test` may be None/empty (e.g. a model/split with
    no held-out test rows) -- `test_r2`/`y_test_pred` come back as None in
    that case rather than raising. Returns a dict: weights, train_r2,
    test_r2 (or None), y_train_pred, y_test_pred (or None), equation_str."""
    X_train = evaluate_terms_matrix(terms, train_feature_dict, train_n, context_label="train+val split")
    weights = fit_term_weights(X_train, y_train, method=method, alpha=alpha)
    y_train_pred = X_train @ weights if X_train.shape[1] else np.zeros(train_n)
    train_r2 = float(r2_score(y_train, y_train_pred))

    test_r2, y_test_pred = None, None
    if test_feature_dict is not None and test_n:
        X_test = evaluate_terms_matrix(terms, test_feature_dict, test_n, context_label="test split")
        y_test_pred = X_test @ weights if X_test.shape[1] else np.zeros(test_n)
        test_r2 = float(r2_score(y_test, y_test_pred))

    return {
        "weights": weights, "train_r2": train_r2, "test_r2": test_r2,
        "y_train_pred": y_train_pred, "y_test_pred": y_test_pred,
        "equation_str": weighted_equation_string(terms, weights),
    }


# ---------------------------------------------------------------------------
# Part 3: hand-tuning
# ---------------------------------------------------------------------------

def refit_enabled_weights(terms, enabled, feature_dict, n_samples, y, method="OLS", alpha=1.0):
    """Re-fit term weights using only the terms currently marked `enabled` (a
    bool list/array, same length/order as `terms`) -- the rest come back as
    exactly 0.0 (dropped, not just down-weighted), so a weight the user
    toggled off doesn't silently creep back in. Used by Part 3's "Refit to
    selected terms" button: lets a user prune terms (e.g. ones that look
    numerically negligible or physically implausible in the term table above)
    and get an honest best-fit over just what's left on, rather than reusing
    weights that were actually fit including the now-discarded terms."""
    weights = np.zeros(len(terms))
    enabled = np.asarray(enabled, dtype=bool)
    if not enabled.any():
        return weights
    on_terms = [t for t, e in zip(terms, enabled) if e]
    X_on = evaluate_terms_matrix(on_terms, feature_dict, n_samples, context_label="selected terms, train+val split")
    w_on = fit_term_weights(X_on, y, method=method, alpha=alpha)
    weights[enabled] = w_on
    return weights


def hand_tuned_predict(terms, weights, enabled, feature_dict, n_samples, bias=0.0, scale=1.0, context_label=None):
    """Predict y for a hand-tuned equation: a disabled term is skipped
    entirely -- never evaluated at all, not just zero-weighted after the
    fact -- so toggling off a term that evaluates to a non-finite value
    (inf/nan; see `evaluate_terms_matrix`) genuinely avoids tripping that
    check, rather than still evaluating it and then multiplying by 0 (0 *
    inf is nan, not 0, so that wouldn't actually have worked). An overall
    multiplicative `scale` and additive `bias` are applied on top of the
    enabled terms' weighted sum -- e.g. to compensate for a systematic
    under/over-scaling or offset the raw per-term weights don't capture,
    without having to hand-edit every term's own weight to get there.
    `terms`/`weights`/`enabled` may all be empty, or everything may be
    toggled off, in which case the prediction is just the constant `bias`."""
    enabled = np.asarray(enabled, dtype=bool)
    on_terms = [t for t, e in zip(terms, enabled) if e]
    on_weights = [w for w, e in zip(weights, enabled) if e]
    if not on_terms:
        return np.full(n_samples, bias, dtype=float) if n_samples else np.zeros(0)
    X_on = evaluate_terms_matrix(on_terms, feature_dict, n_samples, context_label=context_label)
    return scale * (X_on @ np.asarray(on_weights, dtype=float)) + bias


def hand_tuned_fit_summary(terms, weights, enabled, train_feature_dict, train_n, y_train,
                            test_feature_dict=None, test_n=0, y_test=None, bias=0.0, scale=1.0):
    """Score an arbitrary hand-tuned equation (any weights/on-off mask/bias/
    scale -- not necessarily anything `fit_weighted_equation` produced) on
    train and, if given, test. Returns the same shape of dict as
    `fit_weighted_equation` (minus `weights`/`equation_str`, which the caller
    already has) so the UI can reuse the same metric-display and
    `fit_vs_actual_plot` code for both the Part 2 auto-fit and the Part 3
    hand-tuned version."""
    y_train_pred = hand_tuned_predict(terms, weights, enabled, train_feature_dict, train_n, bias=bias, scale=scale,
                                       context_label="train+val split")
    train_r2 = float(r2_score(y_train, y_train_pred))
    test_r2, y_test_pred = None, None
    if test_feature_dict is not None and test_n:
        y_test_pred = hand_tuned_predict(terms, weights, enabled, test_feature_dict, test_n, bias=bias, scale=scale,
                                          context_label="test split")
        test_r2 = float(r2_score(y_test, y_test_pred))
    return {"train_r2": train_r2, "test_r2": test_r2, "y_train_pred": y_train_pred, "y_test_pred": y_test_pred}


def hand_tuned_equation_string(terms, weights, enabled, bias=0.0, scale=1.0, precision=4):
    """Like `weighted_equation_string`, but renders only the currently
    *enabled* terms -- disabled ones are dropped from the string entirely
    (unlike `weighted_equation_string`, which keeps zero-weight terms so its
    term count matches the table above it; hand-tuning is about building a
    specific trimmed-down equation, so the string should reflect exactly
    what's actually being used) -- wrapped in the overall scale/bias:
    'scale*(w1*(t1) + w2*(t2) + ...) + bias'."""
    pieces = [f"{w:.{precision}f}*({t})" for t, w, e in zip(terms, weights, enabled) if e]
    inner = " + ".join(pieces) if pieces else "0"
    return f"{scale:.{precision}f}*({inner}) + {bias:.{precision}f}"


def fit_vs_actual_plot(y_train, y_train_pred, y_test=None, y_test_pred=None, title="Weighted regression: real vs predicted"):
    """Predicted-vs-actual scatter: train points as circles, held-out test
    points (if any) as triangles, plus a y=x reference line -- same visual
    convention `report.metrics_and_scatter` uses elsewhere in this app, with
    train/test split out as two series instead of one."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_train, y_train_pred, marker="o", alpha=0.7, label="Train+Val")
    all_y = [np.asarray(y_train), np.asarray(y_train_pred)]
    if y_test is not None and y_test_pred is not None and len(y_test):
        ax.scatter(y_test, y_test_pred, marker="^", alpha=0.7, label="Test")
        all_y += [np.asarray(y_test), np.asarray(y_test_pred)]
    lo = min(float(np.min(a)) for a in all_y)
    hi = max(float(np.max(a)) for a in all_y)
    ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1)
    ax.grid(axis="y", which="major", color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel("real")
    ax.set_ylabel("predicted")
    ax.legend()
    fig.tight_layout()
    return fig


def term_vs_actual_plot(labels, value_arrays, y_true, n_cols=4):
    """Grid of scatter plots: one subplot per equation term (`labels`/
    `value_arrays` -- see `decompose_terms`/`term_table`; any list of named
    1D arrays works, not just terms), x-axis = the real/actual response
    value for each data point, y-axis = that term's own raw evaluated value
    for the same point (the term exactly as it appears in the equation --
    no fitted weight/bias applied), plus a y=x dashed reference line and
    each subplot's own R^2 (how well that raw term value alone tracks the
    actual response, via `sklearn.metrics.r2_score`) shown in its title.
    Laid out in `n_cols` columns and as many rows as needed to fit every
    term (any leftover trailing subplot(s) in the final row are turned off
    rather than left blank-but-visible).

    A term whose values aren't all finite (inf/nan -- e.g. a division/log/
    power sub-expression blowing up for some row, same situation
    `nonfinite_terms`/`term_table`'s "Finite" column flags elsewhere) can't
    be scattered or scored (`r2_score` itself rejects non-finite input) --
    rather than letting that one term's bad values kill the *entire* grid
    (every other term's subplot along with it), that subplot is instead
    drawn as a solid red placeholder with "non-finite -- skipped" in its
    title, and every other term's subplot still renders normally."""
    n_terms = len(labels)
    if n_terms == 0:
        raise ValueError("No terms to plot.")
    n_rows = int(np.ceil(n_terms / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.6 * n_rows), squeeze=False)
    y_true_arr = np.asarray(y_true, dtype=float)
    for i, name in enumerate(labels):
        ax = axes[i // n_cols][i % n_cols]
        y_term = np.asarray(value_arrays[i], dtype=float)
        if not np.all(np.isfinite(y_term)):
            ax.set_facecolor("red")
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "non-finite\nvalue(s)", ha="center", va="center", fontsize=9, color="white",
                    fontweight="bold", transform=ax.transAxes)
            ax.set_title(f"{name}\n(non-finite -- skipped)", fontsize=9)
            continue
        ax.scatter(y_true_arr, y_term, marker="o", alpha=0.6, s=20)
        lo = min(float(np.min(y_true_arr)), float(np.min(y_term)))
        hi = max(float(np.max(y_true_arr)), float(np.max(y_term)))
        ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1)
        r2 = r2_score(y_true_arr, y_term)
        ax.set_title(f"{name}\n$R^2$={r2:.3f}", fontsize=9)
        ax.set_xlabel("true response")
        ax.set_ylabel("term value")
        ax.grid(axis="both", which="major", color="gray", linestyle="-", linewidth=0.5, alpha=0.3)
    for j in range(n_terms, n_rows * n_cols):
        axes[j // n_cols][j % n_cols].axis("off")
    fig.tight_layout()
    return fig
