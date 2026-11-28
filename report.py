"""
Shared reporting helpers: the "confidence interval + scatter plot + metrics +
CSV export" block that the notebook copy-pasted 4x in the (now only
remaining) Source Model cell. Collapsed here into reusable functions since
those blocks compute identical statistics on different (feat, soly) pairs
-- same math, no behavior change, just no copy-paste. The Target/Transfer
Model report functions that used to live here (combined/comparison reports
across multiple models, feature-overlap-between-two-datasets tables, Data
Availability Analysis reports) have been removed entirely along with the
Target/Transfer-Learning machinery itself -- see config.py's module
docstring.

Cosmetic fix vs. the notebook: the original CI plots call
`plt.xticks([1], [r^2])`, where `r^2` is Python's bitwise XOR of the leftover
`r` (RNC array length) and `2`, not an R² label. That was clearly meant to be
a text label; here it's actually labeled "R2".
"""
import base64
import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sympy.printing.mathml import MathMLPresentationPrinter


def confidence_interval_from_scores(CI_score_list, CI_z, title):
    """The plotting half of `confidence_interval`, factored out so a caller
    that already has a list of per-individual scores computed some other
    way -- e.g. inverse-problem fork addition: per-individual oracle-best-
    root R2 for a recovered inversible variable, instead of ordinary
    forward R2 -- can reuse the exact same CI-plot rendering without
    needing a `toolbox`/`feat`/`soly` to recompute scores from scratch."""
    conf_int = CI_z * (np.std(CI_score_list)) / (np.sqrt(len(CI_score_list)))
    mean = np.mean(CI_score_list)

    fig, ax = plt.subplots(figsize=(4, 5))
    ax.set_xticks([1])
    ax.set_xticklabels(["R2"])
    ax.set_title(title)
    color = "#2187bb"
    hw = 0.5
    top, bottom = mean - conf_int, mean + conf_int
    ax.plot([1, 1], [top, bottom], color=color)
    ax.plot([1 - hw / 2, 1 + hw / 2], [top, top], color=color)
    ax.plot([1 - hw / 2, 1 + hw / 2], [bottom, bottom], color=color)
    ax.plot(1, mean, "o", color="#f44336")
    ax.plot(1, max(CI_score_list), "o", color="#0000FF")
    ax.plot(1, min(CI_score_list), "o", color="#fCAE1E")
    ax.set_ylim([-0.1, 1])
    fig.tight_layout()

    return conf_int, fig


def confidence_interval(pop, toolbox, feat, soly, CI_z, title):
    CI_score_list = []
    for ind in pop:
        func = toolbox.compile(ind)
        Yp = np.array(list(map(func, *feat)))
        ci = r2_score(soly, Yp)
        if ci <= -0.1:
            ci = -0.1
        CI_score_list.append(ci)

    conf_int, fig = confidence_interval_from_scores(CI_score_list, CI_z, title)
    return CI_score_list, conf_int, fig


def metrics_and_scatter(y_true, y_pred, title):
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    corr_p, _ = pearsonr(y_true, y_pred)
    corr_s, _ = spearmanr(y_true, y_pred)

    top1 = y_true - np.mean(y_true)
    top2 = y_pred - np.mean(y_pred)
    top = np.sum(np.multiply(top1, top2))
    bot1 = np.sum((y_true - np.mean(y_true)) ** 2)
    bot2 = np.sum((y_pred - np.mean(y_pred)) ** 2)
    bot = np.sqrt(np.multiply(bot1, bot2))
    R_paper = float(top / bot)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred)
    lim = (0, max(max(y_true), max(y_pred)))
    ax.plot(lim, lim)
    ax.grid(axis="y", which="major", color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_title(title)
    ax.set_xlabel("real")
    ax.set_ylabel("predicted")
    fig.tight_layout()

    metrics = {"R": R_paper, "R2": r2, "MAE": mae, "RMSE": rmse, "MSE": mse,
               "Pearson": float(corr_p), "Spearman": float(corr_s)}
    return metrics, fig


def correlation_heatmaps(ctx, cfg):
    """Port of the "Linear Correlation" cell: a feature-vs-response
    correlation heatmap for the (single) dataset. Uses `ctx.S_variable_names`
    (not `cfg.S_variable_names1`) since that's guaranteed to be positionally
    aligned with `ctx.S_whole_df` as it actually is right now --
    `cfg.S_variable_names1` alone doesn't account for one-hot expansion or
    this app's optional feature dropping/selection (see
    `data_pipeline.select_features`), either of which can change the
    feature count/order without touching cfg."""
    fig, ax = plt.subplots(1, 1, figsize=(5, max(4, 0.4 * len(ctx.S_variable_names))))

    combined_s = pd.concat([ctx.S_whole_df, ctx.YS_whole_df], axis=1)
    corr_s = combined_s.corr().loc[ctx.S_variable_names, "susceptibility"].to_frame()
    sns.heatmap(corr_s, annot=True, cmap="coolwarm", vmin=-1, vmax=1,
                cbar_kws={"label": "Correlation Coefficient"}, ax=ax)
    ax.set_title("Feature vs. Response Correlation")
    ax.set_xlabel("")
    ax.set_ylabel("Feature")

    fig.tight_layout()
    return fig


def feature_scatter_vs_response(ctx, cfg):
    """Port of the "examine data" cell's first plot: each feature vs. the
    whole-dataset response. Uses `ctx.S_variable_names`, not
    `cfg.S_variable_names1` -- see `correlation_heatmaps`'s docstring."""
    response_name = cfg.SRN[0]
    names = ctx.S_variable_names
    fig, axs = plt.subplots(len(names), 1, figsize=(10, 3.5 * len(names)), squeeze=False)
    axs = axs[:, 0]
    for i, (name, values) in enumerate(zip(names, ctx.S_whole_list)):
        axs[i].scatter(ctx.dataset_Cs, values)
        axs[i].set_xlabel(f"{response_name} values")
        axs[i].set_ylabel(f"Values in {name}")
        axs[i].set_title(f"{name} vs {response_name}")
    fig.tight_layout()
    return fig


def feature_histograms(ctx, cfg):
    """Port of the "examine data" cell's second plot: histograms of every
    feature plus the response. Uses `ctx.S_variable_names` -- see
    `correlation_heatmaps`'s docstring."""
    response_name = cfg.SRN[0]
    names = ctx.S_variable_names
    fig, axs = plt.subplots(len(names) + 1, 1, figsize=(10, 3.5 * (len(names) + 1)), squeeze=False)
    axs = axs[:, 0]
    for i, (name, values) in enumerate(zip(names, ctx.S_whole_list)):
        axs[i].hist(values, bins=20, alpha=0.7, color="skyblue", edgecolor="black")
        axs[i].set_xlabel(f"Values in {name}")
        axs[i].set_ylabel("Frequency")
        axs[i].set_title(f"Histogram of {name}")
    axs[len(names)].hist(ctx.dataset_Cs, bins=20, alpha=0.7, color="skyblue", edgecolor="black")
    axs[len(names)].set_xlabel(f"Values in {response_name}")
    axs[len(names)].set_ylabel("Frequency")
    axs[len(names)].set_title(f"Histogram of {response_name}")
    fig.tight_layout()
    return fig


def feature_train_val_scatter(ctx, cfg):
    """Port of the "examine data" cell's third plot: each feature's training
    vs. validation split, plotted against the response. Uses
    `ctx.S_variable_names` -- see `correlation_heatmaps`'s docstring."""
    names = ctx.S_variable_names
    fig, axs = plt.subplots(len(names), 1, figsize=(10, 3.5 * len(names)), squeeze=False)
    axs = axs[:, 0]
    for i, (name, train_values) in enumerate(zip(names, ctx.S_train_list)):
        axs[i].scatter(ctx.Y, train_values, label="Training Data", alpha=0.5)
        axs[i].scatter(ctx.Y_val, ctx.S_val_list[i], label="Validation Data", alpha=0.5)
        axs[i].set_xlabel("Response Value")
        axs[i].set_ylabel(f"Values in {name}")
        axs[i].set_title(f"Train/Val: {name} vs Response Value")
        axs[i].legend()
    fig.tight_layout()
    return fig


def _fig_to_data_uri(fig, dpi=110):
    """Renders a matplotlib figure to a base64 PNG data URI, in memory only
    (no temp file) -- used to inline plots directly into the HTML report."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("ascii")


class _PlainNamePresentationPrinter(MathMLPresentationPrinter):
    """Same as sympy's presentation-MathML printer, except variable/terminal
    names are always emitted verbatim as a single <mi> token, instead of
    sympy's default behavior of splitting a Symbol's name into a base plus
    subscript/superscript pieces around underscores and trailing digits
    (sympy's usual convention for names like `x_1` or `a_M_V`, meant for
    LaTeX-style physics notation). Our terminal names come from
    `sanitize_identifier` and can legitimately contain underscores (e.g.
    `a_M_V`, sanitized from a raw column header like `a:M/V`) or trailing
    digits (e.g. `pw2`) that are just part of the name, not exponents or
    subscripts -- splitting them would render `a_M_V` as "a" with a
    subscript "M V" and silently disagree with every other place that name
    appears (control panel, plots, feature table). This only changes how
    *names* print; operators, fractions, exponents, and radicals are still
    printed by the normal MathMLPresentationPrinter logic below."""

    def _print_Symbol(self, sym, style="plain"):
        mname = self.dom.createElement("mi")
        mname.appendChild(self.dom.createTextNode(sym.name))
        if style == "bold":
            mname.setAttribute("mathvariant", "bold")
        return mname

    _print_MatrixSymbol = _print_Symbol
    _print_RandomSymbol = _print_Symbol


def _expr_to_html_math(result):
    """Renders a model result's simplified equation as native MathML --
    proper superscripts for exponents, stacked fractions instead of `/`, and
    radical signs for `sqrt` -- instead of the raw `x**2 + a/b` sympy string.
    Variable names themselves are left exactly as-is (see
    `_PlainNamePresentationPrinter`) -- only the equation's structure is
    reformatted. MathML is a W3C/HTML standard rendered natively by modern
    browsers (Chrome 109+, Firefox, Safari 17+), so this needs no extra
    JS/CDN and stays fully self-contained. Falls back to the plain-text
    string if simplification failed upstream (`simplified_sympy` is None)
    or, in the rare case some expression shape doesn't convert cleanly, if
    the printer itself raises."""
    sympy_expr = result.get("simplified_sympy")
    text = result.get("simplified_expr", "")
    if sympy_expr is None:
        return f"<code>{text}</code>"
    try:
        mml = _PlainNamePresentationPrinter({}).doprint(sympy_expr)
        return f'<math xmlns="http://www.w3.org/1998/Math/MathML">{mml}</math>'
    except Exception:
        return f"<code>{text}</code>"


def _fmt_val(v):
    if isinstance(v, list):
        return ", ".join(str(x) for x in v) if v else "(none)"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    return str(v)


def _hyperparam_tables_html(cfg):
    """Full grid-search / model hyperparameter dump, grouped to match
    config.py's own section comments -- everything needed to reproduce this
    run, beyond the small selection-criteria subset shown before."""
    groups = [
        ("Grid Search — Chromosome Structure", [
            ("Head length (h_range)", cfg.h_range),
            ("Genes per chromosome (gene_range)", cfg.gene_range),
            ("RNC array length (r_in)", cfg.r_in),
            ("Linkers (link_names)", cfg.link_names),
        ]),
        ("Grid Search — Population &amp; Generations", [
            ("Tournament size (tourn_range)", cfg.tourn_range),
            ("Population size (pop_range)", cfg.pop_range),
            ("Generations (gen_range_s)", cfg.gen_range_s),
            ("Hall-of-fame size (champs_in)", cfg.champs_in),
            ("Repeats per grid cell (Val)", cfg.Val),
            ("Forced-mutation generations (mut_gen)", cfg.mut_gen),
        ]),
        ("Fitness Function", [
            ("Fitness function(s) (fitness_names)", cfg.fitness_names),
        ]),
        ("Model Variables", [
            ("PIML mode", cfg.PIML),
            ("Selection-criteria type (Trans_type)", cfg.Trans_type),
        ]),
        ("Data Prep", [
            ("Scaling method (Meth)", cfg.Meth),
            ("K-fold seeds (kfold_seeds)", cfg.kfold_seeds),
            ("Train+Val % of whole (train_pct_s)", cfg.train_pct_s),
            ("Val % of train+val chunk (val_pct_s)", cfg.val_pct_s),
            ("Drop outliers (S_drop_outliers)", cfg.S_drop_outliers),
            ("Outlier z-score threshold (S_outlier_zscore)", cfg.S_outlier_zscore),
            ("Simplified primitive set (simp)", cfg.simp),
            ("Feature encoding (Feature_encoding)", cfg.Feature_encoding),
            ("Confidence-interval z-score (CI_z)", cfg.CI_z),
        ]),
        ("Feature Selection", [
            ("Manually-dropped feature(s) (S_drop_features)", cfg.S_drop_features or "(none)"),
            ("Auto-selection method / top N",
             f"{cfg.S_feature_selection_method}"
             + (f" / top {cfg.S_feature_selection_top_n}" if cfg.S_feature_selection_top_n else " / (all)")),
        ]),
        ("Inverse Problem", [
            ("Inversible variable(s) (S_inversible_vars)", cfg.S_inversible_vars or "(none)"),
            ("Inverse loss weight (inverse_loss_weight)", cfg.inverse_loss_weight),
            ("Inverse loss method (inverse_loss_method)", cfg.inverse_loss_method),
        ]),
    ]
    html = ""
    for title, rows in groups:
        row_html = "".join(f"<tr><td>{label}</td><td>{_fmt_val(val)}</td></tr>" for label, val in rows)
        html += (f'<h3>{title}</h3><table class="metrics-table"><tr><th>Setting</th><th>Value</th></tr>'
                 f'{row_html}</table>')
    return html


def _dataset_counts_html(ctx, dataset_name):
    """Row counts per split for the dataset -- train/val/test add up to
    `whole` (train+val+test); `whole` is the size of the uploaded file after
    outlier-dropping, not before."""
    row_html = (f"<tr><td>{dataset_name}</td><td>{len(ctx.Y)}</td><td>{len(ctx.Y_val)}</td>"
                f"<td>{len(ctx.Y_test)}</td><td>{len(ctx.dataset_Cs)}</td></tr>")
    return (f'<table class="metrics-table"><tr><th>Dataset</th><th>Train</th><th>Val</th><th>Test</th>'
            f'<th>Whole</th></tr>{row_html}</table>')


def _response_vars_html(cfg, dataset_name):
    src = ", ".join(cfg.SRN) if cfg.SRN else "(unset)"
    return f'<p>Response variable &mdash; {dataset_name}: <code>{src}</code>.</p>'


def _split_metrics_table_html(result):
    """Metrics table for every split the model's result actually contains
    (Train/Val/Test/Whole -- see models.run_source_model), driven off
    `result["results"].keys()` instead of a fixed list."""
    rows = [{"Split": split_label, **split["metrics"]} for split_label, split in result["results"].items()]
    df = pd.DataFrame(rows)
    return df.to_html(index=False, float_format=lambda x: f"{x:.4f}", classes="metrics-table", border=0)


def _split_caption(split_label, dataset_name):
    return f"{dataset_name} {split_label}"


def _split_scatter_gallery_html(result, dataset_name):
    """Scatter-plot gallery, one card per split the result actually
    contains, captioned with the real dataset name (the uploaded file) that
    split evaluates against rather than the raw Train/Val/Test/Whole key
    alone."""
    html = ""
    for split_label, split in result["results"].items():
        uri = _fig_to_data_uri(split["fig_scatter"])
        r2v = split["metrics"]["R2"]
        caption = _split_caption(split_label, dataset_name)
        html += (f'<div class="scatter-card"><img src="{uri}"/>'
                 f'<div class="caption">{caption}, R&sup2;={r2v:.3f}</div></div>')
    return html


def _split_ci_gallery_html(result, cfg, dataset_name):
    """Confidence-interval-plot gallery, one card per split, same caption
    convention as `_split_scatter_gallery_html`."""
    html = ""
    for split_label, split in result["results"].items():
        uri = _fig_to_data_uri(split["fig_ci"])
        caption = _split_caption(split_label, dataset_name)
        html += (f'<div class="scatter-card"><img src="{uri}" style="max-width:220px;"/>'
                 f'<div class="caption">{caption}: &plusmn;{split["conf_int"]:.3f} '
                 f'({cfg.CI_z}-sigma)</div></div>')
    return html


def _inverse_var_names(result):
    """Inverse-problem fork addition: the union of inversible-variable names
    across every split's `inverse_vars` dict (normally identical across
    splits -- one fixed `cfg.S_inversible_vars` for the whole model run --
    but this doesn't assume that). Returns [] when none are configured."""
    names = []
    for split in result["results"].values():
        for v in split.get("inverse_vars", {}):
            if v not in names:
                names.append(v)
    return names


def _inverse_metrics_table_html(result, var_name):
    """Same shape as `_split_metrics_table_html`, but for one inversible
    variable's recovered-value metrics, with a `Coverage` column prepended
    -- and skipping any split where coverage was too low to have metrics
    at all (see `models._report_inverse_variable`)."""
    rows = []
    for split_label, split in result["results"].items():
        iv = split.get("inverse_vars", {}).get(var_name)
        if iv is None or iv["metrics"] is None:
            continue
        rows.append({"Split": split_label, "Coverage": f"{iv['coverage']:.1%}", **iv["metrics"]})
    if not rows:
        return "<p><em>No split had enough recoverable rows to report metrics for this variable.</em></p>"
    df = pd.DataFrame(rows)
    return df.to_html(index=False, float_format=lambda x: f"{x:.4f}", classes="metrics-table", border=0)


def _inverse_scatter_gallery_html(result, var_name, dataset_name):
    html = ""
    for split_label, split in result["results"].items():
        iv = split.get("inverse_vars", {}).get(var_name)
        if iv is None or iv["metrics"] is None:
            continue
        uri = _fig_to_data_uri(iv["fig_scatter"])
        r2v = iv["metrics"]["R2"]
        caption = _split_caption(split_label, dataset_name)
        html += (f'<div class="scatter-card"><img src="{uri}"/>'
                 f'<div class="caption">{caption}, R&sup2;={r2v:.3f}, coverage={iv["coverage"]:.0%}</div></div>')
    return html or "<p><em>No split had enough recoverable rows to plot.</em></p>"


def _inverse_ci_gallery_html(result, cfg, var_name, dataset_name):
    html = ""
    for split_label, split in result["results"].items():
        iv = split.get("inverse_vars", {}).get(var_name)
        if iv is None or iv["metrics"] is None:
            continue
        uri = _fig_to_data_uri(iv["fig_ci"])
        caption = _split_caption(split_label, dataset_name)
        html += (f'<div class="scatter-card"><img src="{uri}" style="max-width:220px;"/>'
                 f'<div class="caption">{caption}: &plusmn;{iv["conf_int"]:.3f} '
                 f'({cfg.CI_z}-sigma)</div></div>')
    return html or "<p><em>No split had enough recoverable rows to plot.</em></p>"


def _inverse_equations_html(result, var_name):
    """Rearranged-equation display, mirroring app.py's UI block (shown
    right before the Coverage/metrics table there) -- for the HTML report.
    `equations` is split-invariant (it's derived solely from the model's
    single best individual, not from per-split data), so unlike the
    metrics/scatter/CI galleries above, this doesn't loop over splits: it
    just pulls the first split's `iv` dict that has the variable at all
    (every split carries the same `equations` list, including the
    too-few-rows branch -- see models.py's `_report_inverse_variable`)."""
    for split in result["results"].values():
        iv = split.get("inverse_vars", {}).get(var_name)
        if iv is not None:
            equations = iv.get("equations") or []
            break
    else:
        equations = []
    if not equations:
        return "<p><em>No algebraic solution could be derived for this variable " \
               "(unsolvable or degree too high).</em></p>"
    items = "".join(f"<li><code>{eq}</code></li>" for eq in equations)
    return f'<p>Rearranged equation (solved for this variable):</p><ul class="equation-list">{items}</ul>'


def _inverse_vars_section_html(cfg, result, dataset_name):
    """Inverse-problem fork addition: one "Inverse-Recovered Variables"
    report section, with one `<h3>` sub-section per inversible variable
    configured for this model -- mirrors the "Metrics" / "Predicted vs.
    Actual" / "Model Reliability" sections above it, but for a recovered
    inversible variable instead of the forward response. Returns ""
    (section omitted entirely) when none are configured, so single-model
    reports for runs that never touched this feature are unchanged."""
    var_names = _inverse_var_names(result)
    if not var_names:
        return ""
    sections = []
    for var_name in var_names:
        sections.append(f"""
        <h3>Inverse-recovered: {var_name}</h3>
        <div class="narrative"><p>Given the true response and the other features, how well can this
        equation be solved <em>back out</em> for this variable? Each row's recovered value is whichever
        algebraic root of the equation landed closest to that row's true value &mdash; this shows
        best-achievable recoverability, not a blind forward prediction. Coverage is the % of rows the
        equation could be solved for at all; unsolvable rows are dropped before computing the metrics
        below (not averaged in as an error).</p></div>
        {_inverse_equations_html(result, var_name)}
        {_inverse_metrics_table_html(result, var_name)}
        <div class="gallery">{_inverse_scatter_gallery_html(result, var_name, dataset_name)}</div>
        <div class="gallery">{_inverse_ci_gallery_html(result, cfg, var_name, dataset_name)}</div>
        """)
    return f"<h2>Inverse-Recovered Variables</h2>{''.join(sections)}"


# Inline CSS for the self-contained HTML reports below (generate_single_model_report
# and generate_equation_building_report) -- covers every class referenced anywhere in
# this file's report bodies (.meta, .eq-box, .gallery, .scatter-card, .caption,
# .metrics-table, .equation-list, .narrative) plus basic page/heading/footer styling.
# This was missing entirely after the Target/Transfer-Learning report functions (which
# used to define/carry it) were removed -- see this module's docstring.
_REPORT_CSS = """
html { background: #ffffff; color-scheme: light; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
       margin: 2rem auto; max-width: 1100px; color: #222; line-height: 1.5; background: #ffffff; }
h1 { font-size: 1.8rem; border-bottom: 3px solid #2187bb; padding-bottom: 0.4rem; }
h2 { font-size: 1.3rem; margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 0.3rem; }
h3 { font-size: 1.05rem; margin-top: 1.2rem; }
.meta { color: #555; font-size: 0.9rem; margin-bottom: 1.5rem; }
.eq-box { border: 1px solid #ccc; border-left: 4px solid #999; border-radius: 4px;
          padding: 0.75rem 1rem; margin: 0.5rem 0; overflow-x: auto; background: #fafafa; }
.gallery { display: flex; flex-wrap: wrap; gap: 1rem; margin: 0.75rem 0; }
.scatter-card { border: 1px solid #e0e0e0; border-radius: 4px; padding: 0.5rem; background: #fff; }
.scatter-card img { max-width: 420px; display: block; }
.caption { font-size: 0.85rem; color: #666; margin-top: 0.3rem; max-width: 420px; }
.metrics-table { border-collapse: collapse; margin: 0.5rem 0 1rem 0; }
.metrics-table th, .metrics-table td { border: 1px solid #ddd; padding: 0.4rem 0.8rem; text-align: left; }
.metrics-table th { background: #f0f4f8; }
.equation-list { margin: 0.5rem 0; }
.equation-list code, .eq-box code { font-family: "SFMono-Regular", Consolas, Menlo, monospace; }
.narrative { color: #444; margin: 0.5rem 0; }
footer { margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #ddd;
         font-size: 0.8rem; color: #888; }
.cg-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.5rem 1.4rem;
    margin: 0 0 1.2rem 0;
    background: #1A0F14;
    border-radius: 26px 9px 26px 9px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.3);
    width: fit-content;
}
.cg-dna { height: 2.1rem; width: auto; flex-shrink: 0; }
.cg-title {
    font-family: 'Trebuchet MS', 'Segoe UI', Helvetica, Arial, sans-serif;
    font-weight: 800;
    font-size: 1.7rem;
    letter-spacing: -0.01em;
    margin: 0;
    padding: 0;
    line-height: 1.1;
}
.cg-title .cg-chiral { color: #FF3355; }
.cg-title .cg-code { color: #B14EFF; }
"""

# Inline SVG double-helix badge, reused verbatim (same path data/colors) from
# the ChiralCode badge at the top of app.py's own sidebar, so the exported
# reports carry the same mark as the live app. Kept here as plain HTML (not
# an external image file) so reports stay fully self-contained -- no file
# path or network dependency, works offline exactly like the embedded
# base64-PNG plots elsewhere in this module.
_LOGO_HTML = """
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
    <div class="cg-title"><span class="cg-chiral">Chiral</span><span class="cg-code">Code</span></div>
</div>
"""


def generate_single_model_report(cfg, ctx, model_name, result, dataset_name="Dataset"):
    """Self-contained HTML report for the (single, forward-GEP) model's run
    -- every plot is inlined as a base64 PNG data URI, so the returned
    string has no external file dependencies and nothing is written to
    disk by this function. Shows whichever splits the model's `results`
    dict actually contains (Train/Val/Test/Whole -- see
    models.run_source_model). `dataset_name` is a display label for the
    uploaded file (app.py passes the actual uploaded filename) -- used
    throughout instead of the generic "Dataset" so the report
    identifies which physical dataset this is."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    body = f"""
    {_LOGO_HTML}
    <h1>{model_name} Report</h1>
    <div class="meta">Generated {generated_at} &middot; Run ID: {cfg.test_id_rec}<br/>
    Dataset: <strong>{dataset_name}</strong></div>

    <h2>Equation</h2>
    <div class="eq-box" style="border-color:#2187bb; font-size:1.2rem;">{_expr_to_html_math(result)}</div>

    <h2>Metrics</h2>
    {_split_metrics_table_html(result)}

    <h2>Predicted vs. Actual</h2>
    <div class="gallery">{_split_scatter_gallery_html(result, dataset_name)}</div>

    <h2>Model Reliability (Confidence Intervals)</h2>
    <div class="gallery">{_split_ci_gallery_html(result, cfg, dataset_name)}</div>

    {_inverse_vars_section_html(cfg, result, dataset_name)}

    <h2>Dataset</h2>
    <p>Dataset: <strong>{dataset_name}</strong></p>
    {_response_vars_html(cfg, dataset_name)}
    <h3>Row counts by split</h3>
    {_dataset_counts_html(ctx, dataset_name)}

    <h2>Hyperparameters</h2>
    {_hyperparam_tables_html(cfg)}

    <footer>Generated on demand from the current in-memory {model_name} result by the ChiralCode Streamlit app.
    Nothing above is written to disk automatically &mdash; use the Download button to keep a copy.</footer>
    """

    return (f"<html><head><meta charset='utf-8'><meta name='color-scheme' content='light'>"
            f"<title>ChiralCode &mdash; {model_name} Report</title>"
            f"<style>{_REPORT_CSS}</style></head><body>{body}</body></html>")


def generate_equation_building_report(cfg, ctx, model_key, source_type, equation_str, terms, weights, enabled,
                                       bias, scale, fit_summary, fig, dataset_name="Dataset"):
    """Self-contained HTML report for the Equation Building tab's *current*
    equation (`model_key`) -- either the hand-tuned equation (if the
    Hand-tune subtab has been used) or, failing that, the plain auto-fit
    (regression) equation (`source_type` is "Hand-tuned" or "Auto-fit
    (regression)", purely descriptive text; the caller decides which one
    applies and passes matching `equation_str`/`weights`/`enabled`/`bias`/
    `scale` -- see `equation_builder.hand_tuned_equation_string`, reused
    verbatim for both cases since an auto-fit equation is just a
    hand-tuned one with every term enabled and bias=0/scale=1). Shows the
    final equation string, a per-term weight/on-off table, train/test
    R^2, and a real-vs-predicted plot -- everything needed to document
    which equation you ended up with and how well it performs, without
    the full single-model report's CI/hyperparameter detail. Every plot
    is inlined as a base64 PNG data URI, same as the other report
    functions -- nothing is written to disk."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    term_rows = "".join(
        f"<tr><td>{t}</td><td>{'Yes' if on else 'No'}</td><td>{w:.6g}</td></tr>"
        for t, on, w in zip(terms, enabled, weights)
    )
    term_table = (f'<table class="metrics-table"><tr><th>Term</th><th>Enabled</th><th>Weight</th></tr>'
                  f"{term_rows}</table>")

    metric_rows = f'<tr><td>Train+Val</td><td>{fit_summary["train_r2"]:.4f}</td></tr>'
    if fit_summary.get("test_r2") is not None:
        metric_rows += f'<tr><td>Test</td><td>{fit_summary["test_r2"]:.4f}</td></tr>'
    metrics_table = f'<table class="metrics-table"><tr><th>Split</th><th>R&sup2;</th></tr>{metric_rows}</table>'

    plot_html = f'<div class="scatter-card"><img src="{_fig_to_data_uri(fig)}"/></div>'

    body = f"""
    {_LOGO_HTML}
    <h1>Equation Building Report</h1>
    <div class="meta">Generated {generated_at} &middot; Run ID: {cfg.test_id_rec}<br/>
    Model: <strong>{model_key}</strong> &middot; Equation source: <strong>{source_type}</strong><br/>
    Dataset: <strong>{dataset_name}</strong></div>

    <h2>Equation</h2>
    <div class="eq-box" style="border-color:#2187bb; font-size:1.2rem;"><code>{equation_str}</code></div>

    <h2>Term weights, bias &amp; scale</h2>
    {term_table}
    <p>Bias: <strong>{bias:.6g}</strong> &middot; Scale: <strong>{scale:.6g}</strong></p>

    <h2>Fit quality (R&sup2;)</h2>
    {metrics_table}

    <h2>Real vs Predicted</h2>
    <div class="gallery">{plot_html}</div>

    <footer>Generated on demand from the current in-memory Equation Building state ({model_key}, {source_type}) by
    the ChiralCode Streamlit app. Nothing above is written to disk automatically &mdash; use the Download button to
    keep a copy.</footer>
    """

    return (f"<html><head><meta charset='utf-8'><meta name='color-scheme' content='light'>"
            f"<title>ChiralCode &mdash; Equation Building Report"
            f"</title><style>{_REPORT_CSS}</style></head><body>{body}</body></html>")


def export_csv(cfg, metrics, grid_info, split_label, model_name, seed, extra_cols=None, filename_suffix=""):
    """`extra_cols`/`filename_suffix` (both optional, default to a no-op so
    every existing call site is unaffected): inverse-problem fork addition,
    lets a caller reporting an inverse-recovered variable (instead of the
    ordinary forward response) tag on identifying columns (e.g. which
    variable, its coverage %) and keep its CSV in a separate file from the
    response's own, without duplicating this function."""
    if not cfg.rec_res:
        return None
    os.makedirs(cfg.results_dir, exist_ok=True)
    row = {
        "R": [metrics["R"]], "R^2": [metrics["R2"]], "MAE": [metrics["MAE"]], "RMSE": [metrics["RMSE"]],
        "Random_Seed": [seed], "Execution_ID": [cfg.test_id_rec], "Timestamp": [datetime.now().isoformat(timespec="seconds")],
        **({k: [v] for k, v in extra_cols.items()} if extra_cols else {}),
        **{k: [v] for k, v in grid_info.items()},
    }
    df = pd.DataFrame(row)
    path = os.path.join(cfg.results_dir, f"{model_name}_{split_label}{filename_suffix}.csv")
    write_header = cfg.rec_new or not os.path.exists(path)
    df.to_csv(path, mode="w" if write_header else "a", index=False, header=write_header)
    return path
