"""
Control-panel configuration, mirroring the "CONTROL PANEL" cell of the
original notebook. Defaults match the notebook's own defaults except where
noted. Clustering, the separate Baseline dataset comparison, and the
Target/Transfer-Learning machinery (Target dataset, Transfer Model, Data
Availability Analysis) have all been dropped entirely -- this app now only
ever evolves a GEP equation against a single ("Source") dataset. Per the
notebook's own "Manual" note (which already said the second dataset wasn't
really needed):

    # 2M2P
    # only need source and target, baseline data is irrelevant
    # set PIML = Default
    # set trans_type = basic_s
    # make sure that fitness function does not have units!

A few control-panel variables from the notebook are wired up to nothing in
the underlying algorithm (dead/vestigial in the source notebook itself).
They are still exposed for transparency but flagged with `dead=True` so the
UI can show a "no effect" note instead of silently pretending they work:
  - Val_eval: both branches of the notebook's if/else compute the same thing
  - rounding, kft, Kft: never read anywhere after being set
  - pop_auto=True: references an undefined `variable_names` name (NameError)
  - PIML='Beam'/'Column': reference an undefined `phys_train` array

A few more fields are accepted for fidelity with the notebook's control panel
but are not wired to any logic in this port specifically (they gated
plotting/toggling behavior in notebook cells that this app always runs, or
were never read at all): `drop_outlier`, `units`, `conf`.

`data_graph` *is* wired up: it toggles the feature scatter/histogram/
train-val exploration plots shown after "Process data" (the correlation
heatmap is unconditional, matching the notebook).
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # --- File settings -----------------------------------------------------
    test_id_rec: str = "2M2P_run"
    rec_new: bool = False
    rec_res: bool = True

    # --- Variable names / features ------------------------------------------
    S_variable_names1: List[str] = field(default_factory=lambda: [
        "bw", "b", "h", "d", "a:M/V", "a:STM", "a/d", "Bear", "pw", "fc", "ag", "fy"])
    SRN: List[str] = field(default_factory=lambda: ["Vu"])
    S_OHE: List[str] = field(default_factory=list)
    # App-only additions (no notebook equivalent): non-numeric columns from
    # the uploaded file to keep and one-hot-encode. The notebook's own data
    # import (and this app's `S_OHE`/`T_OHE` above) only ever worked on
    # already-numeric columns -- true string/categorical columns were always
    # silently dropped before a control-panel field could even reference
    # them. These two fields, populated by the UI's auto-detected-column
    # checkboxes, let the user opt specific non-numeric columns back in
    # instead. At processing time they're combined with `S_OHE`/`T_OHE` for
    # the actual one-hot expansion -- see `data_pipeline.process_data`.
    S_ohe_extra: List[str] = field(default_factory=list)

    # App-only additions (no notebook equivalent): explicitly choose which of
    # a file's own numeric columns is the response, instead of always using
    # whichever one happens to be last in file column order. "" (the
    # default) means "use the file's last numeric column", matching the
    # notebook's/this port's original, unconfigurable behavior exactly --
    # see `data_pipeline._read_and_select`'s `response_col` parameter, which
    # this is threaded through to. Only meaningful together with an actual
    # uploaded file; has no effect on `S_variable_names1`/`SRN` themselves
    # (those still just supply display *names*, positionally, same as ever).
    S_response_col: str = ""

    # App-only additions (no notebook equivalent): manual feature dropping and
    # automatic top-N feature selection. Both operate on the plain feature
    # name list above (S_variable_names1) and are applied as a
    # post-processing step on top of `process_data`'s output -- see
    # `data_pipeline.select_features`. Automatic selection is always computed
    # from the training+validation split only (never the held-out test set),
    # to avoid leaking test-set information into which features get kept.
    S_drop_features: List[str] = field(default_factory=list)
    S_feature_selection_method: str = "None"  # None, Random Forest Importance, Linear Correlation, Linear Independence (QR)
    S_feature_selection_top_n: int = 0  # 0 = disabled (keep everything not manually dropped)

    # App-only additions (no notebook/upstream equivalent, inverse-problem
    # fork only): "inversible variables" -- a subset of the kept
    # feature names (see "2. Response & Feature Variables" in the UI) that
    # the evolved equation should also be solvable *for*, given the response
    # and the other features, not just usable to predict the response
    # forward. `inverse_loss_weight` (lambda) is the shared weight applied
    # to the (normalized) inverse-error term(s) in the combined fitness:
    # fitness = forward_error + lambda * mean(normalized inverse errors).
    S_inversible_vars: List[str] = field(default_factory=list)
    inverse_loss_weight: float = 1.0
    # Which training-time inverse-loss implementation to use (see
    # fitness.build_inverse_spec's docstring for the full tradeoffs):
    # "recovery" solves the equation symbolically (SymPy) and scores the
    # oracle-best-root recovered value's error -- faithful to what's
    # reported, but expensive, and can be fooled by a weak lever-arm on a
    # variable whose own scale is tiny relative to the response's noise.
    # "sensitivity" skips solving entirely during training and estimates
    # the implied recovery error from a cheap finite-difference lever-arm
    # estimate instead -- directly targets that weak-lever-arm failure mode
    # and is much cheaper, at the cost of being a local-linear
    # approximation. Reporting (the Results UI/report's equation display
    # and recovered-value metrics) always uses the "recovery"-style exact
    # solve regardless of this setting -- it only affects GA selection.
    inverse_loss_method: str = "recovery"

    # Inverse-problem fork only, on top of the hard "appears exactly once"
    # selection constraint above (fitness.individual_satisfies_inverse_
    # constraint): a *second*, numeric selection-time gate that further
    # restricts the final individual to ones that appear to *genuinely* use
    # the inversible variable(s), not just structurally contain them.
    # Diagnosed via a real validation run where an equation passed the
    # "exactly once" check by burying the variable in a near-singular term
    # whose effect on the response was negligible -- its "recovered" value
    # only correlated with ground truth because of a confound in the data
    # (bigger examples tended to have a bigger value of that variable, for
    # reasons unrelated to the response), not because the equation actually
    # used the response to invert it. Checks two things per inversible
    # variable (both must pass -- see fitness.individual_passes_inverse_
    # quality_gate for the full explanation):
    # (1) fitness.conditioning_ratio (forward MAE / (median sensitivity *
    #     variable's std)) must not exceed inverse_quality_max_conditioning_
    #     ratio -- near 1 is healthy, large means the equation's lever-arm
    #     on this variable is weak relative to the forward fit's own noise.
    # (2) a permutation/shuffle test: recomputing the recovery with the
    #     response shuffled across rows must be meaningfully *worse* than
    #     the real recovery (by at least inverse_quality_min_shuffle_
    #     improvement, a fraction) -- if shuffling the response barely hurts
    #     recovery accuracy, the equation isn't actually using the response
    #     to invert, whatever else it might be doing.
    # Off by default so existing runs/behavior are unaffected until turned
    # on. When enabled but no individual passes both checks, falls back to
    # the structural-only selection (same fallback philosophy as that
    # constraint itself) rather than reporting nothing.
    inverse_quality_gate_enabled: bool = False
    inverse_quality_max_conditioning_ratio: float = 10.0
    inverse_quality_min_shuffle_improvement: float = 0.1

    # --- Data prep -----------------------------------------------------------
    drop_outlier: bool = True
    Meth: str = "None"  # None, Z-Score, Log-Scaling, Linear-Scaling, MinMax-Standard
    kfold_seeds: List[int] = field(default_factory=lambda: [28])
    kfold_seeds_S: List[int] = field(default_factory=lambda: [28])

    # App-only additions (no notebook equivalent, and distinct from the dead
    # `drop_outlier` flag above, which is a notebook-fidelity field that was
    # never wired to anything in this port): real, working z-score outlier
    # detection on the response column, computed and applied *before* the
    # train/val/test split (so train_pct_s/val_pct_s percentages describe the
    # already-cleaned data, not the raw upload). A row is flagged when
    # |value - mean| > outlier_zscore * std, using `data_pipeline.
    # detect_outliers` -- the exact same function the UI's live
    # outlier-count preview uses, so what's previewed before processing
    # always matches what's actually dropped.
    S_drop_outliers: bool = False
    S_outlier_zscore: float = 3.0

    # --- Data distribution -----------------------------------------------------
    # The dataset is split in two simple steps:
    #   1. train_pct_s: what fraction of the *whole* dataset goes to train+val
    #      combined (the rest becomes the held-out test set).
    #   2. val_pct_s: what fraction of *that* train+val chunk is carved out as
    #      validation (the remainder is the final training set).
    # e.g. train_pct_s=0.3, val_pct_s=0.5 -> 70% test, 15% train, 15% val.
    train_pct_s: float = 0.7
    val_pct_s: float = 0.15

    # --- Hyperparameters (grid-search ranges) --------------------------------
    h_range: List[int] = field(default_factory=lambda: [5])
    gene_range: List[int] = field(default_factory=lambda: [4])
    r_in: int = 10
    link_names: List[str] = field(default_factory=lambda: ["Link_sum_4 (4 genes)"])  # paired by index with gene_range

    fitness_names: List[str] = field(default_factory=lambda: ["MAE (evaluate_MAE_GEP)"])
    Val_eval: str = "no"  # dead: no functional effect in source notebook

    tourn_range: List[int] = field(default_factory=lambda: [5])
    pop_auto: bool = False  # True is broken in the source notebook; kept off
    pop_range: List[int] = field(default_factory=lambda: [50])
    gen_range_s: List[int] = field(default_factory=lambda: [100])
    mut_gen: int = 1
    champs_in: int = 3
    Val: int = 50

    # --- Model variables ----------------------------------------------------
    PIML: str = "Default"  # Beam/Column are broken in the source notebook (undefined phys_train)
    Trans_type: str = "R2"  # R2, MAE, MSE -- selection-criteria type used to pick the final individual
    rounding: str = "ceil"  # dead: never read after being set
    kft: bool = False       # dead: never read after being set
    Kft: float = 0.25       # dead: never read after being set

    # --- Miscellaneous -----------------------------------------------------
    simp: bool = True
    units: bool = False
    conf: bool = True
    CI_z: float = 1.96
    data_graph: bool = True
    Feature_encoding: bool = True

    # --- App-only settings (no notebook equivalent) -------------------------
    results_dir: str = "results"


FEATURE_SELECTION_METHODS = [
    "None", "Random Forest Importance", "Linear Correlation", "Linear Independence (QR)",
]
