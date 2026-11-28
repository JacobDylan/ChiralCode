# ChiralCode

<p align="center"><img src="assets/ChiralCode_logo.png" alt="ChiralCode" width="400"></p>

**Inverse-aware symbolic regression: evolve closed-form equations that
predict a response forward, and can also be solved backward for a chosen
input.**

## The idea in one sentence

ChiralCode uses Gene Expression Programming (GEP) to evolve readable
equations `Y = f(x1, ..., xn)` for your data, and you can flag one or more
inputs as *inversible*, which makes the search also reward equations that
can be rearranged algebraically to solve for that input from the response
and the other inputs, and that give back the right value when they are.

```
Forward:   Vu = f(fc, bw, d, a/d, pw, ...)          predict the response
Inverse:   a/d = g(Vu, fc, bw, d, pw, ...)          the same equation, solved backward
```

Design work often runs backward: you know the capacity you need and want the
dimension or ratio that delivers it. Design codes do this by isolating a
term and solving for it. An equation fitted only for forward accuracy can't
always be inverted that way. It may not be solvable for the variable at
all, or it may be solvable but so insensitive to that variable that small
errors in the response become huge errors in the recovered value.
ChiralCode makes invertibility part of what the search optimizes and checks
it explicitly, instead of finding out afterwards.

The name comes from chirality: a chiral object and its mirror image have the
same structure but can't be superimposed, which is how a forward equation
relates to its inverse. "Code" is both the genetic code GEP borrows from
and the equation it evolves.

## How the inverse side works

With no inversible variables selected, ChiralCode is ordinary GEP symbolic
regression with MAE fitness. Each inversible variable adds three layers:

1. **Inverse-aware fitness (soft pressure during evolution).**
   `fitness = forward_error + λ · mean(normalized inverse errors)`.
   The forward error is divided by `std(Y)` so both terms are scale-free,
   and each inverse error is capped at 3 standard deviations of its variable
   so one pathological row can't dominate. Two interchangeable methods
   compute the inverse error:
   - **recovery**: solve the equation symbolically (SymPy) for the
     variable, evaluate the root(s) on every row, and score the recovered
     value against the truth. Exact, but it pays a symbolic solve at every
     fitness evaluation.
   - **sensitivity**: skip solving during training and estimate the implied
     recovery error from a finite-difference lever arm,
     `forward_MAE / median(|dY/dx|)`. Much cheaper, and aimed directly at
     equations whose dependence on the variable is too weak to invert
     reliably.
2. **Solvability constraint (hard, at selection).** The final equation is
   chosen only from individuals in which each inversible variable appears
   exactly once, so the equation can be rearranged for it in closed form.
   Linear and quadratic solutions are used; cubics and higher are treated as
   unsolvable.
3. **Inverse quality gate (optional, at selection).** "Appears once" is not
   enough on its own: an equation can contain the variable in a term that
   barely affects the response, and the "recovered" value then tracks the
   truth only through correlations among the inputs. With the gate on, each
   inversible variable must also pass:
   - a **conditioning ratio** check,
     `forward_MAE / (median sensitivity × std(variable))` at or below a
     threshold (near 1 is healthy; large means the forward fit's own noise
     swamps the equation's leverage on the variable), and
   - a **response-shuffle** check: recovering the variable with the
     response shuffled across rows must be clearly worse than recovering it
     with the real response. If shuffling barely matters, the equation
     isn't using the response to invert.

Selection falls back gracefully: if nothing passes the quality gate it uses
the solvability constraint alone, and if nothing satisfies that either it
uses the unconstrained best individual. The run log says which case
happened.

Reported inverse results always use the exact symbolic solve, whichever
fitness method trained the model. When an equation has two roots, the
reported metrics use the root closest to the true value on each row
(*oracle* root selection, a best-case measure of invertibility). The run
artifacts also include a *truth-free* selection that doesn't look at the
true value.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

or just run `./run_app.sh` (Linux/macOS) / double-click `run_app.bat`
(Windows) after installing the requirements once.

Then, in the sidebar:

1. **Datasets**: pick a bundled synthetic demo dataset, or upload your own
   `.csv`/`.xlsx`/`.xls` file. Non-numeric columns are listed with their
   distinct-value counts; one-hot encode the ones you want and the rest are
   dropped.
2. **Response & feature variables**: pick the response column and the
   feature columns, then pick the **inversible variable(s)** among the
   kept features, the inverse loss weight λ, the inverse loss method, and
   whether to use the inverse quality gate (with its two thresholds).
   Column names that aren't valid Python identifiers (e.g. `a:M/V`, `a/d`)
   are mapped to safe names (`a_M_V`, `a_d`) automatically.
3. **Feature selection (optional)**: keep only the top N features by
   random-forest importance, linear correlation, or linear independence
   (QR). Rankings use only the training and validation rows, never the test
   set.
4. **Data prep**: feature scaling, optional z-score outlier removal on the
   response, and the train / validation / test split.
5. **Hyperparameters**: head length, gene count and linker, population
   size, generations, tournament size, elitism, and how many independent
   GEP runs to average per setting. List fields take comma-separated values
   and the app runs the full grid over every combination.
6. **Model settings**: the score (R², MAE or MSE) used to pick the final
   individual.
7. **Misc**: simplified operator set, target-mean encoding of one-hot
   groups, and confidence-interval settings.
8. **Process data**: runs the split, scaling and encoding, and shows a
   correlation heatmap and exploration plots.
9. **Run**: runs the model in the background with live progress and a Stop
   button. (The UI calls it the "Source Model", a name kept from the 2M2P
   code it grew out of; there is only one model.)

## Built-in demo datasets

ChiralCode ships with two demo datasets, and both are **entirely
synthetic**, generated by `make_synthetic_beams.py`. No experimental
records are included or resampled.

| File | Rows | Population |
|---|---|---|
| `sample_data/synthetic_deep_beams.xlsx` | 600 | deep RC beams without shear reinforcement, a/d from 0.3 to 2.5 |
| `sample_data/synthetic_slender_beams.xlsx` | 600 | slender RC beams without shear reinforcement, a/d from 2.5 to 6 |

Both use the same columns, which also match the app's default feature
names:

| Column | Meaning (units) |
|---|---|
| `bw`, `b` | web width and flange/overall width (mm) |
| `h`, `d` | total and effective depth (mm) |
| `a:M/V`, `a:STM`, `a/d` | shear span as M/V, shear span for strut-and-tie models (mm), and a/d (-) |
| `Bear` | bearing plate length (mm) |
| `pw` | longitudinal reinforcement ratio (%) |
| `fc`, `fy` | concrete compressive strength and steel yield strength (MPa) |
| `ag` | maximum aggregate size (mm) |
| `Vu` | shear capacity (kN), the response (last column) |

`Vu` is the ACI 318 simplified one-way shear capacity multiplied by known
factors plus random scatter:

```
shared  = 0.17*sqrt(fc)*bw*d/1000                       # ACI 318 baseline (kN)
          * sqrt((1 + 300/(25*19)) / (1 + d/(25*ag)))   # size effect
          * (pw/1.5)**0.3                               # reinforcement

Deep:     Vu = shared * (2.5/(a/d))**0.9 * (Bear/(0.4*d))**0.15 * eps   # arch action + bearing
Slender:  Vu = shared * (2.5/(a/d))**0.33 * eps                          # beam action

ln(eps) ~ N(0, 0.12**2)
```

This is the same physics as the demo data in
[2M2P](https://github.com/JacobDylan/2M2P) and
[OpenFormula](https://github.com/JacobDylan/OpenFormula).

Because the true equations are known, the demo data shows what the inverse
side can and can't do. In the deep-beam set, `a/d` enters with exponent
−0.9, so `Vu` carries a lot of information about it and it is the natural
first inversible variable to try. `pw` enters with exponent 0.3: 12%
scatter in `Vu` becomes roughly 40% scatter in any `pw` recovered from it,
however good the equation. `fy` has no effect on `Vu` at all, so no
equation can genuinely recover it, and the inverse quality gate is
meant to reject equations that appear to.
Regenerate or resize the files with
`python make_synthetic_beams.py --n-deep 1000 --n-slender 300 --seed 7`.

## What you get out of it

- **Results tab**: R, R², MAE, RMSE, MSE, Pearson and Spearman on every
  split, predicted-vs-actual and confidence-interval plots, and the
  simplified best equation. For each inversible variable: the equation
  rearranged for that variable, recovered-vs-true plots, and recovery
  coverage (the share of rows with a real, finite root) and error metrics
  on every split.
- **Equation Building tab**: split the equation into its additive terms,
  see how each term behaves on the data, refit each term's coefficient by
  OLS or Ridge regression (fit on the training and validation rows, scored
  on the held-out test rows), or switch terms on and off and tune their
  weights by hand.
- **Report tab**: a self-contained HTML report with the forward and
  rearranged equations (rendered as MathML), metrics tables, plots,
  dataset sizes, and every setting needed to reproduce the run. Nothing is
  written to disk unless you click Download.
- **Run artifacts**: a `run_summary.json` (settings, equation, forward
  and inverse metrics, conditioning and search diagnostics) and a
  per-row `predictions.csv` for the latest run, for tracking runs across
  experiments.

## Files

- `app.py`: the Streamlit UI.
- `config.py`: every setting, with its default and what it does.
- `data_pipeline.py`: reading, cleaning, splitting, scaling, one-hot
  encoding and feature selection.
- `gep_core.py`: GEP building blocks (primitive set, linkers, toolbox).
- `fitness.py`: forward and inverse-aware fitness, symbolic inversion, the
  solvability constraint and the inverse quality gate.
- `state.py`: shared run state used by the fitness functions.
- `models.py`: the grid-search runner and final-individual selection.
- `equation_builder.py`: term decomposition and refitting for the
  Equation Building tab.
- `report.py`: plots and the HTML report.
- `experiment_export.py`: the run-artifact JSON/CSV export.
- `sample_data/`: the bundled synthetic demo datasets (see above).
- `make_synthetic_beams.py`: the script that generates them.

## Practical notes

- **Runs entirely on your own machine.** Nothing is uploaded anywhere.
- **Runtime depends on your settings.** The defaults average 50
  independent GEP runs per hyperparameter combination, and the
  **recovery** inverse method adds a symbolic solve to every fitness
  evaluation, so a default run with an inversible variable can take tens
  of minutes. Set "Repeats per grid cell" (`Val`) to 1-5 for a quick first
  look, and try the **sensitivity** method if recovery is too slow. Every
  extra value in a grid-search list multiplies the runtime.
- **ChiralCode grew out of 2M2P**, which itself began as a Jupyter
  research notebook. It keeps the notebook's GEP algorithm and its
  control-panel settings. A few of those settings had no effect in the
  original notebook; they are still exposed for transparency and labeled
  "no effect" (see the docstring at the top of `config.py`).

## Caveats

- Only linear and quadratic inversions are solved; an equation that is
  cubic or higher in an inversible variable counts as unsolvable for it.
- The headline inverse metrics use oracle root selection (see above), so
  they describe how invertible the equation is at best. Use the truth-free
  columns in the run artifacts for what you'd get without knowing the
  answer.
- Feature scaling is fit on the training split only and then applied to
  validation and test. The original notebook fit it on the whole dataset,
  so scaled runs won't reproduce its numbers exactly.
- Remove constant columns before using Z-Score or Linear-Scaling; a
  column with zero spread in the training split can't be scaled.
- Random splits use only the first entry of `kfold_seeds`.
