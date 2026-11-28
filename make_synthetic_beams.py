"""
Generate ChiralCode's bundled synthetic demo datasets:

    sample_data/synthetic_deep_beams.xlsx      600 deep beams
    sample_data/synthetic_slender_beams.xlsx   600 slender beams

Every value in both files is artificial. The inputs are drawn at random from
typical engineering ranges for reinforced concrete beams without shear
reinforcement (no experimental records are copied or resampled), and the
shear capacity Vu is computed from the closed-form models below plus random
scatter. The physics is the same as the demo data shipped with 2M2P and
OpenFormula, so results can be compared across the three tools.

Because the generating equations are known, they double as a check on the
inverse side of ChiralCode: each feature's exponent says how much leverage
Vu gives you when solving backward for it. In the deep-beam set, a/d enters
with exponent -0.9 (strong leverage, so it should recover well from Vu),
pw with exponent 0.3 (weak leverage: 12% scatter in Vu becomes roughly 40%
scatter in a recovered pw), and fy not at all (it cannot be recovered from
Vu, and any equation that claims to do so is exploiting a correlation, not
the physics).

Columns (units), identical in both files:
    bw     web width (mm)
    b      flange / overall width (mm), equal to bw for rectangular beams
    h      total depth (mm)
    d      effective depth (mm)
    a:M/V  shear span taken as M/V (mm)
    a:STM  shear span used for strut-and-tie models (mm), >= a:M/V
    a/d    shear span-to-depth ratio, a:M/V / d (-)
    Bear   bearing plate length (mm)
    pw     longitudinal reinforcement ratio (%)
    fc     concrete compressive strength (MPa)
    ag     maximum aggregate size (mm)
    fy     longitudinal reinforcement yield strength (MPa); has no effect on
           Vu in either model, so it serves as an uninformative feature
    Vu     shear capacity (kN), the response (last column)

Shared terms:
    Vc_ACI = 0.17 * sqrt(fc) * bw * d / 1000                    (kN)
    k_size = sqrt((1 + 300 / (25 * 19)) / (1 + d / (25 * ag)))  size effect
    k_rho  = (pw / 1.5) ** 0.3                                  dowel / reinforcement

Deep (0.3 <= a/d <= 2.5, arch action):
    Vu = Vc_ACI * k_size * k_rho * (2.5 / (a/d)) ** 0.9 * (Bear / (0.4 * d)) ** 0.15 * eps

Slender (2.5 <= a/d <= 6, beam action; Bear has no effect here):
    Vu = Vc_ACI * k_size * k_rho * (2.5 / (a/d)) ** 0.33 * eps

    ln(eps) ~ N(0, 0.12^2) in both.

Usage:
    python make_synthetic_beams.py                     # writes both files
    python make_synthetic_beams.py --n-deep 1000 --n-slender 300 --seed 7
"""
import argparse
import os

import numpy as np
import pandas as pd

COLUMNS = ["bw", "b", "h", "d", "a:M/V", "a:STM", "a/d", "Bear", "pw", "fc", "ag", "fy", "Vu"]
HERE = os.path.dirname(os.path.abspath(__file__))


def _sample_inputs(rng, n, a_d_range):
    d = np.clip(rng.lognormal(np.log(330), 0.45, n), 130, 1100).round()
    h = (d * rng.uniform(1.08, 1.22, n)).round()
    bw = rng.choice([100, 125, 150, 160, 180, 200, 250, 300, 400, 500],
                    size=n, p=[.05, .08, .25, .12, .08, .2, .08, .07, .04, .03]).astype(float)
    flanged = rng.random(n) < 0.06
    b = np.where(flanged, (bw * rng.uniform(1.3, 3.0, n)).round(), bw)

    a_d = rng.uniform(*a_d_range, n).round(2)
    a_mv = (a_d * d).round()
    a_d = (a_mv / d).round(2)  # keep a/d exactly consistent with a:M/V / d
    a_stm = np.where(rng.random(n) < 0.6, (a_mv * rng.uniform(1.0, 1.25, n)).round(), a_mv)

    bear = (np.clip(d * rng.uniform(0.2, 0.6, n), 50, 400) / 10).round() * 10
    pw = np.clip(rng.lognormal(np.log(1.8), 0.5, n), 0.3, 6.0).round(2)
    fc = np.clip(rng.lognormal(np.log(30), 0.35, n), 15, 100).round(1)
    ag = rng.choice([10, 13, 16, 19, 20, 25, 32], size=n, p=[.08, .1, .17, .3, .15, .15, .05]).astype(float)
    fy = (rng.normal(460, 45, n) / 5).round() * 5
    return dict(bw=bw, b=b, h=h, d=d, a_mv=a_mv, a_stm=a_stm, a_d=a_d, bear=bear, pw=pw, fc=fc, ag=ag, fy=fy)


def _to_frame(x, vu):
    df = pd.DataFrame({
        "bw": x["bw"], "b": x["b"], "h": x["h"], "d": x["d"], "a:M/V": x["a_mv"], "a:STM": x["a_stm"],
        "a/d": x["a_d"], "Bear": x["bear"], "pw": x["pw"], "fc": x["fc"], "ag": x["ag"], "fy": x["fy"],
        "Vu": vu.round(1),
    })
    for c in ["bw", "b", "h", "d", "a:M/V", "a:STM", "Bear", "ag", "fy"]:
        df[c] = df[c].astype(int)
    return df[COLUMNS]


def _shared_terms(x):
    vc_aci = 0.17 * np.sqrt(x["fc"]) * x["bw"] * x["d"] / 1000
    k_size = np.sqrt((1 + 300 / (25 * 19)) / (1 + x["d"] / (25 * x["ag"])))
    k_rho = (x["pw"] / 1.5) ** 0.3
    return vc_aci * k_size * k_rho


def make_deep(n=600, seed=2026):
    rng = np.random.default_rng(seed + 1)
    x = _sample_inputs(rng, n, (0.3, 2.5))
    eps = rng.lognormal(0.0, 0.12, n)
    vu = _shared_terms(x) * (2.5 / x["a_d"]) ** 0.9 * (x["bear"] / (0.4 * x["d"])) ** 0.15 * eps
    return _to_frame(x, vu)


def make_slender(n=600, seed=2026):
    rng = np.random.default_rng(seed)
    x = _sample_inputs(rng, n, (2.5, 6.0))
    eps = rng.lognormal(0.0, 0.12, n)
    vu = _shared_terms(x) * (2.5 / x["a_d"]) ** 0.33 * eps
    return _to_frame(x, vu)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-deep", type=int, default=600, help="number of synthetic deep beams")
    ap.add_argument("--n-slender", type=int, default=600, help="number of synthetic slender beams")
    ap.add_argument("--seed", type=int, default=2026, help="random seed")
    ap.add_argument("--deep-out", default=os.path.join(HERE, "sample_data", "synthetic_deep_beams.xlsx"),
                    help="deep-beam output .xlsx path")
    ap.add_argument("--slender-out", default=os.path.join(HERE, "sample_data", "synthetic_slender_beams.xlsx"),
                    help="slender-beam output .xlsx path")
    args = ap.parse_args()
    for path in (args.deep_out, args.slender_out):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    deep = make_deep(args.n_deep, args.seed)
    slender = make_slender(args.n_slender, args.seed)
    deep.to_excel(args.deep_out, index=False)
    slender.to_excel(args.slender_out, index=False)
    print(f"Wrote {len(deep)} synthetic deep beams to {args.deep_out}")
    print(f"Wrote {len(slender)} synthetic slender beams to {args.slender_out}")


if __name__ == "__main__":
    main()
