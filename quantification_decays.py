import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("./simple_fit_helene.csv")
peaks = ["BATP", "AATP", "GATP", "PI", "PME"]
datasets = ["leupold_dec", "leupold_feb", "jojo_april", "aga_november"]  # row order

names = {
    "leupold_dec":  "Exp.1 (NMR Tubes)",
    "leupold_feb":  "Exp.2 (Holder)",
    "jojo_april":   "Exp.3 (Holder)",
    "aga_november": "Exp.4 (Holder)",
}

df = df[df["dataset"].isin(datasets)]

df["dataset"] = df["dataset"].map(names)
SCAN_MIN = 8.3  # minutes per scan; replace with the real value from your timestamps

def fit_group(g: pd.DataFrame) -> pd.Series:
    g = g.sort_values("scan_no")
    t = g["scan_no"].to_numpy(float) * SCAN_MIN / 60   # hours
    y = g["amplitude"].to_numpy(float)
    n = len(t)
    r = stats.linregress(t, y)

    y0 = r.intercept + r.slope * t.min()               # fitted start value (t.min() = 0)
    tcrit = stats.t.ppf(0.975, n - 2)
    ci = tcrit * r.stderr

    return pd.Series({
        "n_scans":        n,
        "duration_h":     t.max() - t.min(),
        "slope":          r.slope,                      # amplitude units per hour
        "slope_se":       r.stderr,
        "baseline":       y0,
        "rate_pct_per_h": 100 * r.slope / y0,
        "ci_pct_per_h":   100 * ci / y0,
        "r2":             r.rvalue ** 2,
        "p":              r.pvalue,
    })


res = df.groupby(["dataset", "peak"]).apply(fit_group, include_groups=False)

cells = res.apply(
    lambda r: f"{r.rate_pct_per_h:+.1f} $\\pm$ {r.ci_pct_per_h:.1f}", axis=1
)

caption=("Fitted linear rate of change in amplitude (\\% of the fitted initial "
         "amplitude per hour, estimate $\\pm$ 95\\% CI of the fit, single experiments).")
table = cells.unstack("peak")[peaks].reindex(list(names.values()))  # fixes row order too

table.to_latex(
    "./quantification_tabular.tex",
    escape=False,
    caption=caption,
    label="tab:quant",
)

res.to_csv("./quantification_regression_full.csv")
print(res.round(3))


print("\nPI2 (3.7 ppm):")
print(res.xs("PI2", level="peak").round(3))
