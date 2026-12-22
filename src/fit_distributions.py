import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

path, column = "data/sample_cycle_times.csv", "excavation_cycle_s"
if len(sys.argv) >= 3:
    path, column = sys.argv[1], sys.argv[2]
elif not os.path.exists(path):
    # Make fake practice data
    os.makedirs("data", exist_ok=True)
    rng = np.random.default_rng(42)
    fake = rng.lognormal(np.log(135), 0.22, 250)
    pd.DataFrame({column: fake.round(2)}).to_csv(path, index=False)

data = pd.read_csv(path)[column].dropna().to_numpy()

candidates = {
    "Normal": (stats.norm, {}),
    "Lognormal": (stats.lognorm, {"floc": 0}),
    "Gamma": (stats.gamma, {"floc": 0}),
    "Weibull": (stats.weibull_min, {"floc": 0}),
    "Exponential": (stats.expon, {"floc": 0}),
    "Triangular": (stats.triang, {}),
}

rows = []
for name, (dist, fixed) in candidates.items():
    p = dist.fit(data, **fixed)
    aic = 2 * (len(p) - len(fixed)) - 2 * dist.logpdf(data, *p).sum()
    ks = stats.kstest(data, lambda x: dist.cdf(x, *p)).statistic
    if name == "Normal":
        values = (p[0], p[1])
    elif name == "Lognormal":
        values = (np.log(p[2]), p[0])
    elif name in ("Gamma", "Weibull"):
        values = (p[0], p[2])
    elif name == "Exponential":
        values = (p[1],)
    else:
        values = (p[1], p[1] + p[0] * p[2], p[1] + p[2])
    text = ", ".join(f"{v:.3f}" for v in values)
    rows.append((name, round(aic, 1), round(ks, 4), f"Random.{name}({text})"))

table = pd.DataFrame(rows, columns=["Name", "AIC", "KS", "Simio"])
print(table.sort_values("AIC").to_string(index=False))
