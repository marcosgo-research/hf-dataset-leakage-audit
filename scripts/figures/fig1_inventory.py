"""Figure 1: empirical CCDF of per-dataset leak rates over the 306 audited datasets."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib as mpl  # noqa: E402
from _common import OUT, load_audit  # noqa: E402
from orx_figstyle import COLUMN, PALETTE, figure, save, use_style  # noqa: E402

use_style()
mpl.rcParams["savefig.dpi"] = 300

rows = load_audit()
n = len(rows)
mteb = [r for r in rows if r["hub_id"].lower().startswith("mteb/")]
total = np.array([r["any_leak_frac"] for r in rows])
es = np.array([r["f_exact_same"] for r in rows])
ec = np.array([r["f_exact_conflict"] for r in rows])
near = np.array([r["f_near_same"] + r["f_near_conflict"] for r in rows])
total_m = np.array([r["any_leak_frac"] for r in mteb])

counts = {
    "n": n,
    "n_mteb": len(mteb),
    "leak_any": int((total > 0).sum()),
    "leak_ge_5pct": int((total >= 0.05).sum()),
    "leak_ge_10pct": int((total >= 0.10).sum()),
    "leak_ge_50pct": int((total >= 0.50).sum()),
    "mteb_leak_any": int((total_m > 0).sum()),
    "mteb_ge_5pct": int((total_m >= 0.05).sum()),
    "mteb_ge_10pct": int((total_m >= 0.10).sum()),
    "mteb_ge_50pct": int((total_m >= 0.50).sum()),
    "es_any": int((es > 0).sum()),
    "ec_any": int((ec > 0).sum()),
    "near_any": int((near > 0).sum()),
    "leak_below_0.1pct_but_positive": int(((total > 0) & (total < 0.001)).sum()),
}
for k, v in counts.items():
    print(f"{k}: {v}")
with open(OUT / "fig1_counts.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "value"])
    w.writerows(counts.items())

grid = np.logspace(-3, 0, 301)  # 0.1% .. 100%


def ccdf(v):
    return np.array([(v >= x).mean() * 100 for x in grid])


series = {
    "Total, all 306": (total, PALETTE["blue"], "-"),
    "Total, MTEB 90": (total_m, PALETTE["blue"], "--"),
    "Exact, same label": (es, PALETTE["orange"], "-"),
    "Near-duplicate": (near, PALETTE["green"], "-"),
    "Exact, conflicting label": (ec, PALETTE["red"], "-"),
}
curves = {k: ccdf(v[0]) for k, v in series.items()}

with open(OUT / "fig1_inventory.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["threshold_frac"] + [f"pct_datasets_{k}" for k in curves])
    for i, x in enumerate(grid):
        w.writerow([f"{x:.6g}"] + [f"{curves[k][i]:.4f}" for k in curves])

fig, ax = figure(width=COLUMN, ratio=0.8)
for k, (v, c, ls) in series.items():
    ax.step(grid * 100, curves[k], where="post", color=c, ls=ls, lw=1.2, label=k)
ax.set_xscale("log")
ax.set_xlim(0.1, 100)
ax.set_ylim(0, 80)
ax.set_xticks([0.1, 1, 10, 100])
ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
ax.set_xlabel("Leak rate x (share of test examples)")
ax.set_ylabel("Datasets with leak rate ≥ x (%)")

# count annotations on the all-datasets total line
for thr, key in ((5, "leak_ge_5pct"), (10, "leak_ge_10pct"), (50, "leak_ge_50pct")):
    y = counts[key] / n * 100
    ax.plot([thr], [y], "o", ms=3, color=PALETTE["blue"], zorder=4)
    ax.annotate(f"{counts[key]}", (thr, y), xytext=(2, 3), textcoords="offset points", fontsize=6.5)
ax.annotate(f"{counts['leak_any']} of {n} leak at all", (0.1, 78),
            xytext=(3, -2), textcoords="offset points", fontsize=6.5, va="top")
ax.legend(loc="upper right", fontsize=6, handlelength=2.2)
save(fig, str(OUT / "fig1_inventory"), formats=("pdf", "png"))
