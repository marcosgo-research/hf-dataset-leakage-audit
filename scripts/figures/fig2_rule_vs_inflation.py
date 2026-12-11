"""Figure 2: the copy rule vs measured distortion Delta, for three probe protocols.

Data: results/probe_strict/<dataset>.json (run d258fc07). That run re-scored the with-copies
classifiers (within 0.3 pp of the earlier probe run) and stores the per-type item counts, so the
clean-part size and every number of the revision come from one run.
Fit selection: datasets whose test sample has at least 100 clean items (n_clean >= 100), the same
rows in every panel; the bootstrap orders datasets by name, as scripts/analysis/revision_numbers.py.
20 Newsgroups is dropped: its 2 "clean" sampled items are the split's empty texts, so it has no
clean part. Datasets with a clean part but n_clean < 100 are drawn hollow and left out of the fit.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib as mpl  # noqa: E402
from _common import OUT, finite  # noqa: E402
from orx_figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style  # noqa: E402

use_style()
mpl.rcParams["savefig.dpi"] = 300

PROBE = Path(__file__).resolve().parents[2] / "results" / "probe_strict"
# LR is fitted on a training sample of up to 5,000 items that always holds every copy of the sampled
# leaked test items, not on the full split, so the panel says so (the sample exceeds 5,000 only when
# the copies alone do: turkreviews__balanced and LETZ-WoT among the plotted datasets).
PROTOCOLS = [("knn", "Cosine 1-NN"), ("lr", "LR (≤5,000-item sample\nwith all copies)"),
             ("fewshot", "MTEB few-shot LR")]
MIN_CLEAN = 100  # fit selection: at least this many clean items in the test sample
NO_CLEAN = {"20ng"}  # clean part = empty test texts (audit n_empty_test = 39 = non-leaked items)
B, SEED = 2000, 0


def load():
    rows = []
    for f in sorted(PROBE.glob("*.json")):
        if f.stem == "summary":
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        P = d["protocols"]
        n_clean = d["n_test_sample"] - sum(int(P["lr"][f"n_{t}"]) for t in ("es", "ec", "ns", "nc"))
        r = dict(dataset=d["dataset"], hub_id=d["hub_id"], n_clean=n_clean)
        for p, _ in PROTOCOLS:
            r[f"{p}_rule_pp"] = P[p].get("rule_pp")
            r[f"{p}_inflation_pp"] = P[p]["inflation_pp"]
        rows.append(r)
    return sorted(rows, key=lambda r: r["dataset"])


rows = [r for r in load() if r["dataset"] not in NO_CLEAN]


def slope(x, y):
    return float((x * y).sum() / (x * x).sum())


fits, csv_rows = {}, []
for p, _ in PROTOCOLS:
    sel = [r for r in rows if finite(r.get(f"{p}_inflation_pp")) and finite(r.get(f"{p}_rule_pp"))]
    x = np.array([r[f"{p}_rule_pp"] for r in sel])
    y = np.array([r[f"{p}_inflation_pp"] for r in sel])
    out = np.array([r["n_clean"] < MIN_CLEAN for r in sel])
    xf, yf = x[~out], y[~out]
    m = slope(xf, yf)
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(B):
        i = rng.integers(0, len(xf), len(xf))
        if (xf[i] ** 2).sum() > 0:
            boots.append(slope(xf[i], yf[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    fits[p] = dict(m=m, lo=lo, hi=hi, n_fit=int((~out).sum()), n=len(sel), x=x, y=y, out=out)
    print(f"{p}: m={m:.3f} [{lo:.3f}, {hi:.3f}] n_fit={(~out).sum()} n_points={len(sel)}")
    for r, xi, yi, oi in zip(sel, x, y, out):
        csv_rows.append([p, r["dataset"], r["hub_id"], f"{xi:.4f}", f"{yi:.4f}", r["n_clean"], int(not oi)])
        if oi:
            print(f"   not in fit {r['dataset']}: n_clean={r['n_clean']} rule={xi:.1f} delta={yi:.1f}")

with open(OUT / "fig2_rule_vs_inflation.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["protocol", "dataset", "hub_id", "rule_pp", "delta_pp", "n_clean", f"in_fit_n_clean_ge_{MIN_CLEAN}"])
    w.writerows(csv_rows)
with open(OUT / "fig2_slopes.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["protocol", "m", "ci_lo", "ci_hi", "n_fit", "n_points", "selection", "bootstrap", "seed", "source"])
    for p, _ in PROTOCOLS:
        d = fits[p]
        w.writerow([p, f"{d['m']:.4f}", f"{d['lo']:.4f}", f"{d['hi']:.4f}", d["n_fit"], d["n"],
                    f"n_clean>={MIN_CLEAN}; 20ng dropped (no clean part)", B, SEED, "results/probe_strict (run d258fc07)"])

LIM = 30.0  # linear axes clipped to +/- LIM pp; points beyond are pinned to the border
fig, axes = figure_grid(1, 3, width=WIDE, ratio=0.38, sharex=True, sharey=True)
line = np.array([-LIM, LIM])


def pin(v):
    return np.clip(v, -LIM * 0.985, LIM * 0.985)


def clip_marker(xi, yi):
    if abs(yi) > LIM:
        return "^" if yi > 0 else "v"
    if abs(xi) > LIM:
        return ">" if xi > 0 else "<"
    return "o"


for ax, (p, name) in zip(axes, PROTOCOLS):
    d = fits[p]
    ax.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.axvline(0, color="#BBBBBB", lw=0.5, zorder=0)
    ax.plot(line, line, color=BASELINE, lw=0.8, ls=":", zorder=1)
    ax.plot(line, d["m"] * line, color=PALETTE["red"], lw=1.2, zorder=2)
    for xi, yi, oi in zip(d["x"], d["y"], d["out"]):
        mk = clip_marker(xi, yi)
        kw = dict(s=16 if (oi or mk != "o") else 10, marker=mk, zorder=3, clip_on=False)
        if oi:
            ax.scatter(pin(xi), pin(yi), facecolor="none", edgecolor=PALETTE["blue"], linewidth=0.8, **kw)
        else:
            ax.scatter(pin(xi), pin(yi), color=PALETTE["blue"], alpha=0.75, edgecolor="white",
                       linewidth=0.3, **kw)
    # several points can pin to the same border spot; count them
    spots = {}
    for xi, yi in zip(d["x"], d["y"]):
        if abs(xi) > LIM or abs(yi) > LIM:
            key = (round(float(pin(xi)), 1), round(float(pin(yi)), 1))
            spots[key] = spots.get(key, 0) + 1
    for (sx, sy), c in spots.items():
        if c > 1:
            ax.annotate(f"×{c}", (sx, sy), xytext=(-5, -1), textcoords="offset points",
                        ha="right", va="top", fontsize=6)
    ax.set_xlim(-LIM, LIM)
    ax.set_ylim(-LIM, LIM)
    ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
    ax.set_yticks([-30, -20, -10, 0, 10, 20, 30])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, axis="both", color="#E6E6E6", lw=0.4)
    ax.text(0.04, 0.96, f"{name}\nm = {d['m']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.5)
    ax.set_xlabel("Rule (pp)")
axes[0].set_ylabel("Δ = accuracy on all items\n− accuracy on clean items (pp)")
panel_labels(axes)

from matplotlib.lines import Line2D  # noqa: E402

handles = [
    Line2D([], [], color=BASELINE, lw=0.8, ls=":", label="y = x"),
    Line2D([], [], color=PALETTE["red"], lw=1.2, label=f"Fit y = m·x (≥ {MIN_CLEAN} clean items)"),
    Line2D([], [], marker="o", ls="", color=PALETTE["blue"], ms=3.5, label="Dataset in fit"),
    Line2D([], [], marker="o", ls="", mfc="none", mec=PALETTE["blue"], ms=4, label=f"Not in fit (< {MIN_CLEAN} clean items)"),
    Line2D([], [], marker="^", ls="", mfc="none", mec="#555555", ms=4, label="Off scale, pinned to edge"),
]
fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=6.5)
save(fig, str(OUT / "fig2_rule_vs_inflation"), formats=("pdf", "png"))
