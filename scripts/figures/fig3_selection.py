"""Figure 3: accuracy of the copy-free model on items that had an exact same-label training copy (es)
vs on clean items, per dataset, for LR and cosine 1-NN.

Data: results/probe_strict/<dataset>.json (run d258fc07). Copy-free model = protocol *_s80: every
training item with character 5-gram Jaccard >= 0.8 to any sampled test item removed and replaced.
y = protocols.<p>_s80.acc_es, x = protocols.<p>_s80.acc_clean. Item counts come from the test
sample (n_es and the other types stored under protocols.lr; n_clean = n_test_sample - n_es - n_ec
- n_ns - n_nc, as in fig2). 20 Newsgroups is dropped (its clean items are empty texts).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib as mpl  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from _common import OUT, finite  # noqa: E402
from orx_figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style  # noqa: E402

use_style()
mpl.rcParams["savefig.dpi"] = 300

PROBE = Path(__file__).resolve().parents[2] / "results" / "probe_strict"
PROTOCOLS = [("lr", "LR"), ("knn", "Cosine 1-NN")]
NO_CLEAN = {"20ng"}
MIN_N = 20   # hollow if fewer es or clean items than this
BAND = 5.0   # pp


def load():
    rows = []
    for f in sorted(PROBE.glob("*.json")):
        if f.stem == "summary":
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["dataset"] in NO_CLEAN:
            continue
        P = d["protocols"]
        n = {t: int(P["lr"][f"n_{t}"]) for t in ("es", "ec", "ns", "nc")}
        n_clean = d["n_test_sample"] - sum(n.values())
        r = dict(dataset=d["dataset"], hub_id=d["hub_id"], n_es=n["es"], n_clean=n_clean)
        for p, _ in PROTOCOLS:
            s = P.get(f"{p}_s80", {})
            r[f"{p}_es"] = s.get("acc_es")
            r[f"{p}_clean"] = s.get("acc_clean")
        rows.append(r)
    return rows


rows = load()
res, csv_rows = {}, []
for p, name in PROTOCOLS:
    sel = [r for r in rows if r["n_es"] > 0 and r["n_clean"] > 0
           and finite(r[f"{p}_es"]) and finite(r[f"{p}_clean"])]
    x = 100 * np.array([r[f"{p}_clean"] for r in sel])
    y = 100 * np.array([r[f"{p}_es"] for r in sel])
    big = np.array([r["n_es"] >= MIN_N and r["n_clean"] >= MIN_N for r in sel])
    nes = np.array([r["n_es"] for r in sel])
    diff = y - x

    def counts(m):
        return (int((diff[m] > BAND).sum()), int((np.abs(diff[m]) <= BAND).sum()), int((diff[m] < -BAND).sum()))

    c_all, c_big = counts(np.ones_like(big)), counts(big)
    res[p] = dict(x=x, y=y, big=big, nes=nes, c_all=c_all, c_big=c_big, n=len(sel), n_big=int(big.sum()))
    print(f"{name}: n={len(sel)} median es={np.median(y):.1f} clean={np.median(x):.1f} "
          f"above/within/below={c_all}; >= {MIN_N} each: n={big.sum()} median es={np.median(y[big]):.1f} "
          f"clean={np.median(x[big]):.1f} counts={c_big}")
    for r, xi, yi, bi in zip(sel, x, y, big):
        csv_rows.append([p, r["dataset"], r["hub_id"], r["n_es"], r["n_clean"], f"{xi:.3f}", f"{yi:.3f}",
                         f"{yi - xi:.3f}", int(bi)])

with open(OUT / "fig3_selection.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["protocol", "dataset", "hub_id", "n_es", "n_clean", "acc_clean_copyfree_pct",
                "acc_es_copyfree_pct", "es_minus_clean_pp", f"n_es_and_n_clean_ge_{MIN_N}"])
    w.writerows(csv_rows)

fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.5, sharex=True, sharey=True)
line = np.array([0, 100])


def size(n):
    return 6 + 4 * np.log10(np.maximum(n, 1)) ** 1.3


for ax, (p, name) in zip(axes, PROTOCOLS):
    d = res[p]
    ax.fill_between(line, line - BAND, line + BAND, color="#F2F2F2", lw=0, zorder=0)
    ax.plot(line, line, color=BASELINE, lw=0.8, zorder=1)
    for off in (BAND, -BAND):
        ax.plot(line, line + off, color=BASELINE, lw=0.5, ls="--", zorder=1)
    b = d["big"]
    ax.scatter(d["x"][b], d["y"][b], s=size(d["nes"][b]), color=PALETTE["blue"], alpha=0.7,
               edgecolor="white", linewidth=0.3, zorder=3, clip_on=False)
    ax.scatter(d["x"][~b], d["y"][~b], s=size(d["nes"][~b]), facecolor="none", edgecolor=PALETTE["blue"],
               linewidth=0.7, zorder=3, clip_on=False)
    a, w_, bl = d["c_all"]
    A, W, BL = d["c_big"]
    ax.text(0.97, 0.03, f"{name}\ndatasets: all (≥ {MIN_N} each)\n> 5 pp above: {a} ({A})\nwithin ±5 pp: {w_} ({W})\n> 5 pp below: {bl} ({BL})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_yticks(range(0, 101, 20))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#E6E6E6", lw=0.4)
    ax.set_xlabel("Copy-free model: accuracy on clean items (%)")
axes[0].set_ylabel("Copy-free model: accuracy on\nitems with a training copy (%)")
panel_labels(axes)

handles = [
    Line2D([], [], color=BASELINE, lw=0.8, label="y = x"),
    Line2D([], [], color=BASELINE, lw=0.5, ls="--", label="y = x ± 5 pp"),
    Line2D([], [], marker="o", ls="", color=PALETTE["blue"], alpha=0.7, ms=4, label=f"≥ {MIN_N} items in each group"),
    Line2D([], [], marker="o", ls="", mfc="none", mec=PALETTE["blue"], ms=4, label=f"< {MIN_N} in either group"),
]
fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=6.5)
save(fig, str(OUT / "fig3_selection"), formats=("pdf", "png"))
