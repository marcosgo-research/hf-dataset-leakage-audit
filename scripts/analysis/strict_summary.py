"""Strict near-duplicate removal: selection term and causal (memorization) gain.

Reads results/probe_strict/summary.json (run d258fc07) and the parent probe
results (run 5bab1918) and prints the numbers used in the paper's subsection
"How much of the gain is memorization?". Writes a per-dataset CSV.
usage: python ana3.py <strict_summary.json> <parent_dir> <out_csv>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

strict = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
parent_dir = Path(sys.argv[2])
out_csv = Path(sys.argv[3])

rows = [r for r in strict if "error" not in r]
print(f"datasets: {len(rows)} (errors: {len(strict) - len(rows)})")

# 1. consistency with the parent run (same seeds, same code path for lr/knn/fewshot)
diffs = {"lr": [], "knn": [], "fewshot": []}
for r in rows:
    p = parent_dir / f"{r['dataset']}.json"
    if not p.exists():
        continue
    pr = json.loads(p.read_text(encoding="utf-8"))["protocols"]
    for k in diffs:
        if pr.get(k) and r.get(f"{k}_acc_full") is not None:
            diffs[k].append(abs(100 * (r[f"{k}_acc_full"] - pr[k]["acc_full"])))
for k, v in diffs.items():
    v = np.array(v)
    print(f"parent check {k}: n={len(v)} max|diff|={v.max():.2f} pp, n(diff>0.5pp)={(v > 0.5).sum()}")


def g(r, k):
    v = r.get(k)
    return None if v is None else float(v)


def summ(name, v):
    v = np.array([x for x in v if x is not None], float)
    if len(v) == 0:
        print(f"{name}: none")
        return
    print(f"{name}: n={len(v)} median={np.median(v):.2f} mean={v.mean():.2f} "
          f"min={v.min():.2f} max={v.max():.2f} n>1={int((v > 1).sum())} n>5={int((v > 5).sum())} "
          f"n<-1={int((v < -1).sum())}")


# 2. causal gain from copies (acc_full with copies - acc_full after strict removal)
print("\n== causal_pp (accuracy drop on the full test sample when every near-dup is removed) ==")
for proto in ("lr", "knn", "fewshot"):
    summ(f"{proto}_s80_causal_pp", [g(r, f"{proto}_s80_causal_pp") for r in rows])
for proto in ("lr", "knn"):
    summ(f"{proto}_s50_causal_pp", [g(r, f"{proto}_s50_causal_pp") for r in rows])

# 3. selection term: inflation that stays after strict removal (datasets with a clean part)
print("\n== inflation before / after removal (datasets with acc_clean defined) ==")
has_clean = [r for r in rows if r.get("lr_acc_clean") is not None]
leaky = [r for r in has_clean if r["f_es"] + r["f_ns"] >= 0.01]
for label, sub in (("all with clean part", has_clean), ("leak >= 1%", leaky)):
    print(f"-- {label}: n={len(sub)}")
    for proto in ("lr", "knn"):
        for v in ("", "_dedup", "_s80", "_s50"):
            summ(f"   {proto}{v}_inflation_pp", [g(r, f"{proto}{v}_inflation_pp") for r in sub])
    for proto in ("lr", "knn"):
        a = np.array([g(r, f"{proto}_inflation_pp") for r in sub])
        b = np.array([g(r, f"{proto}_s80_inflation_pp") for r in sub])
        c = np.array([g(r, f"{proto}_s80_causal_pp") for r in sub])
        print(f"   {proto}: sum inflation={a.sum():.1f}, sum s80 residual={b.sum():.1f} "
              f"(share kept {b.sum() / a.sum():.2f}), sum causal={c.sum():.1f}")

# 4. accuracy on leaked (es) items with and without their copies
print("\n== acc on exact-same-label leaked items: with copies vs after removal ==")
for proto in ("lr", "knn", "fewshot"):
    pairs = [(g(r, f"{proto}_acc_es"), g(r, f"{proto}_s80_acc_es"), g(r, f"{proto}_acc_clean"))
             for r in rows if r.get(f"{proto}_acc_es") is not None and r.get(f"{proto}_s80_acc_es") is not None]
    a = np.array(pairs, dtype=float)
    ok = ~np.isnan(a[:, 2])
    print(f"{proto}: n={len(a)} median acc_es {np.median(a[:, 0]):.3f} -> s80 {np.median(a[:, 1]):.3f}; "
          f"median acc_clean {np.nanmedian(a[ok, 2]):.3f}; "
          f"n(acc_es_s80 > acc_clean + 0.05)={int((a[ok, 1] > a[ok, 2] + 0.05).sum())}/{ok.sum()}")

# 5. causal vs rule: does the rule predict the causal gain?
print("\n== causal_pp vs rule_pp (through-origin slope, datasets with clean part) ==")
for proto in ("lr", "knn", "fewshot"):
    x = np.array([g(r, f"{proto}_rule_pp") for r in has_clean], float)
    y = np.array([g(r, f"{proto}_s80_causal_pp") for r in has_clean], float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    slope = (x @ y) / (x @ x)
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(x), len(x))
        bs.append((x[i] @ y[i]) / (x[i] @ x[i]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    infl = np.array([g(r, f"{proto}_inflation_pp") for r in has_clean], float)[m]
    s2 = (x @ infl) / (x @ x)
    print(f"{proto}: n={len(x)} causal/rule slope={slope:.2f} [{lo:.2f}, {hi:.2f}]  (inflation/rule slope={s2:.2f})")

# 6. near-total leak datasets (no clean part): causal is the only measure
print("\n== datasets without a clean part (near-total leak) ==")
for r in rows:
    if r.get("lr_acc_clean") is None:
        print(f"{r['dataset']:45s} f_es={r['f_es']:.3f} lr {100*r['lr_acc_full']:.1f}->"
              f"{100*r['lr_s80_acc_full']:.1f} (causal {r['lr_s80_causal_pp']:.1f}) | knn causal "
              f"{r['knn_s80_causal_pp']:.1f} | fewshot causal {r.get('fewshot_s80_causal_pp') or float('nan'):.2f}")

# 7. largest causal gains
print("\n== top 12 by lr_s80_causal_pp ==")
for r in sorted(rows, key=lambda r: -(r.get("lr_s80_causal_pp") or -1e9))[:12]:
    print(f"{r['dataset']:45s} f_es={r['f_es']:.3f} lr_infl={r.get('lr_inflation_pp')} "
          f"lr_causal={r['lr_s80_causal_pp']:.2f} knn_causal={r['knn_s80_causal_pp']:.2f} "
          f"fs_causal={r.get('fewshot_s80_causal_pp')}")

cols = ["dataset", "f_es", "f_ec", "f_ns", "f_nc", "n_train_sample", "n_copies"]
for proto in ("lr", "knn", "fewshot"):
    cols += [f"{proto}_acc_full", f"{proto}_acc_clean", f"{proto}_inflation_pp", f"{proto}_rule_pp",
             f"{proto}_acc_es", f"{proto}_s80_acc_full", f"{proto}_s80_acc_es", f"{proto}_s80_inflation_pp",
             f"{proto}_s80_causal_pp"]
cols += ["lr_dedup_inflation_pp", "lr_s50_inflation_pp", "lr_s50_causal_pp", "knn_s50_causal_pp"]
with out_csv.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for r in rows:
        w.writerow([r.get(c) for c in cols])
print(f"\nwrote {out_csv}")
