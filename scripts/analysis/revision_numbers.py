"""Numbers for the paper revision, all from the strict probe run (d258fc07).

Reads results/probe_strict/<dataset>.json (108 leaking datasets) and data/hub_audit/<dataset>.json,
prints every number with its definition, n and selection, and writes results/revision/numbers.json.

Definitions (pp = percentage points):
  Delta (infl)     = 100 * (acc_full - acc_clean) on the test sample (<= 2,000 items), per protocol.
  rule             = 100 * [f_es (1 - a_clean) - f_ec a_clean], a_clean of the same protocol.
  rule_near        = 100 * [f_ns (1 - a_clean) - f_nc a_clean].
  gain80 / gain50  = memorization gain = 100 * (acc_full with copies - acc_full after removing every
                     train item with char-5-gram Jaccard >= 0.8 / 0.5 to any sampled test item and
                     refilling to the same size) = <p>_s80.causal_pp / <p>_s50.causal_pp.
                     Few-shot has no s50 variant.
  resid80 / resid50 = Delta measured after that removal (<p>_s80.inflation_pp), regressed on the
                     original rule.
  n_clean          = n_test_sample - n_es - n_ec - n_ns - n_nc (checked against the f_* shares).
  copy share       = n_copies / n_train_sample (share of the with-copies LR / 1-NN training sample).
Fits are no-intercept least squares y = m x; CIs are 95% percentile intervals over 2,000 bootstrap
resamples of datasets, seed 0 (fresh generator per fit, so every fit on the same selection uses the
same resamples; this makes the gain/Delta slope comparison a paired bootstrap).

Selections:
  clean100  every dataset with a clean part except 20 Newsgroups, whose 2 clean sampled items are
            empty texts (audit n_empty_test = 39 = its non-leaked items), n = 100.
  main      n_clean >= 100 in the test sample (the revision's main selection).
  old97     |LR rule| < 20 among datasets with Delta defined (the earlier Figure 2 selection).

usage: uv run --locked python scripts/analysis/revision_numbers.py
"""
import json
import os
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "results" / "probe_strict"
AUDIT = ROOT / "data" / "hub_audit"
OUT = ROOT / "results" / "revision" / "numbers.json"
# optional extra copy of the output, e.g. to a shared artifacts folder: set LEAKAGE_ARTIFACTS
ARTIFACT_COPY = (Path(os.environ["LEAKAGE_ARTIFACTS"]) / "revision_numbers.json"
                 if os.environ.get("LEAKAGE_ARTIFACTS") else None)
B, SEED = 2000, 0
PROTOS = ("knn", "lr", "fewshot")
TYPES = ("es", "ec", "ns", "nc")
NG = "20ng"
LETZ_SYN, SYMPTOM, MALAYALAM = "letz__letz-syn-v1.0", "symptom-disease-dataset", "offenseval_dravidian__malayalam"

sys.stdout.reconfigure(encoding="utf-8")
RES = {"run": "d258fc07", "bootstrap": B, "seed": SEED, "ci": "95% percentile"}


def fin(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def r4(v):
    return None if v is None else round(float(v), 4)


# ---------------------------------------------------------------- load
rows = []
for f in sorted(PROBE.glob("*.json")):
    if f.stem == "summary":
        continue
    d = json.loads(f.read_text(encoding="utf-8"))
    P = d["protocols"]
    N = d["n_test_sample"]
    cnt = {t: int(P["lr"][f"n_{t}"]) for t in TYPES}
    for p in ("knn", "fewshot", "lr_s80", "knn_s80", "fewshot_s80", "lr_s50", "knn_s50"):
        assert all(int(P[p][f"n_{t}"]) == cnt[t] for t in TYPES), (d["dataset"], p)
    n_clean = N - sum(cnt.values())
    assert abs(n_clean - N * (1 - d["f_es"] - d["f_ec"] - d["f_ns"] - d["f_nc"])) < 1e-6, d["dataset"]
    aud = json.loads((AUDIT / f"{d['dataset']}.json").read_text(encoding="utf-8"))
    r = dict(name=d["dataset"], hub=d["hub_id"], n_train=d["n_train"], n_test=d["n_test"], N=N,
             n_train_sample=d["n_train_sample"], n_copies=d["n_copies"], n_labels=d["n_labels"],
             f_es=d["f_es"], f_ec=d["f_ec"], f_ns=d["f_ns"], f_nc=d["f_nc"], n_clean=n_clean,
             n_es=cnt["es"], n_ec=cnt["ec"], n_ns=cnt["ns"], n_nc=cnt["nc"],
             leak_pp=100 * (d["f_es"] + d["f_ec"] + d["f_ns"] + d["f_nc"]),
             copy_share=d["n_copies"] / d["n_train_sample"],
             n_empty_test=aud.get("n_empty_test"), audit_any_leak=aud.get("any_leak_frac"),
             mteb=d["hub_id"].lower().startswith("mteb/"),
             s80_n=P["lr_s80"]["n_train"], s50_n=P["lr_s50"]["n_train"],
             s80_n_knn=P["knn_s80"]["n_train"], s50_n_knn=P["knn_s50"]["n_train"],
             p_copy=P["fewshot"]["p_copy_in_train"], p_copy_s80=P["fewshot_s80"]["p_copy_in_train"])
    for p in PROTOS:
        a = P[p]["acc_clean"]
        r[f"{p}_infl"] = P[p]["inflation_pp"]
        r[f"{p}_rule"] = P[p].get("rule_pp")
        r[f"{p}_acl"] = a
        r[f"{p}_aes"] = P[p]["acc_es"]
        r[f"{p}_full"] = P[p]["acc_full"]
        r[f"{p}_nrule"] = None if a is None else 100 * (d["f_ns"] * (1 - a) - d["f_nc"] * a)
        r[f"{p}_gain80"] = P[f"{p}_s80"]["causal_pp"]
        r[f"{p}_resid80"] = P[f"{p}_s80"]["inflation_pp"]
        r[f"{p}_aes80"] = P[f"{p}_s80"]["acc_es"]
        r[f"{p}_acl80"] = P[f"{p}_s80"]["acc_clean"]
        s50 = P.get(f"{p}_s50")
        r[f"{p}_gain50"] = s50["causal_pp"] if s50 else None
        r[f"{p}_resid50"] = s50["inflation_pp"] if s50 else None
    rows.append(r)
rows.sort(key=lambda r: r["name"])  # bootstrap indexes rows by position; fig2 uses the same order
by = {r["name"]: r for r in rows}
print(f"datasets loaded: {len(rows)}")

# 20 Newsgroups: its clean part is the empty test texts
ng = by[NG]
ng_check = dict(n_test=ng["n_test"], audit_n_empty_test=ng["n_empty_test"],
                audit_leaked=round(ng["audit_any_leak"] * ng["n_test"]),
                non_leaked=ng["n_test"] - round(ng["audit_any_leak"] * ng["n_test"]),
                n_clean_in_sample=ng["n_clean"])
print("20ng check:", ng_check)
assert ng_check["non_leaked"] == ng_check["audit_n_empty_test"]
RES["check_20ng"] = ng_check

has_delta = [r for r in rows if fin(r["lr_infl"])]
clean100 = [r for r in has_delta if r["name"] != NG]
main = [r for r in clean100 if r["n_clean"] >= 100]
old97 = [r for r in has_delta if abs(r["lr_rule"]) < 20]
for r in rows:
    r["in_main"] = r in main
SEL = {"main": main, "old97": old97, "clean100": clean100}
print(f"with Delta defined: {len(has_delta)}; clean100 (no 20ng): {len(clean100)}; main n_clean>=100: "
      f"{len(main)}; old97: {len(old97)}")
print("  clean100 minus main:", [(r["name"], r["n_clean"]) for r in clean100 if r not in main])
print("  old97 vs main: in old97 only", [r["name"] for r in old97 if r not in main],
      "| in main only", [r["name"] for r in main if r not in old97])
RES["selections"] = {k: sorted(r["name"] for r in v) for k, v in SEL.items()}
RES["selection_sizes"] = {k: len(v) for k, v in SEL.items()}
for p in PROTOS:  # every selected dataset has Delta, rule and gain for each protocol
    for r in clean100:
        assert all(fin(r[f"{p}_{k}"]) for k in ("infl", "rule", "nrule", "gain80", "resid80")), (r["name"], p)


# ---------------------------------------------------------------- fitting helpers
def boot_idx(n):
    rng = np.random.default_rng(SEED)
    return [rng.integers(0, n, n) for _ in range(B)]


def slope(x, y):
    return float((x @ y) / (x @ x))


def fit1(S, xk, yk):
    """No-intercept slope of y on x with bootstrap CI; also returns the bootstrap draws."""
    x = np.array([r[xk] for r in S], float)
    y = np.array([r[yk] for r in S], float)
    bs = np.full(B, np.nan)
    for b, i in enumerate(boot_idx(len(x))):
        if x[i] @ x[i] > 0:
            bs[b] = slope(x[i], y[i])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(m=slope(x, y), lo=float(lo), hi=float(hi), n=len(x)), bs


def fit2(S, xks, yk):
    X = np.array([[r[k] for k in xks] for r in S], float)
    y = np.array([r[yk] for r in S], float)
    b0 = np.linalg.lstsq(X, y, rcond=None)[0]
    bs = np.full((B, X.shape[1]), np.nan)
    for b, i in enumerate(boot_idx(len(y))):
        if np.linalg.matrix_rank(X[i]) == X.shape[1]:
            bs[b] = np.linalg.lstsq(X[i], y[i], rcond=None)[0]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    return [dict(m=float(b0[k]), lo=float(lo[k]), hi=float(hi[k]), n=len(y)) for k in range(X.shape[1])], bs


def fmt(d):
    return f"{d['m']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}] (n={d['n']})"


def rnd(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


# ---------------------------------------------------------------- 1. selection
print("\n=== 1. m (Delta = m * rule, no intercept) by selection ===")
R1 = {}
for p in PROTOS:
    R1[p] = {}
    for lab, S in (("main_nclean100", main), ("old97", old97), ("clean100_no20ng", clean100)):
        R1[p][lab] = rnd(fit1(S, f"{p}_rule", f"{p}_infl")[0])
    x = np.array([r[f"{p}_rule"] for r in main])
    lev = x ** 2 / (x ** 2).sum()
    order = np.argsort(-lev)
    top = main[order[0]]["name"]
    R1[p]["top_leverage"] = [dict(name=main[k]["name"], share=round(float(lev[k]), 4),
                                  rule=round(float(x[k]), 3), delta=round(main[k][f"{p}_infl"], 3))
                             for k in order[:3]]
    R1[p]["main_minus_top_leverage"] = dict(dropped=top, **rnd(fit1([r for r in main if r["name"] != top],
                                                                    f"{p}_rule", f"{p}_infl")[0]))
    for nm in (SYMPTOM, LETZ_SYN):
        R1[p][f"main_minus_{nm}"] = rnd(fit1([r for r in main if r["name"] != nm], f"{p}_rule", f"{p}_infl")[0])
    print(f"{p:8s} main {fmt(R1[p]['main_nclean100'])} | old97 {fmt(R1[p]['old97'])} | clean100 "
          f"{fmt(R1[p]['clean100_no20ng'])}")
    print(f"{'':8s} top leverage: " + "; ".join(f"{t['name']} {100 * t['share']:.1f}% (rule {t['rule']:.1f}, "
                                                 f"Delta {t['delta']:.1f})" for t in R1[p]["top_leverage"]))
    print(f"{'':8s} main minus {top}: {fmt(R1[p]['main_minus_top_leverage'])} | minus symptom-disease: "
          f"{fmt(R1[p]['main_minus_' + SYMPTOM])} | minus LETZ-SYN: {fmt(R1[p]['main_minus_' + LETZ_SYN])}")
    second = R1[p]["top_leverage"][1]["name"]
    R1[p]["main_minus_top2_leverage"] = dict(dropped=[top, second], **rnd(fit1(
        [r for r in main if r["name"] not in (top, second)], f"{p}_rule", f"{p}_infl")[0]))
    # the same leverage check on the old 97 (where the reviewer's figures come from)
    x7 = np.array([r[f"{p}_rule"] for r in old97])
    lev7 = x7 ** 2 / (x7 ** 2).sum()
    k7 = int(np.argmax(lev7))
    R1[p]["old97_top_leverage"] = dict(name=old97[k7]["name"], share=round(float(lev7[k7]), 4))
    R1[p]["old97_minus_top_leverage"] = rnd(fit1([r for r in old97 if r["name"] != old97[k7]["name"]],
                                                 f"{p}_rule", f"{p}_infl")[0])
    R1[p][f"old97_minus_{LETZ_SYN}"] = rnd(fit1([r for r in old97 if r["name"] != LETZ_SYN], f"{p}_rule", f"{p}_infl")[0])
    print(f"{'':8s} main minus {top} and {second}: {fmt(R1[p]['main_minus_top2_leverage'])}")
    print(f"{'':8s} old97: top leverage {old97[k7]['name']} {100 * lev7[k7]:.1f}%, without it "
          f"{fmt(R1[p]['old97_minus_top_leverage'])} | old97 minus LETZ-SYN {fmt(R1[p]['old97_minus_' + LETZ_SYN])}")
# Monte Carlo spread of the CI endpoints: the bootstrap indexes datasets by position, so the
# interval moves slightly with the order of the rows. Range over 50 random orders of the main selection.
mc = {}
for p in PROTOS:
    los, his = [], []
    perm_rng = np.random.default_rng(123)
    for _ in range(50):
        S = [main[k] for k in perm_rng.permutation(len(main))]
        d = fit1(S, f"{p}_rule", f"{p}_infl")[0]
        los.append(d["lo"])
        his.append(d["hi"])
    mc[p] = dict(lo_min=round(min(los), 4), lo_max=round(max(los), 4), hi_min=round(min(his), 4), hi_max=round(max(his), 4))
    print(f"CI endpoint range over 50 row orders, main, {p}: lo {min(los):.3f}..{max(los):.3f}, hi {min(his):.3f}..{max(his):.3f}")
R1["ci_order_sensitivity_main"] = mc
RES["1_selection"] = R1

# ---------------------------------------------------------------- 2. near-duplicate term
print("\n=== 2. two-term fit y = m*rule + m_near*rule_near (no intercept) ===")
R2 = {}
for lab, S in (("main", main), ("old97", old97)):
    R2[lab] = {}
    for p in PROTOS:
        R2[lab][p] = {}
        for tgt, yk in (("delta", f"{p}_infl"), ("gain80", f"{p}_gain80")):
            (m, mn), _ = fit2(S, [f"{p}_rule", f"{p}_nrule"], yk)
            R2[lab][p][tgt] = dict(m=rnd(m), m_near=rnd(mn))
            print(f"{lab:6s} {p:8s} {tgt:7s} m = {fmt(m)}  m_near = {fmt(mn)}")
# what drives m_near: share of sum(rule_near^2), and leave-one-out change of m_near (main, Delta)
print("datasets driving m_near (main selection, Delta):")
drivers = {}
for p in PROTOS:
    X = np.array([[r[f"{p}_rule"], r[f"{p}_nrule"]] for r in main])
    y = np.array([r[f"{p}_infl"] for r in main])
    g = np.array([r[f"{p}_gain80"] for r in main])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    bg = np.linalg.lstsq(X, g, rcond=None)[0]
    share = X[:, 1] ** 2 / (X[:, 1] ** 2).sum()
    loo = np.array([np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0][1] for i in range(len(y))])
    looG = np.array([np.linalg.lstsq(np.delete(X, i, 0), np.delete(g, i), rcond=None)[0][1] for i in range(len(y))])
    order = np.argsort(-share)[:5]
    drivers[p] = [dict(name=main[k]["name"], rule_near=round(float(X[k, 1]), 3), share_sumsq=round(float(share[k]), 4),
                       f_ns=main[k]["f_ns"], f_nc=main[k]["f_nc"], delta=round(float(y[k]), 3),
                       gain80=round(float(g[k]), 3), m_near_without=round(float(loo[k]), 4),
                       m_near_gain_without=round(float(looG[k]), 4)) for k in order]
    top3 = [main[k]["name"] for k in order[:3]]
    S3 = [r for r in main if r["name"] not in top3]
    (m3, mn3), _ = fit2(S3, [f"{p}_rule", f"{p}_nrule"], f"{p}_infl")
    (m3g, mn3g), _ = fit2(S3, [f"{p}_rule", f"{p}_nrule"], f"{p}_gain80")
    R2.setdefault("drivers", {})[p] = dict(top=drivers[p], m_near_full=round(float(b[1]), 4),
                                           without_top3=top3, delta_without_top3=dict(m=rnd(m3), m_near=rnd(mn3)),
                                           gain80_without_top3=dict(m=rnd(m3g), m_near=rnd(mn3g)))
    print(f"  {p}: m_near (Delta) = {b[1]:.2f}, (gain80) = {bg[1]:.2f}")
    for t in drivers[p]:
        print(f"     {t['name']:45s} rule_near {t['rule_near']:+7.2f} share {100 * t['share_sumsq']:5.1f}%  "
              f"f_ns {100 * t['f_ns']:.1f} f_nc {100 * t['f_nc']:.1f} Delta {t['delta']:+.2f} gain80 {t['gain80']:+.2f} "
              f"| m_near without it: Delta {t['m_near_without']:.2f}, gain80 {t['m_near_gain_without']:.2f}")
    print(f"     without top 3 ({', '.join(top3)}): Delta m_near {fmt(mn3)}, m {fmt(m3)}; gain80 m_near {fmt(mn3g)}")
    named = {}
    for nm in ("qr-an__qran_full", "trglue__cola", "this-is-not-a-dataset"):
        k = [r["name"] for r in main].index(nm)
        named[nm] = dict(share_sumsq=round(float(share[k]), 4), rule_near=round(float(X[k, 1]), 3),
                         m_near_without=round(float(loo[k]), 4))
    R2["drivers"][p]["named"] = named
    print("     named:", named)
RES["2_near_term"] = R2

# ---------------------------------------------------------------- 3. decomposition
print("\n=== 3. decomposition: slopes on the original rule ===")
R3 = {}
main_no_sd = [r for r in main if r["name"] != SYMPTOM]
for lab, S in (("main", main), ("old97", old97), ("main_minus_symptom_disease", main_no_sd)):
    R3[lab] = {}
    for p in PROTOS:
        D, bD = fit1(S, f"{p}_rule", f"{p}_infl")
        out = dict(delta=rnd(D))
        for s in ("80", "50"):
            if not all(fin(r[f"{p}_gain{s}"]) for r in S):
                out[f"gain{s}"] = out[f"resid{s}"] = None
                continue
            G, bG = fit1(S, f"{p}_rule", f"{p}_gain{s}")
            Rr, _ = fit1(S, f"{p}_rule", f"{p}_resid{s}")
            ratio = bG / bD
            diff = bD - bG
            out[f"gain{s}"] = rnd(G)
            out[f"resid{s}"] = rnd(Rr)
            out[f"ratio_gain_over_delta_s{s}"] = dict(
                point=round(G["m"] / D["m"], 4), lo=round(float(np.nanpercentile(ratio, 2.5)), 4),
                hi=round(float(np.nanpercentile(ratio, 97.5)), 4), p_lt_half=round(float(np.nanmean(ratio < 0.5)), 4))
            out[f"diff_delta_minus_gain_s{s}"] = dict(
                point=round(D["m"] - G["m"], 4), lo=round(float(np.nanpercentile(diff, 2.5)), 4),
                hi=round(float(np.nanpercentile(diff, 97.5)), 4), p_le_0=round(float(np.nanmean(diff <= 0)), 4))
        R3[lab][p] = out
        print(f"{lab:6s} {p:8s} Delta {fmt(D)}")
        for s in ("80", "50"):
            if out.get(f"gain{s}") is None:
                print(f"{'':15s} s{s}: not run for this protocol")
                continue
            ra, df = out[f"ratio_gain_over_delta_s{s}"], out[f"diff_delta_minus_gain_s{s}"]
            print(f"{'':15s} s{s}: gain {fmt(out[f'gain{s}'])} | resid Delta {fmt(out[f'resid{s}'])} | ratio gain/Delta "
                  f"{ra['point']:.2f} [{ra['lo']:.2f}, {ra['hi']:.2f}] P(<0.5)={ra['p_lt_half']:.3f} | Delta-gain "
                  f"{df['point']:.2f} [{df['lo']:.2f}, {df['hi']:.2f}] P(<=0)={df['p_le_0']:.3f}")
RES["3_decomposition"] = R3
for p in PROTOS:
    for s in ("80", "50"):
        v = [r[f"{p}_gain{s}"] for r in main if fin(r[f"{p}_gain{s}"])]
        if v:
            RES["3_decomposition"].setdefault("median_gain_main", {})[f"{p}_s{s}"] = round(float(np.median(v)), 4)
print("median gain on main:", RES["3_decomposition"]["median_gain_main"])

# ---------------------------------------------------------------- 4. training size
print("\n=== 4. main selection split by full training split size ===")
R4 = {}
for lab, S in (("n_train_le_5000", [r for r in main if r["n_train"] <= 5000]),
               ("n_train_gt_5000", [r for r in main if r["n_train"] > 5000])):
    R4[lab] = {"n": len(S)}
    for p in PROTOS:
        R4[lab][p] = dict(delta=rnd(fit1(S, f"{p}_rule", f"{p}_infl")[0]),
                          gain80=rnd(fit1(S, f"{p}_rule", f"{p}_gain80")[0]))
        print(f"{lab:16s} {p:8s} m {fmt(R4[lab][p]['delta'])} | gain80 slope {fmt(R4[lab][p]['gain80'])}")
RES["4_train_size"] = R4

# ---------------------------------------------------------------- 5. leak rate vs rule
print("\n=== 5. leak rate vs rule (main selection) ===")


def r2_origin(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return float(1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum())


def loo_mae(X, y):
    e = []
    for i in range(len(y)):
        b = np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0]
        e.append(abs(y[i] - X[i] @ b))
    return float(np.mean(e))


R5 = {}
for lab, S in (("main", main), ("main_minus_symptom_disease", main_no_sd)):
    R5[lab] = {}
    for p in PROTOS:
        R5[lab][p] = {}
        for tgt, yk in (("delta", f"{p}_infl"), ("gain80", f"{p}_gain80")):
            y = np.array([r[yk] for r in S])
            Xr = np.array([[r[f"{p}_rule"]] for r in S])
            Xl = np.array([[r["leak_pp"]] for r in S])
            X2 = np.array([[r[f"{p}_rule"], r[f"{p}_nrule"]] for r in S])
            o = dict(n=len(y), r2_rule=r2_origin(Xr, y), r2_leak=r2_origin(Xl, y), r2_two_term=r2_origin(X2, y),
                     slope_leak=float(np.linalg.lstsq(Xl, y, rcond=None)[0][0]),
                     loo_mae_rule=loo_mae(Xr, y), loo_mae_leak=loo_mae(Xl, y), loo_mae_two_term=loo_mae(X2, y),
                     mae_zero=float(np.mean(np.abs(y))), median_abs_y=float(np.median(np.abs(y))))
            R5[lab][p][tgt] = rnd(o)
            print(f"{lab[:10]:10s} {p:8s} {tgt:7s} R2_0 rule {o['r2_rule']:.3f} | leak {o['r2_leak']:.3f} (slope "
                  f"{o['slope_leak']:.3f}) | two-term {o['r2_two_term']:.3f} || LOO-MAE rule {o['loo_mae_rule']:.3f} | leak "
                  f"{o['loo_mae_leak']:.3f} | two-term {o['loo_mae_two_term']:.3f} | zero {o['mae_zero']:.3f}  (n={o['n']})")
hi = [r for r in main if r["leak_pp"] >= 5]
small = [r for r in hi if abs(r["lr_infl"]) < 1]
R5["leak_ge5_lr_absdelta_lt1"] = dict(count=len(small), of=len(hi), names=sorted(r["name"] for r in small))
print(f"main: total leak >= 5%: {len(hi)} datasets; of these |Delta_LR| < 1 pp: {len(small)}")
hi_c = [r for r in clean100 if r["leak_pp"] >= 5]
R5["leak_ge5_lr_absdelta_lt1_clean100"] = dict(count=sum(abs(r["lr_infl"]) < 1 for r in hi_c), of=len(hi_c))
print(f"clean100: total leak >= 5%: {len(hi_c)}; |Delta_LR| < 1: {R5['leak_ge5_lr_absdelta_lt1_clean100']['count']}")
RES["5_leak_vs_rule"] = R5

# ---------------------------------------------------------------- 6. deflation
print("\n=== 6. deflation: datasets with rule < -1 (clean100) ===")
R6 = {}
for p0 in ("lr", "knn"):
    L = [r for r in clean100 if r[f"{p0}_rule"] < -1]
    R6[f"{p0}_rule_lt_-1"] = []
    print(f"-- {p0.upper()} rule < -1: {len(L)} datasets")
    for r in sorted(L, key=lambda r: r[f"{p0}_rule"]):
        e = dict(name=r["name"], in_main=r["in_main"], n_clean=r["n_clean"], f_es=r["f_es"], f_ec=r["f_ec"])
        for p in PROTOS:
            e[p] = dict(rule=r4(r[f"{p}_rule"]), delta=r4(r[f"{p}_infl"]), gain80=r4(r[f"{p}_gain80"]))
        R6[f"{p0}_rule_lt_-1"].append(e)
        print(f"  {r['name']:42s} main={int(r['in_main'])} f_es {100 * r['f_es']:.1f} f_ec {100 * r['f_ec']:.1f} | "
              + " | ".join(f"{p}: rule {r[f'{p}_rule']:+.2f} Delta {r[f'{p}_infl']:+.2f} gain80 {r[f'{p}_gain80']:+.2f}"
                           for p in PROTOS))
RES["6_deflation"] = R6

# ---------------------------------------------------------------- 7. strict-removal details
print("\n=== 7. strict-removal details (all 108) ===")
assert all(r["s80_n"] == r["s80_n_knn"] and r["s50_n"] == r["s50_n_knn"] for r in rows)
short = [r for r in rows if r["s80_n"] < r["n_train_sample"] or r["s50_n"] < r["n_train_sample"]]
R7 = {"refill_short": [dict(name=r["name"], n_train=r["n_train"], n_train_sample=r["n_train_sample"],
                            n_copies=r["n_copies"], s80_n_train=r["s80_n"], s50_n_train=r["s50_n"],
                            in_main=r["in_main"], n_clean=r["n_clean"]) for r in short]}
print(f"refill fell short (s80 or s50 n_train < n_train_sample): {len(short)}")
for e in R7["refill_short"]:
    print(f"  {e['name']:40s} split {e['n_train']:7d} sample {e['n_train_sample']:6d} copies {e['n_copies']:6d} "
          f"s80 {e['s80_n_train']:6d} ({100 * e['s80_n_train'] / e['n_train_sample']:.1f}%) s50 {e['s50_n_train']:6d} "
          f"({100 * e['s50_n_train'] / e['n_train_sample']:.1f}%) main={int(e['in_main'])}")
over = [r for r in rows if r["n_train_sample"] > 5000]
R7["train_sample_over_5000"] = [dict(name=r["name"], n_train_sample=r["n_train_sample"], n_copies=r["n_copies"])
                                for r in over]
print(f"training sample > 5,000 items (all copies kept): {len(over)}:",
      [(r["name"], r["n_train_sample"]) for r in over])
sd = by[SYMPTOM]
R7["symptom_disease"] = dict(n_labels=sd["n_labels"], n_train=sd["n_train"], n_test=sd["n_test"],
                             n_train_sample=sd["n_train_sample"], n_copies=sd["n_copies"], n_clean=sd["n_clean"],
                             shots_per_draw=16 * sd["n_labels"], p_copy_in_train=r4(sd["p_copy"]),
                             p_copy_in_train_s80=r4(sd["p_copy_s80"]), f_es=sd["f_es"], f_ns=sd["f_ns"],
                             leak_pp=r4(sd["leak_pp"]))
print("symptom-disease:", R7["symptom_disease"])
big = sorted([r for r in main if r["copy_share"] >= 0.2], key=lambda r: -r["copy_share"])
R7["main_copy_share_ge_20pct"] = [dict(name=r["name"], copy_share=r4(r["copy_share"]), n_copies=r["n_copies"],
                                       n_train_sample=r["n_train_sample"]) for r in big]
print(f"main selection, copies >= 20% of the with-copies training sample: {len(big)}")
for e in R7["main_copy_share_ge_20pct"]:
    print(f"  {e['name']:42s} {100 * e['copy_share']:.1f}% ({e['n_copies']}/{e['n_train_sample']})")
R7["main_copy_share_lt_20pct_count"] = sum(r["copy_share"] < 0.2 for r in main)
RES["7_strict_details"] = R7

# ---------------------------------------------------------------- 8. misc
print("\n=== 8. misc ===")
R8 = {}
R8["sign_agreement_abs_rule_gt_1"] = {}
for lab, S in (("main", main), ("clean100", clean100), ("old97", old97)):
    for p in PROTOS:
        L = [r for r in S if abs(r[f"{p}_rule"]) > 1]
        agree = sum(np.sign(r[f"{p}_infl"]) == np.sign(r[f"{p}_rule"]) for r in L)
        zero = sum(r[f"{p}_infl"] == 0 for r in L)
        R8["sign_agreement_abs_rule_gt_1"][f"{lab}_{p}"] = dict(agree=int(agree), of=len(L), delta_zero=int(zero))
        print(f"sign(Delta)=sign(rule) where |rule|>1, {lab:8s} {p:8s}: {agree}/{len(L)} (Delta exactly 0: {zero})")
pc = np.array([r["p_copy"] for r in rows if fin(r["p_copy"])])
R8["p_copy_in_train_108"] = dict(n=len(pc), mean=r4(pc.mean()), median=r4(np.median(pc)), max=r4(pc.max()),
                                 max_name=max(rows, key=lambda r: r["p_copy"])["name"])
print("few-shot p_copy_in_train over the 108:", R8["p_copy_in_train_108"])
lowc = [r for r in rows if r["copy_share"] < 0.02]
R8["noise_floor_copy_share_lt_2pct"] = {"n": len(lowc)}
for p in PROTOS:
    v = np.array([r[f"{p}_gain80"] for r in lowc])
    R8["noise_floor_copy_share_lt_2pct"][p] = dict(mean=r4(v.mean()), sd=r4(v.std(ddof=1)), min=r4(v.min()),
                                                   max=r4(v.max()), median=r4(np.median(v)))
    print(f"s80 gain where copies < 2% of training sample (n={len(lowc)}), {p}: mean {v.mean():.3f} SD {v.std(ddof=1):.3f} "
          f"min {v.min():.2f} max {v.max():.2f}")
low20 = [r for r in main if r["copy_share"] < 0.2]
v = np.array([r["lr_gain80"] for r in low20])
R8["lr_gain80_main_copy_share_lt_20pct"] = dict(n=len(v), median=r4(np.median(v)), n_gt_1=int((v > 1).sum()))
print(f"LR s80 gain, main with copies < 20% of sample: n={len(v)} median {np.median(v):.3f} n>1: {(v > 1).sum()}")
R8["es_vs_clean_s80"] = {}
for mn in (1, 20):
    S = [r for r in clean100 if r["n_es"] >= mn and r["n_clean"] >= mn]
    a = np.array([[r["lr_aes"], r["lr_aes80"], r["lr_acl"], r["lr_acl80"]] for r in S])
    o = dict(n=len(S), median_acc_es=r4(np.median(a[:, 0])), median_acc_es_s80=r4(np.median(a[:, 1])),
             median_acc_clean=r4(np.median(a[:, 2])), median_acc_clean_s80=r4(np.median(a[:, 3])),
             same_model_es80_gt_clean80_plus5=int((a[:, 1] > a[:, 3] + 0.05).sum()),
             same_model_es80_lt_clean80_minus5=int((a[:, 1] < a[:, 3] - 0.05).sum()),
             vs_withcopies_clean_es80_gt_clean_plus5=int((a[:, 1] > a[:, 2] + 0.05).sum()),
             vs_withcopies_clean_es80_lt_clean_minus5=int((a[:, 1] < a[:, 2] - 0.05).sum()))
    R8["es_vs_clean_s80"][f"min_{mn}_each"] = o
    print(f"LR es vs clean, >= {mn} item(s) in each group (clean100): {o}")
mt = [r for r in rows if r["mteb"]]
R8["mteb"] = {"n_in_probe": len(mt)}
print(f"MTEB datasets in the probe: {len(mt)}")
for p in PROTOS:
    for k in ("gain80", "infl"):
        L = [r for r in mt if fin(r[f"{p}_{k}"])]
        v = np.array([r[f"{p}_{k}"] for r in L])
        mx = L[int(np.argmax(v))]["name"]
        R8["mteb"][f"{p}_{k}"] = dict(n=len(v), median=r4(np.median(v)), max=r4(v.max()), max_name=mx,
                                      n_gt_1=int((v > 1).sum()), names_gt_1=sorted(r["name"] for r, x in zip(L, v) if x > 1))
        print(f"  {p:8s} {('s80 gain' if k == 'gain80' else 'Delta'):8s}: n={len(v)} median {np.median(v):.3f} max {v.max():.2f} "
              f"({mx}) n>1: {(v > 1).sum()} {R8['mteb'][f'{p}_{k}']['names_gt_1']}")
RES["8_misc"] = R8

# per-dataset table for audit trail
RES["per_dataset"] = [{k: (r4(v) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(RES, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
if ARTIFACT_COPY is not None and ARTIFACT_COPY.parent.exists():
    shutil.copyfile(OUT, ARTIFACT_COPY)
print(f"\nwrote {OUT}" + (f" and {ARTIFACT_COPY}" if ARTIFACT_COPY is not None and ARTIFACT_COPY.parent.exists() else ""))
