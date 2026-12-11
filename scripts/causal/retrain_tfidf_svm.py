"""Causal test: does having the leaked copies in TRAIN raise accuracy on the leaked TEST examples?

For each dataset with leakage, train the same classifier (TF-IDF word 1-2 grams + linear SVM) on
  FULL    the whole train split
  DEDUP   train minus every train example that matches any test example (the leaked copies)
  RANDOM  train minus the same number of random non-matching examples (5 seeds) - controls for
          simply having less data
and evaluate each on the leaked test examples (L) and the clean ones (C).

If leakage helps by memorization, acc_L(FULL) - acc_L(DEDUP) is clearly larger than
acc_L(FULL) - acc_L(RANDOM), while acc_C barely moves. For test items whose train copy has a
different label, FULL should predict the train copy's label more often than DEDUP.
"""
import json, sys, time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

import audit
from audit import DATASETS, load_retry, orx

OUT = Path("results/retrain")
SEEDS = 5
NAMES = ["ag_news", "imdb", "emotion"]


def fit_predict(texts_tr, y_tr, texts_te):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=500_000)
    X = vec.fit_transform(texts_tr)
    clf = LinearSVC(C=0.5).fit(X, y_tr)
    return clf.predict(vec.transform(texts_te))


def paired_boot(a, b, n=2000, seed=0):
    """95% CI of mean(a - b) over items, resampling items."""
    rng = np.random.default_rng(seed)
    d = a.astype(float) - b.astype(float)
    if len(d) == 0:
        return (float("nan"), float("nan"))
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def run_dataset(name, run):
    hub, cfg, tr, te, tcol, lcol = DATASETS[name]
    a = audit.audit(name, DATASETS[name])
    ds_tr, ds_te = load_retry(hub, cfg, tr), load_retry(hub, cfg, te)
    Xtr, ytr = list(ds_tr[tcol]), np.array(ds_tr[lcol])
    Xte, yte = list(ds_te[tcol]), np.array(ds_te[lcol])
    leaked = np.array(sorted(a["pairs"]), dtype=int)
    clean = np.setdiff1d(np.arange(len(Xte)), leaked)
    conflict = np.array([j for j in leaked if a["pairs"][j][0] != yte[j]], dtype=int)
    train_lab_of = {j: a["pairs"][j][0] for j in conflict}
    hits = np.array(a["train_hits"], dtype=int)
    others = np.setdiff1d(np.arange(len(Xtr)), hits)
    print(f"[stage] {name}: leaked_test={len(leaked)} conflict={len(conflict)} "
          f"train_copies_removed={len(hits)} of {len(Xtr)}", flush=True)

    def evaluate(keep, tag):
        t0 = time.time()
        pred = fit_predict([Xtr[i] for i in keep], ytr[keep], Xte)
        ok = pred == yte
        res = {
            "cond": tag, "n_train": int(len(keep)),
            "acc_leaked": float(ok[leaked].mean()) if len(leaked) else float("nan"),
            "acc_clean": float(ok[clean].mean()),
            "acc_full": float(ok.mean()),
            "conflict_pred_train_label": int(sum(pred[j] == train_lab_of[j] for j in conflict)),
            "conflict_pred_test_label": int(sum(pred[j] == yte[j] for j in conflict)),
            "secs": round(time.time() - t0, 1),
        }
        print(f"[metric] {name} {tag} acc_leaked={res['acc_leaked']:.4f} acc_clean={res['acc_clean']:.4f} "
              f"acc_full={res['acc_full']:.4f} conflict_train/test={res['conflict_pred_train_label']}/"
              f"{res['conflict_pred_test_label']} of {len(conflict)} secs={res['secs']}", flush=True)
        return res, ok

    full, ok_full = evaluate(np.arange(len(Xtr)), "FULL")
    dedup, ok_dedup = evaluate(others, "DEDUP")
    rnd = []
    for s in range(SEEDS):
        rng = np.random.default_rng(s)
        drop = rng.choice(others, size=min(len(hits), len(others)), replace=False)
        keep = np.setdiff1d(np.arange(len(Xtr)), drop)
        r, _ = evaluate(keep, f"RANDOM{s}")
        rnd.append(r)
    rnd_leak = np.mean([r["acc_leaked"] for r in rnd])
    rnd_clean = np.mean([r["acc_clean"] for r in rnd])
    summary = {
        "dataset": name, "n_leaked": int(len(leaked)), "n_conflict": int(len(conflict)),
        "n_train_removed": int(len(hits)),
        "full": full, "dedup": dedup, "random": rnd,
        # causal effect of the leaked copies on leaked-test accuracy, net of data-size effect
        "effect_leaked_pp": 100 * (full["acc_leaked"] - dedup["acc_leaked"]),
        "effect_leaked_ci_pp": [100 * x for x in paired_boot(ok_full[leaked], ok_dedup[leaked])],
        "random_effect_leaked_pp": 100 * (full["acc_leaked"] - rnd_leak),
        "effect_clean_pp": 100 * (full["acc_clean"] - dedup["acc_clean"]),
        "random_effect_clean_pp": 100 * (full["acc_clean"] - rnd_clean),
        # how much the published-style full-test number overstates clean accuracy
        "inflation_full_vs_clean_pp": 100 * (full["acc_full"] - full["acc_clean"]),
    }
    print(f"[metric] {name} effect_leaked_pp={summary['effect_leaked_pp']:.2f} "
          f"CI=({summary['effect_leaked_ci_pp'][0]:.2f},{summary['effect_leaked_ci_pp'][1]:.2f}) "
          f"random_effect_leaked_pp={summary['random_effect_leaked_pp']:.2f} "
          f"effect_clean_pp={summary['effect_clean_pp']:.2f} "
          f"inflation_full_vs_clean_pp={summary['inflation_full_vs_clean_pp']:.3f}", flush=True)
    run.row("datasets", dataset=name, n_leaked=int(len(leaked)),
            effect_leaked_pp=round(summary["effect_leaked_pp"], 2),
            random_effect_leaked_pp=round(summary["random_effect_leaked_pp"], 2),
            effect_clean_pp=round(summary["effect_clean_pp"], 2),
            inflation_pp=round(summary["inflation_full_vs_clean_pp"], 3),
            conflict_train_label_full=full["conflict_pred_train_label"],
            conflict_train_label_dedup=dedup["conflict_pred_train_label"],
            n_conflict=int(len(conflict)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    names = sys.argv[1:] or NAMES
    orx.plan(["install", {"phase": "retrain", "of": len(names), "unit": "datasets"}])
    run = orx.progress(total=len(names), unit="datasets", phase="retrain")
    for d, n in enumerate(names, 1):
        try:
            run_dataset(n, run)
        except Exception as e:
            print(f"[error] {n}: {type(e).__name__}: {e}", flush=True)
        run.step(d)
