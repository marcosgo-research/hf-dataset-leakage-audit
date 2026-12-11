"""Full-corpus train/test leakage audit for Hugging Face text-classification datasets.

For each dataset it compares EVERY test example against EVERY train example and reports:
  - exact leakage:  test text identical to a train text after normalization
  - near leakage:   test text with a train text of Jaccard >= THRESH on character 5-gram
                    shingles (MinHash LSH candidates, then verified with true Jaccard)
  - label agreement of leaked pairs (same label = memorizable; different = label noise)
  - duplicates inside the test split itself

Results go to results/audit/<name>.json and a summary line per dataset to stdout.
"""
import json, re, sys, time, unicodedata
from pathlib import Path

import numpy as np
import xxhash
import huggingface_hub.file_download as _fd

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    sys.stderr.write("orx_run.py is missing, so this run reports no progress" + chr(10))
    class _Off:
        def __getattr__(self, name): return self
        def __call__(self, *args, **kwargs): return self
        def __enter__(self): return self
        def __exit__(self, *exc): return False
    sys.modules["orx_run"] = _Off()
    import orx_run as orx

# Windows here refuses to traverse symlinks in the HF cache (WinError 448): copy files instead.
_fd.are_symlinks_supported = lambda *a, **k: False
from datasets import load_dataset
from datasketch import MinHash, MinHashLSH

THRESH = 0.8
NUM_PERM = 128
SHINGLE = 5
OUT = Path("results/audit")

# name: (hub id, config, train split, test split, text column, label column)
DATASETS = {
    "imdb":            ("stanfordnlp/imdb", None, "train", "test", "text", "label"),
    "ag_news":         ("fancyzhx/ag_news", None, "train", "test", "text", "label"),
    "sst2":            ("stanfordnlp/sst2", None, "train", "validation", "sentence", "label"),
    "rotten_tomatoes": ("cornell-movie-review-data/rotten_tomatoes", None, "train", "test", "text", "label"),
    "emotion":         ("dair-ai/emotion", "split", "train", "test", "text", "label"),
    "tweet_eval_sent": ("cardiffnlp/tweet_eval", "sentiment", "train", "test", "text", "label"),
}

_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s]")


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"<br\s*/?>", " ", t)
    t = _punct.sub(" ", t)
    return _ws.sub(" ", t).strip()


def shingles(t: str) -> set:
    if len(t) <= SHINGLE:
        return {t}
    return {t[i:i + SHINGLE] for i in range(len(t) - SHINGLE + 1)}


def minhash(sh: set) -> MinHash:
    m = MinHash(num_perm=NUM_PERM, seed=1)
    m.update_batch([s.encode() for s in sh])
    return m


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def load_retry(hub, cfg, split, tries=6):
    """The Hub drops some anonymous requests (rate limits, timeouts): back off and retry."""
    for k in range(tries):
        try:
            return load_dataset(hub, cfg, split=split)
        except Exception as e:
            if k == tries - 1:
                raise
            wait = 15 * 2 ** k
            print(f"[retry] {hub}:{split} {type(e).__name__}; retrying in {wait}s", flush=True)
            time.sleep(wait)


def audit(name, spec):
    hub, cfg, tr, te, tcol, lcol = spec
    t0 = time.time()
    ds_tr = load_retry(hub, cfg, tr)
    ds_te = load_retry(hub, cfg, te)
    tr_txt = [norm(x) for x in ds_tr[tcol]]
    te_txt = [norm(x) for x in ds_te[tcol]]
    tr_lab, te_lab = ds_tr[lcol], ds_te[lcol]
    print(f"[stage] {name}: loaded train={len(tr_txt)} test={len(te_txt)}", flush=True)

    # exact
    tr_hash = {}
    for i, t in enumerate(tr_txt):
        tr_hash.setdefault(xxhash.xxh64_intdigest(t.encode()), []).append(i)
    exact = {}
    for j, t in enumerate(te_txt):
        h = xxhash.xxh64_intdigest(t.encode())
        if h in tr_hash:
            exact[j] = tr_hash[h]
    te_counts = {}
    for t in te_txt:
        te_counts[t] = te_counts.get(t, 0) + 1
    test_dup = sum(c - 1 for c in te_counts.values() if c > 1)

    # near: index unique train texts in LSH
    lsh = MinHashLSH(threshold=THRESH, num_perm=NUM_PERM)
    uniq = {}
    for i, t in enumerate(tr_txt):
        uniq.setdefault(t, i)
    tr_sh = {}
    for k, (t, i) in enumerate(uniq.items()):
        sh = shingles(t)
        tr_sh[i] = sh
        lsh.insert(i, minhash(sh), check_duplication=False)
        if k % 20000 == 0:
            print(f"[progress] {name} index {k}/{len(uniq)}", flush=True)
    near = {}
    for j, t in enumerate(te_txt):
        if j in exact:
            continue
        sh = shingles(t)
        best, bi = 0.0, None
        for i in lsh.query(minhash(sh)):
            s = jaccard(sh, tr_sh[i])
            if s > best:
                best, bi = s, i
        if best >= THRESH:
            near[j] = (bi, best)
        if j % 5000 == 0:
            print(f"[progress] {name} query {j}/{len(te_txt)}", flush=True)

    # positive control: 200 random train texts with ~3% of words dropped must be found
    rng = np.random.default_rng(0)
    pool = [t for t in uniq if len(t.split()) >= 8]
    hits = 0
    picks = rng.choice(len(pool), size=min(200, len(pool)), replace=False) if pool else []
    for k in picks:
        w = pool[k].split()
        keep = [x for x in w if rng.random() > 0.03]
        q = shingles(" ".join(keep))
        hits += any(jaccard(q, tr_sh[i]) >= THRESH for i in lsh.query(minhash(q)))
    control_recall = hits / max(1, len(picks))

    def agree(j, i):
        return int(te_lab[j] == tr_lab[i])

    n_te = len(te_txt)
    exact_same = sum(any(tr_lab[i] == te_lab[j] for i in idx) for j, idx in exact.items())
    near_same = sum(agree(j, i) for j, (i, _) in near.items())
    leaked = sorted(set(exact) | set(near))
    res = {
        "dataset": name, "hub_id": hub, "config": cfg, "train_split": tr, "test_split": te,
        "n_train": len(tr_txt), "n_test": n_te,
        "exact_leak": len(exact), "exact_leak_frac": len(exact) / n_te,
        "exact_leak_same_label": exact_same,
        "near_leak": len(near), "near_leak_frac": len(near) / n_te,
        "near_leak_same_label": near_same,
        "any_leak_frac": len(leaked) / n_te,
        "test_internal_dups": test_dup,
        "control_recall": control_recall,
        "leaked_test_idx": leaked,
        # test idx -> (train label of its matched copy, similarity); exact matches use the first copy
        "pairs": {**{j: (tr_lab[idx[0]], 1.0) for j, idx in exact.items()},
                  **{j: (tr_lab[i], s) for j, (i, s) in near.items()}},
        "examples": [
            {"test": ds_te[tcol][j][:300], "train": ds_tr[tcol][near[j][0]][:300],
             "jaccard": round(near[j][1], 3), "test_label": te_lab[j], "train_label": tr_lab[near[j][0]]}
            for j in list(near)[:15]
        ],
        "seconds": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"[metric] {name} exact_leak_pct={100*res['exact_leak_frac']:.3f} "
          f"near_leak_pct={100*res['near_leak_frac']:.3f} any_leak_pct={100*res['any_leak_frac']:.3f} "
          f"same_label_exact={exact_same}/{len(exact)} same_label_near={near_same}/{len(near)} "
          f"test_internal_dups={test_dup} control_recall={control_recall:.3f} secs={res['seconds']}", flush=True)
    return res


if __name__ == "__main__":
    names = sys.argv[1:] or list(DATASETS)
    orx.plan(["install", {"phase": "audit", "of": len(names), "unit": "datasets"}])
    run = orx.progress(total=len(names), unit="datasets", phase="audit")
    rows = []
    for d, n in enumerate(names, 1):
        try:
            r = audit(n, DATASETS[n])
            rows.append({k: v for k, v in r.items() if k not in ("leaked_test_idx", "examples", "pairs")})
            run.row("datasets", dataset=n, n_test=r["n_test"],
                    exact_leak_pct=round(100 * r["exact_leak_frac"], 3),
                    near_leak_pct=round(100 * r["near_leak_frac"], 3),
                    any_leak_pct=round(100 * r["any_leak_frac"], 3),
                    control_recall=round(r["control_recall"], 3),
                    test_internal_dups=r["test_internal_dups"])
        except Exception as e:  # one broken dataset must not kill the audit
            print(f"[error] {n}: {type(e).__name__}: {e}", flush=True)
            run.row("datasets", dataset=n, error=f"{type(e).__name__}")
        run.step(d)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows, indent=1))
