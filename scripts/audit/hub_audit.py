"""Full-corpus train/test leakage audit for Hugging Face text-classification datasets.

For each dataset it compares EVERY test example against EVERY train example and reports:
  - exact leakage:  test text identical to a train text after normalization
  - near leakage:   test text with a train text of Jaccard >= THRESH on character 5-gram
                    shingles (MinHash LSH candidates, then verified with true Jaccard)
  - label agreement of leaked pairs (same label = memorizable; different = label noise)
  - duplicates inside the test split itself

Results go to results/audit/<name>.json and a summary line per dataset to stdout.
"""
import gc, json, os, re, shutil, sys, time, unicodedata
from pathlib import Path

# Run-local HF cache, one folder per process, emptied after every dataset: the disk cannot hold
# 300 datasets at once. Each dataset is audited in its own short-lived worker process.
CACHE = Path(".hf_run_cache", str(os.getpid())).resolve()
os.environ["HF_HOME"] = str(CACHE)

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
WORKERS = 3  # datasets audited in parallel (each single-threaded); results do not depend on it
MAX_CHARS = 20000  # near-dup shingles use the first 20k normalized chars; exact match uses the full text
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
# Hub-scale catalog: 300 entries chosen by downloads (see catalog/dataset_catalog_meta.csv)
DATASETS.update({k: tuple(v) for k, v in
                 json.loads(Path("catalog/dataset_catalog.json").read_text()).items()})

_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s]")


def norm(t) -> str:
    t = unicodedata.normalize("NFKC", t if isinstance(t, str) else "").lower()
    t = re.sub(r"<br\s*/?>", " ", t)
    t = _punct.sub(" ", t)
    return _ws.sub(" ", t).strip()


def shingles(t: str) -> set:
    t = t[:MAX_CHARS]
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
    n_raw_tr, n_raw_te = len(ds_tr), len(ds_te)
    # rows with a missing label (-1 / None) are unlabeled, not part of the benchmark
    ok = lambda l: l is not None and not (isinstance(l, (int, float)) and l < 0)
    keep_tr = [i for i, l in enumerate(ds_tr[lcol]) if ok(l)]
    keep_te = [i for i, l in enumerate(ds_te[lcol]) if ok(l)]
    if len(keep_tr) < n_raw_tr: ds_tr = ds_tr.select(keep_tr)
    if len(keep_te) < n_raw_te: ds_te = ds_te.select(keep_te)
    if len(ds_te) == 0 or len(ds_tr) == 0:
        raise ValueError("no labeled rows")
    tr_txt = [norm(x) for x in ds_tr[tcol]]
    te_txt = [norm(x) for x in ds_te[tcol]]
    tr_lab, te_lab = ds_tr[lcol], ds_te[lcol]
    te_raw = ds_te[tcol]
    print(f"[stage] {name}: loaded train={len(tr_txt)} test={len(te_txt)}", flush=True)

    # exact
    tr_hash = {}
    for i, t in enumerate(tr_txt):
        if t:
            tr_hash.setdefault(xxhash.xxh64_intdigest(t.encode()), []).append(i)
    exact = {}
    n_empty_test = sum(1 for t in te_txt if not t)
    for j, t in enumerate(te_txt):
        if not t:
            continue
        h = xxhash.xxh64_intdigest(t.encode())
        if h in tr_hash:
            exact[j] = tr_hash[h]
    te_counts = {}
    for t in te_txt:
        if t:
            te_counts[t] = te_counts.get(t, 0) + 1
    test_dup = sum(c - 1 for c in te_counts.values() if c > 1)
    train_dup = sum(len(v) - 1 for v in tr_hash.values())

    # near: index unique train texts in LSH. Memory: texts are cut to MAX_CHARS once exact
    # hashing is done, and train shingle sets are not kept; they are rebuilt for LSH candidates only.
    tr_txt = [t[:MAX_CHARS] for t in tr_txt]
    te_txt = [t[:MAX_CHARS] for t in te_txt]
    lsh = MinHashLSH(threshold=THRESH, num_perm=NUM_PERM)
    uniq = {}
    for i, t in enumerate(tr_txt):
        if t:
            uniq.setdefault(t, i)
    for k, (t, i) in enumerate(uniq.items()):
        lsh.insert(i, minhash(shingles(t)), check_duplication=False)
        if k % 2000 == 0:
            print(f"[progress] {name} index {k}/{len(uniq)}", flush=True)
    near = {}
    for j, t in enumerate(te_txt):
        if j in exact or not t:
            continue
        sh = shingles(t)
        best, bi = 0.0, None
        for i in lsh.query(minhash(sh)):
            s = jaccard(sh, shingles(tr_txt[i]))
            if s > best:
                best, bi = s, i
        if best >= THRESH:
            near[j] = (bi, best)
        if j % 1000 == 0:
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
        hits += any(jaccard(q, shingles(tr_txt[i])) >= THRESH for i in lsh.query(minhash(q)))
    control_recall = hits / max(1, len(picks))

    def agree(j, i):
        return int(te_lab[j] == tr_lab[i])

    n_te = len(te_txt)
    exact_same = sum(any(tr_lab[i] == te_lab[j] for i in idx) for j, idx in exact.items())
    near_same = sum(agree(j, i) for j, (i, _) in near.items())
    leaked = sorted(set(exact) | set(near))
    # leak type per test item: es = exact, a train copy has the same label (memorizable);
    # ec = exact, every train copy has another label (label noise); ns / nc = same for near-dups
    leak_type = {}
    for j, idx in exact.items():
        leak_type[j] = "es" if any(tr_lab[i] == te_lab[j] for i in idx) else "ec"
    for j, (i, _) in near.items():
        leak_type[j] = "ns" if agree(j, i) else "nc"
    counts = {k: sum(1 for v in leak_type.values() if v == k) for k in ("es", "ec", "ns", "nc")}
    res = {
        "dataset": name, "hub_id": hub, "config": cfg, "train_split": tr, "test_split": te,
        "n_train": len(tr_txt), "n_test": n_te,
        "n_train_raw": n_raw_tr, "n_test_raw": n_raw_te, "n_empty_test": n_empty_test,
        "n_labels": len(set(tr_lab)),
        "f_exact_same": counts["es"] / n_te, "f_exact_conflict": counts["ec"] / n_te,
        "f_near_same": counts["ns"] / n_te, "f_near_conflict": counts["nc"] / n_te,
        "train_internal_dups": train_dup,
        "exact_leak": len(exact), "exact_leak_frac": len(exact) / n_te,
        "exact_leak_same_label": exact_same,
        "near_leak": len(near), "near_leak_frac": len(near) / n_te,
        "near_leak_same_label": near_same,
        "any_leak_frac": len(leaked) / n_te,
        "test_internal_dups": test_dup,
        "control_recall": control_recall,
        "leaked_test_idx": leaked,
        "leak_type": {str(j): v for j, v in sorted(leak_type.items())},
        "pairs": {str(j): [int(i), round(float(sc), 3)] for j, (i, sc) in near.items()},
        "examples": [
            {"test": str(te_raw[j])[:300], "train": str(ds_tr[near[j][0]][tcol])[:300],
             "jaccard": round(near[j][1], 3), "test_label": te_lab[j], "train_label": tr_lab[near[j][0]]}
            for j in list(near)[:15]
        ],
        "seconds": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(f"[metric] {name} exact_leak_pct={100*res['exact_leak_frac']:.3f} "
          f"near_leak_pct={100*res['near_leak_frac']:.3f} any_leak_pct={100*res['any_leak_frac']:.3f} "
          f"same_label_exact={exact_same}/{len(exact)} same_label_near={near_same}/{len(near)} "
          f"exact_conflict={counts['ec']} near_conflict={counts['nc']} "
          f"test_internal_dups={test_dup} control_recall={control_recall:.3f} secs={res['seconds']}", flush=True)
    return res


def summarize(r):
    return {k: v for k, v in r.items() if k not in ("leaked_test_idx", "examples", "leak_type", "pairs")}


def work(n):
    """Audit one dataset in a fresh process; return (name, summary row, error)."""
    try:
        return n, summarize(audit(n, DATASETS[n])), None
    except Exception as e:  # one broken dataset must not kill the audit
        return n, None, f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        shutil.rmtree(CACHE, ignore_errors=True)


def size_of(n):
    """Train size, to start the biggest datasets first and balance the workers."""
    import csv
    sizes = {"imdb": 25000, "ag_news": 120000, "sst2": 67349, "rotten_tomatoes": 8530,
             "emotion": 16000, "tweet_eval_sent": 45615}
    with open("catalog/dataset_catalog_meta.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try: sizes[row["name"]] = int(row["n_train"])
            except (KeyError, ValueError): pass
    return sizes


if __name__ == "__main__":
    import multiprocessing as mp
    names = sys.argv[1:] or list(DATASETS)
    sizes = size_of(names)
    names = sorted(names, key=lambda n: -sizes.get(n, 0))
    orx.plan(["install", {"phase": "audit", "of": len(names), "unit": "datasets"}])
    run = orx.progress(total=len(names), unit="datasets", phase="audit")
    rows, failed = {}, []

    def record(n, row, err):
        if err is None:
            rows[n] = row
            run.row("datasets", dataset=n, n_test=row["n_test"],
                    exact_leak_pct=round(100 * row["exact_leak_frac"], 3),
                    near_leak_pct=round(100 * row["near_leak_frac"], 3),
                    any_leak_pct=round(100 * row["any_leak_frac"], 3),
                    control_recall=round(row["control_recall"], 3),
                    f_exact_same_pct=round(100 * row["f_exact_same"], 3),
                    f_exact_conflict_pct=round(100 * row["f_exact_conflict"], 3),
                    test_internal_dups=row["test_internal_dups"])
        else:
            print(f"[error] {n}: {err}", flush=True)
            rows[n] = {"dataset": n, "error": err}

    def save():
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "summary.json").write_text(json.dumps([rows[n] for n in names if n in rows], indent=1))

    done = 0
    with mp.Pool(WORKERS, maxtasksperchild=1) as pool:
        for n, row, err in pool.imap_unordered(work, names):
            if err is not None and ("MemoryError" in err or "Connection" in err or "Timeout" in err):
                print(f"[defer] {n}: {err} -> retried alone at the end", flush=True)
                failed.append(n)
            else:
                record(n, row, err)
                done += 1
                run.step(done)
            if done % 10 == 0:
                save()
    # memory or network failures get one more try, one dataset at a time
    for n in failed:
        with mp.Pool(1, maxtasksperchild=1) as pool:
            record(*pool.apply(work, (n,)))
        done += 1
        run.step(done)
    save()
    print(json.dumps([rows[n] for n in names if n in rows], indent=1))
