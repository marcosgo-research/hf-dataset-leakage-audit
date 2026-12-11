"""Does train/test leakage inflate an embedding classifier's score, and does the audit predict it?

For every Hub dataset the audit found leaking (plus zero-leak controls) this embeds train and
test texts once with a multilingual sentence encoder and scores four classifiers on the same
embeddings:

  fewshot   MTEB's classification protocol: logistic regression (max_iter=100) on
            SAMPLES_PER_LABEL examples per label drawn from the FULL train split, 10 experiments,
            shuffling exactly as mteb.abstasks.classification._undersample_data does (seed 42).
  lr        logistic regression on the train sample (up to MAX_TRAIN rows, always including every
            train copy of a sampled leaked test item).
  knn       1-nearest neighbour by cosine similarity on the same train sample (a pure memorizer).
  lr_dedup / knn_dedup   the same with those train copies removed (the causal control).

Each is scored on the whole test sample, on its clean part (no copy in train) and on each leak
type: es = exact copy with the same label, ec = exact copy, every copy with another label,
ns / nc = near-duplicate (Jaccard >= 0.8 on char 5-grams) with the same / another label.

STRICT version (this node): the parent's dedup removed only exact copies and one near partner
per leaked item. Here every train item whose char-5-gram Jaccard to ANY sampled test item is
>= 0.8 (s80) or >= 0.5 (s50) is removed, and the train sample is refilled with clean items to the
same size, so the copy-free score exists even for datasets whose test split is ~100% leaked.
MTEB few-shot is repeated with those items excluded from the shot pool (fewshot_s80).
causal_pp = 100 * (acc_full with copies - acc_full without them).

The audit's rule predicts inflation (full - clean accuracy) = m * [f_es * (1 - acc_clean)
- f_ec * acc_clean], where m is how often the classifier reproduces a train copy's label.
"""
import json, os, re, shutil, sys, time, unicodedata
from pathlib import Path

CACHE = Path(".hf_run_cache").resolve()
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

_fd.are_symlinks_supported = lambda *a, **k: False  # Windows here: no symlinks in the HF cache
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from datasketch import MinHash, MinHashLSH

ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_LEN = 128
MAX_TEST = 2000
MAX_TRAIN = 5000
SAMPLES_PER_LABEL = 16
N_EXPERIMENTS = 10
MTEB_SEED = 42
OUT = Path("results/probe_strict")
THRESHOLDS = (0.8, 0.5)
NUM_PERM = 128
MAX_CHARS = 20000  # as audit.py
MODEL_DIR = Path("encoder_local").resolve()

CATALOG = json.loads(Path("data/dataset_catalog.json").read_text())
CATALOG.update({
    "imdb": ["stanfordnlp/imdb", None, "train", "test", "text", "label"],
    "ag_news": ["fancyzhx/ag_news", None, "train", "test", "text", "label"],
    "sst2": ["stanfordnlp/sst2", None, "train", "validation", "sentence", "label"],
    "rotten_tomatoes": ["cornell-movie-review-data/rotten_tomatoes", None, "train", "test", "text", "label"],
    "emotion": ["dair-ai/emotion", "split", "train", "test", "text", "label"],
    "tweet_eval_sent": ["cardiffnlp/tweet_eval", "sentiment", "train", "test", "text", "label"],
})

_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s]")


def norm(t) -> str:  # identical to audit.py
    t = unicodedata.normalize("NFKC", t if isinstance(t, str) else "").lower()
    t = re.sub(r"<br\s*/?>", " ", t)
    t = _punct.sub(" ", t)
    return _ws.sub(" ", t).strip()


def load_retry(hub, cfg, split, tries=6):
    for k in range(tries):
        try:
            return load_dataset(hub, cfg, split=split)
        except Exception as e:
            if k == tries - 1:
                raise
            wait = 15 * 2 ** k
            print(f"[retry] {hub}:{split} {type(e).__name__}; retrying in {wait}s", flush=True)
            time.sleep(wait)


def labeled(ds, lcol):  # same filter as audit.py, so indices match the audit's
    ok = lambda l: l is not None and not (isinstance(l, (int, float)) and l < 0)
    keep = [i for i, l in enumerate(ds[lcol]) if ok(l)]
    return ds.select(keep) if len(keep) < len(ds) else ds


def shingles(n):
    n = n[:MAX_CHARS]
    return {n[k:k + 5] for k in range(len(n) - 4)} if len(n) >= 5 else ({n} if n else set())


class NearDup:
    """Max char-5-gram Jaccard of a train text to any sampled test text (LSH candidates, verified)."""

    def __init__(self, te_texts):
        self.lsh = MinHashLSH(threshold=min(THRESHOLDS), num_perm=NUM_PERM)
        self.sh, self.hashes = [], set()
        for k, t in enumerate(te_texts):
            n = norm(t)
            self.hashes.add(xxhash.xxh64_intdigest(n.encode()))
            sh = shingles(n)
            self.sh.append(sh)
            if sh:
                m = MinHash(num_perm=NUM_PERM)
                m.update_batch([x.encode() for x in sh])
                self.lsh.insert(str(k), m)
        self.cache = {}

    def __call__(self, i, text):
        if i in self.cache:
            return self.cache[i]
        n = norm(text)
        if xxhash.xxh64_intdigest(n.encode()) in self.hashes:
            v = 1.0
        else:
            sh, v = shingles(n), 0.0
            if sh:
                m = MinHash(num_perm=NUM_PERM)
                m.update_batch([x.encode() for x in sh])
                for k in self.lsh.query(m):
                    o = self.sh[int(k)]
                    v = max(v, len(sh & o) / len(sh | o))
        self.cache[i] = v
        return v


def mteb_fewshot_sets(labels, keep=None):
    """Train index sets of MTEB's 10 experiments, mirroring _undersample_data.
    keep(i) -> False drops item i from the shot pool (strict variant)."""
    idxs, sets = list(range(len(labels))), []
    for _ in range(N_EXPERIMENTS):
        rs = np.random.RandomState(MTEB_SEED)
        rs.shuffle(idxs)
        cnt, pick = {}, []
        for i in idxs:
            if cnt.get(labels[i], 0) < SAMPLES_PER_LABEL and (keep is None or keep(i)):
                pick.append(i)
                cnt[labels[i]] = cnt.get(labels[i], 0) + 1
        sets.append(pick)
    return sets


def strata_acc(pred, gold, types, train_label_of):
    pred, gold = np.asarray(pred), np.asarray(gold)
    out = {"acc_full": float((pred == gold).mean())}
    clean = np.array([t is None for t in types])
    out["acc_clean"] = float((pred[clean] == gold[clean]).mean()) if clean.any() else None
    for k in ("es", "ec", "ns", "nc"):
        m = np.array([t == k for t in types])
        out[f"acc_{k}"] = float((pred[m] == gold[m]).mean()) if m.any() else None
        out[f"n_{k}"] = int(m.sum())
    # how often the classifier reproduces a train copy's label (es: = gold; ec / nc: another)
    lk = [j for j, t in enumerate(types) if t is not None]
    out["copy_label_rate"] = (float(np.mean([pred[j] in train_label_of[j] for j in lk]))
                              if lk else None)
    out["inflation_pp"] = (100 * (out["acc_full"] - out["acc_clean"])
                           if out["acc_clean"] is not None else None)
    return out


def knn_predict(tr_emb, tr_lab, te_emb):
    sims = te_emb @ tr_emb.T
    return np.asarray(tr_lab)[sims.argmax(1)]


def lr_predict(tr_emb, tr_lab, te_emb, max_iter):
    if len(set(tr_lab)) < 2:
        return np.full(len(te_emb), tr_lab[0])
    clf = LogisticRegression(max_iter=max_iter)
    clf.fit(tr_emb, tr_lab)
    return clf.predict(te_emb)


def probe(name, model):
    hub, cfg, tr, te, tcol, lcol = CATALOG[name]
    aud = json.loads(Path(f"data/hub_audit/{name}.json").read_text())
    t0 = time.time()
    ds_tr = labeled(load_retry(hub, cfg, tr), lcol)
    ds_te = labeled(load_retry(hub, cfg, te), lcol)
    assert len(ds_tr) == aud["n_train"] and len(ds_te) == aud["n_test"], "split sizes differ from audit"
    tr_raw = [str(x) if x is not None else "" for x in ds_tr[tcol]]
    te_raw = [str(x) if x is not None else "" for x in ds_te[tcol]]
    tr_lab, te_lab = list(ds_tr[lcol]), list(ds_te[lcol])
    rng = np.random.default_rng(0)

    # test sample (uniform, so the sample keeps the split's leak fractions)
    te_idx = (np.sort(rng.choice(len(te_raw), MAX_TEST, replace=False))
              if len(te_raw) > MAX_TEST else np.arange(len(te_raw)))
    # every train copy of each sampled leaked test item: all exact copies, the near partner
    tr_hash = {}
    for i, t in enumerate(tr_raw):
        n = norm(t)
        if n:
            tr_hash.setdefault(xxhash.xxh64_intdigest(n.encode()), []).append(i)
    lt, pairs = aud["leak_type"], aud["pairs"]
    types, copies = [], []
    for j in te_idx:
        t = lt.get(str(int(j)))
        types.append(t)
        if t in ("es", "ec"):
            copies.append(tr_hash.get(xxhash.xxh64_intdigest(norm(te_raw[j]).encode()), []))
        elif t in ("ns", "nc"):
            copies.append([pairs[str(int(j))][0]])
        else:
            copies.append([])
    C = sorted({i for c in copies for i in c})
    train_label_of = [{tr_lab[i] for i in c} for c in copies]

    # train sample: all copies + random others up to MAX_TRAIN
    rest = np.setdiff1d(np.arange(len(tr_raw)), np.asarray(C, dtype=int))
    k = max(0, MAX_TRAIN - len(C))
    others = rng.choice(rest, min(k, len(rest)), replace=False) if len(rest) else np.array([], int)
    tr_idx = np.sort(np.concatenate([np.asarray(C, dtype=int), others]).astype(int))
    Cset = set(C)
    dedup_mask = np.array([i not in Cset for i in tr_idx])

    fs_sets = mteb_fewshot_sets(tr_lab)
    nd = NearDup([te_raw[j] for j in te_idx])
    sim = lambda i: nd(i, tr_raw[i])
    strict = {}
    in_tr = set(tr_idx.tolist())
    refill_order = rng.permutation(len(tr_raw))
    for thr in THRESHOLDS:
        base = [i for i in tr_idx.tolist() if sim(i) < thr]
        need = len(tr_idx) - len(base)
        for i in refill_order:
            if need <= 0:
                break
            i = int(i)
            if i not in in_tr and sim(i) < thr:
                base.append(i)
                need -= 1
        strict[thr] = np.sort(np.asarray(base, dtype=int))
    fs_sets_s80 = mteb_fewshot_sets(tr_lab, keep=lambda i: sim(i) < 0.8)
    fs_union = sorted({i for ss in fs_sets + fs_sets_s80 for i in ss})
    extra = set().union(*[set(v.tolist()) for v in strict.values()])

    # embed each distinct raw text once
    texts = {}
    for i in sorted(set(tr_idx.tolist()) | set(fs_union) | extra):
        texts.setdefault(tr_raw[i], None)
    for j in te_idx:
        texts.setdefault(te_raw[j], None)
    uniq = list(texts)
    print(f"[stage] {name}: train={len(tr_raw)} test={len(te_raw)} sample test={len(te_idx)} "
          f"train={len(tr_idx)} copies={len(C)} s80_train={len(strict[0.8])} s50_train={len(strict[0.5])} "
          f"removed80={sum(sim(i) >= 0.8 for i in tr_idx.tolist())} "
          f"removed50={sum(sim(i) >= 0.5 for i in tr_idx.tolist())} fewshot_union={len(fs_union)} embed={len(uniq)}", flush=True)
    emb = model.encode(uniq, batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                       show_progress_bar=False)
    pos = {t: k for k, t in enumerate(uniq)}
    E = lambda txts: emb[[pos[t] for t in txts]]
    te_E, te_y = E([te_raw[j] for j in te_idx]), [te_lab[j] for j in te_idx]
    tr_E, tr_y = E([tr_raw[i] for i in tr_idx]), [tr_lab[i] for i in tr_idx]

    res = {"dataset": name, "hub_id": hub, "config": cfg, "n_train": len(tr_raw), "n_test": len(te_raw),
           "n_test_sample": int(len(te_idx)), "n_train_sample": int(len(tr_idx)), "n_copies": len(C),
           "n_labels": len(set(tr_lab))}
    n_s = len(te_idx)
    for k in ("es", "ec", "ns", "nc"):
        res[f"f_{k}"] = sum(t == k for t in types) / n_s
    res["f_es_split"], res["f_ec_split"] = aud["f_exact_same"], aud["f_exact_conflict"]

    out = {}

    def fewshot(sets):  # MTEB few-shot protocol: mean over 10 experiments
        runs = []
        for st in sets:
            p = lr_predict(E([tr_raw[i] for i in st]), [tr_lab[i] for i in st], te_E, 100)
            r = strata_acc(p, te_y, types, train_label_of)
            ss = set(st)
            r["p_copy_in_train"] = (float(np.mean([bool(set(c) & ss) for c, t in zip(copies, types) if t]))
                                    if any(types) else None)
            runs.append(r)
        return {key: (float(np.mean([r[key] for r in runs if r[key] is not None]))
                      if any(r[key] is not None for r in runs) else None) for key in runs[0]}

    out["fewshot"] = fewshot(fs_sets)
    out["fewshot_s80"] = fewshot(fs_sets_s80)
    out["lr"] = strata_acc(lr_predict(tr_E, tr_y, te_E, 1000), te_y, types, train_label_of)
    out["knn"] = strata_acc(knn_predict(tr_E, tr_y, te_E), te_y, types, train_label_of)
    if dedup_mask.all() or not dedup_mask.any():
        out["lr_dedup"] = out["knn_dedup"] = None
    else:
        dE, dy = tr_E[dedup_mask], [y for y, m in zip(tr_y, dedup_mask) if m]
        out["lr_dedup"] = strata_acc(lr_predict(dE, dy, te_E, 1000), te_y, types, train_label_of)
        out["knn_dedup"] = strata_acc(knn_predict(dE, dy, te_E), te_y, types, train_label_of)
    for thr in THRESHOLDS:
        tg = f"s{int(thr * 100)}"
        ix = strict[thr]
        if len(ix) == 0:
            out[f"lr_{tg}"] = out[f"knn_{tg}"] = None
            continue
        sE, sy = E([tr_raw[i] for i in ix]), [tr_lab[i] for i in ix]
        out[f"lr_{tg}"] = strata_acc(lr_predict(sE, sy, te_E, 1000), te_y, types, train_label_of)
        out[f"knn_{tg}"] = strata_acc(knn_predict(sE, sy, te_E), te_y, types, train_label_of)
        out[f"lr_{tg}"]["n_train"] = out[f"knn_{tg}"]["n_train"] = int(len(ix))
    for full, cf in (("lr", "lr_s80"), ("knn", "knn_s80"), ("fewshot", "fewshot_s80"),
                     ("lr", "lr_s50"), ("knn", "knn_s50")):
        if out.get(cf):
            out[cf]["causal_pp"] = 100 * (out[full]["acc_full"] - out[cf]["acc_full"])
    for p, r in out.items():
        if r is None or r["acc_clean"] is None:
            continue
        r["rule_pp"] = 100 * (res["f_es"] * (1 - r["acc_clean"]) - res["f_ec"] * r["acc_clean"])
    res["protocols"] = out
    res["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    f = lambda v: "NA" if v is None else f"{v:.2f}"
    for p in ("fewshot", "fewshot_s80", "lr", "knn", "lr_dedup", "knn_dedup", "lr_s80", "knn_s80",
              "lr_s50", "knn_s50"):
        r = out.get(p)
        if r is None:
            continue
        print(f"[metric] {name} {p} acc_full={f(r['acc_full'])} acc_clean={f(r['acc_clean'])} "
              f"inflation_pp={f(r['inflation_pp'])} causal_pp={f(r.get('causal_pp'))} rule_pp={f(r.get('rule_pp'))} acc_es={f(r['acc_es'])} "
              f"acc_ec={f(r['acc_ec'])} copy_label_rate={f(r['copy_label_rate'])}", flush=True)
    return res


if __name__ == "__main__":
    lists = json.loads(Path("data/probe_datasets.json").read_text())
    names = sys.argv[1:] or lists["leaking"]
    torch.set_num_threads(10)
    from sentence_transformers import SentenceTransformer
    if not MODEL_DIR.exists():
        SentenceTransformer(ENCODER).save(str(MODEL_DIR))
        shutil.rmtree(CACHE, ignore_errors=True)
    model = SentenceTransformer(str(MODEL_DIR))
    model.max_seq_length = MAX_LEN
    orx.plan(["install", {"phase": "probe", "of": len(names), "unit": "datasets"}])
    run = orx.progress(total=len(names), unit="datasets", phase="probe")
    rows = []
    for d, n in enumerate(names, 1):
        try:
            r = probe(n, model)
            row = {k: v for k, v in r.items() if k != "protocols"}
            for p, pr in r["protocols"].items():
                if pr:
                    for key in ("acc_full", "acc_clean", "inflation_pp", "rule_pp", "acc_es", "acc_ec",
                                "copy_label_rate", "p_copy_in_train", "causal_pp", "n_train"):
                        if key in pr:
                            row[f"{p}_{key}"] = pr[key]
            rows.append(row)
            g = lambda p, k: (None if r["protocols"].get(p) is None or r["protocols"][p].get(k) is None
                              else round(r["protocols"][p][k], 3))
            run.row("datasets", dataset=n, f_es_pct=round(100 * r["f_es"], 2), f_ec_pct=round(100 * r["f_ec"], 2),
                    fewshot_inflation_pp=g("fewshot", "inflation_pp"), lr_inflation_pp=g("lr", "inflation_pp"),
                    knn_inflation_pp=g("knn", "inflation_pp"), lr_rule_pp=g("lr", "rule_pp"),
                    lr_dedup_inflation_pp=g("lr_dedup", "inflation_pp"),
                    lr_s80_inflation_pp=g("lr_s80", "inflation_pp"), lr_s80_causal_pp=g("lr_s80", "causal_pp"),
                    knn_s80_causal_pp=g("knn_s80", "causal_pp"), fewshot_s80_causal_pp=g("fewshot_s80", "causal_pp"))
        except Exception as e:
            print(f"[error] {n}: {type(e).__name__}: {str(e)[:300]}", flush=True)
            rows.append({"dataset": n, "error": f"{type(e).__name__}: {str(e)[:300]}"})
        shutil.rmtree(CACHE, ignore_errors=True)
        run.step(d)
        if d % 10 == 0:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
