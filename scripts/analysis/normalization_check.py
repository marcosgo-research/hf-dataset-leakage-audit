"""Check the audit's text normalization on scripts with combining marks.

The audit (audit.py on branch orx/hub-scale-audit-300-datasets) normalizes with NFKC, lowercase,
<br> removal, then replaces every char matched by [^\\w\\s] with a space. Python's \\w does not
match combining marks (Unicode categories Mn, Mc, Me), so Indic vowel signs and viramas, Thai/Lao
vowels and tone marks, Arabic harakat, Hebrew niqqud... become spaces: Hindi "की", "के", "का" all
normalize to "क". This script measures how much of the audit's EXACT tier depends on that.

Fixed normalization (`norm_fixed`): identical to the audit's, except that a combining mark is kept
when it is attached to a kept character (a \\w char or a kept mark). Marks attached to a removed
symbol (e.g. VARIATION SELECTOR-16 after an emoji) or standing alone after a space are removed, as
before. Each text that is equal to another under norm_fixed is also equal under the audit's norm, so
the fixed exact matches are a subset of the old ones; only losses are possible.

Subcommands
  screen [names...]   stream the test split of each dataset (all 306 by default), apply the audit's
                      label filter, and measure scripts and combining marks on the actual texts.
                      -> results/normalization_check/screen/<name>.json, screen.csv
  check  names...     load train and test exactly as the audit did (non-streaming load_dataset,
                      same label filter), recompute exact leaks under the old and the fixed
                      normalization, verify the old ones against the audit's stored leak types, and
                      give the 5-gram Jaccard (fixed normalization) of every lost exact pair.
                      -> results/normalization_check/<name>.json
  summarize           -> results/normalization_check/summary.csv (+ pooled effects on stdout)

usage: uv run --locked python -X utf8 scripts/analysis/normalization_check.py screen
       uv run --locked python -X utf8 scripts/analysis/normalization_check.py check <name> ...
       uv run --locked python -X utf8 scripts/analysis/normalization_check.py summarize
Options: --audit-dir DIR (per-dataset audit JSONs, default
results/hub_audit, else data/hub_audit), --workers N (default 3).
"""
import argparse, csv, json, os, re, shutil, sys, tempfile, time, unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "normalization_check"
AUDIT_DIRS = [ROOT / "results" / "hub_audit", ROOT / "data" / "hub_audit"]
MAX_CHARS, SHINGLE = 20000, 5  # as in audit.py

# ---------------------------------------------------------------- normalizations
_ws = re.compile(r"\s+")
_punct = re.compile(r"[^\w\s]")


def norm_old(t) -> str:  # verbatim from audit.py
    t = unicodedata.normalize("NFKC", t if isinstance(t, str) else "").lower()
    t = re.sub(r"<br\s*/?>", " ", t)
    t = _punct.sub(" ", t)
    return _ws.sub(" ", t).strip()


def _ranges(pred):
    out, start, prev = [], None, None
    for cp in range(0x110000):
        if pred(cp):
            if start is None:
                start = cp
            prev = cp
        elif start is not None:
            out.append((start, prev)); start = None
    if start is not None:
        out.append((start, prev))
    return "".join(f"\\U{a:08x}" if a == b else f"\\U{a:08x}-\\U{b:08x}" for a, b in out)


_M = _ranges(lambda cp: unicodedata.category(chr(cp)).startswith("M"))
_is_mark = re.compile(f"[{_M}]")
# removed: a char that is neither \w, whitespace nor a mark, with the marks attached to it;
# or marks that follow whitespace / start of text (no base to attach to)
_drop_fixed = re.compile(rf"[^\w\s{_M}][{_M}]*|(?<!\S)[{_M}]+")


def norm_fixed(t) -> str:
    t = unicodedata.normalize("NFKC", t if isinstance(t, str) else "").lower()
    t = re.sub(r"<br\s*/?>", " ", t)
    t = _drop_fixed.sub(" ", t)
    return _ws.sub(" ", t).strip()


# Optional diacritics: generic combining accents (U+0300-036F: Cyrillic stress marks, the dot that
# Python's lower() adds to Turkish "İ" -> "i̇"), Arabic harakat and Quranic marks, Hebrew points.
# Used only to classify lost matches: a pair equal once these are deleted is the same text written
# with or without optional vowel points / accents; vowel signs, viramas and nuktas are not optional.
_OPT = re.compile("[̀-ͯؐ-ًؚ-ٰٟۖ-ۜ۟-ۤۧۨ"
                  "۪-ۭ֑-ׇֽֿׁׂׅׄ]")


def norm_lenient(t) -> str:
    t = unicodedata.normalize("NFKC", t if isinstance(t, str) else "").lower()
    return norm_fixed(_OPT.sub("", t))


def norm_raw(t) -> str:  # NFKC + lowercase + whitespace collapse only
    t = unicodedata.normalize("NFKC", t if isinstance(t, str) else "").lower()
    return _ws.sub(" ", t).strip()


def shingles(t: str) -> set:  # as in audit.py
    t = t[:MAX_CHARS]
    if len(t) <= SHINGLE:
        return {t}
    return {t[i:i + SHINGLE] for i in range(len(t) - SHINGLE + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def near_search(tr_txt, te_txt, skip):
    """The audit's near-duplicate tier (MinHash LSH, 128 perms, seed 1, then true Jaccard >= 0.8)."""
    from datasketch import MinHash, MinHashLSH

    def minhash(sh):
        m = MinHash(num_perm=128, seed=1)
        m.update_batch([s.encode() for s in sh])
        return m
    tr_txt = [t[:MAX_CHARS] for t in tr_txt]
    te_txt = [t[:MAX_CHARS] for t in te_txt]
    lsh, uniq = MinHashLSH(threshold=0.8, num_perm=128), {}
    for i, t in enumerate(tr_txt):
        if t:
            uniq.setdefault(t, i)
    for t, i in uniq.items():
        lsh.insert(i, minhash(shingles(t)), check_duplication=False)
    near = {}
    for j, t in enumerate(te_txt):
        if j in skip or not t:
            continue
        sh = shingles(t)
        best, bi = 0.0, None
        for i in lsh.query(minhash(sh)):
            s = jaccard(sh, shingles(tr_txt[i]))
            if s > best:
                best, bi = s, i
        if best >= 0.8:
            near[j] = (bi, best)
    return near


_script_cache = {}


def script_of(c: str) -> str:
    s = _script_cache.get(c)
    if s is None:
        name = unicodedata.name(c, "UNKNOWN")
        w = name.split()[0]
        s = {"CJK": "HAN", "HIRAGANA": "KANA", "KATAKANA": "KANA", "KATAKANA-HIRAGANA": "KANA"}.get(w, w)
        if w in ("COMBINING", "VARIATION", "MODIFIER", "UNKNOWN"):
            s = "GENERIC"
        _script_cache[c] = s
    return s


# ---------------------------------------------------------------- catalog / audit
def catalog():
    cat = {k: tuple(v) for k, v in json.loads((ROOT / "data" / "dataset_catalog.json").read_text()).items()}
    cat.update({  # the 6 benchmarks hard-coded in audit.py
        "imdb": ("stanfordnlp/imdb", None, "train", "test", "text", "label"),
        "ag_news": ("fancyzhx/ag_news", None, "train", "test", "text", "label"),
        "sst2": ("stanfordnlp/sst2", None, "train", "validation", "sentence", "label"),
        "rotten_tomatoes": ("cornell-movie-review-data/rotten_tomatoes", None, "train", "test", "text", "label"),
        "emotion": ("dair-ai/emotion", "split", "train", "test", "text", "label"),
        "tweet_eval_sent": ("cardiffnlp/tweet_eval", "sentiment", "train", "test", "text", "label"),
    })
    return cat


def audit_dir(arg):
    for d in ([Path(arg)] if arg else AUDIT_DIRS):
        if (d / "summary.json").exists():
            return d
    raise FileNotFoundError("no audit directory with summary.json")


def ok_label(l):  # verbatim rule from audit.py
    return l is not None and not (isinstance(l, (int, float)) and l < 0)


def _hf_setup():
    import huggingface_hub.file_download as _fd
    _fd.are_symlinks_supported = lambda *a, **k: False  # as in audit.py (Windows, WinError 448)


def load_retry(hub, cfg, split, streaming=False, tries=6):
    from datasets import load_dataset
    for k in range(tries):
        try:
            return load_dataset(hub, cfg, split=split, streaming=streaming)
        except Exception as e:
            if k == tries - 1:
                raise
            wait = 15 * 2 ** k
            print(f"[retry] {hub}:{split} {type(e).__name__}; retrying in {wait}s", flush=True)
            time.sleep(wait)


# ---------------------------------------------------------------- screen
def screen(name, spec, adir):
    hub, cfg, tr, te, tcol, lcol = spec
    t0 = time.time()
    aud = json.loads((adir / f"{name}.json").read_text(encoding="utf-8"))
    exact_idx = {int(j) for j, v in aud.get("leak_type", {}).items() if v in ("es", "ec")}
    texts = None
    for attempt in range(4):
        try:
            ds = load_retry(hub, cfg, te, streaming=True).select_columns([tcol, lcol])
            texts = [r[tcol] for r in ds if ok_label(r[lcol])]
            mode = "streaming"
            break
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"[retry-stream] {name}: {err}", flush=True)
            time.sleep(20 * (attempt + 1))
    if texts is None:  # fall back to a full load in a private cache
        ds = load_retry(hub, cfg, te)
        texts = [x for x, l in zip(ds[tcol], ds[lcol]) if ok_label(l)]
        mode = "full"
    chars, marks_kept = Counter(), Counter()
    n_changed, changed_idx = 0, set()
    for j, x in enumerate(texts):
        o, f = norm_old(x), norm_fixed(x)
        chars.update(f.replace(" ", ""))
        if o != f:
            n_changed += 1
            changed_idx.add(j)
    letters, scripts, n_marks, n_kept = 0, Counter(), 0, 0
    mark_scripts = Counter()
    for c, n in chars.items():
        n_kept += n
        cat = unicodedata.category(c)
        if cat[0] == "L":
            letters += n
            scripts[script_of(c)] += n
        elif cat[0] == "M":
            n_marks += n
            mark_scripts[script_of(c)] += n
            marks_kept[f"U+{ord(c):04X} {unicodedata.name(c, '?')}"] += n
    dom, dom_n = (scripts.most_common(1)[0] if scripts else ("NONE", 0))
    aligned = len(texts) == aud["n_test"]
    res = {
        "dataset": name, "hub_id": hub, "mode": mode, "n_test": len(texts), "n_test_audit": aud["n_test"],
        "dominant_script": dom, "dominant_script_share": dom_n / max(1, letters),
        "scripts": {k: round(v / max(1, letters), 4) for k, v in scripts.most_common(6)},
        # marks the old normalization turns into spaces, as a share of the characters the fixed one keeps
        "mark_share": n_marks / max(1, n_kept),
        "mark_scripts": dict(mark_scripts.most_common(4)),
        "top_marks": dict(marks_kept.most_common(8)),
        "text_changed_share": n_changed / max(1, len(texts)),
        "n_exact_old": len(exact_idx),
        "exact_changed_share": (len(exact_idx & changed_idx) / len(exact_idx)) if (aligned and exact_idx) else None,
        "exact_leak_audit": aud["exact_leak"], "any_leak_frac_audit": aud["any_leak_frac"],
        "seconds": round(time.time() - t0, 1),
    }
    d = OUT / "screen"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[screen] {name} script={dom} mark_share={res['mark_share']:.4f} "
          f"changed={res['text_changed_share']:.3f} n={len(texts)}/{aud['n_test']} {res['seconds']}s", flush=True)
    return res


# ---------------------------------------------------------------- check
def check(name, spec, adir, near=False):
    hub, cfg, tr, te, tcol, lcol = spec
    t0 = time.time()
    aud = json.loads((adir / f"{name}.json").read_text(encoding="utf-8"))
    ds_tr, ds_te = load_retry(hub, cfg, tr), load_retry(hub, cfg, te)
    keep_tr = [i for i, l in enumerate(ds_tr[lcol]) if ok_label(l)]
    keep_te = [i for i, l in enumerate(ds_te[lcol]) if ok_label(l)]
    if len(keep_tr) < len(ds_tr): ds_tr = ds_tr.select(keep_tr)
    if len(keep_te) < len(ds_te): ds_te = ds_te.select(keep_te)
    tr_raw, te_raw = ds_tr[tcol], ds_te[tcol]
    tr_lab, te_lab = ds_tr[lcol], ds_te[lcol]
    n_tr, n_te = len(tr_raw), len(te_raw)
    print(f"[stage] {name}: loaded train={n_tr} test={n_te}", flush=True)

    def index(txt):
        h = {}
        for i, t in enumerate(txt):
            if t:
                h.setdefault(t, []).append(i)
        return h

    def exact(tr_txt, te_txt):
        h = index(tr_txt)
        return {j: h[t] for j, t in enumerate(te_txt) if t and t in h}

    def types(ex):
        return {j: ("es" if any(tr_lab[i] == te_lab[j] for i in idx) else "ec") for j, idx in ex.items()}

    tr_o, te_o = [norm_old(x) for x in tr_raw], [norm_old(x) for x in te_raw]
    ex_o = exact(tr_o, te_o); ty_o = types(ex_o)
    del tr_o
    tr_f, te_f = [norm_fixed(x) for x in tr_raw], [norm_fixed(x) for x in te_raw]
    ex_f = exact(tr_f, te_f); ty_f = types(ex_f)
    tr_r, te_r = [norm_raw(x) for x in tr_raw], [norm_raw(x) for x in te_raw]

    # the old exact tier must reproduce the audit's stored leak types exactly
    stored = {int(j): v for j, v in aud["leak_type"].items() if v in ("es", "ec")}
    reproduced = stored == ty_o and n_te == aud["n_test"] and n_tr == aud["n_train"]
    assert set(ex_f) <= set(ex_o), "fixed matches must be a subset of the old ones"

    lost = sorted(set(ex_o) - set(ex_f))
    trans = Counter(f"{ty_o[j]}->{ty_f.get(j, 'none')}" for j in ex_o)
    raw_ident_old = sum(any(tr_r[i] == te_r[j] for i in idx) for j, idx in ex_o.items())
    raw_ident_lost = sum(any(tr_r[i] == te_r[j] for i in ex_o[j]) for j in lost)
    # lost pairs: best 5-gram Jaccard (fixed normalization) to any of the old copies (up to 200)
    lost_info, examples, lost_optional = {}, [], 0
    for j in lost:
        sh = shingles(te_f[j][:MAX_CHARS])
        best, bi = -1.0, None
        for i in ex_o[j][:200]:
            s = jaccard(sh, shingles(tr_f[i][:MAX_CHARS]))
            if s > best:
                best, bi = s, i
        lost_info[j] = (bi, best, int(tr_lab[bi] == te_lab[j]))
        tl = norm_lenient(te_raw[j])
        lost_optional += any(norm_lenient(tr_raw[i]) == tl for i in ex_o[j][:200])
        if len(examples) < 12:
            examples.append({"test_idx": j, "train_idx": bi, "test": str(te_raw[j])[:200], "train": str(tr_raw[bi])[:200],
                             "old_norm": te_o[j][:200], "jaccard_fixed": round(best, 3),
                             "test_label": te_lab[j], "train_label": tr_lab[bi]})
    jl = [v[1] for v in lost_info.values()]
    n_lost08 = sum(s >= 0.8 for s in jl)
    n_lost08_same = sum(1 for (_, s, a) in lost_info.values() if s >= 0.8 and a)
    cnt = lambda ty, k: sum(1 for v in ty.values() if v == k)
    near_items = {int(j) for j, v in aud["leak_type"].items() if v in ("ns", "nc")}
    any_old = len(set(ex_o) | near_items)
    res = {
        "dataset": name, "hub_id": hub, "config": cfg, "n_train": n_tr, "n_test": n_te,
        "old_reproduces_audit": reproduced,
        "n_es_old": cnt(ty_o, "es"), "n_ec_old": cnt(ty_o, "ec"),
        "n_es_fixed": cnt(ty_f, "es"), "n_ec_fixed": cnt(ty_f, "ec"),
        "f_es_old": cnt(ty_o, "es") / n_te, "f_ec_old": cnt(ty_o, "ec") / n_te,
        "f_es_fixed": cnt(ty_f, "es") / n_te, "f_ec_fixed": cnt(ty_f, "ec") / n_te,
        "f_es_audit": aud["f_exact_same"], "f_ec_audit": aud["f_exact_conflict"],
        "f_ns_audit": aud["f_near_same"], "f_nc_audit": aud["f_near_conflict"],
        "any_leak_frac_audit": aud["any_leak_frac"],
        "n_exact_old": len(ex_o), "n_exact_fixed": len(ex_f), "n_lost": len(lost),
        "lost_share": len(lost) / max(1, len(ex_o)),
        "transitions": dict(trans),
        "n_lost_jacc_ge_0.8": n_lost08, "n_lost_jacc_ge_0.8_same_label": n_lost08_same,
        # lost pairs that differ only in optional diacritics (equal under norm_lenient)
        "n_lost_optional_diacritics_only": lost_optional,
        "lost_jaccard_quantiles": ({q: round(sorted(jl)[min(len(jl) - 1, int(q * len(jl)))], 3)
                                   for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if jl else {}),
        "raw_identical_share_old": raw_ident_old / max(1, len(ex_o)),
        "raw_identical_share_lost": raw_ident_lost / max(1, len(lost)),
        # leak rate if the lost items below 0.8 drop out (the near tier itself is not rerun)
        "any_leak_frac_est": (any_old - (len(lost) - n_lost08)) / n_te,
        "any_leak_frac_old_recomputed": any_old / n_te,
        "examples": examples,
        "lost": {str(j): [int(i), round(float(s), 3), a] for j, (i, s, a) in lost_info.items()},
    }
    if near:  # rerun the near tier under both normalizations; the old one must match the audit
        stored_near = {int(j): v for j, v in aud["leak_type"].items() if v in ("ns", "nc")}
        nt = lambda nr: {j: ("ns" if tr_lab[i] == te_lab[j] else "nc") for j, (i, _) in nr.items()}
        nr_o = nt(near_search([norm_old(x) for x in tr_raw], te_o, set(ex_o)))
        nr_f = nt(near_search(tr_f, te_f, set(ex_f)))
        leak_f = {**nr_f, **ty_f}
        res.update({
            "near_old_reproduces_audit": nr_o == stored_near,
            "n_near_old_recomputed": len(nr_o), "n_near_audit": len(stored_near),
            "n_ns_fixed": cnt(nr_f, "ns"), "n_nc_fixed": cnt(nr_f, "nc"),
            "f_ns_fixed": cnt(nr_f, "ns") / n_te, "f_nc_fixed": cnt(nr_f, "nc") / n_te,
            "any_leak_frac_fixed": len(leak_f) / n_te,
            "fixed_types_of_lost": dict(Counter(leak_f.get(j, "none") for j in lost)),
            "leak_type_fixed": {str(j): v for j, v in sorted(leak_f.items())},
        })
    res["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[check] {name} reproduced={reproduced} exact {len(ex_o)}->{len(ex_f)} lost={len(lost)} "
          f"(J>=0.8: {n_lost08}) es {res['f_es_old']:.4f}->{res['f_es_fixed']:.4f} "
          f"ec {res['f_ec_old']:.4f}->{res['f_ec_fixed']:.4f} {res['seconds']}s", flush=True)
    return res


# ---------------------------------------------------------------- driver
def _work(args):
    """One dataset in a fresh process with its own HF cache, deleted afterwards (disk is small)."""
    cmd, name, spec, adir, cache_root, near = args
    cache = Path(cache_root, f"{name}_{os.getpid()}")
    os.environ["HF_HOME"] = str(cache)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        _hf_setup()
        if cmd == "screen":
            return name, screen(name, spec, Path(adir)), None
        return name, check(name, spec, Path(adir), near), None
    except Exception as e:
        return name, None, f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        shutil.rmtree(cache, ignore_errors=True)


# Affected = letters mainly in a script whose combining marks the old normalization turns into spaces
# (dominant script of the test letters), or combining marks >= 1% of the kept characters (code-mixed
# Dravidian/Hinglish sets, Yoruba tone marks...). Brahmic and Southeast Asian scripts write their
# vowels as marks (25-43% of characters here); Arabic and Hebrew marks are optional vowel points.
MARK_SCRIPTS = {"DEVANAGARI", "BENGALI", "TAMIL", "TELUGU", "MALAYALAM", "KANNADA", "GUJARATI", "GURMUKHI",
                "ORIYA", "SINHALA", "THAI", "LAO", "KHMER", "MYANMAR", "TIBETAN"}
POINT_SCRIPTS = {"ARABIC", "HEBREW", "SYRIAC", "THAANA"}
AFFECTED_MARK_SHARE = 0.01


def group_of(s):
    if not s:
        return ""
    if s["dominant_script"] in MARK_SCRIPTS:
        return "vowel-sign script"
    if s["dominant_script"] in POINT_SCRIPTS:
        return "vowel-point script"
    return "marks>=1%" if s["mark_share"] >= AFFECTED_MARK_SHARE else ""


def pooled(rows, key):
    a = [r[key] for r in rows]
    m = [r[key] for r in rows if r["mteb"]]
    lk = sorted(x for x in a if x > 0)
    med = lambda v: (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2 if v else None
    return {"leak_any": sum(x > 0 for x in a), "gt_1pct": sum(x > 0.01 for x in a),
            "ge_5pct": sum(x >= 0.05 for x in a), "ge_10pct": sum(x >= 0.10 for x in a),
            "ge_50pct": sum(x >= 0.50 for x in a), "mteb_leak_any": sum(x > 0 for x in m),
            "mteb_gt_1pct": sum(x > 0.01 for x in m), "mteb_ge_5pct": sum(x >= 0.05 for x in m),
            "mteb_ge_10pct": sum(x >= 0.10 for x in m), "median_all": med(sorted(a)), "median_leaking": med(lk)}


def summarize(adir):
    summ = {r["dataset"]: r for r in json.loads((adir / "summary.json").read_text(encoding="utf-8"))}
    scr = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (OUT / "screen").glob("*.json")}
    chk = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*.json") if p.stem != "pooled"}
    cols = ["dataset", "hub_id", "mteb", "group", "dominant_script", "dominant_script_share", "mark_share",
            "text_changed_share", "checked", "near_rerun", "old_reproduces_audit", "near_old_reproduces_audit",
            "n_train", "n_test", "f_es_old", "f_ec_old", "f_es_fixed", "f_ec_fixed", "f_ns_old", "f_nc_old",
            "f_ns_fixed", "f_nc_fixed", "n_exact_old", "n_exact_fixed", "n_lost", "lost_share",
            "n_lost_jacc_ge_0.8", "n_lost_optional_diacritics_only", "raw_identical_share_old", "raw_identical_share_lost",
            "any_leak_frac_audit", "any_leak_frac_fixed", "d_exact_pp", "d_any_pp"]
    rows = []
    for n, a in sorted(summ.items()):
        s, c = scr.get(n, {}), chk.get(n)
        r = {"dataset": n, "hub_id": a["hub_id"], "mteb": a["hub_id"].lower().startswith("mteb/"),
             "group": group_of(s), "dominant_script": s.get("dominant_script"),
             "dominant_script_share": s.get("dominant_script_share"), "mark_share": s.get("mark_share"),
             "text_changed_share": s.get("text_changed_share"), "checked": c is not None,
             "near_rerun": bool(c and "any_leak_frac_fixed" in c), "n_train": a["n_train"], "n_test": a["n_test"],
             "f_es_old": a["f_exact_same"], "f_ec_old": a["f_exact_conflict"], "f_ns_old": a["f_near_same"],
             "f_nc_old": a["f_near_conflict"], "n_exact_old": a["exact_leak"], "any_leak_frac_audit": a["any_leak_frac"],
             # defaults for datasets not rechecked (or exact-only rechecks): the audit's own values
             "f_es_fixed": a["f_exact_same"], "f_ec_fixed": a["f_exact_conflict"], "f_ns_fixed": a["f_near_same"],
             "f_nc_fixed": a["f_near_conflict"], "n_exact_fixed": a["exact_leak"], "n_lost": 0,
             "any_leak_frac_fixed": a["any_leak_frac"]}
        if c:
            r.update({k: c[k] for k in cols if k in c and k not in ("dataset", "hub_id", "n_train", "n_test")})
            if "any_leak_frac_fixed" not in c:  # exact-only recheck: lost items below 0.8 leave the leak count,
                r["any_leak_frac_fixed"] = c["any_leak_frac_est"]  # those at >= 0.8 join the near tier
                same = c["n_lost_jacc_ge_0.8_same_label"]
                r["f_ns_fixed"] = a["f_near_same"] + same / a["n_test"]
                r["f_nc_fixed"] = a["f_near_conflict"] + (c["n_lost_jacc_ge_0.8"] - same) / a["n_test"]
        r["d_exact_pp"] = 100 * (r["f_es_fixed"] + r["f_ec_fixed"] - r["f_es_old"] - r["f_ec_old"])
        r["d_any_pp"] = 100 * (r["any_leak_frac_fixed"] - r["any_leak_frac_audit"])
        rows.append(r)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    tot = lambda key: sum(r[key] * r["n_test"] for r in rows)
    comp = {}
    for tag in ("old", "fixed"):
        c4 = {k: tot(f"f_{k}_{tag}") for k in ("es", "ec", "ns", "nc")}
        comp[tag] = {k: v / sum(c4.values()) for k, v in c4.items()} | {"n_leaked_items": round(sum(c4.values()))}
    out = {"audit": pooled(rows, "any_leak_frac_audit"), "fixed": pooled(rows, "any_leak_frac_fixed"),
           "composition": comp, "n_affected": sum(bool(r["group"]) for r in rows),
           "n_checked": sum(r["checked"] for r in rows),
           "n_exact_change_gt_1pp": sum(abs(r["d_exact_pp"]) > 1 for r in rows),
           "n_any_change_gt_1pp": sum(abs(r["d_any_pp"]) > 1 for r in rows)}
    (OUT / "pooled.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["screen", "check", "summarize"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--audit-dir")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cache-root", default=str(Path(tempfile.gettempdir(), "normcheck_hf")))
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--near", action="store_true", help="check: also rerun the near-duplicate tier")
    ap.add_argument("--affected", action="store_true", help="check: every dataset the screen marks as affected")
    a = ap.parse_args()
    adir = audit_dir(a.audit_dir)
    if a.cmd == "summarize":
        summarize(adir)
        return
    cat = catalog()
    names = a.names or sorted(p.stem for p in adir.glob("*.json") if p.stem != "summary")
    if a.affected:
        names = [n for n in names
                 if group_of(json.loads((OUT / "screen" / f"{n}.json").read_text(encoding="utf-8")))]
    if a.skip_done:
        d = OUT / "screen" if a.cmd == "screen" else OUT
        names = [n for n in names if not (d / f"{n}.json").exists()]
    import multiprocessing as mp
    errs = {}
    jobs = [(a.cmd, n, cat[n], str(adir), a.cache_root, a.near) for n in names]
    with mp.Pool(a.workers, maxtasksperchild=1) as pool:
        for n, res, err in pool.imap_unordered(_work, jobs):
            if err:
                errs[n] = err
                print(f"[error] {n}: {err}", flush=True)
    if errs:
        (OUT / f"errors_{a.cmd}.json").write_text(json.dumps(errs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
