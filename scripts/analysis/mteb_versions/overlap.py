"""Load each mteb task exactly as mteb 2.28.2 does (pinned revision + dataset_transform) and count
eval-split texts that also occur in the train split, under the audit's norm() and under mteb's own
strip()-only comparison."""
import json, os, re, sys, time, unicodedata, traceback
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "mteb_check", "hf"))
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import mteb

_punct = re.compile(r"[^\w\s]")
_ws = re.compile(r"\s+")
def norm(t):  # identical to audit.py / rescore.py
    t = unicodedata.normalize("NFKC", t if isinstance(t, str) else "").lower()
    t = re.sub(r"<br\s*/?>", " ", t)
    t = _punct.sub(" ", t)
    return _ws.sub(" ", t).strip()

names = sys.argv[1].split(",")
out_path = sys.argv[2]
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
for name in names:
    if name in res and "error" not in res[name]:
        continue
    t0 = time.time()
    try:
        task = mteb.get_task(name)
        task.load_data()
        ds_all = task.dataset
        tr_split = task.train_split
        tcol, lcol = task.input_column_name, task.label_column_name
        subsets = task.hf_subsets
        rec = {"path": task.metadata.dataset["path"], "revision": task.metadata.dataset["revision"],
               "eval_splits": task.metadata.eval_splits, "train_split": tr_split,
               "samples_per_label": task.samples_per_label, "subsets": {}}
        for s in subsets:
            if s == "default" and s not in ds_all:
                ds = ds_all
            else:
                if s not in ds_all:
                    continue
                ds = ds_all[s]
            tr = ds[tr_split]
            tr_txt = [norm(x) for x in tr[tcol]]
            tr_raw = set(x.strip() for x in tr[tcol] if isinstance(x, str))
            tr_lab = tr[lcol]
            h = {}
            for t, l in zip(tr_txt, tr_lab):
                if t:
                    h.setdefault(t, set()).add(l)
            srec = {"n_train": len(tr_txt)}
            for sp in task.metadata.eval_splits:
                if sp not in ds:
                    srec[sp] = "missing"; continue
                ev = ds[sp]
                ev_txt = [norm(x) for x in ev[tcol]]
                ev_lab = ev[lcol]
                n_empty = sum(1 for t in ev_txt if not t)
                n = len(ev_txt) - n_empty
                same = conf = 0
                for t, l in zip(ev_txt, ev_lab):
                    if t and t in h:
                        if l in h[t]:
                            same += 1
                        else:
                            conf += 1
                raw = sum(1 for x in ev[tcol] if isinstance(x, str) and x.strip() in tr_raw)
                uniq_raw = len(set(x.strip() for x in ev[tcol] if isinstance(x, str)) & tr_raw)
                srec[sp] = {"n_eval": len(ev_txt), "n_empty_norm": n_empty, "n_eval_nonempty": n,
                            "exact_same": same, "exact_conflict": conf,
                            "f_exact": (same + conf) / max(1, n), "f_exact_same": same / max(1, n),
                            "f_exact_conflict": conf / max(1, n),
                            "strip_match_rows": raw, "strip_match_unique": uniq_raw,
                            "is_train_split": sp == tr_split}
            rec["subsets"][s] = srec
        rec["seconds"] = round(time.time() - t0, 1)
        res[name] = rec
        print(name, "ok", rec["seconds"], {s: {sp: (v[sp]["f_exact"] if isinstance(v.get(sp), dict) else v.get(sp)) for sp in task.metadata.eval_splits} for s, v in list(rec["subsets"].items())[:13]}, flush=True)
    except Exception as e:
        res[name] = {"error": repr(e)[:500], "tb": traceback.format_exc()[-1500:]}
        print(name, "ERROR", repr(e)[:300], flush=True)
    json.dump(res, open(out_path, "w"), indent=1, default=str)
