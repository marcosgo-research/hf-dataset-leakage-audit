import json, csv, sys
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
# Folder with tasks.json, catalog_full.json, bench_detail.json, overlap_v1/2.json (set MTEB_SCRATCH to override)
S = os.environ.get("MTEB_SCRATCH", str(ROOT / "catalog" / "mteb_versions")) + "/"
OUT = sys.argv[1]
T = {t["name"]: t for t in json.load(open(S + "tasks.json"))}
cat = json.load(open(S + "catalog_full.json"))
A = str(ROOT / "results" / "hub_audit") + "/"
B = json.load(open(S + "bench_detail.json"))
O1 = json.load(open(S + "overlap_v1.json"))
O2 = json.load(open(S + "overlap_v2.json"))

TASK = {  # audited hub id (lower) -> mteb 2.28.2 task that evaluates that dataset
 "mteb/afrisenticlassification": "AfriSentiClassification",
 "mteb/amazonreviewsclassification": "AmazonReviewsClassification",
 "mteb/cataloniatweetclassification": "CataloniaTweetClassification",
 "mteb/cyrillicturkiclangclassification": "CyrillicTurkicLangClassification",
 "mteb/czechproductreviewsentimentclassification": "CzechProductReviewSentimentClassification",
 "mteb/dbpediaclassification": "DBpediaClassification",
 "mteb/dkhateclassification": "DKHateClassification",
 "mteb/dalajclassification": "DalajClassification",
 "mteb/danishpoliticalcommentsclassification": "DanishPoliticalCommentsClassification",
 "mteb/estonianvalenceclassification": "EstonianValenceClassification",
 "mteb/filipinoshopeereviewsclassification": "FilipinoShopeeReviewsClassification",
 "mteb/georeviewclassification": "GeoreviewClassification",
 "mteb/indiclangclassification": "IndicLangClassification",
 "mteb/korsarcasmclassification": "KorSarcasmClassification",
 "mteb/kurdishsentimentclassification": "KurdishSentimentClassification",
 "mteb/mtopdomainclassification": "MTOPDomainClassification",
 "mteb/macedoniantweetsentimentclassification": "MacedonianTweetSentimentClassification",
 "mteb/nepalinewsclassification": "NepaliNewsClassification",
 "mteb/nordiclangclassification": "NordicLangClassification",
 "mteb/norwegianparliamentclassification": "NorwegianParliamentClassification",
 "mteb/nusaparagraphemotionclassification": "NusaParagraphEmotionClassification",
 "mteb/nusax-senti": "NusaX-senti",
 "mteb/odianewsclassification": "OdiaNewsClassification",
 "mteb/pac": "PAC",
 "mteb/polemo2.0-out": "PolEmo2.0-OUT",
 "mteb/slovakmoviereviewsentimentclassification": "SlovakMovieReviewSentimentClassification",
 "mteb/swedishsentimentclassification": "SwedishSentimentClassification",
 "mteb/swissjudgementclassification": "SwissJudgementClassification",
 "mteb/tswananewsclassification": "TswanaNewsClassification",
 "mteb/amazon_counterfactual": "AmazonCounterfactualClassification",
 "mteb/multilingual-sentiment-classification": "MultilingualSentimentClassification",
 "mteb/toxic_conversations_50k": "ToxicConversationsClassification",
 "mteb/tweet_sentiment_extraction": "TweetSentimentExtractionClassification",
}
ORIGINAL_MTEB = {"AmazonCounterfactualClassification", "AmazonReviewsClassification", "MTOPDomainClassification",
                 "ToxicConversationsClassification", "TweetSentimentExtractionClassification"}
PRE_2024_04_19 = {"DKHateClassification", "DalajClassification", "DanishPoliticalCommentsClassification",
                  "EstonianValenceClassification", "MacedonianTweetSentimentClassification", "NordicLangClassification",
                  "NorwegianParliamentClassification", "PolEmo2.0-OUT", "PAC"}
HEAD_STATUS = {
 "mteb/pac": "HEAD data files = PAC.v2 revision 53c98e6a (corrected data), not PAC revision d09e1c9f",
 "mteb/tweet_sentiment_extraction": "HEAD 7261898e = TweetSentimentExtractionClassification.v2 revision (corrected data), not v1 revision d604517c",
 "mteb/amazon_counterfactual": "HEAD data differ from pinned 1f7e6a9d: since the 2025-07-19 upload the HEAD 'test' split is a copy of the (leakage-filtered) validation split; the original test split that mteb evaluates is not at HEAD",
 "mteb/dkhateclassification": "not loaded by any mteb 2.28.2 task (DKHateClassification loads DDSC/dkhate, gated; DKHateClassification.v2 loads mteb/dk_hate); its card names DDSC/dkhate as source and its split sizes 2960/329 match mteb's statistics for DKHateClassification",
}
DATA_IDENTICAL = {"mteb/afrisenticlassification", "mteb/amazonreviewsclassification", "mteb/dalajclassification",
                  "mteb/korsarcasmclassification", "mteb/nordiclangclassification", "mteb/nusax-senti",
                  "mteb/swedishsentimentclassification", "mteb/swissjudgementclassification",
                  "mteb/multilingual-sentiment-classification", "mteb/toxic_conversations_50k"}


def benchmarks_with(task, subset):
    out = []
    for bn, v in B.items():
        t = v["tasks"].get(task)
        if t and (subset in t["hf_subsets"] or t["hf_subsets"] == ["default"]):
            out.append(f"{bn}[{'/'.join(t['eval_splits'])}]")
    return out


def ov(rec, subset, split):
    if not rec or "error" in rec:
        return None
    s = rec["subsets"].get(subset)
    if not s or not isinstance(s.get(split), dict):
        return None
    return s[split]


def fmt(x):
    if x is None:
        return ""
    if x.get("is_train_split"):
        return f"n/a: the evaluated split is the train split itself ({x['n_eval']} rows)"
    return (f"{100*x['f_exact']:.2f}% ({x['exact_same']+x['exact_conflict']}/{x['n_eval_nonempty']}, "
            f"{x['exact_conflict']} with other label; mteb strip-only unique matches {x['strip_match_unique']})")


rows = []
for name, v in sorted(cat.items()):
    hub, cfg = v[0], v[1]
    if not hub.startswith("mteb/"):
        continue
    a = json.load(open(A + name + ".json"))
    task = TASK[hub.lower()]
    t = T[task]
    subset = cfg or "default"
    v2 = t["superseded_by"]
    rec1 = O1.get(task)
    evs = t["eval_splits"]
    if hub.lower() in ("mteb/pac", "mteb/tweet_sentiment_extraction"):
        status = "audited is corrected (.v2 data at Hub HEAD); benchmarks use the legacy task"
    elif hub.lower() == "mteb/amazon_counterfactual":
        status = "legacy task, no corrected version; audited Hub HEAD is not the revision mteb evaluates"
    elif hub.lower() == "mteb/dkhateclassification":
        status = "legacy (mirror of the v1 source DDSC/dkhate); corrected exists"
    elif v2:
        status = "legacy; corrected exists"
    else:
        status = "legacy; no corrected version"
    head = HEAD_STATUS.get(hub.lower(), "HEAD data files identical to the pinned revision" if hub.lower() in DATA_IDENTICAL else "HEAD = pinned revision")
    mv = {}
    for k in ("MTEB(Multilingual, v2.1)", "MTEB(Multilingual, v2)", "MTEB(eng, v2)"):
        inb = [b for b in benchmarks_with(task, subset) if b.startswith(k + "[")]
        mv[k] = ("yes, legacy " + task + " " + inb[0][len(k):]) if inb else "no"
        if v2:
            mv[k] += f"; {v2} not included"
    if rec1 and "error" not in rec1:
        v1_ov = "; ".join(f"{sp}: {fmt(ov(rec1, subset, sp))}" for sp in evs if ov(rec1, subset, sp))
    elif rec1:
        v1_ov = ("not measured: DDSC/dkhate is gated; mteb's own descriptive statistics give samples_in_train = 4 of 329 test rows"
                 if task == "DKHateClassification" else "not measured (" + rec1["error"][:70] + ")")
    else:
        v1_ov = ""
    v2rec = O2.get(v2) if v2 else None
    v2_ov = ""
    if v2rec:
        v2_ov = "; ".join(f"{sp}: {fmt(ov(v2rec, subset, sp))}" for sp in T[v2]["eval_splits"] if ov(v2rec, subset, sp))
    note = []
    if "train" in evs:
        note.append("legacy task evaluates on the TRAIN split (eval_splits=['train']), the split its few-shot examples are drawn from, so the audited train/test overlap is not what it scores")
    if task == "MultilingualSentimentClassification" and subset not in ("eng", "bam", "slk"):
        note.append("this language subset is in no mteb 2.28.2 benchmark (MTEB(Africa, v1) uses eng and bam; MTEB(slk, v1) uses slk)")
    if task == "ToxicConversationsClassification":
        note.append("mteb evaluates a stratified 2048-row subsample of the 50000-row test split (dataset_transform)")
    if task == "SwedishSentimentClassification":
        note.append("the .v2 validation split, also evaluated, still overlaps train (reported in mteb issue #6015)")
    if task == "MacedonianTweetSentimentClassification":
        note.append("the audit dropped the 508 test rows (4676 train rows) with label -1 as unlabeled; mteb treats -1 as a third class and evaluates all 1139 test rows")
    if task == "AmazonCounterfactualClassification":
        note.append("audit figures (HEAD) describe a copy of the validation split; overlap of the test split mteb evaluates is in overlap_legacy_task_as_mteb_loads_it")
    rows.append({
        "audited_dataset": name, "hub_id": hub, "config": cfg or "",
        "audit_n_test": a["n_test"], "audit_f_exact_same": round(a["f_exact_same"], 4),
        "audit_f_exact_conflict": round(a["f_exact_conflict"], 4), "audit_any_leak_frac": round(a["any_leak_frac"], 4),
        "mteb_task": task, "mteb_task_path": t["path"], "mteb_task_revision": t["revision"],
        "mteb_eval_splits": "/".join(evs), "mteb_train_split": t["train_split"],
        "mteb_samples_per_label": t["samples_per_label"], "mteb_n_experiments": t["n_experiments"],
        "origin": "original MTEB (Muennighoff et al. 2023)" if task in ORIGINAL_MTEB else
                  ("added after original MTEB (MMTEB expansion); in mteb before 2024-04-19" if task in PRE_2024_04_19 else
                   "added after original MTEB (MMTEB expansion); added after 2024-04-19"),
        "audited_hub_head_vs_mteb_revision": head,
        "version_status": status,
        "corrected_task": v2 or "",
        "corrected_task_path@revision": (T[v2]["path"] + "@" + T[v2]["revision"]) if v2 else "",
        "in_MTEB(Multilingual, v2.1)": mv["MTEB(Multilingual, v2.1)"],
        "in_MTEB(Multilingual, v2)": mv["MTEB(Multilingual, v2)"],
        "in_MTEB(eng, v2)": mv["MTEB(eng, v2)"],
        "all_benchmarks_with_this_config": "; ".join(benchmarks_with(task, subset)),
        "overlap_legacy_task_as_mteb_loads_it": v1_ov,
        "overlap_corrected_task_as_mteb_loads_it": v2_ov,
        "notes": " | ".join(note),
    })
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows")
