"""Table: copy-free scores of the nine (almost) entirely leaked datasets.

Reads results/probe_strict/<dataset>.json (strict near-duplicate removal, run d258fc07)
and writes paper/figures/table_near_total.tex and .csv.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "probe_strict"
OUT = ROOT / "paper" / "figures"

NAMES = [  # (file stem, display name)
    ("dblp", "DBLP"), ("books", "Books"), ("acm", "ACM"), ("reut90", "Reuters-90"),
    ("webkb", "WebKB"), ("yelp_reviews_2l", "Yelp-2L"), ("20ng", "20 Newsgroups"),
    ("mceval8k__amazon-reviews", "MCEval8K Amazon"), ("letz__letz-wot-v1.0", "LETZ-WoT"),
]
PROTOS = ("knn", "lr", "fewshot")

rows = []
for stem, disp in NAMES:
    r = json.loads((RES / f"{stem}.json").read_text(encoding="utf-8"))
    p = r["protocols"]
    row = {"dataset": stem, "name": disp, "f_es": r["f_es"], "f_ec": r["f_ec"]}
    for k in PROTOS:
        row[f"{k}_full"] = 100 * p[k]["acc_full"]
        row[f"{k}_s80"] = 100 * p[f"{k}_s80"]["acc_full"]
        row[f"{k}_causal"] = p[f"{k}_s80"]["causal_pp"]
    rows.append(row)

OUT.mkdir(parents=True, exist_ok=True)
with (OUT / "table_near_total.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\caption{Accuracy (\%) of the nine (almost) entirely leaked datasets with the training copies"
    r" (\emph{with}: a training sample that holds every training copy of the sampled test items, and in all datasets but"
    r" MCEval8K only those copies) and after removing every training item with Jaccard $\geq 0.8$ to a sampled test item"
    r" and refilling to the same size (\emph{without}). Same test sample (2,000 items; 1,000 for MCEval8K) and embeddings in"
    r" both columns. $f_{\mathrm{es}}$ is the share of the test sample.}",
    r"\label{tab:neartotal}",
    r"\begin{tabular}{lr rr rr rr}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{1-NN} & \multicolumn{2}{c}{LR} & \multicolumn{2}{c}{MTEB few-shot} \\",
    r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
    r"Dataset & $f_{\mathrm{es}}$ (\%) & with & without & with & without & with & without \\",
    r"\midrule",
]
for r in rows:
    lines.append(
        f"{r['name']} & {100 * r['f_es']:.1f} & {r['knn_full']:.1f} & {r['knn_s80']:.1f} & "
        f"{r['lr_full']:.1f} & {r['lr_s80']:.1f} & {r['fewshot_full']:.1f} & {r['fewshot_s80']:.1f} \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(OUT / "table_near_total.tex").write_text("\n".join(lines), encoding="utf-8")
for r in rows:
    print(f"{r['name']:18s} f_es={100*r['f_es']:5.1f} knn {r['knn_full']:5.1f}->{r['knn_s80']:5.1f} "
          f"lr {r['lr_full']:5.1f}->{r['lr_s80']:5.1f} fs {r['fewshot_full']:5.1f}->{r['fewshot_s80']:5.1f}")
