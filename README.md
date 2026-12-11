# Leak Rate Is Not Inflation

**A full-corpus audit of train/test leakage in 306 Hugging Face text-classification datasets**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25078669.svg)](https://doi.org/10.5281/zenodo.25078669)

Marcos Elías Gómez Osorio · December 2026 · [Paper (PDF)](paper.pdf) · Zenodo: [`10.5281/zenodo.25078669`](https://doi.org/10.5281/zenodo.25078669)

## Summary

In one copy of 20 Newsgroups on the Hugging Face Hub, every non-empty test text also appears in the
training split. This study audits 306 text-classification datasets from the Hub (1.6 million test texts
against 11.8 million training texts) with exact hashing and MinHash near-duplicate search.

- **240** datasets leak at least one test item into training, and **49** leak more than 10% of their test split.
- **36 of the 90** MTEB classification configurations leak more than 1%. **17** of those belong to
  MTEB's current default benchmarks.
- The leak rate is a poor guide to how much a score changes. It explains 11% of the variance of the
  accuracy gap. A rule that types each leak by label agreement explains 78–79% of it:

  Δ ≈ m · [ f_es · (1 − a_clean) − f_ec · a_clean ]

  where `f_es` / `f_ec` are the shares of test items with an exact training copy of the same / another
  label, and `m` depends on the classifier.
- Recommendation: report `f_es`, `f_ec` and the clean-part accuracy alongside any score.

## Repository layout

| Path | What it is |
|---|---|
| `paper.tex`, `paper.pdf`, `paper/figures/` | The paper, its LaTeX source and figures (compile from the repository root) |
| `catalog/dataset_catalog.json`, `catalog/dataset_catalog_meta.csv` | The audited catalog: Hub id, configuration, splits, text and label columns |
| `catalog/mteb_versions/` | Mapping of MTEB configurations to mteb 2.28.2 tasks, revisions and benchmarks |
| `scripts/audit/hub_audit.py` | The full-corpus audit (exact + MinHash near-duplicate search) |
| `audit.py` | Pilot audit of six benchmark datasets |
| `rescore.py` | Embedding probe and copy-free retraining |
| `scripts/causal/` | The two retraining experiments (TF-IDF + SVM, BERT-mini) |
| `scripts/analysis/revision_numbers.py` | Every fit, interval and count of the probe and strict sections |
| `scripts/analysis/normalization_check.py` | The normalization check |
| `scripts/figures/` | Figures and tables of the paper |
| `results/hub_audit/` | One JSON per audited dataset, plus `summary.json` |
| `data/hub_audit/` | Audit JSONs read by `rescore.py` and `revision_numbers.py` |
| `results/` (other folders) | Pilot, probe, strict-probe, causal and revision results |
| `docs/` | Writing plan and literature notes (working notes) |

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13. From the repository root:

```bash
uv sync --locked
uv run --locked python -X utf8 scripts/audit/hub_audit.py [name ...]   # full audit; downloads the datasets from the Hub
uv run --locked python -X utf8 rescore.py [name ...]                   # embedding probe and copy-free retraining
uv run --locked python -X utf8 scripts/analysis/revision_numbers.py     # fits, intervals and counts
uv run --locked python -X utf8 scripts/figures/fig1_inventory.py        # and the other scripts in scripts/figures/
tectonic paper.tex                                                      # or pdflatex
```

Without arguments, `hub_audit.py` runs every catalog entry and `rescore.py` every leaking dataset.

Settings: LSH threshold 0.8 for the audit and 0.5 for the copy-free candidate search. Samples use NumPy
seed 0, few-shot draws use mteb's seed 42, and bootstrap intervals use 2,000 resamples with seed 0.
Encoder: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 128 tokens. Exact versions are
locked in `uv.lock`. The paper's reproducibility appendix has the details.

## License

- Code (`*.py`): MIT, see [`LICENSE-CODE`](LICENSE-CODE). `scripts/figures/orx_figstyle.py` comes from
  [OpenResearch](https://github.com/alphaXiv/OpenResearch) under its own MIT licence (© alphaXiv).
- Paper, figures and result tables: CC BY 4.0, see [`LICENSE-TEXT`](LICENSE-TEXT).
- Text snippets quoted in the per-dataset JSON files come from the audited Hub datasets and keep their
  original licences.

## Citation

See [`CITATION.cff`](CITATION.cff), or:

```bibtex
@misc{gomezosorio2026leakrate,
  author = {G{\'o}mez Osorio, Marcos El{\'i}as},
  title  = {Leak Rate Is Not Inflation: A Full-Corpus Audit of Train/Test Leakage in 306 Hugging Face Text-Classification Datasets},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25078669},
  note   = {Preprint, code and results}
}
```
