# MTEB fact check for the leakage paper (mteb 2.28.2)

Checked 2026-12-10. mteb 2.28.2 (PyPI upload 2026-12-08 20:33 UTC) was installed in a throwaway venv at
`~\AppData\Local\Temp\mteb_check\.venv`. Paths below are relative to `site-packages/mteb/`.
Per-configuration table: `mteb_versions.csv` (90 rows). Scripts and raw measurements: `mteb_versions_evidence/`.
Overlap = share of evaluation-split rows whose text, after the audit's `norm()` (NFKC, lowercase, `<br>` removed,
punctuation stripped, whitespace collapsed), occurs in the train split. Measured on data loaded through
`mteb.get_task(...).load_data()`, i.e. the pinned revision after `dataset_transform`, which is exactly what mteb evaluates.

## 1. Few-shot protocol

- `abstasks/classification.py:110-112`: `evaluator_model = LogisticRegression(max_iter=100)`.
- `abstasks/classification.py:114`: `samples_per_label: int = 8`. `:115`: `n_experiments: int = 10`. The docstring at `:96-97` says "Default is 8" and "Default is 10".
- `abstasks/abstask.py:158`: `def __init__(self, seed: int = 42, ...)`. `classification.py:157-160` sets the LR's `random_state` to the seed.
- Sampling: `classification.py:240-245` simulates the 10 undersamplings, passing each experiment's shuffled index list on to the next. `:508-510` runs `np.random.RandomState(self.seed).shuffle(idxs)`, and `:516-520` keeps the first `samples_per_label` rows of each label. Experiment *i* therefore uses the list shuffled *i*+1 times by a fresh `RandomState(42)`. The probe's `mteb_fewshot_sets` (rescore.py:149-162) reproduces this.
- Each experiment fits the LR and predicts the evaluation split (`_evaluators/sklearn_evaluator.py:55-56`). Metrics are averaged over the 10 experiments (`classification.py:440-456`).
- Tasks override `samples_per_label` as a class attribute. None of the audited tasks overrides `n_experiments`; only `zho/cmteb_classification.py:225,300` (=5) and `zxx/inat_sounds.py:42` (=1) do. Across all 488 classification tasks in 2.28.2: 401 use 8, 58 use 32, 21 use 16, 4 use 20, 3 use 128 and 1 is unset.
- Overrides that apply to the audited tasks (v1 and v2 lines):
  - 16: `ces/czech_product_review_sentiment_classification.py:47,92`, `dan/dk_hate_classification.py:63,135`, `swe/dalaj_classification.py:50,96`, `dan/danish_political_comments_classification.py:43,84`, `est/estonian_valence.py:43,84`, `eng/toxic_conversations_classification.py:43,92`.
  - 32: `multilingual/amazon_counterfactual_classification.py:62`, `multilingual/nordic_lang_classification.py:59`, `eng/tweet_sentiment_extraction_classification.py:43,84`.
  - All other audited tasks use the default of 8.
- In configurations, 16 is correct for 6 of the 90 (6 tasks). mteb uses 32 for 5 configurations (3 tasks) and 8 for 79 (24 tasks). MMTEB's Appendix B.1 says "n (8-16)", but the code also uses 32, so cite the code.

## 2. Mapping (details in the CSV)

- Each audited `mteb/` hub id is loaded by exactly one legacy task in 2.28.2 (see the table).
- `mteb/DKHateClassification` is loaded by no task. `DKHateClassification` loads `DDSC/dkhate` (gated, revision 59d12749) and `.v2` loads `mteb/dk_hate`. The mirror's card names `DDSC/dkhate` as its source, and its 2960/329 split sizes match mteb's statistics for `DKHateClassification`.
- Hub HEAD (what the audit loaded) compared with the pinned revision, using HfApi file hashes:
  - For 84 of the 90 configurations the data files are identical.
  - `mteb/PAC`: HEAD holds the `PAC.v2` data (revision 53c98e6a). `PAC` pins d09e1c9f. `mteb/pac` is the same repository.
  - `mteb/tweet_sentiment_extraction`: HEAD 7261898e is the `.v2` revision. The v1 task pins d604517c (3534 test rows, against 3432 at HEAD).
  - `mteb/amazon_counterfactual`: since the 2025-07-19 "Upload dataset" commits, the HEAD `test` split of en, de, en-ext and ja is a copy of the (leakage-filtered) validation split: en 335/335, de 463/466, en-ext 666/666, ja 11. The task still pins 1f7e6a9d, whose original test splits have 670/934/1334/934 rows, so the audit measured a validation copy for these three configurations.
- Evaluation-split differences:
  - Legacy `KorSarcasmClassification`, `NepaliNewsClassification` and `DanishPoliticalCommentsClassification` have `eval_splits=["train"]`: they evaluate on the train split their few-shot examples come from.
  - Validation is also evaluated for AmazonCounterfactual, AmazonReviews, CataloniaTweet, FilipinoShopee, MTOPDomain, SwedishSentiment and NorwegianParliament.
  - ToxicConversations is evaluated on a stratified 2048-row subsample of the 50,000-row test split.
  - Macedonian: the audit dropped the 508 test rows labelled -1, which mteb treats as a third class.
- Cross-check: wherever the data and split are the same, loading through mteb reproduces the audit's counts. Examples: heb 1094/2305, ell 215/767, twi 152 same + 43 conflicting /949, NordicLang 470 + 3 /3000, Czech 548 + 8.
- Origin:
  - 5 of the 33 tasks (17 configurations) are from the original MTEB: AmazonCounterfactual, AmazonReviews, MTOPDomain, ToxicConversations and TweetSentimentExtraction.
  - The other 28 tasks (73 configurations) were added later. This is the expansion the MMTEB paper describes as going "the 58 datasets to over 400" (p. 10).
  - Of those 28, 9 were already in mteb on 2024-04-19 (commit ababb959, parent of PR #348, the first per-PR file in `docs/mmteb/points`): DKHate, Dalaj, DanishPoliticalComments, EstonianValence, MacedonianTweetSentiment, NordicLang, NorwegianParliament, PolEmo2.0-OUT and PAC. MMTEB also credited earlier work through `scores_from_old_system.jsonl`, so this date split is approximate.

## 3. Corrected versions

- 20 of the 33 audited tasks have a `.v2`: the legacy metadata carries `superseded_by` and the `.v2` carries `adapted_from`. Each `.v2` description ends with: "This version corrects errors found in the original data. For details, see [pull request](https://github.com/embeddings-benchmark/mteb/pull/2900)". Examples: `ces/czech_product_review_sentiment_classification.py:53`, `swe/swedish_sentiment_classification.py:35`, `pol/polish_classification.py:395`, `eng/tweet_sentiment_extraction_classification.py:49`.
- PR #2900, "Classification dataset cleaning" (AlexeyVatolin, merged 2025-07-19): "data cleaning has been performed for all datasets in the classification section, except for multilingual ones. I will handle multilingual datasets in a separate pull request. The same cleaning rules described in the comment https://github.com/embeddings-benchmark/mteb/pull/2632#issuecomment-2849288975 are applied here."
- The rules in that comment (2025-05-04):
  - "filter_controversial - removing examples with identical text (after lowercasing and stripping leading spaces) but different labels"
  - "filter_empty - removing empty texts"
  - "deduplicate - removing duplicate texts"
  - "filter_leakage - removing examples that appear in both the training and test sets"
- Shipped code: `abstasks/_data_filter/filters.py:44-56`. `filter_train_leakage` compares raw strings (`set(train_dataset[input_column])`), so copies that differ only in case or punctuation survive.
- No `.v2` exists in 2.28.2 for AfriSenti, MultilingualSentiment, NusaX-senti, NusaParagraphEmotion, SwissJudgement, CataloniaTweet, IndicLang, CyrillicTurkicLang, AmazonCounterfactual, AmazonReviews, MTOPDomain, NordicLang or FilipinoShopee.
- Benchmarks:
  - `MTEB(Multilingual, v2.1)` (aliases "MTEB(Multilingual)" and "MMTEB", `benchmarks/benchmarks/benchmarks.py:1302`), `MTEB(Multilingual, v2)` (the leaderboard default, `leaderboard/benchmark_selector.py:13`), `MTEB(eng, v2)` (alias "MTEB(eng)", `benchmarks.py:24`), `MTEB(Europe, v1/v1.1)` and `MTEB(Scandinavian, v1)` all list the legacy names. Examples: `benchmarks.py:1106` "CzechProductReviewSentimentClassification", `:1139` "PAC", `:62-63` ToxicConversations and TweetSentimentExtraction.
  - Of the 85 benchmarks, only `MTEB(slk, v1)` uses one of the 20 corrected tasks (`benchmarks.py:966`).
  - v2.1 drops DalajClassification and KorSarcasmClassification (`benchmarks.py:1277-1293`).
- mteb's own data shows the overlap. The descriptive statistics report `samples_in_train` (`classification.py:606`), and the shipped `descriptive_stats/Classification/*.json` give:
  - MultilingualSentiment: heb 1053/2305, ell 212/767, bul 172/1673.
  - AfriSenti twi: 195/949.
  - Czech test: 506/2048 in v1, 0 in v2.
  - Swedish test: 505/2048 in v1, 0 in v2. Swedish validation: 503 in v1, still 502 in v2.
- mteb also ships the opt-in `mteb.data_cleaning.remove_train_leakage` (`data_cleaning/_leakage.py:39-106`, PR #5607, merged 2026-10-15). Its default normalization strips whitespace only.
- Issue #6015 (2026-11-27): "The evaluated validation split also keeps texts from train: SwedishSentimentClassification.v2 502 of 2026 rows". The script was fixed in PR #6016, and the `.v2` data is left as uploaded.
- Overlap in the corrected versions: all 20 were measured (see the table). The requested cases:
  - Czech: v1 27.17% (556/2046), v2 0.23% (5/2129).
  - Swedish: v1 test 25.55%, v2 test 0.13% (2/1517), but v2 validation 24.88% (504/2026).
  - Hebrew 47.46% (1094/2305), Greek 28.03% (215/767), Bulgarian 21.21% (353/1664) and Twi 20.55% (195/949) have no corrected version. Hebrew, Greek and Bulgarian are in no mteb benchmark: MTEB(Africa, v1) uses eng and bam, and MTEB(slk, v1) uses slk. Twi is in MTEB(Multilingual, v2/v2.1) and MTEB(Africa, v1).
  - PAC.v2 is still 2.17% (75/3449) under `norm()`, against 0 strip-only matches.

## 4. MMTEB paper

- I searched the full text of arXiv v4 for leak, overlap, dedup, duplicat, contamin and train…test.
  - Appendix C.2 "Code optimizations", paragraph "Deduplication" (p. 45): "Upon in-depth scrutiny of all datasets, cases with repeated samples were identified and deduplicated (e.g. MindSmallReranking). As this led to a change in scores, a second version of the task was introduced to maintain compatible scores with existing benchmarks."
  - Appendix B.1 (p. 37), Classification: "First, a train set is constructed by sampling n (8-16) samples for each label. If only a test set is available, a section is split off as a training set. Both sets are then embedded and used to train a logistic regression using a maximum of 100 iterations. Afterwards, performance metrics are calculated. For robustness, this process is repeated 10 times."
  - The "English Leakage" limitation (p. 11) concerns translated data.
  - The paper says nothing about train/test overlap in classification tasks.
- Citation, ICLR 2025 proceedings (82 authors as listed there; arXiv v4 lists 87):
  Kenneth Enevoldsen, Isaac Chung, Imene Kerboua, Márton Kardos, Ashwin Mathur, David Stap, Jay Gala, Wissam Siblini, Dominik Krzemiński, Genta Winata, Saba Sturua, Saiteja Utpala, Mathieu Ciancone, Marion Schaeffer, Diganta Misra, Shreeya Dhakal, Jonathan Rystrøm, Roman Solomatin, Ömer Çağatan, Akash Kundu, Martin Bernstorff, Shitao Xiao, Akshita Sukhlecha, Bhavish Pahwa, Rafał Poświata, Kranthi Kiran GV, Shawon Ashraf, Daniel Auras, Björn Plüster, Jan Harries, Loïc Magne, Isabelle Mohr, Dawei Zhu, Hippolyte Gisserot-Boukhlef, Tom Aarsen, Jan Kostkan, Konrad Wojtasik, Taemin Lee, Marek Suppa, Crystina Zhang, Roberta Rocca, Mohammed Hamdy, Andrianos Michail, John Yang, Manuel Faysse, Aleksei Vatolin, Nandan Thakur, Manan Dey, Dipam Vasani, Pranjal Chitale, Simone Tedeschi, Nguyen Tai, Artem Snegirev, Mariya Hendriksen, Michael Günther, Mengzhou Xia, Weijia Shi, Xing Han Lu, Jordan Clive, Gayatri K, Maksimova Anna, Silvan Wehrli, Maria Tikhonova, Henil Panchal, Aleksandr Abramov, Malte Ostendorff, Zheng Liu, Simon Clematide, Lester James V. Miranda, Alena Fenogenova, Guangyu Song, Ruqiya Bin Safi, Wen-Ding Li, Alessia Borghini, Federico Cassano, Lasse Hansen, Sara Hooker, Chenghao Xiao, Vaibhav Adlakha, Orion Weller, Siva Reddy, Niklas Muennighoff. 2025. MMTEB: Massive Multilingual Text Embedding Benchmark. In *International Conference on Learning Representations 2025 (ICLR 2025)*. https://proceedings.iclr.cc/paper_files/paper/2025/hash/fc0e3f908a2116ba529ad0a1530a3675-Abstract-Conference.html ; arXiv:2502.13595.
  The arXiv v4 list adds Gabriel Sequeira, Saksham Thakur, Hongjin Su, Jimmy Lin and Howard Yen, and uses fuller name forms (Genta Indra Winata, Jan Philipp Harries, Marek Šuppa, Xing Han Lù, Gayatri Krishnakumar, Anna Maksimova, Lester James Miranda).

## Table (one row per mteb task; per-configuration rows in mteb_versions.csv)

| mteb task (2.28.2) | audited hub_id:configs | samples/label | version status | in a default v2 benchmark | overlap in corrected version (exact, audit norm) |
|---|---|---|---|---|---|
| AfriSentiClassification | mteb/AfriSentiClassification:amh,arq,ary,hau,ibo,kin,pcm,por,swa,tso,twi,yor | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| AmazonCounterfactualClassification | mteb/amazon_counterfactual:de,en,en-ext | 32 | legacy, no corrected; audited HEAD is not the evaluated revision | de: Multi v2.1, Multi v2 (legacy task); en: Multi v2.1, Multi v2, eng v2 (legacy task); en-ext: Multi v2.1, Multi v2 (legacy task) | — |
| AmazonReviewsClassification | mteb/AmazonReviewsClassification:de,en,es,fr,ja,zh | 8 | legacy; no corrected version | no | — |
| CataloniaTweetClassification | mteb/CataloniaTweetClassification:catalan,spanish | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| CyrillicTurkicLangClassification | mteb/CyrillicTurkicLangClassification | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| CzechProductReviewSentimentClassification | mteb/CzechProductReviewSentimentClassification | 16 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | CzechProductReviewSentimentClassification.v2: test 0.23% (5/2129) |
| DBpediaClassification | mteb/DBpediaClassification | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | DBpediaClassification.v2: test 0.00% (0/2048) |
| DKHateClassification | mteb/DKHateClassification | 16 | legacy (mirror of DDSC/dkhate); corrected exists | no | DKHateClassification.v2: test 0.00% (0/284) |
| DalajClassification | mteb/DalajClassification | 16 | legacy; corrected exists | Multi v2 (legacy task) | DalajClassification.v2: test 0.00% (0/746) |
| DanishPoliticalCommentsClassification | mteb/DanishPoliticalCommentsClassification | 16 | legacy; corrected exists | no | DanishPoliticalCommentsClassification.v2: test 0.68% (14/2048) |
| EstonianValenceClassification | mteb/EstonianValenceClassification | 16 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | EstonianValenceClassification.v2: test 0.13% (1/797) |
| FilipinoShopeeReviewsClassification | mteb/FilipinoShopeeReviewsClassification | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| GeoreviewClassification | mteb/GeoreviewClassification | 8 | legacy; corrected exists | no | GeoreviewClassification.v2: test 0.00% (0/2048) |
| IndicLangClassification | mteb/IndicLangClassification | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| KorSarcasmClassification | mteb/KorSarcasmClassification | 8 | legacy; corrected exists | Multi v2 (legacy task) | KorSarcasmClassification.v2: test 0.15% (3/2048) |
| KurdishSentimentClassification | mteb/KurdishSentimentClassification | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | KurdishSentimentClassification.v2: test 0.56% (11/1963) |
| MTOPDomainClassification | mteb/MTOPDomainClassification:de,en,es,fr,hi,th | 8 | legacy; no corrected version | de: no; en: eng v2 (legacy task); es: no; fr: no; hi: no; th: no | — |
| MacedonianTweetSentimentClassification | mteb/MacedonianTweetSentimentClassification | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | MacedonianTweetSentimentClassification.v2: test 0.00% (0/1112) |
| MultilingualSentimentClassification | mteb/multilingual-sentiment-classification:ara,bam,bul,cmn,deu,ell,eng,eus,fas,fin,heb,hrv | 8 | legacy; no corrected version | no | — |
| NepaliNewsClassification | mteb/NepaliNewsClassification | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | NepaliNewsClassification.v2: test 0.15% (3/2048) |
| NordicLangClassification | mteb/NordicLangClassification | 32 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| NorwegianParliamentClassification | mteb/NorwegianParliamentClassification | 8 | legacy; corrected exists | no | NorwegianParliamentClassification.v2: test 0.00% (0/1199); validation 0.08% (1/1200) |
| NusaParagraphEmotionClassification | mteb/NusaParagraphEmotionClassification:bew,btk,bug,jav,mad,mak,min,mui,rej,sun | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| NusaX-senti | mteb/NusaX-senti:ace,ban,bbc,bjn,bug,eng,ind,jav,mad,min,nij,sun | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| OdiaNewsClassification | mteb/OdiaNewsClassification | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | OdiaNewsClassification.v2: test 0.15% (3/2048) |
| PAC | mteb/PAC | 8 | audited = corrected (.v2 data at Hub HEAD) | Multi v2.1, Multi v2 (legacy task) | PAC.v2: test 2.17% (75/3449) |
| PolEmo2.0-OUT | mteb/PolEmo2.0-OUT | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | PolEmo2.0-OUT.v2: test 0.00% (0/493) |
| SlovakMovieReviewSentimentClassification | mteb/SlovakMovieReviewSentimentClassification | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | SlovakMovieReviewSentimentClassification.v2: test 0.10% (2/2008) |
| SwedishSentimentClassification | mteb/SwedishSentimentClassification | 8 | legacy; corrected exists | no | SwedishSentimentClassification.v2: validation 24.88% (504/2026); test 0.13% (2/1517) |
| SwissJudgementClassification | mteb/SwissJudgementClassification:de,fr,it | 8 | legacy; no corrected version | Multi v2.1, Multi v2 (legacy task) | — |
| ToxicConversationsClassification | mteb/toxic_conversations_50k | 16 | legacy; corrected exists | Multi v2.1, Multi v2, eng v2 (legacy task) | ToxicConversationsClassification.v2: test 0.15% (3/2048) |
| TswanaNewsClassification | mteb/TswanaNewsClassification | 8 | legacy; corrected exists | Multi v2.1, Multi v2 (legacy task) | TswanaNewsClassification.v2: test 0.00% (0/487) |
| TweetSentimentExtractionClassification | mteb/tweet_sentiment_extraction | 32 | audited = corrected (.v2 data at Hub HEAD) | eng v2 (legacy task) | TweetSentimentExtractionClassification.v2: test 0.87% (30/3432) |

## Sentences for the paper

(a) Few-shot setting: "Our few-shot probe follows the classification evaluator of mteb 2.28.2. In each of 10 experiments it trains a logistic regression (max_iter = 100) on a fixed number of examples per label, drawn from the train split with seed 42 by mteb's own shuffling, and averages the test scores over the experiments. We use 16 examples per label for every dataset. mteb's default is 8 and some tasks override it, so our setting matches mteb for six of the audited MTEB tasks, uses more examples than mteb for 24 tasks (8 per label) and fewer for three (32 per label)."

(b) Scope of the MTEB figures: "Our MTEB figures describe the latest revisions of the mteb/ datasets on the Hugging Face Hub, which are not always the revisions MTEB evaluates. For 84 of the 90 configurations, the revision that mteb 2.28.2 pins holds the same data. The exceptions are PAC and tweet_sentiment_extraction, whose latest revision holds the corrected '.v2' data; the three amazon_counterfactual configurations, whose latest 'test' split is a copy of the validation split; and DKHate, a mirror that no task loads. The overlap remains in the current benchmarks. MTEB(Multilingual, v2.1), MTEB(Multilingual, v2) and MTEB(eng, v2) all evaluate the legacy versions. Measured on the data mteb 2.28.2 loads, four audited test sets in MTEB(Multilingual, v2.1) have an exact copy in train for more than 15% of their items: CzechProductReviewSentimentClassification 27.2%, AfriSenti Twi 20.6%, AfriSenti Nigerian Pidgin 18.1% and NordicLangClassification 15.8%. In MTEB(eng, v2), the four audited test sets overlap their train splits by at most 2.2%. mteb includes corrected '.v2' versions of 20 audited tasks, but no default benchmark uses them. The three most leaked sets in our audit, the Hebrew, Greek and Bulgarian subsets of MultilingualSentimentClassification, have no corrected version and belong to no MTEB benchmark, so they affect only users who run that task directly."
