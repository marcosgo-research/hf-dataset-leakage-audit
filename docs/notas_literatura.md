# Literature notes (read 2026-12-09)

Each entry says what was read and what can be cited. "Read" means the pages that answer the queries were read in the original.

## Directly related: train/test overlap and its effect

- **Elangovan, He and Verspoor (EACL 2021), "Memorization vs. Generalization: Quantifying Data Leakage in NLP Performance Evaluation."** ACL Anthology 2021.eacl-main.113. Read.
  - Overlap measured with bag-of-n-grams cosine similarity, taking the best train match per test item.
  - Covers SST2 (CLS), BC3ACT (CLS), BC2GM and ChEMU (NER) and AIMed (relations).
  - SST2: mean unigram similarity 46.06. Accuracy on the most similar quarter of the test set (4I, 3.5% of it) is 96.8, against 93.2 overall.
  - AIMed: a document-unique split drops F1 by more than 10 points for all three models.
  - Gap for us: few datasets, a similarity score rather than exact or near copies, and no label-agreement split.
  - (The earlier plan said "Findings ACL 2023". That was wrong: it is EACL 2021.)
- **Lewis, Stenetorp and Riedel (2020), "Question and Answer Test-Train Overlap in Open-Domain QA Datasets,"** arXiv 2008.02637. Read.
  - 58–72% of test answers appear in train, and 28–34% of test questions have a near-duplicate paraphrase there (manual annotation of 1,000 items).
  - All models score much higher on the overlapping questions.
  - A dense nearest-neighbour model beats a closed-book BART. This is the analogue of our 1-NN with m≈1.
- **Barz and Denzler (2020), "Do We Train on Test Data? Purging CIFAR of Near-Duplicates,"** arXiv 1902.00423 (J. Imaging). Read.
  - 3.3% of the CIFAR-10 test set and 10% of CIFAR-100 have duplicates in train.
  - ResNet-110 error on the duplicate subset is 0% and 2.9%, against 5.3% and 26.1% overall.
  - Replacing the duplicates (ciFAIR) raises error by 0.41 pp (CIFAR-10) and 2.73 pp (CIFAR-100) on average. The model ranking stays stable.
- **Larson et al. (DocEng 2026), "Revising RVL-CDIP: Quantifying Errors and Test-Train Overlap,"** arXiv 2606.31446. Read.
  - About 35% of the RVL-CDIP test set has a (near-)duplicate in train, found by a CLIP filter plus a refine step (precision 100%, recall 82.9% on 1,600 pairs).
  - About 12% of labels are wrong. Removing duplicates lowers accuracy, while fixing errors raises it.
- **Sharma (2026), "Not All Data Leakage Is Equal: A Controlled Benchmark of Evaluation Inflation in Tabular Classification,"** arXiv 2611.18598. Read.
  - Duplicate contamination (20% of the test set copied into train with the same labels) gives +1.52 AUC pp [0.40, 2.80].
  - By model: random forest +2.55, k-NN +1.35, logistic regression +0.65. The severity depends on the learner.
  - The closest idea to our m. Their setting is tabular, synthetic contamination on 8 datasets, with no conflicting labels and no prediction from audit statistics.
- **Lee et al. (ACL 2022), "Deduplicating Training Data Makes Language Models Better,"** arXiv 2107.06499. Read.
  - NEARDUP: MinHash on 5-grams, then Jaccard ≥ 0.8 and edit similarity ≥ 0.8.
  - 4.6% of the C4 validation set and 14.4% of RealNews have an approximate duplicate in train.
  - This is the standard tool we follow; we use character 5-grams and Jaccard ≥ 0.8.
- **Kapoor and Narayanan (Patterns 2023), "Leakage and the reproducibility crisis in ML-based science,"** doi:10.1016/j.patter.2023.100804. Abstract read only.
  - Leakage found in 17 fields and 294 papers, with a taxonomy of 8 types.
  - Cite only as general context.

## Benchmark protocol

- **Muennighoff et al. (EACL 2023), "MTEB: Massive Text Embedding Benchmark,"** arXiv 2210.07316. Read section 3.2.
  - "The train set embeddings are used to train a logistic regression classifier with 100 maximum iterations, which is scored on the test set."
  - The paper does not describe the few-shot undersampling. That (n_experiments=10, samples_per_label, seed 42) comes from the mteb 2.28.2 code (`abstasks/classification.py`), which we read directly.

## Edge of known work (for the paper)

Overlap has been counted on single benchmarks, by hand or with embeddings (CIFAR, RVL-CDIP, ODQA), and stratified by similarity on a few NLP sets. Controlled contamination has been studied on tabular data. Three things are missing:

1. A full-corpus audit of hundreds of Hub text-classification datasets.
2. A split of leaks by label agreement. Conflicting copies lower the score.
3. A rule that predicts the score change from audit statistics, with a learner-dependent factor m measured per evaluation protocol.

## Añadidas en la revisión (10-dic-2026), leídas con alphaXiv

- **Allamanis (2019), arXiv:1812.06469.** Duplicados entre train y test en diez corpus de código; las métricas se inflan hasta un 100% frente a test deduplicado (resumen) y el efecto crece con la capacidad del modelo (sección 4.2).
- **Magar y Schwartz (2022), ACL 2022 cortos, pp. 157-165.** Preentrenan BERT con ítems de test etiquetados; separan memorización ("mem") de explotación ("expl"): memorizar no garantiza explotar.
- **Northcutt, Athalye y Mueller (2021), NeurIPS Datasets and Benchmarks.** Al menos 3.3% de etiquetas erróneas de media en los test de diez benchmarks.
- **Reimers y Gurevych (2020), EMNLP 2020, pp. 4512-4525.** Destilación multilingüe de embeddings de frases; origen de paraphrase-multilingual-MiniLM-L12-v2.
- **Enevoldsen et al. (2025), ICLR 2025 (MMTEB).** Clasificación: 8-16 ejemplos por etiqueta, regresión logística de 100 iteraciones, 10 repeticiones (apéndice B.1); deduplicación solo mencionada para tareas como MindSmallReranking (apéndice C.2).
- **Opoku y Banahene (2026), arXiv:2609.22183 (CleanScore).** Auditoría de caja negra de benchmarks de LLM comparando formas públicas con reescrituras nuevas.
- **No verificados y no citados:** "SplitGuard" y "Rows Are Not Samples" (2026), mencionados en el plan de investigación de la rama de auditoría; no aparecen en búsquedas sobre fugas train/test.
