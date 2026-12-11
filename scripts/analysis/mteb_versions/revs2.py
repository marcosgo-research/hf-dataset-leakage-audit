import json, sys
from huggingface_hub import HfApi
api = HfApi(token=False)
DATA = (".parquet", ".jsonl", ".json", ".csv", ".tsv", ".arrow", ".gz", ".zip", ".txt")
def files(repo, rev):
    info = api.dataset_info(repo, revision=rev, files_metadata=True)
    return info.sha, {s.rfilename: (s.lfs.sha256 if s.lfs else s.blob_id) for s in info.siblings if s.rfilename.endswith(DATA)}
pairs = [("mteb/AfriSentiClassification","463850b9da81847227ff03f3f80a3310b93cba3c"),
("mteb/AmazonReviewsClassification","6b5d328eaae8ef408dd7d775040245cf86f92e9d"),
("mteb/DalajClassification","2a460943e43451e4c9aed3c0adafc83ccd6e3ee1"),
("mteb/KorSarcasmClassification","6701f384372c04aa8c64b10582e72eb84135a1d4"),
("mteb/NordicLangClassification","425d7e9de276902b73d5359ecd4811f3b80cc7c0"),
("mteb/NusaX-senti","7b2ff4facde8a6473f667a38edef1d03ce9ca0dc"),
("mteb/PAC","d09e1c9f0f04f7f52f5cbfb74fa6c793c4eb84da"),
("mteb/PAC","53c98e6a9173c550f1b60f0da9152e67e9618897"),
("mteb/SwedishSentimentClassification","39e35f55d58338ebd602f8d83b52cfe027f5146a"),
("mteb/SwissJudgementClassification","2541705ce837c495e85aa3c44b41a92fa4bd12a8"),
("mteb/amazon_counterfactual","1f7e6a9d6fa6e64c53d146e428565640410c0df1"),
("mteb/multilingual-sentiment-classification","2b9b4d10fc589af67794141fe8cbd3739de1eb33"),
("mteb/toxic_conversations_50k","edfaf9da55d3dd50d43143d90c1ac476895ae6de"),
("mteb/tweet_sentiment_extraction","d604517c81ca91fe16a244d1248fc021f9ecee7a"),
("mteb/tweet_sentiment_extraction","7261898ee3b9a739595e8dbf41df6b2332f429bb")]
for repo, rev in pairs:
    hs, hf = files(repo, None)
    rs, rf = files(repo, rev)
    diff = sorted(k for k in set(hf) | set(rf) if hf.get(k) != rf.get(k))
    print(f"{repo} rev={rev[:8]} head={hs[:8]} data_identical={not diff} n_diff={len(diff)} diff={diff[:8]}", flush=True)
