import os
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "mteb_check", "hf"))
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from datasets import load_dataset
PIN = "1f7e6a9d6fa6e64c53d146e428565640410c0df1"
for cfg in ("en", "de", "en-ext", "ja"):
    h = load_dataset("mteb/amazon_counterfactual", cfg)
    p = load_dataset("mteb/amazon_counterfactual", cfg, revision=PIN)
    ht = [x.strip() for x in h["test"]["text"]]
    hv = set(x.strip() for x in h["validation"]["text"])
    pv = set(x.strip() for x in p["validation"]["text"]); pt = set(x.strip() for x in p["test"]["text"])
    ptr = set(x.strip() for x in p["train"]["text"])
    print(cfg, "HEAD test n=%d" % len(ht), "in HEAD validation:", sum(t in hv for t in ht), "in pinned validation:", sum(t in pv for t in ht),
          "in pinned test:", sum(t in pt for t in ht), "| HEAD test == HEAD validation (order):", h["test"]["text"] == h["validation"]["text"],
          "| pinned validation rows in pinned train:", sum(x.strip() in ptr for x in p["validation"]["text"]))
