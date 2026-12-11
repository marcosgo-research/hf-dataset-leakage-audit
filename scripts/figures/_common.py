"""Shared paths and loaders for the paper figures."""
import json
import math
import os
from pathlib import Path

# Result folders (hub_audit/, probe_mteb_protocols/, probe_strict/, ...) live in <repo>/results;
# set LEAKAGE_RESULTS to read them from elsewhere.
RESULTS = Path(os.environ.get("LEAKAGE_RESULTS", Path(__file__).resolve().parents[2] / "results"))
OUT = Path(__file__).resolve().parents[2] / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def finite(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def load_audit():
    return json.loads((RESULTS / "hub_audit" / "summary.json").read_text(encoding="utf-8"))


def load_probe():
    return json.loads((RESULTS / "probe_mteb_protocols" / "summary.json").read_text(encoding="utf-8"))


def is_leaking(r):
    s = sum((r.get(k) or 0) for k in ("f_es", "f_ec", "f_ns", "f_nc"))
    return (r.get("n_copies") or 0) > 0 or s > 0
