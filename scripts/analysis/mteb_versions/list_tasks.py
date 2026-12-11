import json, sys, inspect
import mteb
from mteb.abstasks.classification import AbsTaskClassification
out = []
for t in mteb.get_tasks(exclude_superseded=False, task_types=["Classification"]):
    cls = type(t)
    md = t.metadata
    out.append({
        "name": md.name,
        "cls": cls.__name__,
        "module": cls.__module__,
        "file": inspect.getsourcefile(cls),
        "path": md.dataset.get("path"),
        "revision": md.dataset.get("revision"),
        "name_cfg": md.dataset.get("name"),
        "eval_splits": md.eval_splits,
        "train_split": getattr(t, "train_split", None),
        "samples_per_label": getattr(t, "samples_per_label", None),
        "n_experiments": getattr(t, "n_experiments", None),
        "is_cv": getattr(t, "is_cross_validation", None),
        "superseded_by": md.superseded_by,
        "adapted_from": md.adapted_from,
        "hf_subsets": list(md.hf_subsets) if md.hf_subsets else None,
        "date": str(md.date) if md.date else None,
        "description": md.description,
        "contributed_by": getattr(md, "contributed_by", None),
        "evaluator_model": repr(getattr(t, "evaluator_model", None)),
        "label_col": getattr(t, "label_column_name", None),
        "input_col": getattr(t, "input_column_name", None),
        "has_transform": "dataset_transform" in cls.__dict__,
    })
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print(len(out))
