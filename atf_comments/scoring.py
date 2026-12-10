"""Score model predictions against the final human labels.

Each distinct text counts once. Macro F1 averages over the labels present in the gold or the predictions.
Stance, arguments and the dealer / other role / no role grouping get the headline numbers; the role and
demographic buckets get per-label scores, and so do the SAFETY and LEGAL rollups of the argument labels.
Intervals are 95% percentile bootstraps over template families (the cluster column of assignments.csv).

    python -m atf_comments.scoring --gold FINAL_TEST_LABELS.csv --pred PREDICTIONS.csv --split test"""
import argparse
import json
import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer

from .labels import ARGUMENTS, BUCKETS, MULTI, ROLE_GROUPS, ROLLUPS, STANCES, load_assignments, load_labels

log = logging.getLogger(__name__)

ASSIGNMENTS = "data/labeling_sheets/assignments.csv"


def _clean(x):
    """A score rounded to 4 decimals, with a missing value kept as None."""
    return None if x is None or np.isnan(x) else round(float(x), 4)


def single_label_scores(y_true, y_pred, labels):
    """Macro F1, accuracy, per-label scores and the confusion matrix for a field with one label per text."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=np.nan)
    return {
        "macro_f1": None if np.all(np.isnan(f)) else _clean(np.nanmean(f)),
        "accuracy": round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 4),
        "per_label": {lab: {"precision": _clean(p[i]), "recall": _clean(r[i]),
                            "f1": _clean(f[i]), "support": int(s[i])}
                      for i, lab in enumerate(labels)},
        "confusion_matrix": {"labels": labels,
                             "rows_gold_cols_pred": confusion_matrix(y_true, y_pred, labels=labels).tolist()},
    }


def multi_label_scores(true_sets, pred_sets, labels):
    """Micro and macro F1 and per-label scores for a field where a text can carry several labels."""
    mlb = MultiLabelBinarizer(classes=labels)
    yt, yp = mlb.fit_transform(true_sets), mlb.transform(pred_sets)
    p, r, f, s = precision_recall_fscore_support(yt, yp, zero_division=np.nan)
    return {
        "micro_f1": _clean(f1_score(yt, yp, average="micro", zero_division=np.nan)),
        "macro_f1": None if np.all(np.isnan(f)) else _clean(np.nanmean(f)),
        "per_label": {lab: {"precision": _clean(p[i]), "recall": _clean(r[i]),
                            "f1": _clean(f[i]), "support": int(s[i])}
                      for i, lab in enumerate(labels)},
    }


def rollup_sets(argument_sets):
    """For each text, the rollups it has. A text has a rollup when it has any of that rollup's argument labels."""
    return [frozenset(name for name, parts in ROLLUPS.items() if set(parts) & set(labels)) for labels in argument_sets]


def label_counts(df):
    """How many texts carry each label, for stance, role group and every multi-label field."""
    out = {"stance": dict(Counter(df["stance"])), "role_group": dict(Counter(df["role_group"]))}
    for field, labels in MULTI.items():
        out[field] = {lab: int(sum(lab in s for s in df[field])) for lab in labels}
    return out


def merge(gold, pred):
    """One row per distinct text, with gold and predicted labels side by side."""
    for name, df in [("gold", gold), ("pred", pred)]:
        dup = df["comment_id"][df["comment_id"].duplicated()].unique()
        if len(dup):
            raise ValueError(f"{name} has repeated comment_id values: {list(dup)[:10]}")
    missing = sorted(set(gold["comment_id"]) - set(pred["comment_id"]))
    if missing:
        raise ValueError(f"{len(missing)} gold texts have no prediction: {missing[:10]}")
    extra = set(pred["comment_id"]) - set(gold["comment_id"])
    if extra:
        log.warning("ignoring %d predictions for texts not in the gold file", len(extra))
    pred = pred[pred["comment_id"].isin(gold["comment_id"])]
    for name, df in [("gold", gold), ("pred", pred)]:
        if df["stance"].isna().any():
            raise ValueError(f"{name} texts with no stance: {list(df.loc[df['stance'].isna(), 'comment_id'])[:10]}")
    keep = ["comment_id", "stance", *MULTI, "role_group"]
    m = gold[keep + (["cluster"] if "cluster" in gold.columns else [])].merge(
        pred[keep], on="comment_id", suffixes=("", "_pred")).reset_index(drop=True)
    fam = (m["cluster"].fillna("").astype(str).str.strip() if "cluster" in m.columns
           else pd.Series("", index=m.index))
    if fam.eq("").any():
        log.warning("%d texts have no cluster; each is resampled on its own", int(fam.eq("").sum()))
    m["cluster"] = fam.where(fam.ne(""), "text:" + m["comment_id"])
    return m


def _f1_from_counts(tp, fp, fn):
    """Per-label F1 with nan where a label has no gold or predicted examples (same as sklearn)."""
    denom = 2 * tp + fp + fn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, 2 * tp / denom, np.nan)


def _indicators(m):
    """True/false matrices (texts x labels) for gold and predicted labels, built once for the bootstrap."""
    def onehot(col, labels):
        """A boolean matrix with one column per label, true where the cell equals that label."""
        return np.array([[v == lab for lab in labels] for v in col], dtype=bool).reshape(len(col), len(labels))

    def multihot(col, labels):
        """A boolean matrix with one column per label, true where the cell's set contains that label."""
        return np.array([[lab in s for lab in labels] for s in col], dtype=bool).reshape(len(col), len(labels))

    return {"stance": (onehot(m["stance"], STANCES), onehot(m["stance_pred"], STANCES)),
            "arguments": (multihot(m["arguments"], ARGUMENTS), multihot(m["arguments_pred"], ARGUMENTS)),
            "role_group": (onehot(m["role_group"], ROLE_GROUPS), onehot(m["role_group_pred"], ROLE_GROUPS))}


def headline(ind, rows=None):
    """The four numbers that get bootstrap intervals, for the given rows (all rows if None)."""
    out = {}
    for task, (y, p) in ind.items():
        if rows is not None:
            y, p = y[rows], p[rows]
        tp, fp, fn = (y & p).sum(0), (~y & p).sum(0), (y & ~p).sum(0)
        f = _f1_from_counts(tp, fp, fn)
        out[f"{task}_macro_f1"] = np.nan if np.all(np.isnan(f)) else float(np.nanmean(f))
        if task == "arguments":
            out["arguments_micro_f1"] = float(_f1_from_counts(tp.sum(), fp.sum(), fn.sum()))
    return out


def bootstrap(m, n_boot=2000, seed=0):
    """95% percentile intervals from resampling template families with replacement."""
    rng = np.random.default_rng(seed)
    groups = [idx.to_numpy() for _, idx in m.groupby("cluster").groups.items()]
    ind = _indicators(m)
    est = headline(ind)
    draws = {k: [] for k in est}
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        for k, v in headline(ind, np.concatenate([groups[i] for i in pick])).items():
            draws[k].append(v)
    out = {}
    for k, vals in draws.items():
        vals = np.asarray(vals, dtype=float)
        lo, hi = (np.nan, np.nan) if np.all(np.isnan(vals)) else np.nanpercentile(vals, [2.5, 97.5])
        out[k] = {"estimate": _clean(est[k]), "ci95": [_clean(lo), _clean(hi)]}
    return {"n_boot": n_boot, "seed": seed, "n_families": len(groups), "metrics": out}


def score(gold, pred, n_boot=2000, seed=0):
    """Score predictions against the gold labels, with bootstrap intervals that resample template families."""
    m = merge(gold, pred)
    log.info("scoring %d texts from %d families", len(m), m["cluster"].nunique())
    cols = ["stance", *MULTI, "role_group"]
    pred_side = m[[c + "_pred" for c in cols]].set_axis(cols, axis=1)
    return {
        "n_texts": len(m),
        "stance": single_label_scores(m["stance"], m["stance_pred"], STANCES),
        "arguments": multi_label_scores(m["arguments"], m["arguments_pred"], ARGUMENTS),
        "rollups": multi_label_scores(rollup_sets(m["arguments"]), rollup_sets(m["arguments_pred"]), list(ROLLUPS)),
        "role_group": single_label_scores(m["role_group"], m["role_group_pred"], ROLE_GROUPS),
        **{field: multi_label_scores(m[field], m[f"{field}_pred"], labels) for field, labels in BUCKETS.items()},
        "label_counts": {"gold": label_counts(m[cols]), "pred": label_counts(pred_side)},
        "bootstrap": bootstrap(m, n_boot, seed) if n_boot else None,
    }


def add_assignments(gold, path, split=None):
    """Attach cluster and split from assignments.csv and keep one split if asked."""
    a = load_assignments(path)
    gold = gold.drop(columns=[c for c in ("cluster", "split", "pilot") if c in gold.columns])
    gold = gold.merge(a, on="comment_id", how="left")
    unknown = gold["split"].isna().sum()
    if unknown:
        log.warning("%d gold texts are not in %s", unknown, path)
    if split:
        gold = gold[gold["split"] == split]
        log.info("kept %d gold texts with split=%s", len(gold), split)
    return gold


def _fmt(x):
    """A score to three decimals, or n/a when it is missing."""
    return "n/a" if x is None else f"{x:.3f}"


def _print_summary(res):
    """Print the scores and intervals from a score() result."""
    print(f"Texts scored: {res['n_texts']}")
    if res["bootstrap"]:
        print(f"Bootstrap: {res['bootstrap']['n_boot']} draws over {res['bootstrap']['n_families']} families")
        for k, v in res["bootstrap"]["metrics"].items():
            lo, hi = v["ci95"]
            print(f"  {k:22s} {_fmt(v['estimate'])}  95% CI {_fmt(lo)} to {_fmt(hi)}")
    for task in ["stance", "arguments", "rollups", "role_group", *BUCKETS]:
        print(f"\n{task}")
        for lab, d in res[task]["per_label"].items():
            print(f"  {lab:32s} P {_fmt(d['precision'])}  R {_fmt(d['recall'])}  "
                  f"F1 {_fmt(d['f1'])}  n {d['support']}")
    cm = res["stance"]["confusion_matrix"]
    print("\nstance confusion matrix (rows gold, columns predicted):", cm["labels"])
    for lab, row in zip(cm["labels"], cm["rows_gold_cols_pred"], strict=True):
        print(f"  {lab:22s} {row}")


def main(argv=None):
    """Score a prediction file against the gold labels and print the results, or write them to a file."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", required=True, help="final human labels, one row per comment_id")
    ap.add_argument("--pred", required=True, help="model predictions with the same label columns")
    ap.add_argument("--assignments", default=ASSIGNMENTS, help=f"cluster and split per text (default {ASSIGNMENTS})")
    ap.add_argument("--split", help="only score gold texts in this split, e.g. test")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws (0 to skip)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the full results to this JSON file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    gold = add_assignments(load_labels(args.gold), args.assignments, args.split)
    res = score(gold, load_labels(args.pred), args.boot, args.seed)
    _print_summary(res)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
