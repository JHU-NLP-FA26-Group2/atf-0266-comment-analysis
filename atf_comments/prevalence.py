"""How common each stance, argument or role is across all submissions, estimated from the labeled sample.

Three views (codebook section 7.2): every submission counts, every distinct text counts once, every
template family counts once.
- A template family is its base wording (identical copies, coded once in the family sheet) plus its
  non-identical members, estimated from the sampled variants. With no identical copies, from variants alone.
- Other texts are estimated stratum by stratum from the sample.
Texts under 15 words were never sampled; the share they could move is reported as bounds.

    python -m atf_comments.prevalence --labels FINAL_LABELS.csv --field stance"""
import argparse
import json
import logging

import numpy as np
import pandas as pd

from .labels import MULTI, ROLE_GROUPS, STANCES, load_labels, parse_multi, parse_stance, role_group

log = logging.getLogger(__name__)

SHEETS = "data/labeling_sheets"
FAMILIES = "data/family_labels/labeler_family_base.csv"  # the coded base wording of each family with identical copies
FIELDS = {"stance": STANCES, "role_group": ROLE_GROUPS, **MULTI}
VIEWS = ("submissions", "texts", "families")


def load_family_labels(path):
    """The base label of each template family, keyed by cluster_id, in the same shape as load_labels rows.

    The file is the sampler's template_clusters.csv (a cluster_id column), or the same families as a sheet
    coded in the labeling notebook, where comment_id is family_<cluster_id>. A row not coded yet has no stance.
    """
    out = {}
    for row in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
        rec = {"stance": parse_stance(row["stance"]),
               **{f: parse_multi(row[f], labels, f) for f, labels in MULTI.items()}}
        rec["role_group"] = role_group(rec["professional_roles"], rec["personal_roles"]) if rec["stance"] else None
        cluster = row["cluster_id"] if "cluster_id" in row else row["comment_id"].strip().removeprefix("family_")
        out[cluster] = rec
    return out


def structure(pop, assign, labels, family_labels, field):
    """The strata of ordinary texts and the template families, each with its sampled labels."""
    y = labels.set_index("comment_id")[field].to_dict()
    sampled = assign.set_index("comment_id")
    missing = [c for c in sampled.index if c not in y or y[c] is None]
    if missing:
        raise ValueError(f"{len(missing)} sampled texts have no label, for example {missing[:3]}")
    counts = pop.groupby("text_id").size()
    text_of = pop.set_index("comment_id")["text_id"]
    strata, families = {}, []
    for name, rows in pop[pop["kind"] == "pool"].groupby("stratum"):
        per = rows.groupby("cluster").agg(size=("comment_id", "size"), texts=("text_id", "nunique"))
        picked = assign[assign["stratum"] == name]
        if picked.empty:
            raise ValueError(f"no sampled text in the {name} stratum")
        pairs = zip(picked["comment_id"], picked["cluster"], strict=True)
        sample = [(per.loc[c, "size"], per.loc[c, "texts"], y[i]) for i, c in pairs]
        strata[name] = {"M": int(per["size"].sum()), "T": int(per["texts"].sum()), "N": len(per), "sample": sample}
    for cluster, rows in pop[pop["kind"] == "template"].groupby("cluster"):
        texts = rows.groupby("text_id").size()
        picked = assign[(assign["stratum"] == "template_variant") & (assign["cluster"] == cluster)]
        identical = texts.max() > 1  # only identical copies make a base wording that is coded once
        base = family_labels.get(cluster, {}).get(field) if identical else None
        if identical and base is None:
            raise ValueError(f"template family {cluster} has no base {field} yet")
        if len(texts) > 1 and picked.empty:
            raise ValueError(f"template family {cluster} has non-identical members but no sampled variant")
        b = int(texts.max()) if identical else 0
        families.append({"b": b, "U": len(rows) - b, "D": len(texts) - identical, "t0": int(identical), "base": base,
                         "variants": [(counts[text_of[i]], y[i]) for i in picked["comment_id"]]})
    return strata, families


def shares(strata, families, category, multi):
    """The submission, distinct-text and family-balanced share of one category."""
    hit = (lambda v: category in v) if multi else (lambda v: v == category)
    hits, total = np.zeros(3), np.zeros(3)
    for s in strata.values():
        size, texts = (np.array([row[i] for row in s["sample"]], float) for i in range(2))
        h = np.array([hit(row[2]) for row in s["sample"]], float)
        hits += [s["M"] * (size @ h) / size.sum(), s["T"] * (texts @ h) / texts.sum(), s["N"] * h.mean()]
        total += [s["M"], s["T"], s["N"]]
    for f in families:
        base = float(hit(f["base"])) if f["b"] else 0.0
        if f["variants"]:
            count = np.array([v[0] for v in f["variants"]], float)
            h = np.array([hit(v[1]) for v in f["variants"]], float)
            by_submission, by_text = (count @ h) / count.sum(), h.mean()
        else:
            by_submission = by_text = 0.0
        members = f["b"] + f["U"]
        hits += [f["b"] * base + f["U"] * by_submission, f["t0"] * base + f["D"] * by_text,
                 (f["b"] * base + f["U"] * by_submission) / members]
        total += [members, f["t0"] + f["D"], 1]
    return hits / total, hits[0], total[0]


def resample(strata, families, rng):
    """One bootstrap draw: sampled texts resampled within their stratum, and variants within their family."""
    def pick(items):
        """Draw as many items as there are, with replacement; an empty list stays empty."""
        return [items[i] for i in rng.integers(0, len(items), len(items))] if items else items

    return ({k: {**s, "sample": pick(s["sample"])} for k, s in strata.items()},
            [{**f, "variants": pick(f["variants"])} for f in families])


def estimate(pop, assign, labels, family_labels, field, n_boot=1000, seed=0):
    """Estimates and 95% bootstrap intervals in all three views, for every category of one field."""
    categories, multi = FIELDS[field], field in MULTI
    strata, families = structure(pop, assign, labels, family_labels, field)
    rng = np.random.default_rng(seed)
    draws = [resample(strata, families, rng) for _ in range(n_boot)]
    short = int((pop["kind"] == "short").sum())
    covered = len(pop) - short
    out = {"field": field, "covered_submissions": covered, "short_submissions_not_sampled": short, "categories": {}}
    for category in categories:
        point, hits, total = shares(strata, families, category, multi)
        boot = np.array([shares(s, f, category, multi)[0] for s, f in draws])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        out["categories"][category] = {
            **{v: {"estimate": round(float(point[i]), 4), "ci95": [round(float(lo[i]), 4), round(float(hi[i]), 4)]}
               for i, v in enumerate(VIEWS)},
            "submissions_with_short_bounds": [round(hits / len(pop), 4), round((hits + short) / len(pop), 4)]}
    return out


def main(argv=None):
    """Estimate prevalence from the files named on the command line and print the result."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", required=True, help="final label file with one row per sampled comment_id")
    ap.add_argument("--field", default="stance", choices=list(FIELDS))
    ap.add_argument("--sheets", default=SHEETS, help=f"folder with population.csv and assignments.csv (default {SHEETS})")
    ap.add_argument("--families", default=FAMILIES, help=f"the coded family sheet (default {FAMILIES})")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    def read(name):
        """One of the CSV files in the sheets folder, read as text."""
        return pd.read_csv(f"{args.sheets}/{name}", dtype=str, keep_default_na=False)

    pop, assign = read("population.csv"), read("assignments.csv")
    res = estimate(pop, assign, load_labels(args.labels), load_family_labels(args.families), args.field, args.boot)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
