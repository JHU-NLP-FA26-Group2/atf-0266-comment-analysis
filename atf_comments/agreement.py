"""Krippendorff's alpha on the original double-coded ratings, before disagreements are resolved.

Reads every labeler_<name>_<part>.csv sheet. Stance and role group get one nominal alpha each,
and every argument, professional role, personal role and demographic label gets its own alpha
as yes/no (codebook section 7.3). A row counts as rated once its stance
is filled in, and a text needs ratings from two people to count.

    python -m atf_comments.agreement --pilot
    python -m atf_comments.agreement --split test --out agreement_test.json
"""
import argparse
import json
import logging
from collections import Counter, defaultdict

import numpy as np

from .labels import MULTI, load_assignments, load_sheets

log = logging.getLogger(__name__)

SHEETS = "data/labeling_sheets"


def krippendorff_alpha_nominal(units):
    """units has one entry per text: the values its raters gave, with missing ones left out.

    Returns nan when there is nothing to compare or every rating has the same value.
    """
    o = defaultdict(float)
    for vals in units:
        m = len(vals)
        if m < 2:
            continue
        counts = Counter(vals)
        for c, nc in counts.items():
            for k, nk in counts.items():
                o[(c, k)] += nc * (nk - (c == k)) / (m - 1)
    n_c = defaultdict(float)
    for (c, _), v in o.items():
        n_c[c] += v
    n = sum(n_c.values())
    expected = sum(n_c[c] * n_c[k] for c in n_c for k in n_c if c != k)
    if n <= 1 or expected == 0:
        return float("nan")
    observed = sum(v for (c, k), v in o.items() if c != k)
    return 1 - (n - 1) * observed / expected


def agreement_report(ratings):
    """ratings has one row per text and rater, already limited to rated rows."""
    dup = ratings.duplicated(["comment_id", "annotator"])
    if dup.any():
        raise ValueError(f"a rater has two rows for one text: {list(ratings.loc[dup, 'comment_id'])[:10]}")
    by_text = list(ratings.groupby("comment_id"))

    def alpha(value_of):
        """Krippendorff's alpha for one way of reading a rating, rounded, or None when it is undefined."""
        a = krippendorff_alpha_nominal([[value_of(r) for _, r in g.iterrows()] for _, g in by_text])
        return None if np.isnan(a) else round(a, 4)

    return {
        "texts_with_2plus_ratings": sum(len(g) >= 2 for _, g in by_text),
        "ratings_by_annotator": dict(Counter(ratings["annotator"])),
        "stance": alpha(lambda r: r["stance"]),
        "role_group": alpha(lambda r: r["role_group"]),
        **{field: {lab: alpha(lambda r, lab=lab, field=field: lab in r[field]) for lab in labels}
           for field, labels in MULTI.items()},
    }


def select(ratings, assignments_path, pilot=False, split=None):
    """Keep rated rows, then only pilot texts or one split if asked."""
    ratings = ratings[ratings["stance"].notna()]
    if pilot or split:
        a = load_assignments(assignments_path)
        keep = a["comment_id"][(a["pilot"] == "yes") if pilot else (a["split"] == split)]
        ratings = ratings[ratings["comment_id"].isin(set(keep))]
    log.info("%d rated rows selected", len(ratings))
    return ratings


def main(argv=None):
    """Print the agreement report for the sheets, and write it to a file when asked."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sheets", default=SHEETS, help=f"folder with the labeler_<name>.csv sheets (default {SHEETS})")
    ap.add_argument("--assignments", default=f"{SHEETS}/assignments.csv")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--pilot", action="store_true", help="only the pilot texts")
    group.add_argument("--split", help="only texts in this split, e.g. test")
    ap.add_argument("--out", help="write the results to this JSON file")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    ratings = select(load_sheets(args.sheets), args.assignments, args.pilot, args.split)
    res = agreement_report(ratings)
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
