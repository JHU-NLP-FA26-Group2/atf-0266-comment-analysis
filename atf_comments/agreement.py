"""Agreement on the original double-coded ratings, before disagreements are resolved (codebook section 7.3).

Reads every labeler_<name>_<part>.csv in the finished-sheet folders. Stance and role group get one
nominal Krippendorff's alpha each, and every argument, professional role, personal role and demographic
label gets its own alpha as yes/no. A row counts as rated once its stance is filled in, and a text
needs ratings from two people to count.

The details hold, for each label, the number of positive ratings, the 2 x 2 cells (a both readers yes,
b only the first, c only the second, d both no), raw agreement, positive agreement 2a / (2a + b + c)
and negative agreement 2d / (2d + b + c), next to the SAFETY and LEGAL rollups and the required subtype
notes. A metric whose denominator is zero is written as null, which means undefined, never as 0 or 1.

    python -m atf_comments.agreement --pilot
    python -m atf_comments.agreement --split test --out agreement_test.json
"""
import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from .labels import FINISHED_SHEETS, MULTI, ROLE_GROUPS, ROLLUPS, STANCES, load_assignments, load_sheets

log = logging.getLogger(__name__)

SHEETS = FINISHED_SHEETS
ASSIGNMENTS = "data/labeling_sheets/assignments.csv"
SUBTYPE_NOTES = ["dealer", "buyer", "bereavement"]  # the required subtype notes that get their own check
_NOTE = re.compile(r"\[([a-z_]+):\s*([^\]]*)\]")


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


def _ratio(num, den):
    """num / den rounded to 4 decimals, or None when the denominator is zero (undefined, not 0 or 1)."""
    return round(num / den, 4) if den else None


def two_by_two(pairs):
    """Counts and agreement rates for one yes/no label, from (first reader, second reader) per double-coded text."""
    a = sum(1 for x, y in pairs if x and y)
    b = sum(1 for x, y in pairs if x and not y)
    c = sum(1 for x, y in pairs if not x and y)
    d = sum(1 for x, y in pairs if not x and not y)
    return {"positive_ratings": 2 * a + b + c, "a": a, "b": b, "c": c, "d": d,
            "raw_agreement": _ratio(a + d, a + b + c + d),
            "positive_agreement": _ratio(2 * a, 2 * a + b + c),
            "negative_agreement": _ratio(2 * d, 2 * d + b + c)}


def reader_pairs(units):
    """(first, second) for every two people who rated the same text: the primary read first, then by name."""
    pairs = []
    for rows in units:
        ordered = sorted(rows, key=lambda r: (r.get("role") != "primary", r["annotator"]))
        pairs.extend(combinations(ordered, 2))
    return pairs


def note_value(row, tag):
    """The value of a [tag: value] note on a row, or None when the row has no such note."""
    found = dict(_NOTE.findall(str(row.get("notes") or "")))
    return found[tag].strip() if tag in found else None


def agreement_report(ratings):
    """ratings has one row per text and rater, already limited to rated rows."""
    dup = ratings.duplicated(["comment_id", "annotator"])
    if dup.any():
        raise ValueError(f"a rater has two rows for one text: {list(ratings.loc[dup, 'comment_id'])[:10]}")
    units = [[r for _, r in g.iterrows()] for _, g in ratings.groupby("comment_id")]
    pairs = reader_pairs(units)

    def alpha(value_of, rows_per_text=units):
        """Krippendorff's alpha for one way of reading a rating, rounded, or None when it is undefined."""
        a = krippendorff_alpha_nominal([[value_of(r) for r in rows] for rows in rows_per_text])
        return None if np.isnan(a) else round(a, 4)

    def yes_no(value_of):
        """The 2 x 2 counts, the three agreement rates and alpha for one yes/no reading of a rating."""
        return {**two_by_two([(bool(value_of(x)), bool(value_of(y))) for x, y in pairs]), "alpha": alpha(value_of)}

    def one_label(field, labels):
        """A field with one label per text: overall agreement, each label against the rest, and the cross table."""
        cells = Counter((x[field], y[field]) for x, y in pairs)
        return {"raw_agreement": _ratio(sum(n for (p, q), n in cells.items() if p == q), len(pairs)),
                "alpha": alpha(lambda r: r[field]),
                "by_label": {lab: yes_no(lambda r, lab=lab: r[field] == lab) for lab in labels},
                "cross_table": {"labels": labels,
                                "rows_first_cols_second": [[cells[p, q] for q in labels] for p in labels]}}

    def subtype(tag):
        """Agreement on a subtype note's value over the texts where both readers wrote that note."""
        both = [(p, q) for p, q in ((note_value(x, tag), note_value(y, tag)) for x, y in pairs)
                if p is not None and q is not None]
        same = sum(p == q for p, q in both)
        return {"texts_where_both_wrote_it": len(both), "same_value": same, "raw_agreement": _ratio(same, len(both)),
                "alpha": alpha(lambda v: v, [list(pq) for pq in both])}

    details = {
        "stance": one_label("stance", STANCES),
        "role_group": one_label("role_group", ROLE_GROUPS),
        **{field: {lab: yes_no(lambda r, lab=lab, field=field: lab in r[field]) for lab in labels}
           for field, labels in MULTI.items()},
        "rollups": {name: yes_no(lambda r, parts=parts: any(p in r["arguments"] for p in parts))
                    for name, parts in ROLLUPS.items()},
        "subtype_notes": {tag: subtype(tag) for tag in SUBTYPE_NOTES},
    }
    return {
        "texts_with_2plus_ratings": sum(len(rows) >= 2 for rows in units),
        "ratings_by_annotator": dict(Counter(ratings["annotator"])),
        "texts_by_reader_pair": dict(Counter(" + ".join(sorted((x["annotator"], y["annotator"]))) for x, y in pairs)),
        "stance": details["stance"]["alpha"],
        "role_group": details["role_group"]["alpha"],
        **{field: {lab: details[field][lab]["alpha"] for lab in labels} for field, labels in MULTI.items()},
        "details": details,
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
    ap.add_argument("--sheets", nargs="+", default=SHEETS,
                    help=f"folders with the labeler_<name>_<part>.csv sheets (default {' '.join(SHEETS)})")
    ap.add_argument("--assignments", default=ASSIGNMENTS)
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
