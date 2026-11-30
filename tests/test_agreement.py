import math

import numpy as np
import pandas as pd
import pytest

from atf_comments.agreement import agreement_report, krippendorff_alpha_nominal, select
from atf_comments.labels import FIELDS, load_sheets

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability": 4 coders, 12 units with
# missing values. The published nominal alpha is 0.743.
CODERS = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
]
UNITS = [[c[u] for c in CODERS if c[u] is not None] for u in range(12)]


def test_published_example():
    """Krippendorff's alpha reproduces the published worked example (0.743)."""
    assert round(krippendorff_alpha_nominal(UNITS), 3) == 0.743


def test_matches_krippendorff_package():
    """Our alpha equals the krippendorff package's on the same ratings."""
    kd = pytest.importorskip("krippendorff")
    data = np.array([[np.nan if v is None else v for v in c] for c in CODERS], dtype=float)
    assert math.isclose(krippendorff_alpha_nominal(UNITS),
                        kd.alpha(reliability_data=data, level_of_measurement="nominal"), abs_tol=1e-9)


def test_perfect_and_undefined():
    """Units that fully agree give 1.0; units with no variation, or none rated twice, give NaN."""
    assert krippendorff_alpha_nominal([["a", "a"], ["b", "b"]]) == 1.0
    assert math.isnan(krippendorff_alpha_nominal([["a", "a"], ["a", "a"]]))
    assert math.isnan(krippendorff_alpha_nominal([["a"], ["b"]]))


def write_sheets(folder):
    """Write pilot and main sheets for three people over pilot texts p1 to p3 and test text t1, plus assignments.csv."""
    cols = ["comment_id", "batch", "role", "text"] + FIELDS
    sheets = {  # comment_id, stance, arguments, professional_roles, personal_roles
        "beks": [["p1", "oppose", "safety", "dealer", "none disclosed"],
                 ["p2", "support", "access", "none disclosed", "none disclosed"],
                 ["t1", "oppose", "screening", "none disclosed", "none disclosed"]],
        "dontavious": [["p1", "oppose", "safety;screening", "dealer", "none disclosed"],
                       ["p3", "support", "rights", "none disclosed", "firearm_owner"]],
        "david": [["p2", "revisions needed", "access", "", ""], ["p3", "support", "rights", "none disclosed", "firearm_owner"],
                  ["t1", "", "", "", ""]],
    }
    for name, rows in sheets.items():  # pilot and main sheets per person, like select_for_labeling.py writes
        for part, batch in [("pilot", "pilot"), ("main", "main1")]:
            part_rows = [row for row in rows if row[0].startswith("p") == (part == "pilot")]
            pd.DataFrame([[cid, batch, "primary", "text", s, a, "", pro, per, "none disclosed" if s else "", "", ""]
                          for cid, s, a, pro, per in part_rows],
                         columns=cols).to_csv(folder / f"labeler_{name}_{part}.csv", index=False)
    (folder / "assignments.csv").write_text(
        "comment_id,cluster,split,pilot\np1,1,train,yes\np2,2,dev,yes\np3,3,train,yes\nt1,4,test,no\n", encoding="utf-8")


def test_pilot_report_from_sheets(tmp_path):
    """The pilot report counts the texts that have two or more ratings."""
    write_sheets(tmp_path)
    ratings = select(load_sheets(tmp_path), tmp_path / "assignments.csv", pilot=True)
    res = agreement_report(ratings)
    assert res["texts_with_2plus_ratings"] == 3
    assert res["role_group"] == 1.0
    assert res["arguments"]["rights"] == 1.0
    assert res["stance"] < 1.0
    assert res["professional_roles"]["lawyer"] is None  # never used, so alpha is undefined
    assert res["demographics"]["woman"] is None


def test_unrated_rows_are_left_out(tmp_path):
    """Rows without a stance are not counted as ratings."""
    write_sheets(tmp_path)
    ratings = select(load_sheets(tmp_path), tmp_path / "assignments.csv", split="test")
    assert list(ratings["annotator"]) == ["beks"]
    assert agreement_report(ratings)["texts_with_2plus_ratings"] == 0
