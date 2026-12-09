import math

import numpy as np
import pandas as pd
import pytest

from atf_comments.agreement import agreement_report, krippendorff_alpha_nominal, select, two_by_two
from atf_comments.labels import FIELDS, STANCES, load_sheets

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


def test_two_by_two_counts_and_rates():
    """The cells count each kind of pair, and the rates follow the codebook's formulas."""
    res = two_by_two([(True, True), (True, True), (True, False), (False, True), (False, False)])
    assert (res["a"], res["b"], res["c"], res["d"]) == (2, 1, 1, 1)
    assert res["positive_ratings"] == 6
    assert res["raw_agreement"] == 0.6
    assert res["positive_agreement"] == round(4 / 6, 4)
    assert res["negative_agreement"] == 0.5


def test_a_zero_denominator_is_undefined():
    """A label nobody used has no positive agreement, one everybody used has no negative agreement."""
    never = two_by_two([(False, False), (False, False)])
    assert never["positive_agreement"] is None and never["negative_agreement"] == 1.0
    always = two_by_two([(True, True)])
    assert always["negative_agreement"] is None and always["positive_agreement"] == 1.0
    assert two_by_two([])["raw_agreement"] is None


def test_details_from_sheets(tmp_path):
    """The details give the cells, the rates, the rollups and the stance cross table for the pilot texts."""
    write_sheets(tmp_path)
    res = agreement_report(select(load_sheets(tmp_path), tmp_path / "assignments.csv", pilot=True))
    assert res["texts_by_reader_pair"] == {"beks + dontavious": 1, "beks + david": 1, "david + dontavious": 1}
    d = res["details"]
    screening = d["arguments"]["screening"]  # only dontavious, the second name on p1, has it
    assert (screening["a"], screening["b"], screening["c"], screening["d"]) == (0, 0, 1, 2)
    assert screening["positive_agreement"] == 0.0 and screening["negative_agreement"] == 0.8
    assert d["arguments"]["rights"]["raw_agreement"] == 1.0 and d["arguments"]["rights"]["alpha"] == 1.0
    lawyer = d["professional_roles"]["lawyer"]  # never used: undefined, not 0 or 1
    assert lawyer["positive_agreement"] is None and lawyer["alpha"] is None and lawyer["d"] == 3
    assert (d["rollups"]["SAFETY"]["a"], d["rollups"]["SAFETY"]["d"]) == (1, 2)  # safety vs safety;screening on p1
    assert (d["rollups"]["LEGAL"]["a"], d["rollups"]["LEGAL"]["d"]) == (1, 2)
    assert d["stance"]["raw_agreement"] == round(2 / 3, 4) and d["stance"]["alpha"] == res["stance"]
    assert d["stance"]["cross_table"]["labels"] == STANCES
    assert d["stance"]["cross_table"]["rows_first_cols_second"][0] == [1, 0, 1, 0]  # support, then support vs revisions needed
    assert d["subtype_notes"]["dealer"]["texts_where_both_wrote_it"] == 0
    assert d["subtype_notes"]["dealer"]["raw_agreement"] is None


def rating(cid, annotator, role, arguments=(), notes=""):
    """One rated row in the shape load_sheets returns."""
    return {"comment_id": cid, "annotator": annotator, "role": role, "stance": "oppose", "role_group": "dealer",
            "arguments": frozenset(arguments), "professional_roles": frozenset({"dealer"}),
            "personal_roles": frozenset(), "demographics": frozenset(), "notes": notes}


def test_the_primary_read_comes_first_and_subtype_notes_are_compared():
    """b counts a label only the primary read has, c only the second read, and dealer notes are compared by value."""
    ratings = pd.DataFrame([rating("t1", "zed", "primary", ["safety"], "[dealer: storefront]"),
                            rating("t1", "amy", "second", [], "[dealer: storefront]"),
                            rating("t2", "amy", "primary", [], "[dealer: online]"),
                            rating("t2", "zed", "second", ["access"], "[dealer: both]")])
    d = agreement_report(ratings)["details"]
    assert (d["arguments"]["safety"]["b"], d["arguments"]["safety"]["c"]) == (1, 0)
    assert (d["arguments"]["access"]["b"], d["arguments"]["access"]["c"]) == (0, 1)
    dealer = d["subtype_notes"]["dealer"]
    assert (dealer["texts_where_both_wrote_it"], dealer["same_value"], dealer["raw_agreement"]) == (2, 1, 0.5)
    assert d["subtype_notes"]["buyer"]["texts_where_both_wrote_it"] == 0
