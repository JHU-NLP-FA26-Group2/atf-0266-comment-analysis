import copy
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from atf_comments.labels import FIELDS, load_labels
from atf_comments.validate import (NA, format_evidence, parse_evidence, record_from_row, row_from_record,
                                   validate)

FIXTURES = json.loads((Path(__file__).parent / "fixtures" / "codebook_v1.0_fixtures.json").read_text(encoding="utf-8"))
CASES = {f["id"]: f for f in FIXTURES["fixtures"]}


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_codebook_fixture_passes(case_id):
    """Every codebook fixture's annotation validates against its own comment with no problems."""
    case = CASES[case_id]
    assert validate(case["annotation"], case["comment"]) == []


def test_all_16_fixtures_are_there():
    """All 16 codebook fixtures are present."""
    assert sorted(CASES) == [f"G{n:02d}" for n in range(1, 17)]


def test_a_delimiter_inside_a_quote_does_not_split_it():
    """Fixture G12 has ' || ' inside a quote: it parses as one evidence entry with the quote intact."""
    entries = parse_evidence(CASES["G12"]["annotation"]["arguments_evidence"])
    assert len(entries) == 1
    assert '"check || ship"' in entries[0][1]


def test_evidence_written_and_read_back_is_unchanged():
    """Evidence with a quoted ' || ', a backslash and an apostrophe survives writing and reading; an empty list is N/A."""
    entries = [("safety", 'He said "no || way" here'), ("access", "back\\slash and ' quote"), ("rights", "plain")]
    s = format_evidence(entries)
    assert s.count(" || ") == 3  # two separators plus the one inside the first quote
    assert parse_evidence(s) == entries
    assert format_evidence([]) == NA and parse_evidence(NA) == []


@pytest.mark.parametrize("reader", ["csv", "pandas"])
def test_sheet_rows_survive_a_csv_round_trip(tmp_path, reader):
    """Sheet rows survive being written and read back as CSV, N/A included."""
    path = tmp_path / "labeler_x_pilot.csv"
    rows = [{"comment_id": cid, "text": c["comment"], **row_from_record(c["annotation"])} for cid, c in CASES.items()]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["comment_id", "text"] + FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    if reader == "csv":
        with open(path, newline="", encoding="utf-8") as fh:
            back = list(csv.DictReader(fh))
    else:
        back = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    for row in back:
        case = CASES[row["comment_id"]]
        record = record_from_row(row)
        assert validate(record, row["text"]) == []
        assert {f: sorted(v) if isinstance(v, list) else v for f, v in record.items()} == \
               {f: sorted(v) if isinstance(v, list) else v for f, v in case["annotation"].items()}
    assert (pd.read_csv(path, dtype=str, keep_default_na=False)["roles_evidence"] == NA).sum() == 6  # G02 G04 G07 G09 G15 G16
    df = load_labels(path)
    assert df.set_index("comment_id").loc["G01", "role_group"] == "dealer"


def broken(case_id, **changes):
    """Validate a fixture's annotation after changing some of its fields."""
    case = CASES[case_id]
    record = copy.deepcopy(case["annotation"])
    record.update(changes)
    return validate(record, case["comment"])


@pytest.mark.parametrize("case_id, changes, expected", [
    ("G01", {"stance": "mixed/conditional"}, "stance must be one of"),
    ("G01", {"professional_roles": ["dealer", "none disclosed"]}, "cannot be combined"),
    ("G01", {"personal_roles": []}, "needs at least one label"),
    ("G01", {"notes": ""}, "dealer needs a [dealer: ...] note"),
    ("G01", {"notes": "[dealer: kiosk]"}, "must be one of"),
    ("G01", {"notes": "[dealer: storefront] seems like a dealer"}, "only hold [tag: value]"),
    ("G01", {"arguments_evidence": '[screening]: "A webcam cannot detect the smell..." || '
                                   '[safety]: "Guns left on porches could be stolen."'}, "not in the comment"),
    ("G01", {"arguments_evidence": '[screening]: "A webcam cannot detect the smell of alcohol."'}, "no quote for ['safety']"),
    ("G01", {"arguments_evidence": NA}, "need quotes"),
    ("G01", {"roles_evidence": '[lawyer]: "As a storefront FFL dealer"'}, "not a selected label"),
    ("G01", {"roles_evidence": "As a storefront FFL dealer"}, "does not start with [label]"),
    ("G02", {"roles_evidence": ""}, "must be N/A"),
    ("G04", {"notes": ""}, "needs [arguments: none]"),
    ("G04", {"arguments_evidence": ""}, "must be N/A"),
    ("G05", {"notes": "[buyer: first_time]"}, "prospective_buyer is not selected"),
    ("G08", {"notes": ""}, "bereaved needs a [bereavement: ...] note"),
    ("G13", {"notes": "[arguments: none]"}, "arguments is not empty"),
    ("G13", {"personal_roles": ["firearm_owner", "gun_nut"]}, "unknown labels"),
])
def test_broken_annotations_are_caught(case_id, changes, expected):
    """Each kind of broken annotation is caught with the expected message."""
    problems = broken(case_id, **changes)
    assert any(expected in p for p in problems), problems


def test_missing_or_extra_fields_are_caught():
    """Dropping 'notes' is reported as missing, and adding a 'roles' field is reported as extra."""
    record = dict(CASES["G02"]["annotation"])
    del record["notes"]
    assert "missing ['notes']" in validate(record, CASES["G02"]["comment"])[0]
    record = {**CASES["G02"]["annotation"], "roles": ["dealer"]}
    assert "extra ['roles']" in validate(record, CASES["G02"]["comment"])[0]
