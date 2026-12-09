import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from atf_comments.labels import (ARGUMENTS, BUCKETS, DEMOGRAPHICS, FIELDS, NONE_DISCLOSED, PERSONAL_ROLES,
                                 PROFESSIONAL_ROLES, STANCES, join_labels, load_sheets, parse_multi, parse_stance,
                                 role_group)

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "label.ipynb"


def test_label_lists_have_the_codebook_sizes():
    """4 stances, 12 arguments, 14, 13 and 11 bucket labels counting none disclosed, 8 fields, and no label name used twice."""
    # codebook section 2.1: 4 stances, 12 arguments, 14 / 13 / 11 bucket labels counting none disclosed
    assert len(STANCES) == 4 and len(ARGUMENTS) == 12
    assert [len(labels) + 1 for labels in BUCKETS.values()] == [14, 13, 11]
    assert len(FIELDS) == 8
    every = STANCES + ARGUMENTS + PROFESSIONAL_ROLES + PERSONAL_ROLES + DEMOGRAPHICS
    assert len(every) == len(set(every))  # no label name is used twice, so a quote's [label] is never ambiguous
    assert NONE_DISCLOSED not in every


def test_the_notebook_takes_its_options_from_the_package():
    """The notebook imports its lists from labels and validate, and defines no STANCE or ROLES list of its own."""
    code = "".join(src for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
                   if c["cell_type"] == "code" for src in c["source"])
    assert "from atf_comments.labels import" in code and "from atf_comments.validate import" in code
    assert "STANCE = [" not in code and "ROLES = [" not in code  # no second copy of the lists


def test_the_notebook_imports_work_without_the_scoring_libraries():
    """The notebook's imports still work when pandas, numpy and scikit-learn are missing."""
    blocked = "import sys; sys.modules.update(pandas=None, numpy=None, sklearn=None); "
    done = subprocess.run([sys.executable, "-c", blocked + "import atf_comments.labels, atf_comments.validate"],
                          cwd=NOTEBOOK.parents[1], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_stance_cells():
    """'Revisions Needed' parses despite its case; a blank cell is None, and 'mixed/conditional' is an unknown stance."""
    assert parse_stance("Revisions Needed") == "revisions needed"
    assert parse_stance(" no  discernible stance ") == "no discernible stance"
    assert parse_stance("") is None
    with pytest.raises(ValueError, match="unknown stance"):
        parse_stance("mixed/conditional")


def test_multi_label_cells():
    """'safety;dealer_economics' gives two labels; blank and 'none disclosed' give none; unknown 'veteran' raises."""
    assert parse_multi("safety;dealer_economics", ARGUMENTS, "arguments") == {"safety", "dealer_economics"}
    assert parse_multi("", ARGUMENTS, "arguments") == frozenset()
    assert parse_multi("none disclosed", PROFESSIONAL_ROLES, "professional_roles") == frozenset()
    with pytest.raises(ValueError, match="unknown professional_roles label"):
        parse_multi("dealer;veteran", PROFESSIONAL_ROLES, "professional_roles")


def test_role_group_dealer_first_and_demographics_left_out():
    """A dealer outranks other roles, and demographics do not count as a role."""
    assert role_group({"dealer", "lawyer"}, {"firearm_owner"}) == "dealer"
    assert role_group({"lawyer"}, set()) == "other role"
    assert role_group(set(), {"parent_caregiver"}) == "other role"
    assert role_group(set(), set()) == "no role"


def test_join_keeps_the_codebook_order():
    """Joined labels come out in codebook order."""
    assert join_labels({"rights", "screening", "access"}) == "screening;access;rights"
    assert join_labels({"man", "dealer", "firearm_owner"}) == "dealer;firearm_owner;man"


def test_sheets_get_the_annotator_from_the_file_name(tmp_path):
    """Each sheet's annotator comes from its file name, and a person's pilot and main sheets share one."""
    cols = ["comment_id", "batch", "role", "text"] + FIELDS
    for name, cid, stance in [("beks_main", "c2", "support"), ("beks_pilot", "c1", "oppose"), ("david_pilot", "c1", "")]:
        pd.DataFrame([[cid, "pilot", "primary", "text", stance, "safety", '[safety]: "x"', "none disclosed",
                       "none disclosed", "none disclosed", "N/A", ""]],
                     columns=cols).to_csv(tmp_path / f"labeler_{name}.csv", index=False)
    df = load_sheets(tmp_path)
    assert list(df["annotator"]) == ["beks", "beks", "david"]
    assert df.loc[1, "stance"] == "oppose" and df.loc[2, "stance"] is None
    assert df.loc[1, "role_group"] == "no role"
    assert df.loc[1, "roles_evidence"] == "N/A"


def test_sheets_are_read_from_several_folders_and_a_repeated_sheet_is_refused(tmp_path):
    """Pilot and main sheets can sit in different folders, and the same sheet in two folders is an error."""
    cols = ["comment_id", "batch", "role", "text"] + FIELDS
    row = [["c1", "pilot", "primary", "text", "oppose", "safety", '[safety]: "x"', "none disclosed",
            "none disclosed", "none disclosed", "N/A", ""]]
    pilot, main = tmp_path / "pilot", tmp_path / "main"
    for folder, name in [(pilot, "beks_pilot"), (main, "beks_main"), (main, "david_main")]:
        folder.mkdir(exist_ok=True)
        pd.DataFrame(row, columns=cols).to_csv(folder / f"labeler_{name}.csv", index=False)
    assert sorted(load_sheets([pilot, main])["annotator"]) == ["beks", "beks", "david"]
    assert list(load_sheets(str(main))["annotator"]) == ["beks", "david"]
    pd.DataFrame(row, columns=cols).to_csv(pilot / "labeler_david_main.csv", index=False)
    with pytest.raises(ValueError, match="more than one folder"):
        load_sheets([pilot, main])
