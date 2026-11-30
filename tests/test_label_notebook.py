import csv
import json
import re
import sys
from pathlib import Path

import select_for_labeling as sel
from atf_comments.validate import row_from_record

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "label.ipynb"
SAVED = {"stance": "oppose", "arguments": ["safety"], "arguments_evidence": '[safety]: "gun shops"',
         "professional_roles": ["none disclosed"], "personal_roles": ["none disclosed"], "demographics": ["none disclosed"],
         "roles_evidence": "N/A", "notes": ""}


def test_notebook_reopens_a_sheet_whose_rows_are_all_labeled(tmp_path, monkeypatch):
    """The labeling notebook opens a sheet whose rows are all labeled, at its first row."""
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    setup = "".join(cells[0]["source"])
    person, part = (re.search(rf'^{name} = "(\w+)"', setup, re.M).group(1) for name in ("PERSON", "PART"))
    sheets = tmp_path / "data" / "labeling_sheets"
    sheets.mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("")
    first = {"comment_id": "c1", "batch": "pilot", "role": "primary", "text": "I worry about gun shops closing.",
             **row_from_record(SAVED)}
    with open(sheets / f"labeler_{person}_{part}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["comment_id", "batch", "role", "text"] + sel.LABEL_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(first)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    scope = {}
    exec(setup, scope)
    exec("".join(cells[1]["source"]), scope)
    assert scope["state"]["i"] == 0  # nothing is left to label, so it opens at the first row
    assert scope["stance"].value == "oppose" and scope["arguments"].value == ("safety",)
