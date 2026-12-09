import csv
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

from atf_comments.adjudication import (FIXTURE_RULE, LOG_COLUMNS, OTHER_RULE, RULES, final_labels, label_definitions, main,
                                       mark_quotes, open_decisions, read_log, read_logs, write_packet)
from atf_comments.labels import FIELDS, MULTI, STANCES, load_assignments, load_labels, load_sheets

# Made-up texts. t1 and t2 are test texts read twice, p1 is a pilot text read twice, s1 is a train text read once.
TEXT = {"t1": "Made-up text one about parcel lockers.\n-----\nSecond line of it.",
        "t2": "Made-up text two about ferry timetables.",
        "p1": "Made-up text three about kite festivals.", "s1": "Made-up text four about tide charts."}
NONE = "none disclosed"


def sheet_row(cid, role, stance, arguments, quotes):
    """One labeled sheet row with no roles."""
    return [cid, "main1", role, TEXT[cid], stance, arguments, quotes, NONE, NONE, NONE, "N/A", ""]


def write_sheets(folder):
    """Sheets for amy, bo and cy. The reads differ on t1 (stance, and access) and on p1 (rights), and agree on t2."""
    sheets = {
        "labeler_amy_main.csv": [sheet_row("t1", "primary", "oppose", "safety;access",
                                           '[safety]: "parcel lockers" || [access]: "text one"'),
                                 sheet_row("s1", "primary", "support", "rights", '[rights]: "tide charts"')],
        "labeler_bo_main.csv": [sheet_row("t1", "second", "revisions needed", "safety", '[safety]: "parcel lockers"'),
                                sheet_row("t2", "primary", "oppose", "safety", '[safety]: "ferry timetables"')],
        "labeler_cy_main.csv": [sheet_row("t2", "second", "oppose", "safety", '[safety]: "text two"')],
        "labeler_amy_pilot.csv": [sheet_row("p1", "primary", "oppose", "access", '[access]: "kite festivals"')],
        "labeler_cy_pilot.csv": [sheet_row("p1", "second", "oppose", "access;rights",
                                           '[access]: "kite festivals" || [rights]: "text three"')],
    }
    for name, rows in sheets.items():
        pd.DataFrame(rows, columns=["comment_id", "batch", "role", "text"] + FIELDS).to_csv(folder / name, index=False)
    (folder / "assignments.csv").write_text(
        "comment_id,cluster,split,pilot\nt1,1,test,no\nt2,2,test,no\ns1,3,train,no\np1,4,dev,yes\n", encoding="utf-8")
    return load_sheets(folder), load_assignments(folder / "assignments.csv")


def decide(folder, decisions):
    """Fill in final for the given (comment_id, field, label) keys in the logs of a folder."""
    for path in folder.glob("adjudication_*.csv"):
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            key = (row["comment_id"], row["field"], row["label"])
            if key in decisions:
                row.update(final=decisions[key], rule_cited="a rule", decided_by="pair")
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)


ALL = {("t1", "stance", ""): "revisions needed", ("t1", "arguments", "access"): "no", ("p1", "arguments", "rights"): "Yes"}


def test_open_decisions_list_each_difference(tmp_path):
    """One row for a stance that differs and one per label only one reader has, test texts first, the primary read first."""
    rows = open_decisions(*write_sheets(tmp_path))
    assert [(r["part"], r["comment_id"], r["field"], r["label"]) for r in rows] == [
        ("test", "t1", "stance", ""), ("test", "t1", "arguments", "access"), ("pilot", "p1", "arguments", "rights")]
    stance, access, rights = rows
    assert (stance["primary_reader"], stance["primary_value"], stance["second_value"]) == ("amy", "oppose", "revisions needed")
    assert (access["primary_value"], access["second_value"], access["primary_quote"], access["second_quote"]) == (
        "yes", "no", "text one", "")
    assert (rights["primary_value"], rights["second_reader"], rights["second_value"], rights["second_quote"]) == (
        "no", "cy", "yes", "text three")
    assert all(r["final"] == "" for r in rows)


def test_packet_has_a_log_and_a_reading_file_per_pair_and_keeps_an_existing_log(tmp_path):
    """Each pair gets a blank log and a reading file with the text, and a second run does not overwrite a log."""
    ratings, assignments = write_sheets(tmp_path)
    folder = tmp_path / "adjudication"
    summary = write_packet(folder, ratings, assignments, by="pair")
    assert summary == {"amy_bo": {"decisions": 2, "texts": {"test": 1}}, "amy_cy": {"decisions": 1, "texts": {"pilot": 1}}}
    assert sorted(p.name for p in folder.iterdir()) == ["adjudication_amy_bo.csv", "adjudication_amy_cy.csv",
                                                        "reading_amy_bo.md", "reading_amy_cy.md"]
    with open(folder / "adjudication_amy_bo.csv", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == LOG_COLUMNS and all(row["final"] == "" for row in reader)
    page = (folder / "reading_amy_bo.md").read_text(encoding="utf-8")
    assert "## 1 of 1. t1 (test, 11 words)" in page and "Made-up text one about parcel lockers." in page
    assert "\\-----" in page  # a line of dashes in a comment must not turn the line above it into a heading
    assert "Both readers have: arguments safety." in page
    with pytest.raises(FileExistsError):
        write_packet(folder, ratings, assignments, by="pair")


def test_nothing_is_written_while_a_decision_is_open(tmp_path):
    """Open decisions are counted per pair, and the command refuses to write the final file."""
    ratings, assignments = write_sheets(tmp_path)
    folder = tmp_path / "adjudication"
    write_packet(folder, ratings, assignments, by="pair")
    _, summary = final_labels(ratings, assignments, read_logs(folder))
    assert summary["open"] == {"amy_bo": 2, "amy_cy": 1} and summary["decisions"] == 3
    out = tmp_path / "final.csv"
    args = ["--sheets", str(tmp_path), "--assignments", str(tmp_path / "assignments.csv"), "--folder", str(folder)]
    assert main(["final", *args, "--out", str(out)]) == 1 and not out.exists()
    decide(folder, {key: value for key, value in ALL.items() if key[0] == "t1"})
    assert main(["final", *args, "--out", str(out), "--split", "test"]) == 0  # the open pilot decision is out of scope
    assert list(load_labels(out)["comment_id"]) == ["t1", "t2"]


def test_final_labels_apply_the_decisions(tmp_path):
    """One read is kept, two reads that agree are kept, and a decision replaces the stance or keeps or drops a label."""
    ratings, assignments = write_sheets(tmp_path)
    folder = tmp_path / "adjudication"
    write_packet(folder, ratings, assignments, by="pair")
    decide(folder, ALL)
    rows, summary = final_labels(ratings, assignments, read_logs(folder))
    final = {r["comment_id"]: r for r in rows}
    assert (final["t1"]["stance"], final["t1"]["arguments"]) == ("revisions needed", "safety")
    assert final["t1"]["source"] == "adjudicated"
    assert (final["t2"]["stance"], final["t2"]["arguments"], final["t2"]["source"]) == ("oppose", "safety", "two reads agree")
    assert (final["s1"]["arguments"], final["s1"]["source"], final["s1"]["readers"]) == ("rights", "one read", "amy")
    assert (final["p1"]["arguments"], final["p1"]["readers"]) == ("access;rights", "amy;cy")
    assert final["t1"]["professional_roles"] == "none disclosed"
    assert summary["open"] == {} and summary["source"] == {"adjudicated": 2, "two reads agree": 1, "one read": 1}
    assert summary["decided_by"] == {"pair": 3} and summary["without_rule"] == 0
    assert summary["kept_label_without_quote"] == 1  # rights was kept on p1 with no supporting quote typed in


@pytest.mark.parametrize("key, value, message", [
    (("t1", "arguments", "access"), "maybe", "final must be yes or no"),
    (("t1", "stance", ""), "yes", "final must be one of"),
])
def test_a_wrong_final_value_is_refused(tmp_path, key, value, message):
    """A label row takes yes or no and a stance row takes a stance."""
    ratings, assignments = write_sheets(tmp_path)
    folder = tmp_path / "adjudication"
    write_packet(folder, ratings, assignments, by="pair")
    decide(folder, {**ALL, key: value})
    with pytest.raises(ValueError, match=message):
        final_labels(ratings, assignments, read_logs(folder))


def test_a_row_the_readers_do_not_differ_on_is_refused(tmp_path):
    """The log only settles differences: a row for a label both readers have, or a repeated row, is an error."""
    ratings, assignments = write_sheets(tmp_path)
    folder = tmp_path / "adjudication"
    write_packet(folder, ratings, assignments, by="pair")
    decide(folder, ALL)
    blank = dict.fromkeys(LOG_COLUMNS, "")
    extra = blank | {"part": "test", "comment_id": "t2", "field": "arguments", "label": "safety", "final": "no"}
    repeat = blank | {"part": "test", "comment_id": "t1", "field": "stance", "final": "oppose"}
    for row, message in [(extra, "do not differ on arguments safety"), (repeat, "the same decision is also at")]:
        logs = read_logs(folder) + [{**row, "_where": "added line"}]
        with pytest.raises(ValueError, match=message):
            final_labels(ratings, assignments, logs)


def test_each_decision_goes_to_the_person_who_did_not_read_the_text(tmp_path):
    """By default a pair's decisions go in the third coder's log, and that person's reading file names nobody."""
    ratings, assignments = write_sheets(tmp_path)
    folder = tmp_path / "adjudication"
    summary = write_packet(folder, ratings, assignments)
    assert summary == {"bo": {"decisions": 1, "texts": {"pilot": 1}}, "cy": {"decisions": 2, "texts": {"test": 1}}}
    mine = read_log(folder / "adjudication_cy.csv")
    assert [(r["comment_id"], r["field"]) for r in mine] == [("t1", "stance"), ("t1", "arguments")]
    page = (folder / "reading_cy.md").read_text(encoding="utf-8")
    assert "- stance: one reader chose oppose, the other chose revisions needed." in page
    assert '- arguments, access: one reader chose it, the other did not. Quote: "text one"' in page
    assert not re.search(r"\b(amy|bo)\b", page)


def test_a_decision_marked_discuss_stays_open(tmp_path):
    """discuss is an answer the team still has to settle, so the final labels wait for it."""
    ratings, assignments = write_sheets(tmp_path)
    folder = tmp_path / "adjudication"
    write_packet(folder, ratings, assignments)
    decide(folder, {**ALL, ("t1", "arguments", "access"): "discuss"})
    _, summary = final_labels(ratings, assignments, read_logs(folder))
    assert summary["open"] == {"cy": 1} and summary["to_discuss"] == 1


def test_quotes_are_marked_where_they_appear():
    """Each quote is highlighted once, the text is escaped, and a quote that is not there or overlaps is skipped."""
    assert mark_quotes("a <b> c d", ["c d", "missing", "<b>"]) == "a <mark>&lt;b&gt;</mark> <mark>c d</mark>"
    assert mark_quotes("one two three", ["one two", "two three"]) == "<mark>one two</mark> three"


def test_every_label_has_a_definition_and_a_rule_menu():
    """The locked prompt defines every stance and label, and every field's rule menu ends with the two open choices."""
    definitions = label_definitions()
    wanted = [("stance", stance) for stance in STANCES] + [(field, label) for field in MULTI for label in MULTI[field]]
    assert [key for key in wanted if not definitions.get(key)] == []
    assert set(RULES) == {"stance", *MULTI} and all(menu[-2:] == [FIXTURE_RULE, OTHER_RULE] for menu in RULES.values())


def test_the_notebook_checks_the_answers_and_saves_the_log(tmp_path, monkeypatch):
    """Running the adjudication notebook's cells shows a person their text, refuses a blank answer and saves the rest."""
    pytest.importorskip("ipywidgets")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")  # the notebook finds its root by this file
    sheets = tmp_path / "data" / "main_labels"
    sheets.mkdir(parents=True)
    write_packet(tmp_path / "data" / "adjudication", *write_sheets(sheets))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))  # the notebook puts its root on the path
    notebook = json.loads((Path(__file__).parent.parent / "notebooks" / "adjudicate.ipynb").read_text(encoding="utf-8"))
    ns = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            exec(re.sub(r'PERSON = "\w+"', 'PERSON = "cy"', "".join(cell["source"])), ns)
    assert ns["IDS"] == ["t1"] and len(ns["state"]["controls"]) == 2
    ns["on_save"](None)
    assert "pick an answer" in ns["status"].value
    (_, stance, stance_rule, _, _), (_, label, label_rule, words, note) = ns["state"]["controls"]
    assert [saved for _, saved in stance.options] == ["oppose", "revisions needed", "discuss"]
    assert list(label.options) == [("Yes, the label applies", "yes"), ("No, it does not apply", "no"),
                                   ("Not sure, take it to the team", "discuss")]
    asked = ns["decisions"].children[1].children[0].value  # the question, what the readers chose, and the definition
    assert "Does the label access (arguments) apply to this comment?" in asked and "One reader chose it" in asked
    assert html.escape(label_definitions()["arguments", "access"]) in asked
    stance.value, stance_rule.value = "oppose", RULES["stance"][0]
    label.value = "yes"
    assert words.value == "text one"  # the supporting quote starts from the reader's quote
    words.value = "not in the comment"
    label_rule.value = FIXTURE_RULE
    ns["on_save"](None)
    assert "say which one in the note" in ns["status"].value
    note.value, label_rule.value = "", RULES["arguments"][0]
    ns["on_save"](None)
    assert "word for word" in ns["status"].value
    words.value = "parcel lockers"
    ns["on_save"](None)
    saved = read_log(tmp_path / "data" / "adjudication" / "adjudication_cy.csv")
    assert [(r["final"], r["decided_by"], r["supporting_quote"]) for r in saved] == [("oppose", "cy", ""),
                                                                                     ("yes", "cy", "parcel lockers")]
    assert saved[1]["rule_cited"] == RULES["arguments"][0] and "You are done" in ns["status"].value
