import csv
import json
import random
from collections import Counter

import pytest

import select_for_labeling as sel

TEMPLATE_IDS = {f"c{i}" for i in range(600, 608)}


def read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    """Run the sampler once on 600 distinct comments, a template of 8 copies and one near-duplicate pair."""
    tmp = tmp_path_factory.mktemp("sampler")
    rng = random.Random(1)
    vocab = [f"w{i}" for i in range(400)]
    texts = [" ".join(rng.sample(vocab, 30)) for _ in range(600)]
    texts += ["this template text is long enough to keep as one template letter for the test"] * 8
    texts += [texts[0] + " plus"]
    with open(tmp / "comments.jsonl", "w", encoding="utf-8") as fh:
        for i, text in enumerate(texts):
            fh.write(json.dumps({"id": f"c{i}", "comment": text, "organization": None}) + "\n")
    mp = pytest.MonkeyPatch()
    mp.setattr("sys.argv", ["x", str(tmp / "comments.jsonl"), str(tmp / "out")])
    sel.main()
    mp.undo()
    return tmp / "out"


def test_each_family_is_sampled_once_and_templates_are_left_out(out):
    rows = read(out / "assignments.csv")
    assert len(rows) == 300 and len({r["cluster"] for r in rows}) == 300
    assert not TEMPLATE_IDS & {r["comment_id"] for r in rows}


def test_splits_are_sized_and_the_pilot_stays_out_of_test(out):
    rows = read(out / "assignments.csv")
    assert Counter(r["split"] for r in rows) == {"train": 180, "dev": 60, "test": 60}
    assert not [r for r in rows if r["pilot"] == "yes" and r["split"] == "test"]


def test_only_pilot_and_test_texts_get_a_second_reader_who_is_the_next_person(out):
    for r in read(out / "assignments.csv"):
        assert bool(r["second"]) == (r["pilot"] == "yes" or r["split"] == "test")
        if r["second"]:
            assert r["second"] == sel.PEOPLE[(sel.PEOPLE.index(r["primary"]) + 1) % 3]


def read_sheets(out, person):
    return {part: read(out / f"labeler_{person}_{part}.csv") for part in sel.PARTS}


def test_pilot_and_main_sheets_hold_100_primary_and_30_second_reads_with_no_overlap_or_labels(out):
    for person in sel.PEOPLE:
        sheets = read_sheets(out, person)
        assert {r["batch"] for r in sheets["pilot"]} == {"pilot"}
        assert "pilot" not in {r["batch"] for r in sheets["main"]}
        sheet = sheets["pilot"] + sheets["main"]
        assert Counter(r["role"] for r in sheet) == {"primary": 100, "second": 30}
        primary = {r["comment_id"] for r in sheet if r["role"] == "primary"}
        assert not primary & {r["comment_id"] for r in sheet if r["role"] == "second"}
        assert all(r[col] == "" for r in sheet for col in sel.LABEL_COLUMNS)


def test_first_main_batch_primary_reads_are_test_texts(out):
    split = {r["comment_id"]: r["split"] for r in read(out / "assignments.csv")}
    for person in sel.PEOPLE:
        batch = [r for r in read_sheets(out, person)["main"] if r["batch"] == "main1" and r["role"] == "primary"]
        assert {split[r["comment_id"]] for r in batch} == {"test"}


def test_weights_add_up_to_the_families_available_to_sample(out):
    assert sum(float(r["weight"]) for r in read(out / "assignments.csv")) == pytest.approx(600, abs=0.01)
