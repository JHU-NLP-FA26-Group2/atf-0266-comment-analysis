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


# Made-up letter, not from the docket. Each variant swaps every third word for another word,
# so variants share almost no 5-word runs but most of their single words, like the reworded privacy letters.
LETTER = ("as a resident of springfield i am writing to share my concerns about third party credential service "
          "providers that could store sell or share buyer data with government agencies and quietly build a "
          "registry so please add strong safeguards before this rule is finalized").split()


def variant(offset, swap):
    return " ".join(w if (i + offset) % 3 else swap(i) for i, w in enumerate(LETTER))


def background(n=40):
    rng = random.Random(2)
    vocab = [f"w{i}" for i in range(400)]
    return [{"comment_id": f"b{i}", "organization": None, "received": "2026-08-05",
             "text": " ".join(rng.sample(vocab, len(LETTER)))} for i in range(n)]


def grouped(rows):
    sel.cluster(rows)
    review = sel.group_reworded(rows)
    return {r["comment_id"]: r["cluster"] for r in rows}, review


def test_reworded_letters_from_one_day_become_one_family():
    letters = [{"comment_id": f"v{k}", "organization": None, "received": "2026-08-05",
                "text": variant(k % 3, lambda i, k=k: f"x{k}y{i}")} for k in range(6)]
    rows = background() + letters
    sel.cluster(rows)
    assert len({r["cluster"] for r in rows if r["comment_id"].startswith("v")}) == 6  # pass 1 misses them
    cluster, review = grouped(rows)
    assert len({cluster[f"v{k}"] for k in range(6)}) == 1
    assert cluster["v0"] not in {cluster[f"b{i}"] for i in range(40)}
    assert [(r["families_joined"], r["cluster_size"]) for r in review] == [(6, 6)]


def test_a_middling_match_links_only_on_the_same_day_and_never_across_organizations():
    a, b = variant(0, lambda i: f"w{i}"), variant(1, lambda i: f"w{i + 100}")
    # holds the letter words only a or only b has, so those words count in TF-IDF; its other day keeps it apart
    helper = {"comment_id": "h", "organization": None, "received": "2026-01-01",
              "text": " ".join(w for i, w in enumerate(LETTER) if i % 3 != 1)}

    def pair(day_a, day_b, org_a=None, org_b=None):
        rows = background() + [helper, {"comment_id": "a", "organization": org_a, "received": day_a, "text": a},
                               {"comment_id": "b", "organization": org_b, "received": day_b, "text": b}]
        cluster, _ = grouped(rows)
        assert cluster["h"] not in (cluster["a"], cluster["b"])
        return cluster["a"] == cluster["b"]

    va, vb = sel.tfidf([sel.words(t) for t in [a, b, helper["text"]] + [r["text"] for r in background()]])[:2]
    assert sel.REWORDED_COSINE <= sel.cosine(va, vb) < sel.ANY_DAY_COSINE
    assert pair("2026-08-05", "2026-08-05")
    assert not pair("2026-08-05", "2026-07-22")
    assert not pair("", "")  # no dates means unknown days, not the same day
    assert not pair("2026-08-05", "2026-08-05", "Group A", "Group B")
    assert pair("2026-08-05", "2026-08-05", "Group A", "Group A")
