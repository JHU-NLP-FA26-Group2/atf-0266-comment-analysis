import csv
import json
import random
from collections import Counter, defaultdict

import pytest

import select_for_labeling as sel


def family(name, copies, extra):
    """Template family: `copies` identical comments plus `extra` wordings that each add three words of their own."""
    base = " ".join(f"{name}{j}" for j in range(40))
    return [base] * copies + [f"{base} {name}s{i}a {name}s{i}b {name}s{i}c" for i in range(extra)]


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    """Run the sampler on 600 ordinary comments plus a big family, three small ones and one of identical copies.

    The family named late has its other wordings first and its identical copies last."""
    tmp = tmp_path_factory.mktemp("variants")
    rng = random.Random(5)
    vocab = [f"w{i}" for i in range(400)]
    texts = {f"c{i}": " ".join(rng.sample(vocab, 30)) for i in range(600)}
    for name, copies, extra in (("big", 20, 120), ("smallx", 6, 4), ("smally", 6, 3), ("same", 8, 0)):
        texts.update({f"{name}_{i}": t for i, t in enumerate(family(name, copies, extra))})
    texts.update({f"late_{i}": t for i, t in enumerate(reversed(family("late", 6, 3)))})
    with open(tmp / "comments.jsonl", "w", encoding="utf-8") as fh, open(tmp / "frozen.jsonl", "w", encoding="utf-8") as fz:
        for cid, text in texts.items():
            fh.write(json.dumps({"id": cid, "comment": text, "organization": None}) + "\n")
            fz.write(json.dumps({"group_id": cid, "submission_ids": [cid], "record_status": "ready", "text": text}) + "\n")
    mp = pytest.MonkeyPatch()
    mp.setattr("sys.argv", ["x", str(tmp / "comments.jsonl"), str(tmp / "out"), "--frozen", str(tmp / "frozen.jsonl")])
    sel.main()
    mp.undo()
    return tmp / "out"


@pytest.fixture(scope="module")
def assignments(out_dir):
    """The rows of assignments.csv from that run."""
    with open(out_dir / "assignments.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def drawn(assignments):
    """The sampled variants of each family, keyed by the family's name."""
    by_family = defaultdict(list)
    for r in assignments:
        if r["stratum"] == "template_variant":
            by_family[r["comment_id"].rsplit("_", 1)[0]].append(r)
    return by_family


def test_big_family_gives_ten_small_families_two_and_identical_copies_none(assignments):
    """The 120-wording family gives 10 variants, the 4- and 3-wording ones give 2 each, and identical copies give none."""
    counts = {name: len(rows) for name, rows in drawn(assignments).items()}
    assert counts == {"big": sel.VARIANTS_BIG, "smallx": sel.VARIANTS_SMALL, "smally": sel.VARIANTS_SMALL,
                      "late": sel.VARIANTS_SMALL}


def test_the_family_sheet_shows_the_wording_sent_most_often(out_dir):
    """template_clusters.csv has one row per family with its 40-word base wording, the exact text sent most often,
    also for the family whose first comment is another wording."""
    with open(out_dir / "template_clusters.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert sorted(r["text"].split()[0] for r in rows) == ["big0", "late0", "same0", "smallx0", "smally0"]
    assert all(len(r["text"].split()) == 40 for r in rows)


def test_a_family_stays_in_one_split_and_a_big_family_is_never_test_or_pilot(assignments):
    """A family's variants share one split, the big family's are in train, none is in the pilot, and splits stay 180, 60, 60."""
    families = drawn(assignments)
    assert all(len({r["split"] for r in rows}) == 1 for rows in families.values())
    assert {r["split"] for r in families["big"]} == {"train"}
    assert all(r["pilot"] == "no" for rows in families.values() for r in rows)
    assert Counter(r["split"] for r in assignments) == {"train": 180, "dev": 60, "test": 60}


def test_weight_is_the_family_wordings_over_the_variants_drawn(assignments):
    """A variant's weight is the family's number of wordings divided by the variants drawn."""
    assert {float(r["weight"]) for r in drawn(assignments)["big"]} == {12.0}
