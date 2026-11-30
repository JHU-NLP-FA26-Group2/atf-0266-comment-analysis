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
def assignments(tmp_path_factory):
    """Run the sampler on 600 ordinary comments plus a big family, two small ones and one of identical copies."""
    tmp = tmp_path_factory.mktemp("variants")
    rng = random.Random(5)
    vocab = [f"w{i}" for i in range(400)]
    texts = {f"c{i}": " ".join(rng.sample(vocab, 30)) for i in range(600)}
    for name, copies, extra in (("big", 20, 120), ("smallx", 6, 4), ("smally", 6, 3), ("same", 8, 0)):
        texts.update({f"{name}_{i}": t for i, t in enumerate(family(name, copies, extra))})
    with open(tmp / "comments.jsonl", "w", encoding="utf-8") as fh, open(tmp / "frozen.jsonl", "w", encoding="utf-8") as fz:
        for cid, text in texts.items():
            fh.write(json.dumps({"id": cid, "comment": text, "organization": None}) + "\n")
            fz.write(json.dumps({"group_id": cid, "submission_ids": [cid], "record_status": "ready", "text": text}) + "\n")
    mp = pytest.MonkeyPatch()
    mp.setattr("sys.argv", ["x", str(tmp / "comments.jsonl"), str(tmp / "out"), "--frozen", str(tmp / "frozen.jsonl")])
    sel.main()
    mp.undo()
    with open(tmp / "out" / "assignments.csv", newline="", encoding="utf-8") as fh:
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
    assert counts == {"big": sel.VARIANTS_BIG, "smallx": sel.VARIANTS_SMALL, "smally": sel.VARIANTS_SMALL}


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
