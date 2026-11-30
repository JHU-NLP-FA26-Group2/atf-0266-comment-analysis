import csv
import json
import random

import pytest

import select_for_labeling as sel

LONG = 50


@pytest.fixture(scope="module")
def sheets(tmp_path_factory):
    """Run the sampler on 600 short and 200 long comments (long is over 50 words here); return everyone's reads."""
    tmp = tmp_path_factory.mktemp("long")
    rng = random.Random(3)
    vocab = [f"w{i}" for i in range(400)]
    texts = [" ".join(rng.sample(vocab, 30)) for _ in range(600)]
    texts += [" ".join(f"t{n}x{rng.randrange(500)}" for _ in range(rng.randint(60, 400))) for n in range(200)]
    with open(tmp / "comments.jsonl", "w", encoding="utf-8") as fh, open(tmp / "frozen.jsonl", "w", encoding="utf-8") as fz:
        for i, text in enumerate(texts):
            fh.write(json.dumps({"id": f"c{i}", "comment": text, "organization": None}) + "\n")
            row = {"group_id": f"c{i}", "submission_ids": [f"c{i}"], "record_status": "ready", "text": text}
            fz.write(json.dumps(row) + "\n")
    mp = pytest.MonkeyPatch()
    mp.setattr(sel, "LONG_WORDS", LONG)
    mp.setattr("sys.argv", ["x", str(tmp / "comments.jsonl"), str(tmp / "out"), "--frozen", str(tmp / "frozen.jsonl")])
    sel.main()
    mp.undo()
    reads = {}
    for person in sel.PEOPLE:
        reads[person] = []
        for part in sel.PARTS:
            with open(tmp / "out" / f"labeler_{person}_{part}.csv", newline="", encoding="utf-8") as fh:
                reads[person] += list(csv.DictReader(fh))
    return reads


def test_long_text_words_are_spread_evenly_across_the_three_people_counting_second_reads(sheets):
    """Each person gets about the same number of long-text words to read, second reads included."""
    long_words = {p: sum(len(r["text"].split()) for r in rows if len(r["text"].split()) > LONG) for p, rows in sheets.items()}
    assert sum(len(r["text"].split()) > LONG for rows in sheets.values() for r in rows) >= 60
    assert max(long_words.values()) - min(long_words.values()) <= 100


def test_no_long_text_is_in_the_pilot(sheets):
    """With 200 long texts among 600, every pilot row is still no longer than the long-text limit."""
    pilot = [r for rows in sheets.values() for r in rows if r["batch"] == "pilot"]
    assert pilot and all(len(r["text"].split()) <= LONG for r in pilot)
