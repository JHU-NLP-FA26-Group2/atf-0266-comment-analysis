import csv
import json
import random
from collections import Counter

import pytest

import select_for_labeling as sel

TEMPLATE_IDS = {f"c{i}" for i in range(600, 608)}
ATTACHMENT_IDS = {f"a{i}" for i in range(6)}
QUARANTINED_IDS = {f"q{i}" for i in range(10)}
N_FAMILIES = 606  # 600 distinct comments plus 6 comments whose frozen text differs from their shared body


def read(path):
    """The rows of a CSV file as dicts."""
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    """Run the sampler once on 600 distinct comments, a template of 8 copies, one near-duplicate pair,
    6 comments with the same placeholder body but different attachment text, and 10 quarantined ones."""
    tmp = tmp_path_factory.mktemp("sampler")
    rng = random.Random(1)
    vocab = [f"w{i}" for i in range(400)]
    texts = [" ".join(rng.sample(vocab, 30)) for _ in range(600)]
    texts += ["this template text is long enough to keep as one template letter for the test"] * 8
    texts += [texts[0] + " plus"]
    comments = {f"c{i}": (text, text) for i, text in enumerate(texts)}
    comments.update({f"a{i}": ("See attached file(s)", " ".join(rng.sample(vocab, 30))) for i in range(6)})
    comments.update({f"q{i}": ("See attached", " ".join(rng.sample(vocab, 30))) for i in range(10)})
    with open(tmp / "comments.jsonl", "w", encoding="utf-8") as fh:
        for cid, (body, _) in comments.items():
            fh.write(json.dumps({"id": cid, "comment": body, "organization": None}) + "\n")
    with open(tmp / "frozen.jsonl", "w", encoding="utf-8") as fh:
        for cid, (_, frozen) in comments.items():
            status = "quarantined" if cid in QUARANTINED_IDS else "ready"
            fh.write(json.dumps({"group_id": cid, "submission_ids": [cid], "record_status": status, "text": frozen}) + "\n")
    mp = pytest.MonkeyPatch()
    mp.setattr("sys.argv", ["x", str(tmp / "comments.jsonl"), str(tmp / "out"), "--frozen", str(tmp / "frozen.jsonl")])
    sel.main()
    mp.undo()
    return tmp / "out"


def test_each_family_is_sampled_once_and_templates_are_left_out(out):
    """Each family is sampled once, and template families are left out."""
    rows = read(out / "assignments.csv")
    assert len(rows) == 300 and len({r["cluster"] for r in rows}) == 300
    assert not TEMPLATE_IDS & {r["comment_id"] for r in rows}


def test_splits_are_sized_and_the_pilot_stays_out_of_test(out):
    """The splits have the planned sizes, and no pilot text is in test."""
    rows = read(out / "assignments.csv")
    assert Counter(r["split"] for r in rows) == {"train": 180, "dev": 60, "test": 60}
    assert not [r for r in rows if r["pilot"] == "yes" and r["split"] == "test"]


def test_only_pilot_and_test_texts_get_a_second_reader_who_is_the_next_person(out):
    """Only pilot and test texts get a second reader, and that reader is the next person."""
    for r in read(out / "assignments.csv"):
        assert bool(r["second"]) == (r["pilot"] == "yes" or r["split"] == "test")
        if r["second"]:
            assert r["second"] == sel.PEOPLE[(sel.PEOPLE.index(r["primary"]) + 1) % 3]


def read_sheets(out, person):
    """A person's pilot and main sheets, read as rows."""
    return {part: read(out / f"labeler_{person}_{part}.csv") for part in sel.PARTS}


def test_pilot_and_main_sheets_hold_100_primary_and_30_second_reads_with_no_overlap_or_labels(out):
    """Each person's sheets hold 100 first and 30 second reads, with no overlap and no labels."""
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
    """The first reads in the first main batch are test texts."""
    split = {r["comment_id"]: r["split"] for r in read(out / "assignments.csv")}
    for person in sel.PEOPLE:
        batch = [r for r in read_sheets(out, person)["main"] if r["batch"] == "main1" and r["role"] == "primary"]
        assert {split[r["comment_id"]] for r in batch} == {"test"}


def test_weights_add_up_to_the_families_available_to_sample(out):
    """The weights add up to 606: the 600 ordinary comments plus the 6 whose frozen text differs from their shared body."""
    assert sum(float(r["weight"]) for r in read(out / "assignments.csv")) == pytest.approx(N_FAMILIES, abs=0.01)


def test_sheets_carry_the_frozen_text_and_placeholder_bodies_do_not_collapse_into_a_template(out):
    """Six comments share the body 'See attached file(s)' but not the frozen text; a sampled one shows its own 30 words."""
    chosen = {r["comment_id"] for r in read(out / "assignments.csv")} & ATTACHMENT_IDS
    assert chosen
    sheet_text = {r["comment_id"]: r["text"] for person in sel.PEOPLE for part in read_sheets(out, person).values() for r in part}
    assert all(len(sheet_text[cid].split()) == 30 for cid in chosen)
    assert not [r for r in read(out / "template_clusters.csv") if r["text"].startswith("See attached")]


def test_quarantined_submissions_are_never_sampled(out):
    """Ten quarantined comments that would otherwise be drawable are in the input, and none is drawn."""
    assert not QUARANTINED_IDS & {r["comment_id"] for r in read(out / "assignments.csv")}


# Made-up letter, not from the docket. Each variant swaps every third word for another word,
# so variants share almost no 5-word runs but most of their single words, like the reworded privacy letters.
LETTER = ("as a resident of springfield i am writing to share my concerns about third party credential service "
          "providers that could store sell or share buyer data with government agencies and quietly build a "
          "registry so please add strong safeguards before this rule is finalized").split()


def variant(offset, swap):
    """A reworded copy of the letter: every third word, from `offset`, is replaced by swap(i)."""
    return " ".join(w if (i + offset) % 3 else swap(i) for i, w in enumerate(LETTER))


def background(n=40):
    """n unrelated comments received on the same day, as long as the letter."""
    rng = random.Random(2)
    vocab = [f"w{i}" for i in range(400)]
    return [{"comment_id": f"b{i}", "organization": None, "received": "2026-08-05",
             "text": " ".join(rng.sample(vocab, len(LETTER)))} for i in range(n)]


def grouped(rows):
    """Cluster the rows and run the reworded pass; return each row's family and the review list."""
    sel.cluster(rows)
    review = sel.group_reworded(rows)
    return {r["comment_id"]: r["cluster"] for r in rows}, review


def test_reworded_letters_from_one_day_become_one_family():
    """Six reworded letters from Aug 5 are six families after pass 1 and one after the reworded pass, apart from the rest."""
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
    """A middling match joins two letters only if received the same day, never across organizations; no date, no match."""
    a, b = variant(0, lambda i: f"w{i}"), variant(1, lambda i: f"w{i + 100}")
    # holds the letter words only a or only b has, so those words count in TF-IDF; its other day keeps it apart
    helper = {"comment_id": "h", "organization": None, "received": "2026-01-01",
              "text": " ".join(w for i, w in enumerate(LETTER) if i % 3 != 1)}

    def pair(day_a, day_b, org_a=None, org_b=None):
        """Cluster the two reworded letters with the given dates and organizations; True if they land in one family."""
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


def filler(seed, n):
    """n random words from a fixed vocabulary, the same for the same seed."""
    return " ".join(random.Random(seed).choices([f"w{i}" for i in range(400)], k=n))


def pass_one(rows):
    """Cluster the rows by shingle overlap only, and return each row's cluster."""
    sel.cluster(rows)
    return {r["comment_id"]: r["cluster"] for r in rows}


def test_a_cut_down_or_extended_copy_joins_the_letter_it_sits_inside():
    """A 16-word cut-down copy and the letter plus 60 added words join the letter; a 12-word excerpt is too short to join."""
    letter, cut = " ".join(LETTER), " ".join(LETTER[:16])
    for other in (cut, letter + " " + filler(3, 60)):
        a, b = sel.shingles(letter), sel.shingles(other)
        assert len(a & b) / len(a | b) < sel.JACCARD  # overlap alone keeps them apart
    rows = background() + [{"comment_id": cid, "organization": None, "received": day, "text": text} for cid, day, text in [
        ("full", "2026-07-01", letter), ("cut", "2026-07-09", cut), ("longer", "2026-07-20", letter + " " + filler(3, 60)),
        ("tiny", "2026-07-21", " ".join(LETTER[-12:]))]]
    cluster = pass_one(rows)
    assert cluster["cut"] == cluster["full"] == cluster["longer"]
    assert cluster["full"] not in {cluster[f"b{i}"] for i in range(40)}
    assert cluster["tiny"] != cluster["full"]  # under CONTAINED_MIN runs is too little to go on


def test_a_short_quote_inside_a_long_text_does_not_join_two_authors():
    """A 16-word quote that also sits inside a text of over 600 words by another author does not join the two."""
    quote = " ".join(LETTER[:16])
    rows = background() + [
        {"comment_id": "quoted", "organization": None, "received": "2026-07-01", "text": quote},
        {"comment_id": "long", "organization": "Group A", "received": "2026-07-30",
         "text": filler(4, 300) + " " + quote + " " + filler(5, 300)}]
    cluster = pass_one(rows)
    assert sel.shingles(quote) <= sel.shingles(rows[-1]["text"])  # the whole quote is in the long text
    assert cluster["quoted"] != cluster["long"]


def test_population_lists_every_comment_that_was_read(out):
    """625 comments went in and 10 were quarantined, so the population file has 615 rows."""
    assert len(read(out / "population.csv")) == 615


def test_each_stratum_weights_add_up_to_its_clusters_in_the_population(out):
    """Each pool stratum's sampled weights sum to its number of clusters in the population, so the sample covers it exactly."""
    population, rows = read(out / "population.csv"), read(out / "assignments.csv")
    for stratum in {r["stratum"] for r in population if r["kind"] == "pool"}:
        clusters = {r["cluster"] for r in population if r["kind"] == "pool" and r["stratum"] == stratum}
        assert sum(float(r["weight"]) for r in rows if r["stratum"] == stratum) == pytest.approx(len(clusters), abs=0.01)
