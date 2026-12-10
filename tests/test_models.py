import csv
import json
import random

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from atf_comments import dataset, models, scoring
from atf_comments.labels import FIELDS, MULTI, load_labels, role_group
from atf_comments.models import Model, family_weights, roles_for_group, tune

# Made-up texts, not from the docket. Each label has its own few words, mixed into filler words.
STANCE_WORDS = {"oppose": "withdraw dangerous reject", "support": "modernize convenient finalize",
                "revisions needed": "clarify revise amend", "no discernible stance": "wondering unsure asking"}
ROLE_WORDS = {"dealer": ("licensed counter storefront", "dealer", ""),
              "veteran": ("served army deployed", "military_veteran", ""),
              "owner": ("hunter rifles collection", "", "firearm_owner"), "none": ("", "", "")}
ARGUMENT_WORDS = {"safety": "violence deaths", "access": "rural travel", "dealer_economics": "revenue margins"}
FILLER = [f"word{i}" for i in range(30)]
SIZES = {"train": 150, "dev": 50, "test": 50}


def make_rows(seed=0):
    """Made-up labeled texts for train, dev and test, each built from its labels' words mixed into filler."""
    rng, rows = random.Random(seed), []
    for split, n in SIZES.items():
        for i in range(n):
            stance, role = rng.choice(list(STANCE_WORDS)), rng.choice(list(ROLE_WORDS))
            arguments = [a for a in ARGUMENT_WORDS if rng.random() < 0.4]
            role_words, professional, personal = ROLE_WORDS[role]
            words = (STANCE_WORDS[stance] + " " + role_words + " " + " ".join(ARGUMENT_WORDS[a] for a in arguments)).split()
            words += rng.choices(FILLER, k=12)
            rng.shuffle(words)
            rows.append({"comment_id": f"{split}{i}", "cluster": f"{split}{i}", "split": split, "pilot": "no",
                         "text": " ".join(words), "stance": stance, "arguments": ";".join(arguments),
                         "professional_roles": professional or "none disclosed",
                         "personal_roles": personal or "none disclosed", "demographics": "none disclosed"})
    return rows


def write_corpus(folder, rows, label_test=True, unlabeled=("train0", "train1")):
    """assignments.csv, a frozen text file and two sheets: every primary read, and second reads that disagree."""
    sheets = folder / "sheets"
    sheets.mkdir(parents=True)
    with open(sheets / "assignments.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["comment_id", "cluster", "split", "pilot"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(folder / "frozen.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"group_id": r["comment_id"], "submission_ids": [r["comment_id"]],
                                 "record_status": "ready", "text": r["text"]}) + "\n")
    blank = dict.fromkeys(FIELDS, "")
    primary = [{**blank, **r, "batch": "main1", "role": "primary", "text": "sheet copy"} for r in rows]
    for r in primary:
        if r["comment_id"] in unlabeled or (r["split"] == "test" and not label_test):
            r.update(blank)
    second = [{**blank, "comment_id": r["comment_id"], "batch": "main1", "role": "second", "text": "sheet copy",
               "stance": "no discernible stance", "arguments": "other", "professional_roles": "educator",
               "personal_roles": "none disclosed", "demographics": "none disclosed"} for r in rows if r["split"] == "dev"]
    for name, sheet in [("a", primary), ("b", second)]:
        with open(sheets / f"labeler_{name}_main.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, ["comment_id", "batch", "role", "text", *FIELDS], extrasaction="ignore")
            w.writeheader()
            w.writerows(sheet)
    return sheets / "assignments.csv", folder / "frozen.jsonl", sheets


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """The made-up corpus on disk, the texts the models read, and the labeled train and dev rows."""
    rows = make_rows()
    paths = write_corpus(tmp_path_factory.mktemp("corpus"), rows)
    texts = dataset.load_texts(*paths[:2])
    labeled = dataset.load_training_labels(texts, paths[2])
    return {"rows": rows, "paths": paths, "texts": texts,
            "train": labeled[labeled["split"] == "train"].reset_index(drop=True),
            "dev": labeled[labeled["split"] == "dev"].reset_index(drop=True)}


def labeled_frame(rows):
    """rows: (comment_id, cluster, text, stance, arguments, professional_roles, personal_roles)"""
    df = pd.DataFrame(rows, columns=["comment_id", "cluster", "text", "stance", "arguments", "professional_roles",
                                     "personal_roles"])
    df["demographics"] = [[] for _ in rows]
    for field in MULTI:
        df[field] = df[field].map(frozenset)
    df["role_group"] = [role_group(p, q) for p, q in zip(df["professional_roles"], df["personal_roles"], strict=True)]
    return df


def test_models_read_the_frozen_text_and_a_sampled_text_without_one_is_an_error(corpus, tmp_path):
    """Texts come from the frozen file, not the sheet's text column, and a sampled text missing from it raises an error."""
    truth = {r["comment_id"]: r["text"] for r in corpus["rows"]}
    # not the sheet's text column
    assert dict(zip(corpus["texts"]["comment_id"], corpus["texts"]["text"], strict=True)) == truth
    assignments, frozen, _ = corpus["paths"]
    short = tmp_path / "frozen.jsonl"
    short.write_text("".join(frozen.read_text(encoding="utf-8").splitlines(keepends=True)[1:]), encoding="utf-8")
    with pytest.raises(ValueError, match="1 sampled texts are not in"):
        dataset.load_texts(assignments, short)


def test_training_labels_are_the_primary_reads_of_labeled_train_and_dev_texts(corpus):
    """Training labels leave out test texts, unlabeled texts and second reads."""
    labeled = pd.concat([corpus["train"], corpus["dev"]])
    assert set(labeled["split"]) == {"train", "dev"}  # the sheets hold test labels too, and they are left out
    assert len(labeled) == SIZES["train"] + SIZES["dev"] - 2 and not {"train0", "train1"} & set(labeled["comment_id"])
    truth = {r["comment_id"]: r["stance"] for r in corpus["rows"]}
    # never the second read
    assert all(truth[cid] == stance for cid, stance in zip(labeled["comment_id"], labeled["stance"], strict=True))
    assert "educator" not in set().union(*labeled["professional_roles"])


def test_predictions_cannot_be_written_next_to_the_labeling_sheets(corpus, tmp_path):
    """A prediction file in the sheets folder raises an error, and any other folder is created."""
    with pytest.raises(ValueError, match="holds labeling sheets"):
        dataset.prediction_file(corpus["paths"][2], "tfidf_dev.csv")
    assert dataset.prediction_file(tmp_path / "predictions", "tfidf_dev.csv").parent.is_dir()


def test_majority_gives_every_text_the_usual_labels(corpus):
    """The majority model predicts the most common stance and role group and no arguments."""
    pred = Model("majority").fit(corpus["train"]).predict(corpus["dev"])
    assert set(pred["stance"]) == {corpus["train"]["stance"].mode()[0]}
    assert set(pred["role_group"]) == {corpus["train"]["role_group"].mode()[0]}
    assert set(pred["arguments"]) == {frozenset()}  # no argument is on more than half of the train texts


def test_tfidf_learns_the_labels_and_beats_the_majority_baseline(corpus):
    """Tuning tries every C and takes the smaller one on a tie, and TF-IDF scores over 0.9 where the baseline does not."""
    C, tried = tune(corpus["train"], corpus["dev"])
    assert [t["C"] for t in tried] == models.C_GRID
    assert C == min(t["C"] for t in tried if t["mean"] == max(t["mean"] for t in tried))  # the smaller C on a tie
    learned = models.macro_f1s(corpus["dev"], Model("tfidf", C).fit(corpus["train"]).predict(corpus["dev"]))
    usual = models.macro_f1s(corpus["dev"], Model("majority").fit(corpus["train"]).predict(corpus["dev"]))
    assert all(learned[task] > 0.9 > usual[task] for task in models.TASKS), (learned, usual)


def test_role_labels_always_agree_with_the_predicted_group(corpus):
    """Predicted role labels always give back the predicted group, and roles_for_group handles each group as described."""
    for kind in ("majority", "tfidf"):  # bert has its own test, with an encoder that needs no download
        pred = Model(kind).fit(corpus["train"]).predict(corpus["texts"])
        groups = [role_group(p, q) for p, q in zip(pred["professional_roles"], pred["personal_roles"], strict=True)]
        assert groups == list(pred["role_group"])
    others = {("professional_roles", "educator"): 0.2, ("personal_roles", "firearm_owner"): 0.4}
    nothing = {"professional_roles": set(), "personal_roles": set()}
    assert roles_for_group("no role", {"dealer"}, {"firearm_owner"}, others) == nothing
    assert roles_for_group("dealer", set(), {"firearm_owner"}, others) == {"professional_roles": {"dealer"},
                                                                         "personal_roles": {"firearm_owner"}}
    assert roles_for_group("other role", {"dealer"}, set(), others) == {"professional_roles": set(),
                                                                       "personal_roles": {"firearm_owner"}}
    assert roles_for_group("other role", {"dealer", "educator"}, set(), others)["professional_roles"] == {"educator"}


def test_each_family_counts_once_in_training():
    """Ten variants of one letter count as one family against six single texts, unless family weighting is off."""
    assert list(family_weights(["a", "a", "b"])) == [0.5, 0.5, 1.0]
    rows = [(f"v{i}", "letter", "text", "support", [], [], []) for i in range(10)]
    rows += [(f"s{i}", f"s{i}", "text", "oppose", [], [], []) for i in range(6)]
    df = labeled_frame(rows)
    assert set(Model("majority").fit(df).predict(df)["stance"]) == {"oppose"}  # 6 families against 1
    assert set(Model("majority", family_weight=False).fit(df).predict(df)["stance"]) == {"support"}  # 10 texts against 6


def test_a_label_with_too_few_examples_is_left_at_its_usual_value():
    """A label with 2 examples is never predicted, and one with 6 is learned."""
    rng = random.Random(3)

    def text(*words):
        """The given words plus 10 random filler words."""
        return " ".join(list(words) + rng.choices(FILLER, k=10))

    rows = [(f"p{i}", f"p{i}", text("biometric", "database"), "oppose", ["privacy_data"], [], []) for i in range(2)]
    rows += [(f"r{i}", f"r{i}", text("constitution", "amendment"), "support", ["rights"], [], []) for i in range(6)]
    rows += [(f"n{i}", f"n{i}", text(), "oppose", [], [], []) for i in range(30)]
    df = labeled_frame(rows)
    model = Model("tfidf", C=10).fit(df)
    assert isinstance(model.heads["arguments", "privacy_data"], DummyClassifier)  # 2 examples is under MIN_EXAMPLES
    assert not isinstance(model.heads["arguments", "rights"], DummyClassifier)
    pred = model.predict(df)
    assert not any("privacy_data" in s for s in pred["arguments"])
    assert [("rights" in s) for s in pred["arguments"]] == [("rights" in s) for s in df["arguments"]]


def run(kind, paths, out, more=()):
    """Run the models command on a corpus and return the bytes of every file it wrote."""
    assignments, frozen, sheets = paths
    models.main([kind, "--out", str(out), "--sheets", str(sheets), "--assignments", str(assignments),
                 "--frozen", str(frozen), "--boot", "50", *more])
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


def test_a_final_label_file_replaces_the_primary_reads_for_train_and_dev_only(corpus, tmp_path):
    """With a final label file, train and dev texts take its labels and its test rows never reach the models."""
    final = tmp_path / "final_labels.csv"
    rows = [{**r, "stance": "no discernible stance"} if r["comment_id"] == "train5" else r for r in corpus["rows"]]
    with open(final, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["comment_id", "stance", *MULTI], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    labeled = dataset.load_training_labels(corpus["texts"], corpus["paths"][2], final)
    assert set(labeled["split"]) == {"train", "dev"} and len(labeled) == SIZES["train"] + SIZES["dev"]
    assert labeled.set_index("comment_id").loc["train5", "stance"] == "no discernible stance"
    files = run("tfidf", corpus["paths"], tmp_path / "out", ["--labels", str(final)])
    settings = json.loads(files["tfidf_settings.json"])
    assert settings["labels"] == "final labels" and settings["n_train"] == SIZES["train"]


def test_the_command_writes_files_scoring_reads_and_never_uses_the_test_labels(corpus, tmp_path, capsys):
    """The command writes the four files, gives the same bytes with the test labels blanked, and its test file scores well."""
    files = run("tfidf", corpus["paths"], tmp_path / "with")
    assert sorted(files) == ["tfidf_dev.csv", "tfidf_dev_scores.json", "tfidf_settings.json", "tfidf_test.csv"]
    assert "stance macro F1" in capsys.readouterr().out
    settings = json.loads(files["tfidf_settings.json"])
    assert settings["C"] in models.C_GRID and settings["n_train"] == SIZES["train"] - 2 and settings["family_weight"]

    hidden = write_corpus(tmp_path / "hidden", corpus["rows"], label_test=False)
    assert run("tfidf", hidden, tmp_path / "without") == files  # the same bytes with the test labels blanked

    gold = load_labels(corpus["paths"][2] / "labeler_a_main.csv")
    gold = scoring.add_assignments(gold[gold["role"] == "primary"], corpus["paths"][0], "test")
    res = scoring.score(gold, load_labels(tmp_path / "with" / "tfidf_test.csv"), n_boot=50)
    assert res["n_texts"] == SIZES["test"] and res["stance"]["macro_f1"] > 0.9 and res["role_group"]["macro_f1"] > 0.9

    assert sorted(run("majority", corpus["paths"], tmp_path / "usual")) == [
        "majority_dev.csv", "majority_dev_scores.json", "majority_settings.json", "majority_test.csv"]


def test_another_model_is_one_more_entry_and_runs_through_the_same_command(corpus, tmp_path, monkeypatch):
    """A new features class in FEATURES runs through the command and is tuned like the others; an unknown name is an error."""
    class Lengths:
        """Stands in for a model added later. All it knows about a text is how many words it has."""
        learns = True

        def fit(self, texts):
            """Nothing to learn."""
            return self

        def transform(self, texts):
            """One column, the word count over 10."""
            return np.array([[len(t.split()) / 10] for t in texts])

    monkeypatch.setitem(models.FEATURES, "lengths", Lengths)
    files = run("lengths", corpus["paths"], tmp_path / "out")
    assert sorted(files) == ["lengths_dev.csv", "lengths_dev_scores.json", "lengths_settings.json", "lengths_test.csv"]
    assert json.loads(files["lengths_settings.json"])["C"] in models.C_GRID  # tuned on dev like any model that learns
    pred = load_labels(tmp_path / "out" / "lengths_test.csv")
    assert set(pred["model"]) == {"lengths"} and len(pred) == SIZES["test"]
    with pytest.raises(ValueError, match="unknown model"):
        Model("not-a-model")


def test_the_command_stops_when_nothing_is_labeled_yet(corpus, tmp_path):
    """With no labeled train texts the command exits and says so."""
    empty = write_corpus(tmp_path / "empty", corpus["rows"], unlabeled={r["comment_id"] for r in corpus["rows"]})
    with pytest.raises(SystemExit, match="no labeled train texts yet"):
        run("tfidf", empty, tmp_path / "out")
