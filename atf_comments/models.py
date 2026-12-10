"""The trained models: a majority baseline, TF-IDF with logistic regression, and frozen BERT embeddings
with a PyTorch classifier (bert.py).

A model has one classifier per task on the same features: stance, the dealer / other role / no
role group, and a yes/no classifier for each argument, role and demographic label. The role
labels are made to agree with the predicted group, so a model is scored the way the human
labels are. A yes/no label with too few examples to learn from is predicted at its usual value.

Each family counts once in training, however many of its wordings were labeled, because many
train texts are variants of a few template letters. C is picked on dev. The dev file comes
from a model that saw train only, and the test file from one refit on train and dev.

No model is fixed in the code. FEATURES lists them by name, and the name on the command line
picks one, so another model can be added or swapped in without touching the rest.

    python -m atf_comments.models majority --out data/predictions
    python -m atf_comments.models tfidf --out data/predictions
    python -m atf_comments.models bert --out data/predictions
    python -m atf_comments.models tfidf --labels data/final_labels.csv    # train on the final labels
"""
import argparse
import json
import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from . import dataset, scoring
from .bert import Bert
from .labels import BUCKETS, MULTI, NONE_DISCLOSED, join_labels

log = logging.getLogger(__name__)

C_GRID = [0.1, 1.0, 10.0, 100.0]  # tried on dev, smallest first
MIN_EXAMPLES = 3           # a yes/no label needs this many texts with it and this many without it to be learned
ROLE_FIELDS = ["professional_roles", "personal_roles"]
TASKS = ["stance", "arguments", "role_group"]  # the macro F1 scores C is picked on


def family_weights(clusters):
    """1 / the number of labeled texts from the same family, so each family counts once."""
    counts = Counter(clusters)
    return np.array([1 / counts[c] for c in clusters])


def roles_for_group(group, professional, personal, others):
    """Role labels that agree with the predicted group.

    No role clears them, dealer adds dealer, and other role drops dealer and keeps at least one
    role: the likeliest one in others ({(field, label): probability}) if no label passed on its own.
    """
    professional, personal = set(professional), set(personal)
    if group == "no role":
        professional, personal = set(), set()
    elif group == "dealer":
        professional.add("dealer")
    else:
        professional.discard("dealer")
        if not professional and not personal:
            field, label = max(others, key=others.get)
            (professional if field == "professional_roles" else personal).add(label)
    return {"professional_roles": professional, "personal_roles": personal}


def _p_yes(head, X):
    """The probability of yes for each row, or 0 when the classifier never saw a yes."""
    classes = list(head.classes_)
    return head.predict_proba(X)[:, classes.index(True)] if True in classes else np.zeros(X.shape[0])


class NoFeatures:
    """Nothing about the text, so every text gets the usual labels. This is the majority baseline."""
    learns = False

    def fit(self, texts):
        """Nothing to learn."""
        return self

    def transform(self, texts):
        """One constant column, the same for every text."""
        return np.zeros((len(texts), 1))


class Tfidf:
    """Word and word-pair counts."""
    learns = True

    def fit(self, texts):
        """Learn the vocabulary and the word weights from these texts."""
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2).fit(texts)
        return self

    def transform(self, texts):
        """The TF-IDF rows of the texts."""
        return self.vectorizer.transform(texts)


# The models by name. A new one is a class with fit(texts) and transform(texts), learns = True, and one more entry here.
# Its features go to logistic regression unless the class has its own classifier(C).
FEATURES = {"majority": NoFeatures, "tfidf": Tfidf, "bert": Bert}


def logistic(C):
    """Logistic regression with balanced class weights, the classifier a model gets unless it has its own."""
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000)


class Model:
    """One classifier per task on the features of the named model (a key of FEATURES)."""

    def __init__(self, kind, C=1.0, family_weight=True):
        """kind is a key of FEATURES, C is the classifier's C, and family_weight makes each family count once."""
        if kind not in FEATURES:
            raise ValueError(f"unknown model: {kind!r}")
        self.kind, self.C, self.family_weight = kind, C, family_weight
        self.features = FEATURES[kind]()

    def _head(self, X, y, weights, yes_no):
        """The fitted classifier for one task, or one that predicts the usual value when there is too little to learn from."""
        counts = Counter(y)
        enough = len(counts) > 1 and (not yes_no or min(counts.values()) >= MIN_EXAMPLES)
        if not self.features.learns or not enough:
            return DummyClassifier(strategy="prior").fit(X, y, sample_weight=weights)
        return getattr(self.features, "classifier", logistic)(self.C).fit(X, y, sample_weight=weights)

    def fit(self, df):
        """df: labeled texts with text, cluster, stance, role_group and one set of labels per multi-label field."""
        weights = family_weights(list(df["cluster"])) if self.family_weight else np.ones(len(df))
        X = self.features.fit(list(df["text"])).transform(list(df["text"]))
        self.heads = {task: self._head(X, np.array(df[task], dtype=object), weights, False)
                      for task in ("stance", "role_group")}
        for field, labels in MULTI.items():
            for label in labels:
                self.heads[field, label] = self._head(X, np.array([label in s for s in df[field]]), weights, True)
        return self

    def predict(self, df):
        """Predictions in the shape load_labels returns, so scoring.score takes them as they are."""
        X = self.features.transform(list(df["text"]))
        stance, group = self.heads["stance"].predict(X), self.heads["role_group"].predict(X)
        p = {key: _p_yes(head, X) for key, head in self.heads.items() if isinstance(key, tuple)}
        rows = []
        for i in range(len(df)):
            sets = {field: {label for label in labels if p[field, label][i] > 0.5} for field, labels in MULTI.items()}
            others = {(f, label): p[f, label][i] for f in ROLE_FIELDS for label in BUCKETS[f] if label != "dealer"}
            sets.update(roles_for_group(group[i], sets["professional_roles"], sets["personal_roles"], others))
            rows.append({"stance": stance[i], **{f: frozenset(s) for f, s in sets.items()}, "role_group": group[i]})
        out = pd.DataFrame(rows, columns=["stance", *MULTI, "role_group"])
        out.insert(0, "comment_id", list(df["comment_id"]))
        out.insert(1, "cluster", list(df["cluster"]))
        return out


def macro_f1s(gold, pred):
    """The macro F1 of the predictions on each task in TASKS."""
    res = scoring.score(gold, pred, n_boot=0)
    return {task: res[task]["macro_f1"] for task in TASKS}


def tune(train, dev, family_weight=True, grid=C_GRID, kind="tfidf"):
    """The C with the best mean dev macro F1 over stance, arguments and role group; the smaller C on a tie."""
    tried = []
    for C in grid:
        f1 = macro_f1s(dev, Model(kind, C, family_weight).fit(train).predict(dev))
        scored = [v for v in f1.values() if v is not None]
        tried.append({"C": C, **f1, "mean": round(sum(scored) / len(scored), 4) if scored else 0.0})
    best = max(tried, key=lambda t: (t["mean"], -t["C"]))
    return best["C"], tried


def write_predictions(pred, path, model):
    """The comment_id and label columns of the labeling sheets, so scoring.py reads the file as it is."""
    out = pd.DataFrame({"comment_id": pred["comment_id"], "stance": pred["stance"],
                        "arguments": pred["arguments"].map(join_labels),
                        **{f: pred[f].map(lambda s: join_labels(s) or NONE_DISCLOSED) for f in BUCKETS},
                        "model": model})
    out.to_csv(path, index=False, lineterminator="\n")
    log.info("wrote %d predictions to %s", len(out), path)


def main(argv=None):
    """Fit the named model, pick C on dev, and write the dev and test predictions, the dev scores and the settings."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("kind", choices=list(FEATURES))
    ap.add_argument("--out", default=dataset.PREDICTIONS, help=f"folder for the outputs (default {dataset.PREDICTIONS})")
    ap.add_argument("--sheets", nargs="+", default=dataset.SHEETS,
                    help=f"folders with the labeled sheets (default {' '.join(dataset.SHEETS)})")
    ap.add_argument("--labels", help="final label file to take the train and dev labels from "
                                     "(default: the primary reads in the sheets)")
    ap.add_argument("--assignments", default=dataset.ASSIGNMENTS)
    ap.add_argument("--frozen", default=dataset.FROZEN)
    ap.add_argument("--each-text", action="store_true", help="count every labeled text once instead of every family once")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws for the dev scores (0 to skip)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    def out(name):
        """The path of one output file of this model."""
        return dataset.prediction_file(args.out, f"{args.kind}_{name}")

    texts = dataset.load_texts(args.assignments, args.frozen)
    labeled = dataset.load_training_labels(texts, args.sheets, args.labels)
    train, dev = (labeled[labeled["split"] == s].reset_index(drop=True) for s in dataset.FIT_SPLITS)
    if train.empty:
        raise SystemExit("no labeled train texts yet")
    weigh = not args.each_text
    settings = {"model": args.kind, "family_weight": weigh, "n_train": len(train), "n_dev": len(dev),
                "n_train_families": int(train["cluster"].nunique()),
                "labels": "final labels" if args.labels else "primary reads"}
    if hasattr(FEATURES[args.kind], "encoder"):
        settings["encoder"] = FEATURES[args.kind].encoder
    C = 1.0
    if FEATURES[args.kind].learns:
        if len(dev):
            C, settings["tried"] = tune(train, dev, weigh, kind=args.kind)
        else:
            log.warning("no labeled dev texts yet, so C stays at %s", C)
        settings["C"] = C
    if len(dev):
        pred = Model(args.kind, C, weigh).fit(train).predict(dev)
        write_predictions(pred, out("dev.csv"), args.kind)
        res = scoring.score(dev, pred, args.boot)
        with open(out("dev_scores.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"dev, {res['n_texts']} texts, trained on {len(train)} train texts")
        for task in TASKS:
            print(f"  {task + ' macro F1':24s} {scoring._fmt(res[task]['macro_f1'])}")
    test = texts[texts["split"] == "test"].reset_index(drop=True)
    write_predictions(Model(args.kind, C, weigh).fit(labeled).predict(test), out("test.csv"), args.kind)
    with open(out("settings.json"), "w", encoding="utf-8") as fh:
        json.dump(settings, fh, indent=2)


if __name__ == "__main__":
    main()
