import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from atf_comments import bert, models
from atf_comments.labels import load_labels, role_group
from test_models import ARGUMENT_WORDS, FILLER, ROLE_WORDS, SIZES, STANCE_WORDS, make_rows, run, write_corpus

torch = pytest.importorskip("torch")  # the bert model's own requirements; without them these tests are skipped
transformers = pytest.importorskip("transformers")

PER_CHUNK = 14  # words the made-up encoder reads at once: 16 tokens less the start and end markers


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A folder with a small made-up BERT (random weights, 16 tokens at once), so no test downloads anything."""
    words = " ".join([*STANCE_WORDS.values(), *(w for w, _, _ in ROLE_WORDS.values()), *ARGUMENT_WORDS.values(), *FILLER])
    vocab = {token: i for i, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *sorted(set(words.split()))])}
    folder = tmp_path_factory.mktemp("encoder")
    torch.manual_seed(0)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=128, max_position_embeddings=PER_CHUNK + 2)
    transformers.BertModel(config).save_pretrained(folder)
    transformers.BertTokenizer(vocab=vocab, model_max_length=PER_CHUNK + 2).save_pretrained(folder)
    return str(folder)


@pytest.fixture
def encoder(tiny, monkeypatch):
    """Point the BERT model at the small made-up encoder."""
    monkeypatch.setattr(bert.Bert, "encoder", tiny)
    return tiny


def test_a_long_text_is_read_in_chunks_and_every_token_counts(encoder, monkeypatch):
    """A text of three chunks gets the mean over all of its tokens, and changing its last word changes the embedding."""
    monkeypatch.setattr(bert, "BATCH", 2)  # three chunks, so the last one goes through on its own
    tokenizer, model = bert.load(encoder)
    words = FILLER + FILLER[:10]
    vectors = []
    for i in range(0, len(words), PER_CHUNK):
        with torch.no_grad():
            vectors.append(model(**tokenizer(" ".join(words[i:i + PER_CHUNK]), return_tensors="pt")).last_hidden_state[0])
    assert [len(v) for v in vectors] == [16, 16, 14]
    whole = bert.embed(encoder, " ".join(words))
    assert np.allclose(whole, torch.cat(vectors).double().mean(dim=0).numpy(), atol=1e-6)
    assert not np.allclose(whole, bert.embed(encoder, " ".join(words[:-1] + ["withdraw"])), atol=1e-6)  # the last word is read


def test_the_pytorch_classifier_finds_the_fit_logistic_regression_finds():
    """The PyTorch classifier matches scikit-learn's classes, probabilities and predictions, for three classes and for yes/no."""
    rng = np.random.default_rng(0)
    X, weights = rng.normal(size=(120, 8)), rng.uniform(0.2, 1.0, size=120)
    three = np.array(["a", "b", "c"], dtype=object)[(X[:, 0] + rng.normal(size=120) > 0) + (X[:, 1] > 1).astype(int)]
    yes_no = X[:, 2] + rng.normal(size=120) > 0.8
    for y in (three, yes_no):
        for C in (0.1, 10.0):
            ours = bert.LinearClassifier(C).fit(X, y, sample_weight=weights)
            theirs = LogisticRegression(C=C, class_weight="balanced", tol=1e-10, max_iter=10000).fit(X, y, sample_weight=weights)
            assert list(ours.classes_) == list(theirs.classes_)
            assert np.allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-4)
            assert list(ours.predict(X)) == list(theirs.predict(X))


def test_bert_runs_through_the_same_command_as_the_other_models(encoder, tmp_path):
    """The bert command writes the same four files, keeps the roles in line with the group, and beats the majority baseline."""
    paths = write_corpus(tmp_path / "corpus", make_rows())
    files = run("bert", paths, tmp_path / "out")
    assert sorted(files) == ["bert_dev.csv", "bert_dev_scores.json", "bert_settings.json", "bert_test.csv"]
    settings = json.loads(files["bert_settings.json"])
    assert settings["encoder"] == encoder and settings["C"] in models.C_GRID
    pred = load_labels(tmp_path / "out" / "bert_test.csv")
    assert set(pred["model"]) == {"bert"} and len(pred) == SIZES["test"]
    groups = [role_group(p, q) for p, q in zip(pred["professional_roles"], pred["personal_roles"], strict=True)]
    assert groups == list(pred["role_group"])
    usual = json.loads(run("majority", paths, tmp_path / "usual")["majority_dev_scores.json"])
    learned = json.loads(files["bert_dev_scores.json"])
    assert all(learned[task]["macro_f1"] > usual[task]["macro_f1"] for task in models.TASKS)
