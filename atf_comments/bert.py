"""Frozen BERT embeddings and the PyTorch classifier that reads them.

The encoder is never trained. A text's embedding is the mean of the encoder's last-layer vectors
over every token of the text. BERT reads at most 512 tokens at once, so a longer text is read in
chunks of 512 and nothing is cut off. The classifier is one linear layer trained in PyTorch on
the loss LogisticRegression minimizes, so C means the same thing as in the TF-IDF model and the
two models differ only in how they read the text.

torch and transformers are imported when the model is first used, so everything else runs
without them. Install them with pip install -r requirements-bert.txt
"""
import functools
import logging

import numpy as np

log = logging.getLogger(__name__)

CHUNK = 512  # the most tokens BERT reads at once
BATCH = 16   # chunks sent through the encoder together

_embeddings = {}  # (encoder, text) -> embedding, so a text is read once however many times a model is fit


@functools.cache
def load(encoder):
    """The tokenizer and the encoder, on the GPU if this torch build can use one."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError:
        raise SystemExit("the bert model needs torch and transformers: pip install -r requirements-bert.txt") from None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoTokenizer.from_pretrained(encoder), AutoModel.from_pretrained(encoder).eval().to(device)


def embed(encoder, text):
    """The mean last-layer vector over every token of the text, read in chunks of up to CHUNK tokens."""
    import torch
    tokenizer, model = load(encoder)
    chunks = tokenizer(text, truncation=True, max_length=min(CHUNK, tokenizer.model_max_length),
                       return_overflowing_tokens=True, padding=True, return_tensors="pt")
    total, n = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(chunks["input_ids"]), BATCH):
            ids = chunks["input_ids"][i:i + BATCH].to(model.device)
            mask = chunks["attention_mask"][i:i + BATCH].to(model.device)
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.double()
            total = total + (hidden * mask.unsqueeze(-1)).sum(dim=(0, 1)).cpu()
            n += int(mask.sum())
    return (total / n).numpy()


class LinearClassifier:
    """Logistic regression as one linear layer in PyTorch, with fit, predict and predict_proba like scikit-learn's.

    It minimizes what LogisticRegression(C=C, class_weight="balanced") minimizes: the weighted
    cross-entropy plus the squared weights over 2C. The loss has one lowest point, and training
    starts from zero, so the same data always gives the same classifier.
    """

    def __init__(self, C=1.0):
        """C is the inverse regularization strength, as in LogisticRegression."""
        self.C = C

    def fit(self, X, y, sample_weight=None):
        """Train on the rows of X and their labels y, with an optional weight for each row."""
        import torch
        self.classes_, y = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        per_class = np.bincount(y, weights=weights)
        weights = torch.as_tensor(weights * (per_class.sum() / (k * per_class))[y])  # every class counts the same in total
        X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
        self.linear = torch.nn.Linear(X.shape[1], 1 if k == 2 else k, dtype=torch.float64)
        torch.nn.init.zeros_(self.linear.weight)
        torch.nn.init.zeros_(self.linear.bias)
        if k == 2:  # one output for a yes/no label, as in scikit-learn
            target, loss = torch.as_tensor(y, dtype=torch.float64), torch.nn.functional.binary_cross_entropy_with_logits
        else:
            target, loss = torch.as_tensor(y, dtype=torch.long), torch.nn.functional.cross_entropy
        steps = torch.optim.LBFGS(self.linear.parameters(), max_iter=1000, tolerance_grad=1e-9, tolerance_change=1e-12,
                                  line_search_fn="strong_wolfe")

        def objective():
            """The weighted loss plus the penalty on the weights, with its gradients, as LBFGS asks for."""
            steps.zero_grad()
            scores = self.linear(X)
            errors = loss(scores[:, 0] if k == 2 else scores, target, reduction="none")
            total = ((weights * errors).sum() + (self.linear.weight ** 2).sum() / (2 * self.C)) / weights.sum()
            total.backward()
            return total

        steps.step(objective)
        return self

    def predict_proba(self, X):
        """One row of class probabilities for each row of X, in the order of classes_."""
        import torch
        with torch.no_grad():
            scores = self.linear(torch.as_tensor(np.asarray(X), dtype=torch.float64))
            if scores.shape[1] == 1:
                yes = torch.sigmoid(scores)
                return torch.cat([1 - yes, yes], dim=1).numpy()
            return torch.softmax(scores, dim=1).numpy()

    def predict(self, X):
        """The likeliest class for each row of X."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class Bert:
    """Frozen BERT embeddings, centered on the fitted texts and scaled to an average length of 1, like a TF-IDF row."""
    learns = True
    encoder = "bert-base-uncased"  # any encoder on the Hugging Face hub, or a folder that holds one

    def _embed(self, texts):
        """One embedding for each text, reading only the texts that were not read before."""
        new = [t for t in dict.fromkeys(texts) if (self.encoder, t) not in _embeddings]
        if new:
            log.info("reading %d texts with %s", len(new), self.encoder)
        for t in new:
            _embeddings[self.encoder, t] = embed(self.encoder, t)
        return np.stack([_embeddings[self.encoder, t] for t in texts])

    def fit(self, texts):
        """Learn the mean and the average length of the embeddings of these texts."""
        embeddings = self._embed(texts)
        self.mean = embeddings.mean(axis=0)
        self.scale = np.linalg.norm(embeddings - self.mean, axis=1).mean() or 1.0
        return self

    def transform(self, texts):
        """The centered and scaled embeddings of the texts, one row each."""
        return (self._embed(texts) - self.mean) / self.scale

    def classifier(self, C):
        """The PyTorch classifier these features are trained with."""
        return LinearClassifier(C)
